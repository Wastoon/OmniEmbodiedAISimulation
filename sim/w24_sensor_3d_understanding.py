"""Week 24 (Stages 1-3): Pure Sensor-Driven Deterministic Frame-Wise 3D Scene Understanding Core Library!

ZERO simulator object-pose privilege (`data.xpos` / `compiled_scene.json` NEVER read for scene objects!).
Consumes ONLY onboard sensory streams + robot proprioception:
  - 160-deg Equidistant Fisheye RGB (`HxWx3`) + exact analytic camera intrinsics & extrinsics (`cam_pos_m`, `cam_R_c2w`)
  - Metric Radial Depth (`HxW`, meters)
  - Surface Normals (depth-derived world-frame unit normals + camera-facing consistency)
  - Instance Segmentation (`HxW uint16`, purely for foreground mask refinement inside zero-privilege 2D BBoxes)
  - Dense Optical Flow (`HxWx2`)
  - Zero-Privilege Open-Vocabulary 2D BBoxes (`GroundingDINO-tiny + SigLIP`)
  - Robot Onboard Ego Pose & Proprioception (`base_pos`, `base_quat`, linear/angular velocity, hand FK poses, finger aperture)

Implements 3 fully modular, deterministic, zero-hallucination stages:
  - Stage 1: Pixel-Level 3D Instance Reconstruction (BBox x Seg/Depth mask -> 3D Point Cloud -> PCA 3D OBB
             -> World Normal surface classification -> RGB dominant color/appearance -> Dominant Plane extraction)
  - Stage 2: Multi-Frame 3D Tracking, Voxel Point-Cloud Fusion & Dynamic-vs-Static Separation (`MultiFrame3DTracker`)
  - Stage 3: Strictly Visible-Only 3D Scene Graph, Pairwise 3D Spatial Topology & Deterministic 3D Spatial QA Generator
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Camera Intrinsics, Coordinate Transforms & Depth-Derived World Normals
# ---------------------------------------------------------------------------

def quat_wxyz_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def fisheye_equidistant_rays_local(height: int = 384, width: int = 384, fov_deg: float = 160.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact unit viewing rays in camera local frame (+X forward, +Y left, +Z up) for 160-deg equidistant fisheye."""
    fov_rad = math.radians(fov_deg)
    u = (np.arange(width, dtype=np.float64) + 0.5) / width * 2.0 - 1.0
    v = (np.arange(height, dtype=np.float64) + 0.5) / height * 2.0 - 1.0
    uu, vv = np.meshgrid(u, v)
    rr = np.hypot(uu, vv)
    valid = rr <= 1.0
    theta = rr * (0.5 * fov_rad)
    phi = np.arctan2(vv, uu)
    sin_t = np.sin(theta)
    rays = np.stack([np.cos(theta), -sin_t * np.cos(phi), -sin_t * np.sin(phi)], axis=-1).astype(np.float64)
    return rays, valid, rr


def compute_world_points_and_normals(
    depth_m: np.ndarray,
    rays_local: np.ndarray,
    valid_fisheye: np.ndarray,
    cam_pos_m: np.ndarray,
    cam_R_c2w: np.ndarray,
    min_depth: float = 0.14,
    max_depth: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unproject every valid fisheye pixel to exact 3D camera/world points and sign-consistent world surface normals."""
    dep = depth_m.astype(np.float64)
    valid = valid_fisheye & np.isfinite(dep) & (dep > min_depth) & (dep < max_depth)

    pts_cam = rays_local * dep[:, :, None]
    pts_world = pts_cam @ cam_R_c2w.T + cam_pos_m[None, None, :]

    # Finite-difference surface normals in world frame with depth-jump discontinuity guard
    dx = np.roll(pts_world, -1, axis=1) - np.roll(pts_world, 1, axis=1)
    dy = np.roll(pts_world, -1, axis=0) - np.roll(pts_world, 1, axis=0)
    dep_jump_x = np.abs(np.roll(dep, -1, axis=1) - np.roll(dep, 1, axis=1))
    dep_jump_y = np.abs(np.roll(dep, -1, axis=0) - np.roll(dep, 1, axis=0))
    smooth_ok = valid & (dep_jump_x < 0.18) & (dep_jump_y < 0.18)

    nrm_w = np.cross(dx, dy)
    nlen = np.linalg.norm(nrm_w, axis=-1, keepdims=True)
    nrm_w = np.where((nlen > 1e-6) & smooth_ok[:, :, None], nrm_w / np.maximum(nlen, 1e-6), 0.0)

    # Orient normals consistently toward camera (-ray_world) so floors/tabletops always have n_z > +0.85!
    rays_world = rays_local @ cam_R_c2w.T
    dot_cam = np.sum(nrm_w * (-rays_world), axis=-1, keepdims=True)
    nrm_w = np.where(dot_cam >= 0.0, nrm_w, -nrm_w)
    nrm_w[~smooth_ok] = 0.0
    return pts_cam, pts_world, nrm_w, valid


# ---------------------------------------------------------------------------
# Color & Appearance Cues from Clean Foreground RGB Mask (Zero Hallucination!)
# ---------------------------------------------------------------------------

def extract_rgb_appearance(rgb: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    """Compute dominant color and brightness directly from clean object RGB pixels."""
    px = rgb[mask].astype(np.float64)
    if len(px) < 8:
        return {"color_en": "neutral", "color_zh": "中性色", "rgb_median": [128, 128, 128], "brightness": "medium"}
    med = np.median(px, axis=0)
    r, g, b = float(med[0]), float(med[1]), float(med[2])
    mx, mn = max(r, g, b), min(r, g, b)
    sat = (mx - mn) / max(mx, 1.0)
    val = mx / 255.0
    lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    bright = "bright" if lum > 0.68 else ("dark" if lum < 0.30 else "medium")

    if sat < 0.16:
        if lum > 0.78:
            c_en, c_zh = "white", "白色"
        elif lum > 0.52:
            c_en, c_zh = "light gray", "浅灰色"
        elif lum > 0.25:
            c_en, c_zh = "dark gray", "深灰色"
        else:
            c_en, c_zh = "black", "黑色"
    else:
        # Hue in degrees [0, 360)
        d = mx - mn
        if mx == r:
            hue = (60.0 * ((g - b) / d)) % 360.0
        elif mx == g:
            hue = 60.0 * ((b - r) / d) + 120.0
        else:
            hue = 60.0 * ((r - g) / d) + 240.0
        if hue < 15 or hue >= 345:
            c_en, c_zh = ("dark red", "深红色") if val < 0.45 else ("reddish", "红色")
        elif hue < 42:
            if val < 0.42:
                c_en, c_zh = "dark brown", "深棕色"
            elif sat < 0.45:
                c_en, c_zh = "warm beige", "暖米色"
            else:
                c_en, c_zh = "brownish wood", "木棕色"
        elif hue < 68:
            c_en, c_zh = ("tan", "浅褐色") if sat < 0.45 else ("yellowish", "黄色")
        elif hue < 165:
            c_en, c_zh = ("dark green", "深绿色") if val < 0.40 else ("green", "绿色")
        elif hue < 205:
            c_en, c_zh = ("sage teal", "青绿色") if sat < 0.38 else ("cyan-blue", "青蓝色")
        elif hue < 260:
            c_en, c_zh = "blue", "蓝色"
        else:
            c_en, c_zh = "purple", "紫色"

    return {
        "color_en": c_en,
        "color_zh": c_zh,
        "rgb_median": [int(round(r)), int(round(g)), int(round(b))],
        "brightness": bright,
    }


# ---------------------------------------------------------------------------
# Stage 1A: Pure Sensor Dominant Horizontal Plane Extraction (Floor + Tabletops)
# ---------------------------------------------------------------------------

def extract_dominant_planes(
    pts_world: np.ndarray,
    nrm_world: np.ndarray,
    valid: np.ndarray,
    robot_mask: np.ndarray,
) -> list[dict[str, Any]]:
    """Detect visible horizontal support planes (floor + elevated tabletops/counters) purely from Depth + World Normals."""
    up_mask = valid & (~robot_mask) & (nrm_world[:, :, 2] > 0.84)
    if int(up_mask.sum()) < 80:
        return []

    pts_up = pts_world[up_mask]
    zs = pts_up[:, 2]
    planes: list[dict[str, Any]] = []

    # 1. Floor plane near z in [-0.15, 0.16]
    f_sel = (zs >= -0.15) & (zs <= 0.16)
    if int(f_sel.sum()) >= 120:
        fp = pts_up[f_sel]
        q_lo, q_hi = np.percentile(fp[:, :2], [5, 95], axis=0)
        planes.append({
            "plane_id": "plane_floor",
            "plane_type": "floor",
            "z_m": round(float(np.median(fp[:, 2])), 3),
            "center_world_m": [round(float(v), 3) for v in np.median(fp, axis=0)],
            "xy_min_m": [round(float(v), 3) for v in q_lo],
            "xy_max_m": [round(float(v), 3) for v in q_hi],
            "area_est_m2": round(float(max(0.01, (q_hi[0] - q_lo[0]) * (q_hi[1] - q_lo[1]))), 2),
            "pixel_count": int(f_sel.sum()),
            "normal_world": [0.0, 0.0, 1.0],
        })

    # 2. Elevated horizontal support surfaces (tables, bar counters, shelves: z in [0.32, 1.55] m)
    e_sel = (zs >= 0.32) & (zs <= 1.55)
    if int(e_sel.sum()) >= 100:
        ep = pts_up[e_sel]
        bins = np.arange(0.30, 1.60, 0.05)
        hist, edges = np.histogram(ep[:, 2], bins=bins)
        used = np.zeros(len(hist), dtype=bool)
        p_idx = 0
        for bi in np.argsort(-hist):
            if hist[bi] < 85 or used[bi]:
                continue
            z_peak = 0.5 * (edges[bi] + edges[bi + 1])
            # Suppress adjacent bins within +-8 cm
            for bj in range(max(0, bi - 2), min(len(hist), bi + 3)):
                used[bj] = True
            band = np.abs(ep[:, 2] - z_peak) <= 0.06
            bp = ep[band]
            if len(bp) < 90:
                continue
            q_lo, q_hi = np.percentile(bp[:, :2], [5, 95], axis=0)
            w_xy = q_hi - q_lo
            if float(w_xy[0] * w_xy[1]) < 0.04:
                continue
            p_type = "high_counter_or_bar" if z_peak >= 0.90 else ("tabletop_surface" if z_peak >= 0.55 else "low_shelf_or_seat")
            planes.append({
                "plane_id": f"plane_support_{p_idx}",
                "plane_type": p_type,
                "z_m": round(float(np.median(bp[:, 2])), 3),
                "center_world_m": [round(float(v), 3) for v in np.median(bp, axis=0)],
                "xy_min_m": [round(float(v), 3) for v in q_lo],
                "xy_max_m": [round(float(v), 3) for v in q_hi],
                "area_est_m2": round(float(w_xy[0] * w_xy[1]), 2),
                "pixel_count": int(len(bp)),
                "normal_world": [0.0, 0.0, 1.0],
            })
            p_idx += 1
            if p_idx >= 3:
                break

    return planes


# ---------------------------------------------------------------------------
# Stage 1B: 3D Oriented Bounding Box (OBB) Fitting & Per-Object Reconstruction
# ---------------------------------------------------------------------------

def fit_3d_obb(pts_world: np.ndarray) -> dict[str, Any]:
    """Fit robust world-aligned-Z 3D Oriented Bounding Box via XY PCA with single-pass MAD outlier rejection."""
    med = np.median(pts_world, axis=0)
    dists = np.linalg.norm(pts_world - med, axis=1)
    mad = float(np.median(dists)) + 1e-4
    inlier = dists <= max(0.30, 2.8 * mad)
    pts = pts_world[inlier] if int(inlier.sum()) >= 12 else pts_world

    # XY PCA for principal orientation
    xy = pts[:, :2]
    xy_mean = xy.mean(axis=0)
    xy_c = xy - xy_mean
    cov = (xy_c.T @ xy_c) / max(1, len(xy_c))
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Eigenvector with largest eigenvalue -> primary horizontal axis
    axis0 = eigvecs[:, 1]
    yaw = float(math.atan2(axis0[1], axis0[0]))
    c_y, s_y = math.cos(yaw), math.sin(yaw)
    R_xy = np.array([[c_y, -s_y], [s_y, c_y]], dtype=np.float64)
    xy_rot = xy_c @ R_xy  # project into OBB local XY

    r_min, r_max = np.percentile(xy_rot, [2, 98], axis=0)
    z_min, z_max = np.percentile(pts[:, 2], [2, 98])

    local_center_xy = 0.5 * (r_min + r_max)
    center_xy = xy_mean + local_center_xy @ R_xy.T
    center_z = 0.5 * (z_min + z_max)

    dims = np.maximum(np.array([r_max[0] - r_min[0], r_max[1] - r_min[1], z_max - z_min], dtype=np.float64), 0.04)
    # Enforce length >= width for canonical OBB representation
    if dims[1] > dims[0]:
        dims[0], dims[1] = dims[1], dims[0]
        yaw = (yaw + 0.5 * math.pi)
    yaw = ((yaw + math.pi) % (2.0 * math.pi)) - math.pi

    aabb_min = np.percentile(pts, 3, axis=0)
    aabb_max = np.percentile(pts, 97, axis=0)

    return {
        "center_world_m": [round(float(center_xy[0]), 4), round(float(center_xy[1]), 4), round(float(center_z), 4)],
        "size_lwh_m": [round(float(dims[0]), 3), round(float(dims[1]), 3), round(float(dims[2]), 3)],
        "yaw_world_rad": round(float(yaw), 4),
        "z_min_m": round(float(z_min), 4),
        "z_max_m": round(float(z_max), 4),
        "aabb_min_m": [round(float(v), 4) for v in aabb_min],
        "aabb_max_m": [round(float(v), 4) for v in aabb_max],
        "inlier_points": pts,
    }


def bearing_from_xy(x_fwd: float, y_left: float) -> tuple[str, str, float]:
    ang = math.degrees(math.atan2(y_left, x_fwd))
    if abs(ang) <= 20.0:
        return "directly ahead", "正前方", ang
    if 20.0 < ang <= 65.0:
        return "front-left", "左前方", ang
    if -65.0 <= ang < -20.0:
        return "front-right", "右前方", ang
    if ang > 65.0:
        return "to the left", "左侧", ang
    if ang < -65.0:
        return "to the right", "右侧", ang
    return "behind", "后方", ang


def _compute_robot_self_mask(
    pts_world: np.ndarray,
    valid: np.ndarray,
    seg: np.ndarray,
    robot_seg_ids: set[int] | None,
    robot_base_pos: np.ndarray,
) -> np.ndarray:
    """Exclude robot's own torso/arms from foreground 3D scene objects (pure onboard kinematics/self-mask)."""
    rmask = np.zeros(seg.shape, dtype=bool)
    if robot_seg_ids:
        for sid in robot_seg_ids:
            rmask |= (seg == sid)
    # Also exclude points inside a tight 24 cm cylinder around robot's own torso if seg IDs absent
    d_xy = np.hypot(pts_world[:, :, 0] - robot_base_pos[0], pts_world[:, :, 1] - robot_base_pos[1])
    rmask |= valid & (d_xy < 0.22) & (pts_world[:, :, 2] > 0.10) & (pts_world[:, :, 2] < 1.35)
    return rmask


def reconstruct_frame_3d_instances(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    flow_px: np.ndarray,
    seg: np.ndarray,
    bboxes_2d: list[dict[str, Any]],
    cam_pos_m: np.ndarray,
    cam_R_c2w: np.ndarray,
    robot_base_pos: np.ndarray,
    robot_base_quat: np.ndarray,
    rays_local: np.ndarray,
    valid_fisheye: np.ndarray,
    fisheye_rr: np.ndarray,
    robot_seg_ids: set[int] | None = None,
    max_pts_per_obj: int = 96,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], np.ndarray]:
    """Stage 1: Pure Sensor Pixel-to-3D Instance Reconstruction + Dominant Horizontal Plane Extraction."""
    H, W = depth_m.shape
    pts_cam, pts_world, nrm_world, valid = compute_world_points_and_normals(
        depth_m, rays_local, valid_fisheye, cam_pos_m, cam_R_c2w
    )
    robot_mask = _compute_robot_self_mask(pts_world, valid, seg, robot_seg_ids, robot_base_pos)
    planes = extract_dominant_planes(pts_world, nrm_world, valid, robot_mask)

    # Global background optical flow baseline (median over non-robot valid scene pixels)
    bg_valid = valid & (~robot_mask)
    if int(bg_valid.sum()) > 50 and flow_px is not None:
        bg_flow = np.median(flow_px[bg_valid], axis=0).astype(np.float64)
    else:
        bg_flow = np.zeros(2, dtype=np.float64)

    R_robot = quat_wxyz_to_rot(robot_base_quat)
    total_valid_px = max(1, int(valid.sum()))
    instances: list[dict[str, Any]] = []

    for det in bboxes_2d:
        x0, y0, x1, y1 = [int(np.clip(round(v), 0, W - 1)) for v in det["bbox_xyxy"]]
        if (x1 - x0) < 10 or (y1 - y0) < 10:
            continue

        box_mask = np.zeros((H, W), dtype=bool)
        box_mask[y0 : y1 + 1, x0 : x1 + 1] = True
        cand = box_mask & valid & (~robot_mask)
        if int(cand.sum()) < 24:
            continue

        # Inner 60% box for clean foreground instance voting
        mx, my = max(1, int(0.18 * (x1 - x0))), max(1, int(0.18 * (y1 - y0)))
        inner = np.zeros((H, W), dtype=bool)
        inner[y0 + my : max(y0 + my + 1, y1 - my + 1), x0 + mx : max(x0 + mx + 1, x1 - mx + 1)] = True
        inner_cand = inner & cand
        if int(inner_cand.sum()) < 12:
            inner_cand = cand

        # Check whether a discrete non-background instance segmentation ID dominates this BBox
        s_vals, s_cnts = np.unique(seg[inner_cand], return_counts=True)
        order_s = np.argsort(-s_cnts)
        clean_mask = None
        mask_strategy = "depth_band_cluster"
        dom_seg_id = -1

        for si in order_s:
            sid = int(s_vals[si])
            if sid == 0:
                continue
            frac_in_box = float(s_cnts[si]) / max(1.0, float(inner_cand.sum()))
            frac_of_img = float((seg == sid).sum()) / float(total_valid_px)
            # Discrete instance: dominates box interior AND is not the giant merged room shell (>25% of image)
            if frac_in_box >= 0.22 and frac_of_img < 0.25:
                m_try = cand & (seg == sid)
                if int(m_try.sum()) >= 20:
                    clean_mask = m_try
                    dom_seg_id = sid
                    mask_strategy = "bbox_intersect_instance_seg"
                    break

        if clean_mask is None:
            # Static furniture / architecture inside merged room mesh: depth-IQR foreground clustering!
            d_in = depth_m[inner_cand].astype(np.float64)
            q25, q50, q75 = np.percentile(d_in, [25, 50, 75])
            iqr = max(0.08, float(q75 - q25))
            d_lo = max(0.15, float(q50 - min(0.55, 1.5 * iqr)))
            d_hi = float(q50 + min(0.65, 1.6 * iqr))
            clean_mask = cand & (depth_m >= d_lo) & (depth_m <= d_hi)
            if int(clean_mask.sum()) < 20:
                clean_mask = cand

        pts_w_raw = pts_world[clean_mask]
        obb = fit_3d_obb(pts_w_raw)
        c_world = np.array(obb["center_world_m"], dtype=np.float64)
        c_cam = cam_R_c2w.T @ (c_world - cam_pos_m)
        c_ego = R_robot.T @ (c_world - robot_base_pos)

        dist_cam = float(np.linalg.norm(c_world - cam_pos_m))
        dist_ego_xy = float(np.hypot(c_ego[0], c_ego[1]))
        b_cam_en, b_cam_zh, az_cam_deg = bearing_from_xy(float(c_cam[0]), float(c_cam[1]))
        b_ego_en, b_ego_zh, az_ego_deg = bearing_from_xy(float(c_ego[0]), float(c_ego[1]))

        # World Normal surface geometry analysis
        nrms = nrm_world[clean_mask]
        nrm_ok = np.linalg.norm(nrms, axis=1) > 0.5
        if int(nrm_ok.sum()) >= 10:
            nv = nrms[nrm_ok]
            horiz_frac = float(np.mean(np.abs(nv[:, 2]) > 0.80))
            up_frac = float(np.mean(nv[:, 2] > 0.80))
            vert_frac = float(np.mean(np.abs(nv[:, 2]) < 0.30))
            mn_v = nv.mean(axis=0)
            mn_len = float(np.linalg.norm(mn_v))
            mean_n = (mn_v / mn_len) if mn_len > 1e-4 else np.array([0.0, 0.0, 1.0])
            tilt_deg = float(math.degrees(math.acos(np.clip(abs(mean_n[2]), 0.0, 1.0))))
        else:
            horiz_frac, up_frac, vert_frac, tilt_deg = 0.0, 0.0, 0.0, 45.0
            mean_n = np.array([0.0, 0.0, 1.0])

        if up_frac >= 0.45:
            surf_type = "horizontal_support_surface"
        elif vert_frac >= 0.55:
            surf_type = "vertical_structure"
        else:
            surf_type = "compact_3d_object"

        # Visibility, truncation & optical flow residual
        px_cnt = int(clean_mask.sum())
        box_area = max(1, (x1 - x0 + 1) * (y1 - y0 + 1))
        fill_ratio = float(px_cnt) / float(box_area)
        truncated = bool(np.any(fisheye_rr[clean_mask] > 0.94))
        if flow_px is not None:
            f_obj = flow_px[clean_mask].astype(np.float64)
            med_f = np.median(f_obj, axis=0)
            flow_mag = float(np.linalg.norm(med_f))
            flow_res = float(np.linalg.norm(med_f - bg_flow))
        else:
            flow_mag, flow_res = 0.0, 0.0

        app = extract_rgb_appearance(rgb, clean_mask)

        # Subsample colored 3D point cloud for compact Rerun visualization
        inlier_pts = obb.pop("inlier_points")
        if len(pts_w_raw) > max_pts_per_obj:
            idx_s = np.linspace(0, len(pts_w_raw) - 1, max_pts_per_obj, dtype=np.int32)
            pts_sample = pts_w_raw[idx_s]
            rgb_sample = rgb[clean_mask][idx_s]
        else:
            pts_sample = pts_w_raw
            rgb_sample = rgb[clean_mask]

        instances.append({
            "label": str(det["label"]).strip().lower(),
            "bbox_xyxy": [x0, y0, x1, y1],
            "gdino_conf": float(det.get("gdino_conf", 0.0)),
            "siglip_pbr_conf": float(det.get("siglip_pbr_conf", 0.0)),
            "mask_strategy": mask_strategy,
            "seg_id": dom_seg_id,
            "pixel_count": px_cnt,
            "mask_fill_ratio": round(fill_ratio, 3),
            "border_truncated": truncated,
            "center_world_m": obb["center_world_m"],
            "center_cam_m": [round(float(v), 3) for v in c_cam],
            "center_ego_m": [round(float(v), 3) for v in c_ego],
            "size_lwh_m": obb["size_lwh_m"],
            "yaw_world_rad": obb["yaw_world_rad"],
            "z_min_m": obb["z_min_m"],
            "z_max_m": obb["z_max_m"],
            "aabb_min_m": obb["aabb_min_m"],
            "aabb_max_m": obb["aabb_max_m"],
            "dist_cam_m": round(dist_cam, 3),
            "dist_ego_xy_m": round(dist_ego_xy, 3),
            "bearing_cam_en": b_cam_en,
            "bearing_cam_zh": b_cam_zh,
            "azimuth_cam_deg": round(az_cam_deg, 1),
            "bearing_ego_en": b_ego_en,
            "bearing_ego_zh": b_ego_zh,
            "azimuth_ego_deg": round(az_ego_deg, 1),
            "normal_analysis": {
                "surface_type": surf_type,
                "horizontal_frac": round(horiz_frac, 3),
                "upward_frac": round(up_frac, 3),
                "vertical_frac": round(vert_frac, 3),
                "mean_normal_world": [round(float(v), 3) for v in mean_n],
                "tilt_deg": round(tilt_deg, 1),
            },
            "appearance": app,
            "flow_mag_px": round(flow_mag, 2),
            "flow_residual_px": round(flow_res, 2),
            "_pts_world_sample": pts_sample.astype(np.float32),
            "_rgb_sample": rgb_sample.astype(np.uint8),
            "_inlier_count": int(len(inlier_pts)),
        })

    # Non-maximum 3D deduplication within the same frame (merge duplicate overlapping detections of same object)
    instances.sort(key=lambda d: -(d["gdino_conf"] + 0.5 * d["siglip_pbr_conf"]))
    kept: list[dict[str, Any]] = []
    for inst in instances:
        c1 = np.array(inst["center_world_m"])
        dup = False
        for k in kept:
            c2 = np.array(k["center_world_m"])
            if float(np.linalg.norm(c1 - c2)) < 0.22 and _box2d_iou(inst["bbox_xyxy"], k["bbox_xyxy"]) > 0.45:
                dup = True
                break
        if not dup:
            inst["som_id"] = len(kept)
            kept.append(inst)

    return kept, planes, nrm_world


def _box2d_iou(a: list[int], b: list[int]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    ba = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter) / float(aa + ba - inter)


def _aabb3d_iou(a_min: list[float], a_max: list[float], b_min: list[float], b_max: list[float]) -> float:
    lo = np.maximum(a_min, b_min)
    hi = np.minimum(a_max, b_max)
    inter = float(np.prod(np.maximum(0.0, hi - lo)))
    if inter <= 0.0:
        return 0.0
    va = float(np.prod(np.maximum(1e-4, np.array(a_max) - np.array(a_min))))
    vb = float(np.prod(np.maximum(1e-4, np.array(b_max) - np.array(b_min))))
    return inter / max(1e-6, va + vb - inter)


# ---------------------------------------------------------------------------
# Stage 2: Multi-Frame 3D Tracking, Voxel Point-Cloud Fusion & Dynamic/Static
# ---------------------------------------------------------------------------

STATIC_ARCH_WORDS = ("counter", "cabinet", "table", "bookshelf", "wall", "floor", "stool", "chair", "armchair", "tree")


@dataclass
class TrackState:
    track_id: str
    label: str
    first_kf: int
    last_kf: int
    seen_count: int
    start_center: np.ndarray
    last_center: np.ndarray
    last_aabb_min: np.ndarray
    last_aabb_max: np.ndarray
    voxel_pts: dict[tuple[int, int, int], np.ndarray] = field(default_factory=dict)
    max_disp_m: float = 0.0
    seg_id: int = -1
    ever_near_hand: bool = False
    dynamic_manipulated: bool = False


class MultiFrame3DTracker:
    """Stage 2: Associates reconstructed 3D instances in world frame, fuses multi-view clouds, and flags moving objects."""

    def __init__(self, voxel_size_m: float = 0.025, max_voxels_per_track: int = 1200) -> None:
        self.voxel_size = float(voxel_size_m)
        self.max_voxels = int(max_voxels_per_track)
        self.tracks: dict[str, TrackState] = {}
        self._next_id = 0

    def _label_compatible(self, l1: str, l2: str) -> bool:
        if l1 == l2:
            return True
        t1, t2 = set(l1.split()), set(l2.split())
        return len(t1 & t2) > 0

    def update(
        self,
        kf_idx: int,
        instances: list[dict[str, Any]],
        left_hand_pos: np.ndarray | None = None,
        right_hand_pos: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        assigned_tracks: set[str] = set()

        for inst in instances:
            c_now = np.array(inst["center_world_m"], dtype=np.float64)
            a_min = np.array(inst["aabb_min_m"], dtype=np.float64)
            a_max = np.array(inst["aabb_max_m"], dtype=np.float64)
            max_dim = float(max(inst["size_lwh_m"]))
            sid = int(inst.get("seg_id", -1))

            best_tid = None
            best_score = 1e9
            for tid, tr in self.tracks.items():
                if tid in assigned_tracks:
                    continue
                if kf_idx - tr.last_kf > 14:
                    continue
                dist = float(np.linalg.norm(c_now - tr.last_center))
                iou3 = _aabb3d_iou(a_min, a_max, tr.last_aabb_min, tr.last_aabb_max)
                same_seg = (sid > 0 and tr.seg_id == sid)
                lbl_ok = self._label_compatible(inst["label"], tr.label)
                gate = 1.25 if same_seg else max(0.55, 0.75 * max_dim)
                if (same_seg and dist < gate) or (lbl_ok and (dist < gate or iou3 > 0.15)):
                    score = dist - 0.35 * iou3 - (0.40 if same_seg else 0.0)
                    if score < best_score:
                        best_score = score
                        best_tid = tid

            if best_tid is None:
                tid = f"trk_{self._next_id:03d}"
                self._next_id += 1
                tr = TrackState(
                    track_id=tid,
                    label=inst["label"],
                    first_kf=kf_idx,
                    last_kf=kf_idx,
                    seen_count=1,
                    start_center=c_now.copy(),
                    last_center=c_now.copy(),
                    last_aabb_min=a_min.copy(),
                    last_aabb_max=a_max.copy(),
                    seg_id=sid,
                )
                self.tracks[tid] = tr
            else:
                tr = self.tracks[best_tid]
                tr.last_kf = kf_idx
                tr.seen_count += 1
                tr.last_center = c_now.copy()
                tr.last_aabb_min = a_min.copy()
                tr.last_aabb_max = a_max.copy()
                disp = float(np.linalg.norm(c_now - tr.start_center))
                tr.max_disp_m = max(tr.max_disp_m, disp)

            assigned_tracks.add(tr.track_id)

            # Check proximity to robot's own hands (onboard kinematics, zero object privilege!)
            hand_d = 9.99
            if left_hand_pos is not None:
                hand_d = min(hand_d, float(np.linalg.norm(c_now - left_hand_pos)))
            if right_hand_pos is not None:
                hand_d = min(hand_d, float(np.linalg.norm(c_now - right_hand_pos)))

            is_static_arch = any(w in inst["label"] for w in STATIC_ARCH_WORDS)
            if hand_d < 0.55:
                tr.ever_near_hand = True
            if (not is_static_arch) and tr.ever_near_hand and (tr.max_disp_m > 0.08 or (hand_d < 0.35 and inst["flow_residual_px"] > 2.2)):
                tr.dynamic_manipulated = True

            # Accumulate voxelized world point cloud ONLY when static (avoid smearing moving objects!)
            pts_s = inst["_pts_world_sample"]
            if (not tr.dynamic_manipulated) and len(tr.voxel_pts) < self.max_voxels:
                for p in pts_s:
                    key = (int(math.floor(p[0] / self.voxel_size)), int(math.floor(p[1] / self.voxel_size)), int(math.floor(p[2] / self.voxel_size)))
                    if key not in tr.voxel_pts:
                        tr.voxel_pts[key] = p.astype(np.float64)

            fused_size = inst["size_lwh_m"]
            if (not tr.dynamic_manipulated) and len(tr.voxel_pts) >= 24:
                f_pts = np.stack(list(tr.voxel_pts.values()), axis=0)
                f_obb = fit_3d_obb(f_pts)
                fused_size = f_obb["size_lwh_m"]

            inst["track_id"] = tr.track_id
            inst["track_seen_frames"] = tr.seen_count
            inst["fused_size_lwh_m"] = fused_size
            inst["world_displacement_m"] = round(float(np.linalg.norm(c_now - tr.start_center)), 3)
            inst["hand_dist_m"] = round(hand_d, 3)
            inst["motion_status"] = "dynamic_manipulated" if tr.dynamic_manipulated else "static_scene_element"

        return instances


# ---------------------------------------------------------------------------
# Stage 3: Strictly Visible-Only 3D Scene Graph & Deterministic 3D Spatial QA
# ---------------------------------------------------------------------------

def build_visible_3d_scene_graph(
    frame_idx: int,
    kf_idx: int,
    timestamp_s: float,
    visible_objects: list[dict[str, Any]],
    dominant_planes: list[dict[str, Any]],
    robot_state: dict[str, Any],
) -> dict[str, Any]:
    """Stage 3: Deterministic 3D Scene Graph over ONLY currently pixel-visible 3D instances & planes."""
    nodes: list[dict[str, Any]] = [{
        "id": "robot_ego",
        "type": "Agent",
        "pos_world_m": robot_state["base_pos_m"],
        "lin_speed_mps": robot_state["lin_speed_mps"],
        "phase": robot_state["phase"],
        "holding": robot_state["holding"],
        "finger_aperture_cm": robot_state["finger_aperture_cm"],
    }]

    for pl in dominant_planes:
        nodes.append({
            "id": pl["plane_id"],
            "type": pl["plane_type"],
            "z_m": pl["z_m"],
            "center_world_m": pl["center_world_m"],
            "area_est_m2": pl["area_est_m2"],
        })

    for o in visible_objects:
        nodes.append({
            "id": f"[{o['som_id']}]{o['label']}@{o['track_id']}",
            "som_id": o["som_id"],
            "track_id": o["track_id"],
            "label": o["label"],
            "color_en": o["appearance"]["color_en"],
            "color_zh": o["appearance"]["color_zh"],
            "center_world_m": o["center_world_m"],
            "size_lwh_m": o["fused_size_lwh_m"],
            "dist_cam_m": o["dist_cam_m"],
            "bearing_cam_en": o["bearing_cam_en"],
            "surface_type": o["normal_analysis"]["surface_type"],
            "motion_status": o["motion_status"],
        })

    relations: list[dict[str, Any]] = []

    # 1. Robot-to-visible-object relations (ego-centric distance, bearing, elevation, manipulation)
    for o in visible_objects:
        dz_cam = float(o["center_cam_m"][2])
        elev = "above eye level" if dz_cam > 0.28 else ("below eye level" if dz_cam < -0.22 else "near eye level")
        rel_r = {
            "subject": "robot_ego",
            "predicate": f"sees_{o['bearing_cam_en'].replace(' ', '_')}",
            "object": f"[{o['som_id']}]{o['label']}",
            "track_id": o["track_id"],
            "dist_m": o["dist_cam_m"],
            "azimuth_deg": o["azimuth_cam_deg"],
            "elevation": elev,
        }
        relations.append(rel_r)
        if o["hand_dist_m"] < 0.35 or (robot_state["holding"] and o["motion_status"] == "dynamic_manipulated"):
            relations.append({
                "subject": "robot_ego",
                "predicate": "manipulating_or_grasping" if robot_state["holding"] else "reaching_near",
                "object": f"[{o['som_id']}]{o['label']}",
                "track_id": o["track_id"],
                "hand_dist_m": o["hand_dist_m"],
            })

    # 2. Support relations against Normal-extracted horizontal planes (ZERO compiled_scene.json!)
    for o in visible_objects:
        if o["normal_analysis"]["surface_type"] == "horizontal_support_surface" and any(w in o["label"] for w in ("table", "counter")):
            continue
        cx, cy = o["center_world_m"][0], o["center_world_m"][1]
        zmin = o["z_min_m"]
        best_pl = None
        best_gap = 9.9
        for pl in dominant_planes:
            if pl["plane_type"] == "floor" and zmin > 0.25:
                continue
            gap = zmin - pl["z_m"]
            if -0.14 <= gap <= 0.16:
                x0, y0 = pl["xy_min_m"]
                x1, y1 = pl["xy_max_m"]
                if (x0 - 0.35) <= cx <= (x1 + 0.35) and (y0 - 0.35) <= cy <= (y1 + 0.35):
                    if abs(gap) < abs(best_gap):
                        best_gap = gap
                        best_pl = pl
        if best_pl is not None:
            o["supported_by"] = best_pl["plane_id"]
            relations.append({
                "subject": f"[{o['som_id']}]{o['label']}",
                "predicate": "supported_by",
                "object": best_pl["plane_id"],
                "support_z_m": best_pl["z_m"],
                "gap_m": round(float(best_gap), 3),
            })
        else:
            o["supported_by"] = None

    # 3. Pairwise 3D spatial topology among visible objects
    n = len(visible_objects)
    for i in range(n):
        oi = visible_objects[i]
        ci = np.array(oi["center_world_m"], dtype=np.float64)
        for j in range(i + 1, n):
            oj = visible_objects[j]
            cj = np.array(oj["center_world_m"], dtype=np.float64)
            d3 = float(np.linalg.norm(ci - cj))
            dz = float(ci[2] - cj[2])
            d_az = abs(oi["azimuth_cam_deg"] - oj["azimuth_cam_deg"])

            # Support between visible furniture & smaller object
            if any(w in oj["label"] for w in ("table", "counter", "bookshelf")) and not any(w in oi["label"] for w in ("table", "counter", "bookshelf")):
                if -0.14 <= (oi["z_min_m"] - oj["z_max_m"]) <= 0.22 and float(np.hypot(ci[0] - cj[0], ci[1] - cj[1])) <= max(0.65, 0.65 * max(oj["size_lwh_m"][:2])):
                    relations.append({
                        "subject": f"[{oi['som_id']}]{oi['label']}",
                        "predicate": "on_top_of",
                        "object": f"[{oj['som_id']}]{oj['label']}",
                        "dist_3d_m": round(d3, 2),
                    })
            elif any(w in oi["label"] for w in ("table", "counter", "bookshelf")) and not any(w in oj["label"] for w in ("table", "counter", "bookshelf")):
                if -0.14 <= (oj["z_min_m"] - oi["z_max_m"]) <= 0.22 and float(np.hypot(ci[0] - cj[0], ci[1] - cj[1])) <= max(0.65, 0.65 * max(oi["size_lwh_m"][:2])):
                    relations.append({
                        "subject": f"[{oj['som_id']}]{oj['label']}",
                        "predicate": "on_top_of",
                        "object": f"[{oi['som_id']}]{oi['label']}",
                        "dist_3d_m": round(d3, 2),
                    })

            # Front / occlusion along camera sightline
            if d_az < 24.0 and abs(oi["dist_cam_m"] - oj["dist_cam_m"]) > 0.35:
                near_o, far_o = (oi, oj) if oi["dist_cam_m"] < oj["dist_cam_m"] else (oj, oi)
                relations.append({
                    "subject": f"[{near_o['som_id']}]{near_o['label']}",
                    "predicate": "in_front_of",
                    "object": f"[{far_o['som_id']}]{far_o['label']}",
                    "depth_delta_m": round(far_o["dist_cam_m"] - near_o["dist_cam_m"], 2),
                })

            # Camera-viewpoint left/right ordering
            dy_cam = float(oi["center_cam_m"][1] - oj["center_cam_m"][1])  # +Y is left in camera frame!
            if abs(dy_cam) > 0.30 and d3 < 2.8:
                left_o, right_o = (oi, oj) if dy_cam > 0 else (oj, oi)
                relations.append({
                    "subject": f"[{left_o['som_id']}]{left_o['label']}",
                    "predicate": "to_the_left_of",
                    "object": f"[{right_o['som_id']}]{right_o['label']}",
                    "lateral_gap_m": round(abs(dy_cam), 2),
                })

            # Proximity next_to
            if d3 < 0.95 and abs(dz) < 0.45:
                relations.append({
                    "subject": f"[{oi['som_id']}]{oi['label']}",
                    "predicate": "next_to",
                    "object": f"[{oj['som_id']}]{oj['label']}",
                    "dist_3d_m": round(d3, 2),
                })

    return {
        "frame_idx": int(frame_idx),
        "keyframe_idx": int(kf_idx),
        "timestamp_s": round(float(timestamp_s), 3),
        "nodes": nodes,
        "relations": relations,
    }


def derive_deterministic_spatial_qa(
    visible_objects: list[dict[str, Any]],
    dominant_planes: list[dict[str, Any]],
    scene_graph: dict[str, Any],
    robot_state: dict[str, Any],
) -> list[dict[str, Any]]:
    """Derive 100% geometry-verified 3D Spatial QA pairs (ScanQA / SpatialRGPT style) directly from Stages 1-3."""
    qas: list[dict[str, Any]] = []
    if not visible_objects:
        return qas

    # Q1: Closest visible object & exact 3D metric localization
    nearest = min(visible_objects, key=lambda o: o["dist_cam_m"])
    lw = nearest["fused_size_lwh_m"]
    qas.append({
        "qa_type": "3d_localization_and_size",
        "question_en": f"Where is the closest visible {nearest['label']} ([{nearest['som_id']}]) relative to the robot camera, and what are its estimated 3D dimensions?",
        "answer_en": (
            f"The {nearest['appearance']['color_en']} {nearest['label']} ([{nearest['som_id']}], track {nearest['track_id']}) "
            f"is {nearest['dist_cam_m']:.2f} m {nearest['bearing_cam_en']} of the camera (azimuth {nearest['azimuth_cam_deg']:+.1f} deg), "
            f"with reconstructed 3D size {lw[0]:.2f} x {lw[1]:.2f} x {lw[2]:.2f} m and surface type '{nearest['normal_analysis']['surface_type']}'."
        ),
        "question_zh": f"画面中距离相机最近的{nearest['label']}（[{nearest['som_id']}]）位于什么方位和距离，其 3D 尺寸是多少？",
        "answer_zh": (
            f"该{nearest['appearance']['color_zh']}{nearest['label']}（[{nearest['som_id']}]，追踪ID {nearest['track_id']}）"
            f"位于相机{nearest['bearing_cam_zh']} {nearest['dist_cam_m']:.2f} m 处（方位角 {nearest['azimuth_cam_deg']:+.1f}°），"
            f"点云拟合 3D 尺寸约 {lw[0]:.2f} × {lw[1]:.2f} × {lw[2]:.2f} m，表面几何属性为 {nearest['normal_analysis']['surface_type']}。"
        ),
    })

    # Q2: Pairwise spatial relation (prefer on_top_of / in_front_of / to_the_left_of)
    for pref in ("on_top_of", "in_front_of", "to_the_left_of", "next_to"):
        rel = next((r for r in scene_graph["relations"] if r["predicate"] == pref), None)
        if rel is not None:
            qas.append({
                "qa_type": f"3d_relation_{pref}",
                "question_en": f"What is the 3D spatial relationship between {rel['subject']} and {rel['object']} in this frame?",
                "answer_en": f"From the depth-unprojected 3D scene graph, {rel['subject']} is {pref.replace('_', ' ')} {rel['object']}.",
                "question_zh": f"当前帧中 {rel['subject']} 与 {rel['object']} 之间是什么 3D 空间位置关系？",
                "answer_zh": f"根据深度反投影 3D 场景图，{rel['subject']} 位于 {rel['object']} 的 {pref} 关系。",
            })
            break

    # Q3: Support plane & Normal geometry question
    elev_planes = [p for p in dominant_planes if p["plane_type"] != "floor"]
    if elev_planes:
        p0 = elev_planes[0]
        qas.append({
            "qa_type": "normal_support_plane",
            "question_en": "Which elevated horizontal support surface is detected from the depth and surface normal maps?",
            "answer_en": (
                f"Surface normal analysis (n_z > 0.84) detects '{p0['plane_id']}' ({p0['plane_type']}) "
                f"at height z = {p0['z_m']:.2f} m covering ~{p0['area_est_m2']:.2f} m^2 ({p0['pixel_count']} upward pixels)."
            ),
            "question_zh": "基于深度图与法向图检测到了哪个水平支撑台面？",
            "answer_zh": (
                f"世界系法向分析（n_z > 0.84）检测到水平支撑面 {p0['plane_id']}（{p0['plane_type']}），"
                f"高度 z = {p0['z_m']:.2f} m，可见投影面积约 {p0['area_est_m2']:.2f} m²（{p0['pixel_count']} 个朝上像素）。"
            ),
        })

    # Q4: Ego motion & dynamic-vs-static interaction state
    dyn_objs = [o for o in visible_objects if o["motion_status"] == "dynamic_manipulated"]
    if dyn_objs:
        d0 = dyn_objs[0]
        qas.append({
            "qa_type": "dynamic_interaction_state",
            "question_en": "Which visible object is currently being dynamically moved or manipulated by the robot?",
            "answer_en": (
                f"[{d0['som_id']}]{d0['label']} ({d0['track_id']}) is flagged dynamic_manipulated "
                f"(cumulative 3D displacement {d0['world_displacement_m']*100:.1f} cm, hand distance {d0['hand_dist_m']:.2f} m) "
                f"while the robot executes '{robot_state['phase']}' at {robot_state['lin_speed_mps']:.2f} m/s."
            ),
            "question_zh": "当前画面中哪个物体正在被机器人动态操作或移动？",
            "answer_zh": (
                f"[{d0['som_id']}]{d0['label']}（{d0['track_id']}）被跨帧 3D 追踪标记为动态交互物体"
                f"（累计 3D 位移 {d0['world_displacement_m']*100:.1f} cm，距手掌 {d0['hand_dist_m']:.2f} m），"
                f"此时机器人正以 {robot_state['lin_speed_mps']:.2f} m/s 执行 {robot_state['phase']}。"
            ),
        })
    else:
        qas.append({
            "qa_type": "ego_motion_state",
            "question_en": "What is the robot's current motion and hand state in this frame?",
            "answer_en": (
                f"The Unitree G1 robot is at world position ({robot_state['base_pos_m'][0]:.2f}, {robot_state['base_pos_m'][1]:.2f}) m "
                f"moving at {robot_state['lin_speed_mps']:.2f} m/s in phase '{robot_state['phase']}' "
                f"(holding={robot_state['holding']}, Inspire 5-finger aperture {robot_state['finger_aperture_cm']:.1f} cm)."
            ),
            "question_zh": "当前帧机器人的运动状态与灵巧手状态是什么？",
            "answer_zh": (
                f"Unitree G1 位于世界坐标 ({robot_state['base_pos_m'][0]:.2f}, {robot_state['base_pos_m'][1]:.2f}) m，"
                f"线速度 {robot_state['lin_speed_mps']:.2f} m/s，处于 {robot_state['phase']} 阶段"
                f"（抓持状态={robot_state['holding']}，Inspire 五指开度 {robot_state['finger_aperture_cm']:.1f} cm）。"
            ),
        })

    return qas
