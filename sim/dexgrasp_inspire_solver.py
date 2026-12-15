"""DexGraspAnything-Inspired Physics-Guided Grasp Synthesizer for Unitree G1 Inspire 5-Finger Hands!

Implements the three core physical guidance energies of DexGraspAnything (CVPR 2025 Highlight,
arXiv:2503.08257) directly over exact differentiable PyTorch Forward Kinematics of the official
Unitree G1 29-DoF + Inspire 5-Finger DFQ hands (`g1_29dof_inspire.xml`):

  1. SPF (Surface Pulling Force): pulls inner palm & 5-fingertip pad points within threshold
     onto the real 3D object surface point cloud (eliminates air-grasping!).
  2. ERF (External-Penetration Repulsion Force): penalizes any hand link point penetrating
     inside the object mesh signed-distance interior (eliminates finger-in-object clipping!).
  3. SRF (Self-Penetration Repulsion Force): enforces safe clearance between distinct fingers
     (thumb vs. index/middle/ring/pinky).
  4. Table-Clearance & Antipodal Force-Closure: keeps wrist/knuckles above `z_table + 1.5 cm`
     and aligns opposing thumb-vs-4-finger (single-hand) or left-vs-right palm (bimanual)
     normals across the object center of mass.

Also exposes `audit_scene_grasp_affordances()` so the upper-level LLM Task-Graph Planner
explicitly sees true arm-reachability, table-edge docking coordinates, and feasible grasp modes
(`single_hand_pinch` vs `bimanual_power_wrap`) BEFORE planning!
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import trimesh


INSPIRE_6_ACT_SUFFIXES = [
    "thumb_proximal_yaw_joint",
    "thumb_proximal_pitch_joint",
    "index_proximal_joint",
    "middle_proximal_joint",
    "ring_proximal_joint",
    "pinky_proximal_joint",
]

# Exact mimic coupling multipliers matching Unitree G1 Inspire DFQ MJCF
INSPIRE_MIMIC_RULES = {
    "thumb_intermediate_joint": ("thumb_proximal_pitch_joint", 1.334),
    "thumb_distal_joint": ("thumb_proximal_pitch_joint", 0.667),
    "index_intermediate_joint": ("index_proximal_joint", 1.0),
    "middle_intermediate_joint": ("middle_proximal_joint", 1.0),
    "ring_intermediate_joint": ("ring_proximal_joint", 1.0),
    "pinky_intermediate_joint": ("pinky_proximal_joint", 1.0),
}

# Finger kinematic chains from `{side}_hand_base_link`
FINGER_CHAINS = {
    "thumb": [
        ("thumb_proximal_base", "thumb_proximal_yaw_joint"),
        ("thumb_proximal", "thumb_proximal_pitch_joint"),
        ("thumb_intermediate", "thumb_intermediate_joint"),
        ("thumb_distal", "thumb_distal_joint"),
    ],
    "index": [
        ("index_proximal", "index_proximal_joint"),
        ("index_intermediate", "index_intermediate_joint"),
    ],
    "middle": [
        ("middle_proximal", "middle_proximal_joint"),
        ("middle_intermediate", "middle_intermediate_joint"),
    ],
    "ring": [
        ("ring_proximal", "ring_proximal_joint"),
        ("ring_intermediate", "ring_intermediate_joint"),
    ],
    "pinky": [
        ("pinky_proximal", "pinky_proximal_joint"),
        ("pinky_intermediate", "pinky_intermediate_joint"),
    ],
}


def _quat_wxyz_to_mat_np(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


def _axis_angle_to_mat_torch(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula for batched angles `(B,)` around fixed unit axis `(3,)` -> `(B, 3, 3)`."""
    B = angle.shape[0]
    a = axis / (torch.linalg.norm(axis) + 1e-8)
    ax, ay, az = a[0], a[1], a[2]
    z = torch.zeros((), dtype=angle.dtype, device=angle.device)
    K = torch.stack([
        torch.stack([z, -az, ay]),
        torch.stack([az, z, -ax]),
        torch.stack([-ay, ax, z]),
    ])  # (3, 3)
    K2 = K @ K
    I = torch.eye(3, dtype=angle.dtype, device=angle.device).unsqueeze(0).expand(B, 3, 3)
    s = torch.sin(angle).view(B, 1, 1)
    c = torch.cos(angle).view(B, 1, 1)
    return I + s * K.unsqueeze(0) + (1.0 - c) * K2.unsqueeze(0)


def _rot6d_to_mat_torch(r6: torch.Tensor) -> torch.Tensor:
    """Smooth 6D continuous rotation representation `(B, 6)` -> `(B, 3, 3)`."""
    a1 = r6[:, 0:3]
    a2 = r6[:, 3:6]
    b1 = a1 / (torch.linalg.norm(a1, dim=-1, keepdim=True) + 1e-8)
    dot = (b1 * a2).sum(dim=-1, keepdim=True)
    b2 = a2 - dot * b1
    b2 = b2 / (torch.linalg.norm(b2, dim=-1, keepdim=True) + 1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def _mat_to_rot6d_torch(R: torch.Tensor) -> torch.Tensor:
    return torch.cat([R[:, :, 0], R[:, :, 1]], dim=-1)


class DifferentiableInspireHandFK:
    """Exact differentiable PyTorch Forward Kinematics for Unitree G1 Inspire Left/Right 5-Finger Hand."""

    def __init__(self, g1_inspire_xml: str | Path, side: str = "R", device: str = "cpu") -> None:
        assert side in ("L", "R")
        self.side = side
        self.device = torch.device(device)
        m = mujoco.MjModel.from_xml_path(str(g1_inspire_xml))

        self.chain_params: dict[str, list[dict[str, Any]]] = {}
        self.act_lo = np.zeros(6, dtype=np.float32)
        self.act_hi = np.zeros(6, dtype=np.float32)
        for i, suf in enumerate(INSPIRE_6_ACT_SUFFIXES):
            ji = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{suf}")
            self.act_lo[i] = float(m.jnt_range[ji, 0])
            self.act_hi[i] = float(m.jnt_range[ji, 1])

        for fname, links in FINGER_CHAINS.items():
            chain = []
            for b_suf, j_suf in links:
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_{b_suf}")
                ji = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{j_suf}")
                bpos = torch.tensor(m.body_pos[bid], dtype=torch.float32, device=self.device)
                bmat = torch.tensor(_quat_wxyz_to_mat_np(m.body_quat[bid]), dtype=torch.float32, device=self.device)
                axis = torch.tensor(m.jnt_axis[ji], dtype=torch.float32, device=self.device)
                if j_suf in INSPIRE_6_ACT_SUFFIXES:
                    drv_idx, mult = INSPIRE_6_ACT_SUFFIXES.index(j_suf), 1.0
                else:
                    drv_suf, mult = INSPIRE_MIMIC_RULES[j_suf]
                    drv_idx = INSPIRE_6_ACT_SUFFIXES.index(drv_suf)
                chain.append({
                    "body": b_suf, "bpos": bpos, "bmat": bmat, "axis": axis,
                    "drv_idx": drv_idx, "mult": float(mult),
                    "lo": float(m.jnt_range[ji, 0]), "hi": float(m.jnt_range[ji, 1]),
                })
            self.chain_params[fname] = chain

        self.act_lo_t = torch.tensor(self.act_lo, dtype=torch.float32, device=self.device)
        self.act_hi_t = torch.tensor(self.act_hi, dtype=torch.float32, device=self.device)

        # Exact palmar inner-surface contact points in `{side}_hand_base_link` frame
        # Recall: in Inspire URDF, local `-X` = palmar inward normal, `-Y` = toward fingers!
        self.palm_inner_local = torch.tensor([
            [-0.024, -0.062, -0.022],
            [-0.024, -0.062,  0.022],
            [-0.024, -0.088,  0.000],
            [-0.024, -0.112, -0.024],
            [-0.024, -0.112,  0.024],
        ], dtype=torch.float32, device=self.device)
        self.palm_dorsal_local = torch.tensor([
            [ 0.012, -0.040,  0.000],
            [ 0.012, -0.095, -0.025],
            [ 0.012, -0.095,  0.025],
            [-0.006, -0.015,  0.000],  # wrist base
        ], dtype=torch.float32, device=self.device)

        # Tip site local offsets matching `g1_29dof_inspire.xml`
        self.tip_local = {
            "thumb": torch.tensor([-0.005, -0.016, 0.0], dtype=torch.float32, device=self.device),
            "index": torch.tensor([-0.005, -0.024, 0.0], dtype=torch.float32, device=self.device),
            "middle": torch.tensor([-0.005, -0.024, 0.0], dtype=torch.float32, device=self.device),
            "ring": torch.tensor([-0.005, -0.024, 0.0], dtype=torch.float32, device=self.device),
            "pinky": torch.tensor([-0.005, -0.024, 0.0], dtype=torch.float32, device=self.device),
        }
        self.mid_local = {
            "thumb": torch.tensor([-0.005, 0.012, 0.0], dtype=torch.float32, device=self.device),
            "index": torch.tensor([-0.005, -0.010, 0.0], dtype=torch.float32, device=self.device),
            "middle": torch.tensor([-0.005, -0.010, 0.0], dtype=torch.float32, device=self.device),
            "ring": torch.tensor([-0.005, -0.010, 0.0], dtype=torch.float32, device=self.device),
            "pinky": torch.tensor([-0.005, -0.010, 0.0], dtype=torch.float32, device=self.device),
        }

    def forward(
        self,
        wrist_pos: torch.Tensor,   # (B, 3)
        wrist_rot: torch.Tensor,   # (B, 3, 3)
        theta6: torch.Tensor,      # (B, 6)
    ) -> dict[str, torch.Tensor]:
        B = wrist_pos.shape[0]
        # Palm inner & dorsal points in world frame
        palm_in = torch.einsum("bij,kj->bki", wrist_rot, self.palm_inner_local) + wrist_pos.unsqueeze(1)
        palm_back = torch.einsum("bij,kj->bki", wrist_rot, self.palm_dorsal_local) + wrist_pos.unsqueeze(1)
        palm_center = palm_in[:, 2, :]  # exact palm_site world pos!
        # Palmar inward normal in world frame is local `-X`
        palm_normal = -wrist_rot[:, :, 0]

        tip_pts: dict[str, torch.Tensor] = {}
        mid_pts: dict[str, torch.Tensor] = {}
        all_finger_pts = []

        for fname, chain in self.chain_params.items():
            p = wrist_pos
            R = wrist_rot
            for idx_l, link in enumerate(chain):
                q = torch.clamp(theta6[:, link["drv_idx"]] * link["mult"], link["lo"], link["hi"])
                p = p + torch.einsum("bij,j->bi", R, link["bpos"])
                R = torch.matmul(R, link["bmat"].unsqueeze(0).expand(B, 3, 3))
                R = torch.matmul(R, _axis_angle_to_mat_torch(link["axis"], q))
                all_finger_pts.append(p)
                if idx_l == len(chain) - 2:
                    mid_pts[fname] = p + torch.einsum("bij,j->bi", R, self.mid_local[fname])
            tip_pts[fname] = p + torch.einsum("bij,j->bi", R, self.tip_local[fname])

        inner_pts = torch.cat([
            palm_in,
            torch.stack([mid_pts[f] for f in ("thumb", "index", "middle", "ring", "pinky")], dim=1),
            torch.stack([tip_pts[f] for f in ("thumb", "index", "middle", "ring", "pinky")], dim=1),
        ], dim=1)  # (B, 15, 3)

        all_pts = torch.cat([
            inner_pts,
            palm_back,
            torch.stack(all_finger_pts, dim=1),
        ], dim=1)  # (B, 31, 3)

        return {
            "palm_center": palm_center,     # (B, 3)
            "palm_normal": palm_normal,     # (B, 3)
            "inner_pts": inner_pts,         # (B, 15, 3)
            "all_pts": all_pts,             # (B, 31, 3)
            "tip_pts": tip_pts,             # dict[str, (B, 3)]
        }


@dataclass
class DexGraspSolution:
    object_id: str
    grasp_mode: str              # "single_hand_pinch" | "bimanual_power_wrap"
    hand: str                    # "right" | "left" | "both"
    dock_xy: list[float]
    dock_yaw: float
    dock_dist_m: float
    # World-frame wrist/palm poses (`{side}_hand_base_link` & `palm_site` targets!)
    right_wrist_pos: list[float] | None
    right_wrist_rot: list[list[float]] | None
    right_palm_contact: list[float] | None
    right_palm_pregrasp: list[float] | None
    left_wrist_pos: list[float] | None
    left_wrist_rot: list[list[float]] | None
    left_palm_contact: list[float] | None
    left_palm_pregrasp: list[float] | None
    finger_q12_open: list[float]
    finger_q12_contact: list[float]
    finger_q12_squeeze: list[float]
    # DexGraspAnything Physics Audit Metrics
    spf_mean_mm: float
    erf_max_pen_mm: float
    srf_min_dist_mm: float
    table_clearance_cm: float
    force_closure_score: float
    total_energy: float


def sample_object_surface_cloud(
    stl_path: str | Path,
    obj_center: np.ndarray,
    n_points: int = 384,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load real scene object STL -> dense world surface points + outward unit normals."""
    mesh = trimesh.load(str(stl_path), force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
    # STL exported by universal_scene_compiler is centered at object centroid!
    mesh.vertices = mesh.vertices - mesh.bounding_box.centroid + np.asarray(obj_center, dtype=np.float64)
    try:
        pts, face_idx = trimesh.sample.sample_surface(mesh, n_points, seed=42)
    except TypeError:
        np.random.seed(42)
        pts, face_idx = trimesh.sample.sample_surface(mesh, n_points)
    nrms = mesh.face_normals[face_idx].copy()
    # Ensure outward normals relative to centroid
    c = np.asarray(obj_center, dtype=np.float64)
    flip = np.sum((pts - c[None, :]) * nrms, axis=-1) < 0
    nrms[flip] *= -1.0
    nrms /= (np.linalg.norm(nrms, axis=-1, keepdims=True) + 1e-8)
    extents = np.asarray(mesh.bounding_box.extents, dtype=np.float32)
    return pts.astype(np.float32), nrms.astype(np.float32), extents


def _signed_dist_and_nearest(
    query_pts: torch.Tensor,     # (B, M, 3)
    obj_pts: torch.Tensor,       # (N, 3)
    obj_nrms: torch.Tensor,      # (N, 3)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Nearest surface distance, signed distance, and nearest surface point."""
    # (B, M, N)
    diff = query_pts.unsqueeze(2) - obj_pts.view(1, 1, -1, 3)
    dist2 = (diff * diff).sum(dim=-1)
    min_d2, nn_idx = dist2.min(dim=-1)
    dist = torch.sqrt(min_d2 + 1e-10)
    nn_pts = obj_pts[nn_idx]      # (B, M, 3)
    nn_nrm = obj_nrms[nn_idx]     # (B, M, 3)
    signed_d = ((query_pts - nn_pts) * nn_nrm).sum(dim=-1)
    return dist, signed_d, nn_pts


def _dexgrasp_physics_losses(
    fk_out: dict[str, torch.Tensor],
    obj_pts: torch.Tensor,
    obj_nrms: torch.Tensor,
    obj_center: torch.Tensor,
    table_z: float,
    spf_thresh_m: float = 0.065,
    pad_clearance_m: float = 0.004,
    erf_margin_m: float = 0.006,
    srf_min_m: float = 0.017,
) -> dict[str, torch.Tensor]:
    """Exact DexGraspAnything physics energies: SPF + ERF + SRF + Table Clearance."""
    inner_pts = fk_out["inner_pts"]   # (B, 15, 3)
    all_pts = fk_out["all_pts"]       # (B, 31, 3)

    # 1) SPF (Surface Pulling Force): pull inner palm & fingertips within threshold to object surface!
    d_in, sd_in, _ = _signed_dist_and_nearest(inner_pts, obj_pts, obj_nrms)
    active = (d_in < spf_thresh_m).float()
    # Keep slight gradient even outside threshold so distant seeds converge smoothly
    spf_loss = (
        (active * (d_in - pad_clearance_m).pow(2)).sum(dim=-1) / (active.sum(dim=-1) + 1.0)
        + 0.15 * ((1.0 - active) * d_in.pow(2)).mean(dim=-1)
    )

    # 2) ERF (External-Penetration Repulsion Force): push any hand point out of object interior!
    _, sd_all, _ = _signed_dist_and_nearest(all_pts, obj_pts, obj_nrms)
    pen = torch.relu(erf_margin_m - sd_all)
    erf_loss = pen.pow(2).sum(dim=-1)
    max_pen_mm = torch.relu(-sd_all).max(dim=-1).values * 1000.0

    # 3) SRF (Self-Penetration Repulsion Force): pairwise clearance among 5 fingertips!
    tips = torch.stack([fk_out["tip_pts"][f] for f in ("thumb", "index", "middle", "ring", "pinky")], dim=1)  # (B, 5, 3)
    tdiff = tips.unsqueeze(2) - tips.unsqueeze(1)
    tdist = torch.sqrt((tdiff * tdiff).sum(dim=-1) + 1e-8)
    eye_mask = torch.eye(5, device=tips.device).unsqueeze(0)
    tdist_masked = tdist + eye_mask * 10.0
    srf_loss = torch.relu(srf_min_m - tdist_masked).pow(2).sum(dim=(-1, -2))
    min_self_mm = tdist_masked.min(dim=-1).values.min(dim=-1).values * 1000.0

    # 4) Table-Clearance Repulsion: keep all hand links >= table_z + 1.5 cm!
    tbl_pen = torch.relu((table_z + 0.015) - all_pts[:, :, 2])
    table_loss = tbl_pen.pow(2).sum(dim=-1)
    tbl_clr_cm = (all_pts[:, :, 2].min(dim=-1).values - table_z) * 100.0

    # 5) Palm normal facing object center (natural palmar approach!)
    to_obj = obj_center.view(1, 3) - fk_out["palm_center"]
    to_obj_u = to_obj / (torch.linalg.norm(to_obj, dim=-1, keepdim=True) + 1e-8)
    align_loss = (1.0 - (fk_out["palm_normal"] * to_obj_u).sum(dim=-1)).pow(2)

    return {
        "spf": spf_loss,
        "erf": erf_loss,
        "srf": srf_loss,
        "table": table_loss,
        "align": align_loss,
        "spf_mean_mm": d_in.mean(dim=-1) * 1000.0,
        "erf_max_pen_mm": max_pen_mm,
        "srf_min_dist_mm": min_self_mm,
        "table_clr_cm": tbl_clr_cm,
    }


def compute_table_edge_dock(
    esdf_map: Any,
    obj_center: np.ndarray,
    prefer_from_xy: np.ndarray | None = None,
    min_pelvis_clr_m: float = 0.24,
) -> dict[str, Any]:
    """Find the closest physically collision-free table-edge docking point to an object!

    Unlike transit navigation (which keeps 0.65-0.90 m around furniture), table-edge docking
    places G1's pelvis cleanly at `clr >= 0.24 m` (pelvis radius ~0.16 m -> >= 8 cm leg clearance!)
    so the arms (`0.47-0.55 m` reach) physically reach the object on the tabletop!
    """
    ox, oy, oz = float(obj_center[0]), float(obj_center[1]), float(obj_center[2])
    candidates = []
    for ang in np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False):
        for r in np.linspace(0.32, 1.35, 56):
            px, py = ox + r * math.cos(ang), oy + r * math.sin(ang)
            clr, _, _ = esdf_map.query(px, py)
            if clr >= min_pelvis_clr_m:
                # Verify a clear staging point 0.50 m further back so robot can walk into dock!
                sx, sy = ox + (r + 0.45) * math.cos(ang), oy + (r + 0.45) * math.sin(ang)
                sclr, _, _ = esdf_map.query(sx, sy)
                if sclr >= 0.36:
                    # Slight tie-break toward prefer_from_xy when distances are close
                    d_pref = float(math.hypot(px - prefer_from_xy[0], py - prefer_from_xy[1])) if prefer_from_xy is not None else 0.0
                    score = r + 0.015 * d_pref - 0.06 * min(clr, 0.45)
                    candidates.append((score, r, clr, [round(px, 3), round(py, 3)], math.atan2(oy - py, ox - px)))
                break

    if not candidates:
        return {"reachable_for_true_contact": False, "dock_dist_m": 9.9, "dock_xy": [ox, oy], "dock_yaw": 0.0, "reason": "NO_FREE_DOCK_SIDE"}

    candidates.sort(key=lambda c: c[0])
    _, best_r, best_clr, best_xy, best_yaw = candidates[0]
    # G1 29-DoF true physical palm reach from upright pelvis: <= 0.52 m horizontal, z in [0.68, 1.34] m!
    ok_reach = (best_r <= 0.52) and (0.68 <= oz <= 1.34)
    reason = "OK" if ok_reach else (f"TOO_FAR_FROM_EDGE_{best_r:.2f}m_GT_0.52m" if best_r > 0.52 else f"HEIGHT_OUT_OF_RANGE_{oz:.2f}m")
    return {
        "reachable_for_true_contact": bool(ok_reach),
        "dock_dist_m": round(float(best_r), 3),
        "dock_esdf_clr_m": round(float(best_clr), 3),
        "dock_xy": best_xy,
        "dock_yaw": round(float(best_yaw), 4),
        "reason": reason,
    }


def solve_dexgrasp_inspire(
    g1_inspire_xml: str | Path,
    obj_stl: str | Path,
    obj_meta: dict[str, Any],
    dock_info: dict[str, Any],
    table_z: float,
    grasp_mode: str = "auto",
    hand: str = "right",
    n_seeds: int = 36,
    n_iters: int = 120,
    device: str = "cpu",
) -> DexGraspSolution:
    """Solve DexGraspAnything physics-guided 6-DoF wrist + Inspire 5-Finger grasp pose!

    Supports both:
      - `single_hand_pinch`: Right or Left Inspire 5-finger thumb-vs-4-finger pinch/wrap (narrow bottles, sculptures, cups)
      - `bimanual_power_wrap`: Symmetric Left + Right Inspire 5-finger antipodal wrap (vases, decanters, bowls, boxes)
    """
    dev = torch.device(device)
    obj_c_np = np.asarray(obj_meta["center"], dtype=np.float32)
    obj_pts_np, obj_nrms_np, extents = sample_object_surface_cloud(obj_stl, obj_c_np, n_points=320)
    horiz_span = float(max(extents[0], extents[1]))

    if grasp_mode == "auto":
        # Inspire 5-finger real thumb-index max aperture is 9.2 cm -> <= 8.5 cm fits single-hand pinch!
        grasp_mode = "single_hand_pinch" if horiz_span <= 0.085 else "bimanual_power_wrap"
    if grasp_mode == "bimanual_power_wrap":
        hand = "both"

    obj_pts = torch.tensor(obj_pts_np, dtype=torch.float32, device=dev)
    obj_nrms = torch.tensor(obj_nrms_np, dtype=torch.float32, device=dev)
    obj_c = torch.tensor(obj_c_np, dtype=torch.float32, device=dev)

    dock_yaw = float(dock_info["dock_yaw"])
    fwd_w = np.array([math.cos(dock_yaw), math.sin(dock_yaw), 0.0], dtype=np.float32)
    left_w = np.array([-math.sin(dock_yaw), math.cos(dock_yaw), 0.0], dtype=np.float32)
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    # Open finger baseline (12 actuated Inspire DoFs: L6 + R6)
    open_6 = np.array([0.55, 0.05, 0.08, 0.08, 0.08, 0.08], dtype=np.float32)

    def _build_side_wrist_rot(side: str, approach_fwd: np.ndarray, side_inward: np.ndarray) -> np.ndarray:
        """Build natural Inspire wrist rotation matrix where:
           - local `-X` = palmar inward normal -> points along `side_inward`
           - local `-Y` = fingers pointing forward -> points along `approach_fwd`
        """
        x_col = -side_inward / (np.linalg.norm(side_inward) + 1e-8)
        y_col = -approach_fwd / (np.linalg.norm(approach_fwd) + 1e-8)
        y_col = y_col - np.dot(y_col, x_col) * x_col
        y_col /= (np.linalg.norm(y_col) + 1e-8)
        z_col = np.cross(x_col, y_col)
        return np.stack([x_col, y_col, z_col], axis=-1).astype(np.float32)

    torch.manual_seed(42)

    if grasp_mode == "single_hand_pinch":
        side = "L" if hand == "left" else "R"
        fk = DifferentiableInspireHandFK(g1_inspire_xml, side=side, device=device)

        # Initialize K seeds approaching from the robot's docking side with slight azimuth/height diversity
        inward_base = (-left_w) if side == "L" else (+left_w)
        init_pos = np.zeros((n_seeds, 3), dtype=np.float32)
        init_R = np.zeros((n_seeds, 3, 3), dtype=np.float32)
        for k in range(n_seeds):
            az = (k / max(1, n_seeds - 1) - 0.5) * 0.65  # +/- 18 deg around robot approach direction
            ca, sa = math.cos(az), math.sin(az)
            app_f = ca * fwd_w + sa * left_w
            inw = (-left_w * ca + fwd_w * sa) if side == "L" else (left_w * ca - fwd_w * sa)
            R0 = _build_side_wrist_rot(side, app_f, inw)
            # Place wrist so palm_site (local [-0.024, -0.088, 0]) sits just outside object side!
            r_rad = 0.5 * horiz_span + 0.026 + (k % 3) * 0.008
            z_off = ((k % 5) - 2) * 0.012
            palm_tgt = obj_c_np - inw * r_rad + np.array([0.0, 0.0, z_off], dtype=np.float32)
            # Ensure palm_tgt stays comfortably above table!
            palm_tgt[2] = max(palm_tgt[2], table_z + 0.055)
            init_pos[k] = palm_tgt - R0 @ np.array([-0.024, -0.088, 0.0], dtype=np.float32)
            init_R[k] = R0

        t_var = torch.tensor(init_pos, dtype=torch.float32, device=dev, requires_grad=True)
        r6_var = _mat_to_rot6d_torch(torch.tensor(init_R, dtype=torch.float32, device=dev)).detach().requires_grad_(True)
        q6_init = np.tile(np.array([0.95, 0.32, 0.88, 0.92, 0.92, 0.88], dtype=np.float32), (n_seeds, 1))
        q6_var = torch.tensor(q6_init, dtype=torch.float32, device=dev, requires_grad=True)

        opt = torch.optim.Adam([
            {"params": [t_var], "lr": 0.004},
            {"params": [r6_var], "lr": 0.015},
            {"params": [q6_var], "lr": 0.030},
        ])
        for it in range(n_iters):
            opt.zero_grad()
            R_mat = _rot6d_to_mat_torch(r6_var)
            q6_c = torch.clamp(q6_var, fk.act_lo_t, fk.act_hi_t)
            out = fk.forward(t_var, R_mat, q6_c)
            L = _dexgrasp_physics_losses(out, obj_pts, obj_nrms, obj_c, table_z)
            # Thumb-vs-4-finger antipodal opposition around object CoM!
            t_tip = out["tip_pts"]["thumb"]
            f4_mean = 0.25 * (out["tip_pts"]["index"] + out["tip_pts"]["middle"] + out["tip_pts"]["ring"] + out["tip_pts"]["pinky"])
            mid_pinch = 0.5 * (t_tip + f4_mean)
            fc_loss = ((mid_pinch - obj_c.view(1, 3)).pow(2).sum(dim=-1))
            # Keep wrist pointing gently from docking side (IK friendliness!)
            ik_prior = ((out["palm_center"] - torch.tensor(init_pos, device=dev) - torch.einsum("bij,j->bi", R_mat, torch.tensor([-0.024, -0.088, 0.0], device=dev))).pow(2).sum(dim=-1))
            energy = 12.0 * L["spf"] + 60.0 * L["erf"] + 18.0 * L["srf"] + 80.0 * L["table"] + 2.5 * L["align"] + 6.0 * fc_loss + 0.5 * ik_prior
            energy.sum().backward()
            opt.step()
            with torch.no_grad():
                q6_var.clamp_(fk.act_lo_t, fk.act_hi_t)

        with torch.no_grad():
            R_mat = _rot6d_to_mat_torch(r6_var)
            q6_c = torch.clamp(q6_var, fk.act_lo_t, fk.act_hi_t)
            out = fk.forward(t_var, R_mat, q6_c)
            L = _dexgrasp_physics_losses(out, obj_pts, obj_nrms, obj_c, table_z)
            t_tip = out["tip_pts"]["thumb"]
            f4_mean = 0.25 * (out["tip_pts"]["index"] + out["tip_pts"]["middle"] + out["tip_pts"]["ring"] + out["tip_pts"]["pinky"])
            fc_dist = torch.linalg.norm(0.5 * (t_tip + f4_mean) - obj_c.view(1, 3), dim=-1)
            score = 12.0 * L["spf"] + 80.0 * L["erf"] + 20.0 * L["srf"] + 120.0 * L["table"] + 4.0 * fc_dist
            best_i = int(torch.argmin(score).item())

            w_pos = t_var[best_i].cpu().numpy()
            w_rot = R_mat[best_i].cpu().numpy()
            p_con = out["palm_center"][best_i].cpu().numpy()
            p_nrm = out["palm_normal"][best_i].cpu().numpy()
            # Pre-grasp backs off 9 cm along outward palm normal (and slightly upward for table safety!)
            p_pre = p_con - 0.09 * p_nrm + np.array([0.0, 0.0, 0.02], dtype=np.float32)
            q6_best = q6_c[best_i].cpu().numpy()
            q6_sq = np.clip(q6_best + np.array([0.12, 0.14, 0.28, 0.28, 0.28, 0.28], dtype=np.float32), fk.act_lo, fk.act_hi)

            q12_open = np.concatenate([open_6, open_6]).tolist()
            q12_con = np.concatenate([q6_best, open_6]).tolist() if side == "L" else np.concatenate([open_6, q6_best]).tolist()
            q12_sq = np.concatenate([q6_sq, open_6]).tolist() if side == "L" else np.concatenate([open_6, q6_sq]).tolist()
            fc_score = float(np.clip(1.0 - float(fc_dist[best_i].item()) / 0.12, 0.0, 1.0))

            return DexGraspSolution(
                object_id=obj_meta["id"],
                grasp_mode="single_hand_pinch",
                hand="left" if side == "L" else "right",
                dock_xy=list(dock_info["dock_xy"]),
                dock_yaw=float(dock_info["dock_yaw"]),
                dock_dist_m=float(dock_info["dock_dist_m"]),
                right_wrist_pos=w_pos.round(4).tolist() if side == "R" else None,
                right_wrist_rot=np.round(w_rot, 4).tolist() if side == "R" else None,
                right_palm_contact=p_con.round(4).tolist() if side == "R" else None,
                right_palm_pregrasp=p_pre.round(4).tolist() if side == "R" else None,
                left_wrist_pos=w_pos.round(4).tolist() if side == "L" else None,
                left_wrist_rot=np.round(w_rot, 4).tolist() if side == "L" else None,
                left_palm_contact=p_con.round(4).tolist() if side == "L" else None,
                left_palm_pregrasp=p_pre.round(4).tolist() if side == "L" else None,
                finger_q12_open=[round(v, 3) for v in q12_open],
                finger_q12_contact=[round(v, 3) for v in q12_con],
                finger_q12_squeeze=[round(v, 3) for v in q12_sq],
                spf_mean_mm=round(float(L["spf_mean_mm"][best_i].item()), 2),
                erf_max_pen_mm=round(float(L["erf_max_pen_mm"][best_i].item()), 2),
                srf_min_dist_mm=round(float(L["srf_min_dist_mm"][best_i].item()), 2),
                table_clearance_cm=round(float(L["table_clr_cm"][best_i].item()), 2),
                force_closure_score=round(fc_score, 3),
                total_energy=round(float(score[best_i].item()), 4),
            )

    # BIMANUAL POWER WRAP: Simultaneous Left + Right Inspire 5-Finger SPF + ERF + SRF + Antipodal Force-Closure!
    fk_L = DifferentiableInspireHandFK(g1_inspire_xml, side="L", device=device)
    fk_R = DifferentiableInspireHandFK(g1_inspire_xml, side="R", device=device)
    # Lateral radius along robot's left/right axis (`left_w`)
    half_lat = 0.5 * float(np.abs(obj_pts_np @ left_w - np.dot(obj_c_np, left_w)).max() * 2.0)
    half_lat = max(half_lat, 0.055)

    init_pL, init_pR = np.zeros((n_seeds, 3), np.float32), np.zeros((n_seeds, 3), np.float32)
    init_RL, init_RR = np.zeros((n_seeds, 3, 3), np.float32), np.zeros((n_seeds, 3, 3), np.float32)
    for k in range(n_seeds):
        az = (k / max(1, n_seeds - 1) - 0.5) * 0.35
        ca, sa = math.cos(az), math.sin(az)
        app_f = ca * fwd_w + sa * left_w
        lat_u = -sa * fwd_w + ca * left_w
        RL0 = _build_side_wrist_rot("L", app_f, -lat_u)  # Left palm normal faces `-lat_u` (inward right!)
        RR0 = _build_side_wrist_rot("R", app_f, +lat_u)  # Right palm normal faces `+lat_u` (inward left!)
        z_off = ((k % 5) - 2) * 0.015
        f_off = ((k % 3) - 1) * 0.015
        pad_r = half_lat + 0.020
        pL_tgt = obj_c_np + lat_u * pad_r + app_f * f_off + np.array([0.0, 0.0, z_off], np.float32)
        pR_tgt = obj_c_np - lat_u * pad_r + app_f * f_off + np.array([0.0, 0.0, z_off], np.float32)
        pL_tgt[2] = max(pL_tgt[2], table_z + 0.065)
        pR_tgt[2] = max(pR_tgt[2], table_z + 0.065)
        init_pL[k] = pL_tgt - RL0 @ np.array([-0.024, -0.088, 0.0], np.float32)
        init_pR[k] = pR_tgt - RR0 @ np.array([-0.024, -0.088, 0.0], np.float32)
        init_RL[k], init_RR[k] = RL0, RR0

    tL = torch.tensor(init_pL, device=dev, requires_grad=True)
    tR = torch.tensor(init_pR, device=dev, requires_grad=True)
    r6L = _mat_to_rot6d_torch(torch.tensor(init_RL, device=dev)).detach().requires_grad_(True)
    r6R = _mat_to_rot6d_torch(torch.tensor(init_RR, device=dev)).detach().requires_grad_(True)
    q_init = np.tile(np.array([0.95, 0.35, 0.95, 1.00, 1.00, 0.95], dtype=np.float32), (n_seeds, 1))
    qL = torch.tensor(q_init, device=dev, requires_grad=True)
    qR = torch.tensor(q_init, device=dev, requires_grad=True)

    # Keep wrists oriented cleanly for natural G1 7-DoF arm IK reachability from `dock_xy`!
    RL0_ref = torch.tensor(init_RL, device=dev)
    RR0_ref = torch.tensor(init_RR, device=dev)
    dock_sh_L = torch.tensor([float(dock_info["dock_xy"][0]) + 0.10 * left_w[0], float(dock_info["dock_xy"][1]) + 0.10 * left_w[1], 1.09], dtype=torch.float32, device=dev)
    dock_sh_R = torch.tensor([float(dock_info["dock_xy"][0]) - 0.10 * left_w[0], float(dock_info["dock_xy"][1]) - 0.10 * left_w[1], 1.09], dtype=torch.float32, device=dev)

    opt = torch.optim.Adam([
        {"params": [tL, tR], "lr": 0.004},
        {"params": [r6L, r6R], "lr": 0.010},
        {"params": [qL, qR], "lr": 0.030},
    ])
    for _ in range(n_iters):
        opt.zero_grad()
        RL, RR = _rot6d_to_mat_torch(r6L), _rot6d_to_mat_torch(r6R)
        qLc, qRc = torch.clamp(qL, fk_L.act_lo_t, fk_L.act_hi_t), torch.clamp(qR, fk_R.act_lo_t, fk_R.act_hi_t)
        oL, oR = fk_L.forward(tL, RL, qLc), fk_R.forward(tR, RR, qRc)
        LL = _dexgrasp_physics_losses(oL, obj_pts, obj_nrms, obj_c, table_z)
        LR = _dexgrasp_physics_losses(oR, obj_pts, obj_nrms, obj_c, table_z)
        # Bimanual antipodal opposition: L & R palm normals strictly oppose & midpoint = obj_center!
        anti_n = (1.0 + (oL["palm_normal"] * oR["palm_normal"]).sum(dim=-1)).pow(2)
        mid_err = (0.5 * (oL["palm_center"] + oR["palm_center"]) - obj_c.view(1, 3)).pow(2).sum(dim=-1)
        # Inter-hand repulsion (avoid L fingers clipping R fingers!)
        d_lr = torch.cdist(oL["inner_pts"], oR["inner_pts"])
        inter_pen = torch.relu(0.025 - d_lr).pow(2).sum(dim=(-1, -2))
        # G1 7-DoF Arm Reachability & Natural Wrist Orientation Regularizer (0.48 m incl. gentle 0.12 rad waist lean!)
        reach_L = torch.relu(torch.linalg.norm(oL["palm_center"] - dock_sh_L.view(1, 3), dim=-1) - 0.48).pow(2)
        reach_R = torch.relu(torch.linalg.norm(oR["palm_center"] - dock_sh_R.view(1, 3), dim=-1) - 0.48).pow(2)
        rot_reg = (RL - RL0_ref).pow(2).mean(dim=(-1, -2)) + (RR - RR0_ref).pow(2).mean(dim=(-1, -2))
        energy = (
            16.0 * (LL["spf"] + LR["spf"])
            + 65.0 * (LL["erf"] + LR["erf"])
            + 18.0 * (LL["srf"] + LR["srf"])
            + 80.0 * (LL["table"] + LR["table"])
            + 3.0 * (LL["align"] + LR["align"])
            + 6.0 * anti_n + 10.0 * mid_err + 40.0 * inter_pen
            + 30.0 * (reach_L + reach_R) + 1.8 * rot_reg
        )
        energy.sum().backward()
        opt.step()
        with torch.no_grad():
            qL.clamp_(fk_L.act_lo_t, fk_L.act_hi_t)
            qR.clamp_(fk_R.act_lo_t, fk_R.act_hi_t)

    with torch.no_grad():
        RL, RR = _rot6d_to_mat_torch(r6L), _rot6d_to_mat_torch(r6R)
        qLc, qRc = torch.clamp(qL, fk_L.act_lo_t, fk_L.act_hi_t), torch.clamp(qR, fk_R.act_lo_t, fk_R.act_hi_t)
        oL, oR = fk_L.forward(tL, RL, qLc), fk_R.forward(tR, RR, qRc)
        LL = _dexgrasp_physics_losses(oL, obj_pts, obj_nrms, obj_c, table_z)
        LR = _dexgrasp_physics_losses(oR, obj_pts, obj_nrms, obj_c, table_z)
        anti_cos = -(oL["palm_normal"] * oR["palm_normal"]).sum(dim=-1)
        mid_d = torch.linalg.norm(0.5 * (oL["palm_center"] + oR["palm_center"]) - obj_c.view(1, 3), dim=-1)
        reach_pen = torch.relu(torch.linalg.norm(oL["palm_center"] - dock_sh_L.view(1, 3), dim=-1) - 0.49) + torch.relu(torch.linalg.norm(oR["palm_center"] - dock_sh_R.view(1, 3), dim=-1) - 0.49)
        score = 16.0 * (LL["spf"] + LR["spf"]) + 85.0 * (LL["erf"] + LR["erf"]) + 20.0 * (LL["srf"] + LR["srf"]) + 120.0 * (LL["table"] + LR["table"]) + 6.0 * mid_d + 20.0 * reach_pen
        bi = int(torch.argmin(score).item())

        pLc, pRc = oL["palm_center"][bi].cpu().numpy(), oR["palm_center"][bi].cpu().numpy()
        nLc, nRc = oL["palm_normal"][bi].cpu().numpy(), oR["palm_normal"][bi].cpu().numpy()
        pL_pre = pLc - 0.085 * nLc + np.array([0.0, 0.0, 0.02], np.float32)
        pR_pre = pRc - 0.085 * nRc + np.array([0.0, 0.0, 0.02], np.float32)
        qLb, qRb = qLc[bi].cpu().numpy(), qRc[bi].cpu().numpy()
        sq_add = np.array([0.12, 0.14, 0.25, 0.25, 0.25, 0.25], np.float32)
        qL_sq = np.clip(qLb + sq_add, fk_L.act_lo, fk_L.act_hi)
        qR_sq = np.clip(qRb + sq_add, fk_R.act_lo, fk_R.act_hi)
        fc_score = float(np.clip(0.5 * (float(anti_cos[bi].item()) + 1.0) * (1.0 - float(mid_d[bi].item()) / 0.14), 0.0, 1.0))

        return DexGraspSolution(
            object_id=obj_meta["id"],
            grasp_mode="bimanual_power_wrap",
            hand="both",
            dock_xy=list(dock_info["dock_xy"]),
            dock_yaw=float(dock_info["dock_yaw"]),
            dock_dist_m=float(dock_info["dock_dist_m"]),
            right_wrist_pos=tR[bi].cpu().numpy().round(4).tolist(),
            right_wrist_rot=np.round(RR[bi].cpu().numpy(), 4).tolist(),
            right_palm_contact=pRc.round(4).tolist(),
            right_palm_pregrasp=pR_pre.round(4).tolist(),
            left_wrist_pos=tL[bi].cpu().numpy().round(4).tolist(),
            left_wrist_rot=np.round(RL[bi].cpu().numpy(), 4).tolist(),
            left_palm_contact=pLc.round(4).tolist(),
            left_palm_pregrasp=pL_pre.round(4).tolist(),
            finger_q12_open=[round(v, 3) for v in np.concatenate([open_6, open_6]).tolist()],
            finger_q12_contact=[round(v, 3) for v in np.concatenate([qLb, qRb]).tolist()],
            finger_q12_squeeze=[round(v, 3) for v in np.concatenate([qL_sq, qR_sq]).tolist()],
            spf_mean_mm=round(0.5 * float(LL["spf_mean_mm"][bi].item() + LR["spf_mean_mm"][bi].item()), 2),
            erf_max_pen_mm=round(max(float(LL["erf_max_pen_mm"][bi].item()), float(LR["erf_max_pen_mm"][bi].item())), 2),
            srf_min_dist_mm=round(min(float(LL["srf_min_dist_mm"][bi].item()), float(LR["srf_min_dist_mm"][bi].item())), 2),
            table_clearance_cm=round(min(float(LL["table_clr_cm"][bi].item()), float(LR["table_clr_cm"][bi].item())), 2),
            force_closure_score=round(fc_score, 3),
            total_energy=round(float(score[bi].item()), 4),
        )


def audit_scene_grasp_affordances(
    compiled_dir: str | Path,
    esdf_map: Any,
) -> dict[str, dict[str, Any]]:
    """Pre-compute physical docking reachability & grasp-mode affordances for the LLM planner!

    Injected straight into `LLMTaskGraphPlanner` so the LLM knows WHICH objects are genuinely
    within G1's physical arm reach (`<= 0.52 m`) vs blocked by armchairs (`> 0.52 m`), and
    which grasp primitive (`single_hand_pinch` vs `bimanual_power_wrap`) fits each object!
    """
    cdir = Path(compiled_dir)
    scene = json.loads((cdir / "compiled_scene.json").read_text())
    affordances: dict[str, dict[str, Any]] = {}
    for o in scene.get("interactive_objects", []):
        dock = compute_table_edge_dock(esdf_map, np.asarray(o["center"], dtype=np.float32))
        horiz = max(float(o["size_m"][0]), float(o["size_m"][1]))
        rec_mode = "single_hand_pinch" if horiz <= 0.085 else "bimanual_power_wrap"
        rec_hand = "right" if rec_mode == "single_hand_pinch" else "both"
        affordances[o["id"]] = {
            "object_id": o["id"],
            "category": o["category"],
            "size_m": [round(float(v), 3) for v in o["size_m"]],
            "reachable_for_true_contact": dock["reachable_for_true_contact"],
            "dock_dist_m": dock["dock_dist_m"],
            "dock_xy": dock["dock_xy"],
            "dock_yaw": dock["dock_yaw"],
            "recommended_grasp_mode": rec_mode,
            "recommended_hand": rec_hand,
            "feasible_modes": ["single_hand_pinch", "bimanual_power_wrap"] if horiz <= 0.13 else ["bimanual_power_wrap"],
            "reach_status": dock["reason"],
        }
    return affordances


if __name__ == "__main__":
    import argparse, sys

    ap = argparse.ArgumentParser(description="Test DexGraspAnything SPF/ERF/SRF Inspire 5-Finger Solver")
    ap.add_argument("--g1_xml", required=True)
    ap.add_argument("--compiled_scene", required=True)
    ap.add_argument("--object_id", default="ai55_002_prop_170")
    ap.add_argument("--mode", default="auto")
    args = ap.parse_args()

    cdir = Path(args.compiled_scene)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from w16_open_scene_agent import ESDFMap

    em = ESDFMap(cdir)
    sc = json.loads((cdir / "compiled_scene.json").read_text())
    obj = next(o for o in sc["interactive_objects"] if o["id"] == args.object_id)
    dock = compute_table_edge_dock(em, np.asarray(obj["center"], dtype=np.float32))
    sol = solve_dexgrasp_inspire(args.g1_xml, cdir / obj["stl"], obj, dock, table_z=float(obj["z_min"]), grasp_mode=args.mode)
    print(json.dumps(asdict(sol), indent=2, ensure_ascii=False))
