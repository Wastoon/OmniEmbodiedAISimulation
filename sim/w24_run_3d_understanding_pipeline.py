"""Week 24: End-to-End Frame-Wise Sensor-Driven 3D Scene Understanding Pipeline!

Runs Stages 1-4 (ZERO simulator object `xpos` privilege!) across our multi-scene PBR dataset:
  - Stage 1: Pixel-level 3D instance reconstruction (BBox x Seg/Depth -> 3D Point Cloud -> PCA 3D OBB
             -> World Normal surface classification -> RGB dominant color -> Dominant Plane extraction)
  - Stage 2: Multi-Frame 3D Tracking, Voxel Point-Cloud Fusion & Dynamic-vs-Static Separation
  - Stage 3: Strictly Visible-Only 3D Scene Graph & Deterministic 3D Spatial QA Generation
  - Stage 4: Pluggable Grounded Captioner (`--vlm_backend qwen25vl | gemini | geometry_only`) + Hard Verifier

Outputs:
  1. `understanding_3d.jsonl` per episode inside LeRobot v2 annotations tree
  2. Interactive 3D Scene Understanding Rerun `.rrd` files (`docs/lerobot_v2_w24_3d_understanding/`)
     showing reconstructed colored 3D point clouds, fitted 3D OBBs, Normal support planes, 3D Scene Graph & QAs!
  3. 3-Scene Visual Proof Panel (`assets/w24_framewise_3d_understanding_showcase.png`)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import numpy as np
import rerun as rr
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "sim"))

from w17_export_lerobot_dataset import G1_29_INSPIRE_BONES, _colorize_normal, _get_font
from w24_sensor_3d_understanding import (
    MultiFrame3DTracker,
    build_visible_3d_scene_graph,
    derive_deterministic_spatial_qa,
    fisheye_equidistant_rays_local,
    reconstruct_frame_3d_instances,
)
from w24_vlm_3d_captioner import PluggableVLM3DCaptioner, render_som_image


SCENE_DISPLAY = {
    "ai55_002_lounge_v2": "AI55_002 Wine Lounge",
    "ai043_kitchen_v2": "AI043_001 Nordic Kitchen",
    "usd_3fo4_studio_v2": "3FO4K5IX34GN OpenUSD Studio",
}


def _yaw_to_quat_xyzw(yaw: float) -> list[float]:
    return [0.0, 0.0, float(math.sin(0.5 * yaw)), float(math.cos(0.5 * yaw))]


def _obb_corners_xy(center_xy: np.ndarray, l: float, w: float, yaw: float) -> np.ndarray:
    hl, hw = 0.5 * l, 0.5 * w
    local = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]], dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ R.T + center_xy[None, :]


def _render_bev_panel(
    robot_pos: np.ndarray,
    robot_yaw: float,
    traj_xy: np.ndarray,
    planes: list[dict[str, Any]],
    visible_objs: list[dict[str, Any]],
    scene_graph: dict[str, Any],
    scene_title: str,
    width_px: int = 440,
    height_px: int = 384,
) -> Image.Image:
    """Render metric Top-Down Bird's-Eye-View (BEV) of reconstructed 3D point clouds, OBBs, planes & scene graph."""
    dpi = 100
    fig, ax = plt.subplots(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    fig.patch.set_facecolor("#0f131c")
    ax.set_facecolor("#141926")

    # Center BEV tightly around robot & visible reconstructed objects
    xs = [float(robot_pos[0])]
    ys = [float(robot_pos[1])]
    for o in visible_objs:
        xs.append(float(o["center_world_m"][0]))
        ys.append(float(o["center_world_m"][1]))
    cx, cy = float(np.mean(xs)), float(np.mean(ys))
    span = max(2.4, max(max(xs) - min(xs), max(ys) - min(ys)) * 0.72 + 1.1)

    # 1. Draw Normal-extracted elevated horizontal planes
    for pl in planes:
        if pl["plane_type"] == "floor":
            continue
        x0, y0 = pl["xy_min_m"]
        x1, y1 = pl["xy_max_m"]
        poly = MplPolygon([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], closed=True, facecolor="#26466d", edgecolor="#5cb8ff", alpha=0.35, lw=1.2, ls="--")
        ax.add_patch(poly)
        ax.text(0.5 * (x0 + x1), 0.5 * (y0 + y1), f"{pl['plane_id']}\nz={pl['z_m']:.2f}m", color="#9ad6ff", fontsize=6.5, ha="center", va="center")

    # 2. Robot trajectory & current ego pose arrow
    ax.plot(traj_xy[:, 0], traj_xy[:, 1], color="#28eba8", lw=1.4, alpha=0.65, label="Robot Ego Path")
    ax.scatter([robot_pos[0]], [robot_pos[1]], c="#28eba8", s=65, zorder=8, edgecolors="white", lw=1.0)
    ax.arrow(robot_pos[0], robot_pos[1], 0.55 * math.cos(robot_yaw), 0.55 * math.sin(robot_yaw), head_width=0.14, head_length=0.14, fc="#28eba8", ec="white", zorder=9)

    # 3. Reconstructed 3D point clouds & fitted 3D OBB footprints
    palette = ["#ff4876", "#40e0ff", "#78f58c", "#ffc340", "#c482ff", "#ff8040"]
    obj_by_tag = {}
    for o in visible_objs:
        sid = int(o["som_id"])
        is_dyn = (o.get("motion_status") == "dynamic_manipulated")
        col = "#ff325f" if is_dyn else palette[sid % len(palette)]
        pts = o.get("_pts_world_sample")
        if pts is not None and len(pts) > 0:
            ax.scatter(pts[:, 0], pts[:, 1], c=col, s=4.5, alpha=0.55, zorder=5)
        cw = np.array(o["center_world_m"], dtype=np.float64)
        l, w, h = o["fused_size_lwh_m"]
        corners = _obb_corners_xy(cw[:2], l, w, float(o["yaw_world_rad"]))
        poly = MplPolygon(corners, closed=True, facecolor=col, edgecolor="white" if is_dyn else col, alpha=0.28, lw=1.8 if is_dyn else 1.3, zorder=6)
        ax.add_patch(poly)
        tag = f"[{sid}] {o['label']}" + ("*" if is_dyn else "")
        ax.text(cw[0], cw[1] + 0.08, f"{tag}\n({o['dist_cam_m']:.1f}m)", color="white", fontsize=6.5, ha="center", va="bottom", zorder=10, bbox=dict(facecolor="#0c1018", alpha=0.72, edgecolor="none", pad=1.0))
        obj_by_tag[f"[{sid}]{o['label']}"] = cw[:2]

    # 4. Pairwise 3D Scene Graph topology edges
    for r in scene_graph["relations"]:
        if r["predicate"] in ("on_top_of", "next_to", "in_front_of"):
            a, b = obj_by_tag.get(r["subject"]), obj_by_tag.get(r["object"])
            if a is not None and b is not None:
                ax.plot([a[0], b[0]], [a[1], b[1]], color="#ffd166", lw=1.0, ls=":", alpha=0.75, zorder=4)

    ax.set_xlim(cx - span, cx + span)
    ax.set_ylim(cy - span, cy + span)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="#253048", ls="-", lw=0.5, alpha=0.6)
    ax.tick_params(colors="#9fb0cc", labelsize=7)
    ax.set_title(f"3. Sensor-Reconstructed 3D Point Clouds + OBBs ({scene_title})", color="#80f0c8", fontsize=8.5, pad=4)
    ax.set_xlabel("World X (m)", color="#9fb0cc", fontsize=7.5)
    ax.set_ylabel("World Y (m)", color="#9fb0cc", fontsize=7.5)
    fig.tight_layout(pad=0.6)

    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return Image.fromarray(arr).resize((width_px, height_px))


def _compose_scene_hero_row(
    scene_title: str,
    episode_id: str,
    ts: float,
    rgb: np.ndarray,
    nrm_world: np.ndarray,
    visible_objs: list[dict[str, Any]],
    planes: list[dict[str, Any]],
    scene_graph: dict[str, Any],
    caption_res: dict[str, Any],
    qa_pairs: list[dict[str, Any]],
    robot_pos: np.ndarray,
    robot_yaw: float,
    traj_xy: np.ndarray,
) -> Image.Image:
    """Compose a 1280x500 horizontal hero strip for one scene: SoM Fisheye | World Normals | Metric 3D BEV + Caption/QA."""
    canvas = Image.new("RGB", (1280, 504), (13, 17, 25))
    dr = ImageDraw.Draw(canvas)
    font_sm, font_md = _get_font(12), _get_font(14)

    som_im = render_som_image(rgb, visible_objs).resize((384, 384))
    nrm_im = Image.fromarray(_colorize_normal(nrm_world.astype(np.float32))).resize((384, 384))
    bev_im = _render_bev_panel(robot_pos, robot_yaw, traj_xy, planes, visible_objs, scene_graph, scene_title, width_px=512, height_px=384)

    canvas.paste(som_im, (0, 24))
    canvas.paste(nrm_im, (384, 24))
    canvas.paste(bev_im, (768, 24))

    dr.rectangle([0, 0, 384, 24], fill=(10, 14, 22))
    dr.text((8, 5), f"1. 160-deg PBR Fisheye + Set-of-Mark ({len(visible_objs)} vis 3D objs)", fill=(100, 225, 255), font=font_sm)
    dr.rectangle([384, 0, 768, 24], fill=(10, 14, 22))
    dr.text((392, 5), f"2. World Surface Normals (Blue=+Z Support Planes: {len(planes)})", fill=(160, 220, 255), font=font_sm)
    dr.rectangle([768, 0, 1280, 24], fill=(10, 14, 22))
    dr.text((776, 5), f"3. Pure-Sensor 3D Point Clouds, PCA OBBs & Scene Graph | t={ts:.1f}s", fill=(120, 245, 195), font=font_sm)

    # Bottom caption + QA strip (cleanly sized so zero characters clip at 1280px!)
    dr.rectangle([0, 408, 1280, 504], fill=(10, 13, 20), outline=(48, 64, 96))
    ver = caption_res["verifier_audit"]
    hdr = f"[{scene_title} | {episode_id}] ZERO-PRIVILEGE 3D CAPTION ({caption_res['vlm_backend']} | verified={ver['passed']} | QA={len(qa_pairs)}):"
    dr.text((10, 412), hdr, fill=(110, 245, 200), font=font_sm)
    # Show the object-grounded 3D description part cleanly
    en_s = caption_res["caption_en"]
    en_focus = en_s[en_s.find("Visible 3D"):] if "Visible 3D" in en_s else en_s
    dr.text((10, 431), en_focus[:114] + ("..." if len(en_focus) > 114 else ""), fill=(235, 242, 252), font=font_sm)
    zh_s = caption_res["caption_zh"]
    zh_focus = zh_s[zh_s.find("160°"):] if "160°" in zh_s else zh_s
    dr.text((10, 451), zh_focus[:66] + ("..." if len(zh_focus) > 66 else ""), fill=(255, 225, 145), font=font_sm)
    if qa_pairs:
        q0 = qa_pairs[0]
        qa_line = f"3D-QA: {q0['answer_en']}"
        dr.text((10, 473), qa_line[:114] + ("..." if len(qa_line) > 114 else ""), fill=(165, 215, 255), font=font_sm)
    return canvas


def process_episode_3d_understanding(
    ep_idx: int,
    spec: dict[str, Any],
    captioner: PluggableVLM3DCaptioner,
    out_jsonl: Path,
    out_rrd: Path | None = None,
    rrd_jpeg_q: int = 62,
) -> tuple[dict[str, Any], Image.Image | None]:
    """Run Stages 1-4 on one episode purely from onboard sensor streams (ZERO simulator object xpos!)."""
    t0 = time.perf_counter()
    rdir = Path(spec["sapien_render_dir"]).expanduser().resolve()
    rmeta = json.loads((rdir / "render_metadata.json").read_text())
    seg_pal = json.loads((rdir / "segmentation_palette.json").read_text()) if (rdir / "segmentation_palette.json").exists() else {}
    # ONLY identify robot's own URDF link seg IDs (self-body exclusion — ZERO scene object IDs used!)
    robot_seg_ids = {int(k) for k, v in seg_pal.items() if str(v.get("category", "")).lower() == "robot" or str(v.get("entity_id", "")).startswith("g1_")}

    # Load zero-privilege 2D detections from Stage 0 (`bboxes_2d.jsonl` or `vlm_zero_privilege_grounding.json`)
    if spec.get("bboxes_2d_jsonl") and Path(spec["bboxes_2d_jsonl"]).exists():
        b2d_rows = [json.loads(line) for line in Path(spec["bboxes_2d_jsonl"]).read_text().splitlines() if line.strip()]
        dets_by_kf = [r.get("zero_privilege_detections", []) for r in b2d_rows]
    elif (rdir / "vlm_zero_privilege_grounding.json").exists():
        dets_by_kf = [r.get("detections", []) for r in json.loads((rdir / "vlm_zero_privilege_grounding.json").read_text())]
    else:
        dets_by_kf = [[] for _ in rmeta["keyframe_indices"]]

    # Load ONLY robot onboard proprioception from trajectory (NEVER load `box_pos` / `all_dyn_pos`!)
    tr = np.load(spec["traj_npz"], allow_pickle=True)
    base_pos = tr["base_pos"].astype(np.float64)
    base_quat = tr["base_quat"].astype(np.float64)
    body_pos = tr["body_pos"].astype(np.float32)
    body_names = [str(x) for x in tr["body_names"]]
    phases = [str(x) for x in tr["phase_labels"]]
    holding = tr["holding_flag"].astype(np.int8)
    fing_ap = tr["finger_aperture_cm"].astype(np.float32)

    b2i = {n: i for i, n in enumerate(body_names)}
    lh_bi = b2i.get("left_wrist_yaw_link", b2i.get("L_hand_base_link", -1))
    rh_bi = b2i.get("right_wrist_yaw_link", b2i.get("R_hand_base_link", -1))

    kf_indices = rmeta["keyframe_indices"]
    head_cams = rmeta["cameras"]["head_fisheye"]
    rays_local, valid_fe, rr_fe = fisheye_equidistant_rays_local(384, 384, 160.0)
    tracker = MultiFrame3DTracker(voxel_size_m=0.025)

    scene_key = str(spec["scene_name"])
    scene_title = SCENE_DISPLAY.get(scene_key, scene_key)

    if out_rrd is not None:
        out_rrd.parent.mkdir(parents=True, exist_ok=True)
        rr.init(f"OmniEmbodiedAI_W24_3DUnderstanding_{spec['episode_id']}", spawn=False)
        rr.save(str(out_rrd))
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        rr.log("world/robot/ego_trajectory", rr.LineStrips3D([base_pos.tolist()], colors=[[40, 235, 175]], radii=[0.018]), static=True)

    bones = [(b2i[a], b2i[b]) for a, b in G1_29_INSPIRE_BONES if a in b2i and b in b2i]
    R_s2rdf = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float32)

    out_rows: list[dict[str, Any]] = []
    tot_vis_objs, tot_planes, tot_rels, tot_qas, tot_ver_pass, tot_vlm_pol = 0, 0, 0, 0, 0, 0
    best_hero_score = -1.0
    best_hero_img: Image.Image | None = None

    for ki, fi in enumerate(kf_indices):
        ts = float(fi) / 25.0
        rgb = np.asarray(Image.open(rdir / f"cameras/head_fisheye/rgb/frame_{ki:04d}.png").convert("RGB"))
        dep = np.load(rdir / f"cameras/head_fisheye/depth/frame_{ki:04d}.npy").astype(np.float32)
        flw = np.load(rdir / f"cameras/head_fisheye/flow/frame_{ki:04d}.npy").astype(np.float32)
        seg = np.load(rdir / f"cameras/head_fisheye/seg/frame_{ki:04d}.npy")

        cam_pos = np.array(head_cams[ki]["cam_pos_m"], dtype=np.float64)
        cam_R = np.array(head_cams[ki]["cam_R_c2w"], dtype=np.float64)

        # Robot onboard velocity estimate from ego pose finite difference (pure onboard odometry)
        fi_prev = max(0, fi - 5)
        dt_v = max(0.04, (fi - fi_prev) / 25.0)
        lin_spd = float(np.linalg.norm(base_pos[fi, :2] - base_pos[fi_prev, :2]) / dt_v)
        w, x, y, z = base_quat[fi]
        robot_yaw = float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))

        lh_pos = body_pos[fi, lh_bi].astype(np.float64) if lh_bi >= 0 else None
        rh_pos = body_pos[fi, rh_bi].astype(np.float64) if rh_bi >= 0 else None
        robot_state = {
            "base_pos_m": [round(float(v), 3) for v in base_pos[fi]],
            "yaw_rad": round(robot_yaw, 3),
            "lin_speed_mps": round(lin_spd, 3),
            "phase": phases[fi],
            "holding": bool(holding[fi] == 1),
            "finger_aperture_cm": round(float(fing_ap[fi]), 1),
        }

        # STAGE 1: Pixel-level 3D instance reconstruction + World Normal plane extraction
        vis_objs, planes, nrm_world = reconstruct_frame_3d_instances(
            rgb=rgb, depth_m=dep, flow_px=flw, seg=seg,
            bboxes_2d=dets_by_kf[ki] if ki < len(dets_by_kf) else [],
            cam_pos_m=cam_pos, cam_R_c2w=cam_R,
            robot_base_pos=base_pos[fi], robot_base_quat=base_quat[fi],
            rays_local=rays_local, valid_fisheye=valid_fe, fisheye_rr=rr_fe,
            robot_seg_ids=robot_seg_ids,
        )

        # STAGE 2: Multi-frame 3D tracking, voxel point-cloud fusion & dynamic-vs-static separation
        vis_objs = tracker.update(ki, vis_objs, left_hand_pos=lh_pos, right_hand_pos=rh_pos)

        # STAGE 3: Strictly visible-only 3D scene graph & deterministic 3D Spatial QA
        sg = build_visible_3d_scene_graph(fi, ki, ts, vis_objs, planes, robot_state)
        qa_pairs = derive_deterministic_spatial_qa(vis_objs, planes, sg, robot_state)

        # STAGE 4: Pluggable VLM Grounded Dense Captioner + Hard Geometric Verifier
        cap_res = captioner.caption_frame(scene_title, ts, rgb, vis_objs, planes, sg, robot_state)

        tot_vis_objs += len(vis_objs)
        tot_planes += len(planes)
        tot_rels += len(sg["relations"])
        tot_qas += len(qa_pairs)
        tot_ver_pass += int(bool(cap_res["verifier_audit"]["passed"]))
        tot_vlm_pol += int(bool(cap_res["vlm_polished"]))

        # Select richest frame for the visual proof panel
        score_h = len(vis_objs) * 2.0 + len(planes) * 1.5 + (3.0 if any(o["motion_status"] == "dynamic_manipulated" for o in vis_objs) else 0.0) + (1.0 if ki >= len(kf_indices) // 4 else 0.0)
        if score_h > best_hero_score:
            best_hero_score = score_h
            best_hero_img = _compose_scene_hero_row(
                scene_title, spec["episode_id"], ts, rgb, nrm_world, vis_objs, planes, sg, cap_res, qa_pairs,
                base_pos[fi], robot_yaw, base_pos[:, :2],
            )

        # Log reconstructed 3D point clouds, fitted 3D OBBs, Normal planes, Scene Graph & Captions to Rerun!
        if out_rrd is not None:
            rr.set_time("sim_time", duration=ts)
            rr.set_time("frame", sequence=int(fi))

            # Robot skeleton + fisheye camera pose
            lp = body_pos[fi]
            rr.log("world/robot/skeleton_29dof_inspire5f", rr.LineStrips3D([[lp[a].tolist(), lp[b].tolist()] for a, b in bones], colors=[[220, 235, 250]], radii=[0.016]))
            rr.log("world/cameras/head_fisheye", rr.Transform3D(translation=cam_pos.astype(np.float32), mat3x3=(cam_R.astype(np.float32) @ R_s2rdf)))
            rr.log("world/cameras/head_fisheye", rr.Pinhole(resolution=[384, 384], focal_length=160.0))

            # Reconstructed colored 3D point clouds from fisheye pixels!
            all_p = [o["_pts_world_sample"] for o in vis_objs if len(o["_pts_world_sample"]) > 0]
            all_c = [o["_rgb_sample"] for o in vis_objs if len(o["_pts_world_sample"]) > 0]
            if all_p:
                rr.log("world/reconstructed/object_pointclouds", rr.Points3D(np.concatenate(all_p, axis=0), colors=np.concatenate(all_c, axis=0), radii=[0.014]))

            # Fitted 3D Oriented Bounding Boxes (OBBs) with track_id & dynamic/static status!
            if vis_objs:
                rr.log("world/reconstructed/visible_3d_obbs", rr.Boxes3D(
                    centers=[o["center_world_m"] for o in vis_objs],
                    half_sizes=[[0.5 * v for v in o["fused_size_lwh_m"]] for o in vis_objs],
                    quaternions=[_yaw_to_quat_xyzw(o["yaw_world_rad"]) for o in vis_objs],
                    labels=[f"[{o['som_id']}]{o['label']}@{o['track_id']} ({o['dist_cam_m']:.1f}m{' DYN' if o['motion_status']=='dynamic_manipulated' else ''})" for o in vis_objs],
                    colors=[[255, 55, 100, 230] if o["motion_status"] == "dynamic_manipulated" else [72, 225, 255, 200] for o in vis_objs],
                ))

            # Normal-extracted horizontal support planes!
            elev_pl = [p for p in planes if p["plane_type"] != "floor"]
            if elev_pl:
                rr.log("world/reconstructed/normal_support_planes", rr.Boxes3D(
                    centers=[[0.5 * (p["xy_min_m"][0] + p["xy_max_m"][0]), 0.5 * (p["xy_min_m"][1] + p["xy_max_m"][1]), p["z_m"]] for p in elev_pl],
                    half_sizes=[[max(0.05, 0.5 * (p["xy_max_m"][0] - p["xy_min_m"][0])), max(0.05, 0.5 * (p["xy_max_m"][1] - p["xy_min_m"][1])), 0.015] for p in elev_pl],
                    labels=[f"{p['plane_id']} (z={p['z_m']:.2f}m)" for p in elev_pl],
                    colors=[[65, 165, 255, 125]] * len(elev_pl),
                ))

            # Visible-only 3D Scene Graph topology edges!
            tag_pos = {f"[{o['som_id']}]{o['label']}": o["center_world_m"] for o in vis_objs}
            tag_pos["robot_ego"] = robot_state["base_pos_m"]
            for p in planes:
                tag_pos[p["plane_id"]] = p["center_world_m"]
            sg_lines = [[tag_pos[r["subject"]], tag_pos[r["object"]]] for r in sg["relations"] if r["subject"] in tag_pos and r["object"] in tag_pos]
            if sg_lines:
                rr.log("world/reconstructed/visible_scene_graph_edges", rr.LineStrips3D(sg_lines, colors=[[255, 210, 90]], radii=[0.010]))

            # 2D views + Set-of-Mark BBoxes + World Normals + Depth
            rr.log("cameras/head_fisheye/rgb", rr.Image(rgb).compress(jpeg_quality=rrd_jpeg_q))
            if vis_objs:
                rr.log("cameras/head_fisheye/rgb/som_2d_bboxes", rr.Boxes2D(
                    mins=[[o["bbox_xyxy"][0], o["bbox_xyxy"][1]] for o in vis_objs],
                    sizes=[[max(1, o["bbox_xyxy"][2] - o["bbox_xyxy"][0]), max(1, o["bbox_xyxy"][3] - o["bbox_xyxy"][1])] for o in vis_objs],
                    labels=[f"[{o['som_id']}]{o['label']} ({o['dist_cam_m']:.1f}m)" for o in vis_objs],
                    colors=[[255, 55, 100] if o["motion_status"] == "dynamic_manipulated" else [72, 225, 255] for o in vis_objs],
                ))
            rr.log("cameras/head_fisheye/world_normals", rr.Image(_colorize_normal(nrm_world.astype(np.float32))).compress(jpeg_quality=rrd_jpeg_q))
            rr.log("cameras/head_fisheye/depth", rr.DepthImage(dep[::2, ::2], meter=1.0))
            tp_p = rdir / f"cameras/third_person/rgb/frame_{ki:04d}.png"
            if tp_p.exists():
                rr.log("cameras/third_person/rgb", rr.Image(np.asarray(Image.open(tp_p).convert("RGB"))).compress(jpeg_quality=rrd_jpeg_q))

            qa_md = "\n".join(f"- **Q ({q['qa_type']})**: {q['question_zh']}\n  - **A**: {q['answer_zh']}" for q in qa_pairs[:3])
            md_doc = (
                f"### {scene_title} — Frame {ki+1}/{len(kf_indices)} (`t={ts:.2f}s`, `{robot_state['phase']}`)\n\n"
                f"**Dense 3D Caption (EN)**: {cap_res['caption_en']}\n\n"
                f"**Dense 3D Caption (ZH)**: {cap_res['caption_zh']}\n\n"
                f"**Backend**: `{cap_res['vlm_backend']}` | **Consistency Verified**: `{cap_res['verifier_audit']['passed']}`\n\n"
                f"#### Auto-Derived 3D Spatial QA\n{qa_md}\n"
            )
            rr.log("understanding_3d/dense_caption_and_qa", rr.TextDocument(md_doc, media_type=rr.MediaType.MARKDOWN))

        # Strip raw numpy arrays before JSON serialization
        clean_objs = [{k: v for k, v in o.items() if not k.startswith("_")} for o in vis_objs]
        out_rows.append({
            "episode_id": spec["episode_id"],
            "scene_name": scene_key,
            "keyframe_idx": ki,
            "frame_idx": int(fi),
            "timestamp_s": round(ts, 3),
            "camera_intrinsics": {"projection": "equidistant_fisheye", "fov_deg": 160.0, "resolution": [384, 384]},
            "camera_extrinsics": {"cam_pos_m": head_cams[ki]["cam_pos_m"], "cam_R_c2w": head_cams[ki]["cam_R_c2w"]},
            "robot_ego_state": robot_state,
            "visible_objects_3d": clean_objs,
            "dominant_planes_3d": planes,
            "visible_scene_graph_3d": sg,
            "frame_dense_caption": {
                "en": cap_res["caption_en"],
                "zh": cap_res["caption_zh"],
                "object_visual_notes": cap_res["object_visual_notes"],
                "vlm_backend": cap_res["vlm_backend"],
                "vlm_polished": cap_res["vlm_polished"],
            },
            "spatial_qa_pairs": qa_pairs,
            "verifier_audit": cap_res["verifier_audit"],
        })

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_dyn = sum(1 for tr_s in tracker.tracks.values() if tr_s.dynamic_manipulated)
    rrd_mb = round(out_rrd.stat().st_size / 1e6, 2) if (out_rrd is not None and out_rrd.exists()) else 0.0
    summary = {
        "episode_index": ep_idx,
        "episode_id": spec["episode_id"],
        "scene_name": scene_key,
        "keyframes": len(kf_indices),
        "total_reconstructed_3d_objects": tot_vis_objs,
        "unique_3d_tracks": len(tracker.tracks),
        "dynamic_manipulated_tracks": n_dyn,
        "total_normal_planes": tot_planes,
        "total_3d_relations": tot_rels,
        "total_spatial_qa_pairs": tot_qas,
        "verifier_pass_rate": round(tot_ver_pass / max(1, len(kf_indices)), 4),
        "vlm_polished_frames": tot_vlm_pol,
        "vlm_backend": captioner.backend,
        "jsonl_path": str(out_jsonl),
        "rrd_mb": rrd_mb,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    return summary, best_hero_img


def main() -> None:
    ap = argparse.ArgumentParser(description="Week 24: Sensor-Driven Frame-Wise 3D Scene Understanding Pipeline (Stages 1-4)")
    ap.add_argument("--manifest_json", required=True, help="JSON list of episode specs")
    ap.add_argument("--dataset_root", required=True, help="LeRobot v2 dataset root (writes understanding_3d.jsonl per episode)")
    ap.add_argument("--out_rrd_dir", required=True, help="Directory for 3D Scene Understanding Rerun .rrd files")
    ap.add_argument("--out_showcase_png", required=True, help="Path to 3-scene visual verification showcase PNG")
    ap.add_argument("--vlm_backend", choices=["qwen25vl", "gemini", "geometry_only"], default="geometry_only")
    ap.add_argument("--gemini_model", default="gemini-4-hydrogen")
    ap.add_argument("--qwen_model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--rrd_episodes", default="0,2,4", help="Comma-separated episode indices to also export as 3D Understanding Rerun .rrd")
    args = ap.parse_args()

    specs = json.loads(Path(args.manifest_json).read_text())
    ds_root = Path(args.dataset_root).expanduser().resolve()
    rrd_dir = Path(args.out_rrd_dir).expanduser().resolve()
    rrd_eps = {int(x) for x in args.rrd_episodes.split(",") if x.strip()}

    captioner = PluggableVLM3DCaptioner(
        backend=args.vlm_backend,
        gemini_model=args.gemini_model,
        qwen_model=args.qwen_model,
    )

    summaries = []
    hero_by_scene: dict[str, Image.Image] = {}
    for ei, sp in enumerate(specs):
        ep_tag = f"episode_{ei:06d}"
        out_jsonl = ds_root / f"annotations/{ep_tag}/understanding_3d.jsonl"
        out_rrd = (rrd_dir / f"w24_3d_understanding_{sp['episode_id']}.rrd") if ei in rrd_eps else None
        s, hero_im = process_episode_3d_understanding(ei, sp, captioner, out_jsonl=out_jsonl, out_rrd=out_rrd)
        summaries.append(s)
        if hero_im is not None and sp["scene_name"] not in hero_by_scene:
            hero_by_scene[sp["scene_name"]] = hero_im
        print(
            f"  [EP {ei}] {sp['episode_id']} ({sp['scene_name']}): objs3D={s['total_reconstructed_3d_objects']} "
            f"| tracks={s['unique_3d_tracks']} (dyn={s['dynamic_manipulated_tracks']}) "
            f"| planes={s['total_normal_planes']} | rels={s['total_3d_relations']} | QAs={s['total_spatial_qa_pairs']} "
            f"| verified={s['verifier_pass_rate']*100:.0f}% | RRD={s['rrd_mb']}MB ({s['wall_s']}s)",
            flush=True,
        )

    # Save aggregated summary JSON
    rrd_dir.mkdir(parents=True, exist_ok=True)
    (rrd_dir / "w24_3d_understanding_summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False))

    # Compose 3-Scene Visual Proof Panel
    ordered = [hero_by_scene[k] for k in ("ai55_002_lounge_v2", "ai043_kitchen_v2", "usd_3fo4_studio_v2") if k in hero_by_scene]
    if ordered:
        out_png = Path(args.out_showcase_png).expanduser().resolve()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        w, h = ordered[0].size
        full = Image.new("RGB", (w, h * len(ordered)), (10, 14, 22))
        for i, im in enumerate(ordered):
            full.paste(im, (0, i * h))
        full.save(str(out_png), optimize=True)
        print(f"  [SHOWCASE PNG] {out_png.name} ({out_png.stat().st_size / 1e6:.2f} MB)", flush=True)

    tot_obj = sum(s["total_reconstructed_3d_objects"] for s in summaries)
    tot_qa = sum(s["total_spatial_qa_pairs"] for s in summaries)
    tot_rel = sum(s["total_3d_relations"] for s in summaries)
    print(f"=== WEEK 24 3D UNDERSTANDING COMPLETE ({args.vlm_backend}): {len(summaries)} eps, {tot_obj} 3D objs, {tot_rel} 3D rels, {tot_qa} Spatial QAs ===", flush=True)


if __name__ == "__main__":
    main()
