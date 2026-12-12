"""Week 17 (Milestone 22): Interactive Rerun (.rrd) Visualizer for OmniEmbodiedAI Multimodal Datasets.

Exports any episode produced by `sim/w17_build_multimodal_dataset.py` into a self-contained Rerun
`.rrd` recording (or opens it directly with `--spawn`), synchronizing:
  - 3D World View: Unitree G1 24-link articulated skeleton, full pelvis trajectory ribbon, static room
    geometry, dynamic 3D OBBs (with live moved native object), live 3D Scene Graph edges, and head
    fisheye 3D camera frustum!
  - Multi-View 160-deg PBR Fisheye Panels: Third-Person PBR, Head 160-deg PBR Fisheye + 2D BBoxes
    with PBR SigLIP scores, Chest 160-deg PBR Fisheye, Metric Depth (`rr.DepthImage`), Surface
    Normals, Dense Optical Flow (HSV), and Semantic/Instance Segmentation (`rr.SegmentationImage`)!
  - 25 Hz Whole-Body Telemetry Plots: Base height, holding flag, and key lower/upper joint angles!
  - Geometry-Guided Hallucination-Free Per-Frame Captions (`rr.TextDocument`, EN + ZH + facts)!

Usage:
  python sim/w17_rerun_dataset_viewer.py \\
    --episode_dir datasets/ai55_002_multimodal/episodes/ep_0001_ai55_002_compound_vase_carry \\
    --compiled_scene assets_compiled/ai55_002_lounge_v2 \\
    --out_rrd assets/w17_ai55_002_multimodal.rrd
  rerun assets/w17_ai55_002_multimodal.rrd
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
import rerun as rr
from PIL import Image


# Kinematic skeleton bone pairs for Unitree G1 23-DoF 24-body tree
G1_BONES = [
    ("pelvis", "left_hip_pitch_link"),
    ("left_hip_pitch_link", "left_knee_link"),
    ("left_knee_link", "left_ankle_roll_link"),
    ("pelvis", "right_hip_pitch_link"),
    ("right_hip_pitch_link", "right_knee_link"),
    ("right_knee_link", "right_ankle_roll_link"),
    ("pelvis", "waist_yaw_link"),
    ("waist_yaw_link", "torso_link"),
    ("torso_link", "left_shoulder_pitch_link"),
    ("left_shoulder_pitch_link", "left_elbow_link"),
    ("left_elbow_link", "left_wrist_roll_rubber_hand"),
    ("torso_link", "right_shoulder_pitch_link"),
    ("right_shoulder_pitch_link", "right_elbow_link"),
    ("right_elbow_link", "right_wrist_roll_rubber_hand"),
]


def _set_time_sec(ts: float, frame_i: int) -> None:
    if hasattr(rr, "set_time"):
        rr.set_time("sim_time", duration=float(ts))
        rr.set_time("frame", sequence=int(frame_i))
    else:
        rr.set_time_seconds("sim_time", float(ts))
        rr.set_time_sequence("frame", int(frame_i))


def _log_scalar(path: str, val: float) -> None:
    if hasattr(rr, "Scalars"):
        rr.log(path, rr.Scalars(float(val)))
    else:
        rr.log(path, rr.Scalar(float(val)))


def _colorize_normal(normal: np.ndarray) -> np.ndarray:
    nlen = np.linalg.norm(normal, axis=-1, keepdims=True)
    valid = nlen[:, :, 0] > 1e-3
    vis = np.clip((normal * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    vis[~valid] = (18, 22, 30)
    return vis


def _colorize_flow(flow: np.ndarray) -> np.ndarray:
    mag, ang = cv2.cartToPolar(flow[:, :, 0], flow[:, :, 1])
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[:, :, 0] = (ang * 180.0 / math.pi / 2.0).astype(np.uint8)
    hsv[:, :, 1] = 255
    hsv[:, :, 2] = np.clip(mag * 18.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Build & view Rerun .rrd recording for OmniEmbodiedAI Multimodal Dataset")
    p.add_argument("--episode_dir", required=True)
    p.add_argument("--compiled_scene", required=True)
    p.add_argument("--out_rrd", default=None)
    p.add_argument("--spawn", action="store_true", help="Launch Rerun desktop viewer live")
    p.add_argument("--kinematics_stride", type=int, default=2, help="Subsample stride on 25 Hz parquet (2 -> 12.5 Hz smooth playback)")
    args = p.parse_args()

    ep_dir = Path(args.episode_dir).expanduser().resolve()
    cdir = Path(args.compiled_scene).expanduser().resolve()

    ep_meta = json.loads((ep_dir / "episode_meta.json").read_text())
    compiled = json.loads((cdir / "compiled_scene.json").read_text())
    id_table = json.loads((ep_dir / "segmentation_palette.json").read_text())

    bboxes_2d = _read_jsonl(ep_dir / "annotations/bboxes_2d.jsonl")
    bboxes_3d = _read_jsonl(ep_dir / "annotations/bboxes_3d.jsonl")
    scene_graphs = _read_jsonl(ep_dir / "annotations/scene_graph.jsonl")
    captions = _read_jsonl(ep_dir / "annotations/captions.jsonl")

    df = pq.read_table(ep_dir / "robot_state.parquet").to_pydict()
    T = len(df["frame_idx"])
    body_names: list[str] = ep_meta["body_names"]
    joint_names: list[str] = ep_meta["joint_names"]
    bname_to_idx = {n: i for i, n in enumerate(body_names)}
    jname_to_idx = {n: i for i, n in enumerate(joint_names)}

    rr.init(f"OmniEmbodiedAI_{ep_meta['episode_id']}", spawn=args.spawn)
    if args.out_rrd:
        out_rrd = Path(args.out_rrd).expanduser().resolve()
        out_rrd.parent.mkdir(parents=True, exist_ok=True)
        rr.save(str(out_rrd))

    # Static world coordinate system (+Z up, right-handed)
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    # Static segmentation class annotations so hovering in Rerun shows exact object/class names!
    sem_colors = {
        0: (14, 18, 26),
        1: (76, 86, 102),
        2: (142, 148, 160),
        3: (64, 148, 232),
        4: (230, 152, 62),
        5: (62, 198, 112),
        6: (192, 86, 218),
        7: (116, 214, 236),
        8: (242, 206, 82),
        9: (230, 236, 245),
        10: (255, 68, 112),
    }
    class_descs = []
    for k_str, info in id_table.items():
        uid = int(k_str)
        sid = int(info.get("semantic_id", uid if uid <= 10 else 8))
        rgb = sem_colors.get(sid, (190, 190, 190))
        lbl = f"{info.get('category', info.get('semantic_name', 'obj'))}:{info.get('entity_id', uid)}"
        class_descs.append(rr.ClassDescription(info=rr.AnnotationInfo(id=uid, label=lbl, color=rgb)))
    rr.log("cameras/head_fisheye/segmentation", rr.AnnotationContext(class_descs), static=True)
    rr.log("cameras/chest_fisheye/segmentation", rr.AnnotationContext(class_descs), static=True)

    # Static room furniture & architectural bounding boxes (filtered to main active wine lounge region for crisp 3D view!)
    pelvis_all = np.array(df["base_pos_m"], dtype=np.float32)
    pmin = pelvis_all[:, :2].min(axis=0) - 3.5
    pmax = pelvis_all[:, :2].max(axis=0) + 3.5
    surf_centers, surf_halfs, surf_labels, surf_colors = [], [], [], []
    for s in compiled.get("surfaces", []):
        c = s["center"]
        if pmin[0] <= c[0] <= pmax[0] and pmin[1] <= c[1] <= pmax[1]:
            surf_centers.append(c)
            surf_halfs.append(s["half_size"])
            surf_labels.append(f"Surface:{s['id']}")
            surf_colors.append([70, 165, 240, 140])
    if surf_centers:
        rr.log(
            "world/scene/surfaces",
            rr.Boxes3D(centers=surf_centers, half_sizes=surf_halfs, labels=surf_labels, colors=surf_colors),
            static=True,
        )

    obs_centers, obs_halfs, obs_colors = [], [], []
    for vc in compiled.get("voxel_colliders", []):
        c = vc["center"]
        if pmin[0] <= c[0] <= pmax[0] and pmin[1] <= c[1] <= pmax[1]:
            obs_centers.append(c)
            obs_halfs.append(vc["half_size"])
            top_z = c[2] + vc["half_size"][2]
            obs_colors.append([140, 148, 162, 55] if top_z > 1.25 else [188, 142, 92, 85])
    if obs_centers:
        rr.log(
            "world/scene/fullmesh_colliders",
            rr.Boxes3D(centers=obs_centers, half_sizes=obs_halfs, colors=obs_colors),
            static=True,
        )

    # Full 3D Pelvis Path Ribbon
    rr.log(
        "world/robot/full_trajectory",
        rr.LineStrips3D([pelvis_all.tolist()], colors=[[40, 235, 175]], radii=[0.018]),
        static=True,
    )

    # Static Episode Overview Card
    paud = ep_meta["physics_audit"]
    psig = ep_meta["pbr_siglip_stats"]
    overview_md = (
        f"# {ep_meta['episode_id']}\n\n"
        f"- **Scene**: `{ep_meta['scene_name']}` (`{ep_meta['source_asset']}`)\n"
        f"- **Prompt**: {ep_meta['prompt']}\n"
        f"- **Full-Scene Audit**: `survived={paud['survived']}`, `succeeded={paud['succeeded']}`, "
        f"`pen={paud['max_penetration_mm']} mm`, `cols={paud['collision_steps']}`, `min_esdf={paud['min_esdf_clearance_m']} m`\n"
        f"- **PBR SigLIP Grounding**: `mean={psig['mean_conf_all']:.3f}`, `max={psig['max_conf_all']:.3f}`, `target_mean={psig['mean_conf_target_obj']:.3f}`\n"
    )
    rr.log("overview/episode_summary", rr.TextDocument(overview_md, media_type=rr.MediaType.MARKDOWN), static=True)

    # 1. Log continuous whole-body kinematics + telemetry curves from Parquet!
    bone_pairs_idx = [(bname_to_idx[a], bname_to_idx[b]) for a, b in G1_BONES if a in bname_to_idx and b in bname_to_idx]
    key_joints = [
        "left_knee_joint",
        "right_knee_joint",
        "left_shoulder_pitch_joint",
        "right_shoulder_pitch_joint",
        "left_elbow_joint",
        "right_elbow_joint",
    ]
    stride = max(1, args.kinematics_stride)
    kf_set = set(ep_meta["keyframe_indices"])

    for fi in range(0, T):
        if (fi % stride != 0) and (fi not in kf_set):
            continue
        ts = float(df["timestamp_s"][fi])
        _set_time_sec(ts, fi)

        lpos = np.asarray(df["link_pos_flat"][fi], dtype=np.float32).reshape(len(body_names), 3)
        strips = [[lpos[i].tolist(), lpos[j].tolist()] for i, j in bone_pairs_idx]
        rr.log("world/robot/skeleton", rr.LineStrips3D(strips, colors=[[220, 232, 248]], radii=[0.022]))
        rr.log("world/robot/joints_3d", rr.Points3D(lpos, colors=[[70, 200, 255]], radii=[0.030]))

        # Live manipulated native object 3D box (ZERO ghost!)
        op = df["target_obj_pos_m"][fi]
        is_hold = int(df["holding_target"][fi])
        rr.log(
            "world/objects/target_native_live",
            rr.Boxes3D(
                centers=[op],
                half_sizes=[[0.14, 0.14, 0.20]],
                labels=["NATIVE_TARGET (HELD)" if is_hold else "NATIVE_TARGET"],
                colors=[[255, 64, 112, 230] if is_hold else [255, 210, 64, 210]],
            ),
        )

        # Whole-body telemetry scalars
        q_j = df["joint_pos_rad"][fi]
        _log_scalar("telemetry/base_height_m", float(df["base_pos_m"][fi][2]))
        _log_scalar("telemetry/holding_target", float(is_hold))
        for jn in key_joints:
            if jn in jname_to_idx:
                _log_scalar(f"telemetry/joints/{jn}", float(q_j[jname_to_idx[jn]]))

    # 2. Log synchronized Multi-View PBR Fisheye, Depth, Normal, Flow, Segmentation, 2D/3D BBoxes, 3D Scene Graph & Captions!
    head_cams_meta = ep_meta["cameras_meta"]["head_fisheye"]
    for ki, fi in enumerate(ep_meta["keyframe_indices"]):
        ts = float(df["timestamp_s"][fi])
        _set_time_sec(ts, int(fi))

        tp_rgb = np.asarray(Image.open(ep_dir / f"cameras/third_person/rgb/frame_{ki:04d}.png").convert("RGB"))
        hd_rgb = np.asarray(Image.open(ep_dir / f"cameras/head_fisheye/rgb/frame_{ki:04d}.png").convert("RGB"))
        ch_rgb = np.asarray(Image.open(ep_dir / f"cameras/chest_fisheye/rgb/frame_{ki:04d}.png").convert("RGB"))
        hd_depth = np.load(ep_dir / f"cameras/head_fisheye/depth/frame_{ki:04d}.npy").astype(np.float32)
        ch_depth = np.load(ep_dir / f"cameras/chest_fisheye/depth/frame_{ki:04d}.npy").astype(np.float32)
        hd_norm = np.load(ep_dir / f"cameras/head_fisheye/normal/frame_{ki:04d}.npy").astype(np.float32)
        hd_flow = np.load(ep_dir / f"cameras/head_fisheye/flow/frame_{ki:04d}.npy").astype(np.float32)
        hd_seg = np.load(ep_dir / f"cameras/head_fisheye/seg/frame_{ki:04d}.npy")
        ch_seg = np.load(ep_dir / f"cameras/chest_fisheye/seg/frame_{ki:04d}.npy")

        rr.log("cameras/third_person/rgb", rr.Image(tp_rgb))
        rr.log("cameras/head_fisheye/rgb", rr.Image(hd_rgb))
        rr.log("cameras/head_fisheye/depth", rr.DepthImage(hd_depth, meter=1.0))
        rr.log("cameras/head_fisheye/normal", rr.Image(_colorize_normal(hd_norm)))
        rr.log("cameras/head_fisheye/optical_flow", rr.Image(_colorize_flow(hd_flow)))
        rr.log("cameras/head_fisheye/segmentation", rr.SegmentationImage(hd_seg))
        rr.log("cameras/chest_fisheye/rgb", rr.Image(ch_rgb))
        rr.log("cameras/chest_fisheye/depth", rr.DepthImage(ch_depth, meter=1.0))
        rr.log("cameras/chest_fisheye/segmentation", rr.SegmentationImage(ch_seg))

        # 3D Head Camera Frustum Pose in World Space
        hcm = head_cams_meta[ki]
        R_c2w = np.asarray(hcm["cam_R_c2w"], dtype=np.float32)
        # Convert Blender camera (-Z forward, +Y up) -> Rerun RDF (+Z forward, -Y up)
        R_fix = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
        R_rdf = R_c2w @ R_fix
        rr.log(
            "world/cameras/head_fisheye",
            rr.Transform3D(translation=hcm["cam_pos_m"], mat3x3=R_rdf),
        )
        rr.log(
            "world/cameras/head_fisheye",
            rr.Pinhole(resolution=[hcm["width"], hcm["height"]], focal_length=hcm["width"] * 0.42),
        )

        # 2D BBoxes + Live PBR SigLIP Grounding overlay on Head Fisheye!
        b2_list = bboxes_2d[ki]["boxes_2d"]
        if b2_list:
            mins = [[b["bbox_xyxy"][0], b["bbox_xyxy"][1]] for b in b2_list]
            maxs = [[b["bbox_xyxy"][2], b["bbox_xyxy"][3]] for b in b2_list]
            lbls = [f"{b['category']} ({b['median_depth_m']:.1f}m | SigLIP={b['siglip_pbr_conf']:.2f})" for b in b2_list]
            cols = [[255, 64, 112] if b["is_target"] else [80, 225, 255] for b in b2_list]
            rr.log("cameras/head_fisheye/rgb/bboxes_2d", rr.Boxes2D(mins=mins, maxs=maxs, labels=lbls, colors=cols))

        # 3D BBoxes of visible/nearby objects
        b3_list = [b for b in bboxes_3d[ki]["boxes_3d"] if b["visible_head_fisheye"] or b["is_target"]][:12]
        if b3_list:
            rr.log(
                "world/annotations/bboxes_3d_visible",
                rr.Boxes3D(
                    centers=[b["center_world_m"] for b in b3_list],
                    sizes=[b["size_m"] for b in b3_list],
                    labels=[f"{b['category']}:{b['entity_id']} ({b['dist_xy_m']:.1f}m)" for b in b3_list],
                    colors=[[255, 64, 112, 220] if b["is_target"] else [90, 230, 170, 150] for b in b3_list],
                ),
            )

        # Live 3D Scene Graph Edges!
        sg = scene_graphs[ki]
        node_pos = {n["id"]: n["pos_m"] for n in sg["nodes"]}
        sg_lines, sg_cols = [], []
        for ed in sg["edges"]:
            if ed["src"] in node_pos and ed["dst"] in node_pos:
                if ed["rel"] in ("holding", "supported_by", "sees_in_fisheye"):
                    sg_lines.append([node_pos[ed["src"]], node_pos[ed["dst"]]])
                    if ed["rel"] == "holding":
                        sg_cols.append([255, 70, 115])
                    elif ed["rel"] == "supported_by":
                        sg_cols.append([255, 210, 70])
                    else:
                        sg_cols.append([80, 220, 255])
        if sg_lines:
            rr.log("world/scene_graph/edges", rr.LineStrips3D(sg_lines, colors=sg_cols, radii=[0.012]))

        # Geometry-Guided Hallucination-Free Caption Panel!
        cap = captions[ki]
        gf = cap["grounding_facts"]
        cap_md = (
            f"### Frame {ki + 1}/{len(captions)} — `t = {ts:.2f} s` | Phase: `{cap['phase']}`\n\n"
            f"**EN**: {cap['caption_en']}\n\n"
            f"**ZH**: {cap['caption_zh']}\n\n"
            f"---\n"
            f"**Verifiable Geometry Grounding Facts**:\n"
            f"- Robot XY: `{gf['robot_xy_m']}` m\n"
            f"- Holding Target: `{gf['holding']}`\n"
            f"- Target Support Surface: `{gf['target_support_surface']}`\n"
            f"- Target Distance: `{gf['target_dist_m']}` m\n"
            f"- Visible 160° Fisheye Entities: `{gf['visible_entities']}`\n"
        )
        rr.log("captions/geometry_guided", rr.TextDocument(cap_md, media_type=rr.MediaType.MARKDOWN))

    if args.out_rrd:
        sz_mb = Path(args.out_rrd).stat().st_size / 1e6
        print(f"=== SAVED RERUN MULTIMODAL RECORDING: {args.out_rrd} ({sz_mb:.2f} MB) ===", flush=True)


if __name__ == "__main__":
    main()
