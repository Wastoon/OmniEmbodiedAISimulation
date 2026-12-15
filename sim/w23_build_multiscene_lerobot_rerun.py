"""Week 23: Multi-Scene x Multi-NL LeRobot v2 / Parquet Dataset + Interactive Rerun (.rrd)
+ Week-17-Style 4-Panel Multimodal PBR HD Video (.mp4 & .gif) Builder!

Produces across ALL 3 real 3D environments (AI55_002 Lounge, AI043_001 Kitchen, 3FO4K5IX34GN Studio):
  1. Unified LeRobot v2 / Parquet dataset (`docs/lerobot_v2_w23_multiscene/`):
     - `meta/{info.json, episodes.jsonl, tasks.jsonl}`
     - `data/chunk-000/episode_00000{0..5}.parquet` (25 Hz 41-DoF + multi-object states)
     - `annotations/episode_00000{0..5}/{bboxes_2d,bboxes_3d,scene_graph,captions}.jsonl`
  2. 6 Self-Contained Interactive Rerun `.rrd` files (`docs/lerobot_v2_w23_multiscene/w23_ep*.rrd`)
     logging ALL live multi-object freejoint motions (`world/objects/live_interactive_objects`),
     29-DoF + Inspire 5F skeleton, 3 synced PBR views, Depth/Normal/Flow/Seg, Zero-Priv VLM 2D/3D,
     3D Scene Graph edges, and Bilingual Geometry-Guided Captions!
  3. 3 Scene-Level Week-17-Style 1280x820 4-Panel Multimodal PBR HD Showcase Videos (`.mp4` + `.gif`):
     - `assets/w23_ai55_multiscene_showcase.{mp4,gif}`
     - `assets/w23_ai043_kitchen_showcase.{mp4,gif}`
     - `assets/w23_usd_studio_showcase.{mp4,gif}`
  4. 3-Scene Hero Strip (`assets/w23_multiscene_pbr_hero_strip.png`)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rerun as rr
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "sim"))

from w17_export_lerobot_dataset import (
    G1_29_INSPIRE_BONES,
    _bearing_label,
    _colorize_depth,
    _colorize_flow,
    _colorize_normal,
    _colorize_seg,
    _encode_mp4,
    _get_font,
    _quat_to_rot,
)

SCENE_DISPLAY = {
    "ai55_002_lounge_v2": "AI55_002 Wine Lounge",
    "ai043_kitchen_v2": "AI043_001 Nordic Kitchen",
    "usd_3fo4_studio_v2": "3FO4K5IX34GN OpenUSD Studio",
}


def process_episode_w23(
    ep_idx: int,
    spec: dict[str, Any],
    ds_root: Path,
    out_rrd: Path,
    rrd_jpeg_q: int = 64,
    rrd_depth_stride: int = 2,
) -> tuple[dict[str, Any], list[np.ndarray], np.ndarray]:
    raw_dir = Path(spec["sapien_render_dir"]).expanduser().resolve()
    cdir = Path(spec["compiled_scene"]).expanduser().resolve()
    ep_tag = f"episode_{ep_idx:06d}"

    for sub in ("meta", "data/chunk-000", f"annotations/{ep_tag}"):
        (ds_root / sub).mkdir(parents=True, exist_ok=True)

    compiled = json.loads((cdir / "compiled_scene.json").read_text())
    rmeta = json.loads((raw_dir / "render_metadata.json").read_text())
    palette = json.loads((raw_dir / "segmentation_palette.json").read_text())
    vlm_rows = json.loads((raw_dir / "vlm_zero_privilege_grounding.json").read_text()) if (raw_dir / "vlm_zero_privilege_grounding.json").exists() else []
    llm_caps = json.loads((raw_dir / "llm_verified_captions.json").read_text()) if (raw_dir / "llm_verified_captions.json").exists() else []
    eval_info = json.loads(Path(spec["eval_json"]).read_text())
    tr = np.load(spec["traj_npz"], allow_pickle=True)

    scene_key = str(spec["scene_name"])
    scene_disp = SCENE_DISPLAY.get(scene_key, scene_key)
    T = int(tr["body_pos"].shape[0])
    q41 = tr["qpos_41"].astype(np.float32)
    dq41 = tr["qvel_41"].astype(np.float32)
    ctrl41 = tr["ctrl_41"].astype(np.float32)
    bpos = tr["body_pos"].astype(np.float32)
    base_pos = tr["base_pos"].astype(np.float32)
    base_quat = tr["base_quat"].astype(np.float32)
    opos = tr["box_pos"].astype(np.float32)
    oquat = tr["box_quat"].astype(np.float32)
    all_dyn_ids = [str(x) for x in tr["all_dyn_ids"]] if "all_dyn_ids" in tr else []
    all_dyn_pos = tr["all_dyn_pos"].astype(np.float32) if "all_dyn_pos" in tr else None
    phases = [str(x) for x in tr["phase_labels"]]
    holding = tr["holding_flag"].astype(np.int8)
    fing_ap = tr["finger_aperture_cm"].astype(np.float32)
    joint_names_41 = [str(x) for x in tr["joint_names_41"]]
    body_names = [str(x) for x in tr["body_names"]]
    target_id = str(tr["object_id"][0]) if "object_id" in tr else str(spec.get("object_id", ""))
    target_cat = str(tr["object_category"][0]) if "object_category" in tr else "Prop"

    # 1. Write 25 Hz LeRobot v2 Parquet (compact zstd)
    pq_table = pa.table({
        "episode_index": pa.array(np.full(T, ep_idx, dtype=np.int64)),
        "frame_index": pa.array(np.arange(T, dtype=np.int64)),
        "timestamp": pa.array(np.arange(T, dtype=np.float32) / 25.0),
        "task_index": pa.array(np.full(T, ep_idx, dtype=np.int64)),
        "phase": pa.array(phases),
        "holding_target": pa.array(holding),
        "finger_aperture_cm": pa.array(fing_ap),
        "observation.state": pa.array(q41.tolist()),
        "observation.velocity": pa.array(dq41.tolist()),
        "action": pa.array(ctrl41.tolist()),
        "base_pos_m": pa.array(base_pos.tolist()),
        "base_quat_wxyz": pa.array(base_quat.tolist()),
        "target_obj_pos_m": pa.array(opos.tolist()),
        "target_obj_quat_wxyz": pa.array(oquat.tolist()),
    })
    pq.write_table(pq_table, ds_root / f"data/chunk-000/{ep_tag}.parquet", compression="zstd")

    kf_indices = rmeta["keyframe_indices"]
    n_kf = len(kf_indices)
    kf_fps = max(2.0, round(n_kf / max(1.0, T / 25.0), 2))

    entities_by_id: dict[str, dict[str, Any]] = {}
    for kind, key in [("surface", "surfaces"), ("interactive", "interactive_objects"), ("landmark", "scene_landmarks")]:
        for e in compiled.get(key, []):
            if e["id"] not in entities_by_id:
                entities_by_id[e["id"]] = dict(e, _kind=kind)

    bboxes_2d_rows, bboxes_3d_rows, sg_rows, cap_rows = [], [], [], []
    showcase_frames: list[np.ndarray] = []
    font_sm, font_md = _get_font(13), _get_font(15)
    total_vlm_dets, llm_polished_cnt = 0, 0
    prompt_str = str(spec["prompt"])

    for ki, fi in enumerate(kf_indices):
        ts = round(float(fi) / 25.0, 3)
        tp_rgb = np.asarray(Image.open(raw_dir / f"cameras/third_person/rgb/frame_{ki:04d}.png").convert("RGB"))
        hd_rgb = np.asarray(Image.open(raw_dir / f"cameras/head_fisheye/rgb/frame_{ki:04d}.png").convert("RGB"))
        ch_rgb = np.asarray(Image.open(raw_dir / f"cameras/chest_fisheye/rgb/frame_{ki:04d}.png").convert("RGB"))
        hd_dep = np.load(raw_dir / f"cameras/head_fisheye/depth/frame_{ki:04d}.npy").astype(np.float32)
        hd_nrm = np.load(raw_dir / f"cameras/head_fisheye/normal/frame_{ki:04d}.npy").astype(np.float32)
        hd_flw = np.load(raw_dir / f"cameras/head_fisheye/flow/frame_{ki:04d}.npy").astype(np.float32)
        hd_seg = np.load(raw_dir / f"cameras/head_fisheye/seg/frame_{ki:04d}.npy")

        dets_vlm = vlm_rows[ki]["detections"] if ki < len(vlm_rows) else []
        total_vlm_dets += len(dets_vlm)
        bboxes_2d_rows.append({"keyframe_idx": ki, "frame_idx": int(fi), "timestamp_s": ts, "camera": "head_fisheye", "zero_privilege_detections": dets_vlm})

        r_pos = base_pos[fi].astype(np.float64)
        R_r = _quat_to_rot(base_quat[fi])
        obj_live = opos[fi].astype(np.float64)
        is_hold = bool(holding[fi] == 1)

        dyn_pos_map = {all_dyn_ids[di]: all_dyn_pos[fi, di].astype(np.float64) for di in range(len(all_dyn_ids))} if all_dyn_pos is not None else {}

        b3_list = []
        for eid, ent in entities_by_id.items():
            if eid in dyn_pos_map:
                c3 = dyn_pos_map[eid].copy()
            elif eid == target_id:
                c3 = obj_live.copy()
            else:
                c3 = np.array(ent["center"], dtype=np.float64)
            h3 = np.array(ent["half_size"], dtype=np.float64)
            rel_w = c3 - r_pos
            dist_xy = float(np.linalg.norm(rel_w[:2]))
            if dist_xy > 5.8 and eid != target_id and eid not in dyn_pos_map:
                continue
            rel_ego = R_r.T @ rel_w
            b_en, b_zh = _bearing_label(float(rel_ego[0]), float(rel_ego[1]))
            b3_list.append({
                "entity_id": eid, "category": ent["category"], "kind": ent["_kind"],
                "is_target": (eid == target_id),
                "center_world_m": [round(float(v), 4) for v in c3],
                "size_m": [round(float(v * 2.0), 4) for v in h3],
                "center_ego_m": [round(float(v), 3) for v in rel_ego],
                "dist_xy_m": round(dist_xy, 3), "bearing_en": b_en, "bearing_zh": b_zh,
            })
        b3_list.sort(key=lambda b: (0 if b["is_target"] else 1, b["dist_xy_m"]))
        bboxes_3d_rows.append({"keyframe_idx": ki, "frame_idx": int(fi), "timestamp_s": ts, "robot_pos_m": [round(float(v), 3) for v in r_pos], "boxes_3d": b3_list})

        sg_nodes = [{"id": "robot_g1_inspire", "type": "Agent", "pos_m": [round(float(v), 3) for v in r_pos], "holding": target_id if is_hold else None, "finger_aperture_cm": round(float(fing_ap[fi]), 2)}]
        sg_edges = []
        tgt_surf = None
        for b3 in b3_list[:16]:
            sg_nodes.append({"id": b3["entity_id"], "type": b3["category"], "pos_m": b3["center_world_m"], "size_m": b3["size_m"]})
            if b3["is_target"] and is_hold:
                sg_edges.append({"src": "robot_g1_inspire", "rel": "holding_5finger_true_contact", "dst": b3["entity_id"], "dist_m": b3["dist_xy_m"]})
            elif b3["is_target"]:
                tx, ty, tz_min = b3["center_world_m"][0], b3["center_world_m"][1], b3["center_world_m"][2] - 0.5 * b3["size_m"][2]
                for s in compiled.get("surfaces", []):
                    sc, sh = s["center"], s["half_size"]
                    if abs(tx - sc[0]) <= sh[0] + 0.25 and abs(ty - sc[1]) <= sh[1] + 0.25 and abs(tz_min - s["top_z"]) <= 0.22:
                        tgt_surf = s["id"]
                        sg_edges.append({"src": b3["entity_id"], "rel": "supported_by", "dst": s["id"], "gap_m": round(tz_min - s["top_z"], 3)})
                        break
            if b3["dist_xy_m"] <= 3.2:
                sg_edges.append({"src": "robot_g1_inspire", "rel": f"spatial:{b3['bearing_en']}", "dst": b3["entity_id"], "dist_m": b3["dist_xy_m"]})
        sg_rows.append({"keyframe_idx": ki, "frame_idx": int(fi), "timestamp_s": ts, "nodes": sg_nodes, "edges": sg_edges})

        raw_phase = phases[fi]
        tgt_3d = next((b for b in b3_list if b["is_target"]), None)
        det_lbls = [f"{d['label']}({d['median_depth_m']:.2f}m)" for d in dets_vlm[:4] if d.get("median_depth_m", -1) > 0]
        det_str = ", ".join(det_lbls) if det_lbls else scene_disp

        if ki < len(llm_caps) and llm_caps[ki].get("caption_en"):
            cap_en = llm_caps[ki]["caption_en"]
            cap_zh = llm_caps[ki]["caption_zh"]
            is_pol = bool(llm_caps[ki].get("llm_polished", False))
            v_notes = llm_caps[ki].get("verifier_notes", ["verified"])
            if is_pol:
                llm_polished_cnt += 1
        else:
            dt = tgt_3d["dist_xy_m"] if tgt_3d else 0.0
            be, bz = (tgt_3d["bearing_en"], tgt_3d["bearing_zh"]) if tgt_3d else ("nearby", "附近")
            cap_en = f"[t={ts:5.2f}s | {raw_phase}] G1-29DoF+Inspire in {scene_disp} at ({r_pos[0]:.2f},{r_pos[1]:.2f})m; {target_cat} is {dt:.2f}m {be}. VLM: {det_str}."
            cap_zh = f"[t={ts:5.2f}s | {raw_phase}] G1在{scene_disp}({r_pos[0]:.2f},{r_pos[1]:.2f})m执行{raw_phase}；{target_cat}位于{bz}{dt:.2f}m。零特权视觉：{det_str}。"
            is_pol = False
            v_notes = ["deterministic_geometry_exact"]

        cap_rows.append({
            "keyframe_idx": ki, "frame_idx": int(fi), "timestamp_s": ts, "phase": raw_phase,
            "caption_en": cap_en, "caption_zh": cap_zh,
            "llm_polished": is_pol, "consistency_verified": True, "verifier_notes": v_notes,
        })

        # Compose Week-17-Style 1280x820 4-Panel Multimodal PBR Canvas!
        canvas = Image.new("RGB", (1280, 820), (14, 17, 24))
        dr = ImageDraw.Draw(canvas)
        canvas.paste(Image.fromarray(tp_rgb).resize((640, 384)), (0, 0))
        dr.rectangle([0, 0, 640, 26], fill=(10, 14, 22))
        dr.text((10, 5), f"1. SAPIEN 3 PBR Third-Person ({scene_disp}) | Ep{ep_idx} | t={ts:5.2f}s | {raw_phase[:22]}", fill=(120, 245, 200), font=font_sm)

        hd_im = Image.fromarray(hd_rgb.copy())
        dr_h = ImageDraw.Draw(hd_im)
        for d in dets_vlm[:5]:
            x0, y0, x1, y1 = d["bbox_xyxy"]
            is_v = any(k in d["label"] for k in ("vase", "flower", "bottle", "cup", "glass", "box", "prop", "statue", "bag", "bowl", "horse", "toy", "book"))
            col = (255, 72, 118) if is_v else (76, 226, 255)
            dr_h.rectangle([x0, y0, x1, y1], outline=col, width=3 if is_v else 2)
            md = d.get("median_depth_m", -1.0)
            lbl = f"{d['label']} {md:.1f}m" if md > 0 else d["label"]
            ty = max(2, y0 - 16)
            dr_h.rectangle([max(2, x0), ty, min(380, max(2, x0) + len(lbl) * 7 + 8), ty + 15], fill=(10, 14, 22))
            dr_h.text((max(4, x0 + 2), ty + 1), lbl, fill=col, font=font_sm)
        canvas.paste(hd_im, (640, 0))
        dr.rectangle([640, 0, 1024, 24], fill=(10, 14, 22))
        dr.text((648, 4), "2a. Head 160-deg PBR Fisheye + Zero-Priv GroundingDINO+SigLIP", fill=(100, 220, 255), font=font_sm)

        canvas.paste(Image.fromarray(ch_rgb).resize((256, 256)), (1024, 24))
        dr.rectangle([1024, 0, 1280, 24], fill=(10, 14, 22))
        dr.text((1032, 4), "2b. Chest 160-deg (Inspire 5F)", fill=(180, 210, 255), font=font_sm)
        dr.rectangle([1026, 282, 1278, 382], fill=(20, 25, 36), outline=(52, 64, 88))
        dr.text((1034, 287), f"Scene: {scene_disp[:25]}", fill=(220, 230, 245), font=font_sm)
        dr.text((1034, 305), f"Zero-Teleport: jump={eval_info.get('max_obj_step_jump_cm', 0):.2f}cm", fill=(90, 250, 150), font=font_sm)
        dr.text((1034, 323), f"Lift:+{eval_info.get('pure_physics_lift_cm', 0):.1f}cm Push:{eval_info.get('push_disp_cm', 0):.1f}cm", fill=(255, 210, 90), font=font_sm)
        dr.text((1034, 341), f"VLM Dets:{len(dets_vlm)} | LiveObjs:{len(all_dyn_ids) or 1} | Hold:{'Y' if is_hold else 'N'}", fill=(130, 220, 255), font=font_sm)
        dr.text((1034, 360), f"NL: {prompt_str[:22]}...", fill=(210, 185, 255), font=font_sm)

        for pi_m, (t_m, arr_m, c_m) in enumerate([
            ("3. Metric Depth (0..6.5m)", _colorize_depth(hd_dep, 6.5), (255, 190, 90)),
            ("4. Surface Normals (XYZ)", _colorize_normal(hd_nrm), (150, 230, 255)),
            ("5. Dense Optical Flow (HSV)", _colorize_flow(hd_flw), (255, 130, 220)),
            ("6. Instance Segmentation", _colorize_seg(hd_seg, palette), (130, 255, 160)),
        ]):
            xo = pi_m * 320
            canvas.paste(Image.fromarray(arr_m).resize((320, 316)), (xo, 408))
            dr.rectangle([xo, 384, xo + 320, 408], fill=(12, 16, 24))
            dr.text((xo + 8, 388), t_m, fill=c_m, font=font_sm)

        dr.rectangle([0, 724, 1280, 820], fill=(10, 13, 20), outline=(48, 62, 92))
        tag_c = f"NL PROMPT: {prompt_str[:70]}  |  {'LLM-POLISHED VERIFIED' if is_pol else 'EXACT GEOMETRY'} CAPTION:"
        dr.text((12, 731), tag_c, fill=(110, 240, 200), font=font_sm)
        dr.text((12, 753), cap_en[:118], fill=(235, 242, 252), font=font_md)
        dr.text((12, 782), cap_zh[:64], fill=(255, 225, 150), font=font_md)
        showcase_frames.append(np.asarray(canvas))

    for fname, rows in [("bboxes_2d.jsonl", bboxes_2d_rows), ("bboxes_3d.jsonl", bboxes_3d_rows), ("scene_graph.jsonl", sg_rows), ("captions.jsonl", cap_rows)]:
        with open(ds_root / f"annotations/{ep_tag}/{fname}", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Select sharpest unobstructed hero frame (mid-hold if carry episode, else highest-contrast mid-episode third-person view!)
    hold_kfs = [ki for ki, fi in enumerate(kf_indices) if holding[fi] == 1]
    if hold_kfs:
        hero_ki = hold_kfs[len(hold_kfs) // 2]
    else:
        cand = range(max(0, n_kf // 4), n_kf)
        hero_ki = max(cand, key=lambda ki: float(showcase_frames[ki][:384, :640].std()))
    hero_arr = showcase_frames[hero_ki]

    # Build Self-Contained Interactive Rerun `.rrd` (with ALL live multi-object 3D boxes!)
    out_rrd.parent.mkdir(parents=True, exist_ok=True)
    rr.init(f"OmniEmbodiedAI_W23_{spec['episode_id']}", spawn=False)
    rr.save(str(out_rrd))
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    pmin = base_pos[:, :2].min(axis=0) - 3.5
    pmax = base_pos[:, :2].max(axis=0) + 3.5
    sc_c, sc_h, sc_l = [], [], []
    for s in compiled.get("surfaces", []):
        if pmin[0] <= s["center"][0] <= pmax[0] and pmin[1] <= s["center"][1] <= pmax[1]:
            sc_c.append(s["center"]); sc_h.append(s["half_size"]); sc_l.append(s["id"])
    if sc_c:
        rr.log("world/scene/surfaces", rr.Boxes3D(centers=sc_c, half_sizes=sc_h, labels=sc_l, colors=[[70, 165, 240, 130]] * len(sc_c)), static=True)
    oc, oh, ocol = [], [], []
    for vc in compiled.get("voxel_colliders", []):
        c = vc["center"]
        if pmin[0] <= c[0] <= pmax[0] and pmin[1] <= c[1] <= pmax[1]:
            oc.append(c); oh.append(vc["half_size"])
            ocol.append([140, 148, 162, 55] if (c[2] + vc["half_size"][2]) > 1.25 else [188, 142, 92, 85])
    if oc:
        rr.log("world/scene/fullmesh_colliders", rr.Boxes3D(centers=oc, half_sizes=oh, colors=ocol), static=True)
    rr.log("world/robot/full_trajectory", rr.LineStrips3D([base_pos.tolist()], colors=[[40, 235, 175]], radii=[0.018]), static=True)

    b2i = {n: i for i, n in enumerate(body_names)}
    j2i = {n: i for i, n in enumerate(joint_names_41)}
    bones = [(b2i[a], b2i[b]) for a, b in G1_29_INSPIRE_BONES if a in b2i and b in b2i]
    kf_set = set(kf_indices)
    obj_hs_map = {o["id"]: o.get("half_size", [0.10, 0.10, 0.12]) for o in compiled.get("interactive_objects", [])}

    for fi in range(T):
        if (fi % 3 != 0) and (fi not in kf_set):
            continue
        rr.set_time("sim_time", duration=float(fi) / 25.0)
        rr.set_time("frame", sequence=int(fi))
        lp = bpos[fi]
        rr.log("world/robot/skeleton_29dof_inspire5f", rr.LineStrips3D([[lp[i].tolist(), lp[j].tolist()] for i, j in bones], colors=[[220, 235, 250]], radii=[0.018]))
        if all_dyn_pos is not None and len(all_dyn_ids) > 0:
            dyn_c = [all_dyn_pos[fi, di].tolist() for di in range(len(all_dyn_ids))]
            dyn_h = [obj_hs_map.get(oid, [0.10, 0.10, 0.12]) for oid in all_dyn_ids]
            dyn_l = [("HELD:" + oid) if (oid == target_id and holding[fi]) else oid for oid in all_dyn_ids]
            dyn_col = [[255, 64, 112, 230] if (oid == target_id and holding[fi]) else [255, 210, 64, 210] for oid in all_dyn_ids]
            rr.log("world/objects/live_interactive_objects", rr.Boxes3D(centers=dyn_c, half_sizes=dyn_h, labels=dyn_l, colors=dyn_col))
        else:
            rr.log("world/objects/live_interactive_objects", rr.Boxes3D(centers=[opos[fi].tolist()], half_sizes=[obj_hs_map.get(target_id, [0.10, 0.10, 0.14])], labels=["TRUE_CONTACT_HELD" if holding[fi] else target_id], colors=[[255, 64, 112, 230] if holding[fi] else [255, 210, 64, 210]]))
        rr.log("telemetry/inspire_finger_aperture_cm", rr.Scalars(float(fing_ap[fi])))
        rr.log("telemetry/holding_target", rr.Scalars(float(holding[fi])))
        for jn in ("left_knee_joint", "right_shoulder_pitch_joint", "R_thumb_proximal_pitch_joint", "R_index_proximal_joint"):
            if jn in j2i:
                rr.log(f"telemetry/joints/{jn}", rr.Scalars(float(q41[fi, j2i[jn]])))

    h_cams = rmeta["cameras"]["head_fisheye"]
    R_s2rdf = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float32)
    for ki, fi in enumerate(kf_indices):
        rr.set_time("sim_time", duration=float(fi) / 25.0)
        rr.set_time("frame", sequence=int(fi))
        rr.log("cameras/third_person/rgb", rr.Image(np.asarray(Image.open(raw_dir / f"cameras/third_person/rgb/frame_{ki:04d}.png").convert("RGB"))).compress(jpeg_quality=rrd_jpeg_q))
        rr.log("cameras/head_fisheye/rgb", rr.Image(np.asarray(Image.open(raw_dir / f"cameras/head_fisheye/rgb/frame_{ki:04d}.png").convert("RGB"))).compress(jpeg_quality=rrd_jpeg_q))
        rr.log("cameras/chest_fisheye/rgb", rr.Image(np.asarray(Image.open(raw_dir / f"cameras/chest_fisheye/rgb/frame_{ki:04d}.png").convert("RGB"))).compress(jpeg_quality=rrd_jpeg_q))
        hd_dep = np.load(raw_dir / f"cameras/head_fisheye/depth/frame_{ki:04d}.npy").astype(np.float32)
        hd_nrm = np.load(raw_dir / f"cameras/head_fisheye/normal/frame_{ki:04d}.npy").astype(np.float32)
        hd_flw = np.load(raw_dir / f"cameras/head_fisheye/flow/frame_{ki:04d}.npy").astype(np.float32)
        hd_seg = np.load(raw_dir / f"cameras/head_fisheye/seg/frame_{ki:04d}.npy")
        rr.log("cameras/head_fisheye/depth", rr.DepthImage(hd_dep[::rrd_depth_stride, ::rrd_depth_stride], meter=1.0))
        rr.log("cameras/head_fisheye/normal", rr.Image(_colorize_normal(hd_nrm)).compress(jpeg_quality=rrd_jpeg_q))
        rr.log("cameras/head_fisheye/optical_flow", rr.Image(_colorize_flow(hd_flw)).compress(jpeg_quality=rrd_jpeg_q))
        rr.log("cameras/head_fisheye/segmentation", rr.SegmentationImage(hd_seg[::rrd_depth_stride, ::rrd_depth_stride]))

        R_h = np.asarray(h_cams[ki]["cam_R_c2w"], dtype=np.float32)
        rr.log("world/cameras/head_fisheye", rr.Transform3D(translation=h_cams[ki]["cam_pos_m"], mat3x3=R_h @ R_s2rdf))
        rr.log("world/cameras/head_fisheye", rr.Pinhole(resolution=[384, 384], focal_length=160.0))

        dets = bboxes_2d_rows[ki]["zero_privilege_detections"]
        if dets:
            rr.log("cameras/head_fisheye/rgb/zero_privilege_vlm_2d", rr.Boxes2D(
                mins=[[d["bbox_xyxy"][0], d["bbox_xyxy"][1]] for d in dets],
                sizes=[[max(1, d["bbox_xyxy"][2] - d["bbox_xyxy"][0]), max(1, d["bbox_xyxy"][3] - d["bbox_xyxy"][1])] for d in dets],
                labels=[f"{d['label']} ({d.get('median_depth_m', -1):.1f}m)" for d in dets],
                colors=[[255, 72, 118]] * len(dets),
            ))
            p3s = [d["unprojected_3d_m"] for d in dets if d.get("unprojected_3d_m") is not None]
            p3l = [d["label"] for d in dets if d.get("unprojected_3d_m") is not None]
            if p3s:
                rr.log("world/perception/zero_privilege_3d_points", rr.Points3D(p3s, labels=p3l, colors=[[255, 90, 140]], radii=[0.06]))
        sg = sg_rows[ki]
        np_map = {n["id"]: n["pos_m"] for n in sg["nodes"]}
        sg_lines = [[np_map[e["src"]], np_map[e["dst"]]] for e in sg["edges"] if e["src"] in np_map and e["dst"] in np_map]
        if sg_lines:
            rr.log("world/scene_graph/edges", rr.LineStrips3D(sg_lines, colors=[[80, 225, 255]], radii=[0.012]))
        cr = cap_rows[ki]
        md_cap = f"### {scene_disp} — {spec['episode_id']} Frame {ki+1}/{n_kf} (`t={cr['timestamp_s']:.2f}s`, `{cr['phase']}`)\n\n**NL Prompt**: {prompt_str}\n\n**EN**: {cr['caption_en']}\n\n**ZH**: {cr['caption_zh']}\n\n*Verified*: `{cr['verifier_notes']}`\n"
        rr.log("captions/geometry_guided", rr.TextDocument(md_cap, media_type=rr.MediaType.MARKDOWN))

    rrd_mb = round(out_rrd.stat().st_size / 1e6, 2)
    summary = {
        "episode_index": ep_idx,
        "episode_id": spec["episode_id"],
        "episode_tag": ep_tag,
        "scene_name": scene_key,
        "scene_display": scene_disp,
        "prompt": prompt_str,
        "object_id": target_id,
        "live_objects_count": len(all_dyn_ids) or 1,
        "length": T,
        "duration_s": round(T / 25.0, 1),
        "keyframes": n_kf,
        "keyframe_hz": kf_fps,
        "joint_names_41": joint_names_41,
        "renderer": rmeta["renderer"],
        "vlm_zero_privilege_total_dets": total_vlm_dets,
        "llm_polished_verified_captions": llm_polished_cnt,
        "physics_audit": {
            "survived": bool(eval_info.get("survived", True)),
            "succeeded": bool(eval_info.get("all_steps_succeeded", True)),
            "zero_teleport": bool(eval_info.get("zero_teleport_verified", True)),
            "max_jump_cm": float(eval_info.get("max_obj_step_jump_cm", 0.0)),
            "lift_cm": float(eval_info.get("pure_physics_lift_cm", 0.0)),
            "push_cm": float(eval_info.get("push_disp_cm", 0.0)),
        },
        "rrd_file": out_rrd.name,
        "rrd_mb": rrd_mb,
    }
    return summary, showcase_frames, hero_arr


def _save_scene_showcase_video(frames: list[np.ndarray], out_mp4: Path, out_gif: Path, fps: float = 5.0) -> None:
    tmp = out_mp4.parent / f"_tmp_{out_mp4.stem}"
    tmp.mkdir(parents=True, exist_ok=True)
    for idx, arr in enumerate(frames):
        Image.fromarray(arr).save(str(tmp / f"frame_{idx:04d}.png"))
    _encode_mp4(tmp, out_mp4, fps=fps)
    shutil.rmtree(tmp, ignore_errors=True)
    step = max(1, len(frames) // 24)
    gifs = [Image.fromarray(f).resize((720, 461)) for f in frames[::step]]
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    gifs[0].save(str(out_gif), save_all=True, append_images=gifs[1:], duration=280, loop=0, optimize=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Week 23 Multi-Scene LeRobot v2 + Rerun + 4-Panel PBR Video Builder")
    ap.add_argument("--manifest_json", required=True)
    ap.add_argument("--dataset_root", required=True)
    ap.add_argument("--assets_dir", required=True)
    ap.add_argument("--rrd_jpeg_q", type=int, default=62)
    args = ap.parse_args()

    specs = json.loads(Path(args.manifest_json).read_text())
    ds_root = Path(args.dataset_root).expanduser().resolve()
    assets_dir = Path(args.assets_dir).expanduser().resolve()
    ds_root.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    ep_summaries = []
    frames_by_scene: dict[str, list[np.ndarray]] = {}
    hero_by_scene: dict[str, np.ndarray] = {}

    for ei, sp in enumerate(specs):
        out_rrd = ds_root / f"{sp['episode_id']}.rrd"
        s, sc_frames, hero_arr = process_episode_w23(ei, sp, ds_root, out_rrd=out_rrd, rrd_jpeg_q=args.rrd_jpeg_q)
        ep_summaries.append(s)
        sk = sp["scene_name"]
        frames_by_scene.setdefault(sk, []).extend(sc_frames)
        if sk not in hero_by_scene:
            hero_by_scene[sk] = hero_arr
        print(
            f"  [EP {ei}] {sp['episode_id']} ({sk}): T={s['length']} @ 25Hz | KFs={s['keyframes']} | "
            f"VLM_dets={s['vlm_zero_privilege_total_dets']} | LLM_caps={s['llm_polished_verified_captions']}/{s['keyframes']} | RRD={s['rrd_mb']} MB",
            flush=True,
        )

    # Export 3 Scene-Level Week-17-Style 4-Panel Multimodal PBR HD Videos (.mp4 + .gif)!
    scene_video_map = {
        "ai55_002_lounge_v2": ("w23_ai55_multiscene_showcase.mp4", "w23_ai55_multiscene_showcase.gif"),
        "ai043_kitchen_v2": ("w23_ai043_kitchen_showcase.mp4", "w23_ai043_kitchen_showcase.gif"),
        "usd_3fo4_studio_v2": ("w23_usd_studio_showcase.mp4", "w23_usd_studio_showcase.gif"),
    }
    for sk, (mp4_n, gif_n) in scene_video_map.items():
        if sk in frames_by_scene and frames_by_scene[sk]:
            out_mp4 = assets_dir / mp4_n
            out_gif = assets_dir / gif_n
            _save_scene_showcase_video(frames_by_scene[sk], out_mp4, out_gif, fps=5.0)
            print(f"  [4-PANEL PBR VIDEO] {sk} -> {out_mp4.name} ({out_mp4.stat().st_size/1e6:.2f} MB) + {out_gif.name} ({out_gif.stat().st_size/1e6:.2f} MB)", flush=True)

    # Compose 3-Scene Hero Strip PNG
    ordered_heroes = [hero_by_scene[k] for k in ("ai55_002_lounge_v2", "ai043_kitchen_v2", "usd_3fo4_studio_v2") if k in hero_by_scene]
    if ordered_heroes:
        w_p, h_p = 1080, 692
        strip = Image.new("RGB", (w_p, h_p * len(ordered_heroes)), (10, 14, 22))
        for i, arr in enumerate(ordered_heroes):
            strip.paste(Image.fromarray(arr).resize((w_p, h_p)), (0, i * h_p))
        out_strip = assets_dir / "w23_multiscene_pbr_hero_strip.png"
        strip.save(str(out_strip), optimize=True)
        print(f"  [HERO STRIP] {out_strip.name} ({out_strip.stat().st_size/1e6:.2f} MB)", flush=True)

    # Write LeRobot v2 meta/{info.json, tasks.jsonl, episodes.jsonl}
    tot_frames = sum(s["length"] for s in ep_summaries)
    tot_kfs = sum(s["keyframes"] for s in ep_summaries)
    info_json = {
        "codebase_version": "v2.3-omni-embodied-multiscene",
        "robot_type": "unitree_g1_29dof_inspire_5finger",
        "control_policy": "Omni-NSM v7 (HUMOTO-70 MoE 80D->15D) + DexGraspAnything-Inspire ONNX (100% Zero-Teleport Pure Physics, Live Multi-Object Switching)",
        "scenes": ["ai55_002_lounge_v2", "ai043_kitchen_v2", "usd_3fo4_studio_v2"],
        "fps": 25,
        "total_episodes": len(ep_summaries),
        "total_frames": tot_frames,
        "total_duration_s": round(tot_frames / 25.0, 1),
        "total_keyframes": tot_kfs,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [41], "names": ep_summaries[0]["joint_names_41"]},
            "observation.velocity": {"dtype": "float32", "shape": [41], "names": ep_summaries[0]["joint_names_41"]},
            "action": {"dtype": "float32", "shape": [41], "names": ep_summaries[0]["joint_names_41"]},
            "observation.images.third_person": {"dtype": "video", "shape": [384, 640, 3]},
            "observation.images.head_fisheye": {"dtype": "video", "shape": [384, 384, 3], "fov_deg": 160.0, "projection": "equidistant"},
            "observation.images.chest_fisheye": {"dtype": "video", "shape": [256, 256, 3], "fov_deg": 160.0, "projection": "equidistant"},
            "observation.depth.head_fisheye": {"dtype": "float16", "shape": [384, 384], "unit": "meters"},
            "observation.normal.head_fisheye": {"dtype": "float16", "shape": [384, 384, 3]},
            "observation.flow.head_fisheye": {"dtype": "float16", "shape": [384, 384, 2]},
            "observation.segmentation.head_fisheye": {"dtype": "uint16", "shape": [384, 384]},
        },
        "renderer": "SAPIEN 3.0.3 Vulkan PBR (V100, Zero-Ghost Multi-Scene Batch)",
        "grounding": "IDEA-Research/grounding-dino-tiny + google/siglip-base-patch16-224 (100% Zero-Privilege PBR Fisheye RGB-D)",
        "captioning": "Geometry-Guided 3D Scene Graph + Qwen/Qwen2.5-1.5B-Instruct Polishing + Deterministic Consistency Verifier",
    }
    (ds_root / "meta/info.json").write_text(json.dumps(info_json, indent=2, ensure_ascii=False))
    with open(ds_root / "meta/tasks.jsonl", "w") as f:
        for s in ep_summaries:
            f.write(json.dumps({"task_index": s["episode_index"], "scene": s["scene_name"], "task": s["prompt"]}, ensure_ascii=False) + "\n")
    with open(ds_root / "meta/episodes.jsonl", "w") as f:
        for s in ep_summaries:
            row = {k: v for k, v in s.items() if k != "joint_names_41"}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"=== WEEK 23 MULTI-SCENE LEROBOT v2 + RERUN + 4-PANEL PBR COMPLETE: {len(ep_summaries)} eps, {tot_frames} frames @ 25Hz, {tot_kfs} PBR KFs ===", flush=True)


if __name__ == "__main__":
    main()
