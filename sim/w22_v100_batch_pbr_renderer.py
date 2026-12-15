"""Week 22 (Route 3): High-Throughput V100 SAPIEN 3 Vulkan PBR Multi-Episode Batch Renderer!

Loads the 480 MB textured `scene_static_pbr.glb` + 18 zero-ghost interactive `.glb`s + 64-link
Unitree G1 29-DoF + Inspire 5-Finger robot ONCE into GPU memory, then batch-renders N episodes
back-to-back with synchronized:
  - `third_person` (640x384 RGB)
  - `head_fisheye` (384x384 160-deg Equidistant Fisheye RGB + Metric Depth + Surface Normals + Optical Flow + Instance Seg)
  - `chest_fisheye` (256x256 160-deg Equidistant Fisheye RGB + Metric Depth + Instance Seg)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import sapien
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "sim"))

from v100_sapien_pbr_multimodal import (
    SapienFisheye160Rig,
    _lookat_sapien_pose,
    _parse_g1_visual_meshes,
    _quat_wxyz_to_mat,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Week 22 V100 SAPIEN 3 PBR Multi-Episode Batch Renderer")
    ap.add_argument("--pbr_glb_dir", required=True)
    ap.add_argument("--compiled_scene", required=True)
    ap.add_argument("--g1_xml", required=True)
    ap.add_argument("--episodes_json", required=True, help="JSON list of {episode_id, traj_npz, out_dir}")
    ap.add_argument("--num_keyframes", type=int, default=32)
    args = ap.parse_args()

    t0_all = time.time()
    glb_dir = Path(args.pbr_glb_dir).expanduser().resolve()
    cdir = Path(args.compiled_scene).expanduser().resolve()
    episodes = json.loads(Path(args.episodes_json).read_text())
    compiled = json.loads((cdir / "compiled_scene.json").read_text())
    glb_man = json.loads((glb_dir / "pbr_glb_manifest.json").read_text())

    # 1. Build SAPIEN 3 Vulkan PBR Scene ONCE with room-bounds-adaptive studio lighting!
    sapien.render.set_camera_shader_dir("default")
    scene = sapien.Scene()
    scene.set_timestep(1.0 / 50.0)
    scene.set_ambient_light([0.55, 0.53, 0.51])
    scene.add_directional_light([0.35, -0.45, -0.82], [1.15, 1.12, 1.08], shadow=False)
    rb_xy = compiled.get("room_bounds_xy", {"min": [0.0, 0.0], "max": [6.0, 6.0]})
    x0_r, y0_r = float(rb_xy["min"][0]), float(rb_xy["min"][1])
    x1_r, y1_r = float(rb_xy["max"][0]), float(rb_xy["max"][1])
    for fx, fy in ((0.30, 0.30), (0.70, 0.30), (0.30, 0.70), (0.70, 0.70)):
        scene.add_point_light([x0_r + fx * (x1_r - x0_r), y0_r + fy * (y1_r - y0_r), 2.75], [5.8, 5.6, 5.2])

    sb = scene.create_actor_builder()
    sb.add_visual_from_file(str(glb_dir / glb_man["static_glb"]))
    static_actor = sb.build_kinematic(name="ai55_static_pbr")
    static_actor.set_pose(sapien.Pose())

    inter_actors: dict[str, sapien.Entity] = {}
    inter_rest_pose: dict[str, sapien.Pose] = {}
    inter_meta_by_id = {o["id"]: o for o in compiled.get("interactive_objects", [])}
    base_seg_map: dict[int, dict[str, Any]] = {
        int(static_actor.per_scene_id): {"entity_id": "room_static", "category": "Wall", "is_target": False}
    }
    for it in glb_man["interactive_objects"]:
        oid = it["id"]
        oglb = glb_dir / it["glb"]
        if not oglb.exists():
            continue
        ab = scene.create_actor_builder()
        ab.add_visual_from_file(str(oglb))
        ent = ab.build_kinematic(name=f"iobj_{oid}")
        rp = sapien.Pose(p=np.array(it["center_m"], dtype=np.float32))
        ent.set_pose(rp)
        inter_actors[oid] = ent
        inter_rest_pose[oid] = rp
        om = inter_meta_by_id.get(oid, {})
        base_seg_map[int(ent.per_scene_id)] = {"entity_id": oid, "category": om.get("category", "Prop"), "is_target": False}

    # Build 64-link G1 29-DoF + Inspire 5-finger articulated robot ONCE!
    tr0 = np.load(episodes[0]["traj_npz"], allow_pickle=True)
    body_names_ref = [str(x) for x in tr0["body_names"]]
    meshdir, mesh_files, body_geoms = _parse_g1_visual_meshes(Path(args.g1_xml))
    g1_actors: dict[str, sapien.Entity] = {}
    for bn in body_names_ref:
        glist = body_geoms.get(bn, [])
        if not glist:
            continue
        rb = scene.create_actor_builder()
        for gi in glist:
            sf = meshdir / mesh_files.get(gi["mesh"], "")
            if not sf.exists():
                continue
            mat = sapien.render.RenderMaterial(base_color=gi["rgba"], metallic=0.25, roughness=0.38)
            rb.add_visual_from_file(
                str(sf),
                pose=sapien.Pose(p=np.array(gi["pos"], np.float32), q=np.array(gi["quat"], np.float32)),
                material=mat,
            )
        ent = rb.build_kinematic(name=f"g1_{bn}")
        g1_actors[bn] = ent
        base_seg_map[int(ent.per_scene_id)] = {"entity_id": f"g1_{bn}", "category": "g1_robot", "is_target": False}

    head_rig = SapienFisheye160Rig(scene, "head_fisheye", out_size=384, face_size=256, fov_deg=160.0)
    chest_rig = SapienFisheye160Rig(scene, "chest_fisheye", out_size=256, face_size=192, fov_deg=160.0)
    tp_cam = scene.add_camera("third_person", 640, 384, math.radians(58.0), 0.05, 50.0)

    def _pitch_down_mat(deg: float) -> np.ndarray:
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)

    R_pitch_head = _pitch_down_mat(16.0)
    R_pitch_chest = _pitch_down_mat(28.0)
    print(f"=== SAPIEN 3 PBR SCENE LOADED ONCE in {time.time() - t0_all:.1f}s ({len(episodes)} episodes queued!) ===", flush=True)

    # 2. Batch-render ALL episodes!
    for ep in episodes:
        t_ep = time.time()
        out_dir = Path(ep["out_dir"]).expanduser().resolve()
        for sub in (
            "cameras/third_person/rgb",
            "cameras/head_fisheye/rgb", "cameras/head_fisheye/depth", "cameras/head_fisheye/normal", "cameras/head_fisheye/flow", "cameras/head_fisheye/seg",
            "cameras/chest_fisheye/rgb", "cameras/chest_fisheye/depth", "cameras/chest_fisheye/seg",
        ):
            (out_dir / sub).mkdir(parents=True, exist_ok=True)

        # Reset all interactive objects to rest poses before rendering this episode
        for oid, ent in inter_actors.items():
            ent.set_pose(inter_rest_pose[oid])

        tr = np.load(ep["traj_npz"], allow_pickle=True)
        body_names = [str(x) for x in tr["body_names"]]
        body_pos = tr["body_pos"]
        body_quat = tr["body_quat"]
        box_pos = tr["box_pos"]
        box_quat = tr["box_quat"]
        all_dyn_ids = [str(x) for x in tr["all_dyn_ids"]] if "all_dyn_ids" in tr else []
        all_dyn_pos = tr["all_dyn_pos"] if "all_dyn_pos" in tr else None
        all_dyn_quat = tr["all_dyn_quat"] if "all_dyn_quat" in tr else None
        target_id = str(tr["object_id"][0]) if "object_id" in tr else ""
        T_total = int(body_pos.shape[0])

        # Hide any static sibling prop sitting on the exact relocated blind-test spot (e.g. Bottle395 on Prop170's bar spot)
        active_dyn_set = set(all_dyn_ids) if all_dyn_ids else ({target_id} if target_id else set())
        if target_id and target_id in inter_actors:
            p0_t = box_pos[0].astype(np.float64)
            for oid, ent in inter_actors.items():
                if oid not in active_dyn_set:
                    if float(np.linalg.norm(np.asarray(inter_rest_pose[oid].p, dtype=np.float64)[:2] - p0_t[:2])) < 0.18:
                        ent.set_pose(sapien.Pose(p=np.array([0.0, 0.0, -50.0], dtype=np.float32)))

        # Mark target in segmentation palette
        seg_map = {str(k): dict(v, is_target=(v["entity_id"] == target_id)) for k, v in base_seg_map.items()}
        n_kf = max(8, min(args.num_keyframes, T_total))
        kf_indices = np.linspace(0, T_total - 1, n_kf, dtype=np.int32).tolist()
        torso_bi = body_names.index("torso_link")
        pelvis_bi = body_names.index("pelvis")

        tp_meta, head_meta, chest_meta = [], [], []
        prev_gray = None
        for ki, fi in enumerate(kf_indices):
            ts = round(float(fi) / 25.0, 3)
            for bi, bn in enumerate(body_names):
                if bn in g1_actors:
                    g1_actors[bn].set_pose(sapien.Pose(p=body_pos[fi, bi], q=body_quat[fi, bi]))
            if all_dyn_pos is not None and len(all_dyn_ids) > 0:
                for di_o, oid_d in enumerate(all_dyn_ids):
                    if oid_d in inter_actors:
                        inter_actors[oid_d].set_pose(sapien.Pose(p=all_dyn_pos[fi, di_o], q=all_dyn_quat[fi, di_o]))
            elif target_id and target_id in inter_actors:
                inter_actors[target_id].set_pose(sapien.Pose(p=box_pos[fi], q=box_quat[fi]))

            t_pos = body_pos[fi, torso_bi].astype(np.float64)
            R_t = _quat_wxyz_to_mat(body_quat[fi, torso_bi])
            h_pos = t_pos + R_t @ np.array([0.145, 0.0, 0.455])
            R_h = R_t @ R_pitch_head
            c_pos = t_pos + R_t @ np.array([0.165, 0.0, 0.235])
            R_c = R_t @ R_pitch_chest

            p_pos = body_pos[fi, pelvis_bi].astype(np.float64)
            # Keep third-person camera INSIDE room bounds so walls never block the shot in tighter kitchens/studios!
            cx_r, cy_r = 0.5 * (x0_r + x1_r), 0.5 * (y0_r + y1_r)
            in_dx = 1.45 if p_pos[0] < cx_r else -1.45
            in_dy = 1.45 if p_pos[1] < cy_r else -1.45
            if "ai55" in cdir.name.lower():
                tp_pos = p_pos + np.array([-1.65, 1.55, 1.25])
            else:
                tp_pos = np.array([
                    np.clip(p_pos[0] + in_dx, x0_r + 0.45, x1_r - 0.45),
                    np.clip(p_pos[1] + in_dy, y0_r + 0.45, y1_r - 0.45),
                    p_pos[2] + 1.15,
                ], dtype=np.float64)
            tp_look = p_pos + np.array([0.10, 0.0, 0.14])
            tp_cam.set_pose(_lookat_sapien_pose(tp_pos, tp_look))

            hd = head_rig.capture(h_pos, R_h)
            ch = chest_rig.capture(c_pos, R_c)
            tp_cam.take_picture()
            tp_rgb = np.clip(tp_cam.get_picture("Color")[:, :, :3] * 255.0, 0, 255).astype(np.uint8)

            gray = cv2.cvtColor(hd["rgb"], cv2.COLOR_RGB2GRAY)
            flow = np.zeros((hd["rgb"].shape[0], hd["rgb"].shape[1], 2), dtype=np.float32) if prev_gray is None else cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0).astype(np.float32)
            prev_gray = gray

            Image.fromarray(tp_rgb).save(str(out_dir / f"cameras/third_person/rgb/frame_{ki:04d}.png"))
            Image.fromarray(hd["rgb"]).save(str(out_dir / f"cameras/head_fisheye/rgb/frame_{ki:04d}.png"))
            np.save(out_dir / f"cameras/head_fisheye/depth/frame_{ki:04d}.npy", hd["depth"].astype(np.float16))
            np.save(out_dir / f"cameras/head_fisheye/normal/frame_{ki:04d}.npy", hd["normal"].astype(np.float16))
            np.save(out_dir / f"cameras/head_fisheye/flow/frame_{ki:04d}.npy", flow.astype(np.float16))
            np.save(out_dir / f"cameras/head_fisheye/seg/frame_{ki:04d}.npy", hd["seg"])

            Image.fromarray(ch["rgb"]).save(str(out_dir / f"cameras/chest_fisheye/rgb/frame_{ki:04d}.png"))
            np.save(out_dir / f"cameras/chest_fisheye/depth/frame_{ki:04d}.npy", ch["depth"].astype(np.float16))
            np.save(out_dir / f"cameras/chest_fisheye/seg/frame_{ki:04d}.npy", ch["seg"])

            tp_meta.append({"keyframe_idx": ki, "traj_idx": int(fi), "timestamp_s": ts, "cam_pos_m": [round(float(v), 4) for v in tp_pos]})
            head_meta.append({"keyframe_idx": ki, "traj_idx": int(fi), "timestamp_s": ts, "cam_pos_m": [round(float(v), 4) for v in h_pos], "cam_R_c2w": np.round(R_h, 5).tolist()})
            chest_meta.append({"keyframe_idx": ki, "traj_idx": int(fi), "timestamp_s": ts, "cam_pos_m": [round(float(v), 4) for v in c_pos], "cam_R_c2w": np.round(R_c, 5).tolist()})

        (out_dir / "segmentation_palette.json").write_text(json.dumps(seg_map, indent=2, ensure_ascii=False))
        (out_dir / "render_metadata.json").write_text(json.dumps({
            "renderer": "SAPIEN 3.0.3 Vulkan PBR (V100, Zero-Ghost Batch)",
            "episode_id": ep["episode_id"],
            "target_id": target_id,
            "total_traj_frames_25hz": T_total,
            "num_keyframes": n_kf,
            "keyframe_indices": kf_indices,
            "elapsed_s": round(time.time() - t_ep, 2),
            "cameras": {"third_person": tp_meta, "head_fisheye": head_meta, "chest_fisheye": chest_meta},
        }, indent=2, ensure_ascii=False))
        print(f"  [BATCH PBR DONE] {ep['episode_id']} ({target_id}): {n_kf} KFs x 3 views in {time.time() - t_ep:.1f}s!", flush=True)

    print(f"=== ALL {len(episodes)} EPISODES RENDERED IN {time.time() - t0_all:.1f}s TOTAL! ===", flush=True)


if __name__ == "__main__":
    main()
