"""Week 22 (Route 2): V100 SAPIEN 3 Vulkan PBR 160-deg Fisheye Active-Vision Scanner!

Renders textured 160-deg Equidistant Fisheye RGB + Metric Depth directly from the real
`AI55_002` PBR `.glb` (`scene_static_pbr.glb` + 18 individual interactive object `.glb`s,
ZERO ghost!) at arbitrary robot spawn/exploration viewpoints `(x, y, yaw)` so downstream
Zero-Oracle `GroundingDINO-tiny + SigLIP + Depth` can discover and 3D-localize target
objects and destination tables purely from photorealistic egocentric pixels!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import sapien
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "sim"))

from v100_sapien_pbr_multimodal import SapienFisheye160Rig


def _yaw_pitch_mat(yaw_rad: float, pitch_down_deg: float = 16.0) -> np.ndarray:
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pr = math.radians(pitch_down_deg)
    cp, sp = math.cos(pr), math.sin(pr)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    return Rz @ Ry


def main() -> None:
    ap = argparse.ArgumentParser(description="V100 SAPIEN 3 PBR 160-deg Fisheye Zero-Oracle Active-Vision Scanner")
    ap.add_argument("--pbr_glb_dir", required=True, help="Directory with scene_static_pbr.glb + pbr_glb_manifest.json")
    ap.add_argument("--scan_plan_json", required=True, help="JSON list of viewpoints: [{id, pos_m, yaw_rad, pitch_deg, overrides}]")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--out_size", type=int, default=384)
    args = ap.parse_args()

    t0 = time.time()
    glb_dir = Path(args.pbr_glb_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    glb_man = json.loads((glb_dir / "pbr_glb_manifest.json").read_text())
    plan = json.loads(Path(args.scan_plan_json).read_text())

    sapien.render.set_camera_shader_dir("default")
    scene = sapien.Scene()
    scene.set_timestep(1.0 / 50.0)
    scene.set_ambient_light([0.55, 0.53, 0.51])
    scene.add_directional_light([0.35, -0.45, -0.82], [1.18, 1.15, 1.10], shadow=False)
    scene.add_point_light([13.2, -0.2, 2.7], [7.5, 7.2, 6.6])
    scene.add_point_light([11.8, -3.8, 2.7], [7.0, 6.8, 6.2])
    scene.add_point_light([9.5, -2.5, 2.8], [6.0, 5.8, 5.4])

    sb = scene.create_actor_builder()
    sb.add_visual_from_file(str(glb_dir / glb_man["static_glb"]))
    static_actor = sb.build_kinematic(name="ai55_static_pbr")
    static_actor.set_pose(sapien.Pose())

    inter_actors: dict[str, sapien.Entity] = {}
    default_pos: dict[str, np.ndarray] = {}
    for it in glb_man["interactive_objects"]:
        oid = it["id"]
        oglb = glb_dir / it["glb"]
        if not oglb.exists():
            continue
        ab = scene.create_actor_builder()
        ab.add_visual_from_file(str(oglb))
        ent = ab.build_kinematic(name=f"iobj_{oid}")
        p0 = np.array(it["center_m"], dtype=np.float32)
        ent.set_pose(sapien.Pose(p=p0))
        inter_actors[oid] = ent
        default_pos[oid] = p0

    rig = SapienFisheye160Rig(scene, "head_fisheye_scan", out_size=args.out_size, face_size=256, fov_deg=160.0)
    meta_out: list[dict[str, Any]] = []

    for vp in plan["viewpoints"]:
        vid = str(vp["id"])
        # Reset objects then apply any test-time pose overrides (e.g. placing UNSEEN Bottle395 at bar edge!)
        for oid, ent in inter_actors.items():
            ent.set_pose(sapien.Pose(p=default_pos[oid]))
        for oid, pos3 in (vp.get("object_overrides") or {}).items():
            if oid in inter_actors:
                inter_actors[oid].set_pose(sapien.Pose(p=np.array(pos3, dtype=np.float32)))

        cam_pos = np.array(vp["cam_pos_m"], dtype=np.float64)
        R_c2w = _yaw_pitch_mat(float(vp["yaw_rad"]), float(vp.get("pitch_deg", 16.0)))
        res = rig.capture(cam_pos, R_c2w)
        rgb_path = out_dir / f"{vid}_rgb.png"
        dep_path = out_dir / f"{vid}_depth.npy"
        Image.fromarray(res["rgb"]).save(str(rgb_path))
        np.save(str(dep_path), res["depth"].astype(np.float16))
        meta_out.append({
            "id": vid,
            "task_tag": vp.get("task_tag", ""),
            "rgb": rgb_path.name,
            "depth": dep_path.name,
            "fov_deg": 160.0,
            "size": args.out_size,
            "cam_pos_m": [round(float(v), 4) for v in cam_pos],
            "cam_R_c2w": [[round(float(x), 5) for x in r] for r in R_c2w],
        })

    (out_dir / "scan_manifest.json").write_text(json.dumps({
        "renderer": "SAPIEN 3.0.3 Vulkan PBR (V100)",
        "elapsed_s": round(time.time() - t0, 2),
        "viewpoints": meta_out,
    }, indent=2, ensure_ascii=False))
    print(f"=== V100 PBR 160-DEG FISHEYE SCAN DONE: {len(meta_out)} views in {time.time()-t0:.2f}s ===", flush=True)


if __name__ == "__main__":
    main()
