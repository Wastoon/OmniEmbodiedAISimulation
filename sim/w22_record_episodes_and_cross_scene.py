"""Week 22 (Route 1 + Route 3): Verify New Pure-Physics `push_object` Primitive, Record Verified 25 Hz
Multi-Episode `Omni-NSM v7` Trajectories for V100 SAPIEN 3 PBR Rendering, and Audit Cross-Scene
Generalization across ALL 3 Real 3D Room Assets (`AI55_002`, `AI043_001`, `3FO4K5IX34GN`)!
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "sim"))

from dexgrasp_inspire_solver import audit_scene_grasp_affordances
from esdf_navigator import ESDFMap
from llm_task_graph_planner import LLMTaskGraphPlanner
from w18_true_contact_dex_agent import _pick_spawn_for_object
from w21_humoto_nsm_v7_scene_agent import HumotoNSMv7SceneExecutor


def main() -> None:
    ap = argparse.ArgumentParser(description="Week 22 Episode Recorder + Push Primitive + Cross-Scene Audit")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--g1_xml", default=str(REPO_ROOT / "assets_robots/g1_description/g1_29dof_inspire.xml"))
    ap.add_argument("--nsm_v7_onnx", default=str(REPO_ROOT / "checkpoints/g1_15dof_humoto_nsm_v7_moe.onnx"))
    ap.add_argument("--diff_onnx", default=str(REPO_ROOT / "checkpoints/dexgrasp_anything_inspire_diff.onnx"))
    ap.add_argument("--diff_meta", default=str(REPO_ROOT / "checkpoints/dexgrasp_anything_inspire_diff_meta.json"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cdir_ai55 = REPO_ROOT / "assets_compiled/ai55_002_lounge_v2"
    scene_ai55 = json.loads((cdir_ai55 / "compiled_scene.json").read_text())
    em_ai55 = ESDFMap(cdir_ai55)
    aff_ai55 = audit_scene_grasp_affordances(cdir_ai55, em_ai55)
    by_id = {o["id"]: o for o in scene_ai55["interactive_objects"]}
    surfs = {s["id"]: s for s in scene_ai55["surfaces"]}
    tbl109 = surfs["ai55_002_furniture_109"]
    p170 = dict(by_id["ai55_002_prop_170"])
    b395 = dict(by_id["ai55_002_bottle_395"])
    b395["center"] = [float(p170["center"][0]), float(p170["center"][1]), float(p170["z_min"]) + 0.5 * float(b395["size_m"][2])]
    b395["z_min"] = float(p170["z_min"])
    s28 = dict(by_id["ai55_002_prop_sculpture_28"])

    planner = LLMTaskGraphPlanner(use_local_qwen=False)
    report: dict[str, Any] = {"episodes": [], "push_test": {}, "cross_scene": []}

    # 1. Record 3 Diverse Verified 25 Hz Episodes in AI55_002 (Pick-Carry-Place+Wave, Unseen Bottle Carry, Pure-Physics Push+Wave!)
    print("\n=== [1/2] RECORDING 3 DIVERSE VERIFIED 25 Hz EPISODES IN AI55_002 ===", flush=True)
    ep_defs = [
        ("ep000000_prop170", "prop170", "把吧台上的摆件拿到咖啡桌上放稳，然后挥挥手", p170, "pick_wave"),
        ("ep000001_bottle395", "bottle395", "把吧台上的未见酒瓶拿到咖啡桌上放稳", b395, "pick_only"),
        ("ep000002_prop170_push", "prop170_push", "把吧台上的摆件推一下，然后挥挥手", p170, "push_wave"),
    ]
    for ep_id, short_tag, prompt, om, mode_tag in ep_defs:
        sxy, syaw = _pick_spawn_for_object(em_ai55, scene_ai55, om)
        exe = HumotoNSMv7SceneExecutor(
            args.g1_xml, cdir_ai55, args.nsm_v7_onnx, sxy, syaw, om, tbl109,
            args.diff_onnx, args.diff_meta, record_traj=True,
        )
        if mode_tag == "push_wave":
            r = exe.run_nl_plan(prompt, planner, scene_ai55, aff_ai55, om["id"], tbl109["id"])
            report["push_test"] = r
            succ = bool(r.get("all_steps_succeeded"))
            lift_cm = 0.0
        else:
            r = exe.execute_pick_carry_place(om, tbl109)
            skill_ok = True
            if mode_tag == "pick_wave" and not exe.fell:
                sr = exe.execute_skill("wave", duration_s=2.6)
                skill_ok = bool(sr.get("succeeded"))
            succ = bool(r.get("succeeded") and skill_ok and not exe.fell)
            lift_cm = float(r.get("pure_physics_lift_cm", 0.0))
        traj_p = exe.save_traj_npz(out_dir / f"{ep_id}_traj.npz")
        ev = {
            "episode_id": ep_id,
            "short_tag": short_tag,
            "prompt": prompt,
            "object_id": om["id"],
            "dest_surface_id": tbl109["id"],
            "survived": not exe.fell,
            "succeeded": succ,
            "zero_teleport_verified": bool(exe.max_obj_step_jump_cm < 5.0),
            "max_obj_step_jump_cm": round(exe.max_obj_step_jump_cm, 2),
            "max_penetration_mm": round(exe.max_pen_mm, 2),
            "collision_steps": int(exe.collision_steps),
            "pure_physics_lift_cm": lift_cm,
            "frames_25hz": len(exe._traj_buf["base_pos"]),
            "duration_s": round(exe.step_idx * 0.02, 2),
            "traj_npz": str(traj_p),
            "details": r,
        }
        ev_p = out_dir / f"{ep_id}_eval.json"
        ev_p.write_text(json.dumps(ev, indent=2, ensure_ascii=False))
        report["episodes"].append({"eval_json": str(ev_p), **ev})
        print(f"  [RECORDED {ep_id}] surv={ev['survived']} succ={ev['succeeded']} lift=+{ev['pure_physics_lift_cm']:.1f}cm jump={ev['max_obj_step_jump_cm']}cm frames={ev['frames_25hz']} ({traj_p.stat().st_size/1e6:.2f} MB)", flush=True)

    # 2. Zero-Code-Change Cross-Scene Validation on AI043_001 Kitchen & USD 3FO4 Studio!
    print("\n=== [2/2] ZERO-CODE-CHANGE CROSS-SCENE AUDIT (AI043 Kitchen + USD 3FO4 Studio) ===", flush=True)
    for sc_name, sc_prompt in [
        ("ai043_kitchen_v2", "走到最近的碗旁边摸一下，然后挥挥手"),
        ("usd_3fo4_studio_v2", "走到房间里的纸箱旁边摸一下，然后庆祝一下"),
    ]:
        sc_dir = REPO_ROOT / "assets_compiled" / sc_name
        sc_data = json.loads((sc_dir / "compiled_scene.json").read_text())
        sc_em = ESDFMap(sc_dir)
        sc_aff = audit_scene_grasp_affordances(sc_dir, sc_em)
        # Pick best edge-reachable interactive object in that unseen room!
        cands = [o for o in sc_data.get("interactive_objects", []) if sc_aff.get(o["id"], {}).get("reachable_for_true_contact")]
        if not cands:
            cands = sorted(sc_data.get("interactive_objects", []), key=lambda o: sc_aff.get(o["id"], {}).get("dock_dist_m", 9.9))
        om = cands[0]
        ds = sc_data["surfaces"][0]
        sxy, syaw = _pick_spawn_for_object(sc_em, sc_data, om)
        exe = HumotoNSMv7SceneExecutor(
            args.g1_xml, sc_dir, args.nsm_v7_onnx, sxy, syaw, om, ds,
            args.diff_onnx, args.diff_meta, record_traj=False,
        )
        # Test full ESDF navigation + planted touch + expressive skill (plus pure-physics push on native object!)
        r_nav = exe.run_nl_plan(sc_prompt, planner, sc_data, sc_aff, om["id"], ds["id"])
        report["cross_scene"].append({
            "scene": sc_name,
            "vcols": len(sc_data.get("voxel_colliders", [])),
            "target_object": om["id"],
            "prompt": sc_prompt,
            "survived": r_nav["survived"],
            "all_steps_succeeded": r_nav["all_steps_succeeded"],
            "zero_teleport": r_nav["zero_teleport_verified"],
            "max_jump_cm": r_nav["max_obj_step_jump_cm"],
            "duration_s": r_nav["duration_s"],
        })
        print(f"  [CROSS-SCENE {sc_name}] obj={om['id']} surv={r_nav['survived']} succ={r_nav['all_steps_succeeded']} dur={r_nav['duration_s']}s", flush=True)

    rep_p = out_dir / "w22_episodes_and_cross_scene_report.json"
    rep_p.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n=== SAVED REPORT: {rep_p} ===", flush=True)


if __name__ == "__main__":
    main()
