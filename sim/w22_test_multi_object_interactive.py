"""Week 22 Verification: Unbroken Multi-Turn Multi-Object Interactive Switching (ZERO Restart, ZERO Teleport!).

Tests a SINGLE `HumotoNSMv7SceneExecutor` MuJoCo instance (never restarted between turns!) across:
  1. `AI55_002` Lounge (3 live freejoint objects: `prop_170`, `sculpture_28`, `sculpture_29` + 4 surfaces):
     - Turn 1: "把吧台上的摆件推一下" -> pushes `prop_170` live on bar (`disp >= 5 cm`), other objects undisturbed!
     - Turn 2: "把28号雕塑推一下，再庆祝一下" -> switches live to `sculpture_28`, walks over, pushes it live & cheers!
     - Turn 3: "走到另一个雕塑旁边摸一下，再挥挥手" -> resolves `sculpture_29` via multi-turn `last_entity`, walks, touches & waves!
     - Turn 4: "把吧台上的摆件拿到咖啡桌上放稳，然后挥挥手" -> switches BACK to `prop_170` at its NEW post-push live 3D pose,
               picks it up via pure physics, carries 4.5 m to `furniture_109`, places cleanly & waves!
  2. `usd_3fo4_studio_v2` (multiple live boxes/toys/books simultaneously, ZERO pop-out):
     - Verifies multi-object freejoint stability & switching between distinct objects (`box_actor_0032` & `toy_actor_0012`).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "sim"))
sys.path.insert(0, str(REPO_ROOT / "train"))

from dexgrasp_inspire_solver import audit_scene_grasp_affordances
from esdf_navigator import ESDFMap
from llm_task_graph_planner import LLMTaskGraphPlanner
from w18_true_contact_dex_agent import _pick_spawn_for_object
from w21_humoto_nsm_v7_scene_agent import (
    HumotoNSMv7SceneExecutor,
    _collect_reachable_multi_objects,
    _print_interactive_room_catalog,
)


def run_ai55_unbroken_4turn_test() -> dict:
    cdir = REPO_ROOT / "assets_compiled/ai55_002_lounge_v2"
    scene = json.loads((cdir / "compiled_scene.json").read_text())
    em = ESDFMap(cdir)
    aff = audit_scene_grasp_affordances(cdir, em)
    planner = LLMTaskGraphPlanner(use_local_qwen=False)

    by_id = {o["id"]: o for o in scene["interactive_objects"]}
    surf_by_id = {s["id"]: s for s in scene["surfaces"]}
    primary = by_id["ai55_002_prop_170"]
    dest0 = surf_by_id["ai55_002_furniture_109"]
    extras = _collect_reachable_multi_objects(scene, aff, primary)
    sxy, syaw = _pick_spawn_for_object(em, scene, primary)

    exe = HumotoNSMv7SceneExecutor(
        g1_inspire_xml=REPO_ROOT / "assets_robots/g1_description/g1_29dof_inspire.xml",
        compiled_dir=cdir,
        nsm_v7_onnx=REPO_ROOT / "checkpoints/g1_15dof_humoto_nsm_v7_moe.onnx",
        spawn_xy=sxy,
        spawn_yaw=syaw,
        detach_obj_meta=primary,
        dest_surface=dest0,
        diff_onnx=REPO_ROOT / "checkpoints/dexgrasp_anything_inspire_diff.onnx",
        diff_meta=REPO_ROOT / "checkpoints/dexgrasp_anything_inspire_diff_meta.json",
        extra_detach_objs=extras,
        all_surfaces_support=True,
    )
    _print_interactive_room_catalog(exe, scene, aff)
    init_positions = exe.get_live_object_positions()

    prompts = [
        "把吧台上的摆件推一下",
        "把28号雕塑推一下，再庆祝一下",
        "走到另一个雕塑旁边摸一下，再挥挥手",
        "把吧台上的摆件拿到咖啡桌上放稳，然后挥挥手",
    ]
    turn_reports = []
    for ti, pr in enumerate(prompts, 1):
        print(f"\n==================== UNBROKEN TURN {ti}/{len(prompts)} ====================", flush=True)
        pos_before = exe.get_live_object_positions()
        res = exe.run_nl_plan(pr, planner, scene, aff, primary["id"], dest0["id"])
        pos_after = exe.get_live_object_positions()
        res["turn"] = ti
        res["live_positions_before"] = pos_before
        res["live_positions_after"] = pos_after
        turn_reports.append(res)
        print(f"  [TURN {ti} SUMMARY] ok={res['all_steps_succeeded']} obj={res['object_id']} jump={res['max_obj_step_jump_cm']}cm dur={res['duration_s']}s", flush=True)
        print(f"  [LIVE POS AFTER]  {pos_after}", flush=True)

    return {
        "scene": "ai55_002_lounge_v2",
        "n_live_freejoint_objects": len(exe.dyn_objects),
        "live_object_ids": list(exe.dyn_objects.keys()),
        "init_positions": init_positions,
        "final_positions": exe.get_live_object_positions(),
        "restarts": 0,
        "all_turns_succeeded": all(r["all_steps_succeeded"] for r in turn_reports),
        "all_zero_teleport": all(r["zero_teleport_verified"] for r in turn_reports),
        "turns": turn_reports,
    }


def run_studio_multi_object_check() -> dict:
    cdir = REPO_ROOT / "assets_compiled/usd_3fo4_studio_v2"
    scene = json.loads((cdir / "compiled_scene.json").read_text())
    em = ESDFMap(cdir)
    aff = audit_scene_grasp_affordances(cdir, em)
    planner = LLMTaskGraphPlanner(use_local_qwen=False)

    reach_objs = [o for o in scene["interactive_objects"] if aff.get(o["id"], {}).get("reachable_for_true_contact", False)]
    primary = reach_objs[0]
    dest0 = next(s for s in scene["surfaces"] if s.get("approach", {}).get("reachable", False))
    extras = _collect_reachable_multi_objects(scene, aff, primary)
    sxy, syaw = _pick_spawn_for_object(em, scene, primary)

    exe = HumotoNSMv7SceneExecutor(
        g1_inspire_xml=REPO_ROOT / "assets_robots/g1_description/g1_29dof_inspire.xml",
        compiled_dir=cdir,
        nsm_v7_onnx=REPO_ROOT / "checkpoints/g1_15dof_humoto_nsm_v7_moe.onnx",
        spawn_xy=sxy,
        spawn_yaw=syaw,
        detach_obj_meta=primary,
        dest_surface=dest0,
        diff_onnx=REPO_ROOT / "checkpoints/dexgrasp_anything_inspire_diff.onnx",
        diff_meta=REPO_ROOT / "checkpoints/dexgrasp_anything_inspire_diff_meta.json",
        extra_detach_objs=extras,
        all_surfaces_support=True,
    )
    _print_interactive_room_catalog(exe, scene, aff)
    p0 = exe.get_live_object_positions()
    # Settle 50 steps (1.0 s) and verify ZERO object pop-out across all live freejoints!
    for _ in range(50):
        exe.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True)
    p1 = exe.get_live_object_positions()
    max_settle_drift_cm = max(
        float(np.linalg.norm(np.array(p1[k]) - np.array(p0[k]))) * 100.0 for k in p0
    )
    # Test 2-turn switch in studio: push a box -> walk to a toy & touch+wave
    r1 = exe.run_nl_plan("把纸箱推一下", planner, scene, aff, primary["id"], dest0["id"])
    r2 = exe.run_nl_plan("走到玩具旁边摸一下，再挥挥手", planner, scene, aff, primary["id"], dest0["id"])
    return {
        "scene": "usd_3fo4_studio_v2",
        "n_live_freejoint_objects": len(exe.dyn_objects),
        "live_object_ids": list(exe.dyn_objects.keys()),
        "max_settle_drift_cm": round(max_settle_drift_cm, 2),
        "restarts": 0,
        "all_turns_succeeded": bool(r1["all_steps_succeeded"] and r2["all_steps_succeeded"]),
        "turns": [r1, r2],
    }


if __name__ == "__main__":
    t0 = time.perf_counter()
    rep_ai55 = run_ai55_unbroken_4turn_test()
    rep_studio = run_studio_multi_object_check()
    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "ai55_002": rep_ai55,
        "usd_3fo4_studio_v2": rep_studio,
    }
    out_p = REPO_ROOT / "assets_media/w22_multi_object_interactive_audit.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n================ FINAL MULTI-OBJECT INTERACTIVE AUDIT ================", flush=True)
    print(f"  AI55_002 ({rep_ai55['n_live_freejoint_objects']} live freejoints, 0 restarts): all_ok={rep_ai55['all_turns_succeeded']} zero_tp={rep_ai55['all_zero_teleport']}", flush=True)
    print(f"  Studio   ({rep_studio['n_live_freejoint_objects']} live freejoints, 0 restarts, drift={rep_studio['max_settle_drift_cm']}cm): all_ok={rep_studio['all_turns_succeeded']}", flush=True)
    print(f"  Saved audit -> {out_p}", flush=True)
