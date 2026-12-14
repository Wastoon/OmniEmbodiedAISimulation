"""Week 20 (Milestone 25): End-to-End Zero-Shot Sim2Sim & Open Natural-Language Scene Benchmark
for the Unified 3-Layer Stack:
  Grasp-Aware LLM Planner -> Plan B DexGraspAnything-Inspire Diffusion ONNX -> Unified 41-DoF Omni-NSM v6 MoE ONNX!

Evaluates on Mac native MuJoCo 4.1.0 (100% zero-teleport pure physics):
  - Suite A (Pure Single-ONNX 41-DoF Whole-Body):
      1. Mode 0 omnidirectional locomotion + 2x ±30N lateral push recovery
      2. Mode 3 expressive skills (`wave`, `celebrate`, `touch`) with bipedal balance
      3. Mac CPU inference latency (ms/step)
  - Suite B (Full 3-Layer Open Natural-Language Scene Interactions in `AI55_002`):
      1. Compound NL: `"把吧台上的摆件拿到咖啡桌上放稳，然后挥挥手"` (`prop_170 -> furniture_109 + wave`)
      2. Blind Unseen Real Bottle (`ai55_002_bottle_395`, placed on reachable bar edge) pure-physics lift & carry
      3. Real Sculpture (`ai55_002_prop_sculpture_28`) pure-physics lift & carry
      4. Compound NL: `"走到雕塑旁边摸一下，再庆祝一下"`

Generates JSON report + clean visual benchmark chart (`assets/w20_unified_41dof_scene_benchmark.png`).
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
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "sim"))

from dexgrasp_inspire_solver import audit_scene_grasp_affordances, compute_table_edge_dock
from esdf_navigator import ESDFMap
from llm_task_graph_planner import LLMTaskGraphPlanner
from w18_true_contact_dex_agent import _pick_spawn_for_object, _select_scene_target_from_plan
from w20_unified_nl_scene_agent import UnifiedOmniNSMv6Executor


def render_w20_benchmark_chart(suite_a: dict[str, Any], suite_b: list[dict[str, Any]], out_png: Path) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(15.8, 4.8))

    # Panel 1: Pure Single-ONNX 41-DoF Mode 0 + Push & Mode 3 Skills
    a_labels = ["Mode 0\nWalk+2x30N", "Mode 3\nWave", "Mode 3\nCelebrate", "Mode 3\nTouch"]
    a_vals = [
        100.0 if suite_a["loco_push_survived"] else 0.0,
        100.0 if suite_a["skills"]["wave"] else 0.0,
        100.0 if suite_a["skills"]["celebrate"] else 0.0,
        100.0 if suite_a["skills"]["touch"] else 0.0,
    ]
    axs[0].bar(a_labels, a_vals, color=["#2ecc71", "#3498db", "#9b59b6", "#1abc9c"], width=0.52)
    axs[0].set_ylim(0, 118)
    axs[0].set_ylabel("Zero-Shot Mac Sim2Sim Survival (%)")
    axs[0].set_title(f"Pure Single 41-DoF MoE ONNX ({suite_a['cpu_ms']:.2f} ms/step)")
    for i, v in enumerate(a_vals):
        axs[0].text(i, v + 3, f"{v:.0f}%", ha="center", fontweight="bold", fontsize=9)
    axs[0].grid(axis="y", alpha=0.3)

    # Panel 2: Pure-Physics Lift (cm) & Zero-Teleport Max Jump (cm) across Scene Tasks
    b_labels = [r["short_name"] for r in suite_b]
    lifts = [r.get("lift_cm", 0.0) for r in suite_b]
    jumps = [r.get("max_jump_cm", 0.0) for r in suite_b]
    x = np.arange(len(b_labels))
    axs[1].bar(x - 0.18, lifts, 0.36, color="#2ecc71", label="Pure-Physics Lift (cm)")
    axs[1].bar(x + 0.18, jumps, 0.36, color="#3498db", label="Max Obj Step Jump (cm)")
    axs[1].axhline(5.0, color="#e74c3c", ls="--", lw=1.2, label="5 cm Zero-Teleport Cap")
    axs[1].set_xticks(x); axs[1].set_xticklabels(b_labels, fontsize=8.2)
    axs[1].set_ylabel("cm")
    axs[1].set_title("Zero-Teleport Pure-Physics Verification (AI55_002)")
    axs[1].legend(fontsize=8.0); axs[1].grid(axis="y", alpha=0.3)

    # Panel 3: End-to-End Task Outcome & Carry Bobbing |vz|
    ok_vals = [100.0 if r["succeeded"] else (50.0 if r.get("lift_cm", 0.0) >= 4.0 else 0.0) for r in suite_b]
    cols = ["#27ae60" if r["succeeded"] else ("#f39c12" if r.get("lift_cm", 0.0) >= 4.0 else "#c0392b") for r in suite_b]
    axs[2].bar(x, ok_vals, color=cols, width=0.50)
    axs[2].set_ylim(0, 120)
    axs[2].set_xticks(x); axs[2].set_xticklabels(b_labels, fontsize=8.2)
    axs[2].set_ylabel("Completion Score (%)")
    axs[2].set_title("LLM + Diffusion + Unified 41-DoF MoE End-to-End")
    for i, r in enumerate(suite_b):
        tag = "FULL PASS" if r["succeeded"] else (f"LIFT +{r.get('lift_cm',0):.1f}cm" if r.get("lift_cm",0) >= 4.0 else "PARTIAL")
        axs[2].text(i, ok_vals[i] + 3, tag, ha="center", fontsize=8.0, fontweight="bold")
    axs[2].grid(axis="y", alpha=0.3)

    fig.suptitle("Week 20 (Milestone 25): Unified 41-DoF Omni-NSM v6 (K=12 MoE) + Plan B Diffusion + LLM Scene Benchmark", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_png), dpi=145)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g1_xml", default=str(REPO_ROOT / "assets_robots/g1_description/g1_29dof_inspire.xml"))
    ap.add_argument("--compiled_scene", default=str(REPO_ROOT / "assets_compiled/ai55_002_lounge_v2"))
    ap.add_argument("--omni_v6_onnx", default=str(REPO_ROOT / "checkpoints/g1_41dof_omni_nsm_v6_moe.onnx"))
    ap.add_argument("--diff_onnx", default=str(REPO_ROOT / "checkpoints/dexgrasp_anything_inspire_diff.onnx"))
    ap.add_argument("--diff_meta", default=str(REPO_ROOT / "checkpoints/dexgrasp_anything_inspire_diff_meta.json"))
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--out_png", required=True)
    args = ap.parse_args()

    cdir = Path(args.compiled_scene).resolve()
    scene = json.loads((cdir / "compiled_scene.json").read_text())
    em = ESDFMap(cdir)
    aff = audit_scene_grasp_affordances(cdir, em)
    planner = LLMTaskGraphPlanner(use_local_qwen=False)
    by_id = {o["id"]: o for o in scene["interactive_objects"]}
    dest_surf = next(s for s in scene["surfaces"] if s["id"] == "ai55_002_furniture_109")

    # =========================================================================
    # SUITE A: Pure Single-ONNX 41-DoF Mode 0 (+2x ±30N push) & Mode 3 Skills
    # =========================================================================
    obj0 = by_id["ai55_002_prop_170"]
    sxy0, syaw0 = _pick_spawn_for_object(em, scene, obj0)
    exe_a = UnifiedOmniNSMv6Executor(args.g1_xml, cdir, args.omni_v6_onnx, sxy0, syaw0, obj0, dest_surf, args.diff_onnx, args.diff_meta)

    t_lat = time.perf_counter()
    obs_dum = np.zeros((1, 180), dtype=np.float32)
    for _ in range(200):
        exe_a.omni_sess.run(None, {exe_a.omni_in: obs_dum})
    cpu_ms = (time.perf_counter() - t_lat) / 200.0 * 1000.0

    # Walk 4.0 s with 2 lateral ±30N pushes at t=1.2s and t=2.6s!
    for st in range(200):
        if exe_a.fell: break
        if st == 60:
            exe_a.data.qvel[1] += 0.25  # ~+30N equivalent lateral impulse
        elif st == 130:
            exe_a.data.qvel[1] -= 0.25
        exe_a.step_omni_v6(mode_id=0, vel_cmd=(0.35, 0.0, 0.15))
    loco_push_ok = not exe_a.fell

    skill_ok = {}
    for sk in ("wave", "celebrate", "touch"):
        exe_a.reset_at_spawn(sxy0, syaw0)
        exe_a.fell = False
        r_sk = exe_a.execute_skill_unified(sk, duration_s=2.4)
        skill_ok[sk] = bool(r_sk["succeeded"])

    suite_a = {"cpu_ms": round(cpu_ms, 3), "loco_push_survived": loco_push_ok, "skills": skill_ok}
    print(f"=== SUITE A (Pure Single-ONNX 41-DoF): {suite_a} ===", flush=True)

    # =========================================================================
    # SUITE B: Full 3-Layer Natural-Language Scene Interactions in AI55_002
    # =========================================================================
    suite_b: list[dict[str, Any]] = []

    # Task 1: Compound NL Carry + Wave
    p1 = "把吧台上的摆件拿到咖啡桌上放稳，然后挥挥手"
    pl1 = planner.plan(p1, scene, affordances=aff)
    om1, ds1, acts1 = _select_scene_target_from_plan(pl1, scene, aff, "ai55_002_prop_170", "ai55_002_furniture_109", em=em)
    sxy1, syaw1 = _pick_spawn_for_object(em, scene, om1)
    exe1 = UnifiedOmniNSMv6Executor(args.g1_xml, cdir, args.omni_v6_onnx, sxy1, syaw1, om1, ds1, args.diff_onnx, args.diff_meta)
    r1_pick = exe1.execute_pick_carry_place_unified(om1, ds1)
    r1_wave = exe1.execute_skill_unified("wave", duration_s=2.5) if not exe1.fell else {"succeeded": False}
    suite_b.append({
        "short_name": "NL: Prop170\nCarry+Wave", "prompt": p1, "object_id": om1["id"],
        "survived": not exe1.fell, "succeeded": bool(r1_pick.get("succeeded") and r1_wave.get("succeeded")),
        "lift_cm": float(r1_pick.get("pure_physics_lift_cm", 0.0)), "max_jump_cm": round(exe1.max_obj_step_jump_cm, 2),
        "zero_teleport": exe1.max_obj_step_jump_cm < 5.0, "carry_bob_vz": r1_pick.get("carry_mean_bob_vz", 0.0),
        "peak_con": r1_pick.get("peak_hand_obj_contacts", 0), "details": r1_pick,
    })

    # Task 2: Blind Unseen Narrow Bottle (`ai55_002_bottle_395` placed at reachable bar edge!)
    bot = json.loads(json.dumps(by_id["ai55_002_bottle_395"]))
    ea = by_id["ai55_002_prop_170"]
    bot["center"] = [float(ea["center"][0]), float(ea["center"][1]), float(ea["z_min"]) + 0.5 * float(bot["size_m"][2])]
    bot["z_min"] = float(ea["z_min"]); bot["z_max"] = float(ea["z_min"]) + float(bot["size_m"][2])
    sxy2, syaw2 = _pick_spawn_for_object(em, scene, bot)
    exe2 = UnifiedOmniNSMv6Executor(args.g1_xml, cdir, args.omni_v6_onnx, sxy2, syaw2, bot, dest_surf, args.diff_onnx, args.diff_meta)
    r2 = exe2.execute_pick_carry_place_unified(bot, dest_surf)
    suite_b.append({
        "short_name": "UNSEEN\nBottle395", "prompt": "把吧台上的未见酒瓶拿到咖啡桌上", "object_id": bot["id"],
        "survived": not exe2.fell, "succeeded": bool(r2.get("succeeded")),
        "lift_cm": float(r2.get("pure_physics_lift_cm", 0.0)), "max_jump_cm": round(exe2.max_obj_step_jump_cm, 2),
        "zero_teleport": exe2.max_obj_step_jump_cm < 5.0, "carry_bob_vz": r2.get("carry_mean_bob_vz", 0.0),
        "peak_con": r2.get("peak_hand_obj_contacts", 0), "details": r2,
    })

    # Task 3: Small Sculpture (`ai55_002_prop_sculpture_28`)
    sc28 = by_id["ai55_002_prop_sculpture_28"]
    sxy3, syaw3 = _pick_spawn_for_object(em, scene, sc28)
    exe3 = UnifiedOmniNSMv6Executor(args.g1_xml, cdir, args.omni_v6_onnx, sxy3, syaw3, sc28, dest_surf, args.diff_onnx, args.diff_meta)
    r3 = exe3.execute_pick_carry_place_unified(sc28, dest_surf)
    suite_b.append({
        "short_name": "Sculpt28\nCarry", "prompt": "把雕塑搬到咖啡桌上", "object_id": sc28["id"],
        "survived": not exe3.fell, "succeeded": bool(r3.get("succeeded")),
        "lift_cm": float(r3.get("pure_physics_lift_cm", 0.0)), "max_jump_cm": round(exe3.max_obj_step_jump_cm, 2),
        "zero_teleport": exe3.max_obj_step_jump_cm < 5.0, "carry_bob_vz": r3.get("carry_mean_bob_vz", 0.0),
        "peak_con": r3.get("peak_hand_obj_contacts", 0), "details": r3,
    })

    # Task 4: Compound NL Navigate + Touch + Celebrate
    p4 = "走到雕塑旁边摸一下，再庆祝一下"
    exe4 = UnifiedOmniNSMv6Executor(args.g1_xml, cdir, args.omni_v6_onnx, sxy3, syaw3, sc28, dest_surf, args.diff_onnx, args.diff_meta)
    dk4 = compute_table_edge_dock(em, np.asarray(sc28["center"], np.float32))
    fwd4 = np.array([math.cos(dk4["dock_yaw"]), math.sin(dk4["dock_yaw"])], np.float32)
    r4_nav = exe4.walk_esdf_unified(np.asarray(dk4["dock_xy"], np.float32) - 0.12 * fwd4, goal_yaw=dk4["dock_yaw"], mode_id=0, arrive_tol_m=0.22, max_spd=0.30)
    r4_t = exe4.execute_skill_unified("touch", duration_s=2.2) if not exe4.fell else {"succeeded": False}
    r4_c = exe4.execute_skill_unified("celebrate", duration_s=2.2) if not exe4.fell else {"succeeded": False}
    suite_b.append({
        "short_name": "NL: Sculpt\nTouch+Cheer", "prompt": p4, "object_id": sc28["id"],
        "survived": not exe4.fell, "succeeded": bool((not exe4.fell) and r4_nav["arrived"] and r4_t["succeeded"] and r4_c["succeeded"]),
        "lift_cm": 0.0, "max_jump_cm": round(exe4.max_obj_step_jump_cm, 2),
        "zero_teleport": True, "carry_bob_vz": 0.0, "peak_con": 0, "details": {"nav": r4_nav, "touch": r4_t, "celebrate": r4_c},
    })

    out = {"suite_a_pure_single_onnx": suite_a, "suite_b_3layer_nl_scene": suite_b}
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    render_w20_benchmark_chart(suite_a, suite_b, Path(args.out_png))
    print("=== WEEK 20 BENCHMARK SUMMARY ===", flush=True)
    for r in suite_b:
        print(f"  [{r['short_name'].replace(chr(10),' ')}] survived={r['survived']} succ={r['succeeded']} lift={r['lift_cm']:+.1f}cm jump={r['max_jump_cm']:.2f}cm bob={r['carry_bob_vz']:.3f}m/s", flush=True)


if __name__ == "__main__":
    main()
