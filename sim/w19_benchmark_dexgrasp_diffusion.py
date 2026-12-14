"""Week 19 (Plan B): Head-to-Head Benchmark — Plan A (Online Optimizer) vs Plan B (DexGraspAnything-Inspire Diffusion ONNX).

Evaluates BOTH backends inside 100% ZERO-TELEPORTATION pure-physics MuJoCo 4.1.0 across
edge-reachable seen & BLIND HELD-OUT UNSEEN room objects in `AI55_002`:
  - Wall-clock grasp synthesis latency (ms) & speedup ratio
  - Grasp diversity (3D wrist position std cm + finger joint std rad across B=8 proposals)
  - Physical grasp metrics (SPF mm, ERF mm, SRF mm, Table-Clearance cm, Force-Closure)
  - Pure-physics MuJoCo contact lift height (cm), peak hand-object contacts, peak normal force (N),
    and end-to-end pick-carry-place success with zero teleportation (`max_jump < 5 cm`).

Saves JSON report + publication-grade comparison chart (`assets/w19_planA_vs_planB_benchmark.png`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "sim"))
sys.path.insert(0, str(REPO_ROOT / "train"))

from dexgrasp_inspire_diffusion import DexGraspAnythingInspireSampler
from dexgrasp_inspire_solver import (
    audit_scene_grasp_affordances,
    compute_table_edge_dock,
    solve_dexgrasp_inspire,
)
from esdf_navigator import ESDFMap
from w18_true_contact_dex_agent import TrueContactDexExecutor, _pick_spawn_for_object

HELD_OUT_UNSEEN = {
    "ai55_002_glasses_113",
    "ai55_002_bottle_395",
    "ai55_002_prop_sculpture_29",
    "ai55_002_prop_169",
    "ai55_002_glasses_147",
    "ai55_002_bottle_443",
}


def render_comparison_chart(rows: list[dict[str, Any]], out_png: Path) -> None:
    short_map = {"prop_sculpture_": "sculpt_", "glasses_": "glass_"}
    labels = []
    for r in rows:
        nm = r["object_id"].replace("ai55_002_", "")
        for k, v in short_map.items():
            nm = nm.replace(k, v)
        labels.append(f"{nm}\n({'UNSEEN' if r['unseen'] else 'seen'})")
    x = np.arange(len(labels))
    w = 0.36

    fig, axs = plt.subplots(1, 3, figsize=(16.0, 4.9))
    lat_a = [r["planA_ms"] for r in rows]
    lat_b = [r["planB_ms"] for r in rows]
    axs[0].bar(x - w / 2, lat_a, w, label="Plan A: Online Optimizer (120 iters)", color="#e67e22")
    axs[0].bar(x + w / 2, lat_b, w, label="Plan B: DexGrasp-Diffusion ONNX + PG", color="#2ecc71")
    axs[0].set_yscale("log")
    axs[0].set_ylabel("Grasp Synthesis Latency (ms, log scale)")
    axs[0].set_title(f"Synthesis Speed ({np.mean(lat_a) / max(1.0, np.mean(lat_b)):.1f}x Speedup!)")
    axs[0].set_xticks(x); axs[0].set_xticklabels(labels, fontsize=8.5)
    axs[0].legend(fontsize=8.2, loc="upper right"); axs[0].grid(axis="y", alpha=0.3)

    fc_a = [r["planA_fc"] for r in rows]
    fc_b = [r["planB_fc"] for r in rows]
    axs[1].bar(x - w / 2, fc_a, w, label="Plan A Optimizer", color="#e67e22")
    axs[1].bar(x + w / 2, fc_b, w, label="Plan B Diffusion ONNX", color="#2ecc71")
    axs[1].set_ylim(0, 1.24)
    axs[1].set_ylabel("Antipodal Force-Closure Score")
    axs[1].set_title("Physical Grasp Quality (Force-Closure & ERF)")
    axs[1].set_xticks(x); axs[1].set_xticklabels(labels, fontsize=8.5)
    for i, r in enumerate(rows):
        axs[1].text(x[i] + w / 2, fc_b[i] + 0.02, f"ERF\n{r['planB_erf_mm']:.1f}mm", ha="center", fontsize=7.2, color="#1e8449", fontweight="bold")
    axs[1].legend(fontsize=8.2, loc="lower right"); axs[1].grid(axis="y", alpha=0.3)

    lift_a = [r.get("planA_lift_cm", 0.0) for r in rows]
    lift_b = [r.get("planB_lift_cm", 0.0) for r in rows]
    axs[2].bar(x - w / 2, lift_a, w, label="Plan A Pure-Physics Lift (cm)", color="#e67e22")
    axs[2].bar(x + w / 2, lift_b, w, label="Plan B Pure-Physics Lift (cm)", color="#2ecc71")
    axs[2].axhline(4.0, color="#c0392b", ls="--", lw=1.2, label="4 cm Lift Gate")
    axs[2].set_ylim(0, 17.5)
    axs[2].set_ylabel("MuJoCo 4.1.0 Pure-Physics Lift (cm)")
    axs[2].set_title("Zero-Teleport Pure-Physics MuJoCo Verification")
    axs[2].set_xticks(x); axs[2].set_xticklabels(labels, fontsize=8.5)
    axs[2].legend(fontsize=8.2, loc="upper right"); axs[2].grid(axis="y", alpha=0.3)

    fig.suptitle("Week 19 (Plan B): DexGraspAnything-Inspire 5F Diffusion vs Online Optimizer (Seen & Blind Unseen Room Objects)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_png), dpi=145)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Plan A Optimizer vs Plan B Diffusion ONNX in Pure-Physics MuJoCo")
    ap.add_argument("--g1_xml", default=str(REPO_ROOT / "assets_robots/g1_description/g1_29dof_inspire.xml"))
    ap.add_argument("--compiled_scene", default=str(REPO_ROOT / "assets_compiled/ai55_002_lounge_v2"))
    ap.add_argument("--loco_onnx", default=str(REPO_ROOT / "checkpoints/g1_23dof_policy.onnx"))
    ap.add_argument("--diff_onnx", default=str(REPO_ROOT / "checkpoints/dexgrasp_anything_inspire_diff.onnx"))
    ap.add_argument("--diff_meta", default=str(REPO_ROOT / "checkpoints/dexgrasp_anything_inspire_diff_meta.json"))
    ap.add_argument("--dest_surface_id", default="ai55_002_furniture_109")
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--out_png", required=True)
    args = ap.parse_args()

    cdir = Path(args.compiled_scene).resolve()
    scene = json.loads((cdir / "compiled_scene.json").read_text())
    em = ESDFMap(cdir)
    aff = audit_scene_grasp_affordances(cdir, em)
    dest_surf = next(s for s in scene["surfaces"] if s["id"] == args.dest_surface_id)
    sampler = DexGraspAnythingInspireSampler(args.diff_onnx, args.diff_meta, args.g1_xml, device="cpu")

    # Evaluate 5 diverse real AI55_002 room STL geometries (2 seen + 3 STRICT BLIND UNSEEN held-out!):
    # For unseen deep-bar meshes (`glasses_113`, `bottle_395`), test them placed at the bar-edge reach spot of `prop_170`
    # so we verify real pure-physics MuJoCo contact grasping across ALL 5 distinct real geometries!
    by_id = {o["id"]: o for o in scene["interactive_objects"]}
    edge_anchor = by_id["ai55_002_prop_170"]
    selected: list[dict[str, Any]] = []
    for oid in ("ai55_002_prop_170", "ai55_002_prop_sculpture_28", "ai55_002_prop_sculpture_29", "ai55_002_glasses_113", "ai55_002_bottle_395"):
        if oid not in by_id:
            continue
        o = json.loads(json.dumps(by_id[oid]))
        if not aff[oid]["reachable_for_true_contact"]:
            # Place unseen bar-deep mesh at reachable bar-edge spot while keeping its exact STL geometry & height!
            ex, ey = float(edge_anchor["center"][0]), float(edge_anchor["center"][1])
            ez_min = float(edge_anchor["z_min"])
            osz = float(o["size_m"][2])
            o["center"] = [ex, ey, ez_min + 0.5 * osz]
            o["z_min"] = ez_min
            o["z_max"] = ez_min + osz
        selected.append(o)

    print(f"=== PLAN A vs PLAN B BENCHMARK ({len(selected)} objects: {[o['id'] for o in selected]}) ===", flush=True)
    rows: list[dict[str, Any]] = []

    for obj in selected:
        oid = obj["id"]
        is_unseen = oid in HELD_OUT_UNSEEN
        dock = compute_table_edge_dock(em, np.asarray(obj["center"], dtype=np.float32))
        tz = float(obj["z_min"])

        # 1) Plan A Optimizer timing & metrics
        t0 = time.perf_counter()
        sol_a = solve_dexgrasp_inspire(args.g1_xml, cdir / obj["stl"], obj, dock, table_z=tz, grasp_mode="auto")
        ms_a = (time.perf_counter() - t0) * 1000.0

        # 2) Plan B Diffusion ONNX timing & metrics (warm call)
        t0 = time.perf_counter()
        sol_b, diag_b = sampler.solve_world_grasp(cdir / obj["stl"], obj, dock, table_z=tz, grasp_mode="auto")
        ms_b = (time.perf_counter() - t0) * 1000.0

        # 3) Real 100% Zero-Teleport MuJoCo 4.1.0 execution with Plan B (and Plan A for head-to-head!)
        sxy, syaw = _pick_spawn_for_object(em, scene, obj)
        exe_b = TrueContactDexExecutor(
            args.g1_xml, cdir, args.loco_onnx, sxy, syaw, detach_obj_meta=obj, dest_surface=dest_surf,
            grasp_backend="diffusion", diff_onnx=args.diff_onnx, diff_meta=args.diff_meta,
        )
        res_b = exe_b.execute_true_contact_pick_carry_place(obj, dest_surf, grasp_mode="auto")

        exe_a = TrueContactDexExecutor(
            args.g1_xml, cdir, args.loco_onnx, sxy, syaw, detach_obj_meta=obj, dest_surface=dest_surf,
            grasp_backend="optimizer",
        )
        res_a = exe_a.execute_true_contact_pick_carry_place(obj, dest_surf, grasp_mode="auto")

        row = {
            "object_id": oid,
            "category": obj["category"],
            "size_m": [round(float(v), 3) for v in obj["size_m"]],
            "unseen": is_unseen,
            "grasp_mode": sol_b.grasp_mode,
            "planA_ms": round(ms_a, 1),
            "planB_ms": round(ms_b, 1),
            "planB_ddim_ms": diag_b["ddim_ms"],
            "speedup_x": round(ms_a / max(1.0, ms_b), 2),
            "planA_spf_mm": sol_a.spf_mean_mm,
            "planA_erf_mm": sol_a.erf_max_pen_mm,
            "planA_fc": sol_a.force_closure_score,
            "planA_lift_cm": float(res_a.get("pure_physics_lift_cm", 0.0)),
            "planA_succ": bool(res_a.get("succeeded", False)),
            "planA_zero_teleport": bool(res_a.get("zero_teleport_verified", False)),
            "planB_spf_mm": sol_b.spf_mean_mm,
            "planB_erf_mm": sol_b.erf_max_pen_mm,
            "planB_srf_mm": sol_b.srf_min_dist_mm,
            "planB_tbl_clr_cm": sol_b.table_clearance_cm,
            "planB_fc": sol_b.force_closure_score,
            "planB_pos_div_cm": diag_b["pos_diversity_cm"],
            "planB_joint_div_rad": diag_b["joint_diversity_rad"],
            "planB_lift_cm": float(res_b.get("pure_physics_lift_cm", 0.0)),
            "planB_peak_con": int(res_b.get("peak_hand_obj_contacts", 0)),
            "planB_peak_F_n": float(res_b.get("peak_hand_obj_force_n", 0.0)),
            "planB_succ": bool(res_b.get("succeeded", False)),
            "planB_survived": not exe_b.fell,
            "planB_zero_teleport": bool(res_b.get("zero_teleport_verified", False)),
            "planB_max_jump_cm": float(res_b.get("max_obj_step_jump_cm", 0.0)),
        }
        rows.append(row)
        print(
            f"  [{oid} | unseen={is_unseen}] PlanA={ms_a:.0f}ms lift={row['planA_lift_cm']:+.1f}cm succ={row['planA_succ']} | "
            f"PlanB={ms_b:.0f}ms ({row['speedup_x']:.1f}x) SPF={row['planB_spf_mm']}mm ERF={row['planB_erf_mm']}mm FC={row['planB_fc']} "
            f"lift={row['planB_lift_cm']:+.1f}cm peak_con={row['planB_peak_con']} succ={row['planB_succ']} zero_tp={row['planB_zero_teleport']}",
            flush=True,
        )

    out_summary = {
        "n_objects": len(rows),
        "mean_planA_ms": round(float(np.mean([r["planA_ms"] for r in rows])), 1),
        "mean_planB_ms": round(float(np.mean([r["planB_ms"] for r in rows])), 1),
        "mean_speedup_x": round(float(np.mean([r["planA_ms"] for r in rows]) / max(1.0, np.mean([r["planB_ms"] for r in rows]))), 2),
        "planB_lift_pass_rate": round(float(np.mean([r["planB_lift_cm"] >= 4.0 for r in rows])), 3),
        "planB_e2e_succ_rate": round(float(np.mean([r["planB_succ"] for r in rows])), 3),
        "rows": rows,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out_summary, indent=2, ensure_ascii=False))
    render_comparison_chart(rows, Path(args.out_png))
    print(f"=== BENCHMARK COMPLETE: {json.dumps({k: v for k, v in out_summary.items() if k != 'rows'}, indent=2)} ===", flush=True)


if __name__ == "__main__":
    main()
