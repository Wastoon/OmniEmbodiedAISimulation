"""Week 10 V100 Pretrained VLM Verification: `google/siglip-base-patch16-224` Zero-Shot
Open-Vocabulary 2D Grounding + Exact MuJoCo Metric Depth 3D Back-Projection on Randomized
Multi-Distractor Egocentric Head RGB-D Frames (ZERO Oracle Coordinates!).

Runs offline on V100 32GB using the locally cached pretrained SigLIP checkpoint, testing 8 diverse
Chinese & English open-vocabulary referring queries (including distractor rejection: Red box vs
Yellow distractor box, Green platform vs Blue platform) and saves:
  - assets/w10_siglip_v100_eval.json
  - assets/w10_siglip_grounding_grid.png (2x4 visual proof of SigLIP 2D bboxes + 3D coords!)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
import mujoco
import numpy as np
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "sim"))

from g1_23dof_mjwarp_hoi_env import BOX_REST_Z, BOX_TABLE_FRONT_INSET, STANDOFF_DIST, TABLE_HALF_X  # noqa: E402
from w10_egocentric_vision_env import HEAD_CAM_FOVY, HEAD_CAM_H, HEAD_CAM_NAME, HEAD_CAM_W, build_g1_w10_egocentric_mjcf_model  # noqa: E402
from w10_vlm_grounding import SigLIPOpenVocab3DGrounder  # noqa: E402


def yaw_to_quat_np(yaw: float) -> np.ndarray:
    return np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64)


def main() -> None:
    p = argparse.ArgumentParser(description="Verify real pretrained SigLIP open-vocab 3D grounding on V100")
    p.add_argument("--mjcf", type=str, required=True)
    p.add_argument("--siglip_path", type=str, default="google/siglip-base-patch16-224")
    p.add_argument("--out_dir", type=str, default="assets")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, data = build_g1_w10_egocentric_mjcf_model(args.mjcf, visual_studio=True)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, HEAD_CAM_NAME)
    ta_m = int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table_a")])
    tb_m = int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table_b")])
    tc_m = int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table_c")])
    td_m = int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table_d")])
    db_m = int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "distractor_box")])

    renderer = mujoco.Renderer(model, height=HEAD_CAM_H, width=HEAD_CAM_W)
    print(f"[W10 V100] Loading cached pretrained SigLIP from {args.siglip_path}...", flush=True)
    t_load = time.time()
    vlm = SigLIPOpenVocab3DGrounder(args.siglip_path)
    print(f"[W10 V100] SigLIP ready on {vlm.device} in {time.time() - t_load:.1f}s!", flush=True)

    # 8 randomized multi-distractor scenes & open-vocabulary Chinese/English referring expressions
    queries = [
        ("红色箱子", "Red Box (ZH)", "box", (0.20, 0.00, 0.00), (+0.85, 1.80)),
        ("red cardboard box", "Red Box (EN)", "box", (0.10, 0.25, -0.15), (-0.85, 1.80)),
        ("红色的搬运箱", "Red Box vs Yellow Distractor", "box", (0.25, 0.45, -0.12), (+0.95, 1.85)),
        ("yellow box on the side table", "Yellow Distractor Box", "dbox", (0.25, 0.55, 0.28), (+0.95, 1.85)),
        ("左侧绿色平台", "Left Green Platform (ZH)", "green_tbl", (1.15, 0.00, +0.92), (+0.95, 1.85)),
        ("右侧蓝色平台", "Right Blue Platform (ZH)", "blue_tbl", (1.15, 0.00, -0.92), (-0.95, 1.85)),
        ("the green target table on the left", "Green Table (EN)", "green_tbl", (1.15, 0.05, +0.85), (+0.88, 1.80)),
        ("the blue landing platform on the right", "Blue Platform (EN)", "blue_tbl", (1.15, -0.05, -0.85), (-0.88, 1.80)),
    ]

    results, vis_tiles = [], []
    for qi, (prompt, title_en, target_kind, (rx, ry, ryaw), (tang, tdab)) in enumerate(queries, 1):
        ta_pos = np.array([1.70, 0.0, 0.0])
        box_a = np.array([1.70 - (TABLE_HALF_X - BOX_TABLE_FRONT_INSET), 0.0, BOX_REST_Z + 0.002])
        stand_a = box_a[:2] - np.array([STANDOFF_DIST, 0.0])
        fb = np.array([math.cos(abs(tang)), math.sin(abs(tang))])
        fc = np.array([math.cos(-abs(tang)), math.sin(-abs(tang))])
        tb_pos = np.array([*(stand_a + fb * (tdab + STANDOFF_DIST + TABLE_HALF_X - BOX_TABLE_FRONT_INSET)), 0.0])
        tc_pos = np.array([*(stand_a + fc * (tdab + STANDOFF_DIST + TABLE_HALF_X - BOX_TABLE_FRONT_INSET)), 0.0])
        td_pos = np.array([1.72, 1.05, 0.0])
        dbox_pos = np.array([td_pos[0] - (TABLE_HALF_X - BOX_TABLE_FRONT_INSET), td_pos[1], BOX_REST_Z + 0.002])

        data.mocap_pos[ta_m] = ta_pos; data.mocap_quat[ta_m] = yaw_to_quat_np(0.0)
        data.mocap_pos[tb_m] = tb_pos; data.mocap_quat[tb_m] = yaw_to_quat_np(abs(tang))
        data.mocap_pos[tc_m] = tc_pos; data.mocap_quat[tc_m] = yaw_to_quat_np(-abs(tang))
        data.mocap_pos[td_m] = td_pos; data.mocap_quat[td_m] = yaw_to_quat_np(0.0)
        data.mocap_pos[db_m] = dbox_pos; data.mocap_quat[db_m] = yaw_to_quat_np(0.0)
        data.qpos[:] = 0.0
        data.qpos[0:3] = [rx, ry, 0.785]
        data.qpos[3:7] = yaw_to_quat_np(ryaw)
        data.qpos[30:33] = box_a; data.qpos[33:37] = yaw_to_quat_np(0.0)
        mujoco.mj_forward(model, data)

        renderer.update_scene(data, camera=HEAD_CAM_NAME)
        rgb = renderer.render()
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=HEAD_CAM_NAME)
        depth = renderer.render()
        renderer.disable_depth_rendering()

        t0 = time.perf_counter()
        det = vlm.ground(rgb, depth, prompt, data.cam_xpos[cam_id], data.cam_xmat[cam_id], HEAD_CAM_FOVY)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        gt_xy = {"box": box_a[:2], "dbox": dbox_pos[:2], "green_tbl": tb_pos[:2], "blue_tbl": tc_pos[:2]}[target_kind]
        err_cm = float(np.linalg.norm(det.pos_world[:2] - gt_xy)) * 100.0 if det.found else 999.0
        ok = det.found and err_cm < 22.0
        results.append({
            "id": qi, "prompt": prompt, "title_en": title_en, "target": target_kind, "found": det.found,
            "bbox": list(det.bbox_xyxy), "siglip_prob": round(float(det.confidence), 4),
            "est_xy": [round(float(v), 3) for v in det.pos_world[:2]],
            "gt_xy": [round(float(v), 3) for v in gt_xy], "err_3d_cm": round(err_cm, 2),
            "latency_ms": round(lat_ms, 1), "ok": ok,
        })
        print(
            f"  [SigLIP {qi}/8] {title_en:28s} found={det.found} p={det.confidence:.3f} "
            f"bbox={det.bbox_xyxy} err3D={err_cm:.1f}cm ({lat_ms:.1f}ms)",
            flush=True,
        )

        img = Image.fromarray(rgb)
        d = ImageDraw.Draw(img, "RGBA")
        if det.found:
            x1, y1, x2, y2 = det.bbox_xyxy
            d.rectangle([x1, y1, x2, y2], outline=(74, 222, 128, 255), width=3)
        vis_tiles.append((f"{qi}. {title_en}\n3D Err={err_cm:.1f}cm | {lat_ms:.0f}ms", np.asarray(img)))

    renderer.close()
    n_ok = sum(r["ok"] for r in results)
    ok_errs = [r["err_3d_cm"] for r in results if r["ok"]]
    summary = {
        "model": "google/siglip-base-patch16-224",
        "num_queries": len(results),
        "grounded_ok": n_ok,
        "grounding_accuracy": round(n_ok / len(results), 3),
        "mean_3d_err_cm": round(float(np.mean(ok_errs)), 2) if ok_errs else 999.0,
        "mean_latency_ms": round(float(np.mean([r["latency_ms"] for r in results])), 1),
        "queries": results,
    }
    (out_dir / "w10_siglip_v100_eval.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.4), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    for ax, (cap, im) in zip(axes.flat, vis_tiles):
        ax.imshow(im); ax.set_title(cap, color="#e2e8f0", fontsize=10, fontweight="bold"); ax.axis("off")
    fig.suptitle(
        f"Week 10 Pretrained SigLIP (google/siglip-base-patch16-224) Zero-Shot Open-Vocab 3D Grounding "
        f"({n_ok}/8, Mean 3D Err={summary['mean_3d_err_cm']} cm, {summary['mean_latency_ms']} ms)",
        color="#4ade80", fontsize=13, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(str(out_dir / "w10_siglip_grounding_grid.png"), facecolor=fig.get_facecolor())
    plt.close(fig)
    print(json.dumps({k: v for k, v in summary.items() if k != "queries"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
