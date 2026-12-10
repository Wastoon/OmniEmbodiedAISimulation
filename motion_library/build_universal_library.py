#!/usr/bin/env python3
"""
Pack all multi-source Unitree G1 23-DoF clips (NVIDIA Kimodo-G1 + Meta AI4AnimationPy +
HybrIK Monocular Video) into one GPU-ready Universal Motion Library (.npz) AND render a
MuJoCo 4.1 FK multi-frame contact sheet to visually verify every source before RL training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from g1_motion_schema import load_clip, pack_motion_library


def render_multisource_fk_sheet(
    clips: list[dict],
    mjcf_path: str | Path,
    out_png: str | Path,
    frames_per_clip: int = 5,
) -> None:
    """Render a multi-row MuJoCo 4.1 FK verification grid (1 row per clip, 5 frames each)."""
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=280, width=320)

    n_rows = len(clips)
    fig, axes = plt.subplots(n_rows, frames_per_clip, figsize=(frames_per_clip * 2.8, n_rows * 2.55), dpi=130)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    cam.distance = 2.55
    cam.elevation = -14.0
    cam.azimuth = 135.0

    for r, clip in enumerate(clips):
        T = len(clip["q_ref"])
        idxs = np.linspace(0, max(0, T - 1), frames_per_clip).astype(int)
        src_short = clip["source"].split("/")[-1][:18]
        vx_mean = float(np.mean(clip["root_lin_vel_local"][:, 0]))
        for c, fi in enumerate(idxs):
            data.qpos[0:3] = clip["root_pos"][fi]
            data.qpos[3:7] = clip["root_quat"][fi]
            data.qpos[7:30] = clip["q_ref"][fi]
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            ax = axes[r, c]
            ax.imshow(rgb)
            ax.axis("off")
            if c == 0:
                ax.set_title(
                    f"{clip['clip_name']}\n[{src_short}] vx={vx_mean:+.2f}m/s (t={fi/50:.1f}s)",
                    fontsize=8,
                    fontweight="bold",
                    loc="left",
                )
            else:
                ax.set_title(f"t={fi/50:.2f}s", fontsize=8)

    renderer.close()
    fig.suptitle(
        "Week 7 Multi-Source Unitree G1 23-DoF Motion Library — MuJoCo 4.1 FK Retarget Verification\n"
        "(NVIDIA Kimodo-G1-RP-v1 + Meta FAIR AI4AnimationPy + HybrIK Monocular RGB Video)",
        fontsize=12,
        fontweight="bold",
        y=0.998,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[Verify] Saved FK contact sheet -> {out_png}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips-dir", required=True, help="Directory containing per-clip .npz files.")
    parser.add_argument("--mjcf", required=True, help="Path to g1_23dof.xml.")
    parser.add_argument("--out-lib", required=True, help="Output packed universal library .npz path.")
    parser.add_argument("--out-manifest", required=True, help="Output JSON summary manifest.")
    parser.add_argument("--out-png", required=True, help="Output MuJoCo FK visual verification PNG.")
    parser.add_argument("--exclude", nargs="*", default=[], help="Clip stems to exclude if needed.")
    args = parser.parse_args()

    clips_dir = Path(args.clips_dir)
    exclude_set = set(args.exclude or [])

    # Deterministic, showcase-friendly ordering across all 3 sources
    preferred_order = [
        "ai4anim_idle",
        "ai4anim_walk",
        "ai4anim_bigsteps",
        "ai4anim_run",
        "kimodo_walk",
        "kimodo_jog",
        "kimodo_turn_left",
        "kimodo_squat",
        "kimodo_wave",
        "kimodo_carry_box",
        "kimodo_boxing",
        "hybrik_taiji",
        "hybrik_dance",
    ]
    found_map = {p.stem: p for p in sorted(clips_dir.glob("*.npz")) if p.stem not in exclude_set}
    ordered_paths = [found_map[k] for k in preferred_order if k in found_map]
    for k in sorted(found_map.keys()):
        if k not in preferred_order:
            ordered_paths.append(found_map[k])

    assert ordered_paths, f"No .npz clips found in {clips_dir}"
    clips = [load_clip(p) for p in ordered_paths]

    print(f"[BuildLib] Loaded {len(clips)} source clips from {clips_dir}:", flush=True)
    summary = []
    for c in clips:
        T = len(c["q_ref"])
        vx = float(np.mean(c["root_lin_vel_local"][:, 0]))
        wz = float(np.max(np.abs(c["root_ang_vel_local"][:, 2])))
        pz = float(np.mean(c["root_pos"][:, 2]))
        row = {
            "clip_name": c["clip_name"],
            "source": c["source"],
            "text_prompt": c["text_prompt"],
            "frames": T,
            "duration_s": round(T / 50.0, 2),
            "vx_mean_mps": round(vx, 3),
            "wz_max_rps": round(wz, 3),
            "pelvis_z_mean_m": round(pz, 3),
            "is_cyclic": bool(c["is_cyclic"]),
        }
        summary.append(row)
        print(
            f"  - {c['clip_name']:18s} | {c['source']:24s} | T={T:3d} ({T/50:.1f}s) | "
            f"vx={vx:+.2f} m/s | wz_max={wz:.2f} | pz={pz:.3f} m",
            flush=True,
        )

    pack_motion_library(clips, args.out_lib, add_mirrors=True)
    out_manifest = Path(args.out_manifest)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps({"num_base_clips": len(clips), "num_total_with_mirrors": len(clips) * 2, "clips": summary}, indent=2))
    print(f"[BuildLib] Packed {len(clips)} base clips ({len(clips)*2} with L/R mirrors) -> {args.out_lib}", flush=True)

    render_multisource_fk_sheet(clips, args.mjcf, args.out_png, frames_per_clip=5)


if __name__ == "__main__":
    main()
