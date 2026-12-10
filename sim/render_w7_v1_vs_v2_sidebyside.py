#!/usr/bin/env python3
"""Render side-by-side Before (Week 7 v1) vs After (Week 7 v2 BeyondMimic) comparison video & GIF
on the exact same multi-skill switching sequence (Idle -> Walk -> Squat -> Wave -> Tai Chi -> Dance)."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "sim"))
sys.path.insert(0, str(REPO_ROOT / "train"))

import g1_23dof_mjwarp_universal_tracker_sim as sim_v1
import g1_23dof_mjwarp_universal_v2_sim as sim_v2


def _add_label(frame: np.ndarray, title: str, stats: str, color_bg: tuple[int, int, int, int]) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    w, _ = img.size
    draw.rectangle([8, 8, w - 8, 66], fill=color_bg)
    try:
        f1 = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
        f2 = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 13)
    except Exception:
        f1 = f2 = ImageFont.load_default()
    draw.text((16, 14), title, fill=(255, 255, 255, 255), font=f1)
    draw.text((16, 40), stats, fill=(226, 232, 240, 255), font=f2)
    return np.asarray(img)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1_onnx", default=str(REPO_ROOT / "checkpoints/g1_23dof_universal_tracker_mjwarp.onnx"))
    parser.add_argument("--v1_lib", default=str(REPO_ROOT / "motion_library/g1_universal_motion_lib.npz"))
    parser.add_argument("--v2_onnx", default=str(REPO_ROOT / "checkpoints/g1_23dof_universal_tracker_v2_mjwarp.onnx"))
    parser.add_argument("--v2_lib", default=str(REPO_ROOT / "motion_library/g1_universal_motion_lib_v2.npz"))
    parser.add_argument("--mjcf", default=str(REPO_ROOT / "assets_robots/g1_description/g1_23dof.xml"))
    parser.add_argument("--out_dir", default=str(REPO_ROOT / "assets"))
    args = parser.parse_args()

    # Exact same rapid switching sequence to stress-test transition fidelity!
    chain = [
        ("ai4anim_idle", 1.5),
        ("kimodo_walk", 3.2),
        ("kimodo_squat", 4.5),
        ("kimodo_wave", 3.5),
        ("hybrik_taiji", 4.0),
        ("hybrik_dance", 3.8),
    ]
    seg_ends = []
    acc = 0.0
    for c, d in chain:
        acc += d
        seg_ends.append((acc, c))
    total_steps = int(round(acc / 0.02))

    # Build identical visual scene for both
    m1, _, _, _ = sim_v2.build_g1_universal_v2_mjcf_model(args.mjcf)
    m2, _, lo2, hi2 = sim_v2.build_g1_universal_v2_mjcf_model(args.mjcf)
    d1, d2 = mujoco.MjData(m1), mujoco.MjData(m2)
    pbid = mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

    s1 = ort.InferenceSession(args.v1_onnx, providers=["CPUExecutionProvider"])
    s2 = ort.InferenceSession(args.v2_onnx, providers=["CPUExecutionProvider"])
    in1, in2 = s1.get_inputs()[0].name, s2.get_inputs()[0].name

    p1 = sim_v1.MotionLibraryPlayer(args.v1_lib)
    p2 = sim_v2.SynchronousMotionPlayerV2(args.v2_lib)
    p1.set_clip(chain[0][0], smooth=False)
    p2.set_clip(chain[0][0], smooth=False)

    for d, r0 in [(d1, p1.get_current()), (d2, p2.sample_blended(0))]:
        d.qpos[:] = 0.0
        d.qpos[2] = float(np.clip(r0["pz"] + 0.015, 0.52, 0.90))
        d.qpos[3:7] = r0["rq"]
        d.qpos[7:30] = r0["q"]
        d.qvel[:] = 0.0
        d.ctrl[:] = r0["q"]
    mujoco.mj_forward(m1, d1)
    mujoco.mj_forward(m2, d2)

    r1 = mujoco.Renderer(m1, height=440, width=540)
    r2 = mujoco.Renderer(m2, height=440, width=540)
    cam1, cam2 = mujoco.MjvCamera(), mujoco.MjvCamera()
    for c in (cam1, cam2):
        c.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        c.trackbodyid = pbid
        c.distance = 2.6
        c.elevation = -14.0
        c.azimuth = 132.0

    f1 = np.zeros(23, np.float32); lf1 = np.zeros(23, np.float32)
    f2 = np.zeros(23, np.float32); lf2 = np.zeros(23, np.float32)
    cur_seg = 0
    frames = []

    for step_i in range(total_steps):
        t_s = step_i * 0.02
        while cur_seg + 1 < len(seg_ends) and t_s >= seg_ends[cur_seg][0]:
            cur_seg += 1
            p1.set_clip(seg_ends[cur_seg][1], smooth=True)
            p2.set_clip(seg_ends[cur_seg][1], smooth=True)

        # v1 step
        o1, ref1 = sim_v1.build_obs_113(d1, p1, f1)
        a1 = np.clip(s1.run(None, {in1: o1[None, :]})[0][0], -100.0, 100.0).astype(np.float32)
        f1 = sim_v1.ACTION_EMA_ALPHA_W7 * a1 + (1.0 - sim_v1.ACTION_EMA_ALPHA_W7) * lf1
        d1.ctrl[:] = ref1["q"] + lf1 * sim_v1.G1_UNIVERSAL_ACTION_SCALE
        lf1 = f1.copy()
        for _ in range(4):
            mujoco.mj_step(m1, d1)
        if p1.advance():
            p1.frame_id = 0

        # v2 step
        o2, ref2 = sim_v2.build_obs_113_v2(d2, p2, f2)
        a2 = np.clip(s2.run(None, {in2: o2[None, :]})[0][0], -sim_v2.CLIP_ACTIONS_W7V2, sim_v2.CLIP_ACTIONS_W7V2).astype(np.float32)
        f2 = sim_v2.ACTION_EMA_ALPHA_W7V2 * a2 + (1.0 - sim_v2.ACTION_EMA_ALPHA_W7V2) * lf2
        d2.ctrl[:] = np.clip(ref2["q"] + lf2 * sim_v2.G1_UNIVERSAL_V2_ACTION_SCALE, lo2, hi2)
        lf2 = f2.copy()
        for _ in range(4):
            mujoco.mj_step(m2, d2)
        if p2.advance():
            p2.set_clip(p2.clip_id, smooth=True)

        if step_i % 2 == 0:
            az = 132.0 + 14.0 * math.sin(0.25 * t_s)
            cam1.azimuth = az; cam2.azimuth = az
            r1.update_scene(d1, camera=cam1); img1 = r1.render()
            r2.update_scene(d2, camera=cam2); img2 = r2.render()

            e1 = float(np.rad2deg(np.max(np.abs(d1.qpos[7:30] - ref1["q"]))))
            e2 = float(np.rad2deg(np.max(np.abs(d2.qpos[7:30] - ref2["q"]))))
            cname = seg_ends[cur_seg][1]
            img1 = _add_label(
                img1,
                f"BEFORE: Week 7 v1  |  {cname}",
                f"t={t_s:4.1f}s  max|act|={np.max(np.abs(a1)):4.2f}  max_err={e1:4.1f} deg",
                (153, 27, 27, 195),
            )
            img2 = _add_label(
                img2,
                f"AFTER: Week 7 v2 BeyondMimic  |  {cname}",
                f"t={t_s:4.1f}s  max|act|={np.max(np.abs(a2)):4.2f}  max_err={e2:4.1f} deg",
                (6, 95, 70, 195),
            )
            frames.append(np.concatenate([img1, img2], axis=1))

    r1.close(); r2.close()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4 = out_dir / "g1_23dof_universal_v2_vs_v1.mp4"
    gif = out_dir / "g1_23dof_universal_v2_vs_v1.gif"
    imageio.mimsave(str(mp4), frames, fps=25, macro_block_size=None)
    gif_frames = [np.asarray(Image.fromarray(f).resize((540, 220), Image.Resampling.BILINEAR)) for f in frames[::4]]
    imageio.mimsave(str(gif), gif_frames, fps=6.25, loop=0)
    print(f"[SideBySide OK] Saved {mp4} ({mp4.stat().st_size/1e6:.2f} MB) & {gif} ({gif.stat().st_size/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
