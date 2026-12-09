"""Render Unitree G1 12-DoF zero-shot MuJoCo Sim2Sim showcase (MP4, GIF, 6-frame filmstrip, 3-panel telemetry)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

from g1_sim2sim_mujoco import (
    G1_DEFAULT_ANGLES,
    G1_JOINT_NAMES,
    build_g1_mujoco_model,
    inv_quat_np,
    quat_rotate_np,
)


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def add_force_arrow(scene: mujoco.MjvScene, p_start: np.ndarray, force_vec: np.ndarray, scale: float = 0.008) -> None:
    """Inject a bright crimson 3D arrow into MuJoCo scene showing the external pelvis push."""
    if scene.ngeom >= scene.maxgeom:
        return
    f_norm = float(np.linalg.norm(force_vec))
    if f_norm < 1e-3:
        return
    p_end = p_start + force_vec * scale
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_ARROW,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.zeros(9, dtype=np.float64),
        np.array([0.95, 0.16, 0.18, 0.95], dtype=np.float32),
    )
    mujoco.mjv_connector(
        geom,
        mujoco.mjtGeom.mjGEOM_ARROW,
        0.024,
        p_start.astype(np.float64),
        p_end.astype(np.float64),
    )
    scene.ngeom += 1


def annotate_frame(
    frame: np.ndarray,
    t: float,
    cmd_vx: float,
    vx: float,
    vy: float,
    base_z: float,
    active_push_label: str | None,
) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    font_title = load_font(20)
    font_meta = load_font(16)
    font_badge = load_font(18)

    # Top-left HUD bar
    draw.rounded_rectangle([14, 14, 510, 92], radius=10, fill=(15, 23, 42, 205))
    draw.text((26, 22), "Unitree G1 12-DoF | Genesis -> MuJoCo Sim2Sim", fill=(248, 250, 252, 255), font=font_title)
    draw.text(
        (26, 54),
        f"t={t:4.2f}s  cmd_vx={cmd_vx:.2f}  vx={vx:+.2f} m/s  vy={vy:+.2f}  z={base_z:.2f}m",
        fill=(148, 226, 213, 255),
        font=font_meta,
    )

    # Top-right push alert badge
    if active_push_label:
        box_w = 340
        draw.rounded_rectangle([w - box_w - 16, 14, w - 16, 62], radius=10, fill=(220, 38, 38, 230))
        draw.text((w - box_w - 2, 26), f"EXTERNAL PUSH: {active_push_label}", fill=(255, 255, 255, 255), font=font_badge)

    return np.asarray(img)


def render_showcase(
    mjcf_path: str,
    onnx_path: str,
    out_dir: str,
    cmd_vx: float = 0.7,
    duration_s: float = 12.0,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model = build_g1_mujoco_model(mjcf_path, use_implicit_pd=True)
    data = mujoco.MjData(model)

    qpos_idx = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in G1_JOINT_NAMES]
    qvel_idx = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in G1_JOINT_NAMES]
    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    lfoot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rfoot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    data.qpos[0:3] = [0.0, 0.0, 0.80]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for i, a in enumerate(qpos_idx):
        data.qpos[a] = float(G1_DEFAULT_ANGLES[i])
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    # Three distinct pelvis external pushes (t_start, t_end, [Fx, Fy, Fz], label)
    pushes = [
        (2.5, 2.75, [0.0, 42.0, 0.0], "+42N Lateral (L)"),
        (5.5, 5.75, [0.0, -42.0, 0.0], "-42N Lateral (R)"),
        (8.5, 8.75, [-32.0, 32.0, 0.0], "45N Diagonal"),
    ]

    renderer = mujoco.Renderer(model, height=540, width=960)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = pelvis_id
    cam.distance = 2.65
    cam.azimuth = 128.0
    cam.elevation = -14.0
    cam.lookat[:] = [0.0, 0.0, 0.72]

    control_dt = 0.02
    n_substeps = 4
    total_steps = int(round(duration_s / control_dt))
    period = 0.8
    commands = np.array([cmd_vx, 0.0, 0.0], dtype=np.float32)
    cmd_scale = np.array([2.0, 2.0, 0.25], dtype=np.float32)
    last_actions = np.zeros(12, dtype=np.float32)

    t_hist, vx_hist, vy_hist, z_hist, lfoot_z, rfoot_z = [], [], [], [], [], []
    frames_mp4: list[np.ndarray] = []
    frames_gif: list[np.ndarray] = []
    storyboard_times = [1.2, 2.64, 3.6, 5.64, 8.64, 10.8]
    storyboard_titles = [
        "1. Steady Bipedal Gait (t=1.2s)",
        "2. Push #1: +42N Lateral (t=2.6s)",
        "3. Dynamic Recovery (t=3.6s)",
        "4. Push #2: -42N Lateral (t=5.6s)",
        "5. Push #3: 45N Diagonal (t=8.6s)",
        "6. Stable Cruise (t=10.8s)",
    ]
    storyboard_frames: dict[int, np.ndarray] = {}
    fell = False
    survived_steps = 0

    for step_i in range(total_steps):
        t = step_i * control_dt
        base_quat = data.qpos[3:7].copy()
        inv_q = inv_quat_np(base_quat)
        base_lin_vel = quat_rotate_np(inv_q, data.qvel[0:3])
        base_ang_vel = data.qvel[3:6].copy()
        proj_grav = quat_rotate_np(inv_q, np.array([0.0, 0.0, -1.0]))
        dof_pos = np.array([data.qpos[a] for a in qpos_idx], dtype=np.float32)
        dof_vel = np.array([data.qvel[a] for a in qvel_idx], dtype=np.float32)

        phase = (t % period) / period
        sin_p = np.array([math.sin(2.0 * math.pi * phase)], dtype=np.float32)
        cos_p = np.array([math.cos(2.0 * math.pi * phase)], dtype=np.float32)

        obs = np.concatenate(
            [
                (base_ang_vel * 0.25).astype(np.float32),
                proj_grav.astype(np.float32),
                commands * cmd_scale,
                (dof_pos - G1_DEFAULT_ANGLES) * 1.0,
                dof_vel * 0.05,
                last_actions,
                sin_p,
                cos_p,
            ],
            axis=0,
        )[None, :]

        actions = np.clip(sess.run(None, {in_name: obs})[0][0], -100.0, 100.0).astype(np.float32)
        target_pos = last_actions * 0.25 + G1_DEFAULT_ANGLES
        last_actions = actions

        data.ctrl[:] = target_pos
        data.xfrc_applied[:] = 0.0
        active_force = None
        active_label = None
        for t_s, t_e, f_vec, label in pushes:
            if t_s <= t < t_e:
                data.xfrc_applied[pelvis_id, :3] = f_vec
                active_force = np.array(f_vec, dtype=np.float64)
                active_label = label
                break

        for _ in range(n_substeps):
            mujoco.mj_step(model, data)

        z = float(data.qpos[2])
        if z < 0.45 or proj_grav[2] > -0.5:
            fell = True
        if not fell:
            survived_steps = step_i + 1

        t_hist.append(t)
        vx_hist.append(float(base_lin_vel[0]))
        vy_hist.append(float(base_lin_vel[1]))
        z_hist.append(z)
        lfoot_z.append(float(data.xpos[lfoot_id, 2]))
        rfoot_z.append(float(data.xpos[rfoot_id, 2]))

        # Render at 25 FPS (every 2 control steps) for smooth MP4, 12.5 FPS for compact GIF
        need_story_idx = None
        for idx, st in enumerate(storyboard_times):
            if idx not in storyboard_frames and abs(t - st) < control_dt * 0.6:
                need_story_idx = idx
                break

        if step_i % 2 == 0 or need_story_idx is not None:
            cam.azimuth = 128.0 + 16.0 * math.sin(2.0 * math.pi * t / duration_s)
            renderer.update_scene(data, camera=cam)
            if active_force is not None:
                p_pelvis = data.xpos[pelvis_id].copy()
                add_force_arrow(renderer.scene, p_pelvis - active_force * 0.009, active_force, scale=0.009)
            rgb = renderer.render()
            ann = annotate_frame(rgb, t, cmd_vx, float(base_lin_vel[0]), float(base_lin_vel[1]), z, active_label)
            if step_i % 2 == 0:
                frames_mp4.append(ann)
                if step_i % 6 == 0:
                    small = np.asarray(Image.fromarray(ann).resize((480, 270), Image.Resampling.LANCZOS))
                    frames_gif.append(small)
            if need_story_idx is not None:
                storyboard_frames[need_story_idx] = ann

    renderer.close()

    mp4_path = out / "g1_push_recovery.mp4"
    gif_path = out / "g1_push_recovery.gif"
    imageio.mimsave(mp4_path, frames_mp4, fps=25, quality=8, macro_block_size=None)
    imageio.mimsave(gif_path, frames_gif, fps=8.33, loop=0)

    # Save 2x3 storyboard filmstrip
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    for idx, ax in enumerate(axes.flat):
        ax.imshow(storyboard_frames[idx])
        ax.set_title(storyboard_titles[idx], color="#f8fafc", fontsize=11.5, fontweight="bold", pad=6)
        ax.axis("off")
    fig.suptitle(
        "Unitree G1 12-DoF Humanoid — Zero-Shot Genesis -> MuJoCo 4.1 Sim2Sim & Push Recovery",
        color="#f8fafc",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    filmstrip_path = out / "g1_sim2sim_filmstrip.png"
    fig.savefig(filmstrip_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Save 3-panel telemetry plot
    t_arr = np.array(t_hist)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 8.6), sharex=True, dpi=150)
    fig.patch.set_facecolor("#ffffff")

    for ax in (ax1, ax2, ax3):
        for t_s, t_e, _, lbl in pushes:
            ax.axvspan(t_s, t_e, color="#fee2e2", alpha=0.85, zorder=0)
        ax.grid(True, linestyle="--", alpha=0.35)

    ax1.plot(t_arr, vx_hist, color="#2563eb", lw=1.8, label="Actual Forward Velocity vx (m/s)")
    ax1.axhline(cmd_vx, color="#0f172a", ls="--", lw=1.4, label=f"Command vx = {cmd_vx:.2f} m/s")
    ax1.set_ylim(-0.1, 1.15)
    ax1.set_ylabel("vx (m/s)", fontsize=10.5)
    ax1.set_title(
        f"Unitree G1 12-DoF Zero-Shot Sim2Sim Telemetry (MuJoCo 4.1.0, Survived: {survived_steps}/{total_steps})",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax1.legend(loc="lower right", fontsize=9.5, framealpha=0.92)
    for t_s, t_e, _, lbl in pushes:
        ax1.text((t_s + t_e) * 0.5, 1.09, lbl, ha="center", va="top", fontsize=8.8, color="#b91c1c", fontweight="bold")

    ax2.plot(t_arr, vy_hist, color="#7c3aed", lw=1.6, label="Lateral Velocity vy (m/s)")
    ax2_r = ax2.twinx()
    ax2_r.plot(t_arr, z_hist, color="#059669", lw=1.8, label="Pelvis Height z (m)")
    ax2_r.set_ylim(0.55, 0.90)
    ax2.set_ylabel("vy (m/s)", color="#7c3aed", fontsize=10.5)
    ax2_r.set_ylabel("Pelvis z (m)", color="#059669", fontsize=10.5)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=9.5, framealpha=0.92)

    ax3.plot(t_arr, lfoot_z, color="#ea580c", lw=1.6, label="Left Foot z (m)")
    ax3.plot(t_arr, rfoot_z, color="#0284c7", lw=1.6, label="Right Foot z (m)")
    ax3.set_ylabel("Foot z (m)", fontsize=10.5)
    ax3.set_xlabel("Time (s)", fontsize=10.5)
    ax3.legend(loc="upper right", fontsize=9.5, framealpha=0.92)

    plt.tight_layout()
    telemetry_path = out / "g1_sim2sim_telemetry.png"
    fig.savefig(telemetry_path, dpi=150)
    plt.close(fig)

    summary = {
        "survived_steps": survived_steps,
        "total_steps": total_steps,
        "survived_full_episode": not fell,
        "cmd_vx_mps": cmd_vx,
        "mean_vx_mps": round(float(np.mean(vx_hist[50:])), 4),
        "min_base_z_m": round(float(np.min(z_hist)), 4),
        "max_abs_vy_mps": round(float(np.max(np.abs(vy_hist))), 4),
        "final_distance_x_m": round(float(data.qpos[0]), 4),
        "pushes": [{"t_start": s, "t_end": e, "force_N": f, "label": l} for s, e, f, l in pushes],
        "outputs": {
            "mp4": str(mp4_path),
            "gif": str(gif_path),
            "filmstrip": str(filmstrip_path),
            "telemetry": str(telemetry_path),
        },
    }
    (out / "g1_showcase_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mjcf", type=str, required=True)
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--cmd_vx", type=float, default=0.7)
    parser.add_argument("--duration_s", type=float, default=12.0)
    args = parser.parse_args()
    render_showcase(args.mjcf, args.onnx, args.out_dir, cmd_vx=args.cmd_vx, duration_s=args.duration_s)


if __name__ == "__main__":
    main()
