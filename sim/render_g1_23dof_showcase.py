"""Render Whole-Body 23-DoF Unitree G1 Rough-Terrain + External-Push Showcase on MuJoCo 4.1.0."""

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

from g1_23dof_sim2sim_mujoco import build_g1_23dof_mujoco_model, inv_quat_np, quat_rotate_np
import sys
from pathlib import Path
if str(Path(__file__).resolve().parent.parent / 'train') not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'train'))

from g1_23dof_utils import G1_23DOF_DEFAULT_ANGLES, G1_23DOF_JOINT_NAMES, terrain_height_analytical_np


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def add_force_arrow(scene: mujoco.MjvScene, p_start: np.ndarray, force_vec: np.ndarray, scale: float = 0.010) -> None:
    if scene.ngeom >= scene.maxgeom or float(np.linalg.norm(force_vec)) < 1e-3:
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
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.025, p_start.astype(np.float64), p_end.astype(np.float64))
    scene.ngeom += 1


def annotate_frame(
    frame: np.ndarray,
    t: float,
    cmd_vx: float,
    vx: float,
    vy: float,
    rel_z: float,
    terrain_h: float,
    active_push_label: str | None,
) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    w, _ = img.size
    font_title = load_font(19)
    font_meta = load_font(15)
    font_badge = load_font(17)

    draw.rounded_rectangle([14, 14, 560, 92], radius=10, fill=(15, 23, 42, 210))
    draw.text((26, 22), "Unitree G1 23-DoF Whole-Body | Rough Terrain Sim2Sim", fill=(248, 250, 252, 255), font=font_title)
    draw.text(
        (26, 54),
        f"t={t:4.2f}s  vx={vx:+.2f}/{cmd_vx:.2f}m/s  vy={vy:+.2f}  rel_z={rel_z:.2f}m  hill={terrain_h*100:+.1f}cm",
        fill=(148, 226, 213, 255),
        font=font_meta,
    )

    if active_push_label:
        box_w = 345
        draw.rounded_rectangle([w - box_w - 16, 14, w - 16, 62], radius=10, fill=(220, 38, 38, 230))
        draw.text((w - box_w - 2, 26), f"EXTERNAL PUSH: {active_push_label}", fill=(255, 255, 255, 255), font=font_badge)

    return np.asarray(img)


def render_showcase(
    mjcf_path: str,
    onnx_path: str,
    out_dir: str,
    cmd_vx: float = 0.7,
    duration_s: float = 12.0,
    rough_scale: float = 1.0,
    push_lat_n: float = 40.0,
    push_diag_n: float = 30.0,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model, _ = build_g1_23dof_mujoco_model(mjcf_path, terrain_mode="rough", rough_scale=rough_scale)
    data = mujoco.MjData(model)

    qpos_idx = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in G1_23DOF_JOINT_NAMES]
    qvel_idx = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in G1_23DOF_JOINT_NAMES]
    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    lfoot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rfoot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    z0 = float(terrain_height_analytical_np(np.array(0.0), np.array(0.0), rough_scale=rough_scale))
    data.qpos[0:3] = [0.0, 0.0, z0 + 0.80]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for i, a in enumerate(qpos_idx):
        data.qpos[a] = float(G1_23DOF_DEFAULT_ANGLES[i])
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    diag_mag = int(round(math.hypot(push_diag_n, push_diag_n)))
    pushes = [
        (2.8, 3.05, [0.0, push_lat_n, 0.0], f"+{int(push_lat_n)}N Lateral (L)"),
        (6.0, 6.25, [0.0, -push_lat_n, 0.0], f"-{int(push_lat_n)}N Lateral (R)"),
        (9.0, 9.25, [-push_diag_n, push_diag_n, 0.0], f"{diag_mag}N Diagonal"),
    ]

    renderer = mujoco.Renderer(model, height=540, width=960)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = pelvis_id
    cam.distance = 2.75
    cam.azimuth = 128.0
    cam.elevation = -16.0

    control_dt = 0.02
    n_substeps = 4
    total_steps = int(round(duration_s / control_dt))
    period = 0.8
    commands = np.array([cmd_vx, 0.0, 0.0], dtype=np.float32)
    cmd_scale = np.array([2.0, 2.0, 0.25], dtype=np.float32)
    last_actions = np.zeros(23, dtype=np.float32)

    t_hist, vx_hist, vy_hist, rel_z_hist, th_hist = [], [], [], [], []
    l_arm_hist, r_arm_hist, lfoot_rel_z, rfoot_rel_z = [], [], [], []
    frames_mp4, frames_gif = [], []
    storyboard_times = [1.4, 2.94, 4.4, 6.14, 9.14, 11.2]
    storyboard_titles = [
        "1. Rough Hills + Arm Swing (t=1.4s)",
        f"2. Push #1: +{int(push_lat_n)}N Lateral (t=2.9s)",
        "3. Blind Uphill Stride (t=4.4s)",
        f"4. Push #2: -{int(push_lat_n)}N Lateral (t=6.1s)",
        f"5. Push #3: {diag_mag}N Diagonal (t=9.1s)",
        "6. Stable Rough Cruise (t=11.2s)",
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
        obs = np.concatenate(
            [
                (base_ang_vel * 0.25).astype(np.float32),
                proj_grav.astype(np.float32),
                commands * cmd_scale,
                (dof_pos - G1_23DOF_DEFAULT_ANGLES) * 1.0,
                dof_vel * 0.05,
                last_actions,
                np.array([math.sin(2.0 * math.pi * phase)], dtype=np.float32),
                np.array([math.cos(2.0 * math.pi * phase)], dtype=np.float32),
            ],
            axis=0,
        )[None, :]

        actions = np.clip(sess.run(None, {in_name: obs})[0][0], -100.0, 100.0).astype(np.float32)
        target_pos = last_actions * 0.25 + G1_23DOF_DEFAULT_ANGLES
        last_actions = actions

        data.ctrl[:] = target_pos
        data.xfrc_applied[:] = 0.0
        active_force, active_label = None, None
        for t_s, t_e, f_vec, label in pushes:
            if t_s <= t < t_e:
                data.xfrc_applied[pelvis_id, :3] = f_vec
                active_force = np.array(f_vec, dtype=np.float64)
                active_label = label
                break

        for _ in range(n_substeps):
            mujoco.mj_step(model, data)

        th = float(terrain_height_analytical_np(np.array(data.qpos[0]), np.array(data.qpos[1]), rough_scale=rough_scale))
        rel_z = float(data.qpos[2]) - th
        lf_h = float(terrain_height_analytical_np(np.array(data.xpos[lfoot_id, 0]), np.array(data.xpos[lfoot_id, 1]), rough_scale=rough_scale))
        rf_h = float(terrain_height_analytical_np(np.array(data.xpos[rfoot_id, 0]), np.array(data.xpos[rfoot_id, 1]), rough_scale=rough_scale))

        if rel_z < 0.45 or proj_grav[2] > -0.5:
            fell = True
        if not fell:
            survived_steps = step_i + 1

        t_hist.append(t)
        vx_hist.append(float(base_lin_vel[0]))
        vy_hist.append(float(base_lin_vel[1]))
        rel_z_hist.append(rel_z)
        th_hist.append(th)
        l_arm_hist.append(float(dof_pos[13] - G1_23DOF_DEFAULT_ANGLES[13]))
        r_arm_hist.append(float(dof_pos[18] - G1_23DOF_DEFAULT_ANGLES[18]))
        lfoot_rel_z.append(float(data.xpos[lfoot_id, 2]) - lf_h)
        rfoot_rel_z.append(float(data.xpos[rfoot_id, 2]) - rf_h)

        need_story_idx = None
        for idx, st in enumerate(storyboard_times):
            if idx not in storyboard_frames and abs(t - st) < control_dt * 0.6:
                need_story_idx = idx
                break

        if step_i % 2 == 0 or need_story_idx is not None:
            cam.azimuth = 126.0 + 18.0 * math.sin(2.0 * math.pi * t / duration_s)
            renderer.update_scene(data, camera=cam)
            if active_force is not None:
                p_pelvis = data.xpos[pelvis_id].copy()
                add_force_arrow(renderer.scene, p_pelvis - active_force * 0.010, active_force, scale=0.010)
            rgb = renderer.render()
            ann = annotate_frame(rgb, t, cmd_vx, float(base_lin_vel[0]), float(base_lin_vel[1]), rel_z, th, active_label)
            if step_i % 2 == 0:
                frames_mp4.append(ann)
                if step_i % 6 == 0:
                    frames_gif.append(np.asarray(Image.fromarray(ann).resize((480, 270), Image.Resampling.LANCZOS)))
            if need_story_idx is not None:
                storyboard_frames[need_story_idx] = ann

    renderer.close()

    mp4_path = out / "g1_23dof_rough_push.mp4"
    gif_path = out / "g1_23dof_rough_push.gif"
    imageio.mimsave(mp4_path, frames_mp4, fps=25, quality=8, macro_block_size=None)
    imageio.mimsave(gif_path, frames_gif, fps=8.33, loop=0)

    # 2x3 Storyboard
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    for idx, ax in enumerate(axes.flat):
        ax.imshow(storyboard_frames[idx])
        ax.set_title(storyboard_titles[idx], color="#f8fafc", fontsize=11.5, fontweight="bold", pad=6)
        ax.axis("off")
    fig.suptitle(
        "Unitree G1 23-DoF Whole-Body — Zero-Shot Rough Terrain & Push Recovery (MuJoCo 4.1.0)",
        color="#f8fafc",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    filmstrip_path = out / "g1_23dof_filmstrip.png"
    fig.savefig(filmstrip_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 4-panel Whole-Body & Rough Terrain Telemetry
    t_arr = np.array(t_hist)
    arm_corr = float(np.corrcoef(l_arm_hist[50:], r_arm_hist[50:])[0, 1])
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(12.2, 10.6), sharex=True, dpi=150)
    fig.patch.set_facecolor("#ffffff")
    for ax in (ax1, ax2, ax3, ax4):
        for t_s, t_e, _, _ in pushes:
            ax.axvspan(t_s, t_e, color="#fee2e2", alpha=0.85, zorder=0)
        ax.grid(True, linestyle="--", alpha=0.35)

    ax1.plot(t_arr, vx_hist, color="#2563eb", lw=1.8, label="Actual Forward Velocity vx (m/s)")
    ax1.axhline(cmd_vx, color="#0f172a", ls="--", lw=1.4, label=f"Command vx = {cmd_vx:.2f} m/s")
    ax1.set_ylim(-0.1, 1.15)
    ax1.set_ylabel("vx (m/s)")
    ax1.set_title(
        f"Unitree G1 23-DoF Whole-Body Rough-Terrain Telemetry (Survived: {survived_steps}/{total_steps}, Arm Counter-Phase r={arm_corr:.2f})",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax1.legend(loc="lower right", fontsize=9.0, framealpha=0.92)
    for t_s, t_e, _, lbl in pushes:
        ax1.text((t_s + t_e) * 0.5, 1.09, lbl, ha="center", va="top", fontsize=8.5, color="#b91c1c", fontweight="bold")

    ax2.plot(t_arr, [h * 100.0 for h in th_hist], color="#b45309", lw=1.8, label="Terrain Elevation h(x,y) (cm)")
    ax2_r = ax2.twinx()
    ax2_r.plot(t_arr, rel_z_hist, color="#059669", lw=1.8, label="Terrain-Relative Pelvis Height z-h (m)")
    ax2_r.set_ylim(0.60, 0.90)
    ax2.set_ylabel("Hill h (cm)", color="#b45309")
    ax2_r.set_ylabel("Pelvis z-h (m)", color="#059669")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=9.0, framealpha=0.92)

    ax3.plot(t_arr, l_arm_hist, color="#7c3aed", lw=1.7, label="Left Shoulder Pitch Delta (rad)")
    ax3.plot(t_arr, r_arm_hist, color="#ec4899", lw=1.7, ls="--", label="Right Shoulder Pitch Delta (rad)")
    ax3.set_ylabel("Arm Swing (rad)")
    ax3.legend(loc="upper right", fontsize=9.0, framealpha=0.92)

    ax4.plot(t_arr, lfoot_rel_z, color="#ea580c", lw=1.6, label="Left Foot Terrain-Relative z (m)")
    ax4.plot(t_arr, rfoot_rel_z, color="#0284c7", lw=1.6, label="Right Foot Terrain-Relative z (m)")
    ax4.set_ylabel("Foot z-h (m)")
    ax4.set_xlabel("Time (s)")
    ax4.legend(loc="upper right", fontsize=9.0, framealpha=0.92)

    plt.tight_layout()
    telemetry_path = out / "g1_23dof_telemetry.png"
    fig.savefig(telemetry_path, dpi=150)
    plt.close(fig)

    summary = {
        "survived_steps": survived_steps,
        "total_steps": total_steps,
        "survived_full_episode": not fell,
        "cmd_vx_mps": cmd_vx,
        "mean_vx_mps": round(float(np.mean(vx_hist[50:])), 4),
        "min_rel_base_z_m": round(float(np.min(rel_z_hist)), 4),
        "terrain_elevation_span_cm": round(float((np.max(th_hist) - np.min(th_hist)) * 100.0), 2),
        "arm_counter_phase_corr": round(arm_corr, 4),
        "final_distance_x_m": round(float(data.qpos[0]), 4),
    }
    (out / "g1_23dof_showcase_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mjcf", type=str, required=True)
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--cmd_vx", type=float, default=0.7)
    parser.add_argument("--duration_s", type=float, default=12.0)
    parser.add_argument("--rough_scale", type=float, default=1.0)
    parser.add_argument("--push_lat_n", type=float, default=40.0)
    parser.add_argument("--push_diag_n", type=float, default=30.0)
    args = parser.parse_args()
    render_showcase(
        args.mjcf,
        args.onnx,
        args.out_dir,
        cmd_vx=args.cmd_vx,
        duration_s=args.duration_s,
        rough_scale=args.rough_scale,
        push_lat_n=args.push_lat_n,
        push_diag_n=args.push_diag_n,
    )


if __name__ == "__main__":
    main()
