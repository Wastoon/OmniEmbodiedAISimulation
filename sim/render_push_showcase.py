"""Render MuJoCo 4.1.0 3D push-disturbance recovery video (MP4/GIF), storyboard, and telemetry plots."""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from go2_sim2sim_mujoco import (
    DEFAULT_DOF_POS,
    EFFORT_LIMITS,
    JOINT_NAMES,
    inv_quat_np,
    quat_rotate_np,
)


def build_showcase_model(kp: float = 20.0, kd: float = 0.5, armature: float = 0.10) -> mujoco.MjModel:
    """Build Go2 MuJoCo model with textured ground, directional shadow light, and implicit PD."""
    gs_spec = importlib.util.find_spec("genesis")
    if gs_spec is None or not gs_spec.submodule_search_locations:
        raise RuntimeError("genesis-world package not found (used for bundled Go2 URDF assets)")
    urdf_path = pathlib.Path(gs_spec.submodule_search_locations[0]) / "assets/urdf/go2/urdf/go2.urdf"
    spec = mujoco.MjSpec.from_file(str(urdf_path))
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.headlight.ambient = [0.45, 0.45, 0.48]
    spec.visual.headlight.diffuse = [0.65, 0.65, 0.65]

    tex = spec.add_texture()
    tex.name = "grid_tex"
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.rgb1 = [0.88, 0.90, 0.93]
    tex.rgb2 = [0.74, 0.78, 0.84]
    tex.width = 512
    tex.height = 512

    mat = spec.add_material()
    mat.name = "grid_mat"
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid_tex"
    mat.texuniform = True
    mat.texrepeat = [2.0, 2.0]
    mat.reflectance = 0.12

    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [50.0, 50.0, 0.1]
    floor.material = "grid_mat"
    floor.friction = [1.0, 0.005, 0.0001]

    light = spec.worldbody.add_light()
    light.pos = [2.0, -2.0, 5.0]
    light.dir = [-0.3, 0.3, -1.0]
    light.castshadow = True

    root_body = spec.worldbody.first_body()
    fj = root_body.add_freejoint()
    fj.name = "root_freejoint"

    for j in spec.joints:
        if j.name in JOINT_NAMES:
            j.armature = armature

    for jname, effort in zip(JOINT_NAMES, EFFORT_LIMITS):
        act = spec.add_actuator()
        act.name = f"act_{jname}"
        act.target = jname
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.dyntype = mujoco.mjtDyn.mjDYN_NONE
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0] = kp
        act.biasprm[0] = 0.0
        act.biasprm[1] = -kp
        act.biasprm[2] = -kd
        act.forcelimited = True
        act.forcerange = [-float(effort), float(effort)]

    return spec.compile()


def run_rollout(
    model: mujoco.MjModel,
    onnx_path: str,
    cmd_vx: float = 0.8,
    duration_s: float = 12.0,
    pushes: list[tuple[float, float, list[float], str]] | None = None,
    render: bool = False,
    width: int = 960,
    height: int = 540,
) -> tuple[dict, list[np.ndarray], dict[str, np.ndarray]]:
    data = mujoco.MjData(model)
    qpos_idx = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_NAMES]
    qvel_idx = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_NAMES]
    base_body_id = 1

    data.qpos[0:3] = [0.0, 0.0, 0.42]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for i, a in enumerate(qpos_idx):
        data.qpos[a] = float(DEFAULT_DOF_POS[i])
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    control_dt = 0.02
    n_substeps = 4
    total_steps = int(round(duration_s / control_dt))
    commands = np.array([cmd_vx, 0.0, 0.0], dtype=np.float32)
    cmd_scale = np.array([2.0, 2.0, 0.25], dtype=np.float32)
    last_actions = np.zeros(12, dtype=np.float32)

    renderer = None
    cam = None
    if render:
        renderer = mujoco.Renderer(model, height=height, width=width)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = base_body_id
        cam.distance = 1.95
        cam.elevation = -20.0
        cam.azimuth = 132.0

    frames: list[np.ndarray] = []
    key_frames: dict[str, np.ndarray] = {}
    ts, vxs, vys, zs = [], [], [], []
    fell = False

    def annotate_frame(rgb: np.ndarray, t: float, vx: float, vy: float, z: float, push_label: str) -> np.ndarray:
        img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(img, "RGBA")
        draw.rectangle([16, 16, 488, 102], fill=(15, 23, 42, 200), outline=(96, 165, 250, 225), width=2)
        try:
            font_lg = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 17)
            font_sm = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 15)
        except Exception:
            font_lg = ImageFont.load_default()
            font_sm = font_lg
        draw.text((28, 24), "Unitree Go2 | Genesis -> MuJoCo Sim2Sim", fill=(241, 245, 249, 255), font=font_lg)
        draw.text(
            (28, 52),
            f"t={t:4.2f}s | cmd_vx={cmd_vx:.1f} | vx={vx:+.2f} m/s",
            fill=(147, 197, 253, 255),
            font=font_sm,
        )
        draw.text(
            (28, 74),
            f"vy={vy:+.2f} m/s | height z={z:.3f} m",
            fill=(167, 243, 208, 255),
            font=font_sm,
        )
        if push_label:
            draw.rectangle([width - 390, 16, width - 16, 70], fill=(220, 38, 38, 230), outline=(254, 202, 202, 255), width=2)
            draw.text((width - 374, 33), push_label, fill=(255, 255, 255, 255), font=font_lg)
        return np.asarray(img)

    for step in range(total_steps):
        t = step * control_dt
        base_quat = data.qpos[3:7].copy()
        inv_q = inv_quat_np(base_quat)
        base_lin_vel = quat_rotate_np(inv_q, data.qvel[0:3])
        base_ang_vel = data.qvel[3:6].copy()
        proj_grav = quat_rotate_np(inv_q, np.array([0.0, 0.0, -1.0]))
        dof_pos = np.array([data.qpos[a] for a in qpos_idx], dtype=np.float32)
        dof_vel = np.array([data.qvel[a] for a in qvel_idx], dtype=np.float32)

        obs = np.concatenate(
            [
                (base_ang_vel * 0.25).astype(np.float32),
                proj_grav.astype(np.float32),
                commands * cmd_scale,
                (dof_pos - DEFAULT_DOF_POS) * 1.0,
                dof_vel * 0.05,
                last_actions,
            ],
            axis=0,
        )[None, :]

        actions = np.clip(sess.run(None, {in_name: obs})[0][0], -100.0, 100.0).astype(np.float32)
        target_pos = last_actions * 0.25 + DEFAULT_DOF_POS
        last_actions = actions
        data.ctrl[:] = target_pos

        active_force = np.zeros(3, dtype=np.float64)
        push_label = ""
        if pushes:
            for t_start, t_end, f_vec, label in pushes:
                if t_start <= t < t_end:
                    active_force = np.array(f_vec, dtype=np.float64)
                    push_label = label
                    break

        data.xfrc_applied[:] = 0.0
        data.xfrc_applied[base_body_id, :3] = active_force

        for _ in range(n_substeps):
            mujoco.mj_step(model, data)

        z = float(data.qpos[2])
        if z < 0.18 or proj_grav[2] > -0.5:
            fell = True

        ts.append(t)
        vxs.append(float(base_lin_vel[0]))
        vys.append(float(base_lin_vel[1]))
        zs.append(z)

        if render and renderer is not None and step % 2 == 0:
            renderer.update_scene(data, camera=cam)
            if np.linalg.norm(active_force) > 1e-3:
                scn = renderer.scene
                if scn.ngeom < scn.maxgeom:
                    g = scn.geoms[scn.ngeom]
                    p_end = data.xpos[base_body_id].copy() + np.array([0.0, 0.0, 0.08])
                    f_dir = active_force / np.linalg.norm(active_force)
                    p_start = p_end - f_dir * 0.55
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.025, p_start, p_end)
                    g.rgba[:] = [0.95, 0.15, 0.15, 0.95]
                    scn.ngeom += 1
            rgb = renderer.render()
            ann = annotate_frame(rgb, t, float(base_lin_vel[0]), float(base_lin_vel[1]), z, push_label)
            frames.append(ann)
            if step == 10:
                key_frames["01_init"] = ann
            elif step == 100:
                key_frames["02_steady_trot"] = ann
            elif step == 156:
                key_frames["03_push1_impact"] = ann
            elif step == 180:
                key_frames["04_push1_recover"] = ann
            elif step == 330:
                key_frames["05_push2_impact"] = ann
            elif step == 460:
                key_frames["06_full_recovery"] = ann

    if renderer is not None:
        renderer.close()

    return (
        {
            "t": ts,
            "vx": vxs,
            "vy": vys,
            "z": zs,
            "survived": not fell,
            "final_x": float(data.qpos[0]),
            "steady_vx": float(np.mean(vxs[50:])),
            "steady_z": float(np.mean(zs[50:])),
        },
        frames,
        key_frames,
    )


def main() -> None:
    repo_root = THIS_DIR.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=str, default=str(repo_root / "checkpoints/go2_policy.onnx"))
    parser.add_argument("--out_dir", type=str, default=str(repo_root / "assets"))
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_showcase_model(kp=20.0, kd=0.5, armature=0.10)
    pushes = [
        (3.0, 3.25, [0.0, 45.0, 0.0], "PUSH #1: +45N Lateral (+Y)"),
        (6.5, 6.75, [0.0, -45.0, 0.0], "PUSH #2: -45N Lateral (-Y)"),
        (9.5, 9.75, [-35.0, 25.0, 0.0], "PUSH #3: Diag (-35N, +25N)"),
    ]
    push_tel, frames, key_frames = run_rollout(
        model, args.onnx, cmd_vx=0.8, duration_s=12.0, pushes=pushes, render=True
    )

    imageio.mimsave(str(out_dir / "go2_push_recovery.mp4"), frames, fps=25, codec="libx264", quality=8)
    gif_frames = [np.asarray(Image.fromarray(f).resize((640, 360), Image.Resampling.LANCZOS)) for f in frames[::2]]
    imageio.mimsave(str(out_dir / "go2_push_recovery.gif"), gif_frames, duration=80, loop=0)

    order = ["01_init", "02_steady_trot", "03_push1_impact", "04_push1_recover", "05_push2_impact", "06_full_recovery"]
    tiles = [Image.fromarray(key_frames[k]).resize((640, 360), Image.Resampling.LANCZOS) for k in order if k in key_frames]
    grid = Image.new("RGB", (640 * 3, 360 * 2), (15, 23, 42))
    for idx, tile in enumerate(tiles):
        grid.paste(tile, ((idx % 3) * 640, (idx // 3) * 360))
    grid.save(str(out_dir / "sim2sim_gait_filmstrip.png"), optimize=True)

    tel_05, _, _ = run_rollout(model, args.onnx, cmd_vx=0.5, duration_s=8.0, render=False)
    tel_08, _, _ = run_rollout(model, args.onnx, cmd_vx=0.8, duration_s=8.0, render=False)
    tel_10, _, _ = run_rollout(model, args.onnx, cmd_vx=1.0, duration_s=8.0, render=False)
    tel_unaligned, _, _ = run_rollout(
        build_showcase_model(kp=20.0, kd=0.5, armature=0.0), args.onnx, cmd_vx=0.8, duration_s=4.0, render=False
    )

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), dpi=160)

    ax = axes[0]
    ax.plot(tel_05["t"], tel_05["vx"], label="cmd=0.5 m/s (actual)", lw=2.0, color="#2563eb")
    ax.axhline(0.5, ls="--", lw=1.1, color="#2563eb", alpha=0.55)
    ax.plot(tel_08["t"], tel_08["vx"], label="cmd=0.8 m/s (actual)", lw=2.0, color="#16a34a")
    ax.axhline(0.8, ls="--", lw=1.1, color="#16a34a", alpha=0.55)
    ax.plot(tel_10["t"], tel_10["vx"], label="cmd=1.0 m/s (actual)", lw=2.0, color="#ea580c")
    ax.axhline(1.0, ls="--", lw=1.1, color="#ea580c", alpha=0.55)
    ax.set_title("A. Zero-Shot Sim2Sim Velocity Tracking", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Forward Velocity vx (m/s)")
    ax.set_ylim(-0.1, 1.25)
    ax.legend(fontsize=8.5, loc="lower right")

    ax = axes[1]
    ax.plot(push_tel["t"], push_tel["vx"], label="vx (forward)", lw=2.0, color="#16a34a")
    ax.plot(push_tel["t"], push_tel["vy"], label="vy (lateral)", lw=1.8, color="#dc2626")
    ax.plot(push_tel["t"], push_tel["z"], label="base height z (m)", lw=1.8, color="#7c3aed")
    for t_s, t_e, _, _ in pushes:
        ax.axvspan(t_s, t_e, color="#ef4444", alpha=0.22)
    ax.set_title("B. External Push Disturbance Recovery", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Velocity (m/s) / Height (m)")
    ax.legend(fontsize=8.5, loc="lower right")

    ax = axes[2]
    ax.plot(tel_08["t"][:200], tel_08["z"][:200], label="Aligned (armature=0.10, IMPLICITFAST)", lw=2.2, color="#059669")
    ax.plot(tel_unaligned["t"], tel_unaligned["z"], label="Unaligned (MuJoCo default armature=0.0)", lw=2.0, color="#dc2626", ls="-.")
    ax.axhline(0.30, ls=":", lw=1.2, color="#475569", label="Target height (0.30 m)")
    ax.axhline(0.18, ls="--", lw=1.1, color="#991b1b", alpha=0.6, label="Fall threshold (0.18 m)")
    ax.set_title("C. Physics Alignment: Armature Ablation", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Base Height z (m)")
    ax.set_ylim(0.05, 0.48)
    ax.legend(fontsize=8.0, loc="upper right")

    fig.tight_layout()
    fig.savefig(str(out_dir / "sim2sim_telemetry.png"), dpi=160)
    plt.close(fig)
    print(json.dumps({k: push_tel[k] for k in ("survived", "final_x", "steady_vx", "steady_z")}, indent=2))


if __name__ == "__main__":
    main()
