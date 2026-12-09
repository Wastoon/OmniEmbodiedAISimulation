"""Unitree G1 12-DoF zero-shot Sim2Sim verifier, interactive mjpython viewer, and showcase renderer on MuJoCo 4.1.0."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import mujoco
import numpy as np
import onnxruntime as ort


G1_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]

G1_DEFAULT_ANGLES = np.array(
    [-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0],
    dtype=np.float32,
)
G1_KPS = np.array([100, 100, 100, 150, 40, 40, 100, 100, 100, 150, 40, 40], dtype=np.float32)
G1_KDS = np.array([2, 2, 2, 4, 2, 2, 2, 2, 2, 4, 2, 2], dtype=np.float32)
G1_EFFORT_LIMITS = np.array([88, 139, 88, 139, 50, 50, 88, 139, 88, 139, 50, 50], dtype=np.float32)


def inv_quat_np(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_rotate_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qw = q[0]
    qv = q[1:4]
    a = v * (2.0 * qw * qw - 1.0)
    b = np.cross(qv, v) * qw * 2.0
    c = qv * np.dot(qv, v) * 2.0
    return a + b + c


def build_g1_mujoco_model(mjcf_path: str, use_implicit_pd: bool = True) -> mujoco.MjModel:
    """Load g1_12dof.xml into MuJoCo 4.1 via MjSpec, adding checkered ground and implicit PD actuators."""
    spec = mujoco.MjSpec.from_file(str(pathlib.Path(mjcf_path).resolve()))
    spec.option.timestep = 0.005  # 200 Hz (4 substeps per 50 Hz RL step, matching Genesis)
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
    light.pos = [2.5, -2.5, 5.5]
    light.dir = [-0.3, 0.3, -1.0]
    light.castshadow = True

    if use_implicit_pd:
        # Convert existing 12 motor actuators in g1_12dof.xml into implicit position+velocity PD actuators
        kp_map = dict(zip(G1_JOINT_NAMES, G1_KPS))
        kd_map = dict(zip(G1_JOINT_NAMES, G1_KDS))
        eff_map = dict(zip(G1_JOINT_NAMES, G1_EFFORT_LIMITS))
        for act in spec.actuators:
            jname = act.target
            if jname in kp_map:
                kp = float(kp_map[jname])
                kd = float(kd_map[jname])
                eff = float(eff_map[jname])
                act.dyntype = mujoco.mjtDyn.mjDYN_NONE
                act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
                act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
                act.gainprm[0] = kp
                act.biasprm[0] = 0.0
                act.biasprm[1] = -kp
                act.biasprm[2] = -kd
                act.forcelimited = True
                act.forcerange = [-eff, eff]

    model = spec.compile()
    # Ensure floating base 6-DoF freejoint has zero damping/armature/frictionloss (matching Genesis)
    model.dof_damping[:6] = 0.0
    model.dof_armature[:6] = 0.0
    model.dof_frictionloss[:6] = 0.0
    return model


def run_g1_sim2sim(
    mjcf_path: str,
    onnx_path: str,
    cmd_vx: float = 0.7,
    cmd_vy: float = 0.0,
    cmd_wz: float = 0.0,
    duration_s: float = 10.0,
    viewer: bool = False,
    pushes: list[tuple[float, float, list[float], str]] | None = None,
    simulate_action_latency: bool = True,
) -> dict:
    model = build_g1_mujoco_model(mjcf_path, use_implicit_pd=True)
    data = mujoco.MjData(model)

    qpos_idx = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in G1_JOINT_NAMES]
    qvel_idx = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in G1_JOINT_NAMES]
    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

    data.qpos[0:3] = [0.0, 0.0, 0.80]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for i, a in enumerate(qpos_idx):
        data.qpos[a] = float(G1_DEFAULT_ANGLES[i])
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    control_dt = 0.02
    n_substeps = 4
    total_steps = int(round(duration_s / control_dt))
    period = 0.8
    commands = np.array([cmd_vx, cmd_vy, cmd_wz], dtype=np.float32)
    cmd_scale = np.array([2.0, 2.0, 0.25], dtype=np.float32)
    last_actions = np.zeros(12, dtype=np.float32)

    vx_hist, vy_hist, z_hist = [], [], []
    fell = False
    survived_steps = 0

    def step_once(step_i: int) -> None:
        nonlocal last_actions, fell, survived_steps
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
        exec_actions = last_actions if simulate_action_latency else actions
        target_pos = exec_actions * 0.25 + G1_DEFAULT_ANGLES
        last_actions = actions

        data.ctrl[:] = target_pos
        data.xfrc_applied[:] = 0.0
        if pushes:
            for t_s, t_e, f_vec, _ in pushes:
                if t_s <= t < t_e:
                    data.xfrc_applied[pelvis_id, :3] = f_vec
                    break

        for _ in range(n_substeps):
            mujoco.mj_step(model, data)

        z = float(data.qpos[2])
        if z < 0.45 or proj_grav[2] > -0.5:
            fell = True
        if not fell:
            survived_steps = step_i + 1
        vx_hist.append(float(base_lin_vel[0]))
        vy_hist.append(float(base_lin_vel[1]))
        z_hist.append(z)

    if viewer:
        from mujoco import viewer as mj_viewer

        with mj_viewer.launch_passive(model, data) as v:
            for i in range(total_steps):
                if not v.is_running():
                    break
                t0 = time.time()
                step_once(i)
                v.sync()
                rem = control_dt - (time.time() - t0)
                if rem > 0:
                    time.sleep(rem)
    else:
        for i in range(total_steps):
            step_once(i)

    steady_vx = float(np.mean(vx_hist[50:])) if len(vx_hist) > 50 else float(np.mean(vx_hist))
    steady_z = float(np.mean(z_hist[50:])) if len(z_hist) > 50 else float(np.mean(z_hist))
    result = {
        "engine": f"mujoco-{mujoco.__version__}",
        "robot": "Unitree-G1-12DoF",
        "cmd_vx_mps": cmd_vx,
        "cmd_wz_rads": cmd_wz,
        "duration_s": duration_s,
        "survived_steps": survived_steps,
        "total_steps": total_steps,
        "survived_full_episode": not fell,
        "steady_mean_vx_mps": round(steady_vx, 4),
        "steady_mean_base_z_m": round(steady_z, 4),
        "final_distance_x_m": round(float(data.qpos[0]), 4),
        "final_base_z_m": round(float(data.qpos[2]), 4),
    }
    print("=== MAC MUJOCO G1 SIM2SIM RESULT ===")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mjcf", type=str, required=True)
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--cmd_vx", type=float, default=0.7)
    parser.add_argument("--cmd_wz", type=float, default=0.0)
    parser.add_argument("--duration_s", type=float, default=10.0)
    parser.add_argument("--viewer", action="store_true", help="Launch interactive 3D MuJoCo viewer (use mjpython on macOS)")
    args = parser.parse_args()
    run_g1_sim2sim(args.mjcf, args.onnx, cmd_vx=args.cmd_vx, cmd_wz=args.cmd_wz, duration_s=args.duration_s, viewer=args.viewer)


if __name__ == "__main__":
    main()
