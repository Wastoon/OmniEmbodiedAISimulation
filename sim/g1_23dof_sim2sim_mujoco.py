"""Unitree G1 23-DoF zero-shot Sim2Sim verifier & interactive mjpython viewer on MuJoCo 4.1.0 (Flat & Rough Heightfield)."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

import sys
from pathlib import Path
if str(Path(__file__).resolve().parent.parent / 'train') not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'train'))

from g1_23dof_utils import (
    G1_23DOF_DEFAULT_ANGLES,
    G1_23DOF_EFFORT_LIMITS,
    G1_23DOF_JOINT_NAMES,
    G1_23DOF_KDS,
    G1_23DOF_KPS,
    TERRAIN_HALF_X,
    TERRAIN_HALF_Y,
    TERRAIN_NX,
    TERRAIN_NY,
    build_rough_terrain_heightfield,
    prepare_g1_23dof_clean_xml,
    terrain_height_analytical_np,
)


def inv_quat_np(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_rotate_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qw = q[0]
    qv = q[1:4]
    return v * (2.0 * qw * qw - 1.0) + np.cross(qv, v) * qw * 2.0 + qv * np.dot(qv, v) * 2.0


def build_g1_23dof_mujoco_model(
    mjcf_path: str,
    terrain_mode: str = "rough",
    rough_scale: float = 1.0,
) -> tuple[mujoco.MjModel, float]:
    """Load cleaned g1_23dof.xml into MuJoCo 4.1 with matching rough hfield or flat plane and implicit PD."""
    clean_xml = prepare_g1_23dof_clean_xml(mjcf_path)
    spec = mujoco.MjSpec.from_file(str(clean_xml))
    spec.option.timestep = 0.005  # 200 Hz (4 substeps per 50 Hz RL step, matching Genesis)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.headlight.ambient = [0.46, 0.46, 0.50]
    spec.visual.headlight.diffuse = [0.68, 0.68, 0.66]

    h_min_offset = 0.0
    if terrain_mode == "rough":
        # MuJoCo hfield uses row=y, col=x normalized to [0, 1] with size=[rx, ry, max_h, base_z]
        h_xy = build_rough_terrain_heightfield(rough_scale=rough_scale)  # (nx, ny) indexed [ix, iy]
        h_yx = h_xy.T.copy()  # (nrow=ny, ncol=nx)
        h_min = float(h_yx.min())
        h_max = float(h_yx.max())
        h_span = max(1e-4, h_max - h_min)
        h_norm = ((h_yx - h_min) / h_span).astype(np.float32)

        hf = spec.add_hfield()
        hf.name = "rough_hf"
        hf.nrow = TERRAIN_NY
        hf.ncol = TERRAIN_NX
        hf.size = [TERRAIN_HALF_X, TERRAIN_HALF_Y, h_span, 0.5]
        hf.userdata = h_norm.reshape(-1).tolist()

        # Crisp topographic checker texture for heightfield visual clarity
        tex = spec.add_texture()
        tex.name = "terrain_tex"
        tex.type = mujoco.mjtTexture.mjTEXTURE_2D
        tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
        tex.rgb1 = [0.76, 0.84, 0.80]
        tex.rgb2 = [0.56, 0.67, 0.66]
        tex.width = 512
        tex.height = 512

        mat = spec.add_material()
        mat.name = "terrain_mat"
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "terrain_tex"
        mat.texuniform = True
        mat.texrepeat = [1.5, 1.5]
        mat.reflectance = 0.08

        g = spec.worldbody.add_geom()
        g.name = "rough_terrain"
        g.type = mujoco.mjtGeom.mjGEOM_HFIELD
        g.hfieldname = "rough_hf"
        g.pos = [0.0, 0.0, h_min]
        g.material = "terrain_mat"
        g.contype = 1
        g.conaffinity = 2
        g.friction = [1.0, 0.005, 0.0001]
        h_min_offset = h_min
    else:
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
        floor.contype = 1
        floor.conaffinity = 2
        floor.friction = [1.0, 0.005, 0.0001]

    light = spec.worldbody.add_light()
    light.pos = [3.0, -3.0, 6.0]
    light.dir = [-0.3, 0.3, -1.0]
    light.castshadow = True

    kp_map = dict(zip(G1_23DOF_JOINT_NAMES, G1_23DOF_KPS))
    kd_map = dict(zip(G1_23DOF_JOINT_NAMES, G1_23DOF_KDS))
    eff_map = dict(zip(G1_23DOF_JOINT_NAMES, G1_23DOF_EFFORT_LIMITS))
    for act in spec.actuators:
        jname = act.target
        if jname in kp_map:
            kp, kd, eff = float(kp_map[jname]), float(kd_map[jname]), float(eff_map[jname])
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
    model.dof_damping[:6] = 0.0
    model.dof_armature[:6] = 0.0
    model.dof_frictionloss[:6] = 0.0
    return model, h_min_offset


def run_g1_23dof_sim2sim(
    mjcf_path: str,
    onnx_path: str,
    terrain_mode: str = "rough",
    rough_scale: float = 1.0,
    cmd_vx: float = 0.7,
    cmd_vy: float = 0.0,
    cmd_wz: float = 0.0,
    duration_s: float = 10.0,
    viewer: bool = False,
    pushes: list[tuple[float, float, list[float], str]] | None = None,
) -> dict:
    model, _ = build_g1_23dof_mujoco_model(mjcf_path, terrain_mode=terrain_mode, rough_scale=rough_scale)
    data = mujoco.MjData(model)

    qpos_idx = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in G1_23DOF_JOINT_NAMES]
    qvel_idx = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in G1_23DOF_JOINT_NAMES]
    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

    z0 = float(terrain_height_analytical_np(np.array(0.0), np.array(0.0), rough_scale=rough_scale)) if terrain_mode == "rough" else 0.0
    data.qpos[0:3] = [0.0, 0.0, z0 + 0.80]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for i, a in enumerate(qpos_idx):
        data.qpos[a] = float(G1_23DOF_DEFAULT_ANGLES[i])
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
    last_actions = np.zeros(23, dtype=np.float32)

    vx_hist, rel_z_hist, l_arm_hist, r_arm_hist = [], [], [], []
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
                (dof_pos - G1_23DOF_DEFAULT_ANGLES) * 1.0,
                dof_vel * 0.05,
                last_actions,
                sin_p,
                cos_p,
            ],
            axis=0,
        )[None, :]

        actions = np.clip(sess.run(None, {in_name: obs})[0][0], -100.0, 100.0).astype(np.float32)
        target_pos = last_actions * 0.25 + G1_23DOF_DEFAULT_ANGLES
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

        th = float(terrain_height_analytical_np(np.array(data.qpos[0]), np.array(data.qpos[1]), rough_scale=rough_scale)) if terrain_mode == "rough" else 0.0
        rel_z = float(data.qpos[2]) - th
        if rel_z < 0.45 or proj_grav[2] > -0.5:
            fell = True
        if not fell:
            survived_steps = step_i + 1
        vx_hist.append(float(base_lin_vel[0]))
        rel_z_hist.append(rel_z)
        l_arm_hist.append(float(dof_pos[13] - G1_23DOF_DEFAULT_ANGLES[13]))
        r_arm_hist.append(float(dof_pos[18] - G1_23DOF_DEFAULT_ANGLES[18]))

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

    arm_corr = float(np.corrcoef(l_arm_hist[50:], r_arm_hist[50:])[0, 1]) if len(l_arm_hist) > 60 else 0.0
    result = {
        "engine": f"mujoco-{mujoco.__version__}",
        "robot": "Unitree-G1-23DoF",
        "terrain_mode": terrain_mode,
        "cmd_vx_mps": cmd_vx,
        "cmd_wz_rads": cmd_wz,
        "duration_s": duration_s,
        "survived_steps": survived_steps,
        "total_steps": total_steps,
        "survived_full_episode": not fell,
        "steady_mean_vx_mps": round(float(np.mean(vx_hist[50:])), 4),
        "steady_mean_rel_base_z_m": round(float(np.mean(rel_z_hist[50:])), 4),
        "arm_swing_std_rad": round(float(0.5 * (np.std(l_arm_hist[50:]) + np.std(r_arm_hist[50:]))), 4),
        "arm_counter_phase_corr": round(arm_corr, 4),
        "final_distance_x_m": round(float(data.qpos[0]), 4),
    }
    print("=== MAC MUJOCO G1 23-DOF SIM2SIM RESULT ===")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mjcf", type=str, required=True)
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--terrain", type=str, default="rough", choices=["rough", "flat"])
    parser.add_argument("--rough_scale", type=float, default=1.0)
    parser.add_argument("--cmd_vx", type=float, default=0.7)
    parser.add_argument("--cmd_wz", type=float, default=0.0)
    parser.add_argument("--duration_s", type=float, default=10.0)
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()
    run_g1_23dof_sim2sim(
        args.mjcf,
        args.onnx,
        terrain_mode=args.terrain,
        rough_scale=args.rough_scale,
        cmd_vx=args.cmd_vx,
        cmd_wz=args.cmd_wz,
        duration_s=args.duration_s,
        viewer=args.viewer,
    )


if __name__ == "__main__":
    main()
