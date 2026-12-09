"""Cross-engine Sim2Sim verifier & interactive 3D viewer on macOS native MuJoCo 4.1.0."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
import time

import mujoco
import numpy as np
import onnxruntime as ort


JOINT_NAMES = [
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
]

DEFAULT_DOF_POS = np.array(
    [0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5],
    dtype=np.float32,
)

EFFORT_LIMITS = np.array(
    [23.7, 23.7, 35.55, 23.7, 23.7, 35.55, 23.7, 23.7, 35.55, 23.7, 23.7, 35.55],
    dtype=np.float32,
)


def inv_quat_np(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_rotate_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qw = q[0]
    qv = q[1:4]
    a = v * (2.0 * qw * qw - 1.0)
    b = np.cross(qv, v) * qw * 2.0
    c = qv * np.dot(qv, v) * 2.0
    return a + b + c


def build_go2_mujoco_model(kp: float = 20.0, kd: float = 0.5, armature: float = 0.10) -> mujoco.MjModel:
    """Load Genesis's exact Go2 URDF into MuJoCo 4.1 via MjSpec, aligning armature & implicit PD with Genesis."""
    gs_spec = importlib.util.find_spec("genesis")
    if gs_spec is None or not gs_spec.submodule_search_locations:
        raise RuntimeError("genesis package not found (needed only for Go2 URDF assets)")
    urdf_path = pathlib.Path(gs_spec.submodule_search_locations[0]) / "assets/urdf/go2/urdf/go2.urdf"
    spec = mujoco.MjSpec.from_file(str(urdf_path))
    spec.option.timestep = 0.005  # 200 Hz physics (4 substeps per 50 Hz RL step)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    # Add checkered floor and light to worldbody
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [50.0, 50.0, 0.1]
    floor.rgba = [0.85, 0.87, 0.90, 1.0]
    floor.friction = [1.0, 0.005, 0.0001]

    light = spec.worldbody.add_light()
    light.pos = [0.0, 0.0, 4.0]
    light.dir = [0.0, 0.0, -1.0]

    # Attach freejoint to root body (first child body of worldbody)
    root_body = spec.worldbody.first_body()
    if root_body is None:
        raise RuntimeError("No root body found in Go2 URDF")
    fj = root_body.add_freejoint()
    fj.name = "root_freejoint"

    # Match Genesis default URDF joint armature (0.10 kg*m^2) for exact Sim2Sim inertia alignment
    for j in spec.joints:
        if j.name in JOINT_NAMES:
            j.armature = armature

    # Add 12 implicit PD position actuators matching Genesis control_dofs_position(kp=20, kv=0.5)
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


def run_sim2sim(
    onnx_path: str,
    cmd_vx: float = 0.8,
    cmd_vy: float = 0.0,
    cmd_wz: float = 0.0,
    duration_s: float = 6.0,
    viewer: bool = False,
    kp: float = 20.0,
    kd: float = 0.5,
    action_scale: float = 0.25,
    armature: float = 0.10,
    simulate_action_latency: bool = True,
) -> dict:
    model = build_go2_mujoco_model(kp=kp, kd=kd, armature=armature)
    data = mujoco.MjData(model)

    # Map joint qpos / qvel addresses cleanly by joint name
    qpos_idx = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_NAMES]
    qvel_idx = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_NAMES]

    # Initialize Go2 standing pose
    data.qpos[0:3] = [0.0, 0.0, 0.42]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for i, addr in enumerate(qpos_idx):
        data.qpos[addr] = float(DEFAULT_DOF_POS[i])
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    control_dt = 0.02
    n_substeps = int(round(control_dt / model.opt.timestep))
    total_steps = int(round(duration_s / control_dt))
    commands = np.array([cmd_vx, cmd_vy, cmd_wz], dtype=np.float32)
    cmd_scale = np.array([2.0, 2.0, 0.25], dtype=np.float32)

    last_actions = np.zeros(12, dtype=np.float32)
    vx_hist = []
    z_hist = []
    fell = False
    survived_steps = 0

    def step_once(step_i: int) -> None:
        nonlocal last_actions, fell, survived_steps
        base_quat = data.qpos[3:7].copy()
        inv_q = inv_quat_np(base_quat)
        # In MuJoCo freejoint, qvel[0:3] is world linear vel, qvel[3:6] is local (body-frame) angular vel!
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
        exec_actions = last_actions if simulate_action_latency else actions
        target_pos = exec_actions * action_scale + DEFAULT_DOF_POS
        last_actions = actions

        data.ctrl[:] = target_pos
        for _ in range(n_substeps):
            mujoco.mj_step(model, data)

        z = float(data.qpos[2])
        if z < 0.18 or proj_grav[2] > -0.5:
            fell = True
        if not fell:
            survived_steps = step_i + 1
        vx_hist.append(float(base_lin_vel[0]))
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
    dist_x = float(data.qpos[0])
    result = {
        "engine": f"mujoco-{mujoco.__version__}",
        "cmd_vx_mps": cmd_vx,
        "duration_s": duration_s,
        "survived_steps": survived_steps,
        "total_steps": total_steps,
        "survived_full_episode": not fell,
        "steady_mean_vx_mps": round(steady_vx, 4),
        "steady_mean_base_z_m": round(steady_z, 4),
        "final_distance_x_m": round(dist_x, 4),
        "final_base_z_m": round(float(data.qpos[2]), 4),
    }
    print("=== MAC MUJOCO SIM2SIM RESULT ===")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--cmd_vx", type=float, default=0.8)
    parser.add_argument("--duration_s", type=float, default=6.0)
    parser.add_argument("--viewer", action="store_true", help="Launch interactive 3D MuJoCo viewer on macOS")
    args = parser.parse_args()
    run_sim2sim(args.onnx, cmd_vx=args.cmd_vx, duration_s=args.duration_s, viewer=args.viewer)


if __name__ == "__main__":
    main()
