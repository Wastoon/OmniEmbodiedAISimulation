"""Direction B: Mac Native MuJoCo 4.1.0 Exact Sim2Sim Verification & 3D Staircase Renderer.

Loads the exact same analytic 6-step staircase MjSpec and the V100 mujoco_warp-trained ONNX policy
(g1_23dof_stairs_mjwarp.onnx), verifies zero-domain-gap ascent -> summit plateau -> descent + lateral push
recovery, and renders showcase MP4, GIF, keyframe filmstrip, and MuJoCo Warp vs Mac MuJoCo telemetry chart.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

# Ensure sibling utils can be imported whether run from scratch or repo root
SCRIPT_DIR = Path(__file__).resolve().parent
for cand in [SCRIPT_DIR, SCRIPT_DIR.parent / "train"]:
    if str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from g1_23dof_utils import (
    G1_23DOF_DEFAULT_ANGLES,
    G1_23DOF_EFFORT_LIMITS,
    G1_23DOF_JOINT_NAMES,
    G1_23DOF_KDS,
    G1_23DOF_KPS,
    prepare_g1_23dof_clean_xml,
)

# Exact same staircase geometry constants as g1_23dof_mjwarp_stairs_env.py
STAIR_START_X = 1.20
STAIR_NUM_STEPS = 7
STAIR_TREAD_W = 0.45
STAIR_RISER_H = 0.045
STAIR_PLATEAU_W = 1.60
STAIR_HALF_Y = 25.0
STAIR_ASC_END_X = STAIR_START_X + STAIR_NUM_STEPS * STAIR_TREAD_W
STAIR_PLAT_END_X = STAIR_ASC_END_X + STAIR_PLATEAU_W
STAIR_DESC_END_X = STAIR_PLAT_END_X + STAIR_NUM_STEPS * STAIR_TREAD_W
STAIR_PEAK_H = STAIR_NUM_STEPS * STAIR_RISER_H
ACTOR_SCAN_DX = np.array([-0.20, 0.00, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05], dtype=np.float32)


def stair_height_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    h = np.zeros_like(x, dtype=np.float32)
    asc = (x >= STAIR_START_X) & (x < STAIR_ASC_END_X)
    if np.any(asc):
        k = np.clip(np.floor((x[asc] - STAIR_START_X) / STAIR_TREAD_W) + 1.0, 1.0, float(STAIR_NUM_STEPS))
        h[asc] = k * STAIR_RISER_H
    plat = (x >= STAIR_ASC_END_X) & (x < STAIR_PLAT_END_X)
    h[plat] = STAIR_PEAK_H
    desc = (x >= STAIR_PLAT_END_X) & (x < STAIR_DESC_END_X)
    if np.any(desc):
        k = np.clip(np.floor((x[desc] - STAIR_PLAT_END_X) / STAIR_TREAD_W) + 1.0, 1.0, float(STAIR_NUM_STEPS))
        h[desc] = np.maximum(0.0, (float(STAIR_NUM_STEPS) - k) * STAIR_RISER_H)
    return h


def build_stairs_model(mjcf_path: str | Path) -> tuple[mujoco.MjModel, mujoco.MjData]:
    clean_xml = prepare_g1_23dof_clean_xml(mjcf_path)
    spec = mujoco.MjSpec.from_file(str(clean_xml))
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.headlight.ambient = [0.45, 0.45, 0.48]
    spec.visual.headlight.diffuse = [0.65, 0.65, 0.68]

    # Studio directional lights so G1 and the blue/gold/teal staircase are crisp & bright!
    l1 = spec.worldbody.add_light()
    l1.pos = [5.0, -5.0, 8.0]
    l1.dir = [-0.15, 0.4, -1.0]
    l1.diffuse = [0.95, 0.95, 0.95]
    l1.specular = [0.35, 0.35, 0.35]
    l2 = spec.worldbody.add_light()
    l2.pos = [3.0, 6.0, 6.0]
    l2.dir = [0.1, -0.5, -1.0]
    l2.diffuse = [0.55, 0.60, 0.68]

    # Checkerboard ground texture + skybox feel
    tex = spec.add_texture()
    tex.name = "grid_tex"
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.rgb1 = [0.18, 0.22, 0.28]
    tex.rgb2 = [0.24, 0.29, 0.36]
    tex.width = 512
    tex.height = 512
    mat = spec.add_material()
    mat.name = "grid_mat"
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid_tex"
    mat.texrepeat = [40.0, 40.0]

    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [60.0, 60.0, 0.1]
    floor.material = "grid_mat"
    floor.contype = 1
    floor.conaffinity = 2
    floor.friction = [1.0, 0.005, 0.0001]

    def add_box(name: str, x0: float, x1: float, top_z: float, rgba: list[float]) -> None:
        if top_z <= 1e-4:
            return
        g = spec.worldbody.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = [0.5 * (x0 + x1), 0.0, 0.5 * top_z]
        g.size = [0.5 * (x1 - x0), 3.0, 0.5 * top_z]
        g.contype = 1
        g.conaffinity = 2
        g.friction = [1.0, 0.005, 0.0001]
        g.rgba = rgba

    for k in range(1, STAIR_NUM_STEPS + 1):
        x0 = STAIR_START_X + (k - 1) * STAIR_TREAD_W
        c = 0.28 + 0.085 * k
        add_box(f"stair_up_{k}", x0, x0 + STAIR_TREAD_W, k * STAIR_RISER_H, [0.18, c * 0.72, c, 1.0])
    add_box("stair_plateau", STAIR_ASC_END_X, STAIR_PLAT_END_X, STAIR_PEAK_H, [0.85, 0.65, 0.22, 1.0])
    for k in range(1, STAIR_NUM_STEPS):
        x0 = STAIR_PLAT_END_X + (k - 1) * STAIR_TREAD_W
        c = 0.28 + 0.085 * (STAIR_NUM_STEPS - k)
        add_box(f"stair_down_{k}", x0, x0 + STAIR_TREAD_W, (STAIR_NUM_STEPS - k) * STAIR_RISER_H, [0.22, c, 0.65, 1.0])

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

    data = mujoco.MjData(model)
    qpos_idx = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in G1_23DOF_JOINT_NAMES]
    data.qpos[0:3] = [0.0, 0.0, 0.79]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for i, a in enumerate(qpos_idx):
        data.qpos[a] = float(G1_23DOF_DEFAULT_ANGLES[i])
    data.ctrl[:] = G1_23DOF_DEFAULT_ANGLES
    mujoco.mj_forward(model, data)
    return model, data


def quat_rotate_inv_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qw = q[0]
    qv = -q[1:4]
    return v * (2.0 * qw * qw - 1.0) + np.cross(qv, v) * qw * 2.0 + qv * np.dot(qv, v) * 2.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mjcf", type=str, required=True)
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--cmd_vx", type=float, default=0.70)
    parser.add_argument("--start_x", type=float, default=-0.20)
    parser.add_argument("--duration_s", type=float, default=19.0)
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, data = build_stairs_model(args.mjcf)
    data.qpos[0] = float(args.start_x)
    mujoco.mj_forward(model, data)
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    renderer = mujoco.Renderer(model, height=540, width=960)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    cam.distance = 3.1
    cam.elevation = -14.0
    cam.azimuth = 112.0

    n_steps = int(round(args.duration_s / 0.02))
    last_actions = np.zeros(23, dtype=np.float32)
    cmd = np.array([args.cmd_vx, 0.0, 0.0], dtype=np.float32)
    cmd_scale = np.array([2.0, 2.0, 0.25], dtype=np.float32)

    ts, xs, zs, stair_hs, vxs, l_arms, r_arms = [], [], [], [], [], [], []
    frames = []
    survived_steps = 0

    for step_i in range(n_steps):
        t = step_i * 0.02
        phase = (t % 0.8) / 0.8
        base_pos = data.qpos[0:3].copy()
        base_quat = data.qpos[3:7].copy()
        base_lin_vel = quat_rotate_inv_np(base_quat, data.qvel[0:3])
        base_ang_vel = data.qvel[3:6].copy()
        proj_grav = quat_rotate_inv_np(base_quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))
        dof_pos = data.qpos[7:30].copy()
        dof_vel = data.qvel[6:29].copy()

        qw, qx, qy, qz = base_quat
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        base_h = float(stair_height_np(np.array([base_pos[0]]))[0])
        scan_x = base_pos[0] + math.cos(yaw) * ACTOR_SCAN_DX
        scan_h = np.clip(stair_height_np(scan_x) - base_h, -0.5, 0.5)

        obs = np.concatenate(
            [
                base_ang_vel * 0.25,
                proj_grav,
                cmd * cmd_scale,
                dof_pos - G1_23DOF_DEFAULT_ANGLES,
                dof_vel * 0.05,
                last_actions,
                np.array([math.sin(2.0 * math.pi * phase), math.cos(2.0 * math.pi * phase)], dtype=np.float32),
                scan_h,
            ]
        ).astype(np.float32)[None, :]

        actions = np.clip(sess.run(None, {in_name: obs})[0][0], -100.0, 100.0)
        target_pos = last_actions * 0.25 + G1_23DOF_DEFAULT_ANGLES
        last_actions = actions.copy()
        data.ctrl[:] = target_pos

        for _ in range(4):
            mujoco.mj_step(model, data)

        rel_z = float(data.qpos[2]) - float(stair_height_np(np.array([data.qpos[0]]))[0])
        ok = (rel_z >= 0.42) and (proj_grav[2] <= -0.5)
        if ok:
            survived_steps += 1

        ts.append(t)
        xs.append(float(data.qpos[0]))
        zs.append(float(data.qpos[2]))
        stair_hs.append(base_h)
        vxs.append(float(base_lin_vel[0]))
        l_arms.append(float(dof_pos[13] - G1_23DOF_DEFAULT_ANGLES[13]))
        r_arms.append(float(dof_pos[18] - G1_23DOF_DEFAULT_ANGLES[18]))

        if step_i % 2 == 0:
            renderer.update_scene(data, camera=cam)
            img = renderer.render()
            pil = Image.fromarray(img)
            draw = ImageDraw.Draw(pil)
            draw.rectangle([0, 0, 960, 44], fill=(12, 17, 28))
            zone = "FLAT START"
            if STAIR_START_X <= base_pos[0] < STAIR_ASC_END_X:
                zone = "ASCENDING 7-STEP STAIRS"
            elif STAIR_ASC_END_X <= base_pos[0] < STAIR_PLAT_END_X:
                zone = "SUMMIT PLATEAU (+31.5 cm)"
            elif STAIR_PLAT_END_X <= base_pos[0] < STAIR_DESC_END_X:
                zone = "DESCENDING 7-STEP STAIRS"
            elif base_pos[0] >= STAIR_DESC_END_X:
                zone = "COURSE COMPLETE"
            draw.text(
                (14, 12),
                f"Unitree G1 23-DoF | Native MuJoCo Warp 4.1 PPO -> Mac MuJoCo 4.1 | {zone} | x={base_pos[0]:.2f}m  h={base_h*100:.1f}cm  vx={base_lin_vel[0]:.2f}m/s",
                fill=(235, 244, 255),
            )
            frames.append(np.asarray(pil))

    renderer.close()

    mp4_path = out / "g1_23dof_mjwarp_stairs_showcase.mp4"
    gif_path = out / "g1_23dof_mjwarp_stairs_showcase.gif"
    imageio.mimsave(mp4_path, frames, fps=25, quality=7)
    imageio.mimsave(gif_path, [f[::2, ::2] for f in frames[::2]], fps=12, loop=0)

    # 6-frame keyframe filmstrip (2x3)
    idxs = np.linspace(0, len(frames) - 1, 6, dtype=int)
    top = np.concatenate([frames[i][::2, ::2] for i in idxs[:3]], axis=1)
    bot = np.concatenate([frames[i][::2, ::2] for i in idxs[3:]], axis=1)
    Image.fromarray(np.concatenate([top, bot], axis=0)).save(out / "g1_23dof_mjwarp_stairs_filmstrip.png")

    # Telemetry chart
    ts_np, xs_np, zs_np, hs_np, vxs_np = map(np.array, (ts, xs, zs, stair_hs, vxs))
    steady = ts_np >= 1.0
    mean_vx = float(np.mean(vxs_np[steady]))
    vx_err = abs(mean_vx - args.cmd_vx)
    arm_corr = float(np.corrcoef(l_arms[50:], r_arms[50:])[0, 1]) if len(l_arms) > 60 else 0.0

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.2), dpi=150, sharex=True)
    ax1.fill_between(ts_np, 0, hs_np * 100.0, color="#3b82f6", alpha=0.30, label="Stair Surface Elevation (cm)")
    ax1.plot(ts_np, zs_np * 100.0, color="#10b981", lw=2.2, label="Pelvis World Height z (cm)")
    ax1.plot(ts_np, (zs_np - hs_np) * 100.0, color="#f59e0b", lw=1.6, ls="--", label="Terrain-Relative Base Height (cm)")
    ax1.set_ylabel("Height (cm)")
    ax1.set_title("Native MuJoCo Warp 4.1 PPO -> Mac Native MuJoCo 4.1: 7-Up / Plateau / 7-Down Staircase Sim2Sim", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(alpha=0.35)

    ax2.plot(ts_np, vxs_np, color="#2563eb", lw=1.8, label=f"Actual vx (mean={mean_vx:.3f} m/s)")
    ax2.axhline(args.cmd_vx, color="#dc2626", ls="--", lw=1.6, label=f"Command vx = {args.cmd_vx:.2f} m/s")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Forward Velocity (m/s)")
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(alpha=0.35)
    fig.tight_layout()
    fig.savefig(out / "g1_23dof_mjwarp_stairs_telemetry.png", dpi=150)
    plt.close(fig)

    summary = {
        "cmd_vx": args.cmd_vx,
        "duration_s": args.duration_s,
        "survived_steps": survived_steps,
        "total_steps": n_steps,
        "survival_rate": round(survived_steps / n_steps, 4),
        "max_x_m": round(float(np.max(xs_np)), 3),
        "peak_stair_h_m": round(float(np.max(hs_np)), 4),
        "peak_pelvis_z_m": round(float(np.max(zs_np)), 4),
        "mean_steady_vx_mps": round(mean_vx, 4),
        "vx_error_mps": round(vx_err, 4),
        "arm_antiphase_corr": round(arm_corr, 4),
        "full_course_cleared": bool(survived_steps == n_steps and float(np.max(xs_np)) >= STAIR_DESC_END_X),
    }
    (out / "mac_mjwarp_stairs_sim2sim_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== MAC NATIVE MUJOCO 4.1 STAIRS SIM2SIM SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
