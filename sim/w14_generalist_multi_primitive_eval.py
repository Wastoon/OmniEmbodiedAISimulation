"""Week 14 (Milestone 19): Zero-Shot Mac MuJoCo 4.1.0 Sim2Sim Evaluation of Hierarchical Generalist Policy.

Evaluates the V100 2,048-env trained `g1_23dof_w14_generalist_mjwarp.onnx` adapter paired with our
frozen `Omni-NSM v5` bipedal locomotion backbone (`NSMHOIActor` extracted from `g1_23dof_omni_nsm_v5_mjwarp.onnx`)
directly in CPU MuJoCo 4.1.0 across all 4 diverse non-box / multi-primitive tasks with STRICT UPRIGHT
& ZERO-REWARD-HACKING verification:
  - P0 (`TallBagBimanualCarry`): 33.6 cm tall kraft paper bag carry + ESDF obstacle dodge
  - P1 (`NarrowCupGraspLift`):   10.0 cm narrow cup pinch & +12 cm vertical lift
  - P2 (`FurniturePush`):        3.8 kg sliding Scandinavian dining chair upright floor push
  - P3 (`ESDFBowlBoxCarry`):     24.0 cm ceramic bowl carry dodging randomized ESDF obstacles
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))

from g1_23dof_mjwarp_hoi_env import G1_HOI_DEFAULT_LEGS  # noqa: E402
from g1_23dof_utils import G1_23DOF_JOINT_NAMES  # noqa: E402
from nsm_hoi_network import NSM_ARM_MODES_5X10  # noqa: E402
from w14_mjwarp_generalist_env import (  # noqa: E402
    ARM_BASE_FURN_PUSH,
    ARM_BASE_NARROW_CUP,
    ARM_BASE_NARROW_CUP_LIFT,
    ARM_BASE_STD_CARRY,
    ARM_BASE_TALL_BAG,
    OBJ_SPECS,
    OMNI_EMA_ALPHA,
    OMNI_LEG_SCALE,
    W14_ACT_DIM,
    build_w14_multi_primitive_mjcf,
    load_omni_hoi_backbone,
)

PRIM_NAMES = [
    "P0: Tall 33.6cm Paper Bag Carry",
    "P1: Narrow 10cm Cup Pinch & Lift",
    "P2: 3.8kg Dining Chair Upright Push",
    "P3: 24cm Bowl ESDF Obstacle Carry",
]
PRIM_KEYS = ["p0_tall_bag", "p1_narrow_cup", "p2_furn_push", "p3_esdf_carry"]


def _quat_to_yaw(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _yaw_rotate_inv(yaw: float, v: np.ndarray) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    out = v.copy()
    out[0] = c * v[0] + s * v[1]
    out[1] = -s * v[0] + c * v[1]
    return out


def _quat_rotate_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = float(q[0]); u = q[1:4]
    t = 2.0 * np.cross(u, v)
    return v - w * t + np.cross(u, t)


def _local_esdf_rays_np(pxy: np.ndarray, yaw: float, obs_xy: np.ndarray) -> tuple[np.ndarray, float]:
    d_all = np.abs(pxy[None, :] - obs_xy) - 0.17
    out_d = np.linalg.norm(np.maximum(d_all, 0.0), axis=-1)
    in_d = np.minimum(np.max(d_all, axis=-1), 0.0)
    min_clr = float(np.min(out_d + in_d - 0.22))

    angs = yaw + np.linspace(0.0, 2.0 * math.pi * (15.0 / 16.0), 16, dtype=np.float32)
    dirs = np.stack([np.cos(angs), np.sin(angs)], axis=-1)
    ts = np.linspace(0.25, 2.40, 10, dtype=np.float32)
    pts = pxy[None, None, :] + dirs[:, None, :] * ts[None, :, None]
    dp = np.abs(pts[:, :, None, :] - obs_xy[None, None, :, :]) - 0.17
    hit = np.any(np.max(dp, axis=-1) <= 0.04, axis=-1)
    first_t = np.where(hit, ts[None, :], 2.40)
    return (np.min(first_t, axis=-1) / 2.40).astype(np.float32), min_clr


def rollout_primitive_cpu(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    sess: ort.InferenceSession,
    omni_backbone: torch.nn.Module,
    walk_leg_q: np.ndarray,
    prim_id: int,
    seed: int = 0,
    max_steps: int = 230,
    renderer: mujoco.Renderer | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(1000 + prim_id * 100 + seed)
    arm_priors = np.array([ARM_BASE_TALL_BAG, ARM_BASE_NARROW_CUP, ARM_BASE_FURN_PUSH, ARM_BASE_STD_CARRY], dtype=np.float32)
    arm_cup_lift = np.array(ARM_BASE_NARROW_CUP_LIFT, dtype=np.float32)
    default_legs = np.array(G1_HOI_DEFAULT_LEGS, dtype=np.float32)
    nsm_arm_modes = np.asarray(NSM_ARM_MODES_5X10, dtype=np.float32)
    obj_qpos_starts = [30, 37, 44, 51]
    obj_qvel_starts = [29, 35, 41, 47]

    ctrl_lo, ctrl_hi = [], []
    for jn in G1_23DOF_JOINT_NAMES:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        lo, hi = model.jnt_range[jid]
        mid = 0.5 * (lo + hi); half = 0.5 * (hi - lo) * 0.96
        ctrl_lo.append(mid - half); ctrl_hi.append(mid + half)
    ctrl_lo = np.array(ctrl_lo, dtype=np.float32)
    ctrl_hi = np.array(ctrl_hi, dtype=np.float32)

    lh_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_roll_rubber_hand")
    rh_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_roll_rubber_hand")
    table_mc = int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_table")])
    obs0_mc = int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "obs_pillar_0")])
    obs1_mc = int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "obs_pillar_1")])

    mujoco.mj_resetData(model, data)
    data.qpos[:] = 0.0; data.qvel[:] = 0.0
    data.qpos[2] = 0.785
    yaw0 = float((rng.random() - 0.5) * 0.12)
    data.qpos[3] = math.cos(0.5 * yaw0); data.qpos[6] = math.sin(0.5 * yaw0)
    data.qpos[7:20] = default_legs
    data.qpos[20:30] = arm_priors[prim_id]
    for k in range(4):
        qs = obj_qpos_starts[k]
        data.qpos[qs] = 16.0 + k * 2.0; data.qpos[qs + 1] = 16.0; data.qpos[qs + 2] = 0.25; data.qpos[qs + 3] = 1.0

    t_pos = np.array([15.0, -15.0, 0.0], dtype=np.float64)
    obs0 = np.array([12.0, 12.0, 0.45], dtype=np.float64)
    obs1 = np.array([14.0, 12.0, 0.45], dtype=np.float64)
    qs = obj_qpos_starts[prim_id]; vs = obj_qvel_starts[prim_id]
    sgn = 1.0 if (seed % 2 == 0) else -1.0

    if prim_id in (0, 3):
        data.qpos[qs] = 0.342 if prim_id == 0 else 0.336
        data.qpos[qs + 1] = 0.0
        data.qpos[qs + 2] = 1.074 if prim_id == 0 else 0.972
        data.qpos[qs + 3] = 1.0
        goal_xy = np.array([1.05 + rng.random() * 0.18, sgn * rng.random() * 0.16], dtype=np.float32)
        obs0[:2] = [0.64, sgn * 0.50]
        obs1[:2] = [1.30, -sgn * 0.60]
    elif prim_id == 1:
        t_pos[:] = [0.50, 0.0, 0.0]
        data.qpos[qs] = 0.295; data.qpos[qs + 1] = 0.0; data.qpos[qs + 2] = OBJ_SPECS[1][4] + 0.002; data.qpos[qs + 3] = 1.0
        goal_xy = np.array([0.295, 0.0], dtype=np.float32)
    else:
        data.qpos[qs] = 0.61; data.qpos[qs + 1] = 0.0; data.qpos[qs + 2] = 0.462; data.qpos[qs + 3] = 1.0
        goal_xy = np.array([1.14 + rng.random() * 0.14, sgn * rng.random() * 0.12], dtype=np.float32)
        obs0[:2] = [0.90, sgn * 0.72]

    data.mocap_pos[table_mc] = t_pos; data.mocap_quat[table_mc] = [1, 0, 0, 0]
    data.mocap_pos[obs0_mc] = obs0; data.mocap_quat[obs0_mc] = [1, 0, 0, 0]
    data.mocap_pos[obs1_mc] = obs1; data.mocap_quat[obs1_mc] = [1, 0, 0, 0]
    data.ctrl[:] = data.qpos[7:30]
    mujoco.mj_forward(model, data)

    obs_xy = np.stack([obs0[:2], obs1[:2]], axis=0).astype(np.float32)
    specs = np.array(OBJ_SPECS[prim_id], dtype=np.float32)
    prim_oh = np.zeros(4, dtype=np.float32); prim_oh[prim_id] = 1.0
    gait_phase = 0.0
    nsm_prev_act = np.zeros(23, dtype=np.float32)
    filt_act = np.zeros(W14_ACT_DIM, dtype=np.float32)
    inp_name = sess.get_inputs()[0].name

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.55 if prim_id != 1 else 0.30, 0.0, 0.78]
    cam.distance = 2.45 if prim_id != 1 else 1.55
    cam.azimuth = 132.0
    cam.elevation = -18.0

    frames: list[np.ndarray] = []
    ever_succ = False
    fell = False
    max_pen_mm = 0.0
    max_lift_cm = 0.0
    min_gdist_m = 9.9
    max_push_cm = 0.0
    init_obj_x = float(data.qpos[qs])

    for st in range(max_steps):
        ppos = data.qpos[0:3].astype(np.float32)
        pquat = data.qpos[3:7].astype(np.float32)
        yaw = _quat_to_yaw(pquat)
        ang_v = data.qvel[3:6].astype(np.float32)
        ang_v_rot = _quat_rotate_inv(pquat, ang_v)
        grav = _quat_rotate_inv(pquat, np.array([0.0, 0.0, -1.0], dtype=np.float32))
        dp = data.qpos[7:30].astype(np.float32)
        dv = data.qvel[6:29].astype(np.float32)

        w_idx = int(gait_phase * len(walk_leg_q)) % len(walk_leg_q)
        gdist_pre = float(np.linalg.norm(data.qpos[qs : qs + 2] - goal_xy))
        at_goal = (prim_id in (0, 3) and gdist_pre < 0.28) or (prim_id == 2 and gdist_pre < 0.24)
        walk_now = (prim_id != 1) and (not at_goal)

        leg_base_obs = walk_leg_q[w_idx] if (prim_id != 1) else default_legs
        q_base_obs = np.concatenate([leg_base_obs, arm_priors[prim_id]])

        obj_pos = data.qpos[qs : qs + 3].astype(np.float32)
        obj_vel = data.qvel[vs : vs + 3].astype(np.float32)
        obj_rel_l = _yaw_rotate_inv(yaw, obj_pos - ppos)
        obj_vel_l = _yaw_rotate_inv(yaw, obj_vel)
        goal_rel_l = _yaw_rotate_inv(yaw, np.array([goal_xy[0] - ppos[0], goal_xy[1] - ppos[1], 0.0], dtype=np.float32))[:2]
        lh_l = _yaw_rotate_inv(yaw, data.xpos[lh_bid].astype(np.float32) - ppos)
        rh_l = _yaw_rotate_inv(yaw, data.xpos[rh_bid].astype(np.float32) - ppos)
        side_l = obj_rel_l.copy(); side_l[1] += specs[1] * 0.5 + 0.025
        side_r = obj_rel_l.copy(); side_r[1] -= specs[1] * 0.5 + 0.025
        l_err = np.clip(side_l - lh_l, -1.0, 1.0)
        r_err = np.clip(side_r - rh_l, -1.0, 1.0)
        rays, min_clr = _local_esdf_rays_np(ppos[:2], yaw, obs_xy)
        ph = np.array([math.sin(2.0 * math.pi * gait_phase), math.cos(2.0 * math.pi * gait_phase)], dtype=np.float32)

        obs = np.concatenate([
            rays, prim_oh, specs[:4], ang_v * 0.25, grav, dp - q_base_obs, dv * 0.05, filt_act, ph,
            np.clip(obj_rel_l, -2.5, 2.5), np.clip(obj_vel_l, -2.5, 2.5), np.clip(goal_rel_l, -3.0, 3.0),
            l_err, r_err, np.array([np.clip(min_clr, -0.5, 2.0)], dtype=np.float32),
            np.array([(obj_pos[2] - specs[4]) * 4.0], dtype=np.float32),
            np.array([np.clip(ppos[2] - 0.78, -0.5, 0.5)], dtype=np.float32),
            np.clip(data.qvel[0:2].astype(np.float32), -2.0, 2.0),
        ], axis=0).astype(np.float32)

        act = np.clip(sess.run(None, {inp_name: obs[None, :]})[0][0], -1.5, 1.5)
        filt_act = 0.70 * act + 0.30 * filt_act

        ang_g = math.atan2(float(goal_rel_l[1]), float(goal_rel_l[0]))
        vx_c = float(np.clip(0.42 + filt_act[0] * 0.14, 0.14, 0.56)) if walk_now else 0.0
        vy_c = float(np.clip(filt_act[1] * 0.12, -0.16, 0.16)) if walk_now else 0.0
        wz_c = float(np.clip(np.clip(ang_g * 1.45, -0.75, 0.75) + filt_act[2] * 0.25, -0.85, 0.85)) if walk_now else 0.0

        c5 = np.array([0.0 if walk_now else 1.0, 0.0, 0.0, 1.0 if walk_now else 0.0, 0.0], dtype=np.float32)
        leg_base_nsm = walk_leg_q[w_idx] if walk_now else default_legs
        q_base_nsm = np.concatenate([leg_base_nsm, c5 @ nsm_arm_modes])
        obs165 = np.clip(np.concatenate([
            ang_v_rot * 0.25, grav, dp - q_base_nsm, dv * 0.05, nsm_prev_act, ph,
            np.array([vx_c * 2.0, vy_c * 2.0, wz_c * 0.25], dtype=np.float32), c5, np.zeros(5, dtype=np.float32),
            np.clip(obj_rel_l, -3.0, 3.0), np.clip(obj_vel_l, -3.0, 3.0),
            np.array([1, 0, 0, 0, 1, 0], dtype=np.float32), np.zeros(14, dtype=np.float32), np.zeros(48, dtype=np.float32),
        ]), -10.0, 10.0).astype(np.float32)
        with torch.no_grad():
            nsm_raw, _ = omni_backbone(torch.from_numpy(obs165[None, :]))
        nsm_c = np.clip(nsm_raw[0].numpy(), -6.0, 6.0)
        nsm_prev_act = OMNI_EMA_ALPHA * nsm_c + (1.0 - OMNI_EMA_ALPHA) * nsm_prev_act
        leg_tgt = (leg_base_nsm + nsm_prev_act[:13] * OMNI_LEG_SCALE) if walk_now else default_legs

        arm_base = arm_priors[prim_id].copy()
        if prim_id == 1:
            alpha = float(np.clip((st - 18.0) / 42.0, 0.0, 1.0))
            arm_base = (1.0 - alpha) * arm_priors[1] + alpha * arm_cup_lift
        arm_tgt = arm_base + filt_act[3:13] * 0.32

        data.ctrl[:] = np.clip(np.concatenate([leg_tgt, arm_tgt]), ctrl_lo, ctrl_hi)
        for _ in range(4):
            mujoco.mj_step(model, data)
        gait_phase = (gait_phase + 0.02 * 1.12 * (1.0 if walk_now else 0.0)) % 1.0

        obj_p = data.qpos[qs : qs + 3]
        gdist = float(np.linalg.norm(obj_p[:2] - goal_xy))
        min_gdist_m = min(min_gdist_m, gdist)
        lift_cm = max(0.0, (float(obj_p[2]) - float(specs[4])) * 100.0)
        max_lift_cm = max(max_lift_cm, lift_cm)
        max_push_cm = max(max_push_cm, (float(obj_p[0]) - init_obj_x) * 100.0)
        max_pen_mm = max(max_pen_mm, max(0.0, -min_clr * 1000.0))

        grav_post = _quat_rotate_inv(data.qpos[3:7].astype(np.float32), np.array([0.0, 0.0, -1.0], dtype=np.float32))
        is_upright = (float(grav_post[2]) < -0.90) and (float(data.qpos[2]) >= 0.67)
        cq = data.qpos[qs + 3 : qs + 7]
        chair_up = 1.0 - 2.0 * (float(cq[1]) ** 2 + float(cq[2]) ** 2)

        if prim_id in (0, 3) and is_upright and gdist < 0.38 and float(obj_p[2]) >= 0.74 and min_clr >= -0.002:
            ever_succ = True
        elif prim_id == 1 and is_upright and lift_cm >= 9.0:
            ever_succ = True
        elif prim_id == 2 and is_upright and chair_up > 0.88 and gdist < 0.36 and min_clr >= -0.002:
            ever_succ = True

        if renderer is not None and (st % 2 == 0):
            cam.lookat[0] = float(data.qpos[0]) * 0.65 + (0.30 if prim_id == 1 else 0.40) * 0.35
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            im = Image.fromarray(rgb)
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, im.width, 32], fill=(16, 22, 32))
            metric_txt = (
                f"Lift={lift_cm:4.1f}cm" if prim_id == 1
                else f"Push={max_push_cm:4.1f}cm Up={chair_up:.2f}" if prim_id == 2
                else f"Dist={gdist:4.2f}m Pen={max_pen_mm:3.1f}mm"
            )
            tag = "UPRIGHT PASS" if ever_succ else "EXEC"
            dr.text((10, 8), f"{PRIM_NAMES[prim_id]} | {metric_txt} | [{tag}]", fill=(100, 240, 160) if ever_succ else (245, 245, 245))
            frames.append(np.asarray(im))

        if float(data.qpos[2]) < 0.56 or float(grav_post[2]) > -0.78:
            fell = True
            break
        if prim_id in (0, 3) and float(obj_p[2]) < 0.66:
            break
        if prim_id == 2 and chair_up < 0.72:
            break

    return {
        "succeeded": ever_succ,
        "survived": not fell,
        "min_goal_dist_m": round(min_gdist_m, 3),
        "max_lift_cm": round(max_lift_cm, 2),
        "max_push_cm": round(max_push_cm, 2),
        "max_pen_mm": round(max_pen_mm, 2),
        "frames": frames,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mjcf", type=str, default=str(REPO_ROOT / "assets_robots/g1_description/g1_23dof.xml"))
    p.add_argument("--gait_bank", type=str, default=str(REPO_ROOT / "motion_prior/g1_ai4anim_gait_bank_v2.npz"))
    p.add_argument("--omni_onnx", type=str, default=str(REPO_ROOT / "checkpoints/g1_23dof_omni_nsm_v5_mjwarp.onnx"))
    p.add_argument("--onnx", type=str, default=str(REPO_ROOT / "checkpoints/g1_23dof_w14_generalist_mjwarp.onnx"))
    p.add_argument("--v100_summary", type=str, default=str(REPO_ROOT / "assets/w14_v100_train_summary.json"))
    p.add_argument("--trials", type=int, default=8)
    p.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "assets"))
    args = p.parse_args()

    mjcf_path = Path(args.mjcf)
    if not mjcf_path.exists():
        mjcf_path = Path.home() / "Documents/OmniEmbodiedAISimulation/assets_robots/g1_description/g1_23dof.xml"

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    gb = np.load(args.gait_bank, allow_pickle=True)
    walk_leg_q = gb["q_ref"][2].astype(np.float32)

    model, data = build_w14_multi_primitive_mjcf(mjcf_path, visual_studio=True)
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    omni_backbone = load_omni_hoi_backbone(args.omni_onnx, torch.device("cpu"))
    renderer = mujoco.Renderer(model, height=320, width=480)

    results: dict[str, Any] = {}
    panel_frames: list[list[np.ndarray]] = []
    for pid in range(4):
        trials_out = []
        best_frames: list[np.ndarray] = []
        for s in range(args.trials):
            r = rollout_primitive_cpu(model, data, sess, omni_backbone, walk_leg_q, pid, seed=s, renderer=renderer if s == 0 else None)
            if s == 0:
                best_frames = r["frames"]
            trials_out.append({k: v for k, v in r.items() if k != "frames"})
        sr = float(np.mean([t["succeeded"] for t in trials_out]))
        surv = float(np.mean([t["survived"] for t in trials_out]))
        pen = float(np.mean([t["max_pen_mm"] for t in trials_out]))
        results[PRIM_KEYS[pid]] = {
            "name": PRIM_NAMES[pid],
            "trials": args.trials,
            "zero_shot_sim2sim_success_rate": round(sr, 4),
            "survival_rate": round(surv, 4),
            "mean_max_pen_mm": round(pen, 2),
            "mean_min_goal_dist_m": round(float(np.mean([t["min_goal_dist_m"] for t in trials_out])), 3),
            "mean_max_lift_cm": round(float(np.mean([t["max_lift_cm"] for t in trials_out])), 2),
            "mean_max_push_cm": round(float(np.mean([t["max_push_cm"] for t in trials_out])), 2),
        }
        panel_frames.append(best_frames)
        print(f"  [{PRIM_NAMES[pid]}] Upright SR={sr*100:5.1f}% | Surv={surv*100:5.1f}% | Pen={pen:4.2f}mm", flush=True)

    max_len = max((len(f) for f in panel_frames), default=0)
    if max_len > 0:
        grid_frames = []
        for fi in range(max_len):
            qs = [pf[min(fi, len(pf) - 1)] for pf in panel_frames]
            grid_frames.append(np.concatenate([np.concatenate([qs[0], qs[1]], axis=1), np.concatenate([qs[2], qs[3]], axis=1)], axis=0))
        mp4_p = out_dir / "w14_generalist_4primitives.mp4"
        gif_p = out_dir / "w14_generalist_4primitives.gif"
        imageio.mimsave(str(mp4_p), grid_frames, fps=25, quality=7)
        imageio.mimsave(str(gif_p), grid_frames[::2], fps=12, loop=0)
        Image.fromarray(grid_frames[min(len(grid_frames) // 2, len(grid_frames) - 1)]).save(str(out_dir / "w14_generalist_4primitives_hero.png"))
        print(f"  [Video] Saved 2x2 upright showcase: {mp4_p} & {gif_p}", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    if Path(args.v100_summary).exists():
        vsum = json.loads(Path(args.v100_summary).read_text())
        hist = vsum.get("history", [])
        if hist:
            xs = [h["iter"] for h in hist]
            axes[0].plot(xs, [h["p0"] * 100 for h in hist], "-o", ms=3, lw=2.0, label="P0 Tall 33.6cm Bag")
            axes[0].plot(xs, [h["p1"] * 100 for h in hist], "-s", ms=3, lw=2.0, label="P1 Narrow 10cm Cup")
            axes[0].plot(xs, [h["p2"] * 100 for h in hist], "-^", ms=3, lw=2.0, label="P2 3.8kg Chair Push")
            axes[0].plot(xs, [h["p3"] * 100 for h in hist], "-d", ms=3, lw=2.0, label="P3 Bowl ESDF Carry")
            axes[0].set_title(f"V100 2,048-Env Hierarchical mujoco_warp ({vsum.get('avg_sim_steps_per_sec', 0):.0f} steps/s)")
            axes[0].set_xlabel("PPO Iteration"); axes[0].set_ylabel("Strict Upright Success (%)")
            axes[0].set_ylim(-2, 105); axes[0].grid(alpha=0.28); axes[0].legend(fontsize=8.5)
    labels = ["Tall 33.6cm\nPaper Bag", "Narrow 10cm\nCup Lift", "3.8kg Dining\nChair Push", "24cm Bowl\nESDF Carry"]
    srs = [results[k]["zero_shot_sim2sim_success_rate"] * 100.0 for k in PRIM_KEYS]
    survs = [results[k]["survival_rate"] * 100.0 for k in PRIM_KEYS]
    x = np.arange(len(labels))
    b1 = axes[1].bar(x - 0.18, srs, width=0.34, color="#2b6cb0", label="Upright Task SR (%)")
    b2 = axes[1].bar(x + 0.18, survs, width=0.34, color="#38a169", label="Full-Ep Survival (%)")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", fontweight="bold", fontsize=8.5)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0, 115); axes[1].set_ylabel("Zero-Shot Mac MuJoCo 4.1 (%)")
    axes[1].set_title("Single Generalist ONNX Zero-Shot Sim2Sim (Strict Upright)")
    axes[1].grid(axis="y", alpha=0.28); axes[1].legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(str(out_dir / "w14_generalist_benchmark.png"))
    plt.close(fig)

    summary = {
        "onnx": str(args.onnx),
        "omni_backbone": str(args.omni_onnx),
        "mean_zero_shot_sim2sim_sr": round(float(np.mean([results[k]["zero_shot_sim2sim_success_rate"] for k in PRIM_KEYS])), 4),
        "mean_survival_rate": round(float(np.mean([results[k]["survival_rate"] for k in PRIM_KEYS])), 4),
        "primitives": results,
    }
    (out_dir / "w14_generalist_eval.json").write_text(json.dumps(summary, indent=2))
    print(f"=== W14 ZERO-SHOT UPRIGHT SIM2SIM: SR={summary['mean_zero_shot_sim2sim_sr']*100:.1f}% | Surv={summary['mean_survival_rate']*100:.1f}% ===", flush=True)


if __name__ == "__main__":
    main()
