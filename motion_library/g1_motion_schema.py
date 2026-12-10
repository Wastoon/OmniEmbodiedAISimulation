"""Unified Unitree G1 23-DoF 50 Hz Motion Schema, L/R Mirroring, MuJoCo FK Ground Alignment,
and GPU-Ready Multi-Source Motion Library Packer.

Unifies motions from all foundation motion sources into one identical contract:
  - nvidia/Kimodo-G1-RP-v1 (Text-to-Motion Diffusion + Path/EE Constraints)
  - facebookresearch/ai4animationpy (Real-Time Neural Locomotion + Geno/Cranberry Mocap)
  - jeffffffli/HybrIK (Monocular RGB Video -> 3D Human Pose -> G1 23-DoF)
  - adobe-research/humoto (Human-Object Interaction Mocap, Week 8)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

G1_23DOF_NAMES = [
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
    "waist_yaw_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
]

# Exact 23-DoF MJCF joint ranges (from g1_23dof.xml)
G1_23DOF_Q_MIN = np.array([
    -2.53, -0.52, -2.76, -0.09, -0.87, -0.26,
    -2.53, -2.97, -2.76, -0.09, -0.87, -0.26,
    -2.62,
    -3.09, -1.59, -2.62, -1.05, -1.97,
    -3.09, -2.25, -2.62, -1.05, -1.97,
], dtype=np.float32)

G1_23DOF_Q_MAX = np.array([
    2.88, 2.97, 2.76, 2.88, 0.52, 0.26,
    2.88, 0.52, 2.76, 2.88, 0.52, 0.26,
    2.62,
    2.67, 2.25, 2.62, 2.09, 1.97,
    2.67, 1.59, 2.62, 2.09, 1.97,
], dtype=np.float32)

DOF_MIRROR_PERM = np.array([
    6, 7, 8, 9, 10, 11,
    0, 1, 2, 3, 4, 5,
    12,
    18, 19, 20, 21, 22,
    13, 14, 15, 16, 17,
], dtype=np.int64)

DOF_MIRROR_SIGN = np.array([
    +1.0, -1.0, -1.0, +1.0, +1.0, -1.0,
    +1.0, -1.0, -1.0, +1.0, +1.0, -1.0,
    -1.0,
    +1.0, -1.0, -1.0, +1.0, -1.0,
    +1.0, -1.0, -1.0, +1.0, -1.0,
], dtype=np.float32)


def mirror_dof23_np(x: np.ndarray) -> np.ndarray:
    return x[..., DOF_MIRROR_PERM] * DOF_MIRROR_SIGN


def quat_wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    return np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1)


def quat_xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    return np.concatenate([q[..., 3:4], q[..., 0:3]], axis=-1)


def resample_clip_to_50hz(
    q: np.ndarray,
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    src_fps: float,
    dst_fps: float = 50.0,
    smooth_sigma: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample (q, root_pos, root_quat_wxyz) cleanly to dst_fps (50 Hz) with SLERP + Gaussian smoothing."""
    t_src = np.arange(len(q), dtype=np.float64) / float(src_fps)
    dur = float(t_src[-1])
    n_dst = max(2, int(round(dur * dst_fps)) + 1)
    t_dst = np.linspace(0.0, dur, n_dst)

    q_dst = np.stack([np.interp(t_dst, t_src, q[:, j]) for j in range(q.shape[1])], axis=-1)
    rp_dst = np.stack([np.interp(t_dst, t_src, root_pos[:, k]) for k in range(3)], axis=-1)

    rots = Rotation.from_quat(quat_wxyz_to_xyzw(root_quat_wxyz))
    slerp = Slerp(t_src, rots)
    rq_dst = quat_xyzw_to_wxyz(slerp(t_dst).as_quat())
    # Ensure continuous quaternion sign
    for i in range(1, len(rq_dst)):
        if np.dot(rq_dst[i - 1], rq_dst[i]) < 0.0:
            rq_dst[i] = -rq_dst[i]

    if smooth_sigma > 0.0 and len(q_dst) >= 5:
        q_dst = gaussian_filter1d(q_dst, sigma=smooth_sigma, axis=0, mode="nearest")
        rp_dst = gaussian_filter1d(rp_dst, sigma=smooth_sigma, axis=0, mode="nearest")

    q_dst = np.clip(q_dst, G1_23DOF_Q_MIN, G1_23DOF_Q_MAX).astype(np.float32)
    return q_dst, rp_dst.astype(np.float32), rq_dst.astype(np.float32)


def normalize_heading_and_build_clip(
    q_ref: np.ndarray,
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    mjcf_path: str | Path,
    clip_name: str,
    source: str,
    text_prompt: str,
    is_cyclic: bool = False,
    fps: float = 50.0,
    min_pelvis_z: float = 0.56,
) -> dict[str, Any]:
    """
    Canonicalize a 50 Hz clip into the Unified G1 23-DoF Schema:
      - Zero initial XY and initial heading yaw (facing +X)
      - Align pelvis Z via exact MuJoCo 4.1 FK so stance foot rests cleanly at z = 0.036 m
      - Compute smooth dq_ref, pelvis-local root_lin_vel_local & root_ang_vel_local
      - Compute exact FK foot contacts contact_ref [L, R] in [0, 1]
    """
    dt = 1.0 / float(fps)
    T = int(len(q_ref))
    q_ref = np.clip(q_ref, G1_23DOF_Q_MIN, G1_23DOF_Q_MAX).astype(np.float32)
    rp = root_pos.astype(np.float64).copy()
    rq = root_quat_wxyz.astype(np.float64).copy()

    # 1) Remove initial XY offset and initial yaw so every clip starts at (0, 0) facing +X
    rp[:, 0] -= rp[0, 0]
    rp[:, 1] -= rp[0, 1]
    r0 = Rotation.from_quat(quat_wxyz_to_xyzw(rq[0]))
    yaw0 = r0.as_euler("zyx", degrees=False)[0]
    r_inv_yaw0 = Rotation.from_euler("z", -yaw0, degrees=False)
    rp = r_inv_yaw0.apply(rp)
    rots = r_inv_yaw0 * Rotation.from_quat(quat_wxyz_to_xyzw(rq))
    rq = quat_xyzw_to_wxyz(rots.as_quat())
    for i in range(1, T):
        if np.dot(rq[i - 1], rq[i]) < 0.0:
            rq[i] = -rq[i]

    # 2) Exact MuJoCo 4.1 FK ground-plane alignment & foot-contact extraction
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)
    lf_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rf_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    lf_z = np.zeros(T, dtype=np.float64)
    rf_z = np.zeros(T, dtype=np.float64)
    for t in range(T):
        data.qpos[:] = 0.0
        data.qpos[0:3] = rp[t]
        data.qpos[3:7] = rq[t]
        data.qpos[7:30] = q_ref[t]
        mujoco.mj_forward(model, data)
        lf_z[t] = data.xpos[lf_bid, 2]
        rf_z[t] = data.xpos[rf_bid, 2]

    # Shift pelvis height gently so the 5th-percentile lowest foot rests right on standing sole z=0.036 m
    min_foot_z = np.minimum(lf_z, rf_z)
    floor_ref = float(np.percentile(min_foot_z, 5))
    z_shift = 0.036 - floor_ref
    rp[:, 2] = np.clip(rp[:, 2] + z_shift, min_pelvis_z, 0.92)
    lf_z += z_shift
    rf_z += z_shift

    # Smooth logistic contact probability (1.0 when ankle link <= 5.2 cm, 0.0 when lifted > 7 cm)
    c_l = 1.0 / (1.0 + np.exp((lf_z - 0.056) / 0.008))
    c_r = 1.0 / (1.0 + np.exp((rf_z - 0.056) / 0.008))
    contact_ref = np.stack([c_l, c_r], axis=-1).astype(np.float32)

    # 3) Joint velocities dq_ref
    if is_cyclic:
        dq_ref = (np.roll(q_ref, -1, axis=0) - np.roll(q_ref, 1, axis=0)) / (2.0 * dt)
    else:
        dq_ref = np.gradient(q_ref, dt, axis=0)
    dq_ref = np.clip(dq_ref, -14.0, 14.0).astype(np.float32)

    # 4) Pelvis local linear & angular velocities
    v_world = np.gradient(rp, dt, axis=0)
    v_local = np.zeros((T, 3), dtype=np.float32)
    w_local = np.zeros((T, 3), dtype=np.float32)
    rot_objs = Rotation.from_quat(quat_wxyz_to_xyzw(rq))
    for t in range(T):
        v_local[t] = rot_objs[t].inv().apply(v_world[t])
        t_prev = max(0, t - 1)
        t_next = min(T - 1, t + 1)
        if t_next > t_prev:
            drot = rot_objs[t_prev].inv() * rot_objs[t_next]
            w_local[t] = drot.as_rotvec() / ((t_next - t_prev) * dt)

    v_local = gaussian_filter1d(v_local, sigma=1.0, axis=0, mode="nearest").astype(np.float32)
    w_local = gaussian_filter1d(w_local, sigma=1.0, axis=0, mode="nearest").astype(np.float32)

    return {
        "fps": np.float32(fps),
        "q_ref": q_ref.astype(np.float32),
        "dq_ref": dq_ref.astype(np.float32),
        "root_pos": rp.astype(np.float32),
        "root_quat": rq.astype(np.float32),
        "root_lin_vel_local": v_local.astype(np.float32),
        "root_ang_vel_local": w_local.astype(np.float32),
        "contact_ref": contact_ref.astype(np.float32),
        "clip_name": str(clip_name),
        "source": str(source),
        "text_prompt": str(text_prompt),
        "is_cyclic": bool(is_cyclic),
        "fk_foot_z_max_cm": round(float(max(lf_z.max(), rf_z.max()) * 100.0), 2),
        "fk_pelvis_z_mean_m": round(float(np.mean(rp[:, 2])), 4),
    }


def mirror_clip_lr(clip: dict[str, Any]) -> dict[str, Any]:
    """Generate the exact L/R mirrored twin of a Unified G1 23-DoF clip."""
    rq = clip["root_quat"].copy()
    # Mirror quaternion across XZ plane (y -> -y): negate qx and qz (roll & yaw flip, pitch stays)
    rq_m = rq.copy()
    rq_m[:, 1] = -rq[:, 1]
    rq_m[:, 3] = -rq[:, 3]

    rp_m = clip["root_pos"].copy()
    rp_m[:, 1] = -rp_m[:, 1]

    vl_m = clip["root_lin_vel_local"].copy()
    vl_m[:, 1] = -vl_m[:, 1]

    wl_m = clip["root_ang_vel_local"].copy()
    wl_m[:, 0] = -wl_m[:, 0]
    wl_m[:, 2] = -wl_m[:, 2]

    return {
        "fps": clip["fps"],
        "q_ref": mirror_dof23_np(clip["q_ref"]),
        "dq_ref": mirror_dof23_np(clip["dq_ref"]),
        "root_pos": rp_m,
        "root_quat": rq_m,
        "root_lin_vel_local": vl_m,
        "root_ang_vel_local": wl_m,
        "contact_ref": clip["contact_ref"][:, ::-1].copy(),
        "clip_name": f"{clip['clip_name']}_mirror",
        "source": clip["source"],
        "text_prompt": f"{clip['text_prompt']} (mirrored)",
        "is_cyclic": clip["is_cyclic"],
        "fk_foot_z_max_cm": clip.get("fk_foot_z_max_cm", 0.0),
        "fk_pelvis_z_mean_m": clip.get("fk_pelvis_z_mean_m", 0.75),
    }


def save_clip(clip: dict[str, Any], out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        fps=np.array(clip["fps"], dtype=np.float32),
        q_ref=clip["q_ref"],
        dq_ref=clip["dq_ref"],
        root_pos=clip["root_pos"],
        root_quat=clip["root_quat"],
        root_lin_vel_local=clip["root_lin_vel_local"],
        root_ang_vel_local=clip["root_ang_vel_local"],
        contact_ref=clip["contact_ref"],
        clip_name=np.array(clip["clip_name"]),
        source=np.array(clip["source"]),
        text_prompt=np.array(clip["text_prompt"]),
        is_cyclic=np.array(clip["is_cyclic"], dtype=np.bool_),
    )


def load_clip(path: str | Path) -> dict[str, Any]:
    d = np.load(str(path), allow_pickle=True)
    return {
        "fps": float(d["fps"]),
        "q_ref": d["q_ref"].astype(np.float32),
        "dq_ref": d["dq_ref"].astype(np.float32),
        "root_pos": d["root_pos"].astype(np.float32),
        "root_quat": d["root_quat"].astype(np.float32),
        "root_lin_vel_local": d["root_lin_vel_local"].astype(np.float32),
        "root_ang_vel_local": d["root_ang_vel_local"].astype(np.float32),
        "contact_ref": d["contact_ref"].astype(np.float32),
        "clip_name": str(d["clip_name"]),
        "source": str(d["source"]),
        "text_prompt": str(d["text_prompt"]),
        "is_cyclic": bool(d["is_cyclic"]),
    }


def retarget_human_pose_to_g1_23dof(
    pts: dict[str, np.ndarray],
    hr_bias: tuple[float, float] = (0.0, 0.0),
    foot_pitch0: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """
    Universal analytical 3D bone-vector retargeter -> Unitree G1 23-DoF (12 legs + 1 waist + 10 arms).

    Expects `pts` in pelvis-yaw-aligned MuJoCo local frame (+X forward, +Y left, +Z up) with keys:
      l_hip, l_knee, l_ankle, (optional l_toe),
      r_hip, r_knee, r_ankle, (optional r_toe),
      l_shoulder, l_elbow, l_wrist,
      r_shoulder, r_elbow, r_wrist.
    """
    q = np.zeros(23, dtype=np.float64)

    def _unit(v: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float64)

    # ---- 1) Legs (0..11) ----
    for s_idx, prefix in enumerate(("l", "r")):
        v_th = _unit(pts[f"{prefix}_knee"] - pts[f"{prefix}_hip"])
        v_sh = _unit(pts[f"{prefix}_ankle"] - pts[f"{prefix}_knee"])

        q_hp = float(np.arctan2(-v_th[0], -v_th[2]))
        c_p, s_p = math.cos(-q_hp), math.sin(-q_hp)
        vt_y = v_th[1]
        vt_z = -s_p * v_th[0] + c_p * v_th[2]
        q_hr = float(np.clip(0.75 * (math.atan2(vt_y, -vt_z) - hr_bias[s_idx]), -0.25, 0.25))

        q_kn = float(np.clip(math.acos(float(np.clip(np.dot(v_th, v_sh), -1.0, 1.0))) + 0.06, 0.05, 1.75))

        theta_sh = float(math.atan2(-v_sh[0], -v_sh[2]))
        if f"{prefix}_toe" in pts:
            v_ft = _unit(pts[f"{prefix}_toe"] - pts[f"{prefix}_ankle"])
            theta_ft = float(np.clip(0.75 * (math.atan2(-v_ft[2], max(v_ft[0], 1e-4)) - foot_pitch0[s_idx]), -0.32, 0.35))
            q_hy = float(np.clip(0.45 * math.atan2(v_ft[1], max(v_ft[0], 1e-4)), -0.20, 0.20))
        else:
            theta_ft = 0.0
            q_hy = 0.0

        q_hp = float(np.clip(q_hp - 0.03, -1.35, 0.90))
        q_ap = float(np.clip(theta_ft - theta_sh - 0.03, -0.70, 0.45))
        q_ar = float(np.clip(-0.85 * q_hr, -0.18, 0.18))

        base = 6 * s_idx
        q[base : base + 6] = [q_hp, q_hr, q_hy, q_kn, q_ap, q_ar]

    # ---- 2) Waist Yaw (12) ----
    v_shoulders = pts["l_shoulder"] - pts["r_shoulder"]
    q[12] = float(np.clip(0.75 * math.atan2(-v_shoulders[0], max(v_shoulders[1], 1e-4)), -0.55, 0.55))

    # ---- 3) Arms (13..22): exact MuJoCo-FK verified G1 elbow (q_el = pi/2 - theta_bend) ----
    for s_idx, prefix in enumerate(("l", "r")):
        v_u = _unit(pts[f"{prefix}_elbow"] - pts[f"{prefix}_shoulder"])
        v_f = _unit(pts[f"{prefix}_wrist"] - pts[f"{prefix}_elbow"])

        # Undo waist yaw into torso frame
        cw, sw = math.cos(-q[12]), math.sin(-q[12])
        vu = np.array([cw * v_u[0] - sw * v_u[1], sw * v_u[0] + cw * v_u[1], v_u[2]])
        vf = np.array([cw * v_f[0] - sw * v_f[1], sw * v_f[0] + cw * v_f[1], v_f[2]])

        # Shoulder pitch (+Y axis: negative raises forward/up)
        q_sp = float(math.atan2(-vu[0], -vu[2]))
        # Undo shoulder pitch -> shoulder roll (+X axis: + abducts left, - abducts right)
        cp, sp = math.cos(-q_sp), math.sin(-q_sp)
        vu1 = np.array([cp * vu[0] + sp * vu[2], vu[1], -sp * vu[0] + cp * vu[2]])
        q_sr = float(math.atan2(vu1[1], -vu1[2]))
        if prefix == "l":
            q_sr = float(np.clip(q_sr, -0.35, 1.85))
        else:
            q_sr = float(np.clip(q_sr, -1.85, 0.35))

        # Elbow bend angle -> G1 zero-elbow is 90 deg forward (+X), +pi/2 is straight down (-Z)
        theta_bend = float(math.acos(float(np.clip(np.dot(vu, vf), -1.0, 1.0))))
        q_el = float(np.clip((0.5 * math.pi) - theta_bend, -0.85, 1.50))

        # Shoulder yaw (+Z axis) from forearm direction in upper-arm local frame (attenuated when arm nearly straight)
        vf1 = np.array([cp * vf[0] + sp * vf[2], vf[1], -sp * vf[0] + cp * vf[2]])
        cr, sr = math.cos(-q_sr), math.sin(-q_sr)
        vf2 = np.array([vf1[0], cr * vf1[1] - sr * vf1[2], sr * vf1[1] + cr * vf1[2]])
        bend_weight = float(np.clip((theta_bend - 0.15) / 0.45, 0.0, 1.0))
        q_sy = float(np.clip(bend_weight * math.atan2(vf2[1], max(abs(vf2[0]), 1e-4) * (1.0 if vf2[0] >= 0 else -1.0)), -1.4, 1.4))
        q_wr = 0.0

        base = 13 + 5 * s_idx
        q[base : base + 5] = [q_sp, q_sr, q_sy, q_el, q_wr]

    return np.clip(q, G1_23DOF_Q_MIN, G1_23DOF_Q_MAX).astype(np.float32)


def pack_motion_library(
    clips: list[dict[str, Any]],
    out_npz: str | Path,
    add_mirrors: bool = True,
) -> dict[str, Any]:
    """Pack multiple Unified G1 23-DoF clips into one flat GPU-indexed .npz archive."""
    all_clips: list[dict[str, Any]] = []
    for c in clips:
        all_clips.append(c)
        if add_mirrors:
            all_clips.append(mirror_clip_lr(c))

    offsets, lengths, is_cyclic, names, sources, prompts = [], [], [], [], [], []
    cur = 0
    for c in all_clips:
        T = int(len(c["q_ref"]))
        offsets.append(cur)
        lengths.append(T)
        is_cyclic.append(bool(c["is_cyclic"]))
        names.append(c["clip_name"])
        sources.append(c["source"])
        prompts.append(c["text_prompt"])
        cur += T

    packed = {
        "fps": np.float32(50.0),
        "q_ref": np.concatenate([c["q_ref"] for c in all_clips], axis=0),
        "dq_ref": np.concatenate([c["dq_ref"] for c in all_clips], axis=0),
        "root_pos": np.concatenate([c["root_pos"] for c in all_clips], axis=0),
        "root_quat": np.concatenate([c["root_quat"] for c in all_clips], axis=0),
        "root_lin_vel_local": np.concatenate([c["root_lin_vel_local"] for c in all_clips], axis=0),
        "root_ang_vel_local": np.concatenate([c["root_ang_vel_local"] for c in all_clips], axis=0),
        "contact_ref": np.concatenate([c["contact_ref"] for c in all_clips], axis=0),
        "clip_offsets": np.array(offsets, dtype=np.int64),
        "clip_lengths": np.array(lengths, dtype=np.int64),
        "clip_is_cyclic": np.array(is_cyclic, dtype=np.bool_),
        "clip_names": np.array(names),
        "clip_sources": np.array(sources),
        "clip_prompts": np.array(prompts),
    }
    out_npz = Path(out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_npz), **packed)
    print(
        f"[MotionLib] Packed {len(all_clips)} clips ({cur} frames = {cur/50.0:.1f}s @ 50Hz) -> "
        f"{out_npz} ({out_npz.stat().st_size/1024:.1f} KB)"
    )
    return packed
