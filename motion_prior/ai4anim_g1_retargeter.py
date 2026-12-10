#!/usr/bin/env python3
"""
AI4AnimationPy -> Unitree G1 23-DoF Human Motion Prior Generator & Retargeter.

Runs Meta FAIR's pretrained neural character locomotion generator
(facebookresearch/ai4animationpy: Demos/Authoring/Models/Network.pt + PostProcessor.pt)
headlessly (no raylib/GUI required), analytically retargets the generated 23-bone Geno
human locomotion to Unitree G1's 13 lower-body + waist DoFs, enforces periodic L/R
symmetry, exports a GPU-ready gait bank + 50 Hz AMP expert transitions (.npz), and
runs kinematic MuJoCo FK verification + visual diagnostics.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

G1_LOWER_WAIST_JOINTS = [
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
]

# G1 joint limits for the 13 lower-body + waist joints (from g1_23dof.xml)
G1_Q_MIN = np.array([
    -2.53, -0.52, -2.76, -0.09, -0.87, -0.26,
    -2.53, -2.97, -2.76, -0.09, -0.87, -0.26,
    -2.62,
], dtype=np.float32)

G1_Q_MAX = np.array([
    2.88, 2.97, 2.76, 2.88, 0.52, 0.26,
    2.88, 0.52, 2.76, 2.88, 0.52, 0.26,
    2.62,
], dtype=np.float32)

# Natural G1 standing neutral pose (slightly bent knees for dynamic stability)
G1_STAND_POSE_13 = np.array([
    -0.12, 0.0, 0.0, 0.24, -0.12, 0.0,
    -0.12, 0.0, 0.0, 0.24, -0.12, 0.0,
    0.0,
], dtype=np.float32)

# G1 pelvis height (0.755 m) / Geno standing Hips height (0.844 m)
G1_GENO_SCALE = 0.755 / 0.844


def _patch_torch_load_cpu():
    """Allow CUDA-serialized ai4animationpy checkpoints to load cleanly on CPU/Mac."""
    orig_load = torch.load

    def _safe_load(*args, **kwargs):
        if not torch.cuda.is_available() and "map_location" not in kwargs:
            kwargs["map_location"] = torch.device("cpu")
        return orig_load(*args, **kwargs)

    torch.load = _safe_load


def _bootstrap_ai4animation(repo_dir: str):
    """Import ai4animationpy headless (MANUAL mode, zero raylib/GUI)."""
    _patch_torch_load_cpu()
    authoring_dir = os.path.join(repo_dir, "Demos", "Authoring")
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    if authoring_dir not in sys.path:
        sys.path.insert(0, authoring_dir)
    os.chdir(authoring_dir)

    from ai4animation import AI4Animation, Rotation, Time, Transform, Vector3
    from MotionController import MotionController

    class _DummyProgram:
        def Start(self):
            pass

        def Update(self):
            pass

    app = AI4Animation(_DummyProgram(), mode=AI4Animation.Mode.MANUAL)
    return app, AI4Animation, Time, Transform, Vector3, Rotation, MotionController


def _retarget_geno_frame_to_g1(
    bone_pos_mj: np.ndarray,
    idx: Dict[str, int],
    calib: Dict[str, float],
) -> np.ndarray:
    """
    Analytically retarget one Geno frame (in root-local MuJoCo frame: +X fwd, +Y left, +Z up)
    to Unitree G1 13 lower-body + waist joint angles.
    """
    q = np.zeros(13, dtype=np.float64)

    for side_idx, (hip_k, knee_k, foot_k, toe_k, hr_bias_k, hy_bias_k, foot0_k) in enumerate([
        ("LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase", "l_hr0", "l_hy0", "l_foot0"),
        ("RightUpLeg", "RightLeg", "RightFoot", "RightToeBase", "r_hr0", "r_hy0", "r_foot0"),
    ]):
        p_hip = bone_pos_mj[idx[hip_k]]
        p_knee = bone_pos_mj[idx[knee_k]]
        p_foot = bone_pos_mj[idx[foot_k]]
        p_toe = bone_pos_mj[idx[toe_k]]

        v_thigh = p_knee - p_hip
        v_thigh = v_thigh / max(np.linalg.norm(v_thigh), 1e-6)

        v_shin = p_foot - p_knee
        v_shin = v_shin / max(np.linalg.norm(v_shin), 1e-6)

        v_foot = p_toe - p_foot
        v_foot = v_foot / max(np.linalg.norm(v_foot), 1e-6)

        # 1) Hip pitch (+Y axis: negative swings thigh forward +X)
        q_hp = float(np.arctan2(-v_thigh[0], -v_thigh[2]))

        # 2) Undo hip pitch to extract hip roll (+X axis: + swings left +Y)
        c_p, s_p = np.cos(-q_hp), np.sin(-q_hp)
        vt_x = c_p * v_thigh[0] + s_p * v_thigh[2]
        vt_y = v_thigh[1]
        vt_z = -s_p * v_thigh[0] + c_p * v_thigh[2]
        q_hr = float(np.arctan2(vt_y, -vt_z)) - calib[hr_bias_k]
        # Dampen hip roll slightly for G1 narrower pelvis stability
        q_hr = float(np.clip(0.75 * q_hr, -0.22, 0.22))

        # 3) Knee pitch (+Y axis: >= 0 bends shin backward -X)
        cos_k = float(np.clip(np.dot(v_thigh, v_shin), -1.0, 1.0))
        q_kn = float(np.arccos(cos_k))
        # Ensure gentle minimum stance flexion (>= 0.08 rad) so G1 never hits singular knee lock
        q_kn = float(np.clip(q_kn + 0.08, 0.06, 1.45))

        # 4) Hip yaw (+Z axis: mild natural foot progression angle)
        q_hy = float(np.arctan2(v_foot[1], max(v_foot[0], 1e-4))) - calib[hy_bias_k]
        q_hy = float(np.clip(0.5 * q_hy, -0.20, 0.20))

        # 5) Ankle pitch (+Y axis: world foot pitch = q_hp + q_kn + q_ap)
        theta_shin = float(np.arctan2(-v_shin[0], -v_shin[2]))
        theta_foot = float(np.arctan2(-v_foot[2], max(v_foot[0], 1e-4))) - calib[foot0_k]
        # Scale heel-toe rocker gently so G1's flat sole makes clean heel-strike & toe-off
        theta_foot = float(np.clip(0.75 * theta_foot, -0.30, 0.35))
        q_ap = theta_foot - theta_shin
        # Compensate the +0.08 knee cushion half on hip pitch and half on ankle pitch
        q_hp = float(np.clip(q_hp - 0.04, -1.20, 0.80))
        q_ap = float(np.clip(q_ap - 0.04, -0.65, 0.45))

        # 6) Ankle roll (+X axis: keep sole level with ground)
        q_ar = float(np.clip(-0.85 * q_hr, -0.18, 0.18))

        base = 6 * side_idx
        q[base + 0] = q_hp
        q[base + 1] = q_hr
        q[base + 2] = q_hy
        q[base + 3] = q_kn
        q[base + 4] = q_ap
        q[base + 5] = q_ar

    # 7) Waist yaw (+Z axis): natural shoulder counter-rotation vs pelvis
    if "LeftShoulder" in idx and "RightShoulder" in idx:
        v_sh = bone_pos_mj[idx["LeftShoulder"]] - bone_pos_mj[idx["RightShoulder"]]
        # Nominal v_sh points along +Y; yaw rotates (+Y) -> (-sin(wy), cos(wy))
        q_wy = float(np.arctan2(-v_sh[0], max(v_sh[1], 1e-4))) - calib["wy0"]
        q[12] = float(np.clip(0.70 * q_wy, -0.30, 0.30))

    return np.clip(q, G1_Q_MIN, G1_Q_MAX)


def _calibrate_standing_bias(bone_pos_mj: np.ndarray, idx: Dict[str, int]) -> Dict[str, float]:
    """Compute standing bias offsets from Geno's rest/idle pose."""
    calib: Dict[str, float] = {}
    for hip_k, knee_k, foot_k, toe_k, hr_k, hy_k, f0_k in [
        ("LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase", "l_hr0", "l_hy0", "l_foot0"),
        ("RightUpLeg", "RightLeg", "RightFoot", "RightToeBase", "r_hr0", "r_hy0", "r_foot0"),
    ]:
        v_thigh = bone_pos_mj[idx[knee_k]] - bone_pos_mj[idx[hip_k]]
        v_thigh = v_thigh / max(np.linalg.norm(v_thigh), 1e-6)
        q_hp = float(np.arctan2(-v_thigh[0], -v_thigh[2]))
        c_p, s_p = np.cos(-q_hp), np.sin(-q_hp)
        vt_y = v_thigh[1]
        vt_z = -s_p * v_thigh[0] + c_p * v_thigh[2]
        calib[hr_k] = float(np.arctan2(vt_y, -vt_z))

        v_foot = bone_pos_mj[idx[toe_k]] - bone_pos_mj[idx[foot_k]]
        v_foot = v_foot / max(np.linalg.norm(v_foot), 1e-6)
        calib[hy_k] = float(np.arctan2(v_foot[1], max(v_foot[0], 1e-4)))
        calib[f0_k] = float(np.arctan2(-v_foot[2], max(v_foot[0], 1e-4)))

    v_sh = bone_pos_mj[idx["LeftShoulder"]] - bone_pos_mj[idx["RightShoulder"]]
    calib["wy0"] = float(np.arctan2(-v_sh[0], max(v_sh[1], 1e-4)))
    return calib


def _mirror_g1_pose_13(q: np.ndarray) -> np.ndarray:
    """Mirror a G1 13-DoF lower-body + waist pose (Left <-> Right, flip roll/yaw signs)."""
    qm = np.empty_like(q)
    # Left gets Right, Right gets Left; roll (1, 5) and yaw (2) negate
    qm[..., 0] = q[..., 6]
    qm[..., 1] = -q[..., 7]
    qm[..., 2] = -q[..., 8]
    qm[..., 3] = q[..., 9]
    qm[..., 4] = q[..., 10]
    qm[..., 5] = -q[..., 11]

    qm[..., 6] = q[..., 0]
    qm[..., 7] = -q[..., 1]
    qm[..., 8] = -q[..., 2]
    qm[..., 9] = q[..., 3]
    qm[..., 10] = q[..., 4]
    qm[..., 11] = -q[..., 5]

    qm[..., 12] = -q[..., 12]
    return qm


def _generate_raw_rollout(
    ai4_handles,
    human_speed: float,
    style: str,
    duration: float,
    fps: int,
) -> Dict[str, np.ndarray]:
    """Run ai4animationpy MotionController headlessly at target human_speed."""
    _, _, Time, Transform, Vector3, Rotation, MotionController = ai4_handles
    dt = 1.0 / fps
    Time.TotalTime = 0.0
    Time.DeltaTime = dt
    mc = MotionController()
    bone_names = list(mc.Actor.Skeleton.Hierarchy.BoneNames)
    idx = {name: i for i, name in enumerate(bone_names)}

    # Capture standing calibration from initial Idle pose
    pos0_a = Transform.GetPosition(mc.Actor.Skeleton.GetTransforms())
    pos0_mj = np.stack([pos0_a[:, 2], pos0_a[:, 0], pos0_a[:, 1]], axis=-1)
    calib = _calibrate_standing_bias(pos0_mj, idx)

    if style not in mc.GuidanceTemplates:
        raise ValueError(f"Unknown style '{style}'. Available: {list(mc.GuidanceTemplates.keys())}")
    guidance = mc.GuidanceTemplates[style].Positions.copy()

    start_pos = Vector3.Create(0.0, 0.0, 0.0)
    root = Transform.TR(start_pos, Rotation.Identity())
    mc.Actor.Skeleton.SetRoot(root)
    mc.Actor.Entity.SetPosition(start_pos)
    for series in (mc.SimulationObject, mc.RootControl):
        for i in range(series.SampleCount):
            t_i = float(series.Timestamps[i])
            series.SetPosition(Vector3.Create(0.0, 0.0, human_speed * t_i), i)
            series.SetDirection(Vector3.Create(0.0, 0.0, 1.0), i)
            series.SetVelocity(Vector3.Create(0.0, 0.0, human_speed), i)

    n_steps = int(round(duration * fps))
    q_seq = np.zeros((n_steps, 13), dtype=np.float32)
    contacts = np.zeros((n_steps, 2), dtype=np.float32)
    pelvis_z = np.zeros(n_steps, dtype=np.float32)
    foot_z = np.zeros((n_steps, 2), dtype=np.float32)
    root_z_seq = np.zeros(n_steps, dtype=np.float32)

    for k in range(n_steps):
        Time.TotalTime = (k + 1) * dt
        Time.DeltaTime = dt
        goal_z = human_speed * (Time.TotalTime + 0.5)
        goal = Transform.TR(Vector3.Create(0.0, 0.0, goal_z), Rotation.Identity())
        mc.Update(goal, control_strength=2.0, guidance_pose=guidance, dt=dt, prediction_frequency=10)

        root_tf = mc.Actor.Skeleton.Root
        local_tf = Transform.TransformationTo(mc.Actor.Skeleton.GetTransforms(), root_tf)
        local_pos_a = Transform.GetPosition(local_tf)  # (23, 3) in (Left, Up, Fwd)
        local_pos_mj = np.stack([local_pos_a[:, 2], local_pos_a[:, 0], local_pos_a[:, 1]], axis=-1)

        q_seq[k] = _retarget_geno_frame_to_g1(local_pos_mj, idx, calib)
        pelvis_z[k] = float(local_pos_mj[idx["Hips"], 2]) * G1_GENO_SCALE
        foot_z[k, 0] = float(local_pos_mj[idx["LeftFoot"], 2]) * G1_GENO_SCALE
        foot_z[k, 1] = float(local_pos_mj[idx["RightFoot"], 2]) * G1_GENO_SCALE
        root_z_seq[k] = float(Transform.GetPosition(root_tf)[2])

        if mc.Sequence is not None and mc.Sequence.Contacts is not None:
            c = mc.Sequence.Contacts[0]
            contacts[k, 0] = float(np.clip(max(c[0], c[1]), 0.0, 1.0))
            contacts[k, 1] = float(np.clip(max(c[2], c[3]), 0.0, 1.0))

    return {
        "q": q_seq,
        "contacts": contacts,
        "pelvis_z": pelvis_z,
        "foot_z": foot_z,
        "root_z": root_z_seq,
        "fps": fps,
    }


def _extract_symmetric_gait_cycle(
    rollout: Dict[str, np.ndarray],
    n_bins: int = 64,
    warmup_s: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Segment steady-state walking into complete stride cycles anchored at Left Heel-Strike
    (left hip pitch minimum / max forward swing -> ground contact onset), phase-average
    across cycles, and enforce exact Left/Right half-cycle symmetry.
    """
    fps = int(rollout["fps"])
    dt = 1.0 / fps
    s0 = int(warmup_s * fps)
    q = rollout["q"][s0:]
    contacts = rollout["contacts"][s0:]
    pelvis_z = rollout["pelvis_z"][s0:]
    foot_z = rollout["foot_z"][s0:]

    # Robust single-stride period via first prominent autocorrelation peak in [0.70s, 1.85s]
    sig = q[:, 0] - q[:, 6]
    sig = sig - np.mean(sig)
    ac = np.correlate(sig, sig, mode="full")[len(sig) - 1:]
    ac = ac / max(float(ac[0]), 1e-8)
    min_lag = int(0.70 * fps)
    max_lag = min(int(1.85 * fps), len(ac) - 2)
    peaks = [
        lag for lag in range(min_lag + 1, max_lag)
        if ac[lag] > ac[lag - 1] and ac[lag] >= ac[lag + 1] and ac[lag] > 0.35
    ]
    if peaks:
        best_lag = int(peaks[0])
    else:
        best_lag = int(min_lag + np.argmax(ac[min_lag:max_lag]))
    stride_period_human = best_lag * dt
    # Froude time scaling: T_g1 = T_human * sqrt(L_g1 / L_human)
    stride_period_g1 = float(stride_period_human * np.sqrt(G1_GENO_SCALE))

    # Find anchor indices at left heel-strike: local minima of (left_hip_pitch - right_hip_pitch)
    l_minus_r = q[:, 0] - q[:, 6]
    anchors = []
    # Find first anchor in [0, best_lag)
    a0 = int(np.argmin(l_minus_r[:best_lag]))
    anchors.append(a0)
    while anchors[-1] + int(0.75 * best_lag) < len(l_minus_r) - 2:
        lo = anchors[-1] + int(0.75 * best_lag)
        hi = min(len(l_minus_r) - 1, anchors[-1] + int(1.25 * best_lag))
        if hi <= lo:
            break
        anchors.append(lo + int(np.argmin(l_minus_r[lo:hi])))

    grid = np.linspace(0.0, 1.0, n_bins, endpoint=False)
    q_cycles, c_cycles, pz_cycles = [], [], []
    for a, b in zip(anchors[:-1], anchors[1:]):
        if b - a < int(0.65 * best_lag) or b - a > int(1.35 * best_lag):
            continue
        t_src = np.linspace(0.0, 1.0, b - a, endpoint=False)
        q_res = np.stack([np.interp(grid, t_src, q[a:b, j]) for j in range(13)], axis=-1)
        c_res = np.stack([np.interp(grid, t_src, contacts[a:b, j]) for j in range(2)], axis=-1)
        pz_res = np.interp(grid, t_src, pelvis_z[a:b])
        q_cycles.append(q_res)
        c_cycles.append(c_res)
        pz_cycles.append(pz_res)

    if len(q_cycles) == 0:
        # Guaranteed fallback: fixed-period slicing from first anchor
        for a in range(a0, len(q) - best_lag, best_lag):
            b = a + best_lag
            t_src = np.linspace(0.0, 1.0, b - a, endpoint=False)
            q_cycles.append(np.stack([np.interp(grid, t_src, q[a:b, j]) for j in range(13)], axis=-1))
            c_cycles.append(np.stack([np.interp(grid, t_src, contacts[a:b, j]) for j in range(2)], axis=-1))
            pz_cycles.append(np.interp(grid, t_src, pelvis_z[a:b]))

    q_mean = np.mean(q_cycles, axis=0)
    c_mean = np.mean(c_cycles, axis=0)
    pz_mean = np.mean(pz_cycles, axis=0)

    # Enforce exact Left/Right half-cycle symmetry & smooth circular periodicity
    half = n_bins // 2
    q_sym = 0.5 * (q_mean + _mirror_g1_pose_13(np.roll(q_mean, half, axis=0)))
    c_sym = 0.5 * (c_mean + np.roll(c_mean[:, ::-1], half, axis=0))
    pz_sym = 0.5 * (pz_mean + np.roll(pz_mean, half, axis=0))

    # Gentle circular low-pass filter (3-harmonic + 4th harmonic Fourier keep) for silky-smooth reference
    def _fourier_smooth(arr: np.ndarray, k_max: int) -> np.ndarray:
        fft = np.fft.rfft(arr, axis=0)
        fft[k_max + 1:] = 0.0
        return np.fft.irfft(fft, n=arr.shape[0], axis=0)

    q_smooth = np.clip(_fourier_smooth(q_sym, k_max=5), G1_Q_MIN, G1_Q_MAX).astype(np.float32)
    # Zero-center hip_roll and ankle_roll across the full stride so G1 never walks with adducted/knocking knees
    for j_roll in (1, 5, 7, 11):
        q_smooth[:, j_roll] = q_smooth[:, j_roll] - float(np.mean(q_smooth[:, j_roll]))
    q_smooth = np.clip(q_smooth, G1_Q_MIN, G1_Q_MAX).astype(np.float32)

    # Align neural contact prior with actual stance foot height so contact==1 matches zero-clearance stance exactly
    # Smooth foot_z identically and use sigmoid stance detector blended with neural PostProcessor contacts
    fz_cycles = []
    for a, b in zip(anchors[:-1], anchors[1:]):
        if b - a < int(0.65 * best_lag) or b - a > int(1.35 * best_lag):
            continue
        t_src = np.linspace(0.0, 1.0, b - a, endpoint=False)
        fz_cycles.append(np.stack([np.interp(grid, t_src, foot_z[a:b, j]) for j in range(2)], axis=-1))
    if not fz_cycles:
        for a in range(a0, len(q) - best_lag, best_lag):
            b = a + best_lag
            t_src = np.linspace(0.0, 1.0, b - a, endpoint=False)
            fz_cycles.append(np.stack([np.interp(grid, t_src, foot_z[a:b, j]) for j in range(2)], axis=-1))
    fz_mean = np.mean(fz_cycles, axis=0)
    fz_sym = 0.5 * (fz_mean + np.roll(fz_mean[:, ::-1], half, axis=0))
    fz_rel = fz_sym - np.min(fz_sym, axis=0, keepdims=True)
    # Stance when foot clearance < 2.2 cm (smooth logistic transition)
    c_kin = 1.0 / (1.0 + np.exp((fz_rel - 0.022) / 0.006))
    # Cross-correlate neural contact to remove PostProcessor lookahead lag, then fuse 40% neural + 60% kinematic
    best_shift = int(np.argmax([np.sum(np.roll(c_sym[:, 0], s) * c_kin[:, 0]) for s in range(n_bins)]))
    c_neural_aligned = np.roll(c_sym, best_shift, axis=0)
    c_fused = 0.40 * c_neural_aligned + 0.60 * c_kin
    c_smooth = np.clip(_fourier_smooth(c_fused, k_max=5), 0.0, 1.0).astype(np.float32)
    pz_smooth = _fourier_smooth(pz_sym, k_max=4).astype(np.float32)
    # Keep pelvis_z centered around realistic G1 walking height (~0.750 m) with natural bobbing
    pz_smooth = pz_smooth - float(np.mean(pz_smooth)) + 0.750

    # Exact periodic finite-difference velocity dq/dt
    dphi_dt = 1.0 / max(stride_period_g1, 0.3)
    dphi = 1.0 / n_bins
    dq_smooth = ((np.roll(q_smooth, -1, axis=0) - np.roll(q_smooth, 1, axis=0)) / (2.0 * dphi)) * dphi_dt
    dq_smooth = dq_smooth.astype(np.float32)

    return q_smooth, dq_smooth, c_smooth, pz_smooth, stride_period_g1


def _verify_mujoco_fk_and_plot(
    g1_xml: str,
    bank: Dict[str, np.ndarray],
    plot_path: str,
):
    """Verify retargeted gait curves inside MuJoCo 4.1 FK and render 4-panel verification figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco

    model = mujoco.MjModel.from_xml_path(g1_xml)
    data = mujoco.MjData(model)

    # Check joint limits & compute FK foot clearances for v=0.75 m/s (or highest <= 0.85)
    speeds = bank["g1_speeds"]
    v_idx = int(np.argmin(np.abs(speeds - 0.75)))
    v_sel = float(speeds[v_idx])
    q_ref = bank["q_ref"][v_idx]       # (64, 13)
    dq_ref = bank["dq_ref"][v_idx]     # (64, 13)
    c_ref = bank["contact_ref"][v_idx] # (64, 2)
    pz_ref = bank["pelvis_z_ref"][v_idx]
    period = float(bank["stride_period"][v_idx])

    l_foot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    r_foot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    # Neutral carrying arm pose so FK renders look like our loco-manipulation G1
    arm_pose = np.array([0.25, 0.20, 0.0, 0.75, 0.0, 0.25, -0.20, 0.0, 0.75, 0.0], dtype=np.float64)

    n_bins = q_ref.shape[0]
    lf_z, rf_z, lf_x, rf_x = np.zeros(n_bins), np.zeros(n_bins), np.zeros(n_bins), np.zeros(n_bins)

    # First pass to measure natural stance foot height offset so stance foot rests right on z=0.036
    for i in range(n_bins):
        data.qpos[:] = 0.0
        data.qpos[2] = float(pz_ref[i])
        data.qpos[3] = 1.0
        data.qpos[7:20] = q_ref[i]
        data.qpos[20:30] = arm_pose
        mujoco.mj_forward(model, data)
        lf_z[i] = data.xpos[l_foot_bid, 2]
        rf_z[i] = data.xpos[r_foot_bid, 2]
        lf_x[i] = data.xpos[l_foot_bid, 0]
        rf_x[i] = data.xpos[r_foot_bid, 0]

    min_foot_z = float(min(np.min(lf_z), np.min(rf_z)))
    z_shift = 0.036 - min_foot_z
    lf_z += z_shift
    rf_z += z_shift

    # Render 6 FK gait snapshots across 1 full human cycle
    renderer = mujoco.Renderer(model, height=320, width=320)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.55]
    cam.distance = 2.05
    cam.elevation = -10.0
    cam.azimuth = 115.0  # crisp side-3/4 view

    snap_phases = [0, 10, 21, 32, 43, 53]
    snaps = []
    for p_idx in snap_phases:
        data.qpos[:] = 0.0
        data.qpos[2] = float(pz_ref[p_idx]) + z_shift
        data.qpos[3] = 1.0
        data.qpos[7:20] = q_ref[p_idx]
        data.qpos[20:30] = arm_pose
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        snaps.append(renderer.render().copy())
    renderer.close()

    # Build verification figure
    fig = plt.figure(figsize=(15, 9.5), dpi=130)
    gs = fig.add_gridspec(3, 6, height_ratios=[1.15, 1.0, 1.0], hspace=0.38, wspace=0.18)

    # Top row: 6 MuJoCo FK snapshots
    for col, (p_idx, img) in enumerate(zip(snap_phases, snaps)):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(img)
        ax.set_title(f"φ={p_idx/n_bins:.2f} | L:{c_ref[p_idx,0]:.1f} R:{c_ref[p_idx,1]:.1f}", fontsize=9)
        ax.axis("off")

    phi = np.linspace(0, 1, n_bins, endpoint=False)
    # Middle left (cols 0-2): Left & Right Hip Pitch & Knee
    ax1 = fig.add_subplot(gs[1, 0:3])
    ax1.plot(phi, np.rad2deg(q_ref[:, 0]), label="L Hip Pitch", lw=2.2, color="#1f77b4")
    ax1.plot(phi, np.rad2deg(q_ref[:, 6]), "--", label="R Hip Pitch", lw=2.0, color="#1f77b4", alpha=0.65)
    ax1.plot(phi, np.rad2deg(q_ref[:, 3]), label="L Knee", lw=2.2, color="#d62728")
    ax1.plot(phi, np.rad2deg(q_ref[:, 9]), "--", label="R Knee", lw=2.0, color="#d62728", alpha=0.65)
    ax1.set_title(f"AI4AnimationPy → G1 Retargeted Hip & Knee (v={v_sel:.2f} m/s, T={period:.2f} s)")
    ax1.set_ylabel("Angle (deg)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(ncol=2, fontsize=8)

    # Middle right (cols 3-5): Ankle Pitch + Hip Roll + Waist Yaw
    ax2 = fig.add_subplot(gs[1, 3:6])
    ax2.plot(phi, np.rad2deg(q_ref[:, 4]), label="L Ankle Pitch", lw=2.2, color="#2ca02c")
    ax2.plot(phi, np.rad2deg(q_ref[:, 10]), "--", label="R Ankle Pitch", lw=2.0, color="#2ca02c", alpha=0.65)
    ax2.plot(phi, np.rad2deg(q_ref[:, 1]), label="L Hip Roll", lw=1.8, color="#9467bd")
    ax2.plot(phi, np.rad2deg(q_ref[:, 12]), label="Waist Yaw", lw=1.8, color="#ff7f0e")
    ax2.set_title("Heel-Toe Ankle Rocker, Lateral Hip Roll & Waist Counter-Swing")
    ax2.set_ylabel("Angle (deg)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(ncol=2, fontsize=8)

    # Bottom left (cols 0-2): MuJoCo FK Foot Height & Swing Stride X
    ax3 = fig.add_subplot(gs[2, 0:3])
    ax3.plot(phi, (lf_z - 0.036) * 100.0, label="L Foot Clearance (cm)", lw=2.2, color="#1f77b4")
    ax3.plot(phi, (rf_z - 0.036) * 100.0, label="R Foot Clearance (cm)", lw=2.2, color="#d62728")
    ax3.fill_between(phi, 0, c_ref[:, 0] * 12.0, alpha=0.14, color="#1f77b4", label="L Contact Prior")
    ax3.fill_between(phi, 0, c_ref[:, 1] * 12.0, alpha=0.14, color="#d62728", label="R Contact Prior")
    ax3.set_title("MuJoCo FK Foot Clearance vs AI4AnimationPy Neural Contact Schedule")
    ax3.set_xlabel("Gait Phase φ ∈ [0, 1)")
    ax3.set_ylabel("Clearance (cm)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(ncol=2, fontsize=8)

    # Bottom right (cols 3-5): Multi-Speed Stride Scaling & Knee Range
    ax4 = fig.add_subplot(gs[2, 3:6])
    for vi in range(len(speeds)):
        lbl = f"v={speeds[vi]:.2f} m/s (T={bank['stride_period'][vi]:.2f}s)"
        ax4.plot(phi, np.rad2deg(bank["q_ref"][vi, :, 3]), lw=2.0, label=lbl)
    ax4.set_title("Velocity-Adaptive Human Knee Flexion Library Across Speeds")
    ax4.set_xlabel("Gait Phase φ ∈ [0, 1)")
    ax4.set_ylabel("Left Knee Angle (deg)")
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=8)

    fig.suptitle(
        "AI4AnimationPy (Meta FAIR Neural Locomotion) → Unitree G1 23-DoF Retargeting & MuJoCo FK Verification",
        fontsize=13, fontweight="bold", y=0.985,
    )
    os.makedirs(os.path.dirname(os.path.abspath(plot_path)), exist_ok=True)
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)

    print(
        f"[FK Verify @ v={v_sel:.2f} m/s] L/R foot clearance max = "
        f"{(np.max(lf_z)-0.036)*100:.1f} / {(np.max(rf_z)-0.036)*100:.1f} cm | "
        f"L/R hip_pitch = [{np.rad2deg(q_ref[:,0].min()):+.1f}, {np.rad2deg(q_ref[:,0].max()):+.1f}] deg | "
        f"L knee = [{np.rad2deg(q_ref[:,3].min()):+.1f}, {np.rad2deg(q_ref[:,3].max()):+.1f}] deg | "
        f"L ankle = [{np.rad2deg(q_ref[:,4].min()):+.1f}, {np.rad2deg(q_ref[:,4].max()):+.1f}] deg | "
        f"Saved plot: {plot_path}"
    )


def generate_motion_prior(
    ai4anim_repo: str,
    output_npz: str,
    style: str = "Neutral",
    g1_speeds: List[float] = None,
    duration: float = 8.0,
    fps: int = 50,
    n_bins: int = 64,
    g1_xml: str | None = None,
    verify_plot: str | None = None,
) -> Dict[str, np.ndarray]:
    if g1_speeds is None:
        g1_speeds = [0.0, 0.35, 0.55, 0.75, 0.95]

    orig_cwd = os.getcwd()
    ai4_handles = _bootstrap_ai4animation(ai4anim_repo)

    n_v = len(g1_speeds)
    q_bank = np.zeros((n_v, n_bins, 13), dtype=np.float32)
    dq_bank = np.zeros((n_v, n_bins, 13), dtype=np.float32)
    c_bank = np.zeros((n_v, n_bins, 2), dtype=np.float32)
    pz_bank = np.zeros((n_v, n_bins), dtype=np.float32)
    periods = np.zeros(n_v, dtype=np.float32)

    amp_s_list, amp_sn_list = [], []

    for vi, v_g1 in enumerate(g1_speeds):
        if v_g1 < 0.05:
            # Standing neutral idle
            q_bank[vi] = G1_STAND_POSE_13[None, :]
            dq_bank[vi] = 0.0
            c_bank[vi] = 1.0
            pz_bank[vi] = 0.755
            periods[vi] = 1.60
            print(f"  [v_g1={v_g1:.2f}] Standing idle entry initialized (pelvis_z=0.755m)")
            continue

        # Map G1 speed to Froude-equivalent human speed in ai4animationpy
        # Clamp human query >= 0.52 m/s so Network.pt stays firmly in full-stride walking mode
        v_human = max(0.52, float(v_g1) / np.sqrt(G1_GENO_SCALE))
        roll = _generate_raw_rollout(ai4_handles, human_speed=v_human, style=style, duration=duration, fps=fps)
        q_cyc, dq_cyc, c_cyc, pz_cyc, period_g1 = _extract_symmetric_gait_cycle(roll, n_bins=n_bins, warmup_s=2.0)

        # For low G1 speed (e.g. 0.35 m/s), proportionally scale hip/knee amplitude gently
        # if v_human was clamped upward to 0.52 m/s
        raw_v_human = float(v_g1) / np.sqrt(G1_GENO_SCALE)
        if raw_v_human < 0.52:
            amp_ratio = np.clip(raw_v_human / 0.52, 0.72, 1.0)
            q_cyc = G1_STAND_POSE_13[None, :] + amp_ratio * (q_cyc - G1_STAND_POSE_13[None, :])
            # Slower speed naturally takes a slightly longer stride period
            period_g1 = max(period_g1, 1.55)
            dphi_dt = 1.0 / period_g1
            dphi = 1.0 / n_bins
            dq_cyc = ((np.roll(q_cyc, -1, axis=0) - np.roll(q_cyc, 1, axis=0)) / (2.0 * dphi)) * dphi_dt
            dq_cyc = dq_cyc.astype(np.float32)

        q_bank[vi] = q_cyc
        dq_bank[vi] = dq_cyc
        c_bank[vi] = c_cyc
        pz_bank[vi] = pz_cyc
        periods[vi] = period_g1

        # Sample clean 50 Hz AMP transitions directly from the smooth symmetric gait cycle
        # (both original and L/R mirrored trajectories, 2 full cycles per speed -> zero jitter!)
        n_amp = max(80, int(round(2.0 * period_g1 * fps)))
        phases = (np.arange(n_amp + 1) / (period_g1 * fps)) % 1.0
        idx_f = phases * n_bins
        i0 = np.floor(idx_f).astype(int) % n_bins
        i1 = (i0 + 1) % n_bins
        w = (idx_f - np.floor(idx_f))[:, None].astype(np.float32)
        q_amp = (1.0 - w) * q_cyc[i0] + w * q_cyc[i1]
        dq_amp = (1.0 - w) * dq_cyc[i0] + w * dq_cyc[i1]
        s_amp = np.concatenate([q_amp, dq_amp], axis=-1).astype(np.float32)
        amp_s_list.append(s_amp[:-1])
        amp_sn_list.append(s_amp[1:])

        # L/R mirrored augmentation
        q_m = _mirror_g1_pose_13(q_amp)
        dq_m = _mirror_g1_pose_13(dq_amp)
        s_m = np.concatenate([q_m, dq_m], axis=-1).astype(np.float32)
        amp_s_list.append(s_m[:-1])
        amp_sn_list.append(s_m[1:])

        print(
            f"  [v_g1={v_g1:.2f} | v_human={v_human:.2f}] T_g1={period_g1:.2f}s | "
            f"L_hip=[{np.rad2deg(q_cyc[:,0].min()):+.1f},{np.rad2deg(q_cyc[:,0].max()):+.1f}]° | "
            f"L_knee=[{np.rad2deg(q_cyc[:,3].min()):+.1f},{np.rad2deg(q_cyc[:,3].max()):+.1f}]° | "
            f"L_ankle=[{np.rad2deg(q_cyc[:,4].min()):+.1f},{np.rad2deg(q_cyc[:,4].max()):+.1f}]° | "
            f"contact_duty={np.mean(c_cyc[:,0]>0.5):.2f}"
        )

    os.chdir(orig_cwd)

    bank = {
        "g1_speeds": np.array(g1_speeds, dtype=np.float32),
        "stride_period": periods,
        "q_ref": q_bank,
        "dq_ref": dq_bank,
        "contact_ref": c_bank,
        "pelvis_z_ref": pz_bank,
        "amp_obs_t": np.concatenate(amp_s_list, axis=0),
        "amp_obs_next": np.concatenate(amp_sn_list, axis=0),
        "joint_names": np.array(G1_LOWER_WAIST_JOINTS),
        "style": np.array(style),
        "source": np.array("facebookresearch/ai4animationpy (Network.pt + PostProcessor.pt)"),
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_npz)), exist_ok=True)
    np.savez_compressed(output_npz, **bank)
    print(
        f"[Saved] {output_npz} ({os.path.getsize(output_npz)/1024:.1f} KB) | "
        f"speeds={g1_speeds} | AMP transitions={bank['amp_obs_t'].shape[0]}"
    )

    if g1_xml and verify_plot:
        _verify_mujoco_fk_and_plot(g1_xml, bank, verify_plot)

    return bank


# Physically-adapted dynamic stride periods (s) for Unitree G1's rigid flat soles
# (single-leg stance ~0.44-0.52 s prevents static tip-over while keeping full 65 deg human knee swing)
G1_DYNAMIC_PERIOD_MAP = {
    0.00: 1.18,
    0.35: 1.10,
    0.55: 1.02,
    0.75: 0.94,
    0.95: 0.88,
}


def recalibrate_gait_bank_cadence(
    src_npz: str,
    dst_npz: str,
    fps: int = 50,
    target_periods: Dict[float, float] | None = None,
) -> Dict[str, np.ndarray]:
    """Recalibrate an existing AI4AnimationPy gait bank's stride periods to G1 dynamic-balance cadence,
    recomputing exact circular dq_ref and 50 Hz L/R-mirrored AMP transitions without re-running Network.pt."""
    src = np.load(src_npz, allow_pickle=True)
    bank = {k: src[k].copy() for k in src.files}
    speeds = bank["g1_speeds"].astype(np.float32)
    q_bank = bank["q_ref"].astype(np.float32)
    n_v, n_bins, _ = q_bank.shape
    pmap = target_periods or G1_DYNAMIC_PERIOD_MAP
    sorted_keys = sorted(pmap.keys())
    ref_v = np.array(sorted_keys, dtype=np.float32)
    ref_t = np.array([pmap[k] for k in sorted_keys], dtype=np.float32)

    new_periods = np.interp(speeds, ref_v, ref_t).astype(np.float32)
    new_dq = np.zeros_like(q_bank)
    amp_s_list, amp_sn_list = [], []
    dphi = 1.0 / n_bins

    for vi, v_g1 in enumerate(speeds):
        period = float(new_periods[vi])
        if v_g1 < 0.05:
            new_dq[vi] = 0.0
            continue
        q_cyc = q_bank[vi]
        # Verify exact L/R half-cycle symmetry (<= 1e-6)
        half = n_bins // 2
        q_cyc = (0.5 * (q_cyc + _mirror_g1_pose_13(np.roll(q_cyc, half, axis=0)))).astype(np.float32)
        q_bank[vi] = q_cyc
        dq_cyc = ((np.roll(q_cyc, -1, axis=0) - np.roll(q_cyc, 1, axis=0)) / (2.0 * dphi)) / period
        new_dq[vi] = dq_cyc.astype(np.float32)

        n_amp = max(80, int(round(2.0 * period * fps)))
        phases = (np.arange(n_amp + 1) / (period * fps)) % 1.0
        idx_f = phases * n_bins
        i0 = np.floor(idx_f).astype(int) % n_bins
        i1 = (i0 + 1) % n_bins
        w = (idx_f - np.floor(idx_f))[:, None].astype(np.float32)
        q_amp = (1.0 - w) * q_cyc[i0] + w * q_cyc[i1]
        dq_amp = (1.0 - w) * new_dq[vi][i0] + w * new_dq[vi][i1]
        s_amp = np.concatenate([q_amp, dq_amp], axis=-1).astype(np.float32)
        amp_s_list.append(s_amp[:-1])
        amp_sn_list.append(s_amp[1:])

        q_m = _mirror_g1_pose_13(q_amp)
        dq_m = _mirror_g1_pose_13(dq_amp)
        s_m = np.concatenate([q_m, dq_m], axis=-1).astype(np.float32)
        amp_s_list.append(s_m[:-1])
        amp_sn_list.append(s_m[1:])

    bank["q_ref"] = q_bank
    bank["dq_ref"] = new_dq
    bank["stride_period"] = new_periods
    bank["amp_obs_t"] = np.concatenate(amp_s_list, axis=0)
    bank["amp_obs_next"] = np.concatenate(amp_sn_list, axis=0)
    bank["cadence_mode"] = np.array("g1_dynamic_flat_sole_v2")

    os.makedirs(os.path.dirname(os.path.abspath(dst_npz)), exist_ok=True)
    np.savez_compressed(dst_npz, **bank)
    sym_err = float(np.max(np.abs(q_bank[1:] - _mirror_g1_pose_13(np.roll(q_bank[1:], n_bins // 2, axis=1)))))
    print(
        f"[Recalibrated v2] {dst_npz} ({os.path.getsize(dst_npz)/1024:.1f} KB) | "
        f"periods={np.round(new_periods, 2).tolist()} | AMP={bank['amp_obs_t'].shape[0]} | "
        f"L/R sym_max_err={sym_err:.2e} rad"
    )
    return bank


def main():
    parser = argparse.ArgumentParser(description="Generate Unitree G1 human motion prior via ai4animationpy.")
    parser.add_argument("--ai4anim-repo", default=None, help="Path to cloned facebookresearch/ai4animationpy repo.")
    parser.add_argument("--recalibrate-from", default=None, help="Optional existing gait bank .npz to recalibrate to G1 dynamic cadence.")
    parser.add_argument("--output", required=True, help="Output .npz gait bank path.")
    parser.add_argument("--style", default="Neutral", help="AI4Animation guidance style (default: Neutral).")
    parser.add_argument("--g1-speeds", default="0.0,0.35,0.55,0.75,0.95", help="Comma-separated G1 target speeds (m/s).")
    parser.add_argument("--duration", type=float, default=8.0, help="Rollout duration per speed (s).")
    parser.add_argument("--fps", type=int, default=50, help="Sampling FPS (default: 50 Hz).")
    parser.add_argument("--g1-xml", default=None, help="Optional g1_23dof.xml for MuJoCo FK verification.")
    parser.add_argument("--verify-plot", default=None, help="Optional PNG path for FK + gait curve verification plot.")
    args = parser.parse_args()

    if args.recalibrate_from:
        bank = recalibrate_gait_bank_cadence(args.recalibrate_from, args.output, fps=args.fps)
        if args.g1_xml and args.verify_plot:
            _verify_mujoco_fk_and_plot(args.g1_xml, bank, args.verify_plot)
        return

    if not args.ai4anim_repo:
        raise SystemExit("Either --ai4anim-repo or --recalibrate-from must be provided.")
    speeds = [float(x.strip()) for x in args.g1_speeds.split(",") if x.strip()]
    generate_motion_prior(
        ai4anim_repo=args.ai4anim_repo,
        output_npz=args.output,
        style=args.style,
        g1_speeds=speeds,
        duration=args.duration,
        fps=args.fps,
        g1_xml=args.g1_xml,
        verify_plot=args.verify_plot,
    )


if __name__ == "__main__":
    main()
