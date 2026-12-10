"""Native MuJoCo Warp 4.1.0 GPU RL Environment for Human-Like Unitree G1 23-DoF
Whole-Body Dual-Arm Loco-Manipulation Driven by Meta FAIR's AI4AnimationPy Motion Prior.

Upgrades over Week 5 baseline (g1_23dof_mjwarp_locomanip_env.py):
  1. Velocity-adaptive AI4AnimationPy human gait bank (q_ref, dq_ref, contact_ref,
     pelvis_z_ref, stride_period) continuously interpolated in (speed, phase) on GPU.
  2. DeepMimic reference imitation rewards + Reference State Initialization (50% RSI).
  3. Online GPU AMP (Adversarial Motion Prior) LSGAN + R1-GP style discriminator trained
     against 50 Hz AI4AnimationPy retargeted human transitions (s_t, s_{t+1}).
  4. Anti-trembling ("de-chatter") control stack: EMA low-pass action filter (alpha=0.65)
     + 2nd-order action-jerk penalty ||a_t - 2a_{t-1} + a_{t-2}||^2 + strengthened
     1st-order action-rate and joint-acceleration penalties.
  5. Retains full Week 5 whole-body loco-manipulation specs: 1.0 kg physical dual-hand
     payload (0.6-1.4 kg DR), 3D dual-hand target tracking, parcel leveling, CoM
     compensation, and random +/-0.35 m/s external pelvis pushes.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn as nn
import warp as wp
from tensordict import TensorDict

from g1_23dof_mjwarp_locomanip_env import (
    EE_TARGET_Y_HALF,
    EE_X_NOMINAL,
    EE_Z_NOMINAL,
    G1_LOCOMANIP_ACTION_SCALE,
    G1_LOCOMANIP_DEFAULT_ANGLES,
    PAYLOAD_MASS_PER_HAND_KG,
    build_g1_locomanip_mjcf_model,
    quat_rotate_inv_torch,
)
from g1_23dof_utils import G1_23DOF_JOINT_NAMES

# EMA low-pass filter factor (shared identically between V100 train/eval and Mac MuJoCo sim)
ACTION_EMA_ALPHA = 0.65


class AMPStyleDiscriminator(nn.Module):
    """Lightweight GPU LSGAN + R1 Gradient-Penalty AMP style discriminator on (s_t, s_{t+1})."""

    def __init__(self, state_dim: int = 26, hidden_dims: tuple[int, int] = (256, 128)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim * 2, hidden_dims[0]),
            nn.ELU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ELU(),
            nn.Linear(hidden_dims[1], 1),
        )

    def forward(self, s_t: torch.Tensor, s_next: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([s_t, s_next], dim=-1)).squeeze(-1)


def get_default_humanlike_locomanip_cfg(gait_bank_path: str | Path) -> dict[str, Any]:
    return {
        "gait_bank_path": str(gait_bank_path),
        "num_actions": 23,
        "num_obs": 88,              # Identical obs layout to Week 5 baseline for clean portability
        "num_privileged_obs": 97,
        "dt": 0.02,
        "substeps": 4,
        "episode_length_s": 20.0,
        "loco_resampling_time_s": 5.0,
        "ee_resampling_time_s": 3.5,
        "clip_actions": 100.0,
        "action_ema_alpha": ACTION_EMA_ALPHA,
        "base_init_height": 0.78,
        "rsi_prob": 0.50,           # 50% Reference State Init + 50% standing init
        "simulate_action_latency": True,
        "add_obs_noise": True,
        "enable_amp_training": True,
        "amp_update_interval": 24,  # Update AMP discriminator once per PPO rollout
        "amp_grad_steps": 2,
        "amp_batch_size": 512,
        "amp_lr": 1.5e-4,
        "amp_r1_gp_weight": 5.0,
        "push_interval_s": 4.5,
        "max_push_vel_xy": 0.35,
        "payload_dr_extra_n_per_hand": 2.0,  # 0.6 kg to 1.4 kg effective payload DR
        "command_ranges": {
            "lin_vel_x": [0.30, 0.85],
            "lin_vel_y": [-0.15, 0.15],
            "ang_vel_z": [-0.30, 0.30],
            "ee_x": [0.22, 0.40],
            "ee_z": [-0.08, 0.24],
        },
        "obs_scales": {
            "lin_vel": 2.0,
            "ang_vel": 0.25,
            "dof_pos": 1.0,
            "dof_vel": 0.05,
            "ee_cmd": 5.0,
            "ee_err": 3.0,
        },
        "reward_scales": {
            # Core locomotion & survival
            "tracking_lin_vel": 4.5,
            "tracking_ang_vel": 3.0,
            "alive": 0.50,
            # AI4AnimationPy Human Motion Prior (DeepMimic + AMP)
            "imitation_leg_pos": 3.4,
            "imitation_leg_vel": 1.0,
            "imitation_contact": 0.90,
            "imitation_pelvis_z": 0.85,
            "amp_style": 1.25,
            # Whole-body dual-arm 3D carrying & CoM compensation
            "ee_pos_coarse": 2.2,
            "ee_pos_fine": 2.4,
            "ee_parcel_level": 1.2,
            "wrist_roll_reg": -0.30,
            "arm_vel": -2.0e-3,
            # Anti-trembling ("de-chatter") & biomechanical posture
            "action_rate": -0.025,
            "action_jerk": -0.015,
            "dof_acc": -3.0e-7,
            "dof_vel": -1.2e-3,
            "orientation": -2.5,
            "lin_vel_z": -1.5,
            "ang_vel_xy": -0.06,
            "feet_clearance_safety": -0.5,
            "dof_pos_limits": -5.0,
        },
    }


class G1HumanLikeLocoManipEnv:
    """Native mujoco_warp 4.1.0 GPU RL environment with AI4AnimationPy human motion prior + AMP."""

    def __init__(
        self,
        mjcf_path: str | Path,
        gait_bank_path: str | Path,
        num_envs: int = 2048,
        cfg: dict[str, Any] | None = None,
        device: str = "cuda",
    ) -> None:
        self.cfg = get_default_humanlike_locomanip_cfg(gait_bank_path) if cfg is None else cfg
        self.num_envs = num_envs
        self.num_actions = int(self.cfg["num_actions"])
        self.num_obs = int(self.cfg["num_obs"])
        self.num_privileged_obs = int(self.cfg["num_privileged_obs"])
        self.dt = float(self.cfg["dt"])
        self.substeps = int(self.cfg["substeps"])
        self.max_episode_length = math.ceil(float(self.cfg["episode_length_s"]) / self.dt)
        self.ema_alpha = float(self.cfg.get("action_ema_alpha", ACTION_EMA_ALPHA))
        self.device = torch.device(device)

        # ---- Load AI4AnimationPy velocity-indexed human gait bank onto GPU ----
        bank = np.load(str(gait_bank_path), allow_pickle=True)
        self.bank_speeds = torch.tensor(bank["g1_speeds"], device=self.device, dtype=torch.float32)          # (V,)
        self.bank_periods = torch.tensor(bank["stride_period"], device=self.device, dtype=torch.float32)     # (V,)
        self.bank_q_ref = torch.tensor(bank["q_ref"], device=self.device, dtype=torch.float32)               # (V, P, 13)
        self.bank_dq_ref = torch.tensor(bank["dq_ref"], device=self.device, dtype=torch.float32)             # (V, P, 13)
        self.bank_contact_ref = torch.tensor(bank["contact_ref"], device=self.device, dtype=torch.float32)   # (V, P, 2)
        self.bank_pelvis_z_ref = torch.tensor(bank["pelvis_z_ref"], device=self.device, dtype=torch.float32) # (V, P)
        self.n_phase_bins = int(self.bank_q_ref.shape[1])

        # AMP expert 50 Hz transitions (scaled: q_leg13 * 1.0, dq_leg13 * 0.1)
        exp_t = torch.tensor(bank["amp_obs_t"], device=self.device, dtype=torch.float32)
        exp_n = torch.tensor(bank["amp_obs_next"], device=self.device, dtype=torch.float32)
        amp_scale = torch.cat([
            torch.ones(13, device=self.device, dtype=torch.float32),
            torch.full((13,), 0.10, device=self.device, dtype=torch.float32),
        ])
        self.amp_state_scale = amp_scale
        self.amp_expert_t = exp_t * amp_scale
        self.amp_expert_next = exp_n * amp_scale

        # Online AMP Style Discriminator
        self.enable_amp = bool(self.cfg.get("enable_amp_training", True))
        self.amp_disc = AMPStyleDiscriminator(state_dim=26, hidden_dims=(256, 128)).to(self.device)
        self.amp_opt = torch.optim.Adam(self.amp_disc.parameters(), lr=float(self.cfg.get("amp_lr", 1.5e-4)))
        self.amp_policy_buf_t: list[torch.Tensor] = []
        self.amp_policy_buf_next: list[torch.Tensor] = []
        self.amp_last_metrics = {
            "disc_loss": 0.0,
            "expert_score": 0.0,
            "policy_score": 0.0,
            "style_rew": 0.0,
        }

        # Joint-specific imitation weights (emphasize sagittal human hip/knee/ankle; allow hip_roll/yaw balance)
        self.leg_imitation_weights = torch.tensor(
            [1.5, 0.45, 0.45, 1.6, 1.2, 0.45, 1.5, 0.45, 0.45, 1.6, 1.2, 0.45, 0.5],
            device=self.device,
            dtype=torch.float32,
        )

        # ---- Build MuJoCo Warp 4.1.0 physics ----
        wp.init()
        self.mj_model, self.mj_data = build_g1_locomanip_mjcf_model(
            mjcf_path, payload_mass_per_hand=PAYLOAD_MASS_PER_HAND_KG
        )
        self.m_gpu = mjw.put_model(self.mj_model)
        if hasattr(self.m_gpu, "opt") and hasattr(self.m_gpu.opt, "warn_overflow"):
            self.m_gpu.opt.warn_overflow = 0
        self.d_gpu = mjw.put_data(self.mj_model, self.mj_data, nworld=num_envs, nconmax=24, njmax=64)

        self.qpos_t = wp.to_torch(self.d_gpu.qpos)                 # (N, 30)
        self.qvel_t = wp.to_torch(self.d_gpu.qvel)                 # (N, 29)
        self.ctrl_t = wp.to_torch(self.d_gpu.ctrl)                 # (N, 23)
        self.xpos_t = wp.to_torch(self.d_gpu.xpos)                 # (N, nbody, 3)
        self.xquat_t = wp.to_torch(self.d_gpu.xquat)               # (N, nbody, 4)
        self.xfrc_t = wp.to_torch(self.d_gpu.xfrc_applied)         # (N, nbody, 6)

        self.torso_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.left_foot_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.right_foot_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.left_palm_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_palm_load")
        self.right_palm_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_palm_load")

        # Soft joint limits (90% inner envelope)
        lows, highs = [], []
        for jname in G1_23DOF_JOINT_NAMES:
            jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            lo, hi = self.mj_model.jnt_range[jid]
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo) * 0.9
            lows.append(mid - half)
            highs.append(mid + half)
        self.dof_pos_limits_low = torch.tensor(lows, device=self.device, dtype=torch.float32)
        self.dof_pos_limits_high = torch.tensor(highs, device=self.device, dtype=torch.float32)

        self.default_dof_pos = torch.tensor(G1_LOCOMANIP_DEFAULT_ANGLES, device=self.device, dtype=torch.float32)
        self.action_scale = torch.tensor(G1_LOCOMANIP_ACTION_SCALE, device=self.device, dtype=torch.float32)
        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=torch.float32).repeat(num_envs, 1)

        # ---- State & history buffers ----
        self.obs_buf = torch.zeros((num_envs, self.num_obs), device=self.device)
        self.priv_obs_buf = torch.zeros((num_envs, self.num_privileged_obs), device=self.device)
        self.rew_buf = torch.zeros((num_envs,), device=self.device)
        self.reset_buf = torch.ones((num_envs,), device=self.device, dtype=torch.bool)
        self.episode_length_buf = torch.zeros((num_envs,), device=self.device, dtype=torch.long)

        # 5D command: [vx, vy, wz, ee_x, ee_z]
        self.commands = torch.zeros((num_envs, 5), device=self.device)
        self.actions = torch.zeros((num_envs, self.num_actions), device=self.device)
        self.filtered_actions = torch.zeros_like(self.actions)
        self.last_filtered_actions = torch.zeros_like(self.actions)
        self.last_actions = torch.zeros_like(self.actions)
        self.last_last_actions = torch.zeros_like(self.actions)
        self.last_dof_vel = torch.zeros((num_envs, self.num_actions), device=self.device)
        self.prev_amp_state = torch.zeros((num_envs, 26), device=self.device)
        self.cur_amp_state = torch.zeros((num_envs, 26), device=self.device)

        self.base_pos = torch.zeros((num_envs, 3), device=self.device)
        self.base_quat = torch.zeros((num_envs, 4), device=self.device)
        self.base_lin_vel = torch.zeros((num_envs, 3), device=self.device)
        self.base_ang_vel = torch.zeros((num_envs, 3), device=self.device)
        self.projected_gravity = torch.zeros((num_envs, 3), device=self.device)
        self.dof_pos = torch.zeros((num_envs, self.num_actions), device=self.device)
        self.dof_vel = torch.zeros((num_envs, self.num_actions), device=self.device)
        self.feet_pos = torch.zeros((num_envs, 2, 3), device=self.device)

        # Continuous velocity-adaptive phase & interpolated AI4AnimationPy references
        self.phase = torch.zeros((num_envs,), device=self.device)
        self.cur_stride_period = torch.full((num_envs,), 1.35, device=self.device)
        self.ref_q = torch.zeros((num_envs, 13), device=self.device)
        self.ref_dq = torch.zeros((num_envs, 13), device=self.device)
        self.ref_contact = torch.ones((num_envs, 2), device=self.device)
        self.ref_pelvis_z = torch.full((num_envs,), 0.750, device=self.device)

        # Dual-hand end-effector buffers
        self.left_palm_torso = torch.zeros((num_envs, 3), device=self.device)
        self.right_palm_torso = torch.zeros((num_envs, 3), device=self.device)
        self.left_target_torso = torch.zeros((num_envs, 3), device=self.device)
        self.right_target_torso = torch.zeros((num_envs, 3), device=self.device)
        self.ee_err_left = torch.zeros((num_envs, 3), device=self.device)
        self.ee_err_right = torch.zeros((num_envs, 3), device=self.device)
        self.ee_err_norm = torch.zeros((num_envs,), device=self.device)
        self.parcel_tilt_deg = torch.zeros((num_envs,), device=self.device)
        self.payload_extra_fz = torch.zeros((num_envs,), device=self.device)

        # Smoothness & human-fidelity running accumulators
        self.ep_leg_q_rmse = torch.zeros((num_envs,), device=self.device)
        self.ep_act_jerk = torch.zeros((num_envs,), device=self.device)

        s = self.cfg["obs_scales"]
        self.loco_cmd_scale = torch.tensor([s["lin_vel"], s["lin_vel"], s["ang_vel"]], device=self.device)
        self.noise_vec = torch.zeros((self.num_obs,), device=self.device)
        self.noise_vec[0:3] = 0.2 * s["ang_vel"]
        self.noise_vec[3:6] = 0.05
        self.noise_vec[11 : 11 + 23] = 0.01 * s["dof_pos"]
        self.noise_vec[11 + 23 : 11 + 46] = 1.5 * s["dof_vel"]
        self.noise_vec[82:88] = 0.005 * s["ee_err"]

        self.reward_scales = {k: float(v) * self.dt for k, v in self.cfg["reward_scales"].items()}
        self.reward_functions = {name: getattr(self, f"_reward_{name}") for name in self.reward_scales}
        self.episode_sums = {name: torch.zeros((num_envs,), device=self.device) for name in self.reward_scales}

        self.step_counter = 0
        self.extras: dict[str, Any] = {}
        self.reset()

    # ----------------- AI4AnimationPy Bilinear Gait Bank Query -----------------
    def _query_gait_bank(
        self, speed: torch.Tensor, phase: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Continuously interpolate (q_ref, dq_ref, contact_ref, pelvis_z_ref, period) on GPU."""
        v_min = self.bank_speeds[0]
        v_max = self.bank_speeds[-1]
        v_clamped = torch.clamp(speed, v_min, v_max)

        # Find upper bracket index in bank_speeds (V=5)
        n_v = self.bank_speeds.shape[0]
        idx_hi = torch.searchsorted(self.bank_speeds, v_clamped, right=False).clamp(1, n_v - 1)
        idx_lo = idx_hi - 1
        v_lo = self.bank_speeds[idx_lo]
        v_hi = self.bank_speeds[idx_hi]
        wv = ((v_clamped - v_lo) / torch.clamp(v_hi - v_lo, min=1e-6))

        # Circular phase interpolation across P=64 bins
        p_f = (phase % 1.0) * self.n_phase_bins
        p0 = torch.floor(p_f).long() % self.n_phase_bins
        p1 = (p0 + 1) % self.n_phase_bins
        wp_ = p_f - torch.floor(p_f)

        period = (1.0 - wv) * self.bank_periods[idx_lo] + wv * self.bank_periods[idx_hi]

        def _interp_3d(table: torch.Tensor) -> torch.Tensor:
            q00 = table[idx_lo, p0]
            q01 = table[idx_lo, p1]
            q10 = table[idx_hi, p0]
            q11 = table[idx_hi, p1]
            wp_e = wp_.unsqueeze(-1)
            wv_e = wv.unsqueeze(-1)
            return (1.0 - wv_e) * ((1.0 - wp_e) * q00 + wp_e * q01) + wv_e * ((1.0 - wp_e) * q10 + wp_e * q11)

        q_ref = _interp_3d(self.bank_q_ref)
        dq_ref = _interp_3d(self.bank_dq_ref)
        c_ref = _interp_3d(self.bank_contact_ref)

        pz00 = self.bank_pelvis_z_ref[idx_lo, p0]
        pz01 = self.bank_pelvis_z_ref[idx_lo, p1]
        pz10 = self.bank_pelvis_z_ref[idx_hi, p0]
        pz11 = self.bank_pelvis_z_ref[idx_hi, p1]
        pz_ref = (1.0 - wv) * ((1.0 - wp_) * pz00 + wp_ * pz01) + wv * ((1.0 - wp_) * pz10 + wp_ * pz11)

        return q_ref, dq_ref, c_ref, pz_ref, period

    def _query_stride_period(self, speed: torch.Tensor) -> torch.Tensor:
        v_clamped = torch.clamp(speed, self.bank_speeds[0], self.bank_speeds[-1])
        n_v = self.bank_speeds.shape[0]
        idx_hi = torch.searchsorted(self.bank_speeds, v_clamped, right=False).clamp(1, n_v - 1)
        idx_lo = idx_hi - 1
        wv = (v_clamped - self.bank_speeds[idx_lo]) / torch.clamp(
            self.bank_speeds[idx_hi] - self.bank_speeds[idx_lo], min=1e-6
        )
        return (1.0 - wv) * self.bank_periods[idx_lo] + wv * self.bank_periods[idx_hi]

    # ----------------- Commands & State Buffers -----------------
    def _resample_loco_commands(self, envs_idx: torch.Tensor) -> None:
        if len(envs_idx) == 0:
            return
        r = self.cfg["command_ranges"]
        n = len(envs_idx)
        self.commands[envs_idx, 0] = torch.empty(n, device=self.device).uniform_(*r["lin_vel_x"])
        vy = torch.empty(n, device=self.device).uniform_(*r["lin_vel_y"])
        wz = torch.empty(n, device=self.device).uniform_(*r["ang_vel_z"])
        straight = torch.rand(n, device=self.device) < 0.35
        self.commands[envs_idx, 1] = torch.where(straight, torch.zeros_like(vy), vy)
        self.commands[envs_idx, 2] = torch.where(straight, torch.zeros_like(wz), wz)

    def _resample_ee_commands(self, envs_idx: torch.Tensor) -> None:
        if len(envs_idx) == 0:
            return
        r = self.cfg["command_ranges"]
        n = len(envs_idx)
        self.commands[envs_idx, 3] = torch.empty(n, device=self.device).uniform_(*r["ee_x"])
        self.commands[envs_idx, 4] = torch.empty(n, device=self.device).uniform_(*r["ee_z"])

    def _update_state_buffers(self, advance_phase: bool = False) -> None:
        self.base_pos[:] = self.qpos_t[:, 0:3]
        self.base_quat[:] = self.qpos_t[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inv_torch(self.base_quat, self.qvel_t[:, 0:3])
        self.base_ang_vel[:] = self.qvel_t[:, 3:6]
        self.projected_gravity[:] = quat_rotate_inv_torch(self.base_quat, self.global_gravity)
        self.dof_pos[:] = self.qpos_t[:, 7:30]
        self.dof_vel[:] = self.qvel_t[:, 6:29]

        self.feet_pos[:, 0, :] = self.xpos_t[:, self.left_foot_bid, :]
        self.feet_pos[:, 1, :] = self.xpos_t[:, self.right_foot_bid, :]

        # Dual-hand palm positions in torso_link frame
        torso_pos = self.xpos_t[:, self.torso_bid, :]
        torso_quat = self.xquat_t[:, self.torso_bid, :]
        self.left_palm_torso[:] = quat_rotate_inv_torch(
            torso_quat, self.xpos_t[:, self.left_palm_bid, :] - torso_pos
        )
        self.right_palm_torso[:] = quat_rotate_inv_torch(
            torso_quat, self.xpos_t[:, self.right_palm_bid, :] - torso_pos
        )

        self.left_target_torso[:, 0] = self.commands[:, 3]
        self.left_target_torso[:, 1] = EE_TARGET_Y_HALF
        self.left_target_torso[:, 2] = self.commands[:, 4]

        self.right_target_torso[:, 0] = self.commands[:, 3]
        self.right_target_torso[:, 1] = -EE_TARGET_Y_HALF
        self.right_target_torso[:, 2] = self.commands[:, 4]

        self.ee_err_left[:] = self.left_palm_torso - self.left_target_torso
        self.ee_err_right[:] = self.right_palm_torso - self.right_target_torso
        self.ee_err_norm[:] = 0.5 * (
            torch.norm(self.ee_err_left, dim=-1) + torch.norm(self.ee_err_right, dim=-1)
        )

        diff_lr = self.left_palm_torso - self.right_palm_torso
        horiz = torch.clamp(torch.sqrt(diff_lr[:, 0] ** 2 + diff_lr[:, 1] ** 2), min=0.05)
        self.parcel_tilt_deg[:] = torch.rad2deg(torch.atan2(torch.abs(diff_lr[:, 2]), horiz))

        # Velocity-adaptive phase clock driven by AI4AnimationPy natural stride period
        cmd_speed = torch.sqrt(self.commands[:, 0] ** 2 + self.commands[:, 1] ** 2)
        self.cur_stride_period[:] = self._query_stride_period(cmd_speed)
        if advance_phase:
            self.phase[:] = (self.phase + self.dt / torch.clamp(self.cur_stride_period, min=0.5)) % 1.0

        self.ref_q[:], self.ref_dq[:], self.ref_contact[:], self.ref_pelvis_z[:], _ = self._query_gait_bank(
            cmd_speed, self.phase
        )

        # Update AMP state [q_leg13, 0.1 * dq_leg13]
        self.cur_amp_state[:] = torch.cat([self.dof_pos[:, :13], self.dof_vel[:, :13]], dim=-1) * self.amp_state_scale

    def _compute_observations(self) -> None:
        s = self.cfg["obs_scales"]
        sin_p = torch.sin(2.0 * math.pi * self.phase).unsqueeze(1)
        cos_p = torch.cos(2.0 * math.pi * self.phase).unsqueeze(1)
        ee_cmd_norm = torch.stack(
            [
                (self.commands[:, 3] - EE_X_NOMINAL) * s["ee_cmd"],
                (self.commands[:, 4] - EE_Z_NOMINAL) * s["ee_cmd"],
            ],
            dim=-1,
        )
        clean_actor = torch.cat(
            [
                self.base_ang_vel * s["ang_vel"],
                self.projected_gravity,
                self.commands[:, 0:3] * self.loco_cmd_scale,
                ee_cmd_norm,
                (self.dof_pos - self.default_dof_pos) * s["dof_pos"],
                self.dof_vel * s["dof_vel"],
                self.filtered_actions,
                sin_p,
                cos_p,
                self.ee_err_left * s["ee_err"],
                self.ee_err_right * s["ee_err"],
            ],
            dim=-1,
        )
        self.priv_obs_buf = torch.cat(
            [
                self.base_lin_vel * s["lin_vel"],
                self.left_palm_torso * s["ee_err"],
                self.right_palm_torso * s["ee_err"],
                clean_actor,
            ],
            dim=-1,
        )
        if self.cfg["add_obs_noise"]:
            self.obs_buf = clean_actor + (2.0 * torch.rand_like(clean_actor) - 1.0) * self.noise_vec
        else:
            self.obs_buf = clean_actor

    def get_observations(self) -> TensorDict:
        return TensorDict(
            {"policy": self.obs_buf.clone(), "critic": self.priv_obs_buf.clone()},
            batch_size=[self.num_envs],
        )

    # ----------------- Online AMP Discriminator Update -----------------
    def _update_amp_discriminator(self) -> None:
        if not self.enable_amp or len(self.amp_policy_buf_t) == 0:
            return
        with torch.inference_mode(False), torch.enable_grad():
            pol_t = torch.cat(self.amp_policy_buf_t, dim=0).clone().detach()
            pol_n = torch.cat(self.amp_policy_buf_next, dim=0).clone().detach()
            self.amp_policy_buf_t.clear()
            self.amp_policy_buf_next.clear()

            if pol_t.shape[0] < 64:
                return

            bs = min(int(self.cfg.get("amp_batch_size", 512)), pol_t.shape[0])
            gp_w = float(self.cfg.get("amp_r1_gp_weight", 5.0))
            n_exp = self.amp_expert_t.shape[0]

            last_loss, last_exp, last_pol = 0.0, 0.0, 0.0
            for _ in range(int(self.cfg.get("amp_grad_steps", 2))):
                p_idx = torch.randint(0, pol_t.shape[0], (bs,), device=self.device)
                e_idx = torch.randint(0, n_exp, (bs,), device=self.device)

                pt, pn = pol_t[p_idx], pol_n[p_idx]
                et = self.amp_expert_t[e_idx].clone().detach().requires_grad_(True)
                en = self.amp_expert_next[e_idx].clone().detach().requires_grad_(True)

                d_exp = self.amp_disc(et, en)
                d_pol = self.amp_disc(pt, pn)

                loss_exp = torch.mean(torch.square(d_exp - 1.0))
                loss_pol = torch.mean(torch.square(d_pol + 1.0))

                # R1 gradient penalty on expert manifold for smooth, non-collapsing AMP reward
                grads = torch.autograd.grad(
                    outputs=d_exp.sum(),
                    inputs=(et, en),
                    create_graph=True,
                    retain_graph=True,
                )
                grad_sq = torch.sum(grads[0] ** 2, dim=-1) + torch.sum(grads[1] ** 2, dim=-1)
                loss_gp = gp_w * torch.mean(grad_sq)

                loss = 0.5 * (loss_exp + loss_pol) + loss_gp
                self.amp_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.amp_disc.parameters(), 2.0)
                self.amp_opt.step()

                last_loss = float(loss.item())
                last_exp = float(d_exp.mean().item())
                last_pol = float(d_pol.mean().item())

            self.amp_last_metrics["disc_loss"] = last_loss
            self.amp_last_metrics["expert_score"] = last_exp
            self.amp_last_metrics["policy_score"] = last_pol

    # ----------------- Reset & Step -----------------
    def reset_idx(self, envs_idx: torch.Tensor) -> None:
        if len(envs_idx) == 0:
            return
        n = len(envs_idx)

        # Log finished episode metrics before clearing
        ep_steps = torch.clamp(self.episode_length_buf[envs_idx].float(), min=1.0)
        log_dict = {}
        for key in self.episode_sums:
            log_dict[f"Episode_Reward/{key}"] = (
                torch.mean(self.episode_sums[key][envs_idx]).item() / float(self.cfg["episode_length_s"])
            )
            self.episode_sums[key][envs_idx] = 0.0
        log_dict["Metrics/lin_vel_x_mean"] = torch.mean(self.base_lin_vel[envs_idx, 0]).item()
        log_dict["Metrics/vx_abs_err_mps"] = torch.mean(
            torch.abs(self.base_lin_vel[envs_idx, 0] - self.commands[envs_idx, 0])
        ).item()
        log_dict["Metrics/wz_abs_err_rps"] = torch.mean(
            torch.abs(self.base_ang_vel[envs_idx, 2] - self.commands[envs_idx, 2])
        ).item()
        log_dict["Metrics/ee_err_cm"] = torch.mean(self.ee_err_norm[envs_idx]).item() * 100.0
        log_dict["Metrics/parcel_tilt_deg"] = torch.mean(self.parcel_tilt_deg[envs_idx]).item()
        log_dict["Metrics/ep_len_mean"] = torch.mean(self.episode_length_buf[envs_idx].float()).item()
        log_dict["Metrics/human_leg_q_rmse_deg"] = torch.mean(self.ep_leg_q_rmse[envs_idx] / ep_steps).item()
        log_dict["Metrics/action_jerk_rms"] = torch.mean(self.ep_act_jerk[envs_idx] / ep_steps).item()
        log_dict["AMP/disc_loss"] = self.amp_last_metrics["disc_loss"]
        log_dict["AMP/expert_score"] = self.amp_last_metrics["expert_score"]
        log_dict["AMP/policy_score"] = self.amp_last_metrics["policy_score"]
        log_dict["AMP/style_rew"] = self.amp_last_metrics["style_rew"]
        self.extras["log"] = log_dict

        self.ep_leg_q_rmse[envs_idx] = 0.0
        self.ep_act_jerk[envs_idx] = 0.0
        self.episode_length_buf[envs_idx] = 0
        self.reset_buf[envs_idx] = True

        # Resample commands first so RSI knows the target speed
        self._resample_loco_commands(envs_idx)
        self._resample_ee_commands(envs_idx)

        # Randomize phase in [0, 1) and apply 50% Reference State Initialization (DeepMimic RSI)
        rsi_prob = float(self.cfg.get("rsi_prob", 0.50))
        use_rsi = torch.rand(n, device=self.device) < rsi_prob
        rand_phase = torch.rand(n, device=self.device)
        self.phase[envs_idx] = torch.where(use_rsi, rand_phase, torch.zeros_like(rand_phase))

        cmd_speed = torch.sqrt(self.commands[envs_idx, 0] ** 2 + self.commands[envs_idx, 1] ** 2)
        q_rsi, dq_rsi, _, pz_rsi, _ = self._query_gait_bank(cmd_speed, self.phase[envs_idx])

        sx = torch.empty(n, device=self.device).uniform_(-2.0, 2.0)
        sy = torch.empty(n, device=self.device).uniform_(-2.0, 2.0)
        sz_stand = torch.full((n,), float(self.cfg["base_init_height"]), device=self.device)
        sz = torch.where(use_rsi, torch.clamp(pz_rsi + 0.03, min=0.75, max=0.80), sz_stand)

        noise = torch.empty((n, self.num_actions), device=self.device).uniform_(-0.04, 0.04)
        init_dof = self.default_dof_pos.unsqueeze(0).repeat(n, 1) + noise
        init_dof_rsi = init_dof.clone()
        init_dof_rsi[:, :13] = q_rsi + noise[:, :13] * 0.5
        init_dof = torch.where(use_rsi.unsqueeze(-1), init_dof_rsi, init_dof)

        self.qpos_t[envs_idx, 0] = sx
        self.qpos_t[envs_idx, 1] = sy
        self.qpos_t[envs_idx, 2] = sz
        self.qpos_t[envs_idx, 3] = 1.0
        self.qpos_t[envs_idx, 4:7] = 0.0
        self.qpos_t[envs_idx, 7:30] = init_dof

        self.qvel_t[envs_idx, :] = 0.0
        # Give RSI envs gentle initial forward velocity & matching leg velocities
        self.qvel_t[envs_idx, 0] = torch.where(use_rsi, self.commands[envs_idx, 0] * 0.6, torch.zeros(n, device=self.device))
        self.qvel_t[envs_idx, 6:19] = torch.where(use_rsi.unsqueeze(-1), dq_rsi * 0.5, torch.zeros_like(dq_rsi))

        self.ctrl_t[envs_idx, :] = init_dof

        # Per-episode randomized extra vertical payload force (0.6 kg to 1.4 kg effective payload)
        dr_f = float(self.cfg.get("payload_dr_extra_n_per_hand", 0.0))
        self.xfrc_t[envs_idx, :, :] = 0.0
        if dr_f > 0.0:
            extra_fz = torch.empty(n, device=self.device).uniform_(-dr_f, dr_f)
            self.payload_extra_fz[envs_idx] = extra_fz
            self.xfrc_t[envs_idx, self.left_palm_bid, 2] = extra_fz
            self.xfrc_t[envs_idx, self.right_palm_bid, 2] = extra_fz
        else:
            self.payload_extra_fz[envs_idx] = 0.0

        self.actions[envs_idx] = 0.0
        self.filtered_actions[envs_idx] = 0.0
        self.last_filtered_actions[envs_idx] = 0.0
        self.last_actions[envs_idx] = 0.0
        self.last_last_actions[envs_idx] = 0.0
        self.last_dof_vel[envs_idx] = 0.0

    def reset(self) -> TensorDict:
        self.reset_buf[:] = True
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        mjw.kinematics(self.m_gpu, self.d_gpu)
        self._update_state_buffers(advance_phase=False)
        self.prev_amp_state[:] = self.cur_amp_state
        self._compute_observations()
        return self.get_observations()

    def step(self, actions: torch.Tensor):
        clip = float(self.cfg["clip_actions"])
        self.actions = torch.clamp(actions, -clip, clip)

        # EMA low-pass action filter to eliminate 15-25 Hz servo trembling
        self.filtered_actions = self.ema_alpha * self.actions + (1.0 - self.ema_alpha) * self.last_filtered_actions
        exec_actions = self.last_filtered_actions if self.cfg["simulate_action_latency"] else self.filtered_actions
        target_dof_pos = exec_actions * self.action_scale + self.default_dof_pos
        self.ctrl_t.copy_(target_dof_pos)

        self.prev_amp_state[:] = self.cur_amp_state
        self.last_dof_vel[:] = self.dof_vel
        for _ in range(self.substeps):
            mjw.step(self.m_gpu, self.d_gpu)

        self.step_counter += 1
        self.episode_length_buf += 1
        self._update_state_buffers(advance_phase=True)

        # Collect non-initial transitions for online AMP discriminator training
        if self.enable_amp:
            valid = self.episode_length_buf > 2
            if valid.any():
                # Subsample 256 transitions per step -> 6,144 transitions per 24-step PPO rollout
                v_idx = valid.nonzero(as_tuple=False).flatten()
                if v_idx.numel() > 256:
                    perm = torch.randperm(v_idx.numel(), device=self.device)[:256]
                    v_idx = v_idx[perm]
                self.amp_policy_buf_t.append(self.prev_amp_state[v_idx].detach())
                self.amp_policy_buf_next.append(self.cur_amp_state[v_idx].detach())
            if self.step_counter % int(self.cfg.get("amp_update_interval", 24)) == 0:
                self._update_amp_discriminator()

        # Random lateral & fore-aft pelvis pushes
        push_steps = int(float(self.cfg["push_interval_s"]) / self.dt)
        if push_steps > 0 and self.step_counter % push_steps == 0:
            max_v = float(self.cfg["max_push_vel_xy"])
            self.qvel_t[:, 0:2] += torch.empty((self.num_envs, 2), device=self.device).uniform_(-max_v, max_v)

        # Independent locomotion & dual-arm EE command resampling
        loco_steps = int(float(self.cfg["loco_resampling_time_s"]) / self.dt)
        loco_ids = (self.episode_length_buf % loco_steps == 0).nonzero(as_tuple=False).flatten()
        self._resample_loco_commands(loco_ids)

        ee_steps = int(float(self.cfg["ee_resampling_time_s"]) / self.dt)
        ee_ids = (self.episode_length_buf % ee_steps == 0).nonzero(as_tuple=False).flatten()
        self._resample_ee_commands(ee_ids)

        # Accumulate human-likeness & smoothness metrics
        self.ep_leg_q_rmse += torch.rad2deg(
            torch.sqrt(torch.mean(torch.square(self.dof_pos[:, :13] - self.ref_q), dim=-1))
        )
        jerk_vec = self.actions - 2.0 * self.last_actions + self.last_last_actions
        self.ep_act_jerk += torch.sqrt(torch.mean(torch.square(jerk_vec), dim=-1))

        # Compute total reward
        self.rew_buf.zero_()
        for name, fn in self.reward_functions.items():
            r = fn() * self.reward_scales[name]
            self.rew_buf += r
            self.episode_sums[name] += r

        time_out = self.episode_length_buf >= self.max_episode_length
        bad_nan = torch.isnan(self.qpos_t).any(dim=-1) | torch.isnan(self.qvel_t).any(dim=-1)
        fell = (self.base_pos[:, 2] < 0.45) | (self.projected_gravity[:, 2] > -0.5) | bad_nan
        self.reset_buf = time_out | fell
        self.extras["time_outs"] = time_out

        # Shift action history BEFORE reset_idx zeroes reset envs
        self.last_last_actions[:] = self.last_actions
        self.last_actions[:] = self.actions
        self.last_filtered_actions[:] = self.filtered_actions

        reset_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if len(reset_ids) > 0:
            self.reset_idx(reset_ids)
            mjw.kinematics(self.m_gpu, self.d_gpu)
            self._update_state_buffers(advance_phase=False)
            self.prev_amp_state[reset_ids] = self.cur_amp_state[reset_ids]

        self._compute_observations()
        return self.get_observations(), self.rew_buf.clone(), self.reset_buf.clone(), self.extras

    # ----------------- Core Locomotion & AI4AnimationPy Human Motion Rewards -----------------
    def _reward_tracking_lin_vel(self) -> torch.Tensor:
        err_x = torch.square(self.commands[:, 0] - self.base_lin_vel[:, 0])
        err_y = torch.square(self.commands[:, 1] - self.base_lin_vel[:, 1])
        return torch.exp(-(err_x + err_y) / 0.12)

    def _reward_tracking_ang_vel(self) -> torch.Tensor:
        err = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-err / 0.10)

    def _reward_alive(self) -> torch.Tensor:
        return torch.ones((self.num_envs,), device=self.device)

    def _reward_imitation_leg_pos(self) -> torch.Tensor:
        diff_sq = torch.square(self.dof_pos[:, :13] - self.ref_q) * self.leg_imitation_weights
        return torch.exp(-torch.sum(diff_sq, dim=-1) / 0.40)

    def _reward_imitation_leg_vel(self) -> torch.Tensor:
        diff_sq = torch.square(self.dof_vel[:, :13] - self.ref_dq)
        return torch.exp(-torch.sum(diff_sq, dim=-1) / 14.0)

    def _reward_imitation_contact(self) -> torch.Tensor:
        # Smooth foot stance indicator vs AI4AnimationPy contact_ref in [0, 1]
        foot_z = self.feet_pos[:, :, 2]
        stance_prob = torch.sigmoid((0.058 - foot_z) / 0.012)
        agreement = 1.0 - torch.abs(stance_prob - self.ref_contact)
        return torch.mean(agreement, dim=-1)

    def _reward_imitation_pelvis_z(self) -> torch.Tensor:
        return torch.exp(-torch.square(self.base_pos[:, 2] - self.ref_pelvis_z) / 0.0025)

    def _reward_amp_style(self) -> torch.Tensor:
        with torch.no_grad():
            score = self.amp_disc(self.prev_amp_state, self.cur_amp_state)
            rew = torch.clamp(1.0 - 0.25 * torch.square(score - 1.0), min=0.0, max=1.0)
        self.amp_last_metrics["style_rew"] = float(rew.mean().item())
        return rew

    # ----------------- Dual-Arm 3D Carrying & CoM Compensation Rewards -----------------
    def _reward_ee_pos_coarse(self) -> torch.Tensor:
        sq = torch.sum(torch.square(self.ee_err_left), dim=-1) + torch.sum(torch.square(self.ee_err_right), dim=-1)
        return torch.exp(-sq / 0.04)

    def _reward_ee_pos_fine(self) -> torch.Tensor:
        sq = torch.sum(torch.square(self.ee_err_left), dim=-1) + torch.sum(torch.square(self.ee_err_right), dim=-1)
        return torch.exp(-sq / 0.0025)

    def _reward_ee_parcel_level(self) -> torch.Tensor:
        diff = self.left_palm_torso - self.right_palm_torso
        spacing_err = torch.square(diff[:, 1] - 2.0 * EE_TARGET_Y_HALF)
        level_err = torch.square(diff[:, 2]) + torch.square(diff[:, 0])
        return torch.exp(-(spacing_err + level_err) / 0.004)

    def _reward_wrist_roll_reg(self) -> torch.Tensor:
        return torch.square(self.dof_pos[:, 17]) + torch.square(self.dof_pos[:, 22])

    def _reward_arm_vel(self) -> torch.Tensor:
        return torch.sum(torch.square(self.dof_vel[:, 13:23]), dim=1)

    # ----------------- Anti-Trembling & Safety Penalties -----------------
    def _reward_action_rate(self) -> torch.Tensor:
        return torch.sum(torch.square(self.actions - self.last_actions), dim=1)

    def _reward_action_jerk(self) -> torch.Tensor:
        jerk = self.actions - 2.0 * self.last_actions + self.last_last_actions
        return torch.sum(torch.square(jerk), dim=1)

    def _reward_dof_acc(self) -> torch.Tensor:
        return torch.sum(torch.square((self.dof_vel - self.last_dof_vel) / self.dt), dim=1)

    def _reward_dof_vel(self) -> torch.Tensor:
        return torch.sum(torch.square(self.dof_vel), dim=1)

    def _reward_orientation(self) -> torch.Tensor:
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _reward_lin_vel_z(self) -> torch.Tensor:
        return torch.square(self.base_lin_vel[:, 2])

    def _reward_ang_vel_xy(self) -> torch.Tensor:
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_feet_clearance_safety(self) -> torch.Tensor:
        # Prevent left/right feet from colliding laterally under strong side pushes
        diff_xy = self.feet_pos[:, 0, :2] - self.feet_pos[:, 1, :2]
        dist_xy = torch.norm(diff_xy, dim=-1)
        return torch.clamp(0.16 - dist_xy, min=0.0)

    def _reward_dof_pos_limits(self) -> torch.Tensor:
        out_of_limits = -(self.dof_pos - self.dof_pos_limits_low).clamp(max=0.0)
        out_of_limits += (self.dof_pos - self.dof_pos_limits_high).clamp(min=0.0)
        return torch.sum(out_of_limits, dim=1)
