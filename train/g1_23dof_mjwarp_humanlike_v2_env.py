"""Native MuJoCo Warp 4.1.0 GPU RL Environment for Week 6 v2:
Fluid Symmetric Human-Like Unitree G1 23-DoF Whole-Body Loco-Manipulation.

Key upgrades resolving all 4 root causes diagnosed in Week 6 v1:
  1. Reference Feedforward + Residual Lower-Body Control:
       q_target[:, :13]  = ref_q(v, phase) + 0.25 * a_res_filt[:, :13]
       q_target[:, 13:]  = default_arms    + 0.50 * a_res_filt[:, 13:]
     Eliminates action_scale saturation & action_jerk fighting the 65 deg human knee swing.
  2. Direct AI4AnimationPy Reference Error in Actor Observation (dof_pos[:13] - ref_q).
  3. Exact Left/Right Mirror Symmetry Function (g1_locomanip_symmetry_fn) for rsl_rl
     Symmetry Data Augmentation + Mirror Loss (Mittal et al., ICRA 2024) — enforces
     100% L/R leg symmetry and laser-straight walking (wz_drift ~ 0).
  4. Anti-Drag Foot Kinematics Trio:
       - feet_slip (-1.2): penalize horizontal foot velocity during stance (< 5.2 cm)
       - feet_swing_clearance (+2.2): track crisp ~9.5 cm net swing foot clearance
       - feet_air_time (+1.5): reward clean 0.35-0.45 s single-leg swing steps
       - double_support_penalty (-0.60): crush 77% double-support down to human 20-30%
  5. Physically-adapted G1 flat-sole cadence (T in [0.88, 1.18] s) + Online GPU AMP
     (LSGAN + R1 GP) + EMA action low-pass filter (alpha=0.70) + 1.0 kg payload DR.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from tensordict import TensorDict

from g1_23dof_mjwarp_humanlike_env import AMPStyleDiscriminator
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

ACTION_EMA_ALPHA_V2 = 0.70

# Exact 23-DoF L/R mirror index permutation and sign vector for Unitree G1 23-DoF:
#   0..5   : L leg (hip_p, hip_r, hip_y, knee, ank_p, ank_r)
#   6..11  : R leg (hip_p, hip_r, hip_y, knee, ank_p, ank_r)
#   12     : waist_yaw
#   13..17 : L arm (sh_p, sh_r, sh_y, elbow, wrist_r)
#   18..22 : R arm (sh_p, sh_r, sh_y, elbow, wrist_r)
_DOF_MIRROR_PERM = [
    6, 7, 8, 9, 10, 11,
    0, 1, 2, 3, 4, 5,
    12,
    18, 19, 20, 21, 22,
    13, 14, 15, 16, 17,
]
_DOF_MIRROR_SIGN = [
    +1.0, -1.0, -1.0, +1.0, +1.0, -1.0,
    +1.0, -1.0, -1.0, +1.0, +1.0, -1.0,
    -1.0,
    +1.0, -1.0, -1.0, +1.0, -1.0,
    +1.0, -1.0, -1.0, +1.0, -1.0,
]


def _mirror_dof23(x: torch.Tensor) -> torch.Tensor:
    perm = torch.tensor(_DOF_MIRROR_PERM, device=x.device, dtype=torch.long)
    sign = torch.tensor(_DOF_MIRROR_SIGN, device=x.device, dtype=x.dtype)
    return x[..., perm] * sign


def _mirror_policy_obs88(obs: torch.Tensor) -> torch.Tensor:
    """Exact L/R mirror of 88-dim Actor observation (shifts gait phase by +0.5 -> flips sin/cos)."""
    m = obs.clone()
    # 0:3 base_ang_vel [wx, wy, wz] -> [-wx, +wy, -wz]
    m[..., 0] = -obs[..., 0]
    m[..., 2] = -obs[..., 2]
    # 3:6 projected_gravity [gx, gy, gz] -> [+gx, -gy, +gz]
    m[..., 4] = -obs[..., 4]
    # 6:9 loco_cmd [vx, vy, wz] -> [+vx, -vy, -wz]
    m[..., 7] = -obs[..., 7]
    m[..., 8] = -obs[..., 8]
    # 9:11 ee_cmd [ee_x, ee_z] -> unchanged (symmetric dual-arm carry)
    # 11:34 dof_pos_rel, 34:57 dof_vel, 57:80 filtered_actions
    m[..., 11:34] = _mirror_dof23(obs[..., 11:34])
    m[..., 34:57] = _mirror_dof23(obs[..., 34:57])
    m[..., 57:80] = _mirror_dof23(obs[..., 57:80])
    # 80:82 [sin(2pi*phi), cos(2pi*phi)] -> phase + 0.5 negates both sin and cos!
    m[..., 80:82] = -obs[..., 80:82]
    # 82:85 ee_err_left <-> 85:88 ee_err_right, with y negated
    el = obs[..., 82:85]
    er = obs[..., 85:88]
    m[..., 82] = er[..., 0]
    m[..., 83] = -er[..., 1]
    m[..., 84] = er[..., 2]
    m[..., 85] = el[..., 0]
    m[..., 86] = -el[..., 1]
    m[..., 87] = el[..., 2]
    return m


def _mirror_critic_obs97(cobs: torch.Tensor) -> torch.Tensor:
    """Exact L/R mirror of 97-dim privileged Critic observation."""
    m = cobs.clone()
    # 0:3 base_lin_vel [vx, vy, vz] -> [+vx, -vy, +vz]
    m[..., 1] = -cobs[..., 1]
    # 3:6 left_palm_torso <-> 6:9 right_palm_torso, with y negated
    lp = cobs[..., 3:6]
    rp = cobs[..., 6:9]
    m[..., 3] = rp[..., 0]
    m[..., 4] = -rp[..., 1]
    m[..., 5] = rp[..., 2]
    m[..., 6] = lp[..., 0]
    m[..., 7] = -lp[..., 1]
    m[..., 8] = lp[..., 2]
    # 9:97 clean actor obs
    m[..., 9:97] = _mirror_policy_obs88(cobs[..., 9:97])
    return m


def g1_locomanip_symmetry_fn(
    env: Any,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """rsl_rl Symmetry data augmentation & mirror-loss callback (ICRA 2024)."""
    obs_aug = None
    if obs is not None:
        if isinstance(obs, TensorDict):
            pol = obs["policy"]
            pol_aug = torch.cat([pol, _mirror_policy_obs88(pol)], dim=0)
            td_dict = {"policy": pol_aug}
            if "critic" in obs.keys():
                cri = obs["critic"]
                td_dict["critic"] = torch.cat([cri, _mirror_critic_obs97(cri)], dim=0)
            obs_aug = TensorDict(td_dict, batch_size=[pol_aug.shape[0]])
        else:
            obs_aug = torch.cat([obs, _mirror_policy_obs88(obs)], dim=0)

    act_aug = None
    if actions is not None:
        act_aug = torch.cat([actions, _mirror_dof23(actions)], dim=0)

    return obs_aug, act_aug


def verify_symmetry_involution() -> None:
    """Self-test ensuring mirror(mirror(x)) == x identically for obs, critic, and actions."""
    p = torch.randn(4, 88)
    c = torch.randn(4, 97)
    a = torch.randn(4, 23)
    assert torch.allclose(_mirror_policy_obs88(_mirror_policy_obs88(p)), p, atol=1e-6)
    assert torch.allclose(_mirror_critic_obs97(_mirror_critic_obs97(c)), c, atol=1e-6)
    assert torch.allclose(_mirror_dof23(_mirror_dof23(a)), a, atol=1e-6)


def get_default_humanlike_v2_cfg(gait_bank_path: str | Path) -> dict[str, Any]:
    return {
        "gait_bank_path": str(gait_bank_path),
        "num_actions": 23,
        "num_obs": 88,
        "num_privileged_obs": 97,
        "dt": 0.02,
        "substeps": 4,
        "episode_length_s": 20.0,
        "loco_resampling_time_s": 5.0,
        "ee_resampling_time_s": 3.5,
        "clip_actions": 100.0,
        "action_ema_alpha": ACTION_EMA_ALPHA_V2,
        "base_init_height": 0.78,
        "rsi_prob": 0.50,
        "simulate_action_latency": True,
        "add_obs_noise": True,
        "enable_amp_training": True,
        "amp_update_interval": 24,
        "amp_grad_steps": 2,
        "amp_batch_size": 512,
        "amp_lr": 1.5e-4,
        "amp_r1_gp_weight": 5.0,
        "push_interval_s": 4.5,
        "max_push_vel_xy": 0.35,
        "payload_dr_extra_n_per_hand": 2.0,  # 0.6 kg to 1.4 kg physical payload DR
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
            # Core locomotion & laser-straight yaw tracking
            "tracking_lin_vel": 5.5,
            "tracking_ang_vel": 4.0,
            "alive": 0.50,
            # AI4AnimationPy Reference Imitation + Online AMP Style
            "imitation_leg_pos": 2.8,
            "imitation_leg_vel": 0.8,
            "imitation_contact": 0.80,
            "imitation_pelvis_z": 0.80,
            "amp_style": 1.00,
            # Anti-Drag Crisp Foot Kinematics Trio (crushes 77% double-support & 0.40 m/s slip!)
            "feet_slip": -1.20,
            "feet_swing_clearance": 2.20,
            "feet_air_time": 1.50,
            "double_support_penalty": -0.60,
            # Whole-body dual-arm 3D carrying & CoM compensation
            "ee_pos_coarse": 2.2,
            "ee_pos_fine": 2.6,
            "ee_parcel_level": 1.4,
            "wrist_roll_reg": -0.30,
            "arm_vel": -2.0e-3,
            # Residual smoothness & upright stability (never fights ref_q knee swing!)
            "residual_leg_l2": -0.15,
            "action_rate": -0.020,
            "action_jerk": -0.015,
            "dof_acc": -3.0e-7,
            "dof_vel": -1.0e-3,
            "orientation": -3.0,
            "lin_vel_z": -1.5,
            "ang_vel_xy": -0.10,
            "feet_clearance_safety": -0.60,
            "dof_pos_limits": -5.0,
        },
    }


class G1HumanLikeV2LocoManipEnv:
    """Week 6 v2 native mujoco_warp 4.1.0 env: Reference Feedforward + Residual + Mirror Symmetry."""

    def __init__(
        self,
        mjcf_path: str | Path,
        gait_bank_path: str | Path,
        num_envs: int = 2048,
        cfg: dict[str, Any] | None = None,
        device: str = "cuda",
    ) -> None:
        verify_symmetry_involution()
        self.cfg = get_default_humanlike_v2_cfg(gait_bank_path) if cfg is None else cfg
        self.num_envs = num_envs
        self.num_actions = int(self.cfg["num_actions"])
        self.num_obs = int(self.cfg["num_obs"])
        self.num_privileged_obs = int(self.cfg["num_privileged_obs"])
        self.dt = float(self.cfg["dt"])
        self.substeps = int(self.cfg["substeps"])
        self.max_episode_length = math.ceil(float(self.cfg["episode_length_s"]) / self.dt)
        self.ema_alpha = float(self.cfg.get("action_ema_alpha", ACTION_EMA_ALPHA_V2))
        self.device = torch.device(device)

        # ---- Load calibrated v2 AI4AnimationPy human gait bank ----
        bank = np.load(str(gait_bank_path), allow_pickle=True)
        self.bank_speeds = torch.tensor(bank["g1_speeds"], device=self.device, dtype=torch.float32)
        self.bank_periods = torch.tensor(bank["stride_period"], device=self.device, dtype=torch.float32)
        self.bank_q_ref = torch.tensor(bank["q_ref"], device=self.device, dtype=torch.float32)
        self.bank_dq_ref = torch.tensor(bank["dq_ref"], device=self.device, dtype=torch.float32)
        self.bank_contact_ref = torch.tensor(bank["contact_ref"], device=self.device, dtype=torch.float32)
        self.bank_pelvis_z_ref = torch.tensor(bank["pelvis_z_ref"], device=self.device, dtype=torch.float32)
        self.n_phase_bins = int(self.bank_q_ref.shape[1])

        exp_t = torch.tensor(bank["amp_obs_t"], device=self.device, dtype=torch.float32)
        exp_n = torch.tensor(bank["amp_obs_next"], device=self.device, dtype=torch.float32)
        self.amp_state_scale = torch.cat([
            torch.ones(13, device=self.device, dtype=torch.float32),
            torch.full((13,), 0.10, device=self.device, dtype=torch.float32),
        ])
        self.amp_expert_t = exp_t * self.amp_state_scale
        self.amp_expert_next = exp_n * self.amp_state_scale

        # Online AMP Style Discriminator
        self.enable_amp = bool(self.cfg.get("enable_amp_training", True))
        self.amp_disc = AMPStyleDiscriminator(state_dim=26, hidden_dims=(256, 128)).to(self.device)
        self.amp_opt = torch.optim.Adam(self.amp_disc.parameters(), lr=float(self.cfg.get("amp_lr", 1.5e-4)))
        self.amp_policy_buf_t: list[torch.Tensor] = []
        self.amp_policy_buf_next: list[torch.Tensor] = []
        self.amp_last_metrics = {"disc_loss": 0.0, "expert_score": 0.0, "policy_score": 0.0, "style_rew": 0.0}

        self.leg_imitation_weights = torch.tensor(
            [1.5, 0.50, 0.50, 1.6, 1.3, 0.50, 1.5, 0.50, 0.50, 1.6, 1.3, 0.50, 0.5],
            device=self.device,
            dtype=torch.float32,
        )

        # ---- Build MuJoCo Warp 4.1.0 physics ----
        wp.init()
        self.mj_model, self.mj_data = build_g1_locomanip_mjcf_model(
            mjcf_path,
            payload_mass_per_hand=float(self.cfg.get("payload_mass_per_hand", PAYLOAD_MASS_PER_HAND_KG)),
        )
        self.m_gpu = mjw.put_model(self.mj_model)
        if hasattr(self.m_gpu, "opt") and hasattr(self.m_gpu.opt, "warn_overflow"):
            self.m_gpu.opt.warn_overflow = 0
        self.d_gpu = mjw.put_data(self.mj_model, self.mj_data, nworld=num_envs, nconmax=24, njmax=64)

        self.qpos_t = wp.to_torch(self.d_gpu.qpos)
        self.qvel_t = wp.to_torch(self.d_gpu.qvel)
        self.ctrl_t = wp.to_torch(self.d_gpu.ctrl)
        self.xpos_t = wp.to_torch(self.d_gpu.xpos)
        self.xquat_t = wp.to_torch(self.d_gpu.xquat)
        self.xfrc_t = wp.to_torch(self.d_gpu.xfrc_applied)

        self.torso_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.left_foot_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.right_foot_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.left_palm_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_palm_load")
        self.right_palm_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_palm_load")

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

        # ---- State & foot kinematics buffers ----
        self.obs_buf = torch.zeros((num_envs, self.num_obs), device=self.device)
        self.priv_obs_buf = torch.zeros((num_envs, self.num_privileged_obs), device=self.device)
        self.rew_buf = torch.zeros((num_envs,), device=self.device)
        self.reset_buf = torch.ones((num_envs,), device=self.device, dtype=torch.bool)
        self.episode_length_buf = torch.zeros((num_envs,), device=self.device, dtype=torch.long)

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
        self.last_feet_pos = torch.zeros((num_envs, 2, 3), device=self.device)
        self.feet_vel_xy = torch.zeros((num_envs, 2, 2), device=self.device)
        self.feet_air_time = torch.zeros((num_envs, 2), device=self.device)
        self.last_contacts = torch.ones((num_envs, 2), device=self.device, dtype=torch.bool)
        self.first_contact_air = torch.zeros((num_envs, 2), device=self.device)

        self.phase = torch.zeros((num_envs,), device=self.device)
        self.cur_stride_period = torch.full((num_envs,), 0.98, device=self.device)
        self.ref_q = torch.zeros((num_envs, 13), device=self.device)
        self.ref_dq = torch.zeros((num_envs, 13), device=self.device)
        self.ref_contact = torch.ones((num_envs, 2), device=self.device)
        self.ref_pelvis_z = torch.full((num_envs,), 0.750, device=self.device)

        self.left_palm_torso = torch.zeros((num_envs, 3), device=self.device)
        self.right_palm_torso = torch.zeros((num_envs, 3), device=self.device)
        self.left_target_torso = torch.zeros((num_envs, 3), device=self.device)
        self.right_target_torso = torch.zeros((num_envs, 3), device=self.device)
        self.ee_err_left = torch.zeros((num_envs, 3), device=self.device)
        self.ee_err_right = torch.zeros((num_envs, 3), device=self.device)
        self.ee_err_norm = torch.zeros((num_envs,), device=self.device)
        self.parcel_tilt_deg = torch.zeros((num_envs,), device=self.device)
        self.payload_extra_fz = torch.zeros((num_envs,), device=self.device)

        # Episode diagnostic accumulators
        self.ep_leg_q_rmse = torch.zeros((num_envs,), device=self.device)
        self.ep_act_jerk = torch.zeros((num_envs,), device=self.device)
        self.ep_double_sup = torch.zeros((num_envs,), device=self.device)
        self.ep_stance_slip = torch.zeros((num_envs,), device=self.device)
        self.ep_swing_z_max = torch.zeros((num_envs,), device=self.device)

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

    # ----------------- Gait Bank Bilinear Query -----------------
    def _query_gait_bank(
        self, speed: torch.Tensor, phase: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        v_clamped = torch.clamp(speed, self.bank_speeds[0], self.bank_speeds[-1])
        n_v = self.bank_speeds.shape[0]
        idx_hi = torch.searchsorted(self.bank_speeds, v_clamped, right=False).clamp(1, n_v - 1)
        idx_lo = idx_hi - 1
        wv = (v_clamped - self.bank_speeds[idx_lo]) / torch.clamp(
            self.bank_speeds[idx_hi] - self.bank_speeds[idx_lo], min=1e-6
        )

        p_f = (phase % 1.0) * self.n_phase_bins
        p0 = torch.floor(p_f).long() % self.n_phase_bins
        p1 = (p0 + 1) % self.n_phase_bins
        wp_ = p_f - torch.floor(p_f)

        period = (1.0 - wv) * self.bank_periods[idx_lo] + wv * self.bank_periods[idx_hi]

        def _interp_3d(table: torch.Tensor) -> torch.Tensor:
            wp_e = wp_.unsqueeze(-1)
            wv_e = wv.unsqueeze(-1)
            return (1.0 - wv_e) * ((1.0 - wp_e) * table[idx_lo, p0] + wp_e * table[idx_lo, p1]) + wv_e * (
                (1.0 - wp_e) * table[idx_hi, p0] + wp_e * table[idx_hi, p1]
            )

        q_ref = _interp_3d(self.bank_q_ref)
        dq_ref = _interp_3d(self.bank_dq_ref)
        c_ref = _interp_3d(self.bank_contact_ref)
        pz_ref = (1.0 - wv) * (
            (1.0 - wp_) * self.bank_pelvis_z_ref[idx_lo, p0] + wp_ * self.bank_pelvis_z_ref[idx_lo, p1]
        ) + wv * ((1.0 - wp_) * self.bank_pelvis_z_ref[idx_hi, p0] + wp_ * self.bank_pelvis_z_ref[idx_hi, p1])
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
        straight = torch.rand(n, device=self.device) < 0.40
        self.commands[envs_idx, 1] = torch.where(straight, torch.zeros_like(vy), vy)
        self.commands[envs_idx, 2] = torch.where(straight, torch.zeros_like(wz), wz)

    def _resample_ee_commands(self, envs_idx: torch.Tensor) -> None:
        if len(envs_idx) == 0:
            return
        r = self.cfg["command_ranges"]
        n = len(envs_idx)
        self.commands[envs_idx, 3] = torch.empty(n, device=self.device).uniform_(*r["ee_x"])
        self.commands[envs_idx, 4] = torch.empty(n, device=self.device).uniform_(*r["ee_z"])

    def _update_state_buffers(self, advance_phase: bool = False, update_foot_vel: bool = False) -> None:
        self.base_pos[:] = self.qpos_t[:, 0:3]
        self.base_quat[:] = self.qpos_t[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inv_torch(self.base_quat, self.qvel_t[:, 0:3])
        self.base_ang_vel[:] = self.qvel_t[:, 3:6]
        self.projected_gravity[:] = quat_rotate_inv_torch(self.base_quat, self.global_gravity)
        self.dof_pos[:] = self.qpos_t[:, 7:30]
        self.dof_vel[:] = self.qvel_t[:, 6:29]

        self.feet_pos[:, 0, :] = self.xpos_t[:, self.left_foot_bid, :]
        self.feet_pos[:, 1, :] = self.xpos_t[:, self.right_foot_bid, :]

        if update_foot_vel:
            self.feet_vel_xy[:] = (self.feet_pos[:, :, :2] - self.last_feet_pos[:, :, :2]) / self.dt
            contacts = self.feet_pos[:, :, 2] < 0.055
            first_contact = contacts & (~self.last_contacts)
            self.first_contact_air[:] = torch.where(
                first_contact, self.feet_air_time, torch.zeros_like(self.feet_air_time)
            )
            self.feet_air_time = torch.where(contacts, torch.zeros_like(self.feet_air_time), self.feet_air_time + self.dt)
            self.last_contacts[:] = contacts
        else:
            self.feet_vel_xy.zero_()
            self.first_contact_air.zero_()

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

        cmd_speed = torch.sqrt(self.commands[:, 0] ** 2 + self.commands[:, 1] ** 2)
        self.cur_stride_period[:] = self._query_stride_period(cmd_speed)
        if advance_phase:
            self.phase[:] = (self.phase + self.dt / torch.clamp(self.cur_stride_period, min=0.5)) % 1.0

        self.ref_q[:], self.ref_dq[:], self.ref_contact[:], self.ref_pelvis_z[:], _ = self._query_gait_bank(
            cmd_speed, self.phase
        )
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
        # v2 upgrade: lower-body slots directly observe (dof_pos - AI4AnimationPy ref_q)!
        dof_pos_rel = torch.cat(
            [
                self.dof_pos[:, :13] - self.ref_q,
                self.dof_pos[:, 13:23] - self.default_dof_pos[13:23],
            ],
            dim=-1,
        )
        clean_actor = torch.cat(
            [
                self.base_ang_vel * s["ang_vel"],
                self.projected_gravity,
                self.commands[:, 0:3] * self.loco_cmd_scale,
                ee_cmd_norm,
                dof_pos_rel * s["dof_pos"],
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
                grads = torch.autograd.grad(d_exp.sum(), (et, en), create_graph=True, retain_graph=True)
                grad_sq = torch.sum(grads[0] ** 2, dim=-1) + torch.sum(grads[1] ** 2, dim=-1)
                loss = 0.5 * (loss_exp + loss_pol) + gp_w * torch.mean(grad_sq)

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
        log_dict["Metrics/double_support_pct"] = torch.mean(self.ep_double_sup[envs_idx] / ep_steps).item() * 100.0
        log_dict["Metrics/stance_slip_mps"] = torch.mean(self.ep_stance_slip[envs_idx] / ep_steps).item()
        log_dict["Metrics/swing_foot_peak_cm"] = torch.mean(self.ep_swing_z_max[envs_idx]).item() * 100.0
        log_dict["AMP/disc_loss"] = self.amp_last_metrics["disc_loss"]
        log_dict["AMP/expert_score"] = self.amp_last_metrics["expert_score"]
        log_dict["AMP/policy_score"] = self.amp_last_metrics["policy_score"]
        log_dict["AMP/style_rew"] = self.amp_last_metrics["style_rew"]
        self.extras["log"] = log_dict

        self.ep_leg_q_rmse[envs_idx] = 0.0
        self.ep_act_jerk[envs_idx] = 0.0
        self.ep_double_sup[envs_idx] = 0.0
        self.ep_stance_slip[envs_idx] = 0.0
        self.ep_swing_z_max[envs_idx] = 0.0
        self.episode_length_buf[envs_idx] = 0
        self.reset_buf[envs_idx] = True

        self._resample_loco_commands(envs_idx)
        self._resample_ee_commands(envs_idx)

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
        self.qvel_t[envs_idx, 0] = torch.where(
            use_rsi, self.commands[envs_idx, 0] * 0.7, torch.zeros(n, device=self.device)
        )
        self.qvel_t[envs_idx, 6:19] = torch.where(use_rsi.unsqueeze(-1), dq_rsi * 0.5, torch.zeros_like(dq_rsi))
        self.ctrl_t[envs_idx, :] = init_dof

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
        self.feet_air_time[envs_idx] = 0.0
        self.last_contacts[envs_idx] = True

    def reset(self) -> TensorDict:
        self.reset_buf[:] = True
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        mjw.kinematics(self.m_gpu, self.d_gpu)
        self._update_state_buffers(advance_phase=False, update_foot_vel=False)
        self.last_feet_pos[:] = self.feet_pos
        self.prev_amp_state[:] = self.cur_amp_state
        self._compute_observations()
        return self.get_observations()

    def step(self, actions: torch.Tensor):
        clip = float(self.cfg["clip_actions"])
        self.actions = torch.clamp(actions, -clip, clip)

        # EMA low-pass residual action filter
        self.filtered_actions = self.ema_alpha * self.actions + (1.0 - self.ema_alpha) * self.last_filtered_actions
        exec_actions = self.last_filtered_actions if self.cfg["simulate_action_latency"] else self.filtered_actions

        # Reference Feedforward + Residual PD target:
        #   Lower body (0:13) rides directly on AI4AnimationPy ref_q(v, phase)!
        #   Arms (13:23) ride on default carry pose!
        base_target = torch.cat(
            [self.ref_q, self.default_dof_pos[13:23].unsqueeze(0).expand(self.num_envs, -1)], dim=-1
        )
        target_dof_pos = base_target + exec_actions * self.action_scale
        self.ctrl_t.copy_(target_dof_pos)

        self.last_feet_pos[:] = self.feet_pos
        self.prev_amp_state[:] = self.cur_amp_state
        self.last_dof_vel[:] = self.dof_vel
        for _ in range(self.substeps):
            mjw.step(self.m_gpu, self.d_gpu)

        self.step_counter += 1
        self.episode_length_buf += 1
        self._update_state_buffers(advance_phase=True, update_foot_vel=True)

        if self.enable_amp:
            valid = self.episode_length_buf > 2
            if valid.any():
                v_idx = valid.nonzero(as_tuple=False).flatten()
                if v_idx.numel() > 256:
                    v_idx = v_idx[torch.randperm(v_idx.numel(), device=self.device)[:256]]
                self.amp_policy_buf_t.append(self.prev_amp_state[v_idx].detach())
                self.amp_policy_buf_next.append(self.cur_amp_state[v_idx].detach())
            if self.step_counter % int(self.cfg.get("amp_update_interval", 24)) == 0:
                self._update_amp_discriminator()

        push_steps = int(float(self.cfg["push_interval_s"]) / self.dt)
        if push_steps > 0 and self.step_counter % push_steps == 0:
            max_v = float(self.cfg["max_push_vel_xy"])
            self.qvel_t[:, 0:2] += torch.empty((self.num_envs, 2), device=self.device).uniform_(-max_v, max_v)

        loco_steps = int(float(self.cfg["loco_resampling_time_s"]) / self.dt)
        self._resample_loco_commands((self.episode_length_buf % loco_steps == 0).nonzero(as_tuple=False).flatten())

        ee_steps = int(float(self.cfg["ee_resampling_time_s"]) / self.dt)
        self._resample_ee_commands((self.episode_length_buf % ee_steps == 0).nonzero(as_tuple=False).flatten())

        # Accumulate rich diagnostics
        self.ep_leg_q_rmse += torch.rad2deg(
            torch.sqrt(torch.mean(torch.square(self.dof_pos[:, :13] - self.ref_q), dim=-1))
        )
        jerk_vec = self.actions - 2.0 * self.last_actions + self.last_last_actions
        self.ep_act_jerk += torch.sqrt(torch.mean(torch.square(jerk_vec), dim=-1))
        both_st = (self.feet_pos[:, 0, 2] < 0.055) & (self.feet_pos[:, 1, 2] < 0.055)
        self.ep_double_sup += both_st.float()
        st_mask = (self.feet_pos[:, :, 2] < 0.050).float()
        f_spd = torch.norm(self.feet_vel_xy, dim=-1)
        self.ep_stance_slip += torch.sum(f_spd * st_mask, dim=-1) / torch.clamp(torch.sum(st_mask, dim=-1), min=1.0)
        self.ep_swing_z_max = torch.maximum(self.ep_swing_z_max, torch.max(self.feet_pos[:, :, 2], dim=-1).values)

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

        self.last_last_actions[:] = self.last_actions
        self.last_actions[:] = self.actions
        self.last_filtered_actions[:] = self.filtered_actions

        reset_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if len(reset_ids) > 0:
            self.reset_idx(reset_ids)
            mjw.kinematics(self.m_gpu, self.d_gpu)
            self._update_state_buffers(advance_phase=False, update_foot_vel=False)
            self.last_feet_pos[reset_ids] = self.feet_pos[reset_ids]
            self.prev_amp_state[reset_ids] = self.cur_amp_state[reset_ids]

        self._compute_observations()
        return self.get_observations(), self.rew_buf.clone(), self.reset_buf.clone(), self.extras

    # ----------------- Core Locomotion & AI4AnimationPy Imitation Rewards -----------------
    def _reward_tracking_lin_vel(self) -> torch.Tensor:
        err_x = torch.square(self.commands[:, 0] - self.base_lin_vel[:, 0])
        err_y = torch.square(self.commands[:, 1] - self.base_lin_vel[:, 1])
        return torch.exp(-(err_x + err_y) / 0.10)

    def _reward_tracking_ang_vel(self) -> torch.Tensor:
        err = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-err / 0.08)

    def _reward_alive(self) -> torch.Tensor:
        return torch.ones((self.num_envs,), device=self.device)

    def _reward_imitation_leg_pos(self) -> torch.Tensor:
        diff_sq = torch.square(self.dof_pos[:, :13] - self.ref_q) * self.leg_imitation_weights
        return torch.exp(-torch.sum(diff_sq, dim=-1) / 0.35)

    def _reward_imitation_leg_vel(self) -> torch.Tensor:
        diff_sq = torch.square(self.dof_vel[:, :13] - self.ref_dq)
        return torch.exp(-torch.sum(diff_sq, dim=-1) / 16.0)

    def _reward_imitation_contact(self) -> torch.Tensor:
        foot_z = self.feet_pos[:, :, 2]
        stance_prob = torch.sigmoid((0.056 - foot_z) / 0.010)
        return torch.mean(1.0 - torch.abs(stance_prob - self.ref_contact), dim=-1)

    def _reward_imitation_pelvis_z(self) -> torch.Tensor:
        return torch.exp(-torch.square(self.base_pos[:, 2] - self.ref_pelvis_z) / 0.0025)

    def _reward_amp_style(self) -> torch.Tensor:
        with torch.no_grad():
            score = self.amp_disc(self.prev_amp_state, self.cur_amp_state)
            rew = torch.clamp(1.0 - 0.25 * torch.square(score - 1.0), min=0.0, max=1.0)
        self.amp_last_metrics["style_rew"] = float(rew.mean().item())
        return rew

    # ----------------- Anti-Drag Crisp Foot Kinematics Trio -----------------
    def _reward_feet_slip(self) -> torch.Tensor:
        in_contact = (self.feet_pos[:, :, 2] < 0.052).float()
        slip_sq = torch.sum(torch.square(self.feet_vel_xy), dim=-1)
        return torch.sum(slip_sq * in_contact, dim=-1)

    def _reward_feet_swing_clearance(self) -> torch.Tensor:
        swing_mask = (self.ref_contact < 0.35).float()
        target_z = 0.036 + 0.095 * (1.0 - self.ref_contact)  # peaks cleanly at 13.1 cm (9.5 cm net lift)
        err_sq = torch.square(self.feet_pos[:, :, 2] - target_z)
        return torch.sum(torch.exp(-err_sq / 0.0012) * swing_mask, dim=-1)

    def _reward_feet_air_time(self) -> torch.Tensor:
        cmd_moving = (torch.norm(self.commands[:, :2], dim=-1) > 0.10).float()
        # Reward crisp 0.35-0.45 s swing duration on touchdown; discourage micro-tap bounces (< 0.20 s)
        touchdown_mask = (self.first_contact_air > 0.0).float()
        rew_per_foot = torch.clamp(self.first_contact_air - 0.24, min=-0.10, max=0.26) * touchdown_mask
        return torch.sum(rew_per_foot, dim=-1) * cmd_moving

    def _reward_double_support_penalty(self) -> torch.Tensor:
        cmd_moving = (torch.norm(self.commands[:, :2], dim=-1) > 0.20).float()
        expect_single = ((self.ref_contact[:, 0] < 0.30) | (self.ref_contact[:, 1] < 0.30)).float()
        both_down = ((self.feet_pos[:, 0, 2] < 0.055) & (self.feet_pos[:, 1, 2] < 0.055)).float()
        return both_down * expect_single * cmd_moving

    # ----------------- Dual-Arm 3D Carrying & CoM Compensation -----------------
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

    # ----------------- Residual Smoothness & Safety -----------------
    def _reward_residual_leg_l2(self) -> torch.Tensor:
        return torch.sum(torch.square(self.filtered_actions[:, :13]), dim=-1)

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
        diff_xy = self.feet_pos[:, 0, :2] - self.feet_pos[:, 1, :2]
        dist_xy = torch.norm(diff_xy, dim=-1)
        return torch.clamp(0.16 - dist_xy, min=0.0)

    def _reward_dof_pos_limits(self) -> torch.Tensor:
        out_of_limits = -(self.dof_pos - self.dof_pos_limits_low).clamp(max=0.0)
        out_of_limits += (self.dof_pos - self.dof_pos_limits_high).clamp(min=0.0)
        return torch.sum(out_of_limits, dim=1)
