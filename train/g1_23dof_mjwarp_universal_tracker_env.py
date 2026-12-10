"""Native MuJoCo Warp 4.1.0 GPU RL Environment for Week 7:
Single Universal Unitree G1 23-DoF Whole-Body Motion Tracker.

Tracks ANY 50 Hz 23-DoF reference motion clip from our multi-source Unified Motion Library
(NVIDIA Kimodo-G1-RP-v1 text-to-motion + Meta FAIR AI4AnimationPy + HybrIK monocular RGB
video-to-G1) with ZERO clip-ID inputs, using:
  1. Full 23-DoF Reference Feedforward + Residual Control:
       q_target = q_ref(t) + a_res_filt * action_scale
     with EMA low-pass action filter (alpha=0.70) and 1-step latency.
  2. Clip-ID-Free Future-Window Actor Observation (113-dim):
       base_ang_vel(3), proj_grav(3), ref_lin_vel(3), ref_ang_vel(3), ref_pelvis_z_delta(1),
       q - q_ref(t) (23), dq (23), filtered_actions (23), q_ref(t+0.10s) - q (23),
       ref_contact(2), ref_future_vel_0.20s(3), ref_proj_grav(3).
  3. Exact Left/Right Mirror Symmetry Involution (g1_universal_symmetry_fn) for rsl_rl
     Symmetry Data Augmentation + Mirror Loss (ICRA 2024).
  4. 80% Reference State Initialization (RSI) + Mid-Episode Cosine-Blended Skill Chaining
     + Random ±0.32 m/s Velocity Perturbations every 5.0 s.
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

from g1_23dof_utils import (
    G1_23DOF_EFFORT_LIMITS,
    G1_23DOF_JOINT_NAMES,
    G1_23DOF_KDS,
    G1_23DOF_KPS,
    prepare_g1_23dof_clean_xml,
)

ACTION_EMA_ALPHA_W7 = 0.70

# Full 23-DoF residual scales: legs/waist ±0.25 rad, arms ±0.35 rad around q_ref(t)
G1_UNIVERSAL_ACTION_SCALE = [0.25] * 13 + [0.35] * 10

# Standing neutral pose (only used as fallback)
G1_UNIVERSAL_DEFAULT_ANGLES = [
    -0.10, 0.0, 0.0, 0.25, -0.15, 0.0,
    -0.10, 0.0, 0.0, 0.25, -0.15, 0.0,
    0.0,
    0.15, 0.20, 0.0, 0.90, 0.0,
    0.15, -0.20, 0.0, 0.90, 0.0,
]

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


def quat_rotate_inv_torch(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector v by the inverse of unit quaternion q (w, x, y, z)."""
    q_w = q[:, 0:1]
    q_vec = q[:, 1:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * torch.sum(q_vec * v, dim=-1, keepdim=True) * 2.0
    return a - b + c


def quat_rotate_torch(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector v by unit quaternion q (w, x, y, z)."""
    q_w = q[:, 0:1]
    q_vec = q[:, 1:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * torch.sum(q_vec * v, dim=-1, keepdim=True) * 2.0
    return a + b + c


def build_g1_universal_mjcf_model(mjcf_path: str | Path) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile cleaned 23-DoF G1 MJCF with IMPLICITFAST integrator and exact Unitree PD actuators."""
    clean_xml = prepare_g1_23dof_clean_xml(mjcf_path)
    spec = mujoco.MjSpec.from_file(str(clean_xml))
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [60.0, 60.0, 0.1]
    floor.contype = 1
    floor.conaffinity = 2
    floor.friction = [1.0, 0.005, 0.0001]
    floor.rgba = [0.22, 0.26, 0.32, 1.0]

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
    data.qpos[0:3] = [0.0, 0.0, 0.79]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:30] = G1_UNIVERSAL_DEFAULT_ANGLES
    data.ctrl[:] = G1_UNIVERSAL_DEFAULT_ANGLES
    mujoco.mj_forward(model, data)
    return model, data


def _mirror_dof23(x: torch.Tensor) -> torch.Tensor:
    perm = torch.tensor(_DOF_MIRROR_PERM, device=x.device, dtype=torch.long)
    sign = torch.tensor(_DOF_MIRROR_SIGN, device=x.device, dtype=x.dtype)
    return x[..., perm] * sign


def _mirror_policy_obs113(obs: torch.Tensor) -> torch.Tensor:
    """Exact L/R mirror involution of 113-dim Universal Tracker Actor observation."""
    m = obs.clone()
    # 0:3 base_ang_vel [wx, wy, wz] -> [-wx, +wy, -wz]
    m[..., 0] = -obs[..., 0]
    m[..., 2] = -obs[..., 2]
    # 3:6 projected_gravity [gx, gy, gz] -> [+gx, -gy, +gz]
    m[..., 4] = -obs[..., 4]
    # 6:9 ref_lin_vel_local [vx, vy, vz] -> [+vx, -vy, +vz]
    m[..., 7] = -obs[..., 7]
    # 9:12 ref_ang_vel_local [wx, wy, wz] -> [-wx, +wy, -wz]
    m[..., 9] = -obs[..., 9]
    m[..., 11] = -obs[..., 11]
    # 12:13 ref_pelvis_z_delta -> unchanged
    # 13:36 (q - q_ref), 36:59 dq, 59:82 filtered_actions, 82:105 (q_ref_fut - q)
    m[..., 13:36] = _mirror_dof23(obs[..., 13:36])
    m[..., 36:59] = _mirror_dof23(obs[..., 36:59])
    m[..., 59:82] = _mirror_dof23(obs[..., 59:82])
    m[..., 82:105] = _mirror_dof23(obs[..., 82:105])
    # 105:107 ref_contact [L, R] -> [R, L]
    m[..., 105] = obs[..., 106]
    m[..., 106] = obs[..., 105]
    # 107:110 future_vel_02s [vx, vy, wz] -> [+vx, -vy, -wz]
    m[..., 108] = -obs[..., 108]
    m[..., 109] = -obs[..., 109]
    # 110:113 ref_proj_grav [gx, gy, gz] -> [+gx, -gy, +gz]
    m[..., 111] = -obs[..., 111]
    return m


def _mirror_critic_obs124(cobs: torch.Tensor) -> torch.Tensor:
    """Exact L/R mirror involution of 124-dim Universal Tracker Critic observation."""
    m = cobs.clone()
    # 0:3 base_lin_vel [vx, vy, vz] -> [+vx, -vy, +vz]
    m[..., 1] = -cobs[..., 1]
    # 3:4 pelvis_z_err -> unchanged
    # 4:6 feet_z [L, R] -> [R, L]
    m[..., 4] = cobs[..., 5]
    m[..., 5] = cobs[..., 4]
    # 6:10 feet_vel_xy [lf_vx, lf_vy, rf_vx, rf_vy] -> [rf_vx, -rf_vy, lf_vx, -lf_vy]
    m[..., 6] = cobs[..., 8]
    m[..., 7] = -cobs[..., 9]
    m[..., 8] = cobs[..., 6]
    m[..., 9] = -cobs[..., 7]
    # 10:11 pelvis_z_raw_delta -> unchanged
    # 11:124 clean actor obs
    m[..., 11:124] = _mirror_policy_obs113(cobs[..., 11:124])
    return m


def g1_universal_symmetry_fn(
    env: Any,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """rsl_rl Symmetry data augmentation & mirror-loss callback."""
    obs_aug = None
    if obs is not None:
        if isinstance(obs, TensorDict):
            pol = obs["policy"]
            pol_aug = torch.cat([pol, _mirror_policy_obs113(pol)], dim=0)
            td_dict = {"policy": pol_aug}
            if "critic" in obs.keys():
                cri = obs["critic"]
                td_dict["critic"] = torch.cat([cri, _mirror_critic_obs124(cri)], dim=0)
            obs_aug = TensorDict(td_dict, batch_size=[pol_aug.shape[0]])
        else:
            obs_aug = torch.cat([obs, _mirror_policy_obs113(obs)], dim=0)

    act_aug = None
    if actions is not None:
        act_aug = torch.cat([actions, _mirror_dof23(actions)], dim=0)
    return obs_aug, act_aug


def verify_universal_symmetry_involution() -> None:
    p = torch.randn(4, 113)
    c = torch.randn(4, 124)
    a = torch.randn(4, 23)
    assert torch.allclose(_mirror_policy_obs113(_mirror_policy_obs113(p)), p, atol=1e-6)
    assert torch.allclose(_mirror_critic_obs124(_mirror_critic_obs124(c)), c, atol=1e-6)
    assert torch.allclose(_mirror_dof23(_mirror_dof23(a)), a, atol=1e-6)


def get_default_universal_tracker_cfg(motion_lib_path: str | Path) -> dict[str, Any]:
    return {
        "motion_lib_path": str(motion_lib_path),
        "num_actions": 23,
        "num_obs": 113,
        "num_privileged_obs": 124,
        "dt": 0.02,
        "substeps": 4,
        "episode_length_s": 16.0,
        "clip_actions": 100.0,
        "action_ema_alpha": ACTION_EMA_ALPHA_W7,
        "rsi_prob": 0.80,
        "blend_frames": 15,  # 0.30 s smooth cosine transition between chained skills!
        "simulate_action_latency": True,
        "add_obs_noise": True,
        "push_interval_s": 5.0,
        "max_push_vel_xy": 0.32,
        "early_term_pose_err_rad": 1.35,
        "obs_scales": {
            "lin_vel": 2.0,
            "ang_vel": 0.25,
            "dof_pos": 1.0,
            "dof_vel": 0.05,
        },
        "reward_scales": {
            "imitation_leg_pos": 4.5,
            "imitation_arm_pos": 3.5,
            "imitation_dof_vel": 1.2,
            "tracking_lin_vel": 3.5,
            "tracking_ang_vel": 2.5,
            "imitation_pelvis_z": 1.5,
            "imitation_orientation": 1.5,
            "imitation_contact": 1.0,
            "feet_slip": -1.2,
            "feet_air_time": 1.0,
            "alive": 0.50,
            "residual_l2": -0.12,
            "action_rate": -0.018,
            "action_jerk": -0.015,
            "dof_acc": -2.5e-7,
            "lin_vel_z": -0.60,
            "ang_vel_xy": -0.08,
            "dof_pos_limits": -5.0,
        },
    }


class G1UniversalTrackerEnv:
    """Week 7 Native MuJoCo Warp 4.1.0 GPU Environment for Universal 23-DoF Motion Tracking."""

    def __init__(
        self,
        mjcf_path: str | Path,
        motion_lib_path: str | Path,
        num_envs: int = 2048,
        cfg: dict[str, Any] | None = None,
        device: str = "cuda",
    ) -> None:
        verify_universal_symmetry_involution()
        self.cfg = get_default_universal_tracker_cfg(motion_lib_path) if cfg is None else cfg
        self.num_envs = num_envs
        self.num_actions = int(self.cfg["num_actions"])
        self.num_obs = int(self.cfg["num_obs"])
        self.num_privileged_obs = int(self.cfg["num_privileged_obs"])
        self.dt = float(self.cfg["dt"])
        self.substeps = int(self.cfg["substeps"])
        self.max_episode_length = math.ceil(float(self.cfg["episode_length_s"]) / self.dt)
        self.ema_alpha = float(self.cfg.get("action_ema_alpha", ACTION_EMA_ALPHA_W7))
        self.blend_frames = int(self.cfg.get("blend_frames", 15))
        self.device = torch.device(device)

        # ---- Load flat GPU-indexed multi-source motion library ----
        lib = np.load(str(motion_lib_path), allow_pickle=True)
        self.lib_q = torch.tensor(lib["q_ref"], device=self.device, dtype=torch.float32)
        self.lib_dq = torch.tensor(lib["dq_ref"], device=self.device, dtype=torch.float32)
        self.lib_rp = torch.tensor(lib["root_pos"], device=self.device, dtype=torch.float32)
        self.lib_rq = torch.tensor(lib["root_quat"], device=self.device, dtype=torch.float32)
        self.lib_lv = torch.tensor(lib["root_lin_vel_local"], device=self.device, dtype=torch.float32)
        self.lib_av = torch.tensor(lib["root_ang_vel_local"], device=self.device, dtype=torch.float32)
        self.lib_ct = torch.tensor(lib["contact_ref"], device=self.device, dtype=torch.float32)
        self.clip_offsets = torch.tensor(lib["clip_offsets"], device=self.device, dtype=torch.long)
        self.clip_lengths = torch.tensor(lib["clip_lengths"], device=self.device, dtype=torch.long)
        self.clip_is_cyclic = torch.tensor(lib["clip_is_cyclic"], device=self.device, dtype=torch.bool)
        self.clip_names = [str(s) for s in lib["clip_names"]]
        self.clip_sources = [str(s) for s in lib["clip_sources"]]
        self.num_clips = int(len(self.clip_offsets))

        # Precompute reference projected gravity in pelvis local frame for every library frame
        g_down = torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=torch.float32).expand(len(self.lib_rq), 3)
        self.lib_proj_grav = quat_rotate_inv_torch(self.lib_rq, g_down)

        self.leg_imitation_weights = torch.tensor(
            [1.4, 0.7, 0.6, 1.5, 1.2, 0.6, 1.4, 0.7, 0.6, 1.5, 1.2, 0.6, 0.8],
            device=self.device,
            dtype=torch.float32,
        )

        # ---- Build MuJoCo Warp 4.1.0 physics ----
        wp.init()
        self.mj_model, self.mj_data = build_g1_universal_mjcf_model(mjcf_path)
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

        self.left_foot_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.right_foot_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

        lows, highs = [], []
        for jname in G1_23DOF_JOINT_NAMES:
            jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            lo, hi = self.mj_model.jnt_range[jid]
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo) * 0.92
            lows.append(mid - half)
            highs.append(mid + half)
        self.dof_pos_limits_low = torch.tensor(lows, device=self.device, dtype=torch.float32)
        self.dof_pos_limits_high = torch.tensor(highs, device=self.device, dtype=torch.float32)

        self.default_dof_pos = torch.tensor(G1_UNIVERSAL_DEFAULT_ANGLES, device=self.device, dtype=torch.float32)
        self.action_scale = torch.tensor(G1_UNIVERSAL_ACTION_SCALE, device=self.device, dtype=torch.float32)
        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=torch.float32).repeat(num_envs, 1)

        # ---- State & motion-tracking buffers ----
        self.obs_buf = torch.zeros((num_envs, self.num_obs), device=self.device)
        self.priv_obs_buf = torch.zeros((num_envs, self.num_privileged_obs), device=self.device)
        self.rew_buf = torch.zeros((num_envs,), device=self.device)
        self.reset_buf = torch.ones((num_envs,), device=self.device, dtype=torch.bool)
        self.episode_length_buf = torch.zeros((num_envs,), device=self.device, dtype=torch.long)

        self.clip_ids = torch.zeros((num_envs,), device=self.device, dtype=torch.long)
        self.frame_ids = torch.zeros((num_envs,), device=self.device, dtype=torch.long)
        # Smooth cosine blend buffer for mid-episode skill transitions
        self.blend_rem = torch.zeros((num_envs,), device=self.device, dtype=torch.long)
        self.blend_src_q = torch.zeros((num_envs, 23), device=self.device)
        self.blend_src_dq = torch.zeros((num_envs, 23), device=self.device)
        self.blend_src_lv = torch.zeros((num_envs, 3), device=self.device)
        self.blend_src_av = torch.zeros((num_envs, 3), device=self.device)
        self.blend_src_pz = torch.full((num_envs,), 0.78, device=self.device)
        self.blend_src_pg = torch.tensor([0.0, 0.0, -1.0], device=self.device).repeat(num_envs, 1)

        self.actions = torch.zeros((num_envs, 23), device=self.device)
        self.filtered_actions = torch.zeros((num_envs, 23), device=self.device)
        self.last_filtered_actions = torch.zeros((num_envs, 23), device=self.device)
        self.last_actions = torch.zeros((num_envs, 23), device=self.device)
        self.last_last_actions = torch.zeros((num_envs, 23), device=self.device)
        self.last_dof_vel = torch.zeros((num_envs, 23), device=self.device)

        self.base_pos = torch.zeros((num_envs, 3), device=self.device)
        self.base_quat = torch.zeros((num_envs, 4), device=self.device)
        self.base_lin_vel = torch.zeros((num_envs, 3), device=self.device)
        self.base_ang_vel = torch.zeros((num_envs, 3), device=self.device)
        self.projected_gravity = torch.zeros((num_envs, 3), device=self.device)
        self.dof_pos = torch.zeros((num_envs, 23), device=self.device)
        self.dof_vel = torch.zeros((num_envs, 23), device=self.device)

        self.feet_pos = torch.zeros((num_envs, 2, 3), device=self.device)
        self.last_feet_pos = torch.zeros((num_envs, 2, 3), device=self.device)
        self.feet_vel_xy = torch.zeros((num_envs, 2, 2), device=self.device)
        self.feet_air_time = torch.zeros((num_envs, 2), device=self.device)
        self.last_contacts = torch.ones((num_envs, 2), device=self.device, dtype=torch.bool)

        # Current & future reference buffers
        self.ref_q = torch.zeros((num_envs, 23), device=self.device)
        self.ref_dq = torch.zeros((num_envs, 23), device=self.device)
        self.ref_lv = torch.zeros((num_envs, 3), device=self.device)
        self.ref_av = torch.zeros((num_envs, 3), device=self.device)
        self.ref_pz = torch.full((num_envs,), 0.78, device=self.device)
        self.ref_ct = torch.ones((num_envs, 2), device=self.device)
        self.ref_pg = torch.tensor([0.0, 0.0, -1.0], device=self.device).repeat(num_envs, 1)
        self.ref_q_fut = torch.zeros((num_envs, 23), device=self.device)
        self.ref_lv_fut = torch.zeros((num_envs, 3), device=self.device)
        self.ref_av_fut = torch.zeros((num_envs, 3), device=self.device)

        self.reward_scales = self.cfg["reward_scales"]
        self.reward_functions = {name: getattr(self, f"_reward_{name}") for name in self.reward_scales}
        self.episode_sums = {name: torch.zeros((num_envs,), device=self.device) for name in self.reward_scales}
        self.extras: dict[str, Any] = {"observations": {}}
        self.common_step_counter = 0

        self.reset()

    def _gather_ref(self, offset_frames: int = 0) -> tuple[torch.Tensor, ...]:
        lengths = self.clip_lengths[self.clip_ids]
        cyclic = self.clip_is_cyclic[self.clip_ids]
        f_raw = self.frame_ids + offset_frames
        f_cyc = torch.remainder(f_raw, lengths)
        f_clamp = torch.clamp(f_raw, max=lengths - 1)
        f = torch.where(cyclic, f_cyc, f_clamp)
        g_idx = self.clip_offsets[self.clip_ids] + f
        return (
            self.lib_q[g_idx],
            self.lib_dq[g_idx],
            self.lib_lv[g_idx],
            self.lib_av[g_idx],
            self.lib_rp[g_idx, 2],
            self.lib_ct[g_idx],
            self.lib_proj_grav[g_idx],
        )

    def _refresh_reference_buffers(self) -> None:
        q, dq, lv, av, pz, ct, pg = self._gather_ref(0)
        q_f, _, _, _, _, _, _ = self._gather_ref(5)
        _, _, lv_f, av_f, _, _, _ = self._gather_ref(10)

        # Apply smooth cosine transition blend if mid-episode clip transition is active
        mask = self.blend_rem > 0
        if mask.any():
            alpha = 0.5 * (1.0 - torch.cos(math.pi * (1.0 - self.blend_rem.float() / max(1, self.blend_frames))))
            a1 = torch.where(mask, alpha, torch.ones_like(alpha))
            a23 = a1.unsqueeze(-1)
            q = (1.0 - a23) * self.blend_src_q + a23 * q
            dq = (1.0 - a23) * self.blend_src_dq + a23 * dq
            lv = (1.0 - a23) * self.blend_src_lv + a23 * lv
            av = (1.0 - a23) * self.blend_src_av + a23 * av
            pz = (1.0 - a1) * self.blend_src_pz + a1 * pz
            pg = (1.0 - a23) * self.blend_src_pg + a23 * pg
            pg = pg / torch.clamp(torch.norm(pg, dim=-1, keepdim=True), min=1e-6)

        self.ref_q.copy_(q)
        self.ref_dq.copy_(dq)
        self.ref_lv.copy_(lv)
        self.ref_av.copy_(av)
        self.ref_pz.copy_(pz)
        self.ref_ct.copy_(ct)
        self.ref_pg.copy_(pg)
        self.ref_q_fut.copy_(q_f)
        self.ref_lv_fut.copy_(lv_f)
        self.ref_av_fut.copy_(av_f)

    def _advance_clip_frames(self) -> None:
        self.frame_ids += 1
        self.blend_rem = torch.clamp(self.blend_rem - 1, min=0)
        lengths = self.clip_lengths[self.clip_ids]
        cyclic = self.clip_is_cyclic[self.clip_ids]

        # Cyclic clips wrap modulo length
        wrap_mask = cyclic & (self.frame_ids >= lengths)
        if wrap_mask.any():
            self.frame_ids[wrap_mask] = 0

        # Non-cyclic clips reaching end -> seamlessly chain to a new random clip with 0.30 s cosine blend!
        end_mask = (~cyclic) & (self.frame_ids >= lengths)
        if end_mask.any():
            end_ids = torch.nonzero(end_mask, as_tuple=False).flatten()
            self.blend_src_q[end_ids] = self.ref_q[end_ids]
            self.blend_src_dq[end_ids] = self.ref_dq[end_ids]
            self.blend_src_lv[end_ids] = self.ref_lv[end_ids]
            self.blend_src_av[end_ids] = self.ref_av[end_ids]
            self.blend_src_pz[end_ids] = self.ref_pz[end_ids]
            self.blend_src_pg[end_ids] = self.ref_pg[end_ids]
            self.blend_rem[end_ids] = self.blend_frames
            self.clip_ids[end_ids] = torch.randint(0, self.num_clips, (len(end_ids),), device=self.device)
            self.frame_ids[end_ids] = 0

    def _update_state_buffers(self, update_foot_vel: bool = True) -> None:
        self.base_pos.copy_(self.qpos_t[:, 0:3])
        self.base_quat.copy_(self.qpos_t[:, 3:7])
        self.base_lin_vel.copy_(quat_rotate_inv_torch(self.base_quat, self.qvel_t[:, 0:3]))
        self.base_ang_vel.copy_(self.qvel_t[:, 3:6])
        self.projected_gravity.copy_(quat_rotate_inv_torch(self.base_quat, self.global_gravity))
        self.dof_pos.copy_(self.qpos_t[:, 7:30])
        self.dof_vel.copy_(self.qvel_t[:, 6:29])

        lf_pos = self.xpos_t[:, self.left_foot_bid, :]
        rf_pos = self.xpos_t[:, self.right_foot_bid, :]
        self.feet_pos[:, 0, :] = lf_pos
        self.feet_pos[:, 1, :] = rf_pos
        if update_foot_vel:
            self.feet_vel_xy.copy_((self.feet_pos[:, :, 0:2] - self.last_feet_pos[:, :, 0:2]) / self.dt)
        else:
            self.feet_vel_xy.zero_()

        self._refresh_reference_buffers()

    def _compute_observations(self) -> None:
        sc = self.cfg["obs_scales"]
        clean = torch.cat(
            [
                self.base_ang_vel * sc["ang_vel"],                          # 0:3
                self.projected_gravity,                                     # 3:6
                self.ref_lv * sc["lin_vel"],                                # 6:9
                self.ref_av * sc["ang_vel"],                                # 9:12
                (self.ref_pz - 0.78).unsqueeze(-1) * 3.0,                   # 12:13
                (self.dof_pos - self.ref_q) * sc["dof_pos"],                # 13:36
                self.dof_vel * sc["dof_vel"],                               # 36:59
                self.filtered_actions,                                      # 59:82
                (self.ref_q_fut - self.dof_pos) * sc["dof_pos"],            # 82:105
                self.ref_ct,                                                # 105:107
                self.ref_lv_fut[:, 0:2] * sc["lin_vel"],                    # 107:109
                self.ref_av_fut[:, 2:3] * sc["ang_vel"],                    # 109:110
                self.ref_pg,                                                # 110:113
            ],
            dim=-1,
        )
        self.priv_obs_buf.copy_(
            torch.cat(
                [
                    self.base_lin_vel * sc["lin_vel"],                      # 0:3
                    (self.base_pos[:, 2] - self.ref_pz).unsqueeze(-1) * 3.0,  # 3:4
                    self.feet_pos[:, :, 2] * 5.0,                           # 4:6
                    self.feet_vel_xy.reshape(self.num_envs, 4),             # 6:10
                    (self.base_pos[:, 2] - 0.78).unsqueeze(-1) * 3.0,       # 10:11
                    clean,                                                  # 11:124
                ],
                dim=-1,
            )
        )
        if self.cfg.get("add_obs_noise", True):
            noise = torch.zeros_like(clean)
            noise[:, 0:3] = (torch.rand_like(clean[:, 0:3]) * 2.0 - 1.0) * 0.05
            noise[:, 3:6] = (torch.rand_like(clean[:, 3:6]) * 2.0 - 1.0) * 0.025
            noise[:, 13:36] = (torch.rand_like(clean[:, 13:36]) * 2.0 - 1.0) * 0.01
            noise[:, 36:59] = (torch.rand_like(clean[:, 36:59]) * 2.0 - 1.0) * 0.075
            self.obs_buf.copy_(clean + noise)
        else:
            self.obs_buf.copy_(clean)

    def get_observations(self) -> TensorDict:
        return TensorDict(
            {"policy": self.obs_buf.clone(), "critic": self.priv_obs_buf.clone()},
            batch_size=[self.num_envs],
        )

    def reset_idx(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        # Uniform random clip selection across all clips + L/R mirrors
        cids = torch.randint(0, self.num_clips, (n,), device=self.device)
        self.clip_ids[env_ids] = cids
        lengths = self.clip_lengths[cids]

        # 80% RSI random interior frame, 20% clip start
        use_rsi = torch.rand(n, device=self.device) < float(self.cfg.get("rsi_prob", 0.80))
        max_start = torch.clamp(lengths - 35, min=1)
        rand_f = (torch.rand(n, device=self.device) * max_start.float()).long()
        fids = torch.where(use_rsi, rand_f, torch.zeros_like(rand_f))
        self.frame_ids[env_ids] = fids
        self.blend_rem[env_ids] = 0

        g_idx = self.clip_offsets[cids] + fids
        init_q = self.lib_q[g_idx]
        init_dq = self.lib_dq[g_idx]
        init_rp = self.lib_rp[g_idx]
        init_rq = self.lib_rq[g_idx]
        init_lv_local = self.lib_lv[g_idx]
        init_av_local = self.lib_av[g_idx]

        # Place on clean floor at random yaw/xy spread to keep parallel worlds clean
        self.qpos_t[env_ids, 0] = (torch.rand(n, device=self.device) * 2.0 - 1.0) * 0.10
        self.qpos_t[env_ids, 1] = (torch.rand(n, device=self.device) * 2.0 - 1.0) * 0.10
        self.qpos_t[env_ids, 2] = torch.clamp(init_rp[:, 2] + 0.015, min=0.52, max=0.92)
        self.qpos_t[env_ids, 3:7] = init_rq
        self.qpos_t[env_ids, 7:30] = init_q + (torch.rand((n, 23), device=self.device) * 2.0 - 1.0) * 0.02

        init_lv_world = quat_rotate_torch(init_rq, init_lv_local)
        self.qvel_t[env_ids, 0:3] = init_lv_world
        self.qvel_t[env_ids, 3:6] = init_av_local
        self.qvel_t[env_ids, 6:29] = init_dq * 0.5
        self.xfrc_t[env_ids, :, :] = 0.0
        self.ctrl_t[env_ids, :] = init_q

        self.actions[env_ids] = 0.0
        self.filtered_actions[env_ids] = 0.0
        self.last_filtered_actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0
        self.last_last_actions[env_ids] = 0.0
        self.last_dof_vel[env_ids] = init_dq * 0.5
        self.episode_length_buf[env_ids] = 0
        self.feet_air_time[env_ids] = 0.0
        self.last_contacts[env_ids] = True

        self.extras["episode"] = {}
        for k, buf in self.episode_sums.items():
            self.extras["episode"][f"rew_{k}"] = float(torch.mean(buf[env_ids]).item() / self.cfg["episode_length_s"])
            buf[env_ids] = 0.0

    def reset(self) -> tuple[TensorDict, dict[str, Any]]:
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        mjw.kinematics(self.m_gpu, self.d_gpu)
        self._update_state_buffers(update_foot_vel=False)
        self.last_feet_pos.copy_(self.feet_pos)
        self._compute_observations()
        return self.get_observations(), self.extras

    def _apply_random_pushes(self) -> None:
        max_v = float(self.cfg.get("max_push_vel_xy", 0.32))
        if max_v <= 0.0:
            return
        interval = max(1, int(round(float(self.cfg.get("push_interval_s", 5.0)) / self.dt)))
        if self.common_step_counter > 0 and (self.common_step_counter % interval == 0):
            dv = (torch.rand((self.num_envs, 2), device=self.device) * 2.0 - 1.0) * max_v
            self.qvel_t[:, 0:2] += dv

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, Any]]:
        clip_a = float(self.cfg["clip_actions"])
        actions = torch.clamp(actions, -clip_a, clip_a)
        self.last_last_actions.copy_(self.last_actions)
        self.last_actions.copy_(self.actions)
        self.actions.copy_(actions)

        filt = self.ema_alpha * actions + (1.0 - self.ema_alpha) * self.filtered_actions
        exec_actions = self.last_filtered_actions if self.cfg.get("simulate_action_latency", True) else filt
        self.last_filtered_actions.copy_(filt)
        self.filtered_actions.copy_(filt)

        target_pos = self.ref_q + exec_actions * self.action_scale
        self.ctrl_t.copy_(target_pos)
        self.last_dof_vel.copy_(self.dof_vel)
        self.last_feet_pos.copy_(self.feet_pos)

        self._apply_random_pushes()
        for _ in range(self.substeps):
            mjw.step(self.m_gpu, self.d_gpu)

        self.common_step_counter += 1
        self.episode_length_buf += 1
        self._advance_clip_frames()
        self._update_state_buffers(update_foot_vel=True)

        # Foot air-time tracking
        cur_contacts = self.feet_pos[:, :, 2] < 0.052
        first_contact = (self.feet_air_time > 0.0) & cur_contacts
        self.feet_air_time += self.dt
        self._first_contact_air_time = torch.where(first_contact, self.feet_air_time, torch.zeros_like(self.feet_air_time))
        self.feet_air_time = torch.where(cur_contacts, torch.zeros_like(self.feet_air_time), self.feet_air_time)
        self.last_contacts.copy_(cur_contacts)

        # Compute rewards
        self.rew_buf.zero_()
        for name, scale in self.reward_scales.items():
            r = self.reward_functions[name]() * scale * self.dt
            self.rew_buf += r
            self.episode_sums[name] += r

        # Early termination on fall or extreme pose divergence
        time_out = self.episode_length_buf >= self.max_episode_length
        fallen = (self.base_pos[:, 2] < 0.36) | (self.projected_gravity[:, 2] > -0.45)
        pose_err = torch.sqrt(torch.mean(torch.square(self.dof_pos - self.ref_q), dim=-1))
        diverged = pose_err > float(self.cfg.get("early_term_pose_err_rad", 1.35))
        nan_mask = torch.isnan(self.qpos_t).any(dim=-1) | torch.isnan(self.qvel_t).any(dim=-1)
        self.reset_buf = time_out | fallen | diverged | nan_mask

        self.extras["time_outs"] = time_out.float()
        reset_ids = torch.nonzero(self.reset_buf, as_tuple=False).flatten()
        if len(reset_ids) > 0:
            self.reset_idx(reset_ids)
            mjw.kinematics(self.m_gpu, self.d_gpu)
            self._update_state_buffers(update_foot_vel=False)
            self.last_feet_pos[reset_ids] = self.feet_pos[reset_ids]

        self._compute_observations()
        return self.get_observations(), self.rew_buf.clone(), self.reset_buf.clone(), self.extras

    # ==================== Reward Terms ====================
    def _reward_imitation_leg_pos(self) -> torch.Tensor:
        err = torch.square(self.dof_pos[:, :13] - self.ref_q[:, :13]) * self.leg_imitation_weights
        return torch.exp(-3.5 * torch.mean(err, dim=-1))

    def _reward_imitation_arm_pos(self) -> torch.Tensor:
        err = torch.mean(torch.square(self.dof_pos[:, 13:23] - self.ref_q[:, 13:23]), dim=-1)
        return torch.exp(-3.0 * err)

    def _reward_imitation_dof_vel(self) -> torch.Tensor:
        err = torch.mean(torch.square(self.dof_vel - self.ref_dq), dim=-1)
        return torch.exp(-0.12 * err)

    def _reward_tracking_lin_vel(self) -> torch.Tensor:
        err = torch.sum(torch.square(self.base_lin_vel[:, 0:2] - self.ref_lv[:, 0:2]), dim=-1)
        return torch.exp(-err / 0.16)

    def _reward_tracking_ang_vel(self) -> torch.Tensor:
        err = torch.square(self.base_ang_vel[:, 2] - self.ref_av[:, 2])
        return torch.exp(-err / 0.25)

    def _reward_imitation_pelvis_z(self) -> torch.Tensor:
        return torch.exp(-torch.square((self.base_pos[:, 2] - self.ref_pz) / 0.08))

    def _reward_imitation_orientation(self) -> torch.Tensor:
        err = torch.sum(torch.square(self.projected_gravity - self.ref_pg), dim=-1)
        return torch.exp(-err / 0.08)

    def _reward_imitation_contact(self) -> torch.Tensor:
        actual = (self.feet_pos[:, :, 2] < 0.055).float()
        return 1.0 - 0.5 * torch.sum(torch.abs(actual - self.ref_ct), dim=-1)

    def _reward_feet_slip(self) -> torch.Tensor:
        stance = (self.feet_pos[:, :, 2] < 0.050).float()
        spd = torch.norm(self.feet_vel_xy, dim=-1)
        return torch.sum(spd * stance, dim=-1)

    def _reward_feet_air_time(self) -> torch.Tensor:
        moving = (torch.norm(self.ref_lv[:, 0:2], dim=-1) > 0.20).float()
        rew = torch.sum(torch.clamp(self._first_contact_air_time - 0.22, -0.15, 0.30), dim=-1)
        return rew * moving

    def _reward_alive(self) -> torch.Tensor:
        return torch.ones((self.num_envs,), device=self.device)

    def _reward_residual_l2(self) -> torch.Tensor:
        return torch.mean(torch.square(self.filtered_actions), dim=-1)

    def _reward_action_rate(self) -> torch.Tensor:
        return torch.sum(torch.square(self.actions - self.last_actions), dim=-1)

    def _reward_action_jerk(self) -> torch.Tensor:
        return torch.sum(torch.square(self.actions - 2.0 * self.last_actions + self.last_last_actions), dim=-1)

    def _reward_dof_acc(self) -> torch.Tensor:
        return torch.sum(torch.square((self.dof_vel - self.last_dof_vel) / self.dt), dim=-1)

    def _reward_lin_vel_z(self) -> torch.Tensor:
        return torch.square(self.base_lin_vel[:, 2] - self.ref_lv[:, 2])

    def _reward_ang_vel_xy(self) -> torch.Tensor:
        return torch.sum(torch.square(self.base_ang_vel[:, 0:2] - self.ref_av[:, 0:2]), dim=-1)

    def _reward_dof_pos_limits(self) -> torch.Tensor:
        lo = torch.clamp(self.dof_pos_limits_low - self.dof_pos, min=0.0)
        hi = torch.clamp(self.dof_pos - self.dof_pos_limits_high, min=0.0)
        return torch.sum(lo + hi, dim=-1)
