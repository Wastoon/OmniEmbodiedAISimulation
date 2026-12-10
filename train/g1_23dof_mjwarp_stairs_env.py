"""Direction B: Native MuJoCo Warp 4.1.0 Zero-Copy GPU RL Environment for Unitree G1 23-DoF
Climbing & Descending a 6-Step Staircase (Zero Cross-Engine Sim2Sim Gap!).

Shared staircase geometry (6 ascending +5.5cm steps -> +33cm plateau -> 6 descending -5.5cm steps)
is compiled identically in V100 mujoco_warp 4.1.0 (training) and Mac native MuJoCo 4.1.0 (Sim2Sim).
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
    G1_23DOF_DEFAULT_ANGLES,
    G1_23DOF_EFFORT_LIMITS,
    G1_23DOF_JOINT_NAMES,
    G1_23DOF_KDS,
    G1_23DOF_KPS,
    prepare_g1_23dof_clean_xml,
)

# Staircase Geometry Constants (identical across V100 mujoco_warp and Mac MuJoCo 4.1!)
STAIR_START_X = 1.20
STAIR_NUM_STEPS = 7
STAIR_TREAD_W = 0.45      # 45 cm tread depth (comfortable bipedal footstep)
STAIR_RISER_H = 0.045     # 4.5 cm per step -> 7 * 4.5 = 31.5 cm total climb!
STAIR_PLATEAU_W = 1.60    # 1.60 m flat summit plateau
STAIR_HALF_Y = 25.0       # wide enough for arbitrary parallel rollouts

STAIR_ASC_END_X = STAIR_START_X + STAIR_NUM_STEPS * STAIR_TREAD_W          # 4.35 m
STAIR_PLAT_END_X = STAIR_ASC_END_X + STAIR_PLATEAU_W                       # 5.95 m
STAIR_DESC_END_X = STAIR_PLAT_END_X + STAIR_NUM_STEPS * STAIR_TREAD_W      # 9.10 m
STAIR_PEAK_H = STAIR_NUM_STEPS * STAIR_RISER_H                             # 0.315 m

# 9-point forward elevation profile offsets in robot heading frame (meters)
ACTOR_SCAN_DX = np.array([-0.20, 0.00, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05], dtype=np.float32)


def stair_height_np(x: np.ndarray) -> np.ndarray:
    """Exact analytical top-surface height h(x) of the 6-up / plateau / 6-down staircase."""
    x = np.asarray(x, dtype=np.float32)
    h = np.zeros_like(x, dtype=np.float32)

    # Ascending steps k = 1..6: [start + (k-1)*w, start + k*w) -> height = k * riser_h
    asc_mask = (x >= STAIR_START_X) & (x < STAIR_ASC_END_X)
    if np.any(asc_mask):
        step_k = np.floor((x[asc_mask] - STAIR_START_X) / STAIR_TREAD_W) + 1.0
        step_k = np.clip(step_k, 1.0, float(STAIR_NUM_STEPS))
        h[asc_mask] = step_k * STAIR_RISER_H

    # Summit plateau
    plat_mask = (x >= STAIR_ASC_END_X) & (x < STAIR_PLAT_END_X)
    h[plat_mask] = STAIR_PEAK_H

    # Descending steps: [plat_end + (k-1)*w, plat_end + k*w) -> height = (N - k) * riser_h
    desc_mask = (x >= STAIR_PLAT_END_X) & (x < STAIR_DESC_END_X)
    if np.any(desc_mask):
        step_k = np.floor((x[desc_mask] - STAIR_PLAT_END_X) / STAIR_TREAD_W) + 1.0
        step_k = np.clip(step_k, 1.0, float(STAIR_NUM_STEPS))
        h[desc_mask] = np.maximum(0.0, (float(STAIR_NUM_STEPS) - step_k) * STAIR_RISER_H)

    return h


def stair_height_torch(x: torch.Tensor) -> torch.Tensor:
    """Exact GPU vectorized staircase top-surface height h(x)."""
    h = torch.zeros_like(x, dtype=torch.float32)

    asc_mask = (x >= STAIR_START_X) & (x < STAIR_ASC_END_X)
    step_k_asc = torch.clamp(torch.floor((x - STAIR_START_X) / STAIR_TREAD_W) + 1.0, 1.0, float(STAIR_NUM_STEPS))
    h = torch.where(asc_mask, step_k_asc * STAIR_RISER_H, h)

    plat_mask = (x >= STAIR_ASC_END_X) & (x < STAIR_PLAT_END_X)
    h = torch.where(plat_mask, torch.full_like(h, STAIR_PEAK_H), h)

    desc_mask = (x >= STAIR_PLAT_END_X) & (x < STAIR_DESC_END_X)
    step_k_desc = torch.clamp(torch.floor((x - STAIR_PLAT_END_X) / STAIR_TREAD_W) + 1.0, 1.0, float(STAIR_NUM_STEPS))
    h = torch.where(desc_mask, torch.clamp((float(STAIR_NUM_STEPS) - step_k_desc) * STAIR_RISER_H, min=0.0), h)

    return h


def build_g1_stairs_mjcf_model(mjcf_path: str | Path) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile cleaned 23-DoF G1 + analytic primitive box staircase in MuJoCo 4.1 MjSpec."""
    clean_xml = prepare_g1_23dof_clean_xml(mjcf_path)
    spec = mujoco.MjSpec.from_file(str(clean_xml))
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    # Ground plane
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [60.0, 60.0, 0.1]
    floor.contype = 1
    floor.conaffinity = 2
    floor.friction = [1.0, 0.005, 0.0001]
    floor.rgba = [0.22, 0.26, 0.32, 1.0]

    def add_box(name: str, x0: float, x1: float, top_z: float, rgba: list[float]) -> None:
        if top_z <= 1e-4:
            return
        g = spec.worldbody.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        cx = 0.5 * (x0 + x1)
        hx = 0.5 * (x1 - x0)
        hz = 0.5 * top_z
        g.pos = [cx, 0.0, hz]
        g.size = [hx, STAIR_HALF_Y, hz]
        g.contype = 1
        g.conaffinity = 2
        g.friction = [1.0, 0.005, 0.0001]
        g.rgba = rgba

    # 6 Ascending Steps (cool blue-teal gradient for clear visual depth)
    for k in range(1, STAIR_NUM_STEPS + 1):
        x0 = STAIR_START_X + (k - 1) * STAIR_TREAD_W
        x1 = x0 + STAIR_TREAD_W
        tz = k * STAIR_RISER_H
        c = 0.25 + 0.08 * k
        add_box(f"stair_up_{k}", x0, x1, tz, [0.18, c * 0.72, c, 1.0])

    # Summit Plateau (warm amber-gold highlight)
    add_box("stair_plateau", STAIR_ASC_END_X, STAIR_PLAT_END_X, STAIR_PEAK_H, [0.82, 0.62, 0.22, 1.0])

    # 5 Non-zero Descending Steps (k=1..5 -> heights 5..1 * riser_h; k=6 is ground z=0)
    for k in range(1, STAIR_NUM_STEPS):
        x0 = STAIR_PLAT_END_X + (k - 1) * STAIR_TREAD_W
        x1 = x0 + STAIR_TREAD_W
        tz = (STAIR_NUM_STEPS - k) * STAIR_RISER_H
        c = 0.25 + 0.08 * (STAIR_NUM_STEPS - k)
        add_box(f"stair_down_{k}", x0, x1, tz, [0.22, c, 0.62, 1.0])

    # Configure exact PD actuators matching Unitree G1 23-DoF limits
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
    data.qpos[0:3] = [0.0, 0.0, 0.80]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for i, a in enumerate(qpos_idx):
        data.qpos[a] = float(G1_23DOF_DEFAULT_ANGLES[i])
    data.ctrl[:] = G1_23DOF_DEFAULT_ANGLES
    mujoco.mj_forward(model, data)
    return model, data


def quat_rotate_inv_torch(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qw = q[:, 0:1]
    qv = -q[:, 1:4]
    return (
        v * (2.0 * qw * qw - 1.0)
        + torch.cross(qv, v, dim=-1) * qw * 2.0
        + qv * torch.sum(qv * v, dim=-1, keepdim=True) * 2.0
    )


def get_default_mjwarp_stairs_cfg() -> dict[str, Any]:
    return {
        "num_actions": 23,
        "num_obs": 89,              # 80D proprio + 9D forward elevation profile
        "num_privileged_obs": 117,  # 3D base_lin_vel + 25D 5x5 height scan + 89D clean actor obs
        "dt": 0.02,
        "substeps": 4,
        "episode_length_s": 20.0,
        "resampling_time_s": 5.0,
        "action_scale": 0.25,
        "clip_actions": 100.0,
        "base_init_height": 0.79,
        "gait_period_s": 0.8,
        "simulate_action_latency": True,
        "add_obs_noise": True,
        "push_interval_s": 6.0,
        "max_push_vel_xy": 0.30,
        "command_ranges": {
            "lin_vel_x": [0.45, 0.85],
            "lin_vel_y": [-0.08, 0.08],
            "ang_vel_z": [-0.10, 0.10],
        },
        "obs_scales": {
            "lin_vel": 2.0,
            "ang_vel": 0.25,
            "dof_pos": 1.0,
            "dof_vel": 0.05,
        },
        "reward_scales": {
            "tracking_lin_vel": 2.0,
            "tracking_ang_vel": 1.2,
            "heading_align": 1.0,
            "alive": 0.20,
            "contact": 0.25,
            "feet_swing_height": -22.0,
            "lin_vel_z": -0.8,
            "ang_vel_xy": -0.05,
            "orientation": -1.5,
            "base_height": -8.0,
            "hip_pos": -0.8,
            "upper_body_pose": -0.40,
            "arm_swing_sync": 0.45,
            "action_rate": -0.015,
            "dof_acc": -2.5e-7,
            "dof_vel": -1e-3,
            "dof_pos_limits": -5.0,
        },
    }


class G1StairsMuJoCoWarpEnv:
    """rsl_rl-compatible zero-copy GPU RL environment running natively on mujoco_warp 4.1.0."""

    def __init__(self, mjcf_path: str | Path, num_envs: int = 2048, cfg: dict[str, Any] | None = None, device: str = "cuda") -> None:
        self.cfg = get_default_mjwarp_stairs_cfg() if cfg is None else cfg
        self.num_envs = num_envs
        self.num_actions = int(self.cfg["num_actions"])
        self.num_obs = int(self.cfg["num_obs"])
        self.num_privileged_obs = int(self.cfg["num_privileged_obs"])
        self.dt = float(self.cfg["dt"])
        self.substeps = int(self.cfg["substeps"])
        self.max_episode_length = math.ceil(float(self.cfg["episode_length_s"]) / self.dt)
        self.device = torch.device(device)

        wp.init()
        self.mj_model, self.mj_data = build_g1_stairs_mjcf_model(mjcf_path)
        self.m_gpu = mjw.put_model(self.mj_model)
        if hasattr(self.m_gpu, "opt") and hasattr(self.m_gpu.opt, "warn_overflow"):
            self.m_gpu.opt.warn_overflow = 0
        # nconmax=24 / njmax=64 is 3-4x faster than njmax=128 in tiled Cholesky while covering upright foot contacts!
        self.d_gpu = mjw.put_data(self.mj_model, self.mj_data, nworld=num_envs, nconmax=24, njmax=64)

        # Zero-copy PyTorch views into Warp GPU arrays
        self.qpos_t = wp.to_torch(self.d_gpu.qpos)   # (N, 30)
        self.qvel_t = wp.to_torch(self.d_gpu.qvel)   # (N, 29)
        self.ctrl_t = wp.to_torch(self.d_gpu.ctrl)   # (N, 23)
        self.xpos_t = wp.to_torch(self.d_gpu.xpos)   # (N, nbody, 3)

        self.left_foot_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.right_foot_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

        # Joint limits for soft limit penalty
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

        self.default_dof_pos = torch.tensor(G1_23DOF_DEFAULT_ANGLES, device=self.device, dtype=torch.float32)
        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=torch.float32).repeat(num_envs, 1)
        self.actor_scan_dx = torch.tensor(ACTOR_SCAN_DX, device=self.device, dtype=torch.float32)

        # 5x5 critic elevation grid offsets
        gx = torch.linspace(-0.5, 0.9, 5, device=self.device)
        gy = torch.linspace(-0.4, 0.4, 5, device=self.device)
        mx, my = torch.meshgrid(gx, gy, indexing="ij")
        self.critic_scan_ox = mx.reshape(1, 25)
        self.critic_scan_oy = my.reshape(1, 25)

        self.upper_reg_idx = [12, 14, 15, 16, 17, 19, 20, 21, 22]
        self.l_sh_pitch_idx = 13
        self.r_sh_pitch_idx = 18

        # Buffers
        self.obs_buf = torch.zeros((num_envs, self.num_obs), device=self.device)
        self.priv_obs_buf = torch.zeros((num_envs, self.num_privileged_obs), device=self.device)
        self.rew_buf = torch.zeros((num_envs,), device=self.device)
        self.reset_buf = torch.ones((num_envs,), device=self.device, dtype=torch.bool)
        self.episode_length_buf = torch.zeros((num_envs,), device=self.device, dtype=torch.long)
        self.commands = torch.zeros((num_envs, 3), device=self.device)
        self.actions = torch.zeros((num_envs, self.num_actions), device=self.device)
        self.last_actions = torch.zeros_like(self.actions)
        self.last_dof_vel = torch.zeros((num_envs, self.num_actions), device=self.device)

        self.base_pos = torch.zeros((num_envs, 3), device=self.device)
        self.base_quat = torch.zeros((num_envs, 4), device=self.device)
        self.base_yaw = torch.zeros((num_envs,), device=self.device)
        self.base_lin_vel = torch.zeros((num_envs, 3), device=self.device)
        self.base_ang_vel = torch.zeros((num_envs, 3), device=self.device)
        self.projected_gravity = torch.zeros((num_envs, 3), device=self.device)
        self.dof_pos = torch.zeros((num_envs, self.num_actions), device=self.device)
        self.dof_vel = torch.zeros((num_envs, self.num_actions), device=self.device)
        self.feet_pos = torch.zeros((num_envs, 2, 3), device=self.device)
        self.base_terrain_h = torch.zeros((num_envs,), device=self.device)
        self.feet_terrain_h = torch.zeros((num_envs, 2), device=self.device)
        self.actor_height_scan = torch.zeros((num_envs, 9), device=self.device)
        self.critic_height_scan = torch.zeros((num_envs, 25), device=self.device)
        self.phase = torch.zeros((num_envs,), device=self.device)
        self.leg_phase = torch.zeros((num_envs, 2), device=self.device)
        self.max_climbed_h = torch.zeros((num_envs,), device=self.device)

        s = self.cfg["obs_scales"]
        self.commands_scale = torch.tensor([s["lin_vel"], s["lin_vel"], s["ang_vel"]], device=self.device)
        self.noise_vec = torch.zeros((self.num_obs,), device=self.device)
        self.noise_vec[0:3] = 0.2 * s["ang_vel"]
        self.noise_vec[3:6] = 0.05
        self.noise_vec[9 : 9 + 23] = 0.01 * s["dof_pos"]
        self.noise_vec[9 + 23 : 9 + 46] = 1.5 * s["dof_vel"]
        self.noise_vec[80:89] = 0.015  # 1.5 cm lidar/elevation noise

        self.reward_scales = {k: float(v) * self.dt for k, v in self.cfg["reward_scales"].items()}
        self.reward_functions = {name: getattr(self, f"_reward_{name}") for name in self.reward_scales}
        self.episode_sums = {name: torch.zeros((num_envs,), device=self.device) for name in self.reward_scales}

        self.step_counter = 0
        self.extras: dict[str, Any] = {}
        self.reset()

    def _resample_commands(self, envs_idx: torch.Tensor) -> None:
        if len(envs_idx) == 0:
            return
        r = self.cfg["command_ranges"]
        n = len(envs_idx)
        self.commands[envs_idx, 0] = torch.empty(n, device=self.device).uniform_(*r["lin_vel_x"])
        self.commands[envs_idx, 1] = torch.empty(n, device=self.device).uniform_(*r["lin_vel_y"])
        self.commands[envs_idx, 2] = torch.empty(n, device=self.device).uniform_(*r["ang_vel_z"])

    def _update_state_buffers(self) -> None:
        self.base_pos[:] = self.qpos_t[:, 0:3]
        self.base_quat[:] = self.qpos_t[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inv_torch(self.base_quat, self.qvel_t[:, 0:3])
        self.base_ang_vel[:] = self.qvel_t[:, 3:6]  # MuJoCo freejoint angular velocity is already body-frame!
        self.projected_gravity[:] = quat_rotate_inv_torch(self.base_quat, self.global_gravity)
        self.dof_pos[:] = self.qpos_t[:, 7:30]
        self.dof_vel[:] = self.qvel_t[:, 6:29]

        self.feet_pos[:, 0, :] = self.xpos_t[:, self.left_foot_bid, :]
        self.feet_pos[:, 1, :] = self.xpos_t[:, self.right_foot_bid, :]

        self.base_terrain_h[:] = stair_height_torch(self.base_pos[:, 0])
        self.feet_terrain_h[:, 0] = stair_height_torch(self.feet_pos[:, 0, 0])
        self.feet_terrain_h[:, 1] = stair_height_torch(self.feet_pos[:, 1, 0])
        self.max_climbed_h = torch.maximum(self.max_climbed_h, self.base_terrain_h)

        # Heading-aligned forward 9-point Actor elevation profile + 5x5 Critic scan
        qw, qx, qy, qz = self.base_quat[:, 0], self.base_quat[:, 1], self.base_quat[:, 2], self.base_quat[:, 3]
        yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        self.base_yaw[:] = yaw
        cy = torch.cos(yaw).unsqueeze(1)
        sy = torch.sin(yaw).unsqueeze(1)

        scan_x = self.base_pos[:, 0:1] + cy * self.actor_scan_dx.unsqueeze(0)
        scan_h = stair_height_torch(scan_x)
        self.actor_height_scan[:] = torch.clamp(scan_h - self.base_terrain_h.unsqueeze(1), -0.5, 0.5)

        c_wx = self.base_pos[:, 0:1] + cy * self.critic_scan_ox - sy * self.critic_scan_oy
        c_h = stair_height_torch(c_wx)
        self.critic_height_scan[:] = torch.clamp(self.base_pos[:, 2:3] - c_h - 0.78, -0.5, 0.5)

        period = float(self.cfg["gait_period_s"])
        self.phase[:] = ((self.episode_length_buf.float() * self.dt) % period) / period
        self.leg_phase[:, 0] = self.phase
        self.leg_phase[:, 1] = (self.phase + 0.5) % 1.0

    def _compute_observations(self) -> None:
        s = self.cfg["obs_scales"]
        sin_p = torch.sin(2.0 * math.pi * self.phase).unsqueeze(1)
        cos_p = torch.cos(2.0 * math.pi * self.phase).unsqueeze(1)
        clean_actor = torch.cat(
            [
                self.base_ang_vel * s["ang_vel"],
                self.projected_gravity,
                self.commands * self.commands_scale,
                (self.dof_pos - self.default_dof_pos) * s["dof_pos"],
                self.dof_vel * s["dof_vel"],
                self.actions,
                sin_p,
                cos_p,
                self.actor_height_scan,
            ],
            dim=-1,
        )
        self.priv_obs_buf = torch.cat(
            [self.base_lin_vel * s["lin_vel"], self.critic_height_scan, clean_actor], dim=-1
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

    def reset_idx(self, envs_idx: torch.Tensor) -> None:
        if len(envs_idx) == 0:
            return
        n = len(envs_idx)
        # Diverse spawn along flat start + ascending + plateau + descending stairs (all within [-0.5, 6.5] m)
        sx = torch.empty(n, device=self.device).uniform_(-0.5, 6.5)
        sy = torch.empty(n, device=self.device).uniform_(-12.0, 12.0)
        sz = stair_height_torch(sx) + float(self.cfg["base_init_height"])

        noise = torch.empty((n, self.num_actions), device=self.device).uniform_(-0.04, 0.04)
        init_dof = self.default_dof_pos.unsqueeze(0) + noise

        self.qpos_t[envs_idx, 0] = sx
        self.qpos_t[envs_idx, 1] = sy
        self.qpos_t[envs_idx, 2] = sz
        self.qpos_t[envs_idx, 3] = 1.0
        self.qpos_t[envs_idx, 4:7] = 0.0
        self.qpos_t[envs_idx, 7:30] = init_dof
        self.qvel_t[envs_idx, :] = 0.0
        self.ctrl_t[envs_idx, :] = init_dof

        self.last_actions[envs_idx] = 0.0
        self.actions[envs_idx] = 0.0
        self.last_dof_vel[envs_idx] = 0.0

        log_dict = {}
        for key in self.episode_sums:
            log_dict[f"Episode_Reward/{key}"] = (
                torch.mean(self.episode_sums[key][envs_idx]).item() / float(self.cfg["episode_length_s"])
            )
            self.episode_sums[key][envs_idx] = 0.0
        log_dict["Metrics/lin_vel_x_mean"] = torch.mean(self.base_lin_vel[envs_idx, 0]).item()
        log_dict["Metrics/max_climbed_h_m"] = torch.mean(self.max_climbed_h[envs_idx]).item()
        log_dict["Metrics/ep_len_mean"] = torch.mean(self.episode_length_buf[envs_idx].float()).item()
        self.extras["log"] = log_dict

        self.episode_length_buf[envs_idx] = 0
        self.max_climbed_h[envs_idx] = stair_height_torch(sx)
        self.reset_buf[envs_idx] = True
        self._resample_commands(envs_idx)

    def reset(self) -> TensorDict:
        self.reset_buf[:] = True
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        mjw.kinematics(self.m_gpu, self.d_gpu)
        self._update_state_buffers()
        self._compute_observations()
        return self.get_observations()

    def step(self, actions: torch.Tensor):
        clip = float(self.cfg["clip_actions"])
        self.actions = torch.clamp(actions, -clip, clip)
        exec_actions = self.last_actions if self.cfg["simulate_action_latency"] else self.actions
        target_dof_pos = exec_actions * float(self.cfg["action_scale"]) + self.default_dof_pos
        self.ctrl_t.copy_(target_dof_pos)

        self.last_dof_vel[:] = self.dof_vel
        for _ in range(self.substeps):
            mjw.step(self.m_gpu, self.d_gpu)

        self.step_counter += 1
        self.episode_length_buf += 1
        self._update_state_buffers()

        push_steps = int(float(self.cfg["push_interval_s"]) / self.dt)
        if push_steps > 0 and self.step_counter % push_steps == 0:
            max_v = float(self.cfg["max_push_vel_xy"])
            self.qvel_t[:, 0:2] += torch.empty((self.num_envs, 2), device=self.device).uniform_(-max_v, max_v)

        resample_steps = int(float(self.cfg["resampling_time_s"]) / self.dt)
        envs_to_resample = (self.episode_length_buf % resample_steps == 0).nonzero(as_tuple=False).flatten()
        self._resample_commands(envs_to_resample)

        self.rew_buf.zero_()
        for name, fn in self.reward_functions.items():
            r = fn() * self.reward_scales[name]
            self.rew_buf += r
            self.episode_sums[name] += r

        # Anti-reward-hacking: terminate immediately if robot turns away from staircase (|yaw| > 40 deg)!
        rel_z = self.base_pos[:, 2] - self.base_terrain_h
        time_out = self.episode_length_buf >= self.max_episode_length
        bad_nan = torch.isnan(self.qpos_t).any(dim=-1) | torch.isnan(self.qvel_t).any(dim=-1)
        fell = (rel_z < 0.42) | (self.projected_gravity[:, 2] > -0.5) | (self.base_yaw.abs() > 0.70) | bad_nan
        self.reset_buf = time_out | fell
        self.extras["time_outs"] = time_out

        reset_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if len(reset_ids) > 0:
            self.reset_idx(reset_ids)
            mjw.kinematics(self.m_gpu, self.d_gpu)
            self._update_state_buffers()

        self._compute_observations()
        self.last_actions[:] = self.actions
        return self.get_observations(), self.rew_buf.clone(), self.reset_buf.clone(), self.extras

    # ----------------- Staircase Whole-Body Rewards -----------------
    def _reward_tracking_lin_vel(self) -> torch.Tensor:
        # Track world +x velocity directly so turning sideways yields ZERO forward reward!
        err_x = torch.square(self.commands[:, 0] - self.qvel_t[:, 0])
        err_y = torch.square(self.commands[:, 1] - self.qvel_t[:, 1])
        return torch.exp(-(err_x + err_y) / 0.25)

    def _reward_tracking_ang_vel(self) -> torch.Tensor:
        err = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-err / 0.25)

    def _reward_heading_align(self) -> torch.Tensor:
        # Reward facing straight toward +x staircase axis (yaw ~= 0)
        return torch.exp(-torch.square(self.base_yaw) / 0.15)

    def _reward_alive(self) -> torch.Tensor:
        return torch.ones((self.num_envs,), device=self.device)

    def _reward_contact(self) -> torch.Tensor:
        # Geometric stair-relative foot contact indicator (ankle_roll_link center ~0.03-0.05m above step when planted)
        rel_foot_z = self.feet_pos[:, :, 2] - self.feet_terrain_h
        res = torch.zeros((self.num_envs,), device=self.device)
        for i in range(2):
            is_stance = self.leg_phase[:, i] < 0.55
            contact = rel_foot_z[:, i] < 0.065
            res += (~(contact ^ is_stance)).float()
        return res

    def _reward_feet_swing_height(self) -> torch.Tensor:
        # Higher swing clearance (0.14m above local step) to cleanly clear 5.5cm stair risers!
        rel_foot_z = self.feet_pos[:, :, 2] - self.feet_terrain_h
        swing_mask = (self.leg_phase >= 0.55).float()
        pos_error = torch.square(rel_foot_z - 0.145) * swing_mask
        return torch.sum(pos_error, dim=1)

    def _reward_lin_vel_z(self) -> torch.Tensor:
        # Light vertical velocity damping (don't over-penalize climbing stairs!)
        return torch.square(self.base_lin_vel[:, 2])

    def _reward_ang_vel_xy(self) -> torch.Tensor:
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_orientation(self) -> torch.Tensor:
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _reward_base_height(self) -> torch.Tensor:
        rel_z = self.base_pos[:, 2] - self.base_terrain_h
        return torch.square(rel_z - 0.78)

    def _reward_hip_pos(self) -> torch.Tensor:
        return torch.sum(torch.square(self.dof_pos[:, [1, 2, 7, 8]]), dim=1)

    def _reward_upper_body_pose(self) -> torch.Tensor:
        diff = self.dof_pos[:, self.upper_reg_idx] - self.default_dof_pos[self.upper_reg_idx]
        return torch.sum(torch.square(diff), dim=1)

    def _reward_arm_swing_sync(self) -> torch.Tensor:
        vel_scale = torch.clamp(self.commands[:, 0] / 0.8, 0.0, 1.2)
        target_l = self.default_dof_pos[self.l_sh_pitch_idx] - 0.30 * vel_scale * torch.sin(2.0 * math.pi * self.phase)
        target_r = self.default_dof_pos[self.r_sh_pitch_idx] + 0.30 * vel_scale * torch.sin(2.0 * math.pi * self.phase)
        err = torch.square(self.dof_pos[:, self.l_sh_pitch_idx] - target_l) + torch.square(
            self.dof_pos[:, self.r_sh_pitch_idx] - target_r
        )
        return torch.exp(-err / 0.15)

    def _reward_action_rate(self) -> torch.Tensor:
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_dof_acc(self) -> torch.Tensor:
        return torch.sum(torch.square((self.dof_vel - self.last_dof_vel) / self.dt), dim=1)

    def _reward_dof_vel(self) -> torch.Tensor:
        return torch.sum(torch.square(self.dof_vel), dim=1)

    def _reward_dof_pos_limits(self) -> torch.Tensor:
        out_of_limits = -(self.dof_pos - self.dof_pos_limits_low).clamp(max=0.0)
        out_of_limits += (self.dof_pos - self.dof_pos_limits_high).clamp(min=0.0)
        return torch.sum(out_of_limits, dim=1)
