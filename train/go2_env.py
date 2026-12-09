"""Unitree Go2 GPU-vectorized RL locomotion environment for Genesis + rsl-rl 6.1."""

from __future__ import annotations

import math
from typing import Any

import torch
from tensordict import TensorDict
from rsl_rl.env import VecEnv

# Important: import rsl_rl BEFORE genesis to avoid setuptools/distutils import-order conflict.
import genesis as gs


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

DEFAULT_JOINT_ANGLES = {
    "FL_hip_joint": 0.1,
    "FL_thigh_joint": 0.8,
    "FL_calf_joint": -1.5,
    "FR_hip_joint": -0.1,
    "FR_thigh_joint": 0.8,
    "FR_calf_joint": -1.5,
    "RL_hip_joint": 0.1,
    "RL_thigh_joint": 1.0,
    "RL_calf_joint": -1.5,
    "RR_hip_joint": -0.1,
    "RR_thigh_joint": 1.0,
    "RR_calf_joint": -1.5,
}

EFFORT_LIMITS = [
    23.7, 23.7, 35.55,
    23.7, 23.7, 35.55,
    23.7, 23.7, 35.55,
    23.7, 23.7, 35.55,
]


def inv_quat(q: torch.Tensor) -> torch.Tensor:
    """Inverse of unit quaternion (w, x, y, z)."""
    q_inv = q.clone()
    q_inv[:, 1:] = -q_inv[:, 1:]
    return q_inv


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vectors v by quaternions q (w, x, y, z)."""
    q_w = q[:, 0:1]
    q_vec = q[:, 1:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * torch.sum(q_vec * v, dim=-1, keepdim=True) * 2.0
    return a + b + c


def quat_to_euler_xy(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract roll and pitch from quaternion (w, x, y, z)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = torch.atan2(sinr_cosp, cosr_cosp)

    sinp = torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = torch.asin(sinp)
    return roll, pitch


def get_default_env_cfg() -> dict[str, Any]:
    return {
        "num_actions": 12,
        "num_obs": 45,
        "joint_names": JOINT_NAMES,
        "default_joint_angles": DEFAULT_JOINT_ANGLES,
        "base_init_pos": [0.0, 0.0, 0.42],
        "base_init_quat": [1.0, 0.0, 0.0, 0.0],
        "kp": 20.0,
        "kd": 0.5,
        "action_scale": 0.25,
        "clip_actions": 100.0,
        "dt": 0.02,
        "substeps": 2,
        "episode_length_s": 20.0,
        "resampling_time_s": 4.0,
        "termination_roll_rad": 0.50,
        "termination_pitch_rad": 0.50,
        "termination_min_height": 0.18,
        "obs_scales": {
            "lin_vel": 2.0,
            "ang_vel": 0.25,
            "dof_pos": 1.0,
            "dof_vel": 0.05,
        },
        "command_ranges": {
            "lin_vel_x": [0.3, 1.0],
            "lin_vel_y": [-0.3, 0.3],
            "ang_vel_z": [-0.5, 0.5],
        },
        "reward_scales": {
            "tracking_lin_vel": 1.0,
            "tracking_ang_vel": 0.2,
            "lin_vel_z": -1.0,
            "ang_vel_xy": -0.05,
            "orientation": -1.5,
            "base_height": -50.0,
            "action_rate": -0.005,
            "similar_to_default": -0.1,
        },
        "base_height_target": 0.30,
        "tracking_sigma": 0.25,
        "simulate_action_latency": True,
    }


class Go2Env(VecEnv):
    """GPU-parallel Unitree Go2 velocity-tracking environment conforming to rsl-rl 6.1 VecEnv."""

    def __init__(
        self,
        num_envs: int,
        env_cfg: dict[str, Any] | None = None,
        show_viewer: bool = False,
        device: str = "cuda",
    ) -> None:
        self.cfg = env_cfg if env_cfg is not None else get_default_env_cfg()
        self.num_envs = int(num_envs)
        self.num_actions = int(self.cfg["num_actions"])
        self.num_obs = int(self.cfg["num_obs"])
        self.device = torch.device(device)
        self.dt = float(self.cfg["dt"])
        self.max_episode_length = math.ceil(float(self.cfg["episode_length_s"]) / self.dt)
        self.resample_steps = max(1, int(float(self.cfg["resampling_time_s"]) / self.dt))

        # Build Genesis scene
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=int(self.cfg["substeps"])),
            viewer_options=gs.options.ViewerOptions(
                refresh_rate=60,
                camera_pos=(2.0, 0.0, 1.5),
                camera_lookat=(0.0, 0.0, 0.3),
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=[0]),
            rigid_options=gs.options.RigidOptions(
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=True,
                enable_joint_limit=True,
            ),
            show_viewer=show_viewer,
        )
        self.scene.add_entity(gs.morphs.Plane())

        self.base_init_pos = torch.tensor(self.cfg["base_init_pos"], device=self.device, dtype=torch.float32)
        self.base_init_quat = torch.tensor(self.cfg["base_init_quat"], device=self.device, dtype=torch.float32)
        self.inv_base_init_quat = inv_quat(self.base_init_quat.unsqueeze(0)).squeeze(0)

        self.robot = self.scene.add_entity(
            gs.morphs.URDF(
                file="urdf/go2/urdf/go2.urdf",
                pos=self.cfg["base_init_pos"],
                quat=self.cfg["base_init_quat"],
            )
        )
        self.scene.build(n_envs=self.num_envs)

        # Map canonical joint indices
        self.motors_dof_idx = [self.robot.get_joint(name).dof_start for name in self.cfg["joint_names"]]
        self.robot.set_dofs_kp([float(self.cfg["kp"])] * self.num_actions, self.motors_dof_idx)
        self.robot.set_dofs_kv([float(self.cfg["kd"])] * self.num_actions, self.motors_dof_idx)
        lower_f = [-e for e in EFFORT_LIMITS]
        upper_f = [e for e in EFFORT_LIMITS]
        self.robot.set_dofs_force_range(lower_f, upper_f, self.motors_dof_idx)

        self.default_dof_pos = torch.tensor(
            [self.cfg["default_joint_angles"][name] for name in self.cfg["joint_names"]],
            device=self.device,
            dtype=torch.float32,
        )

        # Buffers
        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=self.device, dtype=torch.float32)
        self.rew_buf = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        self.reset_buf = torch.ones((self.num_envs,), device=self.device, dtype=torch.bool)
        self.episode_length_buf = torch.zeros((self.num_envs,), device=self.device, dtype=torch.long)
        self.commands = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=torch.float32)
        self.last_actions = torch.zeros_like(self.actions)

        self.base_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.base_quat = torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.float32)
        self.base_lin_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.base_ang_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.projected_gravity = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=torch.float32).repeat(self.num_envs, 1)
        self.dof_pos = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=torch.float32)
        self.dof_vel = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=torch.float32)

        obs_scales = self.cfg["obs_scales"]
        self.commands_scale = torch.tensor(
            [obs_scales["lin_vel"], obs_scales["lin_vel"], obs_scales["ang_vel"]],
            device=self.device,
            dtype=torch.float32,
        )

        # Reward functions scaled by dt
        self.reward_scales = {k: float(v) * self.dt for k, v in self.cfg["reward_scales"].items()}
        self.reward_functions = {name: getattr(self, f"_reward_{name}") for name in self.reward_scales}
        self.episode_sums = {
            name: torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
            for name in self.reward_scales
        }

        self.extras: dict[str, Any] = {}
        self.reset()

    def _resample_commands(self, envs_idx: torch.Tensor) -> None:
        if len(envs_idx) == 0:
            return
        ranges = self.cfg["command_ranges"]
        n = len(envs_idx)
        self.commands[envs_idx, 0] = torch.empty(n, device=self.device).uniform_(*ranges["lin_vel_x"])
        self.commands[envs_idx, 1] = torch.empty(n, device=self.device).uniform_(*ranges["lin_vel_y"])
        self.commands[envs_idx, 2] = torch.empty(n, device=self.device).uniform_(*ranges["ang_vel_z"])

    def _update_state_buffers(self) -> None:
        self.base_pos[:] = self.robot.get_pos()
        self.base_quat[:] = self.robot.get_quat()
        inv_base_quat = inv_quat(self.base_quat)
        self.base_lin_vel[:] = quat_rotate(inv_base_quat, self.robot.get_vel())
        self.base_ang_vel[:] = quat_rotate(inv_base_quat, self.robot.get_ang())
        self.projected_gravity[:] = quat_rotate(inv_base_quat, self.global_gravity)
        self.dof_pos[:] = self.robot.get_dofs_position(self.motors_dof_idx)
        self.dof_vel[:] = self.robot.get_dofs_velocity(self.motors_dof_idx)

    def _compute_observations(self) -> None:
        s = self.cfg["obs_scales"]
        self.obs_buf = torch.cat(
            [
                self.base_ang_vel * s["ang_vel"],
                self.projected_gravity,
                self.commands * self.commands_scale,
                (self.dof_pos - self.default_dof_pos) * s["dof_pos"],
                self.dof_vel * s["dof_vel"],
                self.actions,
            ],
            dim=-1,
        )

    def get_observations(self) -> TensorDict:
        return TensorDict({"policy": self.obs_buf.clone()}, batch_size=[self.num_envs])

    def reset_idx(self, envs_idx: torch.Tensor) -> None:
        if len(envs_idx) == 0:
            return
        n = len(envs_idx)
        # Reset joint states with slight noise for robustness
        noise = torch.empty((n, self.num_actions), device=self.device).uniform_(-0.05, 0.05)
        self.dof_pos[envs_idx] = self.default_dof_pos.unsqueeze(0) + noise
        self.dof_vel[envs_idx] = 0.0
        self.robot.set_dofs_position(
            position=self.dof_pos[envs_idx],
            dofs_idx_local=self.motors_dof_idx,
            zero_velocity=True,
            envs_idx=envs_idx,
        )
        # Reset base pose
        self.base_pos[envs_idx] = self.base_init_pos
        self.base_quat[envs_idx] = self.base_init_quat
        self.robot.set_pos(self.base_pos[envs_idx], zero_velocity=False, envs_idx=envs_idx)
        self.robot.set_quat(self.base_quat[envs_idx], zero_velocity=False, envs_idx=envs_idx)
        self.robot.zero_all_dofs_velocity(envs_idx)

        self.last_actions[envs_idx] = 0.0
        self.actions[envs_idx] = 0.0
        self.episode_length_buf[envs_idx] = 0
        self.reset_buf[envs_idx] = True

        # Log episode reward stats before zeroing
        log_dict = {}
        for key in self.episode_sums:
            log_dict[f"Episode_Reward/{key}"] = (
                torch.mean(self.episode_sums[key][envs_idx]).item() / float(self.cfg["episode_length_s"])
            )
            self.episode_sums[key][envs_idx] = 0.0
        log_dict["Metrics/lin_vel_x_mean"] = torch.mean(self.base_lin_vel[envs_idx, 0]).item()
        self.extras["log"] = log_dict

        self._resample_commands(envs_idx)

    def reset(self) -> TensorDict:
        self.reset_buf[:] = True
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        self._update_state_buffers()
        self._compute_observations()
        return self.get_observations()

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, Any]]:
        clip = float(self.cfg["clip_actions"])
        self.actions = torch.clamp(actions.to(self.device), -clip, clip)

        # Simulate 1-step (20ms) control latency for Sim2Sim / Sim2Real realism
        exec_actions = self.last_actions if self.cfg["simulate_action_latency"] else self.actions
        target_dof_pos = exec_actions * float(self.cfg["action_scale"]) + self.default_dof_pos
        self.robot.control_dofs_position(target_dof_pos, self.motors_dof_idx)

        self.scene.step()
        self.episode_length_buf += 1
        self._update_state_buffers()

        # Resample commands periodically
        resample_idx = (self.episode_length_buf % self.resample_steps == 0).nonzero(as_tuple=False).flatten()
        self._resample_commands(resample_idx)

        # Termination & timeout
        roll, pitch = quat_to_euler_xy(self.base_quat)
        time_outs = self.episode_length_buf >= self.max_episode_length
        fallen = (
            (torch.abs(roll) > float(self.cfg["termination_roll_rad"]))
            | (torch.abs(pitch) > float(self.cfg["termination_pitch_rad"]))
            | (self.base_pos[:, 2] < float(self.cfg["termination_min_height"]))
        )
        self.reset_buf = time_outs | fallen

        # Rewards
        self.rew_buf.zero_()
        for name, fn in self.reward_functions.items():
            rew = fn() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew

        self.extras = {"time_outs": time_outs.clone()}
        reset_idx = self.reset_buf.nonzero(as_tuple=False).flatten()
        if len(reset_idx) > 0:
            self.reset_idx(reset_idx)
            self._update_state_buffers()

        self._compute_observations()
        self.last_actions[:] = self.actions[:]

        return (
            self.get_observations(),
            self.rew_buf.clone(),
            self.reset_buf.to(torch.long).clone(),
            self.extras,
        )

    # ---------------- Reward terms ----------------
    def _reward_tracking_lin_vel(self) -> torch.Tensor:
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-lin_vel_error / float(self.cfg["tracking_sigma"]))

    def _reward_tracking_ang_vel(self) -> torch.Tensor:
        ang_vel_error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-ang_vel_error / float(self.cfg["tracking_sigma"]))

    def _reward_lin_vel_z(self) -> torch.Tensor:
        return torch.square(self.base_lin_vel[:, 2])

    def _reward_ang_vel_xy(self) -> torch.Tensor:
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_orientation(self) -> torch.Tensor:
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _reward_base_height(self) -> torch.Tensor:
        return torch.square(self.base_pos[:, 2] - float(self.cfg["base_height_target"]))

    def _reward_action_rate(self) -> torch.Tensor:
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_similar_to_default(self) -> torch.Tensor:
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1)
