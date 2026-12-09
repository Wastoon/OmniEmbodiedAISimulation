"""Unitree G1 12-DoF humanoid bipedal locomotion environment for Genesis + rsl-rl 6.1."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from tensordict import TensorDict
from rsl_rl.env import VecEnv

# Import rsl_rl BEFORE genesis to avoid setuptools/distutils import-order conflict.
import genesis as gs


G1_JOINT_NAMES = [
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
]

G1_DEFAULT_ANGLES = [
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
]

G1_KPS = [100.0, 100.0, 100.0, 150.0, 40.0, 40.0, 100.0, 100.0, 100.0, 150.0, 40.0, 40.0]
G1_KDS = [2.0, 2.0, 2.0, 4.0, 2.0, 2.0, 2.0, 2.0, 2.0, 4.0, 2.0, 2.0]
G1_EFFORT_LIMITS = [88.0, 139.0, 88.0, 139.0, 50.0, 50.0, 88.0, 139.0, 88.0, 139.0, 50.0, 50.0]


def inv_quat(q: torch.Tensor) -> torch.Tensor:
    q_inv = q.clone()
    q_inv[:, 1:] = -q_inv[:, 1:]
    return q_inv


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q_w = q[:, 0:1]
    q_vec = q[:, 1:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * torch.sum(q_vec * v, dim=-1, keepdim=True) * 2.0
    return a + b + c


def quat_to_euler_xy(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = torch.asin(torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0))
    return roll, pitch


def get_default_g1_env_cfg(mjcf_path: str) -> dict[str, Any]:
    return {
        "mjcf_path": mjcf_path,
        "num_actions": 12,
        "num_obs": 47,
        "num_privileged_obs": 50,
        "joint_names": G1_JOINT_NAMES,
        "default_angles": G1_DEFAULT_ANGLES,
        "kps": G1_KPS,
        "kds": G1_KDS,
        "effort_limits": G1_EFFORT_LIMITS,
        "armature": 0.01,
        "base_init_pos": [0.0, 0.0, 0.80],
        "base_init_quat": [1.0, 0.0, 0.0, 0.0],
        "action_scale": 0.25,
        "clip_actions": 100.0,
        "dt": 0.02,
        "substeps": 4,
        "episode_length_s": 20.0,
        "resampling_time_s": 5.0,
        "gait_period_s": 0.8,
        "base_height_target": 0.78,
        "swing_height_target": 0.08,
        "termination_roll_rad": 0.70,
        "termination_pitch_rad": 0.70,
        "termination_min_height": 0.45,
        "tracking_sigma": 0.25,
        "simulate_action_latency": True,
        "add_obs_noise": True,
        "push_interval_s": 6.0,
        "max_push_vel_xy": 0.45,
        "obs_scales": {
            "lin_vel": 2.0,
            "ang_vel": 0.25,
            "dof_pos": 1.0,
            "dof_vel": 0.05,
        },
        "command_ranges": {
            "lin_vel_x": [0.2, 1.0],
            "lin_vel_y": [-0.25, 0.25],
            "ang_vel_z": [-0.5, 0.5],
        },
        "reward_scales": {
            "tracking_lin_vel": 1.2,
            "tracking_ang_vel": 0.5,
            "alive": 0.25,
            "contact": 0.30,
            "feet_swing_height": -20.0,
            "contact_no_vel": -0.2,
            "lin_vel_z": -2.0,
            "ang_vel_xy": -0.05,
            "orientation": -1.5,
            "base_height": -10.0,
            "hip_pos": -1.0,
            "action_rate": -0.01,
            "dof_vel": -1.0e-3,
            "dof_acc": -2.5e-7,
            "dof_pos_limits": -5.0,
        },
    }


class G1Env(VecEnv):
    """GPU-parallel Unitree G1 12-DoF bipedal locomotion environment (Asymmetric Actor-Critic)."""

    def __init__(
        self,
        num_envs: int,
        env_cfg: dict[str, Any],
        show_viewer: bool = False,
        device: str = "cuda",
    ) -> None:
        self.cfg = env_cfg
        self.num_envs = int(num_envs)
        self.num_actions = int(self.cfg["num_actions"])
        self.num_obs = int(self.cfg["num_obs"])
        self.num_privileged_obs = int(self.cfg["num_privileged_obs"])
        self.device = torch.device(device)
        self.dt = float(self.cfg["dt"])
        self.max_episode_length = math.ceil(float(self.cfg["episode_length_s"]) / self.dt)
        self.resample_steps = max(1, int(float(self.cfg["resampling_time_s"]) / self.dt))
        self.push_steps = max(1, int(float(self.cfg["push_interval_s"]) / self.dt))

        mjcf_path = str(Path(self.cfg["mjcf_path"]).resolve())
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=int(self.cfg["substeps"])),
            viewer_options=gs.options.ViewerOptions(
                refresh_rate=60,
                camera_pos=(2.2, 0.0, 1.3),
                camera_lookat=(0.0, 0.0, 0.75),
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

        self.robot = self.scene.add_entity(gs.morphs.MJCF(file=mjcf_path))
        self.scene.build(n_envs=self.num_envs)

        # Zero out any accidental damping/armature inherited by the 6-DoF floating base
        self.robot.set_dofs_damping([0.0] * 6, [0, 1, 2, 3, 4, 5])
        self.robot.set_dofs_armature([0.0] * 6, [0, 1, 2, 3, 4, 5])

        # Configure 12 actuated leg DoFs matching g1_12dof.xml / g1.yaml
        self.motors_dof_idx = [self.robot.get_joint(name).dof_start for name in self.cfg["joint_names"]]
        self.robot.set_dofs_kp(self.cfg["kps"], self.motors_dof_idx)
        self.robot.set_dofs_kv(self.cfg["kds"], self.motors_dof_idx)
        self.robot.set_dofs_armature([float(self.cfg["armature"])] * self.num_actions, self.motors_dof_idx)
        eff = self.cfg["effort_limits"]
        self.robot.set_dofs_force_range([-e for e in eff], eff, self.motors_dof_idx)

        # Extract soft joint position limits (90% of hard URDF/MJCF range)
        lower_lim, upper_lim = self.robot.get_dofs_limit(self.motors_dof_idx)
        mid = 0.5 * (lower_lim + upper_lim)
        half = 0.5 * (upper_lim - lower_lim) * 0.9
        self.dof_pos_limits_low = (mid - half).to(self.device)
        self.dof_pos_limits_high = (mid + half).to(self.device)

        # Foot links for bipedal phase-conditioned contact & swing height rewards
        self.left_foot = self.robot.get_link("left_ankle_roll_link")
        self.right_foot = self.robot.get_link("right_ankle_roll_link")
        self.feet_link_idx = [self.left_foot.idx_local, self.right_foot.idx_local]

        self.default_dof_pos = torch.tensor(self.cfg["default_angles"], device=self.device, dtype=torch.float32)

        # Buffers
        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=self.device, dtype=torch.float32)
        self.priv_obs_buf = torch.zeros((self.num_envs, self.num_privileged_obs), device=self.device, dtype=torch.float32)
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
        self.last_dof_vel = torch.zeros_like(self.dof_vel)

        self.feet_pos = torch.zeros((self.num_envs, 2, 3), device=self.device, dtype=torch.float32)
        self.feet_vel = torch.zeros((self.num_envs, 2, 3), device=self.device, dtype=torch.float32)
        self.feet_contact_force = torch.zeros((self.num_envs, 2, 3), device=self.device, dtype=torch.float32)

        self.phase = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        self.leg_phase = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)

        s = self.cfg["obs_scales"]
        self.commands_scale = torch.tensor([s["lin_vel"], s["lin_vel"], s["ang_vel"]], device=self.device, dtype=torch.float32)

        # Observation noise vector matching unitree_rl_gym g1_env.py
        self.noise_vec = torch.zeros((self.num_obs,), device=self.device, dtype=torch.float32)
        self.noise_vec[0:3] = 0.2 * s["ang_vel"]
        self.noise_vec[3:6] = 0.05
        self.noise_vec[9:21] = 0.01 * s["dof_pos"]
        self.noise_vec[21:33] = 1.5 * s["dof_vel"]

        # Reward functions
        self.reward_scales = {k: float(v) * self.dt for k, v in self.cfg["reward_scales"].items()}
        self.reward_functions = {name: getattr(self, f"_reward_{name}") for name in self.reward_scales}
        self.episode_sums = {
            name: torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
            for name in self.reward_scales
        }

        self.step_counter = 0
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

    def _apply_random_pushes(self) -> None:
        max_v = float(self.cfg["max_push_vel_xy"])
        if max_v <= 0.0:
            return
        cur_vel = self.robot.get_dofs_velocity([0, 1])
        dv = torch.empty((self.num_envs, 2), device=self.device).uniform_(-max_v, max_v)
        self.robot.set_dofs_velocity(cur_vel + dv, dofs_idx_local=[0, 1])

    def _update_state_buffers(self) -> None:
        self.base_pos[:] = self.robot.get_pos()
        self.base_quat[:] = self.robot.get_quat()
        inv_base_quat = inv_quat(self.base_quat)
        self.base_lin_vel[:] = quat_rotate(inv_base_quat, self.robot.get_vel())
        self.base_ang_vel[:] = quat_rotate(inv_base_quat, self.robot.get_ang())
        self.projected_gravity[:] = quat_rotate(inv_base_quat, self.global_gravity)

        self.dof_pos[:] = self.robot.get_dofs_position(self.motors_dof_idx)
        self.dof_vel[:] = self.robot.get_dofs_velocity(self.motors_dof_idx)

        self.feet_pos[:, 0, :] = self.left_foot.get_pos()
        self.feet_pos[:, 1, :] = self.right_foot.get_pos()
        self.feet_vel[:, 0, :] = self.left_foot.get_vel()
        self.feet_vel[:, 1, :] = self.right_foot.get_vel()
        all_cf = self.robot.get_links_net_contact_force()
        self.feet_contact_force[:, 0, :] = all_cf[:, self.feet_link_idx[0], :]
        self.feet_contact_force[:, 1, :] = all_cf[:, self.feet_link_idx[1], :]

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
            ],
            dim=-1,
        )
        self.priv_obs_buf = torch.cat([self.base_lin_vel * s["lin_vel"], clean_actor], dim=-1)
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
        noise = torch.empty((n, self.num_actions), device=self.device).uniform_(-0.04, 0.04)
        self.dof_pos[envs_idx] = self.default_dof_pos.unsqueeze(0) + noise
        self.dof_vel[envs_idx] = 0.0
        self.last_dof_vel[envs_idx] = 0.0
        self.robot.set_dofs_position(
            position=self.dof_pos[envs_idx],
            dofs_idx_local=self.motors_dof_idx,
            zero_velocity=True,
            envs_idx=envs_idx,
        )
        self.base_pos[envs_idx] = self.base_init_pos
        self.base_quat[envs_idx] = self.base_init_quat
        self.robot.set_pos(self.base_pos[envs_idx], zero_velocity=False, envs_idx=envs_idx)
        self.robot.set_quat(self.base_quat[envs_idx], zero_velocity=False, envs_idx=envs_idx)
        self.robot.zero_all_dofs_velocity(envs_idx)

        self.last_actions[envs_idx] = 0.0
        self.actions[envs_idx] = 0.0
        self.episode_length_buf[envs_idx] = 0
        self.reset_buf[envs_idx] = True

        log_dict = {}
        for key in self.episode_sums:
            log_dict[f"Episode_Reward/{key}"] = (
                torch.mean(self.episode_sums[key][envs_idx]).item() / float(self.cfg["episode_length_s"])
            )
            self.episode_sums[key][envs_idx] = 0.0
        log_dict["Metrics/lin_vel_x_mean"] = torch.mean(self.base_lin_vel[envs_idx, 0]).item()
        log_dict["Metrics/base_height_mean"] = torch.mean(self.base_pos[envs_idx, 2]).item()
        self.extras["log"] = log_dict

        self._resample_commands(envs_idx)

    def reset(self) -> TensorDict:
        self.reset_buf[:] = True
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        self._update_state_buffers()
        self._compute_observations()
        return self.get_observations()

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, Any]]:
        self.step_counter += 1
        clip = float(self.cfg["clip_actions"])
        self.actions = torch.clamp(actions.to(self.device), -clip, clip)

        exec_actions = self.last_actions if self.cfg["simulate_action_latency"] else self.actions
        target_dof_pos = exec_actions * float(self.cfg["action_scale"]) + self.default_dof_pos
        self.robot.control_dofs_position(target_dof_pos, self.motors_dof_idx)

        self.last_dof_vel[:] = self.dof_vel[:]
        self.scene.step()
        self.episode_length_buf += 1

        if self.step_counter % self.push_steps == 0:
            self._apply_random_pushes()

        self._update_state_buffers()

        resample_idx = (self.episode_length_buf % self.resample_steps == 0).nonzero(as_tuple=False).flatten()
        self._resample_commands(resample_idx)

        roll, pitch = quat_to_euler_xy(self.base_quat)
        time_outs = self.episode_length_buf >= self.max_episode_length
        fallen = (
            (torch.abs(roll) > float(self.cfg["termination_roll_rad"]))
            | (torch.abs(pitch) > float(self.cfg["termination_pitch_rad"]))
            | (self.base_pos[:, 2] < float(self.cfg["termination_min_height"]))
        )
        self.reset_buf = time_outs | fallen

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
        err = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-err / float(self.cfg["tracking_sigma"]))

    def _reward_tracking_ang_vel(self) -> torch.Tensor:
        err = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-err / float(self.cfg["tracking_sigma"]))

    def _reward_alive(self) -> torch.Tensor:
        return torch.ones((self.num_envs,), device=self.device, dtype=torch.float32)

    def _reward_contact(self) -> torch.Tensor:
        res = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        for i in range(2):
            is_stance = self.leg_phase[:, i] < 0.55
            in_contact = self.feet_contact_force[:, i, 2] > 1.0
            res += (~(in_contact ^ is_stance)).float()
        return res

    def _reward_feet_swing_height(self) -> torch.Tensor:
        in_contact = torch.norm(self.feet_contact_force, dim=2) > 1.0
        pos_err = torch.square(self.feet_pos[:, :, 2] - float(self.cfg["swing_height_target"])) * (~in_contact).float()
        return torch.sum(pos_err, dim=1)

    def _reward_contact_no_vel(self) -> torch.Tensor:
        in_contact = (torch.norm(self.feet_contact_force, dim=2) > 1.0).unsqueeze(-1).float()
        return torch.sum(torch.square(self.feet_vel * in_contact), dim=(1, 2))

    def _reward_lin_vel_z(self) -> torch.Tensor:
        return torch.square(self.base_lin_vel[:, 2])

    def _reward_ang_vel_xy(self) -> torch.Tensor:
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_orientation(self) -> torch.Tensor:
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _reward_base_height(self) -> torch.Tensor:
        return torch.square(self.base_pos[:, 2] - float(self.cfg["base_height_target"]))

    def _reward_hip_pos(self) -> torch.Tensor:
        # Penalize excessive hip roll & yaw deviation (indices 1, 2, 7, 8)
        return torch.sum(torch.square(self.dof_pos[:, [1, 2, 7, 8]]), dim=1)

    def _reward_action_rate(self) -> torch.Tensor:
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_dof_vel(self) -> torch.Tensor:
        return torch.sum(torch.square(self.dof_vel), dim=1)

    def _reward_dof_acc(self) -> torch.Tensor:
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1)

    def _reward_dof_pos_limits(self) -> torch.Tensor:
        out_low = -(self.dof_pos - self.dof_pos_limits_low).clip(max=0.0)
        out_high = (self.dof_pos - self.dof_pos_limits_high).clip(min=0.0)
        return torch.sum(out_low + out_high, dim=1)
