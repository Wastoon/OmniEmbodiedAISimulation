"""Unitree G1 23-DoF Whole-Body Rough-Terrain VecEnv for Genesis + rsl-rl 6.1 Asymmetric Actor-Critic PPO."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

import genesis as gs
from g1_23dof_utils import (
    G1_23DOF_ARMATURE,
    G1_23DOF_DAMPING,
    G1_23DOF_DEFAULT_ANGLES,
    G1_23DOF_EFFORT_LIMITS,
    G1_23DOF_JOINT_NAMES,
    G1_23DOF_KDS,
    G1_23DOF_KPS,
    TERRAIN_HALF_X,
    TERRAIN_HALF_Y,
    TERRAIN_HS,
    build_rough_terrain_heightfield,
    prepare_g1_23dof_clean_xml,
)


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q_w = q[:, 0:1]
    q_vec = q[:, 1:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * torch.sum(q_vec * v, dim=-1, keepdim=True) * 2.0
    return a + b + c


def inv_quat(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[:, 0:1], -q[:, 1:4]], dim=-1)


def get_default_g1_23dof_cfg(mjcf_path: str, rough_scale: float = 1.0) -> dict[str, Any]:
    return {
        "mjcf_path": mjcf_path,
        "rough_scale": rough_scale,
        "num_actions": 23,
        "num_obs": 80,  # ang_vel(3)+grav(3)+cmd(3)+q(23)+dq(23)+act(23)+sin/cos(2)
        "num_privileged_obs": 108,  # lin_vel(3) + local_height_scan(25) + actor_obs(80)
        "dt": 0.02,
        "substeps": 4,
        "episode_length_s": 20.0,
        "action_scale": 0.25,
        "clip_actions": 100.0,
        "simulate_action_latency": True,
        "add_obs_noise": True,
        "gait_period_s": 0.8,
        "armature": G1_23DOF_ARMATURE,
        "damping": G1_23DOF_DAMPING,
        "base_init_height": 0.80,
        "base_init_quat": [1.0, 0.0, 0.0, 0.0],
        "joint_names": list(G1_23DOF_JOINT_NAMES),
        "default_angles": G1_23DOF_DEFAULT_ANGLES.tolist(),
        "kps": G1_23DOF_KPS.tolist(),
        "kds": G1_23DOF_KDS.tolist(),
        "effort_limits": G1_23DOF_EFFORT_LIMITS.tolist(),
        "obs_scales": {
            "lin_vel": 2.0,
            "ang_vel": 0.25,
            "dof_pos": 1.0,
            "dof_vel": 0.05,
        },
        "command_ranges": {
            "lin_vel_x": [-0.3, 1.0],
            "lin_vel_y": [-0.3, 0.3],
            "ang_vel_z": [-0.5, 0.5],
        },
        "resampling_time_s": 8.0,
        "push_interval_s": 5.0,
        "max_push_vel_xy": 0.45,
        "reward_scales": {
            "tracking_lin_vel": 1.25,
            "tracking_ang_vel": 0.60,
            "alive": 0.25,
            "contact": 0.60,
            "feet_swing_height": -16.0,
            "contact_no_vel": -0.20,
            "arm_swing_coordination": 0.45,
            "upper_body_posture": -0.35,
            "lin_vel_z": -1.5,
            "ang_vel_xy": -0.05,
            "orientation": -1.2,
            "base_height": -10.0,
            "dof_acc": -2.5e-7,
            "dof_vel": -1.0e-3,
            "action_rate": -0.012,
            "dof_pos_limits": -5.0,
            "hip_pos": -0.8,
        },
    }


class G1WholeBodyRoughEnv:
    """Whole-Body 23-DoF Unitree G1 Rough-Terrain VecEnv (rsl-rl 6.1 compatible)."""

    def __init__(
        self,
        num_envs: int,
        env_cfg: dict[str, Any],
        show_viewer: bool = False,
        device: str = "cuda",
    ) -> None:
        self.num_envs = int(num_envs)
        self.cfg = env_cfg
        self.device = torch.device(device)
        self.dt = float(self.cfg["dt"])
        self.max_episode_length = int(math.ceil(float(self.cfg["episode_length_s"]) / self.dt))
        self.num_obs = int(self.cfg["num_obs"])
        self.num_privileged_obs = int(self.cfg["num_privileged_obs"])
        self.num_actions = int(self.cfg["num_actions"])

        clean_xml = prepare_g1_23dof_clean_xml(self.cfg["mjcf_path"])
        rough_scale = float(self.cfg.get("rough_scale", 1.0))
        hfield_np = build_rough_terrain_heightfield(rough_scale=rough_scale)
        self.hfield_gpu = torch.from_numpy(hfield_np).to(self.device)
        self.hfield_nx, self.hfield_ny = hfield_np.shape

        # 5x5 privileged terrain scan offsets around robot base in body frame
        scan_pts = np.linspace(-0.5, 0.5, 5, dtype=np.float32)
        sx, sy = np.meshgrid(scan_pts, scan_pts, indexing="ij")
        self.scan_offsets = torch.tensor(
            np.stack([sx.reshape(-1), sy.reshape(-1)], axis=-1), device=self.device, dtype=torch.float32
        )  # (25, 2)

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=int(self.cfg["substeps"])),
            rigid_options=gs.options.RigidOptions(
                enable_self_collision=False,
                enable_joint_limit=True,
                constraint_solver=gs.constraint_solver.Newton,
                iterations=10,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(2.5, -2.5, 1.5),
                camera_lookat=(0.0, 0.0, 0.75),
                refresh_rate=60,
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=[0]),
            show_viewer=show_viewer,
        )

        if rough_scale > 0.0:
            self.scene.add_entity(
                gs.morphs.Terrain(
                    pos=(-TERRAIN_HALF_X, -TERRAIN_HALF_Y, 0.0),
                    horizontal_scale=TERRAIN_HS,
                    vertical_scale=1.0,
                    height_field=hfield_np,
                )
            )
        else:
            self.scene.add_entity(gs.morphs.Plane())

        self.robot = self.scene.add_entity(gs.morphs.MJCF(file=str(clean_xml)))
        self.scene.build(n_envs=self.num_envs)

        # Zero out floating base 6-DoF damping/armature
        self.robot.set_dofs_damping([0.0] * 6, [0, 1, 2, 3, 4, 5])
        self.robot.set_dofs_armature([0.0] * 6, [0, 1, 2, 3, 4, 5])

        # Configure all 23 actuated joints
        self.motors_dof_idx = [self.robot.get_joint(name).dof_start for name in self.cfg["joint_names"]]
        self.robot.set_dofs_kp(self.cfg["kps"], self.motors_dof_idx)
        self.robot.set_dofs_kv(self.cfg["kds"], self.motors_dof_idx)
        self.robot.set_dofs_armature([float(self.cfg["armature"])] * self.num_actions, self.motors_dof_idx)
        self.robot.set_dofs_damping([float(self.cfg["damping"])] * self.num_actions, self.motors_dof_idx)
        eff = self.cfg["effort_limits"]
        self.robot.set_dofs_force_range([-e for e in eff], eff, self.motors_dof_idx)

        lower_lim, upper_lim = self.robot.get_dofs_limit(self.motors_dof_idx)
        mid = 0.5 * (lower_lim + upper_lim)
        half = 0.5 * (upper_lim - lower_lim) * 0.9
        self.dof_pos_limits_low = (mid - half).to(self.device)
        self.dof_pos_limits_high = (mid + half).to(self.device)

        self.left_foot = self.robot.get_link("left_ankle_roll_link")
        self.right_foot = self.robot.get_link("right_ankle_roll_link")
        self.feet_link_idx = [self.left_foot.idx_local, self.right_foot.idx_local]

        self.base_init_quat = torch.tensor(self.cfg["base_init_quat"], device=self.device, dtype=torch.float32)
        self.default_dof_pos = torch.tensor(self.cfg["default_angles"], device=self.device, dtype=torch.float32)

        # Upper body non-swing indices for posture regularization:
        # 12=waist_yaw, 14=l_sh_roll, 15=l_sh_yaw, 16=l_elbow, 17=l_wrist, 19=r_sh_roll, 20=r_sh_yaw, 21=r_elbow, 22=r_wrist
        self.upper_reg_idx = [12, 14, 15, 16, 17, 19, 20, 21, 22]
        self.l_sh_pitch_idx = 13
        self.r_sh_pitch_idx = 18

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
        self.base_terrain_h = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        self.feet_terrain_h = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)
        self.local_height_scan = torch.zeros((self.num_envs, 25), device=self.device, dtype=torch.float32)

        self.phase = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        self.leg_phase = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)

        s = self.cfg["obs_scales"]
        self.commands_scale = torch.tensor([s["lin_vel"], s["lin_vel"], s["ang_vel"]], device=self.device, dtype=torch.float32)

        self.noise_vec = torch.zeros((self.num_obs,), device=self.device, dtype=torch.float32)
        self.noise_vec[0:3] = 0.2 * s["ang_vel"]
        self.noise_vec[3:6] = 0.05
        self.noise_vec[9 : 9 + 23] = 0.01 * s["dof_pos"]
        self.noise_vec[9 + 23 : 9 + 46] = 1.5 * s["dof_vel"]

        self.reward_scales = {k: float(v) * self.dt for k, v in self.cfg["reward_scales"].items()}
        self.reward_functions = {name: getattr(self, f"_reward_{name}") for name in self.reward_scales}
        self.episode_sums = {
            name: torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
            for name in self.reward_scales
        }

        self.step_counter = 0
        self.extras: dict[str, Any] = {}
        self.reset()

    def _sample_terrain_h(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Fast bilinear GPU heightfield query matching Genesis Terrain exactly."""
        fx = torch.clamp((x + TERRAIN_HALF_X) / TERRAIN_HS, 0.0, float(self.hfield_nx - 1.001))
        fy = torch.clamp((y + TERRAIN_HALF_Y) / TERRAIN_HS, 0.0, float(self.hfield_ny - 1.001))
        ix = fx.long()
        iy = fy.long()
        wx = fx - ix.float()
        wy = fy - iy.float()
        h00 = self.hfield_gpu[ix, iy]
        h10 = self.hfield_gpu[ix + 1, iy]
        h01 = self.hfield_gpu[ix, iy + 1]
        h11 = self.hfield_gpu[ix + 1, iy + 1]
        return (1.0 - wx) * (1.0 - wy) * h00 + wx * (1.0 - wy) * h10 + (1.0 - wx) * wy * h01 + wx * wy * h11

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

        # Terrain height beneath base, feet, and 5x5 privileged critic scan
        self.base_terrain_h[:] = self._sample_terrain_h(self.base_pos[:, 0], self.base_pos[:, 1])
        self.feet_terrain_h[:, 0] = self._sample_terrain_h(self.feet_pos[:, 0, 0], self.feet_pos[:, 0, 1])
        self.feet_terrain_h[:, 1] = self._sample_terrain_h(self.feet_pos[:, 1, 0], self.feet_pos[:, 1, 1])

        qw, qx, qy, qz = self.base_quat[:, 0], self.base_quat[:, 1], self.base_quat[:, 2], self.base_quat[:, 3]
        yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        cy, sy = torch.cos(yaw).unsqueeze(1), torch.sin(yaw).unsqueeze(1)
        ox = self.scan_offsets[:, 0].unsqueeze(0)
        oy = self.scan_offsets[:, 1].unsqueeze(0)
        wx = self.base_pos[:, 0:1] + cy * ox - sy * oy
        wy = self.base_pos[:, 1:2] + sy * ox + cy * oy
        scan_h = self._sample_terrain_h(wx.reshape(-1), wy.reshape(-1)).reshape(self.num_envs, 25)
        self.local_height_scan[:] = torch.clamp(self.base_pos[:, 2:3] - scan_h - 0.78, -0.5, 0.5)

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
        self.priv_obs_buf = torch.cat(
            [self.base_lin_vel * s["lin_vel"], self.local_height_scan, clean_actor], dim=-1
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

        # Spawn randomly across rough terrain (or origin if flat eval)
        if float(self.cfg.get("rough_scale", 1.0)) > 0.0:
            sx = torch.empty(n, device=self.device).uniform_(-12.0, 12.0)
            sy = torch.empty(n, device=self.device).uniform_(-12.0, 12.0)
        else:
            sx = torch.zeros(n, device=self.device)
            sy = torch.zeros(n, device=self.device)
        sz = self._sample_terrain_h(sx, sy) + float(self.cfg["base_init_height"])
        self.base_pos[envs_idx, 0] = sx
        self.base_pos[envs_idx, 1] = sy
        self.base_pos[envs_idx, 2] = sz
        self.base_quat[envs_idx] = self.base_init_quat
        self.robot.set_pos(self.base_pos[envs_idx], zero_velocity=False, envs_idx=envs_idx)
        self.robot.set_quat(self.base_quat[envs_idx], zero_velocity=False, envs_idx=envs_idx)
        self.robot.zero_all_dofs_velocity(envs_idx)

        self.last_actions[envs_idx] = 0.0
        self.actions[envs_idx] = 0.0
        self.episode_length_buf[envs_idx] = 0
        self.reset_buf[envs_idx] = True

        rel_z = self.base_pos[envs_idx, 2] - self.base_terrain_h[envs_idx]
        l_arm_swing = self.dof_pos[envs_idx, self.l_sh_pitch_idx] - self.default_dof_pos[self.l_sh_pitch_idx]
        r_arm_swing = self.dof_pos[envs_idx, self.r_sh_pitch_idx] - self.default_dof_pos[self.r_sh_pitch_idx]

        log_dict = {}
        for key in self.episode_sums:
            log_dict[f"Episode_Reward/{key}"] = (
                torch.mean(self.episode_sums[key][envs_idx]).item() / float(self.cfg["episode_length_s"])
            )
            self.episode_sums[key][envs_idx] = 0.0
        log_dict["Metrics/lin_vel_x_mean"] = torch.mean(self.base_lin_vel[envs_idx, 0]).item()
        log_dict["Metrics/rel_base_height_mean"] = torch.mean(rel_z).item()
        log_dict["Metrics/terrain_height_std"] = torch.std(self.base_terrain_h[envs_idx]).item() if n > 1 else 0.0
        log_dict["Metrics/arm_swing_amp_rad"] = torch.mean(0.5 * (l_arm_swing.abs() + r_arm_swing.abs())).item()
        self.extras["log"] = log_dict

        self._resample_commands(envs_idx)

    def reset(self) -> TensorDict:
        self.reset_buf[:] = True
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        self._update_state_buffers()
        self._compute_observations()
        return self.get_observations()

    def step(self, actions: torch.Tensor):
        clip = float(self.cfg["clip_actions"])
        self.actions = torch.clamp(actions, -clip, clip)
        exec_actions = self.last_actions if self.cfg["simulate_action_latency"] else self.actions
        target_dof_pos = exec_actions * float(self.cfg["action_scale"]) + self.default_dof_pos
        self.robot.control_dofs_position(target_dof_pos, self.motors_dof_idx)

        self.scene.step()
        self.step_counter += 1
        self.episode_length_buf += 1

        self.last_dof_vel[:] = self.dof_vel
        self._update_state_buffers()

        push_steps = int(float(self.cfg["push_interval_s"]) / self.dt)
        if push_steps > 0 and self.step_counter % push_steps == 0:
            self._apply_random_pushes()

        resample_steps = int(float(self.cfg["resampling_time_s"]) / self.dt)
        envs_to_resample = (self.episode_length_buf % resample_steps == 0).nonzero(as_tuple=False).flatten()
        self._resample_commands(envs_to_resample)

        self.rew_buf.zero_()
        for name, fn in self.reward_functions.items():
            r = fn() * self.reward_scales[name]
            self.rew_buf += r
            self.episode_sums[name] += r

        rel_z = self.base_pos[:, 2] - self.base_terrain_h
        time_out = self.episode_length_buf >= self.max_episode_length
        fell = (rel_z < 0.45) | (self.projected_gravity[:, 2] > -0.5)
        self.reset_buf = time_out | fell
        self.extras["time_outs"] = time_out

        reset_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(reset_ids)
        if len(reset_ids) > 0:
            self._update_state_buffers()

        self._compute_observations()
        self.last_actions[:] = self.actions
        return self.get_observations(), self.rew_buf.clone(), self.reset_buf.clone(), self.extras

    # ----------------- Whole-Body Rough-Terrain Rewards -----------------
    def _reward_tracking_lin_vel(self) -> torch.Tensor:
        err = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-err / 0.25)

    def _reward_tracking_ang_vel(self) -> torch.Tensor:
        err = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-err / 0.25)

    def _reward_alive(self) -> torch.Tensor:
        return torch.ones((self.num_envs,), device=self.device, dtype=torch.float32)

    def _reward_contact(self) -> torch.Tensor:
        res = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        for i in range(2):
            is_stance = self.leg_phase[:, i] < 0.55
            contact = self.feet_contact_force[:, i, 2] > 1.0
            res += (~(contact ^ is_stance)).float()
        return res

    def _reward_feet_swing_height(self) -> torch.Tensor:
        # Terrain-relative swing foot clearance (target 0.11m above local hill height!)
        contact = torch.norm(self.feet_contact_force, dim=-1) > 1.0
        rel_foot_z = self.feet_pos[:, :, 2] - self.feet_terrain_h
        pos_error = torch.square(rel_foot_z - 0.11) * (~contact).float()
        return torch.sum(pos_error, dim=1)

    def _reward_contact_no_vel(self) -> torch.Tensor:
        contact = torch.norm(self.feet_contact_force, dim=-1) > 1.0
        contact_feet_vel = self.feet_vel * contact.unsqueeze(-1).float()
        return torch.sum(torch.square(contact_feet_vel[:, :, :3]), dim=(1, 2))

    def _reward_arm_swing_coordination(self) -> torch.Tensor:
        # Natural counter-phase arm swing proportional to walking speed
        speed_w = torch.clamp(torch.norm(self.commands[:, :2], dim=1), 0.0, 1.0)
        sin_p = torch.sin(2.0 * math.pi * self.phase)
        tgt_l = self.default_dof_pos[self.l_sh_pitch_idx] - 0.35 * sin_p * speed_w
        tgt_r = self.default_dof_pos[self.r_sh_pitch_idx] + 0.35 * sin_p * speed_w
        err = torch.square(self.dof_pos[:, self.l_sh_pitch_idx] - tgt_l) + torch.square(
            self.dof_pos[:, self.r_sh_pitch_idx] - tgt_r
        )
        return torch.exp(-err / 0.15)

    def _reward_upper_body_posture(self) -> torch.Tensor:
        diff = self.dof_pos[:, self.upper_reg_idx] - self.default_dof_pos[self.upper_reg_idx]
        return torch.sum(torch.square(diff), dim=1)

    def _reward_lin_vel_z(self) -> torch.Tensor:
        return torch.square(self.base_lin_vel[:, 2])

    def _reward_ang_vel_xy(self) -> torch.Tensor:
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_orientation(self) -> torch.Tensor:
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _reward_base_height(self) -> torch.Tensor:
        rel_z = self.base_pos[:, 2] - self.base_terrain_h
        return torch.square(rel_z - 0.78)

    def _reward_dof_acc(self) -> torch.Tensor:
        return torch.sum(torch.square((self.dof_vel - self.last_dof_vel) / self.dt), dim=1)

    def _reward_dof_vel(self) -> torch.Tensor:
        return torch.sum(torch.square(self.dof_vel), dim=1)

    def _reward_action_rate(self) -> torch.Tensor:
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_dof_pos_limits(self) -> torch.Tensor:
        out_low = -(self.dof_pos - self.dof_pos_limits_low).clamp(max=0.0)
        out_high = (self.dof_pos - self.dof_pos_limits_high).clamp(min=0.0)
        return torch.sum(out_low + out_high, dim=1)

    def _reward_hip_pos(self) -> torch.Tensor:
        return torch.sum(torch.square(self.dof_pos[:, [1, 2, 7, 8]]), dim=1)
