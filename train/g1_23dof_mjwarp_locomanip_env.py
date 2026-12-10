"""Native MuJoCo Warp 4.1.0 Zero-Copy GPU RL Environment for Unitree G1 23-DoF
Whole-Body Dual-Arm Loco-Manipulation (Zero Cross-Engine Sim2Sim Gap).

Lower body (12 leg DoFs + 1 waist DoF) tracks dynamic locomotion commands
(vx, vy, wz) while rejecting external pelvis pushes and compensating for the
shifting Center-of-Mass of a physical 1.0 kg dual-hand payload (0.5 kg per palm).
Upper body (10 arm DoFs) actively tracks dynamic 3D dual-hand carrying targets
(cmd_ee_x, +/-0.16 m, cmd_ee_z) in torso frame while keeping the carried parcel
level and maintaining 32 cm palm-to-palm spacing.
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

# Physical dual-hand payload & manipulation geometry constants (identical in V100 & Mac)
PALM_OFFSET_LOCAL = (0.12, 0.0, 0.0)
PAYLOAD_MASS_PER_HAND_KG = 0.50  # 2 x 0.50 kg = 1.00 kg physical carried payload
EE_TARGET_Y_HALF = 0.16          # Symmetric +/-16 cm palm spacing (32 cm parcel width)
EE_X_NOMINAL = 0.31
EE_Z_NOMINAL = 0.08

# Ready-to-carry default pose: athletic legs + arms centered in carry workspace
G1_LOCOMANIP_DEFAULT_ANGLES = G1_23DOF_DEFAULT_ANGLES.copy()
G1_LOCOMANIP_DEFAULT_ANGLES[13:18] = np.array([-0.45, 0.15, 0.00, 0.55, 0.00], dtype=np.float32)
G1_LOCOMANIP_DEFAULT_ANGLES[18:23] = np.array([-0.45, -0.15, 0.00, 0.55, 0.00], dtype=np.float32)

# Fine action scale on legs/waist (0.25) and agile reach scale on arms (0.50)
G1_LOCOMANIP_ACTION_SCALE = np.array([0.25] * 13 + [0.50] * 10, dtype=np.float32)


def build_g1_locomanip_mjcf_model(
    mjcf_path: str | Path,
    payload_mass_per_hand: float = PAYLOAD_MASS_PER_HAND_KG,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile cleaned 23-DoF G1 + physical 1.0 kg dual-hand payload in MuJoCo 4.1 MjSpec."""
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

    # Attach physical 0.50 kg palm load bodies to left & right rubber hands (zero extra DoFs/contacts)
    for body in spec.bodies:
        if body.name == "left_wrist_roll_rubber_hand":
            cb = body.add_body()
            cb.name = "left_palm_load"
            cb.pos = list(PALM_OFFSET_LOCAL)
            cb.mass = float(payload_mass_per_hand)
            cb.inertia = [0.002, 0.002, 0.002]
        elif body.name == "right_wrist_roll_rubber_hand":
            cb = body.add_body()
            cb.name = "right_palm_load"
            cb.pos = list(PALM_OFFSET_LOCAL)
            cb.mass = float(payload_mass_per_hand)
            cb.inertia = [0.002, 0.002, 0.002]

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
    qpos_idx = [
        model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
        for n in G1_23DOF_JOINT_NAMES
    ]
    data.qpos[0:3] = [0.0, 0.0, 0.79]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for i, a in enumerate(qpos_idx):
        data.qpos[a] = float(G1_LOCOMANIP_DEFAULT_ANGLES[i])
    data.ctrl[:] = G1_LOCOMANIP_DEFAULT_ANGLES
    mujoco.mj_forward(model, data)
    return model, data


def quat_rotate_inv_torch(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector v from world frame into local frame defined by unit quaternion q=(w,x,y,z)."""
    qw = q[:, 0:1]
    qv = -q[:, 1:4]
    return (
        v * (2.0 * qw * qw - 1.0)
        + torch.cross(qv, v, dim=-1) * qw * 2.0
        + qv * torch.sum(qv * v, dim=-1, keepdim=True) * 2.0
    )


def get_default_mjwarp_locomanip_cfg() -> dict[str, Any]:
    return {
        "num_actions": 23,
        "num_obs": 88,              # 3 ang_vel + 3 grav + 3 loco_cmd + 2 ee_cmd + 23 q + 23 dq + 23 act + 2 phase + 6 ee_err
        "num_privileged_obs": 97,   # 3 base_lin_vel + 6 palm_pos_torso + 88 clean actor obs
        "dt": 0.02,
        "substeps": 4,
        "episode_length_s": 20.0,
        "loco_resampling_time_s": 5.0,
        "ee_resampling_time_s": 3.5,
        "clip_actions": 100.0,
        "base_init_height": 0.79,
        "gait_period_s": 0.8,
        "simulate_action_latency": True,
        "add_obs_noise": True,
        "push_interval_s": 5.0,
        "max_push_vel_xy": 0.35,
        "payload_dr_extra_n_per_hand": 2.0,  # +/-2 N per hand -> +/-4 N (+/-0.4 kg) payload DR around 1.0 kg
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
            "tracking_lin_vel": 4.5,
            "tracking_ang_vel": 3.0,
            "alive": 0.25,
            "contact": 0.30,
            "feet_swing_height": -18.0,
            "lin_vel_z": -1.5,
            "ang_vel_xy": -0.05,
            "orientation": -2.0,
            "base_height": -10.0,
            "hip_pos": -0.8,
            "waist_yaw": -0.8,
            "ee_pos_coarse": 2.0,
            "ee_pos_fine": 2.2,
            "ee_parcel_level": 1.0,
            "wrist_roll_reg": -0.30,
            "arm_vel": -2.0e-3,
            "action_rate": -0.012,
            "dof_acc": -2.5e-7,
            "dof_vel": -1.0e-3,
            "dof_pos_limits": -5.0,
        },
    }


class G1LocoManipMuJoCoWarpEnv:
    """rsl_rl-compatible zero-copy GPU RL environment running natively on mujoco_warp 4.1.0."""

    def __init__(
        self,
        mjcf_path: str | Path,
        num_envs: int = 2048,
        cfg: dict[str, Any] | None = None,
        device: str = "cuda",
    ) -> None:
        self.cfg = get_default_mjwarp_locomanip_cfg() if cfg is None else cfg
        self.num_envs = num_envs
        self.num_actions = int(self.cfg["num_actions"])
        self.num_obs = int(self.cfg["num_obs"])
        self.num_privileged_obs = int(self.cfg["num_privileged_obs"])
        self.dt = float(self.cfg["dt"])
        self.substeps = int(self.cfg["substeps"])
        self.max_episode_length = math.ceil(float(self.cfg["episode_length_s"]) / self.dt)
        self.device = torch.device(device)

        wp.init()
        self.mj_model, self.mj_data = build_g1_locomanip_mjcf_model(mjcf_path)
        self.m_gpu = mjw.put_model(self.mj_model)
        if hasattr(self.m_gpu, "opt") and hasattr(self.m_gpu.opt, "warn_overflow"):
            self.m_gpu.opt.warn_overflow = 0
        self.d_gpu = mjw.put_data(self.mj_model, self.mj_data, nworld=num_envs, nconmax=24, njmax=64)

        # Zero-copy PyTorch views into Warp GPU arrays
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

        # Buffers
        self.obs_buf = torch.zeros((num_envs, self.num_obs), device=self.device)
        self.priv_obs_buf = torch.zeros((num_envs, self.num_privileged_obs), device=self.device)
        self.rew_buf = torch.zeros((num_envs,), device=self.device)
        self.reset_buf = torch.ones((num_envs,), device=self.device, dtype=torch.bool)
        self.episode_length_buf = torch.zeros((num_envs,), device=self.device, dtype=torch.long)

        # 5D command: [vx, vy, wz, ee_x, ee_z]
        self.commands = torch.zeros((num_envs, 5), device=self.device)
        self.actions = torch.zeros((num_envs, self.num_actions), device=self.device)
        self.last_actions = torch.zeros_like(self.actions)
        self.last_dof_vel = torch.zeros((num_envs, self.num_actions), device=self.device)

        self.base_pos = torch.zeros((num_envs, 3), device=self.device)
        self.base_quat = torch.zeros((num_envs, 4), device=self.device)
        self.base_lin_vel = torch.zeros((num_envs, 3), device=self.device)
        self.base_ang_vel = torch.zeros((num_envs, 3), device=self.device)
        self.projected_gravity = torch.zeros((num_envs, 3), device=self.device)
        self.dof_pos = torch.zeros((num_envs, self.num_actions), device=self.device)
        self.dof_vel = torch.zeros((num_envs, self.num_actions), device=self.device)
        self.feet_pos = torch.zeros((num_envs, 2, 3), device=self.device)
        self.phase = torch.zeros((num_envs,), device=self.device)
        self.leg_phase = torch.zeros((num_envs, 2), device=self.device)

        # Dual-hand end-effector buffers in torso_link frame
        self.left_palm_torso = torch.zeros((num_envs, 3), device=self.device)
        self.right_palm_torso = torch.zeros((num_envs, 3), device=self.device)
        self.left_target_torso = torch.zeros((num_envs, 3), device=self.device)
        self.right_target_torso = torch.zeros((num_envs, 3), device=self.device)
        self.ee_err_left = torch.zeros((num_envs, 3), device=self.device)
        self.ee_err_right = torch.zeros((num_envs, 3), device=self.device)
        self.ee_err_norm = torch.zeros((num_envs,), device=self.device)
        self.parcel_tilt_deg = torch.zeros((num_envs,), device=self.device)

        # Per-episode extra payload force DR
        self.payload_extra_fz = torch.zeros((num_envs,), device=self.device)

        s = self.cfg["obs_scales"]
        self.loco_cmd_scale = torch.tensor([s["lin_vel"], s["lin_vel"], s["ang_vel"]], device=self.device)
        self.noise_vec = torch.zeros((self.num_obs,), device=self.device)
        self.noise_vec[0:3] = 0.2 * s["ang_vel"]
        self.noise_vec[3:6] = 0.05
        self.noise_vec[11 : 11 + 23] = 0.01 * s["dof_pos"]
        self.noise_vec[11 + 23 : 11 + 46] = 1.5 * s["dof_vel"]
        self.noise_vec[82:88] = 0.005 * s["ee_err"]  # 5 mm FK sensing jitter

        self.reward_scales = {k: float(v) * self.dt for k, v in self.cfg["reward_scales"].items()}
        self.reward_functions = {name: getattr(self, f"_reward_{name}") for name in self.reward_scales}
        self.episode_sums = {name: torch.zeros((num_envs,), device=self.device) for name in self.reward_scales}

        self.step_counter = 0
        self.extras: dict[str, Any] = {}
        self.reset()

    def _resample_loco_commands(self, envs_idx: torch.Tensor) -> None:
        if len(envs_idx) == 0:
            return
        r = self.cfg["command_ranges"]
        n = len(envs_idx)
        self.commands[envs_idx, 0] = torch.empty(n, device=self.device).uniform_(*r["lin_vel_x"])
        vy = torch.empty(n, device=self.device).uniform_(*r["lin_vel_y"])
        wz = torch.empty(n, device=self.device).uniform_(*r["ang_vel_z"])
        # 30% straight-line walking commands so zero-yaw cruising is razor-straight
        straight = torch.rand(n, device=self.device) < 0.30
        self.commands[envs_idx, 1] = torch.where(straight, torch.zeros_like(vy), vy)
        self.commands[envs_idx, 2] = torch.where(straight, torch.zeros_like(wz), wz)

    def _resample_ee_commands(self, envs_idx: torch.Tensor) -> None:
        if len(envs_idx) == 0:
            return
        r = self.cfg["command_ranges"]
        n = len(envs_idx)
        self.commands[envs_idx, 3] = torch.empty(n, device=self.device).uniform_(*r["ee_x"])
        self.commands[envs_idx, 4] = torch.empty(n, device=self.device).uniform_(*r["ee_z"])

    def _update_state_buffers(self) -> None:
        self.base_pos[:] = self.qpos_t[:, 0:3]
        self.base_quat[:] = self.qpos_t[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inv_torch(self.base_quat, self.qvel_t[:, 0:3])
        self.base_ang_vel[:] = self.qvel_t[:, 3:6]
        self.projected_gravity[:] = quat_rotate_inv_torch(self.base_quat, self.global_gravity)
        self.dof_pos[:] = self.qpos_t[:, 7:30]
        self.dof_vel[:] = self.qvel_t[:, 6:29]

        self.feet_pos[:, 0, :] = self.xpos_t[:, self.left_foot_bid, :]
        self.feet_pos[:, 1, :] = self.xpos_t[:, self.right_foot_bid, :]

        # Exact dual-hand palm positions in torso_link local frame
        torso_pos = self.xpos_t[:, self.torso_bid, :]
        torso_quat = self.xquat_t[:, self.torso_bid, :]
        self.left_palm_torso[:] = quat_rotate_inv_torch(
            torso_quat, self.xpos_t[:, self.left_palm_bid, :] - torso_pos
        )
        self.right_palm_torso[:] = quat_rotate_inv_torch(
            torso_quat, self.xpos_t[:, self.right_palm_bid, :] - torso_pos
        )

        # Dual-hand symmetric carrying targets in torso frame
        self.left_target_torso[:, 0] = self.commands[:, 3]
        self.left_target_torso[:, 1] = EE_TARGET_Y_HALF
        self.left_target_torso[:, 2] = self.commands[:, 4]

        self.right_target_torso[:, 0] = self.commands[:, 3]
        self.right_target_torso[:, 1] = -EE_TARGET_Y_HALF
        self.right_target_torso[:, 2] = self.commands[:, 4]

        self.ee_err_left[:] = self.left_palm_torso - self.left_target_torso
        self.ee_err_right[:] = self.right_palm_torso - self.right_target_torso
        err_l = torch.norm(self.ee_err_left, dim=-1)
        err_r = torch.norm(self.ee_err_right, dim=-1)
        self.ee_err_norm[:] = 0.5 * (err_l + err_r)

        # Parcel roll tilt angle between left and right palms
        diff_lr = self.left_palm_torso - self.right_palm_torso
        horiz = torch.clamp(torch.sqrt(diff_lr[:, 0] ** 2 + diff_lr[:, 1] ** 2), min=0.05)
        self.parcel_tilt_deg[:] = torch.rad2deg(torch.atan2(torch.abs(diff_lr[:, 2]), horiz))

        period = float(self.cfg["gait_period_s"])
        self.phase[:] = ((self.episode_length_buf.float() * self.dt) % period) / period
        self.leg_phase[:, 0] = self.phase
        self.leg_phase[:, 1] = (self.phase + 0.5) % 1.0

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
                self.actions,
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

    def reset_idx(self, envs_idx: torch.Tensor) -> None:
        if len(envs_idx) == 0:
            return
        n = len(envs_idx)
        sx = torch.empty(n, device=self.device).uniform_(-2.0, 2.0)
        sy = torch.empty(n, device=self.device).uniform_(-2.0, 2.0)
        sz = torch.full((n,), float(self.cfg["base_init_height"]), device=self.device)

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
        log_dict["Metrics/vx_abs_err_mps"] = torch.mean(torch.abs(self.base_lin_vel[envs_idx, 0] - self.commands[envs_idx, 0])).item()
        log_dict["Metrics/wz_abs_err_rps"] = torch.mean(torch.abs(self.base_ang_vel[envs_idx, 2] - self.commands[envs_idx, 2])).item()
        log_dict["Metrics/ee_err_cm"] = torch.mean(self.ee_err_norm[envs_idx]).item() * 100.0
        log_dict["Metrics/parcel_tilt_deg"] = torch.mean(self.parcel_tilt_deg[envs_idx]).item()
        log_dict["Metrics/ep_len_mean"] = torch.mean(self.episode_length_buf[envs_idx].float()).item()
        self.extras["log"] = log_dict

        self.episode_length_buf[envs_idx] = 0
        self.reset_buf[envs_idx] = True
        self._resample_loco_commands(envs_idx)
        self._resample_ee_commands(envs_idx)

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
        target_dof_pos = exec_actions * self.action_scale + self.default_dof_pos
        self.ctrl_t.copy_(target_dof_pos)

        self.last_dof_vel[:] = self.dof_vel
        for _ in range(self.substeps):
            mjw.step(self.m_gpu, self.d_gpu)

        self.step_counter += 1
        self.episode_length_buf += 1
        self._update_state_buffers()

        # Random lateral & fore-aft pelvis velocity pushes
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

        reset_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if len(reset_ids) > 0:
            self.reset_idx(reset_ids)
            mjw.kinematics(self.m_gpu, self.d_gpu)
            self._update_state_buffers()

        self._compute_observations()
        self.last_actions[:] = self.actions
        return self.get_observations(), self.rew_buf.clone(), self.reset_buf.clone(), self.extras

    # ----------------- Whole-Body Loco-Manipulation Rewards -----------------
    def _reward_tracking_lin_vel(self) -> torch.Tensor:
        err_x = torch.square(self.commands[:, 0] - self.base_lin_vel[:, 0])
        err_y = torch.square(self.commands[:, 1] - self.base_lin_vel[:, 1])
        return torch.exp(-(err_x + err_y) / 0.12)

    def _reward_tracking_ang_vel(self) -> torch.Tensor:
        err = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-err / 0.10)

    def _reward_alive(self) -> torch.Tensor:
        return torch.ones((self.num_envs,), device=self.device)

    def _reward_contact(self) -> torch.Tensor:
        foot_z = self.feet_pos[:, :, 2]
        res = torch.zeros((self.num_envs,), device=self.device)
        for i in range(2):
            is_stance = self.leg_phase[:, i] < 0.55
            contact = foot_z[:, i] < 0.060
            res += (~(contact ^ is_stance)).float()
        return res

    def _reward_feet_swing_height(self) -> torch.Tensor:
        foot_z = self.feet_pos[:, :, 2]
        swing_mask = (self.leg_phase >= 0.55).float()
        pos_error = torch.square(foot_z - 0.105) * swing_mask
        return torch.sum(pos_error, dim=1)

    def _reward_lin_vel_z(self) -> torch.Tensor:
        return torch.square(self.base_lin_vel[:, 2])

    def _reward_ang_vel_xy(self) -> torch.Tensor:
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_orientation(self) -> torch.Tensor:
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _reward_base_height(self) -> torch.Tensor:
        return torch.square(self.base_pos[:, 2] - 0.78)

    def _reward_hip_pos(self) -> torch.Tensor:
        return torch.sum(torch.square(self.dof_pos[:, [1, 2, 7, 8]]), dim=1)

    def _reward_waist_yaw(self) -> torch.Tensor:
        return torch.square(self.dof_pos[:, 12])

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
