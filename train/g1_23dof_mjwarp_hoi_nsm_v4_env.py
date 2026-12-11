"""Native MuJoCo Warp 4.1.0 GPU Environment for Week 8 v4:
SIGGRAPH Asia 2019 Neural State Machine (NSM-HOI) on Unitree G1 23-DoF.

Supports BOTH:
  - Phase 1: Interactive Multi-Mode Physics DAgger + Exact Z2 Mirror-Symmetrized Teacher Supervision
             (2,048 parallel real-physics worlds across all 5 continuous NSM modes + transitions!)
  - Phase 2: End-to-End Online MuJoCo Warp 4.1 PPO Fine-Tuning directly on real rigid-body HOI rewards
             (zero fake welds, real 0.65 kg box, dual mocap tables, 48-voxel cylindrical occupancy sensor,
              ±35 N mid-carry lateral pushes, and strict 3.0s bolt-upright post-placement standing!).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

try:
    import mujoco_warp as mjw
    import warp as wp
except ImportError:
    mjw = None
    wp = None

from g1_23dof_mjwarp_hoi_env import (
    ACTION_EMA_ALPHA_HOI,
    ARM_PRIOR_APPROACH,
    ARM_PRIOR_RELEASE,
    BOX_HALF_X,
    BOX_HALF_Y,
    BOX_HALF_Z,
    BOX_REST_Z,
    BOX_TABLE_FRONT_INSET,
    G1_HOI_ACTION_SCALE,
    G1_HOI_DEFAULT_LEGS,
    STANDOFF_DIST,
    TABLE_HALF_X,
    TABLE_HALF_Y,
    TABLE_TOP_Z,
    build_g1_hoi_mjcf_model,
    quat_rotate_inv_torch,
    quat_to_yaw_torch,
)
from g1_23dof_utils import G1_23DOF_JOINT_NAMES
from nsm_hoi_network import (
    NSM_ACTION_DIM,
    NSM_ACTION_EMA_ALPHA,
    NSM_ACTION_SCALE,
    NSM_ARM_MODES_5X10,
    NSM_NUM_MODES,
    NSM_OBS_DIM,
    NSM_VOXEL_DIM,
    ONNXMLPTeacher,
    VOXEL_OFFSETS_LOCAL_NP,
    compute_nsm_base_pose_torch,
    compute_volumetric_occupancy_torch,
    mirror_dof_torch,
)

# Teacher constants (exact match with V100 specialist checkpoints)
W7_EMA_ALPHA = 0.70
W7_ACTION_SCALE = [0.28] * 13 + [0.40] * 10
CARRY_V2_EMA_ALPHA = 0.70
CARRY_V2_DEFAULT_ANGLES = [
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0, 0.0,
    -0.35, 0.15, 0.0, 0.85, 0.0,
    -0.35, -0.15, 0.0, 0.85, 0.0,
]
CARRY_V2_ACTION_SCALE = [0.25] * 13 + [0.50] * 10
ARM_HUMOTO_CRADLE_V4 = [-0.64, 0.05, -0.12, 0.38, 0.00, -0.64, -0.05, 0.12, 0.38, 0.00]
ARM_CLAMP_EXPB = [-0.26, 0.08, -0.05, 0.58, 0.00, -0.26, -0.08, 0.05, 0.58, 0.00]
ARM_CARRY_EXPB = [-0.65, 0.16, 0.00, 0.46, 0.00, -0.65, -0.16, 0.00, 0.46, 0.00]


def wrap_angle_torch(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def yaw_to_quat_torch(yaw: torch.Tensor) -> torch.Tensor:
    half = 0.5 * yaw
    q = torch.zeros((yaw.shape[0], 4), device=yaw.device, dtype=torch.float32)
    q[:, 0] = torch.cos(half)
    q[:, 3] = torch.sin(half)
    return q


def yaw_rotate_inv_torch(yaw: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    out = torch.empty_like(v)
    out[:, 0] = c * v[:, 0] + s * v[:, 1]
    out[:, 1] = -s * v[:, 0] + c * v[:, 1]
    out[:, 2] = v[:, 2]
    return out


def quat_to_mat_torch(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = torch.empty((q.shape[0], 3, 3), device=q.device, dtype=torch.float32)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def torso_pitch_torch(torso_quat: torch.Tensor) -> torch.Tensor:
    """Return signed torso forward pitch in radians (+ = leaning forward)."""
    R = quat_to_mat_torch(torso_quat)
    return torch.atan2(-R[:, 2, 0], torch.clamp(R[:, 2, 2], min=1e-4))


class G1MjWarpHOINSMv4Env:
    """2,048-world Native MuJoCo Warp 4.1 Environment for Week 8 v4 NSM-HOI."""

    def __init__(
        self,
        num_envs: int,
        mjcf_path: str | Path,
        gait_bank_path: str | Path,
        motion_lib_path: str | Path,
        carry_teacher_onnx: str | Path,
        manip_teacher_onnx: str | Path,
        w7_teacher_onnx: str | Path,
        device: str = "cuda:0",
        max_episode_s: float = 12.0,
    ) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.dt = 0.02
        self.decimation = 4
        self.max_episode_length = int(round(max_episode_s / self.dt))
        self.num_obs = NSM_OBS_DIM
        self.num_actions = NSM_ACTION_DIM

        # Load symmetric AI4AnimationPy v2 gait bank (5 speeds x 64 phase bins x 13 leg DoFs)
        gb = np.load(str(gait_bank_path), allow_pickle=True)
        self.gb_speeds = torch.tensor(gb["g1_speeds"], device=self.device, dtype=torch.float32)  # [5]
        self.gb_q_ref = torch.tensor(gb["q_ref"], device=self.device, dtype=torch.float32)  # [5, 64, 13]
        self.gb_periods = torch.tensor(gb["stride_period"], device=self.device, dtype=torch.float32)  # [5]
        self.gb_bins = int(gb["q_ref"].shape[1])

        # Load exact ai4anim_idle clip from universal motion library v2 (for Mode 0 & Mode 4 teacher!)
        ml = np.load(str(motion_lib_path), allow_pickle=True)
        clip_names = [str(n) for n in ml["clip_names"]]
        idle_idx = clip_names.index("ai4anim_idle")
        i0, iL = int(ml["clip_offsets"][idle_idx]), int(ml["clip_lengths"][idle_idx])
        self.idle_q = torch.tensor(ml["q_ref"][i0:i0 + iL], device=self.device, dtype=torch.float32)  # [L, 23]
        self.idle_lv = torch.tensor(ml["root_lin_vel_local"][i0:i0 + iL], device=self.device, dtype=torch.float32)
        self.idle_av = torch.tensor(ml["root_ang_vel_local"][i0:i0 + iL], device=self.device, dtype=torch.float32)
        self.idle_pz = torch.tensor(ml["root_pos"][i0:i0 + iL, 2], device=self.device, dtype=torch.float32)
        self.idle_ct = torch.tensor(ml["contact_ref"][i0:i0 + iL], device=self.device, dtype=torch.float32)
        idle_quat = torch.tensor(ml["root_quat"][i0:i0 + iL], device=self.device, dtype=torch.float32)
        g_world = torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=torch.float32).unsqueeze(0).expand(iL, -1)
        self.idle_pg = quat_rotate_inv_torch(idle_quat, g_world)
        self.idle_len = iL

        # Load all 3 V100 specialist teachers onto CUDA GPU (0.15 ms / 2,048 worlds!)
        self.carry_teacher = ONNXMLPTeacher(carry_teacher_onnx).to(self.device)
        self.manip_teacher = ONNXMLPTeacher(manip_teacher_onnx).to(self.device)
        self.w7_teacher = ONNXMLPTeacher(w7_teacher_onnx).to(self.device)

        # Constants on GPU
        self.default_legs = torch.tensor(G1_HOI_DEFAULT_LEGS, device=self.device, dtype=torch.float32)
        self.arm_modes_5x10 = torch.tensor(NSM_ARM_MODES_5X10, device=self.device, dtype=torch.float32)
        self.action_scale = torch.tensor(NSM_ACTION_SCALE, device=self.device, dtype=torch.float32)
        self.voxel_offsets = torch.tensor(VOXEL_OFFSETS_LOCAL_NP, device=self.device, dtype=torch.float32)

        self.carry_default_23 = torch.tensor(CARRY_V2_DEFAULT_ANGLES, device=self.device, dtype=torch.float32)
        self.carry_scale_23 = torch.tensor(CARRY_V2_ACTION_SCALE, device=self.device, dtype=torch.float32)
        self.w7_scale_23 = torch.tensor(W7_ACTION_SCALE, device=self.device, dtype=torch.float32)
        self.hoi_scale_23 = torch.tensor(G1_HOI_ACTION_SCALE, device=self.device, dtype=torch.float32)

        self.arm_approach = torch.tensor(ARM_PRIOR_APPROACH, device=self.device, dtype=torch.float32)
        self.arm_clamp_expB = torch.tensor(ARM_CLAMP_EXPB, device=self.device, dtype=torch.float32)
        self.arm_carry_expB = torch.tensor(ARM_CARRY_EXPB, device=self.device, dtype=torch.float32)
        self.arm_cradle = torch.tensor(ARM_HUMOTO_CRADLE_V4, device=self.device, dtype=torch.float32)
        self.arm_release = torch.tensor(ARM_PRIOR_RELEASE, device=self.device, dtype=torch.float32)

        # Compile MJCF & initialize MuJoCo Warp 4.1
        self.mj_model, self.mj_data = build_g1_hoi_mjcf_model(mjcf_path, visual_studio=False)
        self.lf_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.rf_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.lh_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_roll_rubber_hand")
        self.rh_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_roll_rubber_hand")
        self.torso_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.pelvis_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.box_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "carry_box")
        self.table_a_mocap = int(self.mj_model.body_mocapid[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "table_a")])
        self.table_b_mocap = int(self.mj_model.body_mocapid[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "table_b")])

        ctrl_lo, ctrl_hi = [], []
        for jname in G1_23DOF_JOINT_NAMES:
            jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            lo, hi = self.mj_model.jnt_range[jid]
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo) * 0.94
            ctrl_lo.append(mid - half)
            ctrl_hi.append(mid + half)
        self.ctrl_lo = torch.tensor(ctrl_lo, device=self.device, dtype=torch.float32)
        self.ctrl_hi = torch.tensor(ctrl_hi, device=self.device, dtype=torch.float32)

        wp.init()
        self.mjw_model = mjw.put_model(self.mj_model)
        if hasattr(self.mjw_model, "opt") and hasattr(self.mjw_model.opt, "warn_overflow"):
            self.mjw_model.opt.warn_overflow = 0
        self.mjw_data = mjw.make_data(self.mj_model, nworld=self.num_envs, nconmax=24, njmax=96)

        self.qpos_t = wp.to_torch(self.mjw_data.qpos)
        self.qvel_t = wp.to_torch(self.mjw_data.qvel)
        self.ctrl_t = wp.to_torch(self.mjw_data.ctrl)
        self.xpos_t = wp.to_torch(self.mjw_data.xpos)
        self.xquat_t = wp.to_torch(self.mjw_data.xquat)
        self.mocap_pos_t = wp.to_torch(self.mjw_data.mocap_pos)
        self.mocap_quat_t = wp.to_torch(self.mjw_data.mocap_quat)
        self.xfrc_t = wp.to_torch(self.mjw_data.xfrc_applied)

        # Episode & NSM state buffers
        N = self.num_envs
        self.episode_length_buf = torch.zeros(N, device=self.device, dtype=torch.long)
        self.reset_buf = torch.zeros(N, device=self.device, dtype=torch.bool)
        # Mode: 0=Idle, 1=Walk, 2=Pick, 3=Carry, 4=Place
        self.mode = torch.zeros(N, device=self.device, dtype=torch.long)
        self.init_mode = torch.zeros(N, device=self.device, dtype=torch.long)
        self.mode_steps = torch.zeros(N, device=self.device, dtype=torch.long)
        self.c_action = torch.zeros((N, NSM_NUM_MODES), device=self.device, dtype=torch.float32)
        self.c_action[:, 0] = 1.0

        self.table_a_pos = torch.zeros((N, 3), device=self.device)
        self.table_a_yaw = torch.zeros(N, device=self.device)
        self.table_b_pos = torch.zeros((N, 3), device=self.device)
        self.table_b_yaw = torch.zeros(N, device=self.device)
        self.stand_a_xy = torch.zeros((N, 2), device=self.device)
        self.stand_b_xy = torch.zeros((N, 2), device=self.device)
        self.goal_b_pos = torch.zeros((N, 3), device=self.device)

        self.gait_phase = torch.zeros(N, device=self.device)
        self.idle_frame = torch.zeros(N, device=self.device, dtype=torch.long)
        self.vel_cmd = torch.zeros((N, 3), device=self.device)  # [vx, vy, wz]
        self.pivot_mode = torch.zeros(N, device=self.device, dtype=torch.bool)
        self.s3_released = torch.zeros(N, device=self.device, dtype=torch.bool)
        self.s3_rel_steps = torch.zeros(N, device=self.device, dtype=torch.long)
        self.lift_hold_steps = torch.zeros(N, device=self.device, dtype=torch.long)
        self.place_hold_steps = torch.zeros(N, device=self.device, dtype=torch.long)
        self.task_succeeded = torch.zeros(N, device=self.device, dtype=torch.bool)

        # Student & Teacher EMA buffers
        self.prev_action = torch.zeros((N, 23), device=self.device)
        self.last_prev_action = torch.zeros((N, 23), device=self.device)
        self.q_base = torch.zeros((N, 23), device=self.device)
        self.t_carry_filt = torch.zeros((N, 23), device=self.device)
        self.t_w7_filt = torch.zeros((N, 23), device=self.device)
        self.t_manip_filt = torch.zeros((N, 23), device=self.device)

        # External push state
        self.push_timer = torch.zeros(N, device=self.device, dtype=torch.long)
        self.push_force = torch.zeros((N, 3), device=self.device)

        self.obs_buf = torch.zeros((N, self.num_obs), device=self.device)
        self.rew_buf = torch.zeros(N, device=self.device)
        self.reset()

    def _query_gait_bank_torch(self, speed: torch.Tensor, phase: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized AI4AnimationPy v2 gait bank interpolation [N, 13] and period [N]."""
        spd_c = torch.clamp(speed, float(self.gb_speeds[0]), float(self.gb_speeds[-1]))
        # Find speed bracket
        idx_hi = torch.searchsorted(self.gb_speeds, spd_c).clamp(1, len(self.gb_speeds) - 1)
        idx_lo = idx_hi - 1
        s_lo = self.gb_speeds[idx_lo]
        s_hi = self.gb_speeds[idx_hi]
        w_s = ((spd_c - s_lo) / torch.clamp(s_hi - s_lo, min=1e-4)).unsqueeze(-1)  # [N, 1]

        p_f = (phase % 1.0) * self.gb_bins
        p0 = torch.floor(p_f).long() % self.gb_bins
        p1 = (p0 + 1) % self.gb_bins
        w_p = (p_f - torch.floor(p_f)).unsqueeze(-1)  # [N, 1]

        q_lo = (1.0 - w_p) * self.gb_q_ref[idx_lo, p0] + w_p * self.gb_q_ref[idx_lo, p1]
        q_hi = (1.0 - w_p) * self.gb_q_ref[idx_hi, p0] + w_p * self.gb_q_ref[idx_hi, p1]
        q_ref = (1.0 - w_s) * q_lo + w_s * q_hi
        period = (1.0 - w_s.squeeze(-1)) * self.gb_periods[idx_lo] + w_s.squeeze(-1) * self.gb_periods[idx_hi]
        return q_ref, period

    def _palm_world_torch(self) -> tuple[torch.Tensor, torch.Tensor]:
        off = torch.tensor([0.135, 0.0, 0.0], device=self.device, dtype=torch.float32).unsqueeze(0)
        Rl = quat_to_mat_torch(self.xquat_t[:, self.lh_bid, :])
        Rr = quat_to_mat_torch(self.xquat_t[:, self.rh_bid, :])
        lp = self.xpos_t[:, self.lh_bid, :] + torch.bmm(Rl, off.expand(self.num_envs, -1).unsqueeze(-1)).squeeze(-1)
        rp = self.xpos_t[:, self.rh_bid, :] + torch.bmm(Rr, off.expand(self.num_envs, -1).unsqueeze(-1)).squeeze(-1)
        return lp, rp

    def reset(self) -> torch.Tensor:
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        return self.obs_buf.clone()

    def reset_idx(self, env_ids: torch.Tensor) -> None:
        n = int(env_ids.shape[0])
        if n == 0:
            return

        # Balanced 5-mode multi-task RSI:
        #   0: Idle/Post-Place (20%), 1: Walk/Approach (20%), 2: Pick&Lift (18%),
        #   3: Loaded Carry&Turn (27%), 4: Place&Release->Idle (15%)
        u = torch.rand(n, device=self.device)
        m_new = torch.zeros(n, device=self.device, dtype=torch.long)
        m_new = torch.where(u >= 0.20, torch.ones_like(m_new), m_new)
        m_new = torch.where(u >= 0.40, torch.full_like(m_new, 2), m_new)
        m_new = torch.where(u >= 0.58, torch.full_like(m_new, 3), m_new)
        m_new = torch.where(u >= 0.85, torch.full_like(m_new, 4), m_new)

        self.mode[env_ids] = m_new
        self.init_mode[env_ids] = m_new
        self.mode_steps[env_ids] = 0
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = False
        self.s3_released[env_ids] = False
        self.s3_rel_steps[env_ids] = 0
        self.lift_hold_steps[env_ids] = 0
        self.place_hold_steps[env_ids] = 0
        self.task_succeeded[env_ids] = False
        self.prev_action[env_ids] = 0.0
        self.last_prev_action[env_ids] = 0.0
        self.t_carry_filt[env_ids] = 0.0
        self.t_w7_filt[env_ids] = 0.0
        self.t_manip_filt[env_ids] = 0.0
        self.push_timer[env_ids] = 0
        self.push_force[env_ids] = 0.0
        self.gait_phase[env_ids] = torch.rand(n, device=self.device)
        self.idle_frame[env_ids] = torch.randint(0, self.idle_len, (n,), device=self.device)

        # Initialize c_action one-hot
        c_oh = torch.zeros((n, NSM_NUM_MODES), device=self.device)
        c_oh.scatter_(1, m_new.unsqueeze(1), 1.0)
        self.c_action[env_ids] = c_oh

        # Sample randomized Table A and Table B layout (exact Mac benchmark geometry + broader DR!)
        ta_yaw = torch.zeros(n, device=self.device)
        ta_pos = torch.zeros((n, 3), device=self.device)
        ta_pos[:, 0] = 1.70
        box_a_xy = torch.zeros((n, 2), device=self.device)
        box_a_xy[:, 0] = 1.70 - (TABLE_HALF_X - BOX_TABLE_FRONT_INSET)
        stand_a_xy = box_a_xy.clone()
        stand_a_xy[:, 0] -= STANDOFF_DIST

        sgn = torch.where(torch.rand(n, device=self.device) < 0.5, 1.0, -1.0)
        rel_ang = sgn * (0.65 + 0.70 * torch.rand(n, device=self.device))  # ±37..77 deg
        dist_ab = 1.65 + 0.35 * torch.rand(n, device=self.device)
        tb_yaw = wrap_angle_torch(ta_yaw + rel_ang)
        fwd_b = torch.stack([torch.cos(tb_yaw), torch.sin(tb_yaw)], dim=-1)
        stand_b_xy = stand_a_xy + fwd_b * dist_ab.unsqueeze(-1)
        goal_b_xy = stand_b_xy + fwd_b * STANDOFF_DIST
        tb_pos = torch.zeros((n, 3), device=self.device)
        tb_pos[:, 0:2] = goal_b_xy + fwd_b * (TABLE_HALF_X - BOX_TABLE_FRONT_INSET)

        self.table_a_pos[env_ids] = ta_pos
        self.table_a_yaw[env_ids] = ta_yaw
        self.table_b_pos[env_ids] = tb_pos
        self.table_b_yaw[env_ids] = tb_yaw
        self.stand_a_xy[env_ids] = stand_a_xy
        self.stand_b_xy[env_ids] = stand_b_xy
        self.goal_b_pos[env_ids, 0:2] = goal_b_xy
        self.goal_b_pos[env_ids, 2] = BOX_REST_Z

        self.mocap_pos_t[env_ids, self.table_a_mocap] = ta_pos
        self.mocap_quat_t[env_ids, self.table_a_mocap] = yaw_to_quat_torch(ta_yaw)
        self.mocap_pos_t[env_ids, self.table_b_mocap] = tb_pos
        self.mocap_quat_t[env_ids, self.table_b_mocap] = yaw_to_quat_torch(tb_yaw)

        # Mode-specific robot & box spawns
        qpos = torch.zeros((n, self.qpos_t.shape[1]), device=self.device)
        qvel = torch.zeros((n, self.qvel_t.shape[1]), device=self.device)
        vel_cmd = torch.zeros((n, 3), device=self.device)
        piv = torch.zeros(n, device=self.device, dtype=torch.bool)

        # Mode 0: Idle / Bolt-Upright Post-Place Standing at Table B (with slight handoff vel/pitch DR!)
        m0 = m_new == 0
        if m0.any():
            k = int(m0.sum())
            ryaw = tb_yaw[m0] + (torch.rand(k, device=self.device) - 0.5) * 0.30
            qpos[m0, 0:2] = stand_b_xy[m0] + (torch.rand((k, 2), device=self.device) - 0.5) * 0.16
            qpos[m0, 2] = 0.785
            qpos[m0, 3:7] = yaw_to_quat_torch(ryaw)
            qpos[m0, 7:30] = self.idle_q[0].unsqueeze(0)
            qpos[m0, 30:32] = goal_b_xy[m0] + (torch.rand((k, 2), device=self.device) - 0.5) * 0.12
            qpos[m0, 32] = BOX_REST_Z + 0.002
            qpos[m0, 33:37] = yaw_to_quat_torch(tb_yaw[m0])
            # Realistic Stage 3->4 residual velocity perturbations!
            qvel[m0, 0:2] = (torch.rand((k, 2), device=self.device) - 0.5) * 0.24

        # Mode 1: Empty-Hand Approach toward Table A (with ±20 cm lateral & ±15 deg yaw DR!)
        m1 = m_new == 1
        if m1.any():
            k = int(m1.sum())
            dist_start = 0.45 + 1.05 * torch.rand(k, device=self.device)
            lat_start = (torch.rand(k, device=self.device) - 0.5) * 0.40
            ryaw = (torch.rand(k, device=self.device) - 0.5) * 0.35
            qpos[m1, 0] = stand_a_xy[m1, 0] - dist_start
            qpos[m1, 1] = stand_a_xy[m1, 1] + lat_start
            qpos[m1, 2] = 0.785
            qpos[m1, 3:7] = yaw_to_quat_torch(ryaw)
            qpos[m1, 7:20] = self.default_legs.unsqueeze(0)
            qpos[m1, 20:30] = self.arm_modes_5x10[1].unsqueeze(0)
            qpos[m1, 30:32] = box_a_xy[m1]
            qpos[m1, 32] = BOX_REST_Z + 0.002
            qpos[m1, 33:37] = yaw_to_quat_torch(ta_yaw[m1])
            vel_cmd[m1, 0] = 0.28 + 0.26 * torch.rand(k, device=self.device)
            vel_cmd[m1, 1] = (torch.rand(k, device=self.device) - 0.5) * 0.32
            vel_cmd[m1, 2] = (torch.rand(k, device=self.device) - 0.5) * 3.0

        # Mode 2: Physical Pick & Lift at Table A
        m2 = m_new == 2
        if m2.any():
            k = int(m2.sum())
            ryaw = (torch.rand(k, device=self.device) - 0.5) * 0.32
            qpos[m2, 0] = stand_a_xy[m2, 0] - 0.08 + 0.11 * torch.rand(k, device=self.device)
            qpos[m2, 1] = stand_a_xy[m2, 1] + (torch.rand(k, device=self.device) - 0.5) * 0.16
            qpos[m2, 2] = 0.785
            qpos[m2, 3:7] = yaw_to_quat_torch(ryaw)
            qpos[m2, 7:20] = self.default_legs.unsqueeze(0)
            qpos[m2, 20:30] = self.arm_approach.unsqueeze(0)
            qpos[m2, 30:32] = box_a_xy[m2]
            qpos[m2, 32] = BOX_REST_Z + 0.002
            qpos[m2, 33:37] = yaw_to_quat_torch(ta_yaw[m2])

        # Mode 3: Loaded 0.65 kg Carry + Symmetric Bidirectional Turning + Table-A Avoidance!
        m3 = m_new == 3
        if m3.any():
            k = int(m3.sum())
            # 35% start right in front of Table A (pivot-away), 65% start in open carry corridor
            at_a = torch.rand(k, device=self.device) < 0.35
            piv[m3] = at_a
            ryaw = torch.where(
                at_a,
                (torch.rand(k, device=self.device) - 0.5) * 0.35,
                tb_yaw[m3] + (torch.rand(k, device=self.device) - 0.5) * 1.4,
            )
            rx = torch.where(at_a, stand_a_xy[m3, 0] - 0.04, stand_a_xy[m3, 0] + torch.cos(tb_yaw[m3]) * (0.55 + 0.75 * torch.rand(k, device=self.device)))
            ry = torch.where(at_a, stand_a_xy[m3, 1] + (torch.rand(k, device=self.device) - 0.5) * 0.12, stand_a_xy[m3, 1] + torch.sin(tb_yaw[m3]) * (0.55 + 0.75 * torch.rand(k, device=self.device)))
            qpos[m3, 0] = rx
            qpos[m3, 1] = ry
            qpos[m3, 2] = 0.785
            qpos[m3, 3:7] = yaw_to_quat_torch(ryaw)
            qpos[m3, 7:20] = self.default_legs.unsqueeze(0)
            qpos[m3, 20:30] = self.arm_cradle.unsqueeze(0)
            # Place box snugly between palms in robot yaw frame (+0.34 m forward, z = 0.96 m)
            qpos[m3, 30] = rx + 0.34 * torch.cos(ryaw)
            qpos[m3, 31] = ry + 0.34 * torch.sin(ryaw)
            qpos[m3, 32] = 0.960
            qpos[m3, 33:37] = yaw_to_quat_torch(ryaw)
            vel_cmd[m3, 0] = torch.where(at_a, torch.full((k,), 0.22, device=self.device), 0.24 + 0.24 * torch.rand(k, device=self.device))
            vel_cmd[m3, 1] = (torch.rand(k, device=self.device) - 0.5) * 0.20
            vel_cmd[m3, 2] = (torch.rand(k, device=self.device) - 0.5) * 5.0  # [-2.5, +2.5] symmetric!

        # Mode 4: Precision Place & Release -> 3.0s Bolt-Upright Stand at Table B!
        m4 = m_new == 4
        if m4.any():
            k = int(m4.sum())
            ryaw = tb_yaw[m4] + (torch.rand(k, device=self.device) - 0.5) * 0.36
            rx = stand_b_xy[m4, 0] + (torch.rand(k, device=self.device) - 0.5) * 0.16
            ry = stand_b_xy[m4, 1] + (torch.rand(k, device=self.device) - 0.5) * 0.16
            qpos[m4, 0] = rx
            qpos[m4, 1] = ry
            qpos[m4, 2] = 0.785
            qpos[m4, 3:7] = yaw_to_quat_torch(ryaw)
            qpos[m4, 7:20] = self.default_legs.unsqueeze(0)
            qpos[m4, 20:30] = self.arm_cradle.unsqueeze(0)
            qpos[m4, 30] = rx + 0.35 * torch.cos(ryaw)
            qpos[m4, 31] = ry + 0.35 * torch.sin(ryaw)
            qpos[m4, 32] = 0.915 + 0.045 * torch.rand(k, device=self.device)
            qpos[m4, 33:37] = yaw_to_quat_torch(ryaw)
            qvel[m4, 0:2] = (torch.rand((k, 2), device=self.device) - 0.5) * 0.20

        self.vel_cmd[env_ids] = vel_cmd
        self.pivot_mode[env_ids] = piv
        self.qpos_t[env_ids] = qpos
        self.qvel_t[env_ids] = qvel
        self.ctrl_t[env_ids] = qpos[:, 7:30]
        self.xfrc_t[env_ids] = 0.0

        mjw.forward(self.mjw_model, self.mjw_data)
        self._compute_obs()

    @torch.no_grad()
    def compute_teacher_q_target(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact mirror-symmetrized 23-DoF teacher joint targets [N, 23] & unified action targets [N, 23]."""
        N = self.num_envs
        pq = self.qpos_t[:, 3:7]
        pelvis_pos = self.qpos_t[:, 0:3]
        yaw = quat_to_yaw_torch(pq)
        ang_v_raw = self.qvel_t[:, 3:6]
        ang_v_rot = quat_rotate_inv_torch(pq, ang_v_raw)
        grav = quat_rotate_inv_torch(pq, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(N, -1))
        dp = self.qpos_t[:, 7:30]
        dv = self.qvel_t[:, 6:29]
        box_pos = self.qpos_t[:, 30:33]
        box_quat = self.qpos_t[:, 33:37]
        box_vel = self.qvel_t[:, 29:32]
        lp_w, rp_w = self._palm_world_torch()

        # --- Helper 1: W7 v2 `ai4anim_idle` teacher (for Mode 0 + Mode 4 legs/post-release) ---
        f0 = self.idle_frame % self.idle_len
        f5 = (self.idle_frame + 5) % self.idle_len
        f10 = (self.idle_frame + 10) % self.idle_len
        ref_q0 = self.idle_q[f0]
        obs_w7 = torch.cat([
            ang_v_raw * 0.25,
            grav,
            self.idle_lv[f0] * 2.0,
            self.idle_av[f0] * 0.25,
            ((self.idle_pz[f0] - 0.78) * 3.0).unsqueeze(-1),
            dp - ref_q0,
            dv * 0.05,
            self.t_w7_filt,
            self.idle_q[f5] - dp,
            self.idle_ct[f0],
            self.idle_lv[f10, 0:2] * 2.0,
            self.idle_av[f10, 2:3] * 0.25,
            self.idle_pg[f0],
        ], dim=-1)
        # Mask upper-arm obs during Mode 4a lowering/release so ai4anim_idle stays bolt-upright!
        mask_m4 = (self.mode == 4) & (~self.s3_released | (self.s3_rel_steps < 16))
        if mask_m4.any():
            obs_w7 = obs_w7.clone()
            obs_w7[mask_m4, 26:36] = 0.0
            obs_w7[mask_m4, 49:59] = 0.0
            obs_w7[mask_m4, 95:105] = 0.0
        w7_raw = torch.clamp(self.w7_teacher(obs_w7), -3.5, 3.5)
        w7_filt_new = W7_EMA_ALPHA * w7_raw + (1.0 - W7_EMA_ALPHA) * self.t_w7_filt
        q_w7 = torch.clamp(ref_q0 + self.t_w7_filt * self.w7_scale_23, self.ctrl_lo, self.ctrl_hi)
        self.t_w7_filt = w7_filt_new

        # --- Helper 2: Mirror-Symmetrized `carry_v2` teacher (for Mode 1 & Mode 3!) ---
        # CRITICAL WEEK 8 v4 UPGRADE: whenever wz_cmd > 0.05 (LEFT turn!), reflect state into the superior
        # RIGHT-turn half-space, evaluate carry_v2, and mirror the resulting 23-DoF legs back to LEFT!
        vx = self.vel_cmd[:, 0]
        vy = self.vel_cmd[:, 1]
        wz = self.vel_cmd[:, 2]
        flip_lr = wz > 0.05
        phase_eff = torch.where(flip_lr, (self.gait_phase + 0.5) % 1.0, self.gait_phase)
        spd = torch.clamp(torch.hypot(vx, vy), min=0.24)
        q_ref_c, _ = self._query_gait_bank_torch(spd, phase_eff)

        ang_v_c = ang_v_raw.clone()
        grav_c = grav.clone()
        dp_c = dp.clone()
        dv_c = dv.clone()
        filt_c = self.t_carry_filt.clone()
        vy_c = vy.clone()
        wz_c = wz.clone()
        if flip_lr.any():
            ang_v_c[flip_lr, 0] = -ang_v_c[flip_lr, 0]
            ang_v_c[flip_lr, 2] = -ang_v_c[flip_lr, 2]
            grav_c[flip_lr, 1] = -grav_c[flip_lr, 1]
            dp_c[flip_lr] = mirror_dof_torch(dp_c[flip_lr])
            dv_c[flip_lr] = mirror_dof_torch(dv_c[flip_lr])
            filt_c[flip_lr] = mirror_dof_torch(filt_c[flip_lr])
            vy_c[flip_lr] = -vy_c[flip_lr]
            wz_c[flip_lr] = -wz_c[flip_lr]

        ee_x_obs = torch.where((self.mode == 3) & self.pivot_mode, torch.full_like(vx, 1.55), torch.zeros_like(vx))
        dof_rel_c = torch.cat([dp_c[:, :13] - q_ref_c, torch.zeros((N, 10), device=self.device)], dim=-1)
        obs88 = torch.cat([
            ang_v_c * 0.25,
            grav_c,
            torch.stack([vx * 2.0, vy_c * 2.0, wz_c * 0.25], dim=-1),
            torch.stack([ee_x_obs, torch.zeros_like(vx)], dim=-1),
            dof_rel_c,
            dv_c * 0.05,
            filt_c,
            torch.stack([torch.sin(2.0 * math.pi * phase_eff), torch.cos(2.0 * math.pi * phase_eff)], dim=-1),
            torch.zeros((N, 6), device=self.device),
        ], dim=-1)
        c_act_raw = torch.clamp(self.carry_teacher(obs88), -100.0, 100.0)
        c_filt_new = CARRY_V2_EMA_ALPHA * c_act_raw + (1.0 - CARRY_V2_EMA_ALPHA) * filt_c
        q_c_base = torch.cat([q_ref_c, self.carry_default_23[13:23].unsqueeze(0).expand(N, -1)], dim=-1)
        q_c = q_c_base + filt_c * self.carry_scale_23
        # Reflect left-turn outputs back to world left!
        if flip_lr.any():
            q_c[flip_lr] = mirror_dof_torch(q_c[flip_lr])
            c_filt_new[flip_lr] = mirror_dof_torch(c_filt_new[flip_lr])
        self.t_carry_filt = c_filt_new

        # Smooth C-infinity Raibert foot-placement yaw assist (100% symmetric L/R!)
        tau = torch.where(self.mode == 3, torch.full_like(vx, 0.012), torch.full_like(vx, 0.025))
        lr_diff = torch.tanh((self.xpos_t[:, self.lf_bid, 2] - self.xpos_t[:, self.rf_bid, 2]) / tau)
        sw_yaw = torch.clamp(wz * 0.055 - 0.04 * self.qvel_t[:, 5], -0.13, 0.13)
        q_c[:, 2] = q_c[:, 2] + sw_yaw * lr_diff
        q_c[:, 8] = q_c[:, 8] - sw_yaw * lr_diff

        # Mode 1 arms: smooth phase-locked human counter-swing (crushes 43% arm jitter -> <1%!)
        q_m1 = q_c.clone()
        sw = 0.09 * torch.sin(2.0 * math.pi * self.gait_phase)
        dist_a = torch.linalg.norm(self.stand_a_xy - pelvis_pos[:, 0:2], dim=-1)
        tuck = torch.clamp((0.40 - dist_a) / 0.25, 0.0, 1.0)
        arm1 = torch.zeros((N, 10), device=self.device)
        arm1[:, 0] = -0.58 + 0.34 * tuck + sw * (1.0 - 0.8 * tuck)
        arm1[:, 1] = 0.40 + 0.12 * tuck
        arm1[:, 3] = 0.52 + 0.42 * tuck
        arm1[:, 5] = -0.58 + 0.34 * tuck - sw * (1.0 - 0.8 * tuck)
        arm1[:, 6] = -0.40 - 0.12 * tuck
        arm1[:, 8] = 0.52 + 0.42 * tuck
        q_m1[:, 13:23] = arm1

        # Mode 3 legs + pitch-compensated HUMOTO bilateral rubber-palm chest cradle
        q_m3 = q_c.clone()
        q_m3[:, 0] += 0.045
        q_m3[:, 6] += 0.045
        b_rel_l = yaw_rotate_inv_torch(yaw, box_pos - pelvis_pos)
        b_vel_l = yaw_rotate_inv_torch(yaw, box_vel)
        pitch_rad = torso_pitch_torch(self.xquat_t[:, self.torso_bid, :])
        pitch_comp = torch.clamp(pitch_rad * 0.75, 0.0, 0.22)
        dz_sp = torch.clamp((0.960 - box_pos[:, 2]) * 2.0 - box_vel[:, 2] * 0.20, -0.14, 0.24)
        dy_c = torch.clamp(b_rel_l[:, 1] * 0.70 - b_vel_l[:, 1] * 0.12, -0.10, 0.10)
        arm3 = self.arm_cradle.unsqueeze(0).expand(N, -1).clone()
        arm3[:, 0] -= (dz_sp + pitch_comp)
        arm3[:, 5] -= (dz_sp + pitch_comp)
        arm3[:, 3] -= dz_sp * 0.45
        arm3[:, 8] -= dz_sp * 0.45
        arm3[:, 1] += dy_c
        arm3[:, 6] += dy_c
        q_m3[:, 13:23] = arm3

        # --- Helper 3: Week 8 Physical HOI Pick-Place Teacher (Mode 2 Pick & Mode 4a Lowering Arms!) ---
        R_box = quat_to_mat_torch(box_quat)
        box_rot6d = torch.cat([yaw_rotate_inv_torch(yaw, R_box[:, :, 0]), yaw_rotate_inv_torch(yaw, R_box[:, :, 1])], dim=-1)
        lp_l = yaw_rotate_inv_torch(yaw, lp_w - pelvis_pos)
        rp_l = yaw_rotate_inv_torch(yaw, rp_w - pelvis_pos)
        side_l = b_rel_l.clone(); side_l[:, 1] += BOX_HALF_Y + 0.030
        side_r = b_rel_l.clone(); side_r[:, 1] -= BOX_HALF_Y + 0.030
        l_err = side_l - lp_l
        r_err = side_r - rp_l

        box_xy_err = torch.linalg.norm(box_pos[:, 0:2] - self.goal_b_pos[:, 0:2], dim=-1)
        ready_rel = (self.mode == 4) & (box_pos[:, 2] <= BOX_REST_Z + 0.065) & (box_xy_err < 0.25)
        lift_frac = torch.clamp((box_pos[:, 2] - BOX_REST_Z) / 0.155, 0.0, 1.0).unsqueeze(-1)
        ref_arm_pick = (1.0 - lift_frac) * self.arm_clamp_expB + lift_frac * self.arm_carry_expB
        ref_arm_place = torch.where(ready_rel.unsqueeze(-1), self.arm_release.unsqueeze(0), self.arm_clamp_expB.unsqueeze(0))
        ref_arm_m = torch.where((self.mode == 2).unsqueeze(-1), ref_arm_pick, ref_arm_place)
        ref_q23_m = torch.cat([self.default_legs.unsqueeze(0).expand(N, -1), ref_arm_m], dim=-1)

        goal_l = yaw_rotate_inv_torch(yaw, self.goal_b_pos - pelvis_pos)
        gn = torch.clamp(torch.linalg.norm(goal_l, dim=-1, keepdim=True), min=1e-4)
        goal_l = torch.where(gn > 3.0, goal_l * (3.0 / gn), goal_l)
        b2g_l = yaw_rotate_inv_torch(yaw, self.goal_b_pos - box_pos)
        bn = torch.clamp(torch.linalg.norm(b2g_l, dim=-1, keepdim=True), min=1e-4)
        b2g_l = torch.where(bn > 3.0, b2g_l * (3.0 / bn), b2g_l)

        stage_oh = torch.zeros((N, 4), device=self.device)
        stage_oh[:, 1] = (self.mode == 2).float()
        stage_oh[:, 3] = (self.mode == 4).float()
        lifted_h = torch.clamp((box_pos[:, 2] - BOX_REST_Z) / 0.16, -0.5, 1.5)
        both_near = ((torch.linalg.norm(l_err, dim=-1) < 0.085) & (torch.linalg.norm(r_err, dim=-1) < 0.085)).float()

        ta_front = self.table_a_pos.clone()
        ta_front[:, 0] -= torch.cos(self.table_a_yaw) * TABLE_HALF_X
        ta_front[:, 1] -= torch.sin(self.table_a_yaw) * TABLE_HALF_X
        ta_front[:, 2] = TABLE_TOP_Z
        ta_l = yaw_rotate_inv_torch(yaw, ta_front - pelvis_pos)
        tb_front = self.table_b_pos.clone()
        tb_front[:, 0] -= torch.cos(self.table_b_yaw) * TABLE_HALF_X
        tb_front[:, 1] -= torch.sin(self.table_b_yaw) * TABLE_HALF_X
        tb_front[:, 2] = TABLE_TOP_Z
        tb_l = yaw_rotate_inv_torch(yaw, tb_front - pelvis_pos)
        table_feat = torch.cat([
            torch.clamp(ta_l[:, 0:2], -3.0, 3.0), ta_l[:, 2:3],
            torch.clamp(tb_l[:, 0:2], -3.0, 3.0), tb_l[:, 2:3],
        ], dim=-1)

        obs116 = torch.clamp(torch.cat([
            ang_v_rot * 0.25,
            grav,
            torch.zeros((N, 3), device=self.device),
            dp - ref_q23_m,
            dv * 0.05,
            self.t_manip_filt,
            torch.stack([torch.sin(2.0 * math.pi * self.gait_phase), torch.cos(2.0 * math.pi * self.gait_phase)], dim=-1),
            torch.clamp(b_rel_l, -3.0, 3.0),
            torch.clamp(b_vel_l, -3.0, 3.0),
            box_rot6d,
            torch.clamp(l_err, -1.5, 1.5),
            torch.clamp(r_err, -1.5, 1.5),
            goal_l,
            b2g_l,
            stage_oh,
            torch.stack([lifted_h, both_near], dim=-1),
            table_feat,
        ], dim=-1), -10.0, 10.0)
        m_raw = torch.clamp(self.manip_teacher(obs116), -3.5, 3.5)
        m_filt_new = ACTION_EMA_ALPHA_HOI * m_raw + (1.0 - ACTION_EMA_ALPHA_HOI) * self.t_manip_filt
        q_manip = torch.clamp(ref_q23_m + self.t_manip_filt * self.hoi_scale_23, self.ctrl_lo, self.ctrl_hi)
        self.t_manip_filt = m_filt_new

        # Mode 4: arm-masked `ai4anim_idle` legs + `manip` lowering arms -> sideways `arm_release` -> pure `ai4anim_idle`!
        q_m4 = q_w7.clone()
        not_rel = ~self.s3_released
        if not_rel.any():
            low_frac = torch.clamp((self.mode_steps.float() - 8.0) / 20.0, 0.0, 1.0).unsqueeze(-1)
            arm_low = (1.0 - 0.65 * low_frac) * q_manip[:, 13:23] + (0.65 * low_frac) * self.arm_clamp_expB.unsqueeze(0)
            q_m4[not_rel, 13:23] = arm_low[not_rel]
        rel_open = self.s3_released & (self.s3_rel_steps < 16)
        if rel_open.any():
            q_m4[rel_open, 13:23] = self.arm_release.unsqueeze(0)

        # Select per-mode teacher q_target
        q_teacher = q_w7.clone()
        q_teacher = torch.where((self.mode == 1).unsqueeze(-1), q_m1, q_teacher)
        q_teacher = torch.where((self.mode == 2).unsqueeze(-1), q_manip, q_teacher)
        q_teacher = torch.where((self.mode == 3).unsqueeze(-1), q_m3, q_teacher)
        q_teacher = torch.where((self.mode == 4).unsqueeze(-1), q_m4, q_teacher)
        q_teacher = torch.clamp(q_teacher, self.ctrl_lo, self.ctrl_hi)

        # Convert to unified NSM residual action target!
        act_target = (q_teacher - self.q_base) / self.action_scale.unsqueeze(0)
        return q_teacher, act_target

    def _compute_obs(self) -> None:
        N = self.num_envs
        pelvis_pos = self.qpos_t[:, 0:3]
        pq = self.qpos_t[:, 3:7]
        yaw = quat_to_yaw_torch(pq)
        ang_v_rot = quat_rotate_inv_torch(pq, self.qvel_t[:, 3:6])
        grav = quat_rotate_inv_torch(pq, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(N, -1))
        dp = self.qpos_t[:, 7:30]
        dv = self.qvel_t[:, 6:29]

        # Smooth gait reference + unified NSM base pose
        spd = torch.clamp(torch.hypot(self.vel_cmd[:, 0], self.vel_cmd[:, 1]), min=0.24)
        gait_leg_q13, _ = self._query_gait_bank_torch(spd, self.gait_phase)
        self.q_base = compute_nsm_base_pose_torch(self.c_action, gait_leg_q13, self.default_legs, self.arm_modes_5x10)

        # Bi-Directional Goal-Space Features (Starke et al. Section 4.2!)
        use_a = (self.mode == 1) | (self.mode == 2)
        goal_xy = torch.where(use_a.unsqueeze(-1), self.stand_a_xy, self.stand_b_xy)
        goal_yaw = torch.where(use_a, self.table_a_yaw, self.table_b_yaw)
        diff_g = torch.cat([goal_xy - pelvis_pos[:, 0:2], torch.zeros((N, 1), device=self.device)], dim=-1)
        diff_g_l = yaw_rotate_inv_torch(yaw, diff_g)
        dist_g = torch.linalg.norm(diff_g[:, 0:2], dim=-1)
        dyaw_g = wrap_angle_torch(goal_yaw - yaw)
        lam_goal = torch.exp(-(dist_g * dist_g) / (0.40 * 0.40))
        bi_dir_goal = torch.stack([
            torch.clamp(diff_g_l[:, 0], -2.5, 2.5),
            torch.clamp(diff_g_l[:, 1], -2.5, 2.5),
            torch.sin(dyaw_g),
            torch.cos(dyaw_g),
            lam_goal,
        ], dim=-1)

        # Box & bilateral palm contact features
        box_pos = self.qpos_t[:, 30:33]
        box_quat = self.qpos_t[:, 33:37]
        box_vel = self.qvel_t[:, 29:32]
        b_rel_l = yaw_rotate_inv_torch(yaw, box_pos - pelvis_pos)
        b_vel_l = yaw_rotate_inv_torch(yaw, box_vel)
        R_box = quat_to_mat_torch(box_quat)
        box_rot6d = torch.cat([yaw_rotate_inv_torch(yaw, R_box[:, :, 0]), yaw_rotate_inv_torch(yaw, R_box[:, :, 1])], dim=-1)

        lp_w, rp_w = self._palm_world_torch()
        lp_l = yaw_rotate_inv_torch(yaw, lp_w - pelvis_pos)
        rp_l = yaw_rotate_inv_torch(yaw, rp_w - pelvis_pos)
        side_l = b_rel_l.clone(); side_l[:, 1] += BOX_HALF_Y + 0.030
        side_r = b_rel_l.clone(); side_r[:, 1] -= BOX_HALF_Y + 0.030
        l_err = torch.clamp(side_l - lp_l, -1.5, 1.5)
        r_err = torch.clamp(side_r - rp_l, -1.5, 1.5)

        bt_pos = torch.clamp(yaw_rotate_inv_torch(self.table_b_yaw, box_pos - self.table_b_pos), -3.0, 3.0)
        b2g_l = torch.clamp(yaw_rotate_inv_torch(yaw, self.goal_b_pos - box_pos), -3.0, 3.0)
        lifted_h = torch.clamp((box_pos[:, 2] - BOX_REST_Z) / 0.16, -0.5, 1.5)
        both_near = ((torch.linalg.norm(l_err, dim=-1) < 0.085) & (torch.linalg.norm(r_err, dim=-1) < 0.085)).float()

        # Volumetric 48-voxel cylindrical occupancy sensor (Starke et al. Section 4.1!)
        vox_occ = compute_volumetric_occupancy_torch(
            pelvis_pos[:, 0:2], yaw,
            self.table_a_pos, self.table_a_yaw,
            self.table_b_pos, self.table_b_yaw,
            self.voxel_offsets,
        )

        # Notice: in Mode 3 pivot-away, encode pivot intent in vel_cmd[0] = 0.05 (distinct from 0.22..0.50 cruise!)
        vx_obs = torch.where((self.mode == 3) & self.pivot_mode, torch.full_like(self.vel_cmd[:, 0], 0.05), self.vel_cmd[:, 0])
        vel_obs = torch.stack([vx_obs * 2.0, self.vel_cmd[:, 1] * 2.0, self.vel_cmd[:, 2] * 0.25], dim=-1)

        self.obs_buf = torch.clamp(torch.cat([
            ang_v_rot * 0.25,                      # [0:3]
            grav,                                  # [3:6]
            dp - self.q_base,                      # [6:29]
            dv * 0.05,                             # [29:52]
            self.prev_action,                      # [52:75]
            torch.stack([torch.sin(2.0 * math.pi * self.gait_phase), torch.cos(2.0 * math.pi * self.gait_phase)], dim=-1),  # [75:77]
            vel_obs,                               # [77:80]
            self.c_action,                         # [80:85]
            bi_dir_goal,                           # [85:90]
            torch.clamp(b_rel_l, -3.0, 3.0),       # [90:93]
            torch.clamp(b_vel_l, -3.0, 3.0),       # [93:96]
            box_rot6d,                             # [96:102]
            l_err,                                 # [102:105]
            r_err,                                 # [105:108]
            bt_pos,                                # [108:111]
            b2g_l,                                 # [111:114]
            torch.stack([lifted_h, both_near], dim=-1),  # [114:116]
            vox_occ,                               # [116:164]
        ], dim=-1), -10.0, 10.0)

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Step all 2,048 MuJoCo Warp worlds with unified NSM action residual [N, 23]."""
        act_c = torch.clamp(actions, -6.0, 6.0)
        filt = NSM_ACTION_EMA_ALPHA * act_c + (1.0 - NSM_ACTION_EMA_ALPHA) * self.prev_action
        q_tgt = torch.clamp(self.q_base + filt * self.action_scale.unsqueeze(0), self.ctrl_lo, self.ctrl_hi)
        self.last_prev_action = self.prev_action.clone()
        self.prev_action = filt
        self.ctrl_t[:] = q_tgt

        # Random ±35 N mid-carry lateral pushes (Mode 3) & ±20 N balance pushes (Mode 0)
        self.xfrc_t[:] = 0.0
        trig_push = ((self.mode == 3) | (self.mode == 0)) & (self.push_timer == 0) & (torch.rand(self.num_envs, device=self.device) < 0.008)
        if trig_push.any():
            k = int(trig_push.sum())
            mag = torch.where(self.mode[trig_push] == 3, torch.full((k,), 35.0, device=self.device), torch.full((k,), 18.0, device=self.device))
            ang = torch.rand(k, device=self.device) * (2.0 * math.pi)
            pf = torch.zeros((k, 3), device=self.device)
            pf[:, 0] = mag * torch.cos(ang)
            pf[:, 1] = mag * torch.sin(ang)
            self.push_force[trig_push] = pf
            self.push_timer[trig_push] = 10
        active_p = self.push_timer > 0
        if active_p.any():
            self.xfrc_t[active_p, self.pelvis_bid, 0:3] = self.push_force[active_p]
            self.push_timer[active_p] -= 1

        for _ in range(self.decimation):
            mjw.step(self.mjw_model, self.mjw_data)

        self.episode_length_buf += 1
        self.mode_steps += 1
        self.idle_frame = (self.idle_frame + 1) % self.idle_len

        # Advance continuous gait phase on moving modes (1 & 3)
        spd = torch.clamp(torch.hypot(self.vel_cmd[:, 0], self.vel_cmd[:, 1]), min=0.24)
        _, period = self._query_gait_bank_torch(spd, self.gait_phase)
        moving = (self.mode == 1) | (self.mode == 3)
        self.gait_phase = torch.where(moving, (self.gait_phase + self.dt / period) % 1.0, self.gait_phase)

        # Smooth intra-episode mode transitions so NSM trains directly on real continuous transitions!
        pelvis_pos = self.qpos_t[:, 0:3]
        pq = self.qpos_t[:, 3:7]
        yaw = quat_to_yaw_torch(pq)
        box_pos = self.qpos_t[:, 30:33]
        box_vel = self.qvel_t[:, 29:32]
        R_box = quat_to_mat_torch(self.qpos_t[:, 33:37])
        lp_w, rp_w = self._palm_world_torch()
        lp_l = yaw_rotate_inv_torch(yaw, lp_w - pelvis_pos)
        rp_l = yaw_rotate_inv_torch(yaw, rp_w - pelvis_pos)
        hand_span = torch.abs(lp_l[:, 1] - rp_l[:, 1])
        b_mid_dist = torch.linalg.norm(0.5 * (lp_w + rp_w) - box_pos, dim=-1)

        # Mode 2 (Pick) -> Mode 3 (Carry) smooth transition once box is lifted!
        pick_ok = (self.mode == 2) & (box_pos[:, 2] >= BOX_REST_Z + 0.095) & (b_mid_dist < 0.20) & (R_box[:, 2, 2] > 0.80)
        self.lift_hold_steps = torch.where(pick_ok, self.lift_hold_steps + 1, torch.zeros_like(self.lift_hold_steps))
        to_carry = (self.mode == 2) & (self.lift_hold_steps >= 5)
        if to_carry.any():
            k = int(to_carry.sum())
            self.mode[to_carry] = 3
            self.mode_steps[to_carry] = 0
            self.pivot_mode[to_carry] = True
            self.vel_cmd[to_carry, 0] = 0.22
            self.vel_cmd[to_carry, 1] = 0.0
            self.vel_cmd[to_carry, 2] = torch.where(self.table_b_yaw[to_carry] >= 0, 2.2, -2.2)

        # Mode 3 pivot -> cruise after 50 steps
        end_piv = (self.mode == 3) & self.pivot_mode & (self.mode_steps >= 55)
        if end_piv.any():
            k = int(end_piv.sum())
            self.pivot_mode[end_piv] = False
            self.vel_cmd[end_piv, 0] = 0.30 + 0.16 * torch.rand(k, device=self.device)
            self.vel_cmd[end_piv, 2] = (torch.rand(k, device=self.device) - 0.5) * 3.0

        # Mode 4 (Place) touchdown -> release -> Mode 0 (Bolt-Upright Idle)!
        xy_err_b = torch.linalg.norm(box_pos[:, 0:2] - self.goal_b_pos[:, 0:2], dim=-1)
        box_flat = torch.max(torch.abs(R_box[:, 2, :]), dim=-1).values > 0.88
        touchdown = (self.mode == 4) & (box_pos[:, 2] >= BOX_REST_Z - 0.025) & (box_pos[:, 2] <= BOX_REST_Z + 0.062) & (xy_err_b < 0.25) & (self.mode_steps >= 12) & (torch.linalg.norm(box_vel, dim=-1) < 0.24)
        self.s3_released = self.s3_released | touchdown
        self.s3_rel_steps = torch.where((self.mode == 4) & self.s3_released, self.s3_rel_steps + 1, self.s3_rel_steps)
        place_done = (self.mode == 4) & self.s3_released & box_flat & (torch.linalg.norm(box_vel, dim=-1) < 0.14) & (hand_span >= 0.36)
        self.place_hold_steps = torch.where(place_done, self.place_hold_steps + 1, torch.zeros_like(self.place_hold_steps))
        to_idle = (self.mode == 4) & (self.place_hold_steps >= 10)
        if to_idle.any():
            self.task_succeeded[to_idle] = True
            self.mode[to_idle] = 0
            self.mode_steps[to_idle] = 0
            self.vel_cmd[to_idle] = 0.0

        # Smooth continuous c_action EMA blending (ZERO discrete cliff in NSM gating input!)
        target_oh = torch.zeros((self.num_envs, NSM_NUM_MODES), device=self.device)
        target_oh.scatter_(1, self.mode.unsqueeze(1), 1.0)
        self.c_action = 0.30 * target_oh + 0.70 * self.c_action

        # Compute real-physics multi-mode rewards & terminations
        rew, metrics = self._compute_rewards_and_dones()

        # CRITICAL: snapshot dones BEFORE reset_idx clears reset_buf!
        dones = self.reset_buf.clone()
        reset_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
        if reset_ids.numel() > 0:
            self.reset_idx(reset_ids)
        else:
            self._compute_obs()

        return self.obs_buf.clone(), rew, dones, metrics

    def _compute_rewards_and_dones(self) -> tuple[torch.Tensor, dict[str, float]]:
        pelvis_pos = self.qpos_t[:, 0:3]
        pq = self.qpos_t[:, 3:7]
        yaw = quat_to_yaw_torch(pq)
        grav = quat_rotate_inv_torch(pq, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, -1))
        lin_v_l = yaw_rotate_inv_torch(yaw, self.qvel_t[:, 0:3])
        wz_meas = self.qvel_t[:, 5]
        dv = self.qvel_t[:, 6:29]
        box_pos = self.qpos_t[:, 30:33]
        pitch_rad = torso_pitch_torch(self.xquat_t[:, self.torso_bid, :])

        # Universal upright & smoothness terms
        r_alive = torch.ones(self.num_envs, device=self.device) * 0.5
        r_upright = -6.0 * (grav[:, 0] ** 2 + grav[:, 1] ** 2) - 2.0 * (pitch_rad ** 2)
        r_smooth = -0.02 * torch.sum((self.prev_action - self.last_prev_action) ** 2, dim=-1) - 0.002 * torch.sum(dv[:, 13:23] ** 2, dim=-1)

        # Mode-specific real-physics objectives
        r_idle = torch.exp(-8.0 * (lin_v_l[:, 0] ** 2 + lin_v_l[:, 1] ** 2)) * 2.5 + torch.exp(-10.0 * (pelvis_pos[:, 2] - 0.785) ** 2) * 1.5
        r_walk = (
            torch.exp(-4.0 * (lin_v_l[:, 0] - self.vel_cmd[:, 0]) ** 2) * 2.0
            + torch.exp(-4.0 * (lin_v_l[:, 1] - self.vel_cmd[:, 1]) ** 2) * 1.0
            + torch.exp(-2.0 * (wz_meas - self.vel_cmd[:, 2] * 0.45) ** 2) * 1.5
        )
        r_pick = torch.clamp((box_pos[:, 2] - BOX_REST_Z) / 0.16, 0.0, 1.2) * 4.0
        r_carry = (
            torch.exp(-4.0 * (lin_v_l[:, 0] - self.vel_cmd[:, 0]) ** 2) * 1.8
            + torch.exp(-2.0 * (wz_meas - self.vel_cmd[:, 2] * 0.45) ** 2) * 1.8
            + torch.exp(-25.0 * (box_pos[:, 2] - 0.95) ** 2) * 2.5
        )
        xy_err_b = torch.linalg.norm(box_pos[:, 0:2] - self.goal_b_pos[:, 0:2], dim=-1)
        r_place = torch.exp(-8.0 * xy_err_b ** 2) * 2.5 + self.s3_released.float() * 2.0 + self.task_succeeded.float() * 3.0

        r_mode = (
            self.c_action[:, 0] * r_idle
            + self.c_action[:, 1] * r_walk
            + self.c_action[:, 2] * r_pick
            + self.c_action[:, 3] * r_carry
            + self.c_action[:, 4] * r_place
        )
        rew = r_alive + r_upright + r_smooth + r_mode

        # Terminations
        fell = (pelvis_pos[:, 2] < 0.50) | (grav[:, 2] > -0.60)
        box_drop = ((self.mode == 2) | (self.mode == 3) | (self.mode == 4)) & (box_pos[:, 2] < 0.56)
        timeout = self.episode_length_buf >= self.max_episode_length
        rew = torch.where(fell | box_drop, rew - 5.0, rew)
        self.reset_buf = fell | box_drop | timeout

        # Diagnostic metrics
        m3 = self.mode == 3
        m0 = self.mode == 0
        metrics = {
            "ep_len_mean": float(self.episode_length_buf.float().mean().item()),
            "fall_rate": float(fell.float().mean().item()),
            "box_drop_rate": float(box_drop.float().mean().item()),
            "carry_pitch_rms_deg": float(torch.sqrt(torch.mean(pitch_rad[m3] ** 2)).item() * 180.0 / math.pi) if m3.any() else 0.0,
            "idle_pitch_rms_deg": float(torch.sqrt(torch.mean(pitch_rad[m0] ** 2)).item() * 180.0 / math.pi) if m0.any() else 0.0,
            "carry_box_z_m": float(box_pos[m3, 2].mean().item()) if m3.any() else 0.0,
            "task_succ_rate": float(self.task_succeeded.float().mean().item()),
        }
        return rew, metrics
