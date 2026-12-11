"""Native MuJoCo Warp 4.1.0 GPU Environment for Week 8 v5:
Unified Omni-NSM (K=12 Weight-Blended Mixture-of-Experts Whole-Body Cerebellum).

Unifies BOTH:
  - Modes 0..4: Real-Physics Dual-Table Pick-Carry-Place HOI (0.65 kg free box, rubber-palm friction,
                48-voxel cylindrical scene sensor, Bi-Directional goal-space control, symmetric L/R turns,
                ±35 N mid-carry lateral pushes, and 3.0 s bolt-upright post-placement standing); AND
  - Mode 5:     General Whole-Body Motion Mimic across ALL 26 Universal Motion Library v2 clips
                (Meta AI4AnimationPy + NVIDIA Kimodo-G1 + HybrIK video clips + L/R mirrors) with
                live 0.50 s synchronous dual-track cosine clip switching AND live cross-domain
                HOI <-> GeneralMimic transitions inside real-physics episodes!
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
from g1_23dof_mjwarp_hoi_nsm_v4_env import (
    ARM_CARRY_EXPB,
    ARM_CLAMP_EXPB,
    ARM_HUMOTO_CRADLE_V4,
    CARRY_V2_ACTION_SCALE,
    CARRY_V2_DEFAULT_ANGLES,
    CARRY_V2_EMA_ALPHA,
    W7_ACTION_SCALE,
    W7_EMA_ALPHA,
    quat_to_mat_torch,
    torso_pitch_torch,
    wrap_angle_torch,
    yaw_rotate_inv_torch,
    yaw_to_quat_torch,
)
from g1_23dof_utils import G1_23DOF_JOINT_NAMES
from nsm_hoi_network import (
    NSM_ARM_MODES_5X10,
    ONNXMLPTeacher,
    VOXEL_OFFSETS_LOCAL_NP,
    compute_volumetric_occupancy_torch,
    mirror_dof_torch,
)
from omni_nsm_network import (
    OMNI_ACTION_DIM,
    OMNI_ACTION_EMA_ALPHA,
    OMNI_ACTION_SCALE,
    OMNI_NUM_MODES,
    OMNI_OBS_DIM,
    compute_omni_base_pose_torch,
    load_nsm_v4_teacher_from_onnx,
)

BLEND_FRAMES_V5 = 25  # 0.50 s @ 50 Hz synchronous cosine blend (matches Week 7 v2!)


class G1MjWarpOmniNSMv5Env:
    """2,048-world MuJoCo Warp 4.1 real-physics GPU environment for Week 8 v5 Unified Omni-NSM."""

    def __init__(
        self,
        num_envs: int,
        mjcf_path: str | Path,
        gait_bank_path: str | Path,
        motion_lib_path: str | Path,
        nsm_v4_teacher_onnx: str | Path,
        w7_teacher_onnx: str | Path,
        device: str = "cuda:0",
        max_episode_s: float = 12.0,
    ) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.dt = 0.02
        self.decimation = 4
        self.max_episode_length = int(round(max_episode_s / self.dt))
        self.num_obs = OMNI_OBS_DIM
        self.num_actions = OMNI_ACTION_DIM

        # 1. Load AI4AnimationPy v2 symmetric gait bank
        gb = np.load(str(gait_bank_path), allow_pickle=True)
        self.gb_speeds = torch.tensor(gb["g1_speeds"], device=self.device, dtype=torch.float32)
        self.gb_q_ref = torch.tensor(gb["q_ref"], device=self.device, dtype=torch.float32)
        self.gb_periods = torch.tensor(gb["stride_period"], device=self.device, dtype=torch.float32)
        self.gb_bins = int(gb["q_ref"].shape[1])

        # 2. Load FULL 26-clip Universal Motion Library v2 onto GPU (for Mode 0/4 Idle AND Mode 5 GeneralMimic!)
        ml = np.load(str(motion_lib_path), allow_pickle=True)
        self.ml_q = torch.tensor(ml["q_ref"], device=self.device, dtype=torch.float32)
        self.ml_dq = torch.tensor(ml["dq_ref"], device=self.device, dtype=torch.float32)
        self.ml_rpos = torch.tensor(ml["root_pos"], device=self.device, dtype=torch.float32)
        self.ml_rquat = torch.tensor(ml["root_quat"], device=self.device, dtype=torch.float32)
        self.ml_lv = torch.tensor(ml["root_lin_vel_local"], device=self.device, dtype=torch.float32)
        self.ml_av = torch.tensor(ml["root_ang_vel_local"], device=self.device, dtype=torch.float32)
        self.ml_ct = torch.tensor(ml["contact_ref"], device=self.device, dtype=torch.float32)
        g_world = torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=torch.float32).unsqueeze(0).expand(self.ml_rquat.shape[0], -1)
        self.ml_pg = quat_rotate_inv_torch(self.ml_rquat, g_world)

        self.clip_offsets = torch.tensor(ml["clip_offsets"], device=self.device, dtype=torch.long)
        self.clip_lengths = torch.tensor(ml["clip_lengths"], device=self.device, dtype=torch.long)
        self.clip_is_cyclic = torch.tensor(ml["clip_is_cyclic"], device=self.device, dtype=torch.bool)
        self.clip_names = [str(s) for s in ml["clip_names"]]
        self.num_clips = len(self.clip_names)
        self.idle_clip_id = self.clip_names.index("ai4anim_idle")

        # Expressive in-place clips suitable for post-placement HOI -> Skill chaining right next to Table B!
        inplace_names = [
            "ai4anim_idle", "kimodo_wave", "kimodo_wave_mirror",
            "kimodo_squat", "kimodo_squat_mirror",
            "kimodo_boxing", "kimodo_boxing_mirror",
            "hybrik_taiji", "hybrik_taiji_mirror",
            "hybrik_dance", "hybrik_dance_mirror",
        ]
        self.inplace_clip_ids = torch.tensor(
            [self.clip_names.index(n) for n in inplace_names if n in self.clip_names],
            device=self.device,
            dtype=torch.long,
        )

        # Sampling weights across all 26 clips (upweight hard dynamic clips: squat 3.6x, dance 2.3x!)
        cw = np.ones(self.num_clips, dtype=np.float32)
        for ci, cn in enumerate(self.clip_names):
            if "squat" in cn:
                cw[ci] = 3.60
            elif "dance" in cn:
                cw[ci] = 2.30
            elif any(k in cn for k in ["run", "jog", "bigsteps", "taiji", "carry_box"]):
                cw[ci] = 1.75
            elif "idle" in cn:
                cw[ci] = 0.50
        self.clip_sample_probs = torch.tensor(cw / cw.sum(), device=self.device, dtype=torch.float32)

        # 3. Load TWO clean already-unified teachers onto CUDA GPU:
        #    - Modes 0..4 (HOI): Verified 8/10 Week 8 v4 NSM-HOI Teacher (ZERO 3-teacher filter mismatch!)
        #    - Mode 5 (26 Universal Clips): Verified 13/13 Week 7 v2 Universal Tracker Teacher!
        self.nsm_v4_teacher = load_nsm_v4_teacher_from_onnx(nsm_v4_teacher_onnx).to(self.device)
        self.w7_teacher = ONNXMLPTeacher(w7_teacher_onnx).to(self.device)

        # Constants on GPU
        self.default_legs = torch.tensor(G1_HOI_DEFAULT_LEGS, device=self.device, dtype=torch.float32)
        self.arm_modes_5x10 = torch.tensor(NSM_ARM_MODES_5X10, device=self.device, dtype=torch.float32)
        self.action_scale = torch.tensor(OMNI_ACTION_SCALE, device=self.device, dtype=torch.float32)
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

        # 4. Compile MJCF & initialize MuJoCo Warp 4.1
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
        self.mjw_data = mjw.make_data(self.mj_model, nworld=self.num_envs, nconmax=64, njmax=240)
        self.qpos_t = wp.to_torch(self.mjw_data.qpos)
        self.qvel_t = wp.to_torch(self.mjw_data.qvel)
        self.ctrl_t = wp.to_torch(self.mjw_data.ctrl)
        self.xpos_t = wp.to_torch(self.mjw_data.xpos)
        self.xquat_t = wp.to_torch(self.mjw_data.xquat)
        self.xfrc_t = wp.to_torch(self.mjw_data.xfrc_applied)
        self.mocap_pos_t = wp.to_torch(self.mjw_data.mocap_pos)
        self.mocap_quat_t = wp.to_torch(self.mjw_data.mocap_quat)

        # 5. Per-env buffers
        N = self.num_envs
        self.episode_length_buf = torch.zeros(N, device=self.device, dtype=torch.long)
        self.mode = torch.zeros(N, device=self.device, dtype=torch.long)
        self.mode_steps = torch.zeros(N, device=self.device, dtype=torch.long)
        self.c_action = torch.zeros((N, OMNI_NUM_MODES), device=self.device, dtype=torch.float32)
        self.gait_phase = torch.zeros(N, device=self.device, dtype=torch.float32)
        self.vel_cmd = torch.zeros((N, 3), device=self.device, dtype=torch.float32)

        # Dual-track synchronous motion player buffers (used for Mode 0/4 Idle AND Mode 5 GeneralMimic!)
        self.clip_id = torch.full((N,), self.idle_clip_id, device=self.device, dtype=torch.long)
        self.frame_id = torch.zeros(N, device=self.device, dtype=torch.long)
        self.prev_clip_id = torch.full((N,), self.idle_clip_id, device=self.device, dtype=torch.long)
        self.prev_frame_id = torch.zeros(N, device=self.device, dtype=torch.long)
        self.blend_step = torch.full((N,), BLEND_FRAMES_V5, device=self.device, dtype=torch.long)
        self.next_switch_step = torch.full((N,), 180, device=self.device, dtype=torch.long)
        self.mimic_in_room = torch.zeros(N, device=self.device, dtype=torch.bool)

        # Table & HOI task state
        self.table_a_pos = torch.zeros((N, 3), device=self.device)
        self.table_a_yaw = torch.zeros(N, device=self.device)
        self.table_b_pos = torch.zeros((N, 3), device=self.device)
        self.table_b_yaw = torch.zeros(N, device=self.device)
        self.stand_a_xy = torch.zeros((N, 2), device=self.device)
        self.stand_b_xy = torch.zeros((N, 2), device=self.device)
        self.goal_b_pos = torch.zeros((N, 3), device=self.device)
        self.pivot_mode = torch.zeros(N, device=self.device, dtype=torch.bool)
        self.s3_released = torch.zeros(N, device=self.device, dtype=torch.bool)
        self.s3_rel_steps = torch.zeros(N, device=self.device, dtype=torch.long)
        self.lift_hold_steps = torch.zeros(N, device=self.device, dtype=torch.long)
        self.place_hold_steps = torch.zeros(N, device=self.device, dtype=torch.long)

        # EMA & base pose buffers
        self.prev_action = torch.zeros((N, 23), device=self.device)
        self.q_base = torch.zeros((N, 23), device=self.device)
        self.t_carry_filt = torch.zeros((N, 23), device=self.device)
        self.t_w7_filt = torch.zeros((N, 23), device=self.device)
        self.t_manip_filt = torch.zeros((N, 23), device=self.device)

        # External pushes
        self.push_timer = torch.zeros(N, device=self.device, dtype=torch.long)
        self.push_force = torch.zeros((N, 3), device=self.device)

        # Cached synchronous reference sample for current step
        self.ref_q0 = torch.zeros((N, 23), device=self.device)
        self.ref_q5 = torch.zeros((N, 23), device=self.device)
        self.ref_lv0 = torch.zeros((N, 3), device=self.device)
        self.ref_av0 = torch.zeros((N, 3), device=self.device)
        self.ref_pz0 = torch.full((N,), 0.78, device=self.device)
        self.ref_ct0 = torch.ones((N, 2), device=self.device)
        self.ref_lv10 = torch.zeros((N, 2), device=self.device)
        self.ref_av10_z = torch.zeros((N, 1), device=self.device)
        self.ref_pg0 = torch.zeros((N, 3), device=self.device)

        self.obs_buf = torch.zeros((N, self.num_obs), device=self.device)
        self.reset()

    def _query_gait_bank_torch(self, speed: torch.Tensor, phase: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        spd_c = torch.clamp(speed, float(self.gb_speeds[0]), float(self.gb_speeds[-1]))
        idx_hi = torch.searchsorted(self.gb_speeds, spd_c).clamp(1, len(self.gb_speeds) - 1)
        idx_lo = idx_hi - 1
        s_lo, s_hi = self.gb_speeds[idx_lo], self.gb_speeds[idx_hi]
        w_s = ((spd_c - s_lo) / torch.clamp(s_hi - s_lo, min=1e-4)).unsqueeze(-1)
        p_f = (phase % 1.0) * self.gb_bins
        p0 = torch.floor(p_f).long() % self.gb_bins
        p1 = (p0 + 1) % self.gb_bins
        w_p = (p_f - torch.floor(p_f)).unsqueeze(-1)
        q_lo = (1.0 - w_p) * self.gb_q_ref[idx_lo, p0] + w_p * self.gb_q_ref[idx_lo, p1]
        q_hi = (1.0 - w_p) * self.gb_q_ref[idx_hi, p0] + w_p * self.gb_q_ref[idx_hi, p1]
        q_ref = (1.0 - w_s) * q_lo + w_s * q_hi
        period = (1.0 - w_s.squeeze(-1)) * self.gb_periods[idx_lo] + w_s.squeeze(-1) * self.gb_periods[idx_hi]
        return q_ref, period

    def _global_frame_idx(self, cid: torch.Tensor, fid: torch.Tensor) -> torch.Tensor:
        L = self.clip_lengths[cid]
        cyc = self.clip_is_cyclic[cid]
        f_eff = torch.where(cyc, fid % L, torch.clamp(fid, min=torch.zeros_like(L), max=L - 1))
        return self.clip_offsets[cid] + f_eff

    def _sample_sync_motion_lib(self) -> None:
        """Exact GPU mirror of SynchronousMotionPlayerV2: blends current t AND future t+5, t+10!"""
        alpha = 0.5 * (1.0 - torch.cos(math.pi * torch.clamp(self.blend_step.float() / float(BLEND_FRAMES_V5), 0.0, 1.0)))
        a1 = alpha.unsqueeze(-1)

        c0 = self._global_frame_idx(self.clip_id, self.frame_id)
        c5 = self._global_frame_idx(self.clip_id, self.frame_id + 5)
        c10 = self._global_frame_idx(self.clip_id, self.frame_id + 10)

        p0 = self._global_frame_idx(self.prev_clip_id, self.prev_frame_id)
        p5 = self._global_frame_idx(self.prev_clip_id, self.prev_frame_id + 5)
        p10 = self._global_frame_idx(self.prev_clip_id, self.prev_frame_id + 10)

        self.ref_q0 = (1.0 - a1) * self.ml_q[p0] + a1 * self.ml_q[c0]
        self.ref_q5 = (1.0 - a1) * self.ml_q[p5] + a1 * self.ml_q[c5]
        self.ref_lv0 = (1.0 - a1) * self.ml_lv[p0] + a1 * self.ml_lv[c0]
        self.ref_av0 = (1.0 - a1) * self.ml_av[p0] + a1 * self.ml_av[c0]
        self.ref_pz0 = (1.0 - alpha) * self.ml_rpos[p0, 2] + alpha * self.ml_rpos[c0, 2]
        self.ref_ct0 = (1.0 - a1) * self.ml_ct[p0] + a1 * self.ml_ct[c0]
        self.ref_lv10 = (1.0 - a1) * self.ml_lv[p10, 0:2] + a1 * self.ml_lv[c10, 0:2]
        self.ref_av10_z = (1.0 - a1) * self.ml_av[p10, 2:3] + a1 * self.ml_av[c10, 2:3]
        pg = (1.0 - a1) * self.ml_pg[p0] + a1 * self.ml_pg[c0]
        self.ref_pg0 = pg / torch.clamp(torch.linalg.norm(pg, dim=-1, keepdim=True), min=1e-4)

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

        # Balanced 6-mode RSI:
        #   0: Idle/Upright (10%), 1: EmptyWalk (12%), 2: PickLift (12%),
        #   3: LoadedCarry (18%), 4: PlaceRelease->Idle/Skill (10%), 5: GeneralMimic 26 clips (38%)!
        u = torch.rand(n, device=self.device)
        m_new = torch.full((n,), 5, device=self.device, dtype=torch.long)
        m_new[u < 0.62] = 4
        m_new[u < 0.52] = 3
        m_new[u < 0.34] = 2
        m_new[u < 0.22] = 1
        m_new[u < 0.10] = 0

        self.mode[env_ids] = m_new
        self.mode_steps[env_ids] = 0
        self.episode_length_buf[env_ids] = 0
        self.gait_phase[env_ids] = torch.rand(n, device=self.device)
        self.s3_released[env_ids] = False
        self.s3_rel_steps[env_ids] = 0
        self.lift_hold_steps[env_ids] = 0
        self.place_hold_steps[env_ids] = 0
        self.push_timer[env_ids] = 0
        self.push_force[env_ids] = 0.0

        # Sample Table A & Table B layout
        ta_yaw = torch.zeros(n, device=self.device)
        ta_pos = torch.zeros((n, 3), device=self.device)
        ta_pos[:, 0] = 1.70
        box_a_xy = torch.zeros((n, 2), device=self.device)
        box_a_xy[:, 0] = 1.70 - (TABLE_HALF_X - BOX_TABLE_FRONT_INSET)
        stand_a_xy = box_a_xy.clone()
        stand_a_xy[:, 0] -= STANDOFF_DIST

        sgn = torch.where(torch.rand(n, device=self.device) < 0.5, 1.0, -1.0)
        rel_ang = sgn * (0.65 + 0.70 * torch.rand(n, device=self.device))
        dist_ab = 1.65 + 0.35 * torch.rand(n, device=self.device)
        tb_yaw = wrap_angle_torch(ta_yaw + rel_ang)
        fwd_b = torch.stack([torch.cos(tb_yaw), torch.sin(tb_yaw)], dim=-1)
        stand_b_xy = stand_a_xy + fwd_b * dist_ab.unsqueeze(-1)
        goal_b_xy = stand_b_xy + fwd_b * STANDOFF_DIST
        tb_pos = torch.zeros((n, 3), device=self.device)
        tb_pos[:, 0:2] = goal_b_xy + fwd_b * (TABLE_HALF_X - BOX_TABLE_FRONT_INSET)

        # Default motion clip = ai4anim_idle
        cid = torch.full((n,), self.idle_clip_id, device=self.device, dtype=torch.long)
        fid = torch.zeros(n, device=self.device, dtype=torch.long)
        in_room = torch.ones(n, device=self.device, dtype=torch.bool)

        qpos = torch.zeros((n, self.qpos_t.shape[1]), device=self.device)
        qvel = torch.zeros((n, self.qvel_t.shape[1]), device=self.device)
        vel_cmd = torch.zeros((n, 3), device=self.device)
        piv = torch.zeros(n, device=self.device, dtype=torch.bool)

        idle_q0 = self.ml_q[self.clip_offsets[self.idle_clip_id]]

        # Mode 0: Idle / Bolt-Upright Standing at Table B
        m0 = m_new == 0
        if m0.any():
            k = int(m0.sum())
            ryaw = tb_yaw[m0] + (torch.rand(k, device=self.device) - 0.5) * 0.30
            qpos[m0, 0:2] = stand_b_xy[m0] + (torch.rand((k, 2), device=self.device) - 0.5) * 0.16
            qpos[m0, 2] = 0.785
            qpos[m0, 3:7] = yaw_to_quat_torch(ryaw)
            qpos[m0, 7:30] = idle_q0.unsqueeze(0)
            qpos[m0, 30:32] = goal_b_xy[m0] + (torch.rand((k, 2), device=self.device) - 0.5) * 0.12
            qpos[m0, 32] = BOX_REST_Z + 0.002
            qpos[m0, 33:37] = yaw_to_quat_torch(tb_yaw[m0])
            qvel[m0, 0:2] = (torch.rand((k, 2), device=self.device) - 0.5) * 0.24

        # Mode 1: Empty-Hand Approach toward Table A (55% near standoff -> triggers real Mode 1 -> Mode 2 transition!)
        m1 = m_new == 1
        if m1.any():
            k = int(m1.sum())
            near_a = torch.rand(k, device=self.device) < 0.55
            dist_start = torch.where(near_a, 0.08 + 0.42 * torch.rand(k, device=self.device), 0.45 + 1.05 * torch.rand(k, device=self.device))
            lat_start = torch.where(near_a, (torch.rand(k, device=self.device) - 0.5) * 0.14, (torch.rand(k, device=self.device) - 0.5) * 0.40)
            ryaw = torch.where(near_a, (torch.rand(k, device=self.device) - 0.5) * 0.18, (torch.rand(k, device=self.device) - 0.5) * 0.35)
            qpos[m1, 0] = stand_a_xy[m1, 0] - dist_start
            qpos[m1, 1] = stand_a_xy[m1, 1] + lat_start
            qpos[m1, 2] = 0.785
            qpos[m1, 3:7] = yaw_to_quat_torch(ryaw)
            qpos[m1, 7:20] = self.default_legs.unsqueeze(0)
            qpos[m1, 20:30] = self.arm_modes_5x10[1].unsqueeze(0)
            qpos[m1, 30:32] = box_a_xy[m1]
            qpos[m1, 32] = BOX_REST_Z + 0.002
            qpos[m1, 33:37] = yaw_to_quat_torch(ta_yaw[m1])
            vel_cmd[m1, 0] = torch.where(near_a, torch.clamp(0.55 * dist_start, 0.02, 0.18), 0.24 + 0.28 * torch.rand(k, device=self.device))
            vel_cmd[m1, 1] = torch.where(near_a, torch.clamp(-1.25 * lat_start, -0.18, 0.18), (torch.rand(k, device=self.device) - 0.5) * 0.32)
            vel_cmd[m1, 2] = torch.where(near_a, torch.clamp(-2.20 * ryaw, -1.2, 1.2), (torch.rand(k, device=self.device) - 0.5) * 3.0)

        # Mode 2: Physical Pick & Lift at Table A (65% start from wide-open arm_modes[1] + blended Mode 1->2 c_action!)
        m2 = m_new == 2
        m2_from_m1 = torch.zeros(n, device=self.device, dtype=torch.bool)
        if m2.any():
            k = int(m2.sum())
            from_m1 = torch.rand(k, device=self.device) < 0.65
            m2_from_m1[m2] = from_m1
            ryaw = (torch.rand(k, device=self.device) - 0.5) * 0.26
            qpos[m2, 0] = stand_a_xy[m2, 0] - 0.07 + 0.11 * torch.rand(k, device=self.device)
            qpos[m2, 1] = stand_a_xy[m2, 1] + (torch.rand(k, device=self.device) - 0.5) * 0.13
            qpos[m2, 2] = 0.785
            qpos[m2, 3:7] = yaw_to_quat_torch(ryaw)
            qpos[m2, 7:20] = self.default_legs.unsqueeze(0)
            qpos[m2, 20:30] = torch.where(from_m1.unsqueeze(-1), self.arm_modes_5x10[1].unsqueeze(0), self.arm_approach.unsqueeze(0))
            qpos[m2, 30:32] = box_a_xy[m2]
            qpos[m2, 32] = BOX_REST_Z + 0.002
            qpos[m2, 33:37] = yaw_to_quat_torch(ta_yaw[m2])

        # Mode 3: Loaded 0.65 kg Carry + Symmetric Bidirectional Turning
        m3 = m_new == 3
        if m3.any():
            k = int(m3.sum())
            at_a = torch.rand(k, device=self.device) < 0.35
            piv[m3] = at_a
            ryaw = torch.where(
                at_a,
                (torch.rand(k, device=self.device) - 0.5) * 0.35,
                tb_yaw[m3] + (torch.rand(k, device=self.device) - 0.5) * 1.4,
            )
            rx = torch.where(at_a, stand_a_xy[m3, 0] - 0.04, stand_a_xy[m3, 0] + torch.cos(tb_yaw[m3]) * (0.55 + 0.75 * torch.rand(k, device=self.device)))
            ry = torch.where(at_a, stand_a_xy[m3, 1] + (torch.rand(k, device=self.device) - 0.5) * 0.12, stand_a_xy[m3, 1] + torch.sin(tb_yaw[m3]) * (0.55 + 0.75 * torch.rand(k, device=self.device)))
            qpos[m3, 0] = rx; qpos[m3, 1] = ry; qpos[m3, 2] = 0.785
            qpos[m3, 3:7] = yaw_to_quat_torch(ryaw)
            qpos[m3, 7:20] = self.default_legs.unsqueeze(0)
            qpos[m3, 20:30] = self.arm_cradle.unsqueeze(0)
            qpos[m3, 30] = rx + 0.34 * torch.cos(ryaw)
            qpos[m3, 31] = ry + 0.34 * torch.sin(ryaw)
            qpos[m3, 32] = 0.960
            qpos[m3, 33:37] = yaw_to_quat_torch(ryaw)
            vel_cmd[m3, 0] = torch.where(at_a, torch.full((k,), 0.22, device=self.device), 0.24 + 0.24 * torch.rand(k, device=self.device))
            vel_cmd[m3, 1] = (torch.rand(k, device=self.device) - 0.5) * 0.20
            vel_cmd[m3, 2] = (torch.rand(k, device=self.device) - 0.5) * 5.0

        # Mode 4: Precision Place & Release -> Mode 0 -> Mode 5 (in-scene expressive chaining!)
        m4 = m_new == 4
        if m4.any():
            k = int(m4.sum())
            ryaw = tb_yaw[m4] + (torch.rand(k, device=self.device) - 0.5) * 0.32
            rx = stand_b_xy[m4, 0] + (torch.rand(k, device=self.device) - 0.5) * 0.14
            ry = stand_b_xy[m4, 1] + (torch.rand(k, device=self.device) - 0.5) * 0.14
            qpos[m4, 0] = rx; qpos[m4, 1] = ry; qpos[m4, 2] = 0.785
            qpos[m4, 3:7] = yaw_to_quat_torch(ryaw)
            qpos[m4, 7:20] = self.default_legs.unsqueeze(0)
            qpos[m4, 20:30] = self.arm_cradle.unsqueeze(0)
            qpos[m4, 30] = rx + 0.34 * torch.cos(ryaw)
            qpos[m4, 31] = ry + 0.34 * torch.sin(ryaw)
            qpos[m4, 32] = 0.945
            qpos[m4, 33:37] = yaw_to_quat_torch(ryaw)

        # Mode 5: General Whole-Body Motion Mimic across ALL 26 Universal Motion Library v2 clips!
        m5 = m_new == 5
        if m5.any():
            k = int(m5.sum())
            # 75% open floor (tables parked far away), 25% in-room right next to Table B (in-place skills!)
            near_tbl = torch.rand(k, device=self.device) < 0.25
            in_room[m5] = near_tbl

            c_open = torch.multinomial(self.clip_sample_probs, k, replacement=True)
            c_near = self.inplace_clip_ids[torch.randint(0, len(self.inplace_clip_ids), (k,), device=self.device)]
            c_m5 = torch.where(near_tbl, c_near, c_open)
            L_m5 = self.clip_lengths[c_m5]
            # 25% start from frame 0 (clean neutral start), 75% random RSI frame!
            f_rsi = (torch.rand(k, device=self.device) * (L_m5.float() - 12.0).clamp(min=1.0)).long()
            f_m5 = torch.where(torch.rand(k, device=self.device) < 0.25, torch.zeros_like(f_rsi), f_rsi)
            g_m5 = self.clip_offsets[c_m5] + f_m5

            cid[m5] = c_m5
            fid[m5] = f_m5

            # Move tables far away for open-floor worlds so running/jogging/bigsteps never hit tables!
            far_mask = ~near_tbl
            if far_mask.any():
                ta_pos_m5 = ta_pos[m5].clone()
                tb_pos_m5 = tb_pos[m5].clone()
                ta_pos_m5[far_mask, 0:2] = torch.tensor([12.0, 12.0], device=self.device)
                tb_pos_m5[far_mask, 0:2] = torch.tensor([12.0, -12.0], device=self.device)
                ta_pos[m5] = ta_pos_m5
                tb_pos[m5] = tb_pos_m5

            ryaw = torch.where(near_tbl, tb_yaw[m5], (torch.rand(k, device=self.device) - 0.5) * 6.283)
            rx = torch.where(near_tbl, stand_b_xy[m5, 0], torch.zeros(k, device=self.device))
            ry = torch.where(near_tbl, stand_b_xy[m5, 1], torch.zeros(k, device=self.device))
            qpos[m5, 0] = rx
            qpos[m5, 1] = ry
            qpos[m5, 2] = self.ml_rpos[g_m5, 2].clamp(min=0.45, max=0.88)
            qpos[m5, 3:7] = yaw_to_quat_torch(ryaw)
            qpos[m5, 7:30] = self.ml_q[g_m5]
            # Initialize root velocity & joint velocity from reference motion (transformed to world yaw!)
            lv_loc = self.ml_lv[g_m5]
            c_y, s_y = torch.cos(ryaw), torch.sin(ryaw)
            qvel[m5, 0] = c_y * lv_loc[:, 0] - s_y * lv_loc[:, 1]
            qvel[m5, 1] = s_y * lv_loc[:, 0] + c_y * lv_loc[:, 1]
            qvel[m5, 2] = lv_loc[:, 2]
            qvel[m5, 3:6] = self.ml_av[g_m5]
            qvel[m5, 6:29] = self.ml_dq[g_m5] * 0.5
            # Park box neatly on Table B (near) or far away (open)
            qpos[m5, 30:32] = torch.where(near_tbl.unsqueeze(-1), goal_b_xy[m5], torch.tensor([12.0, 12.0], device=self.device).expand(k, -1))
            qpos[m5, 32] = BOX_REST_Z + 0.002
            qpos[m5, 33:37] = yaw_to_quat_torch(tb_yaw[m5])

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

        self.clip_id[env_ids] = cid
        self.frame_id[env_ids] = fid
        self.prev_clip_id[env_ids] = cid
        self.prev_frame_id[env_ids] = fid
        self.blend_step[env_ids] = BLEND_FRAMES_V5
        self.next_switch_step[env_ids] = torch.randint(120, 220, (n,), device=self.device)
        self.mimic_in_room[env_ids] = in_room

        self.qpos_t[env_ids] = qpos
        self.qvel_t[env_ids] = qvel
        self.ctrl_t[env_ids] = qpos[:, 7:30]
        self.vel_cmd[env_ids] = vel_cmd
        self.pivot_mode[env_ids] = piv
        self.prev_action[env_ids] = 0.0
        self.t_carry_filt[env_ids] = 0.0
        self.t_w7_filt[env_ids] = 0.0
        self.t_manip_filt[env_ids] = 0.0

        c_oh = torch.zeros((n, OMNI_NUM_MODES), device=self.device)
        c_oh.scatter_(1, m_new.unsqueeze(1), 1.0)
        # For Mode 2 envs starting from Mode 1 approach, initialize c_action right on the Mode 1 -> Mode 2 blend!
        if m2_from_m1.any():
            c_oh[m2_from_m1, :] = 0.0
            c_oh[m2_from_m1, 1] = 0.85
            c_oh[m2_from_m1, 2] = 0.15
        self.c_action[env_ids] = c_oh

        mjw.forward(self.mjw_model, self.mjw_data)
        self._sample_sync_motion_lib()
        self._compute_obs()

    @torch.no_grad()
    def compute_teacher_q_target(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Clean Dual-Teacher Supervision [N, 23]:
          - Modes 0..4 (HOI): Direct verified 8/10 Week 8 v4 NSM-HOI ONNX Teacher (exact action space!)
          - Mode 5 (26 Universal Clips): Direct verified 13/13 Week 7 v2 Universal Tracker Teacher!
        """
        N = self.num_envs
        pq = self.qpos_t[:, 3:7]
        ang_v_local = self.qvel_t[:, 3:6]
        ang_v_rot = quat_rotate_inv_torch(pq, ang_v_local)
        grav = quat_rotate_inv_torch(pq, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(N, -1))
        dp = self.qpos_t[:, 7:30]
        dv = self.qvel_t[:, 6:29]

        # --- Teacher A (Modes 0..4): Exact 164D obs for verified Week 8 v4 NSM-HOI Teacher! ---
        # obs_buf[0:203] already holds all 164D HOI features; just replace [0:3] with ang_v_rot & drop c_action[5] & mimic[165:203]!
        c5_norm = self.c_action[:, :5]
        c5_sum = c5_norm.sum(dim=-1, keepdim=True)
        c5_eff = torch.where(
            c5_sum > 1e-4,
            c5_norm / c5_sum.clamp(min=1e-4),
            torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=self.device).unsqueeze(0),
        )
        obs164_v4 = torch.cat([
            ang_v_rot * 0.25,          # [0:3] exact verified NSM v4 IMU frame
            self.obs_buf[:, 3:80],     # [3:80] grav, dp-q_base, dv, prev_act, clock, vel_obs
            c5_eff,                    # [80:85] 5-mode c_action
            self.obs_buf[:, 86:165],   # [85:164] bi_dir_goal, box/palm features, 48 voxels
        ], dim=-1)
        act_hoi_v4, _ = self.nsm_v4_teacher(obs164_v4)
        act_hoi_v4 = torch.clamp(act_hoi_v4, -6.0, 6.0)
        q_hoi = torch.clamp(self.q_base + act_hoi_v4 * self.action_scale.unsqueeze(0), self.ctrl_lo, self.ctrl_hi)

        # --- Teacher B (Mode 5): Exact 113D obs for verified 13/13 Week 7 v2 Universal Tracker Teacher! ---
        obs_w7 = torch.cat([
            ang_v_local * 0.25,
            grav,
            self.ref_lv0 * 2.0,
            self.ref_av0 * 0.25,
            ((self.ref_pz0 - 0.78) * 3.0).unsqueeze(-1),
            dp - self.ref_q0,
            dv * 0.05,
            self.t_w7_filt,
            self.ref_q5 - dp,
            self.ref_ct0,
            self.ref_lv10 * 2.0,
            self.ref_av10_z * 0.25,
            self.ref_pg0,
        ], dim=-1)
        w7_raw = torch.clamp(self.w7_teacher(obs_w7), -3.5, 3.5)
        w7_filt_new = W7_EMA_ALPHA * w7_raw + (1.0 - W7_EMA_ALPHA) * self.t_w7_filt
        q_w7 = torch.clamp(self.ref_q0 + w7_filt_new * self.w7_scale_23, self.ctrl_lo, self.ctrl_hi)
        self.t_w7_filt = w7_filt_new
        act_mimic = (q_w7 - self.q_base) / self.action_scale.unsqueeze(0)

        is_m5 = (self.mode == 5).unsqueeze(-1)
        q_teacher = torch.where(is_m5, q_w7, q_hoi)
        act_target = torch.where(is_m5, act_mimic, act_hoi_v4)
        return q_teacher, act_target

    def _compute_obs(self) -> None:
        N = self.num_envs
        pelvis_pos = self.qpos_t[:, 0:3]
        pq = self.qpos_t[:, 3:7]
        yaw = quat_to_yaw_torch(pq)
        ang_v_local = self.qvel_t[:, 3:6]  # MuJoCo freejoint qvel[3:6] is ALREADY body-local!
        ang_v_rot = quat_rotate_inv_torch(pq, ang_v_local)
        grav = quat_rotate_inv_torch(pq, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(N, -1))
        dp = self.qpos_t[:, 7:30]
        dv = self.qvel_t[:, 6:29]

        spd = torch.clamp(torch.hypot(self.vel_cmd[:, 0], self.vel_cmd[:, 1]), min=0.24)
        gait_leg_q13, _ = self._query_gait_bank_torch(spd, self.gait_phase)
        self.q_base = compute_omni_base_pose_torch(
            self.c_action, gait_leg_q13, self.default_legs, self.arm_modes_5x10, self.ref_q0
        )

        # Bi-Directional Goal-Space Features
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
            torch.sin(dyaw_g), torch.cos(dyaw_g), lam_goal,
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

        vox_occ = compute_volumetric_occupancy_torch(
            pelvis_pos[:, 0:2], yaw,
            self.table_a_pos, self.table_a_yaw,
            self.table_b_pos, self.table_b_yaw,
            self.voxel_offsets,
        )

        vx_obs = torch.where((self.mode == 3) & self.pivot_mode, torch.full_like(self.vel_cmd[:, 0], 0.05), self.vel_cmd[:, 0])
        vel_obs = torch.stack([vx_obs * 2.0, self.vel_cmd[:, 1] * 2.0, self.vel_cmd[:, 2] * 0.25], dim=-1)

        # General Mimic Future Reference Window (38D, smoothly gated by c_action[:, 5]!)
        w_m = self.c_action[:, 5:6]
        mimic_feat = torch.cat([
            self.ref_lv0 * 2.0,
            self.ref_av0 * 0.25,
            ((self.ref_pz0 - 0.78) * 3.0).unsqueeze(-1),
            self.ref_q5 - dp,
            self.ref_ct0,
            self.ref_lv10 * 2.0,
            self.ref_av10_z * 0.25,
            self.ref_pg0,
        ], dim=-1) * w_m

        self.obs_buf = torch.clamp(torch.cat([
            ang_v_local * 0.25,                                                                                  # [0:3]
            grav,                                                                                                # [3:6]
            dp - self.q_base,                                                                                    # [6:29]
            dv * 0.05,                                                                                           # [29:52]
            self.prev_action,                                                                                    # [52:75]
            torch.stack([torch.sin(2.0 * math.pi * self.gait_phase), torch.cos(2.0 * math.pi * self.gait_phase)], dim=-1),  # [75:77]
            vel_obs,                                                                                             # [77:80]
            self.c_action,                                                                                       # [80:86]
            bi_dir_goal,                                                                                         # [86:91]
            torch.clamp(b_rel_l, -3.0, 3.0),                                                                     # [91:94]
            torch.clamp(b_vel_l, -3.0, 3.0),                                                                     # [94:97]
            box_rot6d,                                                                                           # [97:103]
            l_err,                                                                                               # [103:106]
            r_err,                                                                                               # [106:109]
            bt_pos,                                                                                              # [109:112]
            b2g_l,                                                                                               # [112:115]
            torch.stack([lifted_h, both_near], dim=-1),                                                          # [115:117]
            vox_occ,                                                                                             # [117:165]
            mimic_feat,                                                                                          # [165:203]
            ang_v_rot * 0.25,                                                                                    # [203:206]
        ], dim=-1), -10.0, 10.0)

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        act_c = torch.clamp(actions, -6.0, 6.0)
        filt = OMNI_ACTION_EMA_ALPHA * act_c + (1.0 - OMNI_ACTION_EMA_ALPHA) * self.prev_action
        q_tgt = torch.clamp(self.q_base + filt * self.action_scale.unsqueeze(0), self.ctrl_lo, self.ctrl_hi)
        self.prev_action = filt
        self.ctrl_t[:] = q_tgt

        # Random ±35 N pushes during Carry (Mode 3) and ±25 N pushes during Mimic/Idle!
        self.xfrc_t[:] = 0.0
        trig_push = ((self.mode == 3) | (self.mode == 5) | (self.mode == 0)) & (self.push_timer == 0) & (torch.rand(self.num_envs, device=self.device) < 0.007)
        if trig_push.any():
            k = int(trig_push.sum())
            mag = torch.where(self.mode[trig_push] == 3, torch.full((k,), 35.0, device=self.device), torch.full((k,), 22.0, device=self.device))
            ang = torch.rand(k, device=self.device) * (2.0 * math.pi)
            pf = torch.zeros((k, 3), device=self.device)
            pf[:, 0] = mag * torch.cos(ang); pf[:, 1] = mag * torch.sin(ang)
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
        self.frame_id += 1
        self.prev_frame_id += 1
        self.blend_step = torch.clamp(self.blend_step + 1, max=BLEND_FRAMES_V5)

        # Advance gait clock on walking/carrying modes (1 & 3)
        spd = torch.clamp(torch.hypot(self.vel_cmd[:, 0], self.vel_cmd[:, 1]), min=0.24)
        _, period = self._query_gait_bank_torch(spd, self.gait_phase)
        moving = (self.mode == 1) | (self.mode == 3)
        self.gait_phase = torch.where(moving, (self.gait_phase + self.dt / period) % 1.0, self.gait_phase)

        # --- Intra-Episode Transitions (HOI chain + Mode 5 Live Clip Switching + Cross-Domain HOI <-> Mimic!) ---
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

        # (0) Mode 1 (EmptyWalk) -> Mode 2 (PickLift) right at Table A standoff (exact match with Mac Stage 0 -> 1!)
        diff_a = self.stand_a_xy - pelvis_pos[:, 0:2]
        dyaw_a = wrap_angle_torch(self.table_a_yaw - yaw)
        m1_near = (self.mode == 1) & (diff_a[:, 0] > -0.06) & (diff_a[:, 0] < 0.09) & (torch.abs(diff_a[:, 1]) < 0.085) & (torch.abs(dyaw_a) < 0.19) & (self.mode_steps >= 12)
        if m1_near.any():
            self.mode[m1_near] = 2
            self.mode_steps[m1_near] = 0
            self.vel_cmd[m1_near] = 0.0
            self.lift_hold_steps[m1_near] = 0
        # Keep Mode 1 near-table velocity aligned toward stand_a_xy so it converges into Mode 2!
        m1_close = (self.mode == 1) & (torch.linalg.norm(diff_a, dim=-1) < 0.55)
        if m1_close.any():
            self.vel_cmd[m1_close, 0] = torch.clamp(0.55 * diff_a[m1_close, 0], -0.02, 0.18)
            self.vel_cmd[m1_close, 1] = torch.clamp(1.25 * diff_a[m1_close, 1], -0.18, 0.18)
            self.vel_cmd[m1_close, 2] = torch.clamp(2.20 * dyaw_a[m1_close], -1.4, 1.4)

        # (a) Mode 2 (Pick) -> Mode 3 (Carry)
        pick_ok = (self.mode == 2) & (box_pos[:, 2] >= BOX_REST_Z + 0.092) & (b_mid_dist < 0.21) & (R_box[:, 2, 2] > 0.78)
        self.lift_hold_steps = torch.where(pick_ok, self.lift_hold_steps + 1, torch.zeros_like(self.lift_hold_steps))
        to_carry = (self.mode == 2) & (self.lift_hold_steps >= 4)
        if to_carry.any():
            self.mode[to_carry] = 3
            self.mode_steps[to_carry] = 0
            self.pivot_mode[to_carry] = True
            self.vel_cmd[to_carry, 0] = 0.22; self.vel_cmd[to_carry, 1] = 0.0
            self.vel_cmd[to_carry, 2] = torch.where(self.table_b_yaw[to_carry] >= 0, 2.2, -2.2)

        end_piv = (self.mode == 3) & self.pivot_mode & (self.mode_steps >= 55)
        if end_piv.any():
            k = int(end_piv.sum())
            self.pivot_mode[end_piv] = False
            self.vel_cmd[end_piv, 0] = 0.30 + 0.16 * torch.rand(k, device=self.device)
            self.vel_cmd[end_piv, 2] = (torch.rand(k, device=self.device) - 0.5) * 3.0

        # (b) Mode 4 (Place) -> Mode 0 (Idle) -> 40% chain into Mode 5 Expressive Skill right next to Table B!
        xy_err_b = torch.linalg.norm(box_pos[:, 0:2] - self.goal_b_pos[:, 0:2], dim=-1)
        box_flat = torch.max(torch.abs(R_box[:, 2, :]), dim=-1).values > 0.88
        touchdown = (self.mode == 4) & (box_pos[:, 2] >= BOX_REST_Z - 0.025) & (box_pos[:, 2] <= BOX_REST_Z + 0.062) & (xy_err_b < 0.25) & (self.mode_steps >= 12) & (torch.linalg.norm(box_vel, dim=-1) < 0.24)
        self.s3_released = self.s3_released | touchdown
        self.s3_rel_steps = torch.where((self.mode == 4) & self.s3_released, self.s3_rel_steps + 1, self.s3_rel_steps)
        place_done = (self.mode == 4) & self.s3_released & box_flat & (torch.linalg.norm(box_vel, dim=-1) < 0.14) & (hand_span >= 0.36)
        self.place_hold_steps = torch.where(place_done, self.place_hold_steps + 1, torch.zeros_like(self.place_hold_steps))
        to_idle = (self.mode == 4) & (self.place_hold_steps >= 10)
        if to_idle.any():
            self.mode[to_idle] = 0
            self.mode_steps[to_idle] = 0
            self.vel_cmd[to_idle] = 0.0

        # (c) Mode 0 (Idle) -> Mode 5 (In-scene Wave/Squat/Boxing/Taiji!) after 75 steps (trains seamless Post-HOI -> Skill!)
        idle_to_skill = (self.mode == 0) & (self.mode_steps == 75) & (torch.rand(self.num_envs, device=self.device) < 0.45)
        if idle_to_skill.any():
            k = int(idle_to_skill.sum())
            new_c = self.inplace_clip_ids[torch.randint(0, len(self.inplace_clip_ids), (k,), device=self.device)]
            self.prev_clip_id[idle_to_skill] = self.clip_id[idle_to_skill]
            self.prev_frame_id[idle_to_skill] = self.frame_id[idle_to_skill]
            self.clip_id[idle_to_skill] = new_c
            self.frame_id[idle_to_skill] = 0
            self.blend_step[idle_to_skill] = 0
            self.mode[idle_to_skill] = 5
            self.mode_steps[idle_to_skill] = 0
            self.mimic_in_room[idle_to_skill] = True

        # (d) Mode 5 Live Intra-Episode Cross-Skill Switching (every 75..140 steps with 0.50 s sync cosine blend!)
        m5_switch = (self.mode == 5) & (self.mode_steps >= self.next_switch_step)
        if m5_switch.any():
            k = int(m5_switch.sum())
            near = self.mimic_in_room[m5_switch]
            c_open = torch.multinomial(self.clip_sample_probs, k, replacement=True)
            c_near = self.inplace_clip_ids[torch.randint(0, len(self.inplace_clip_ids), (k,), device=self.device)]
            new_c = torch.where(near, c_near, c_open)
            self.prev_clip_id[m5_switch] = self.clip_id[m5_switch]
            self.prev_frame_id[m5_switch] = self.frame_id[m5_switch]
            self.clip_id[m5_switch] = new_c
            self.frame_id[m5_switch] = 0
            self.blend_step[m5_switch] = 0
            self.mode_steps[m5_switch] = 0
            self.next_switch_step[m5_switch] = torch.randint(75, 140, (k,), device=self.device)

        # Smooth continuous 6-mode c_action EMA
        target_oh = torch.zeros((self.num_envs, OMNI_NUM_MODES), device=self.device)
        target_oh.scatter_(1, self.mode.unsqueeze(1), 1.0)
        self.c_action = 0.30 * target_oh + 0.70 * self.c_action

        # Terminations & telemetry
        grav = quat_rotate_inv_torch(pq, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, -1))
        # Squat dips to 0.45 m, so allow pz >= 0.38 m in Mode 5 and >= 0.48 m in HOI modes!
        min_pz = torch.where(self.mode == 5, torch.full_like(pelvis_pos[:, 2], 0.36), torch.full_like(pelvis_pos[:, 2], 0.48))
        fell = (pelvis_pos[:, 2] < min_pz) | (grav[:, 2] > -0.35)
        box_dropped = ((self.mode == 2) | (self.mode == 3) | (self.mode == 4)) & (box_pos[:, 2] < 0.42)
        timeout = self.episode_length_buf >= self.max_episode_length
        dones = fell | box_dropped | timeout

        pitch_deg = torch.rad2deg(torso_pitch_torch(self.xquat_t[:, self.torso_bid, :]))
        m3 = self.mode == 3
        m0 = self.mode == 0
        m5 = self.mode == 5
        m5_q_rmse = float(torch.rad2deg(torch.sqrt(torch.mean((self.qpos_t[m5, 7:30] - self.ref_q0[m5]) ** 2))).item()) if m5.any() else 0.0

        metrics = {
            "fall_rate": float(fell.float().mean().item()),
            "box_drop_rate": float(box_dropped.float().mean().item()),
            "carry_pitch_rms_deg": float(torch.sqrt(torch.mean(pitch_deg[m3] ** 2)).item()) if m3.any() else 0.0,
            "idle_pitch_rms_deg": float(torch.sqrt(torch.mean(pitch_deg[m0] ** 2)).item()) if m0.any() else 0.0,
            "mimic_q_rmse_deg": m5_q_rmse,
        }

        if dones.any():
            self.reset_idx(torch.nonzero(dones, as_tuple=False).squeeze(-1))
        else:
            self._sample_sync_motion_lib()
            self._compute_obs()
        return self.obs_buf.clone(), metrics
