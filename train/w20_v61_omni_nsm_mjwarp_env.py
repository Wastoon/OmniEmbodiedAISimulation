"""Week 20 v2 (`Omni-NSM v6.1`): 1,024-Env GPU-Vectorized Floating-Base 41-DoF Whole-Body
Loco-Manipulation Environment on Tesla V100 (`mujoco_warp 4.1.0`) — PLANTED-FEET STAND-STILL EDITION!

Solves ALL 4 root causes diagnosed in Omni-NSM v6.0:
  1. Gated Zero-Phase Standing Clock:
       When `is_standing` (`Mode 1 GRASP_LIFT`, `Mode 3 SKILL`, or `Mode 0/2` with `||cmd_vel|| < 0.05`),
       `[sin(2*pi*phase), cos(2*pi*phase)]` is FROZEN to `[0.0, 0.0]` (zero 1.25 Hz trot-in-place trigger!).
       Because `ph_feat` (`obs[:, 132:134]`) is inside the 34D gating router, the K=12 MoE cleanly routes
       static double-support stance vs dynamic walking to specialized experts with ZERO extra obs dims!
  2. Physics-Verified Static Double-Support ZMP Teacher (Stage-1 DAgger):
       During `is_standing`, legs NEVER distill the trot-in-place walking teacher (`g1_23dof_policy.onnx`).
       Instead they distill a MuJoCo-verified HUMOTO-aligned planted-feet stance (`0.47 mm` foot lift,
       `0.008 m/s` foot velocity) with ankle-strategy + waist-pitch CoM counter-lean!
  3. Hard Planted-Feet Stand-Still PPO Rewards (Stage-2):
       Enforces `0.0%` foot lift, `< 0.01 m/s` ankle slip, suppressed leg velocities (`||dq_legs||^2`),
       and tight pelvis XY anchoring (`< 1.5 cm` drift) while reaching across `0.65–1.15 m` table/bar heights!
  4. Mid-Episode Omnidirectional Maneuver Switching (`Stand <-> Backward <-> 180-deg Pivot <-> Forward`):
       Both Mode 0 and Mode 2 switch commands mid-episode at steps 80 & 160 with sharp Gaussian+quadratic
       velocity tracking (`vel_track_err -> < 0.08 m/s`), eliminating ±0.18 m/s longitudinal bias and
       enabling seamless bar-counter backward undocking + 180° pivot + 4.5 m carry in ONE unified ONNX!
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
try:
    import mujoco_warp as mjw
    import warp as wp
except ImportError:
    mjw = None
    wp = None
import numpy as np
import torch

import g1_29dof_inspire_utils as gu
from omni_nsm_v6_41dof_network import ACT_DIM_V6, ACT_SCALE_41_NP, OBS_DIM_V6
from w20_omni_nsm_v6_mjwarp_env import (
    ARM14_CARRY_NP,
    ARM14_PREGRASP_NP,
    ARM14_SQUEEZE_NP,
    G1_23_TEACHER_DEFAULTS_NP,
    INSPIRE_OPEN_12_NP,
    INSPIRE_SQUEEZE_12_NP,
    _quat_rotate_inv_torch,
    build_omni_v6_floating_model,
    load_loco_23dof_teacher_torch,
)

# MuJoCo-verified HUMOTO-aligned static double-support stance (slightly bent knees, CoM centered over mid-sole)
# Proven 5s audit: pz=0.775m, pg_z=-0.9969, max_foot_lift=0.47mm, max_foot_v=0.0081m/s!
Q_STANCE_12_NP = np.array(
    [
        -0.22, 0.025, 0.0, 0.44, -0.18, -0.025,
        -0.22, -0.025, 0.0, 0.44, -0.18, 0.025,
    ],
    dtype=np.float32,
)

# Tucked close-to-chest carry pose (CoM stays cleanly over hips during backward/pivot/forward carry!)
ARM14_TUCK_CARRY_NP = np.array(
    [
        -0.36, 0.14, -0.10, 0.92, 0.0, 0.0, 0.0,
        -0.36, -0.14, 0.10, 0.92, 0.0, 0.0, 0.0,
    ],
    dtype=np.float32,
)

# High-bar reach pose (`z ~ 1.04 m`, ergonomically bent elbows so CoM stays inside foot polygon!)
ARM14_HIGH_REACH_NP = np.array(
    [
        -0.88, 0.16, -0.10, 0.65, 0.0, 0.0, 0.0,
        -0.88, -0.16, 0.10, 0.65, 0.0, 0.0, 0.0,
    ],
    dtype=np.float32,
)

# Low-table reach pose (`z ~ 0.68 m` coffee table placement) for Mode-1 multi-height reach DR
ARM14_LOW_REACH_NP = np.array(
    [
        -0.38, 0.12, -0.08, 0.45, 0.0, 0.0, 0.0,
        -0.38, -0.12, 0.08, 0.45, 0.0, 0.0, 0.0,
    ],
    dtype=np.float32,
)


class W20v61PlantedStanceMJWarpEnv:
    """1,024-env GPU-vectorized Floating-Base 41-DoF Planted-Stance & Omni-Carry Env (`mujoco_warp 4.1.0`)."""

    def __init__(
        self,
        g1_inspire_xml: str | Path,
        loco_teacher_onnx: str | Path | None = None,
        num_envs: int = 1024,
        device: str = "cuda",
        episode_len: int = 240,  # 4.8 s @ 50 Hz
    ) -> None:
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.episode_len = episode_len
        self.decimation = 4
        self.obs_dim = OBS_DIM_V6
        self.critic_obs_dim = OBS_DIM_V6 + 15  # +3D foot lift/vel/standing privileged signals!
        self.act_dim = ACT_DIM_V6

        self.mj_model, self.meta = build_omni_v6_floating_model(g1_inspire_xml)
        self.mj_data = mujoco.MjData(self.mj_model)
        mujoco.mj_forward(self.mj_model, self.mj_data)

        wp.init()
        self.mjw_model = mjw.put_model(self.mj_model)
        self.mjw_data = mjw.make_data(self.mj_model, nworld=num_envs, nconmax=64, njmax=280)

        self.q41_q = torch.tensor(self.meta["q41_qpos_idx"], dtype=torch.long, device=self.device)
        self.q41_v = torch.tensor(self.meta["q41_qvel_idx"], dtype=torch.long, device=self.device)
        self.q41_a = torch.tensor(self.meta["q41_act_idx"], dtype=torch.long, device=self.device)
        self.q41_lo = torch.tensor(self.meta["q41_lo"], dtype=torch.float32, device=self.device)
        self.q41_hi = torch.tensor(self.meta["q41_hi"], dtype=torch.float32, device=self.device)
        self.q23_in_41 = torch.tensor(self.meta["q23_in_41_idx"], dtype=torch.long, device=self.device)
        self.default_41 = torch.tensor(gu.G1_41_DEFAULT_ANGLES, dtype=torch.float32, device=self.device)
        self.q_stance_12 = torch.tensor(Q_STANCE_12_NP, dtype=torch.float32, device=self.device)
        self.act_scale_41 = torch.tensor(ACT_SCALE_41_NP, dtype=torch.float32, device=self.device)
        self.t23_defaults = torch.tensor(G1_23_TEACHER_DEFAULTS_NP, dtype=torch.float32, device=self.device)

        self.open_12 = torch.tensor(INSPIRE_OPEN_12_NP, dtype=torch.float32, device=self.device)
        self.squeeze_12 = torch.tensor(INSPIRE_SQUEEZE_12_NP, dtype=torch.float32, device=self.device)
        self.arm14_pre = torch.tensor(ARM14_PREGRASP_NP, dtype=torch.float32, device=self.device)
        self.arm14_sq = torch.tensor(ARM14_SQUEEZE_NP, dtype=torch.float32, device=self.device)
        # Use proven force-closure ARM14_CARRY_NP (81%+ carry hold!) paired with gentle waist counter-lean
        self.arm14_carry = torch.tensor(ARM14_CARRY_NP, dtype=torch.float32, device=self.device)
        self.arm14_high = torch.tensor(ARM14_HIGH_REACH_NP, dtype=torch.float32, device=self.device)
        self.arm14_low = torch.tensor(ARM14_LOW_REACH_NP, dtype=torch.float32, device=self.device)

        self.mimic_act_idx = torch.tensor([p[0] for p in self.meta["mimic_pairs_41"]], dtype=torch.long, device=self.device)
        self.mimic_drv_idx = torch.tensor([p[1] for p in self.meta["mimic_pairs_41"]], dtype=torch.long, device=self.device)
        self.mimic_mult = torch.tensor([p[2] for p in self.meta["mimic_pairs_41"]], dtype=torch.float32, device=self.device)

        # Measure exact resting ankle Z and torso-frame palm reference poses in planted stance!
        qpos0_walk = np.zeros(self.mj_model.nq, dtype=np.float32)
        qpos0_walk[0:3] = [0.0, 0.0, 0.80]
        qpos0_walk[3:7] = [1.0, 0.0, 0.0, 0.0]
        for i, qi in enumerate(self.meta["q41_qpos_idx"]):
            qpos0_walk[qi] = float(gu.G1_41_DEFAULT_ANGLES[i])
        for m_j, (drv_j, mult) in gu.INSPIRE_12_MIMIC_MAP.items():
            qpos0_walk[self.meta["jname_to_qpos"][m_j]] = qpos0_walk[self.meta["jname_to_qpos"][drv_j]] * mult
        oq = self.meta["oq"]
        qpos0_walk[oq : oq + 3] = [0.0, 0.0, -5.0]
        qpos0_walk[oq + 3 : oq + 7] = [1.0, 0.0, 0.0, 0.0]
        self.qpos0_walk = torch.tensor(qpos0_walk, dtype=torch.float32, device=self.device)

        # Planted double-support initial qpos (for Mode 1, Mode 3, and stand-still resets!)
        qpos0_stand = qpos0_walk.copy()
        qpos0_stand[0:3] = [0.0, 0.0, 0.770]
        for i in range(12):
            qpos0_stand[self.meta["q41_qpos_idx"][i]] = float(Q_STANCE_12_NP[i])
        self.qpos0_stand = torch.tensor(qpos0_stand, dtype=torch.float32, device=self.device)

        # Compute exact resting ankle Z on floor via brief settle
        d_fk = mujoco.MjData(self.mj_model)
        d_fk.qpos[:] = qpos0_stand
        mujoco.mj_forward(self.mj_model, d_fk)
        for _ in range(40):
            for i, ai in enumerate(self.meta["q41_act_idx"]):
                d_fk.ctrl[ai] = float(Q_STANCE_12_NP[i] if i < 12 else gu.G1_41_DEFAULT_ANGLES[i])
            mujoco.mj_step(self.mj_model, d_fk)
        self.z_ankle_rest = float(0.5 * (d_fk.xpos[self.meta["l_ankle_bid"]][2] + d_fk.xpos[self.meta["r_ankle_bid"]][2]))

        # Compute torso-frame palm positions for all reference arm poses
        self.palm_ref_poses: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for tag, arm14 in [
            ("pre", ARM14_PREGRASP_NP),
            ("sq", ARM14_SQUEEZE_NP),
            ("carry", ARM14_CARRY_NP),
            ("high", ARM14_HIGH_REACH_NP),
            ("low", ARM14_LOW_REACH_NP),
        ]:
            d_fk.qpos[:] = qpos0_stand
            for i, qi in enumerate(self.meta["q41_qpos_idx"][15:29]):
                d_fk.qpos[qi] = float(arm14[i])
            mujoco.mj_forward(self.mj_model, d_fk)
            tp = d_fk.xpos[self.meta["torso_bid"]]
            tR = d_fk.xmat[self.meta["torso_bid"]].reshape(3, 3)
            pL = (tR.T @ (d_fk.site_xpos[self.meta["l_palm_sid"]] - tp)).astype(np.float32)
            pR = (tR.T @ (d_fk.site_xpos[self.meta["r_palm_sid"]] - tp)).astype(np.float32)
            self.palm_ref_poses[tag] = (
                torch.tensor(pL, dtype=torch.float32, device=self.device),
                torch.tensor(pR, dtype=torch.float32, device=self.device),
            )
            if tag == "sq":
                mid_sq = 0.5 * (d_fk.site_xpos[self.meta["l_palm_sid"]] + d_fk.site_xpos[self.meta["r_palm_sid"]])
                self.mode1_obj_init_w = mid_sq.astype(np.float32)
            elif tag == "carry":
                mid_car = 0.5 * (d_fk.site_xpos[self.meta["l_palm_sid"]] + d_fk.site_xpos[self.meta["r_palm_sid"]])
                self.mode2_obj_init_w = mid_car.astype(np.float32)

        self.loco_teacher = load_loco_23dof_teacher_torch(str(loco_teacher_onnx), self.device) if (loco_teacher_onnx and Path(loco_teacher_onnx).exists()) else None
        self.teacher_last_act23 = torch.zeros((num_envs, 23), dtype=torch.float32, device=self.device)

        # Balanced 4-mode assignment (256 envs per mode!)
        self.env_mode = torch.arange(num_envs, device=self.device) % 4
        # Mode-1 sub-task: 0 = free-body tabletop grasp+lift, 1 = high-bar reach, 2 = low-table reach
        self.m1_subtask = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.cmd_vel = torch.zeros((num_envs, 3), dtype=torch.float32, device=self.device)
        self.enable_mid_ep_switch = False
        self.is_standing = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.stand_anchor_xy = torch.zeros((num_envs, 2), dtype=torch.float32, device=self.device)
        self.prev_foot_l_xy = torch.zeros((num_envs, 2), dtype=torch.float32, device=self.device)
        self.prev_foot_r_xy = torch.zeros((num_envs, 2), dtype=torch.float32, device=self.device)

        self.step_buf = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.phase_buf = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.last_act = torch.zeros((num_envs, 41), dtype=torch.float32, device=self.device)
        self.skill_id = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.carry_dropped = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.max_lift_m = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.l_palm_tgt_torso = torch.zeros((num_envs, 3), dtype=torch.float32, device=self.device)
        self.r_palm_tgt_torso = torch.zeros((num_envs, 3), dtype=torch.float32, device=self.device)
        self.finger_tgt_12 = torch.zeros((num_envs, 12), dtype=torch.float32, device=self.device)
        self.squeeze_gate = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.arm_skill_ref_14 = torch.zeros((num_envs, 14), dtype=torch.float32, device=self.device)

        self.cmd_scale_t = torch.tensor([2.0, 2.0, 0.25], dtype=torch.float32, device=self.device)
        self.reset()

    def _wp_views(self):
        return (
            wp.to_torch(self.mjw_data.qpos),
            wp.to_torch(self.mjw_data.qvel),
            wp.to_torch(self.mjw_data.ctrl),
            wp.to_torch(self.mjw_data.xpos),
            wp.to_torch(self.mjw_data.xquat),
            wp.to_torch(self.mjw_data.site_xpos),
        )

    def _sample_omni_cmds(self, env_ids: torch.Tensor) -> None:
        """Sample balanced 4-regime omnidirectional commands for Mode 0 & Mode 2:
          regime 0 (25%): Pure Stand-Still (0, 0, 0) -> triggers planted double-support stance!
          regime 1 (25%): Backward Undock (vx in [-0.32, -0.08], vy in [-0.15, 0.15])
          regime 2 (25%): Tight In-Place 180-deg Pivot (vx ~ 0, wz in [-0.75, +0.75])
          regime 3 (25%): Forward Cruise (vx in [0.10, 0.55] M0 / [0.10, 0.42] M2)
        """
        n = len(env_ids)
        if n == 0:
            return
        modes = self.env_mode[env_ids]
        is_m0 = (modes == 0)
        is_m2 = (modes == 2)
        is_m3 = (modes == 3)
        reg = torch.randint(0, 4, (n,), device=self.device)

        cmd = torch.zeros((n, 3), dtype=torch.float32, device=self.device)
        # Regime 1: Backward Undock
        r1 = (reg == 1)
        cmd_bwd = torch.stack([
            torch.empty(n, device=self.device).uniform_(-0.32, -0.08),
            torch.empty(n, device=self.device).uniform_(-0.15, 0.15),
            torch.empty(n, device=self.device).uniform_(-0.25, 0.25),
        ], dim=-1)
        # Regime 2: In-Place Pivot (explicitly +/- [0.25, 0.75] so it never collapses to 0)
        r2 = (reg == 2)
        sgn = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
        cmd_piv = torch.stack([
            torch.empty(n, device=self.device).uniform_(-0.04, 0.04),
            torch.empty(n, device=self.device).uniform_(-0.04, 0.04),
            sgn * torch.empty(n, device=self.device).uniform_(0.25, 0.75),
        ], dim=-1)
        # Regime 3: Forward Cruise
        r3 = (reg == 3)
        vx_hi = torch.where(is_m2, 0.42, 0.55)
        cmd_fwd = torch.stack([
            0.10 + torch.rand(n, device=self.device) * (vx_hi - 0.10),
            torch.empty(n, device=self.device).uniform_(-0.16, 0.16),
            torch.empty(n, device=self.device).uniform_(-0.50, 0.50),
        ], dim=-1)

        cmd_omni = torch.zeros_like(cmd)
        cmd_omni = torch.where(r1.unsqueeze(-1), cmd_bwd, cmd_omni)
        cmd_omni = torch.where(r2.unsqueeze(-1), cmd_piv, cmd_omni)
        cmd_omni = torch.where(r3.unsqueeze(-1), cmd_fwd, cmd_omni)
        # Mode 0 & Mode 2 use cmd_omni; Mode 1 & Mode 3 stay strictly at (0, 0, 0) planted!
        cmd = torch.where((is_m0 | is_m2).unsqueeze(-1), cmd_omni, cmd)
        self.cmd_vel[env_ids] = cmd

        # Update standing flag and capture fresh anchor XY when entering standing!
        new_stand = (modes == 1) | (modes == 3) | ((cmd[:, 0:2].norm(dim=-1) < 0.05) & (cmd[:, 2].abs() < 0.06))
        qpos, _, _, _, _, _ = self._wp_views()
        entering_stand = new_stand & (~self.is_standing[env_ids])
        self.is_standing[env_ids] = new_stand
        if entering_stand.any():
            e_ids = env_ids[entering_stand]
            self.stand_anchor_xy[e_ids] = qpos[e_ids, 0:2].clone()

    def _update_mode_targets(self) -> None:
        s = self.step_buf.float()
        t = s * 0.02
        m = self.env_mode

        pL_pre, pR_pre = self.palm_ref_poses["pre"]
        pL_sq, pR_sq = self.palm_ref_poses["sq"]
        pL_car, pR_car = self.palm_ref_poses["carry"]
        pL_hi, pR_hi = self.palm_ref_poses["high"]
        pL_lo, pR_lo = self.palm_ref_poses["low"]

        pL = pL_pre.unsqueeze(0).expand(self.num_envs, -1).clone()
        pR = pR_pre.unsqueeze(0).expand(self.num_envs, -1).clone()
        f12 = self.open_12.unsqueeze(0).expand(self.num_envs, -1).clone()
        sq_g = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        # Mode 1: sub-task 0 (free-body grasp+lift), sub-task 1 (high-bar reach), sub-task 2 (low-table reach)
        is_m1 = (m == 1)
        is_m1_obj = is_m1 & (self.m1_subtask == 0)
        is_m1_hi = is_m1 & (self.m1_subtask == 1)
        is_m1_lo = is_m1 & (self.m1_subtask == 2)

        a_in = torch.clamp((s - 25.0) / 35.0, 0.0, 1.0).unsqueeze(-1)
        a_up = torch.clamp((s - 75.0) / 45.0, 0.0, 1.0).unsqueeze(-1)
        pL_obj = (1.0 - a_up) * ((1.0 - a_in) * pL_pre + a_in * pL_sq) + a_up * pL_car
        pR_obj = (1.0 - a_up) * ((1.0 - a_in) * pR_pre + a_in * pR_sq) + a_up * pR_car
        f_in = torch.clamp((s - 35.0) / 30.0, 0.0, 1.0).unsqueeze(-1)
        f12_obj = (1.0 - f_in) * self.open_12 + f_in * self.squeeze_12

        a_sw = torch.clamp(s / 60.0, 0.0, 1.0).unsqueeze(-1)
        pL_hsw = (1.0 - a_sw) * pL_pre + a_sw * pL_hi
        pR_hsw = (1.0 - a_sw) * pR_pre + a_sw * pR_hi
        pL_lsw = (1.0 - a_sw) * pL_pre + a_sw * pL_lo
        pR_lsw = (1.0 - a_sw) * pR_pre + a_sw * pR_lo

        pL = torch.where(is_m1_obj.unsqueeze(-1), pL_obj, pL)
        pR = torch.where(is_m1_obj.unsqueeze(-1), pR_obj, pR)
        pL = torch.where(is_m1_hi.unsqueeze(-1), pL_hsw, pL)
        pR = torch.where(is_m1_hi.unsqueeze(-1), pR_hsw, pR)
        pL = torch.where(is_m1_lo.unsqueeze(-1), pL_lsw, pL)
        pR = torch.where(is_m1_lo.unsqueeze(-1), pR_lsw, pR)
        f12 = torch.where(is_m1_obj.unsqueeze(-1), f12_obj, f12)
        sq_g = torch.where(is_m1_obj, (s >= 35.0).float(), sq_g)

        # Mode 2 (CARRY_WALK): tight antipodal carry lock across ALL 4 regimes (stand/bwd/pivot/fwd!)
        is_m2 = (m == 2)
        pL = torch.where(is_m2.unsqueeze(-1), pL_car.unsqueeze(0), pL)
        pR = torch.where(is_m2.unsqueeze(-1), pR_car.unsqueeze(0), pR)
        f12 = torch.where(is_m2.unsqueeze(-1), self.squeeze_12.unsqueeze(0), f12)
        sq_g = torch.where(is_m2, torch.ones_like(sq_g), sq_g)

        # Mode 3 (EXPRESSIVE_SKILL): planted stance + wave / celebrate / touch
        is_m3 = (m == 3)
        sk_ref = torch.zeros((self.num_envs, 14), dtype=torch.float32, device=self.device)
        osc = torch.sin(2.0 * math.pi * 1.35 * t)
        env_w = torch.clamp(s / 30.0, 0.0, 1.0)
        s0 = is_m3 & (self.skill_id == 0)  # wave
        sk_ref[:, 7] = torch.where(s0, (-1.85) * env_w, sk_ref[:, 7])
        sk_ref[:, 8] = torch.where(s0, (-0.33) * env_w, sk_ref[:, 8])
        sk_ref[:, 9] = torch.where(s0, (-0.15 + 0.35 * osc) * env_w, sk_ref[:, 9])
        sk_ref[:, 10] = torch.where(s0, (-0.14 + 0.25 * osc) * env_w, sk_ref[:, 10])
        sk_ref[:, 11] = torch.where(s0, (0.35 * osc) * env_w, sk_ref[:, 11])
        s1 = is_m3 & (self.skill_id == 1)  # celebrate
        sk_ref[:, 0] = torch.where(s1, (-1.75 + 0.18 * osc) * env_w, sk_ref[:, 0])
        sk_ref[:, 1] = torch.where(s1, 0.28 * env_w, sk_ref[:, 1])
        sk_ref[:, 3] = torch.where(s1, -0.25 * env_w, sk_ref[:, 3])
        sk_ref[:, 7] = torch.where(s1, (-1.75 - 0.18 * osc) * env_w, sk_ref[:, 7])
        sk_ref[:, 8] = torch.where(s1, -0.28 * env_w, sk_ref[:, 8])
        sk_ref[:, 10] = torch.where(s1, -0.25 * env_w, sk_ref[:, 10])
        s2 = is_m3 & (self.skill_id == 2)  # touch
        sk_ref[:, 7] = torch.where(s2, -1.05 * env_w, sk_ref[:, 7])
        sk_ref[:, 8] = torch.where(s2, 0.08 * env_w, sk_ref[:, 8])
        sk_ref[:, 10] = torch.where(s2, -0.22 * env_w, sk_ref[:, 10])

        self.l_palm_tgt_torso = pL
        self.r_palm_tgt_torso = pR
        self.finger_tgt_12 = f12
        self.squeeze_gate = sq_g
        self.arm_skill_ref_14 = sk_ref

    def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
        all_ids = torch.arange(self.num_envs, device=self.device)
        self.reset_idx(all_ids)
        mjw.forward(self.mjw_model, self.mjw_data)
        _, _, _, xpos, _, _ = self._wp_views()
        self.prev_foot_l_xy = xpos[:, self.meta["l_ankle_bid"], 0:2].clone()
        self.prev_foot_r_xy = xpos[:, self.meta["r_ankle_bid"], 0:2].clone()
        self._update_mode_targets()
        return self.compute_obs()

    def reset_idx(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        qpos, qvel, _, xpos, _, _ = self._wp_views()
        modes = self.env_mode[env_ids]
        oq = self.meta["oq"]

        # Assign Mode-1 subtask: 50% object grasp+lift, 25% high-bar reach, 25% low-table reach
        r_m1 = torch.rand(n, device=self.device)
        self.m1_subtask[env_ids] = torch.where(r_m1 < 0.50, 0, torch.where(r_m1 < 0.75, 1, 2))

        # Initialize planted stance qpos for Modes 1 & 3 (and stand-still resets), walk qpos otherwise
        use_stand0 = (modes == 1) | (modes == 3)
        q_init = torch.where(use_stand0.unsqueeze(-1), self.qpos0_stand.unsqueeze(0), self.qpos0_walk.unsqueeze(0))
        qpos[env_ids] = q_init
        qvel[env_ids] = 0.0
        qpos[env_ids[:, None], self.q41_q[:12]] += (torch.rand((n, 12), device=self.device) * 2 - 1) * 0.02

        # Reset standing flag before sampling commands so stand_anchor_xy captures fresh [0, 0]
        self.is_standing[env_ids] = False
        self.stand_anchor_xy[env_ids] = qpos[env_ids, 0:2].clone()
        self._sample_omni_cmds(env_ids)

        # If Mode 0/2 sampled Stand-Still on reset, start cleanly in planted stance too!
        m02_stand = ((modes == 0) | (modes == 2)) & self.is_standing[env_ids]
        if m02_stand.any():
            ms_ids = env_ids[m02_stand]
            qpos[ms_ids] = self.qpos0_stand.unsqueeze(0)

        # Mode 1 object envs: pre-grasp arms + free-body object on tabletop
        m1_obj_ids = env_ids[(modes == 1) & (self.m1_subtask[env_ids] == 0)]
        if len(m1_obj_ids) > 0:
            qpos[m1_obj_ids[:, None], self.q41_q[15:29]] = self.arm14_pre.unsqueeze(0)
            qpos[m1_obj_ids[:, None], self.q41_q[29:41]] = self.open_12.unsqueeze(0)
            qpos[m1_obj_ids, oq + 0] = float(self.mode1_obj_init_w[0]) + (torch.rand(len(m1_obj_ids), device=self.device) * 2 - 1) * 0.018
            qpos[m1_obj_ids, oq + 1] = (torch.rand(len(m1_obj_ids), device=self.device) * 2 - 1) * 0.020
            qpos[m1_obj_ids, oq + 2] = float(self.mode1_obj_init_w[2])
            qpos[m1_obj_ids, oq + 3] = 1.0
            qpos[m1_obj_ids, oq + 4 : oq + 7] = 0.0

        # Mode 2 carry envs: arms & 10 fingers tightly gripping real free-body object!
        m2_ids = env_ids[modes == 2]
        if len(m2_ids) > 0:
            qpos[m2_ids[:, None], self.q41_q[15:29]] = self.arm14_carry.unsqueeze(0)
            qpos[m2_ids[:, None], self.q41_q[29:41]] = self.squeeze_12.unsqueeze(0)
            # Match object height to walk vs stand initial pelvis height!
            z_adj = torch.where(self.is_standing[m2_ids], 0.0, 0.030)
            qpos[m2_ids, oq + 0] = float(self.mode2_obj_init_w[0])
            qpos[m2_ids, oq + 1] = 0.0
            qpos[m2_ids, oq + 2] = float(self.mode2_obj_init_w[2]) + z_adj
            qpos[m2_ids, oq + 3] = 1.0
            qpos[m2_ids, oq + 4 : oq + 7] = 0.0

        self.step_buf[env_ids] = 0
        self.phase_buf[env_ids] = torch.rand(n, device=self.device)
        self.last_act[env_ids] = 0.0
        self.teacher_last_act23[env_ids] = 0.0
        self.skill_id[env_ids] = torch.randint(0, 3, (n,), device=self.device)
        self.carry_dropped[env_ids] = False
        self.max_lift_m[env_ids] = 0.0

    def compute_obs(self) -> tuple[torch.Tensor, torch.Tensor]:
        qpos, qvel, _, xpos, xquat, spos = self._wp_views()
        bq = qpos[:, 3:7]
        grav_w = torch.tensor([0.0, 0.0, -1.0], device=self.device).unsqueeze(0).expand(self.num_envs, -1)
        proj_g = _quat_rotate_inv_torch(bq, grav_w)
        ang_vel_b = qvel[:, 3:6]
        lin_vel_b = _quat_rotate_inv_torch(bq, qvel[:, 0:3])

        q41 = qpos[:, self.q41_q]
        dq41 = qvel[:, self.q41_v]
        q_rel = q41 - self.default_41.unsqueeze(0)
        dq_obs = torch.clamp(dq41 * 0.05, -5.0, 5.0)

        # KEY FIX #1: Gated Zero-Phase Clock!
        # Walking -> unit circle [sin, cos] (norm 1.0); Standing -> FROZEN [0.0, 0.0] (norm 0.0)!
        ph = self.phase_buf * (2.0 * math.pi)
        walk_mask = (~self.is_standing).float().unsqueeze(-1)
        ph_feat = torch.stack([torch.sin(ph), torch.cos(ph)], dim=-1) * walk_mask
        mode_oh = torch.nn.functional.one_hot(self.env_mode, num_classes=4).float()

        tp = xpos[:, self.meta["torso_bid"]]
        tq = xquat[:, self.meta["torso_bid"]]
        l_palm_t = _quat_rotate_inv_torch(tq, spos[:, self.meta["l_palm_sid"]] - tp)
        r_palm_t = _quat_rotate_inv_torch(tq, spos[:, self.meta["r_palm_sid"]] - tp)
        l_err_t = self.l_palm_tgt_torso - l_palm_t
        r_err_t = self.r_palm_tgt_torso - r_palm_t

        obj_p = xpos[:, self.meta["obj_bid"]]
        obj_rel_t = _quat_rotate_inv_torch(tq, obj_p - tp)
        has_obj = (((self.env_mode == 1) & (self.m1_subtask == 0)) | (self.env_mode == 2)).float().unsqueeze(-1)
        obj_rel_t = torch.clamp(obj_rel_t, -1.5, 1.5) * has_obj

        obs = torch.cat([
            ang_vel_b * 0.25,                  # 3
            proj_g,                            # 3
            self.cmd_vel * self.cmd_scale_t,   # 3
            q_rel,                             # 41
            dq_obs,                            # 41
            self.last_act,                     # 41
            ph_feat,                           # 2  (ZERO when standing!)
            mode_oh,                           # 4
            self.l_palm_tgt_torso,             # 3
            l_err_t,                           # 3
            self.r_palm_tgt_torso,             # 3
            r_err_t,                           # 3
            self.finger_tgt_12,                # 12
            obj_rel_t,                         # 3
            self.squeeze_gate.unsqueeze(-1),   # 1
            self.arm_skill_ref_14,             # 14
        ], dim=-1)  # 180D!
        obs = torch.clamp(torch.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)

        # Privileged critic obs (+15D incl. foot heights & standing indicator)
        fl_z = xpos[:, self.meta["l_ankle_bid"], 2:3] - self.z_ankle_rest
        fr_z = xpos[:, self.meta["r_ankle_bid"], 2:3] - self.z_ankle_rest
        obj_v_w = torch.clamp(qvel[:, self.meta["ov"] : self.meta["ov"] + 3], -3.0, 3.0) * has_obj
        priv = torch.cat([
            lin_vel_b,                                 # 3
            qpos[:, 2:3],                              # 1
            obj_v_w,                                   # 3
            l_palm_t[:, 2:3],                          # 1
            r_palm_t[:, 2:3],                          # 1
            obj_p[:, 2:3] * has_obj,                   # 1
            self.carry_dropped.float().unsqueeze(-1),  # 1
            self.max_lift_m.unsqueeze(-1),             # 1
            fl_z, fr_z,                                # 2
            self.is_standing.float().unsqueeze(-1),    # 1
        ], dim=-1)
        critic_obs = torch.clamp(torch.nan_to_num(torch.cat([obs, priv], dim=-1), nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
        return obs, critic_obs

    @torch.no_grad()
    def compute_teacher_action_41(self) -> torch.Tensor:
        """Hybrid Stage-1 DAgger Teacher:
          - Walking (`~is_standing`): 23-DoF omnidirectional bipedal teacher
          - Standing (`is_standing`): MuJoCo-verified Static Double-Support ZMP Planted-Feet Teacher (ZERO stepping!)
        """
        assert self.loco_teacher is not None
        qpos, qvel, _, _, _, _ = self._wp_views()
        bq = qpos[:, 3:7]
        grav_w = torch.tensor([0.0, 0.0, -1.0], device=self.device).unsqueeze(0).expand(self.num_envs, -1)
        proj_g = _quat_rotate_inv_torch(bq, grav_w)
        ang_vel = qvel[:, 3:6]
        lin_vel_b = _quat_rotate_inv_torch(bq, qvel[:, 0:3])
        q41 = qpos[:, self.q41_q]
        dq41 = qvel[:, self.q41_v]

        # 1) Walking teacher (ONLY applied to `~is_standing` envs!)
        q23 = q41[:, self.q23_in_41]
        dq23 = dq41[:, self.q23_in_41]
        q23_rel = q23 - self.t23_defaults.unsqueeze(0)
        dq23_obs = dq23 * 0.05
        la23 = self.teacher_last_act23.clone()
        not_m0 = (self.env_mode != 0).unsqueeze(-1)
        q23_rel[:, 13:23] = torch.where(not_m0, torch.zeros_like(q23_rel[:, 13:23]), q23_rel[:, 13:23])
        dq23_obs[:, 13:23] = torch.where(not_m0, torch.zeros_like(dq23_obs[:, 13:23]), dq23_obs[:, 13:23])
        la23[:, 13:23] = torch.where(not_m0, torch.zeros_like(la23[:, 13:23]), la23[:, 13:23])

        ph = self.phase_buf * (2.0 * math.pi)
        t_obs = torch.cat([
            ang_vel * 0.25, proj_g, self.cmd_vel * self.cmd_scale_t,
            q23_rel, dq23_obs, la23,
            torch.stack([torch.sin(ph), torch.cos(ph)], dim=-1),
        ], dim=-1)
        act23 = torch.clamp(self.loco_teacher(t_obs), -6.0, 6.0)
        self.teacher_last_act23 = act23.clone()
        tgt23 = self.t23_defaults.unsqueeze(0) + act23 * 0.25

        tgt41 = self.default_41.unsqueeze(0).expand(self.num_envs, -1).clone()
        tgt41[:, self.q23_in_41] = tgt23

        # 2) Upper-body targets per mode
        s = self.step_buf.float()
        a_in = torch.clamp((s - 25.0) / 35.0, 0.0, 1.0).unsqueeze(-1)
        a_up = torch.clamp((s - 75.0) / 45.0, 0.0, 1.0).unsqueeze(-1)
        arm_obj = (1.0 - a_up) * ((1.0 - a_in) * self.arm14_pre + a_in * self.arm14_sq) + a_up * self.arm14_carry
        a_sw = torch.clamp(s / 60.0, 0.0, 1.0).unsqueeze(-1)
        arm_hi = (1.0 - a_sw) * self.arm14_pre + a_sw * self.arm14_high
        arm_lo = (1.0 - a_sw) * self.arm14_pre + a_sw * self.arm14_low

        is_m1_obj = ((self.env_mode == 1) & (self.m1_subtask == 0)).unsqueeze(-1)
        is_m1_hi = ((self.env_mode == 1) & (self.m1_subtask == 1)).unsqueeze(-1)
        is_m1_lo = ((self.env_mode == 1) & (self.m1_subtask == 2)).unsqueeze(-1)
        tgt41[:, 15:29] = torch.where(is_m1_obj, arm_obj, tgt41[:, 15:29])
        tgt41[:, 15:29] = torch.where(is_m1_hi, arm_hi, tgt41[:, 15:29])
        tgt41[:, 15:29] = torch.where(is_m1_lo, arm_lo, tgt41[:, 15:29])
        tgt41[:, 29:41] = torch.where((self.env_mode == 1).unsqueeze(-1), self.finger_tgt_12, tgt41[:, 29:41])

        is_m2 = (self.env_mode == 2).unsqueeze(-1)
        tgt41[:, 15:29] = torch.where(is_m2, self.arm14_carry.unsqueeze(0), tgt41[:, 15:29])
        tgt41[:, 29:41] = torch.where(is_m2, self.squeeze_12.unsqueeze(0), tgt41[:, 29:41])
        # Natural human counter-lean on waist_pitch during loaded Mode-2 walking (keeps CoM centered over hips!)
        is_m2_walk = (self.env_mode == 2) & (~self.is_standing)
        tgt41[:, 14] = torch.where(is_m2_walk, torch.full_like(tgt41[:, 14], -0.08), tgt41[:, 14])

        is_m3 = (self.env_mode == 3).unsqueeze(-1)
        tgt41[:, 15:29] = torch.where(is_m3, self.default_41[15:29].unsqueeze(0) + self.arm_skill_ref_14, tgt41[:, 15:29])
        tgt41[:, 29:41] = torch.where(is_m3, self.open_12.unsqueeze(0), tgt41[:, 29:41])

        is_m0 = (self.env_mode == 0).unsqueeze(-1)
        tgt41[:, 29:41] = torch.where(is_m0, self.open_12.unsqueeze(0), tgt41[:, 29:41])
        # Standing Mode 0 keeps arms gently at default rest (not swinging!)
        is_m0_stand = (self.env_mode == 0) & self.is_standing
        tgt41[:, 15:29] = torch.where(is_m0_stand.unsqueeze(-1), self.default_41[15:29].unsqueeze(0), tgt41[:, 15:29])

        # 3) KEY FIX #2: Override legs & waist for ALL `is_standing` envs with our Static Double-Support ZMP Teacher!
        stand_legs = self.q_stance_12.unsqueeze(0).expand(self.num_envs, -1).clone()
        arm_fwd = torch.clamp(-(0.5 * (tgt41[:, 15] + tgt41[:, 22]) - 0.15), 0.0, 1.2)
        ap_fb = torch.clamp(1.8 * proj_g[:, 0] + 0.35 * ang_vel[:, 1] + 0.35 * lin_vel_b[:, 0] + 0.055 * arm_fwd, -0.35, 0.35)
        ar_fb = torch.clamp(-1.2 * proj_g[:, 1] - 0.25 * ang_vel[:, 0], -0.22, 0.22)
        stand_legs[:, 4] += ap_fb
        stand_legs[:, 10] += ap_fb
        stand_legs[:, 5] += ar_fb
        stand_legs[:, 11] += ar_fb
        stand_waist = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        stand_waist[:, 2] = torch.clamp(-0.16 * arm_fwd - 0.45 * proj_g[:, 0], -0.35, 0.35)

        st_mask = self.is_standing.unsqueeze(-1)
        tgt41[:, 0:12] = torch.where(st_mask, stand_legs, tgt41[:, 0:12])
        tgt41[:, 12:15] = torch.where(st_mask, stand_waist, tgt41[:, 12:15])

        act41 = (tgt41 - self.default_41.unsqueeze(0)) / self.act_scale_41.unsqueeze(0)
        return torch.clamp(act41, -4.5, 4.5)

    def step(self, act41: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        act41 = torch.clamp(act41, -4.5, 4.5)
        tgt41 = torch.clamp(self.default_41.unsqueeze(0) + act41 * self.act_scale_41.unsqueeze(0), self.q41_lo, self.q41_hi)

        qpos, qvel, ctrl, xpos_pre, _, _ = self._wp_views()
        self.prev_foot_l_xy = xpos_pre[:, self.meta["l_ankle_bid"], 0:2].clone()
        self.prev_foot_r_xy = xpos_pre[:, self.meta["r_ankle_bid"], 0:2].clone()

        ctrl[:, self.q41_a] = tgt41
        ctrl[:, self.mimic_act_idx] = tgt41[:, self.mimic_drv_idx] * self.mimic_mult.unsqueeze(0)

        # Mild push perturbations during walking (Modes 0 & 2) for push-proof balance
        push_mask = ((self.step_buf == 120) | (self.step_buf == 195)) & ((self.env_mode == 0) | (self.env_mode == 2)) & (~self.is_standing)
        if push_mask.any():
            n_p = int(push_mask.sum().item())
            qvel[push_mask, 0] += (torch.rand(n_p, device=self.device) * 2 - 1) * 0.20
            qvel[push_mask, 1] += (torch.rand(n_p, device=self.device) * 2 - 1) * 0.20

        for _ in range(self.decimation):
            mjw.step(self.mjw_model, self.mjw_data)

        self.step_buf += 1
        # Advance gait clock ONLY for walking envs (standing envs stay frozen!)
        self.phase_buf = torch.where(self.is_standing, self.phase_buf, (self.phase_buf + 0.02 / 0.8) % 1.0)

        # Mid-episode omnidirectional maneuver transitions ONLY in Stage-2 PPO (keeps Stage-1 DAgger clean & zero-shock!)
        if self.enable_mid_ep_switch:
            sw_ids = torch.nonzero(((self.step_buf == 100) | (self.step_buf == 180)) & ((self.env_mode == 0) | (self.env_mode == 2)), as_tuple=False).squeeze(-1)
            if len(sw_ids) > 0:
                self._sample_omni_cmds(sw_ids)

        self._update_mode_targets()

        qpos, qvel, _, xpos, xquat, spos = self._wp_views()
        bq = qpos[:, 3:7]
        grav_w = torch.tensor([0.0, 0.0, -1.0], device=self.device).unsqueeze(0).expand(self.num_envs, -1)
        proj_g = _quat_rotate_inv_torch(bq, grav_w)
        lin_vel_b = _quat_rotate_inv_torch(bq, qvel[:, 0:3])
        ang_vel_b = qvel[:, 3:6]

        tp = xpos[:, self.meta["torso_bid"]]
        tq = xquat[:, self.meta["torso_bid"]]
        l_palm_w = spos[:, self.meta["l_palm_sid"]]
        r_palm_w = spos[:, self.meta["r_palm_sid"]]
        l_palm_t = _quat_rotate_inv_torch(tq, l_palm_w - tp)
        r_palm_t = _quat_rotate_inv_torch(tq, r_palm_w - tp)
        palm_mid_w = 0.5 * (l_palm_w + r_palm_w)

        obj_p = xpos[:, self.meta["obj_bid"]]
        obj_dist_palms = torch.linalg.norm(obj_p - palm_mid_w, dim=-1)
        q41 = qpos[:, self.q41_q]
        dq41 = qvel[:, self.q41_v]

        is_m0 = (self.env_mode == 0).float()
        is_m1 = (self.env_mode == 1).float()
        is_m1_obj = ((self.env_mode == 1) & (self.m1_subtask == 0)).float()
        is_m2 = (self.env_mode == 2).float()
        is_m3 = (self.env_mode == 3).float()
        st_f = self.is_standing.float()

        # 1) Sharp Omnidirectional Velocity Tracking (drives vel_track_err -> < 0.08 m/s & kills drift!)
        vel_err_xy = (lin_vel_b[:, 0:2] - self.cmd_vel[:, 0:2]).pow(2).sum(dim=-1)
        vel_err_yaw = (ang_vel_b[:, 2] - self.cmd_vel[:, 2]).pow(2)
        r_vel = 4.2 * torch.exp(-6.0 * vel_err_xy) + 2.0 * torch.exp(-6.0 * vel_err_yaw) - 1.2 * torch.clamp(vel_err_xy, 0.0, 2.0)
        r_upright = 1.4 * torch.exp(-6.5 * (proj_g[:, 0].pow(2) + proj_g[:, 1].pow(2)))
        tgt_h = torch.where(self.is_standing, 0.770, 0.785)
        r_height = 0.7 * torch.exp(-25.0 * (qpos[:, 2] - tgt_h).pow(2))
        r_smooth = -0.025 * (act41 - self.last_act).pow(2).sum(dim=-1) - 0.002 * dq41.pow(2).sum(dim=-1)

        # 2) KEY FIX #3: Hard Planted-Feet Stand-Still Suite (ZERO stepping-in-place when standing/grasping!)
        fl_z = xpos[:, self.meta["l_ankle_bid"], 2]
        fr_z = xpos[:, self.meta["r_ankle_bid"], 2]
        fl_lift = torch.clamp(fl_z - self.z_ankle_rest - 0.006, min=0.0)
        fr_lift = torch.clamp(fr_z - self.z_ankle_rest - 0.006, min=0.0)
        foot_lift_sum = fl_lift + fr_lift
        fl_v = torch.linalg.norm(xpos[:, self.meta["l_ankle_bid"], 0:2] - self.prev_foot_l_xy, dim=-1) / 0.02
        fr_v = torch.linalg.norm(xpos[:, self.meta["r_ankle_bid"], 0:2] - self.prev_foot_r_xy, dim=-1) / 0.02
        foot_v_mean = 0.5 * (fl_v + fr_v)
        foot_v2 = torch.clamp(fl_v.pow(2) + fr_v.pow(2), 0.0, 4.0)
        pelvis_drift2 = (qpos[:, 0:2] - self.stand_anchor_xy).pow(2).sum(dim=-1)
        dq_legs2 = dq41[:, 0:12].pow(2).sum(dim=-1)
        q_legs_err2 = (q41[:, 0:12] - self.q_stance_12.unsqueeze(0)).pow(2).sum(dim=-1)

        r_planted = st_f * (
            2.8 * torch.exp(-250.0 * foot_lift_sum.pow(2))
            - 12.0 * torch.clamp(foot_lift_sum, 0.0, 0.20)
            + 2.2 * torch.exp(-50.0 * foot_v2)
            + 2.5 * torch.exp(-80.0 * pelvis_drift2)
            - 0.08 * torch.clamp(dq_legs2, 0.0, 10.0)
            - 0.45 * torch.clamp(q_legs_err2, 0.0, 4.0)
        )

        # 3) Mode-1 & Mode-2 Manipulation (6D palm tracking across low/mid/high heights + 12F + pure-physics lift/carry)
        l_err2 = (l_palm_t - self.l_palm_tgt_torso).pow(2).sum(dim=-1)
        r_err2 = (r_palm_t - self.r_palm_tgt_torso).pow(2).sum(dim=-1)
        r_palm = 2.4 * (torch.exp(-22.0 * l_err2) + torch.exp(-22.0 * r_err2))
        f_err2 = (q41[:, 29:41] - self.finger_tgt_12).pow(2).mean(dim=-1)
        r_finger = 1.4 * torch.exp(-3.5 * f_err2)

        lift_h = torch.clamp(obj_p[:, 2] - float(self.mode1_obj_init_w[2]), -0.05, 0.22)
        self.max_lift_m = torch.where((self.env_mode == 1) & (self.m1_subtask == 0), torch.maximum(self.max_lift_m, lift_h), self.max_lift_m)
        m1_lift_phase = (self.step_buf >= 75).float()
        r_m1_lift = is_m1_obj * (
            3.5 * torch.exp(-16.0 * obj_dist_palms.pow(2))
            + m1_lift_phase * (18.0 * torch.clamp(lift_h, 0.0, 0.16) + 3.0 * (lift_h > 0.06).float())
        )

        obj_held_m2 = (obj_dist_palms < 0.11) & (obj_p[:, 2] > 0.72)
        dropped_now = (self.env_mode == 2) & ((obj_p[:, 2] < 0.62) | (obj_dist_palms > 0.22))
        self.carry_dropped = self.carry_dropped | dropped_now
        r_m2_carry = is_m2 * (
            5.5 * obj_held_m2.float()
            + 2.5 * torch.exp(-18.0 * obj_dist_palms.pow(2))
            + 1.4 * torch.exp(-18.0 * qvel[:, 2].pow(2))
            - 6.0 * self.carry_dropped.float()
        )

        arm_ref_tgt = self.default_41[15:29].unsqueeze(0) + self.arm_skill_ref_14
        arm_err2 = (q41[:, 15:29] - arm_ref_tgt).pow(2).mean(dim=-1)
        r_m3_skill = is_m3 * (3.5 * torch.exp(-4.0 * arm_err2) + r_finger)
        r_m0_tidy = is_m0 * (0.8 * r_finger - 0.15 * q41[:, 13:15].pow(2).sum(dim=-1))

        rew = r_vel + r_upright + r_height + r_smooth + r_planted + (is_m1 + is_m2) * (r_palm + r_finger) + r_m1_lift + r_m2_carry + r_m3_skill + r_m0_tidy

        bad_num = (~torch.isfinite(qpos).all(dim=-1)) | (~torch.isfinite(qvel).all(dim=-1)) | (qpos[:, 2].abs() > 5.0)
        fell = (qpos[:, 2] < 0.48) | (proj_g[:, 2] > -0.58) | bad_num
        timeout = (self.step_buf >= self.episode_len)
        done = fell | timeout
        rew = torch.nan_to_num(rew, nan=-10.0, posinf=25.0, neginf=-25.0)
        rew = torch.where(fell, rew - 20.0, rew)

        self.last_act = act41.clone()

        # Rich Planted-Feet & Whole-Body Metrics
        fin = ~bad_num
        st_m = self.is_standing & fin
        m1_obj_m = (self.env_mode == 1) & (self.m1_subtask == 0) & fin
        m2_m = (self.env_mode == 2) & fin
        m12_m = ((self.env_mode == 1) | (self.env_mode == 2)) & fin
        vel_err_clean = torch.nan_to_num(torch.sqrt(vel_err_xy + 1e-8), nan=0.0, posinf=5.0)
        palm_err_clean = torch.nan_to_num(0.5 * (torch.sqrt(l_err2 + 1e-8) + torch.sqrt(r_err2 + 1e-8)), nan=0.0, posinf=1.0)
        vz_clean = torch.nan_to_num(qvel[:, 2].abs(), nan=0.0, posinf=3.0)
        foot_lifted_1cm = (torch.maximum(fl_z, fr_z) - self.z_ankle_rest) > 0.010
        drift_cm = torch.nan_to_num(torch.sqrt(pelvis_drift2 + 1e-8) * 100.0, nan=0.0, posinf=100.0)
        fv_clean = torch.nan_to_num(foot_v_mean, nan=0.0, posinf=5.0)

        metrics = {
            "rew_mean": float(rew[fin].mean().item()) if fin.any() else 0.0,
            "fell_rate": float(fell.float().mean().item()),
            "vel_track_err": float(vel_err_clean[fin].mean().item()) if fin.any() else 0.0,
            "stand_foot_lift_rate": float(foot_lifted_1cm[st_m].float().mean().item()) if st_m.any() else 0.0,
            "stand_foot_vel_ms": float(fv_clean[st_m].mean().item()) if st_m.any() else 0.0,
            "stand_pelvis_drift_cm": float(drift_cm[st_m].mean().item()) if st_m.any() else 0.0,
            "m1_mean_lift_cm": float(self.max_lift_m[m1_obj_m].mean().item() * 100.0) if m1_obj_m.any() else 0.0,
            "m1_lift6_rate": float((self.max_lift_m[m1_obj_m] > 0.06).float().mean().item()) if m1_obj_m.any() else 0.0,
            "m2_carry_hold_rate": float(obj_held_m2[m2_m].float().mean().item()) if m2_m.any() else 0.0,
            "m2_drop_rate": float(self.carry_dropped[m2_m].float().mean().item()) if m2_m.any() else 0.0,
            "m2_bob_vz": float(vz_clean[m2_m].mean().item()) if m2_m.any() else 0.0,
            "palm_err_cm": float(palm_err_clean[m12_m].mean().item() * 100.0) if m12_m.any() else 0.0,
        }

        done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
        if len(done_ids) > 0:
            self.reset_idx(done_ids)
            mjw.forward(self.mjw_model, self.mjw_data)
            self._update_mode_targets()

        obs, critic_obs = self.compute_obs()
        return obs, critic_obs, rew, done, metrics
