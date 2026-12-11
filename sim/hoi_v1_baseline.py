#!/usr/bin/env python3
"""Mac MuJoCo 4.1.0 Zero-Shot Verification, Showcase Renderer & Dual-Mode NL Interactive Viewer
for Week 8: Real Physical Box + Dual Tables Autonomous Pick-Carry-Place HOI on Unitree G1 23-DoF.

Fuses:
  - Week 8 End-to-End Physical HOI Policy (`checkpoints/g1_23dof_hoi_pick_carry_place_mjwarp.onnx`)
  - Week 7 v2 Universal 13-Skill Tracker (`checkpoints/g1_23dof_universal_tracker_v2_mjwarp.onnx`)
  - Adobe Research HUMOTO 4D Mocap HOI Priors (`motion_library/g1_humoto_hoi_priors.npz`)

Interactive Natural-Language + Keyboard Controls (`mjpython sim/g1_23dof_hoi_pick_carry_place_sim.py --viewer --nl`):
  - Terminal NL input (Chinese & English):
      > 把箱子从A桌搬到B桌
      > 先挥手打招呼，再把箱子搬到B桌，最后打一段太极
      > Move the box from table A to table B then wave hello
  - Hotkeys inside 3D viewer:
      [G] Start autonomous Pick-Carry-Place (Table A -> Table B)
      [H] Reverse task (carry box from Table B back to Table A!)
      [N] Randomize Table B layout & reset box on Table A
      [P/O/K/I] Apply ±35 N torso push (even mid-carry!)
      [R] Reset scene cleanly
      Ctrl + Mouse Drag : Native MuJoCo real-time force/torque perturbation
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import re
import sys
import threading
import time
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "sim"))

from g1_23dof_mjwarp_hoi_env import (
    ACTION_EMA_ALPHA_HOI,
    ARM_PRIOR_APPROACH,
    ARM_PRIOR_CLAMP,
    ARM_PRIOR_HUMOTO_CARRY,
    ARM_PRIOR_RELEASE,
    BOX_CARRY_Z,
    BOX_HALF_Y,
    BOX_REST_Z,
    BOX_TABLE_FRONT_INSET,
    G1_HOI_ACTION_SCALE,
    G1_HOI_DEFAULT_LEGS,
    STANDOFF_DIST,
    TABLE_HALF_X,
    TABLE_TOP_Z,
    build_g1_hoi_mjcf_model,
)
from g1_23dof_utils import G1_23DOF_JOINT_NAMES
from g1_23dof_mjwarp_humanlike_sim import GaitBankHelper
from g1_23dof_mjwarp_locomanip_sim import (
    EE_TARGET_Y_HALF,
    EE_X_NOMINAL,
    EE_Z_NOMINAL,
    G1_LOCOMANIP_ACTION_SCALE,
    G1_LOCOMANIP_DEFAULT_ANGLES,
)
from g1_23dof_mjwarp_universal_v2_sim import (
    ACTION_EMA_ALPHA_W7V2,
    CLIP_ACTIONS_W7V2,
    G1_UNIVERSAL_V2_ACTION_SCALE,
    SynchronousMotionPlayerV2,
    build_obs_113_v2,
)
from nl_motion_controller import SkillStep, parse_natural_language_command

STAGE_NAMES = ["S0: APPROACH", "S1: PICK & LIFT", "S2: CARRY & NAV", "S3: PLACE & RELEASE", "DONE!"]
STAGE_NAMES_ZH = ["0. 前往A桌", "1. 双手夹持抬箱", "2. 抱箱行进至B桌", "3. 轻放并松手", "搬运完成!"]

_HUD_FONTS: tuple | None = None


def _get_hud_fonts():
    global _HUD_FONTS
    if _HUD_FONTS is not None:
        return _HUD_FONTS
    for fpath in [
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]:
        try:
            _HUD_FONTS = (ImageFont.truetype(fpath, 16), ImageFont.truetype(fpath, 13))
            return _HUD_FONTS
        except Exception:
            continue
    _HUD_FONTS = (ImageFont.load_default(), ImageFont.load_default())
    return _HUD_FONTS


def quat_rotate_inv_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q_w, q_vec = float(q[0]), q[1:4]
    return v * (2.0 * q_w * q_w - 1.0) - np.cross(q_vec, v) * q_w * 2.0 + q_vec * np.dot(q_vec, v) * 2.0


def quat_to_yaw_np(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def yaw_to_quat_np(yaw: float) -> np.ndarray:
    return np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64)


def wrap_angle_np(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def yaw_rotate_inv_np(yaw: float, v: np.ndarray) -> np.ndarray:
    cy, sy = math.cos(-yaw), math.sin(-yaw)
    return np.array([cy * v[0] - sy * v[1], sy * v[0] + cy * v[1], v[2]], dtype=np.float32)


def quat_to_mat_np(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


class HOIPickCarryPlaceController:
    """Factorized Whole-Body HOI Controller in Mac MuJoCo 4.1.0:
      - Stages 0 & 2 (Approach & Physical Box-Carry Navigation):
          Week 6 v2 Bulletproof Symmetric Loco-Manipulation Policy (`g1_23dof_humanlike_v2_locomanip_mjwarp.onnx`)
          + HUMOTO bilateral toe-inward chest-carry clamping cradle (100% real friction contact, 0 fake welds!).
      - Stages 1 & 3 (Physical Pick-Lift & Gentle Place-Release):
          Week 8 Physical HOI Manipulation RL Expert (`g1_23dof_hoi_pick_place_mjwarp.onnx`, 90.5% lift / 92.3% place).
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        gait_bank_path: str | Path,
        humoto_prior_path: str | Path,
        loco_onnx_path: str | Path,
        manip_onnx_path: str | Path,
    ) -> None:
        self.model = model
        self.w6_sess = ort.InferenceSession(str(loco_onnx_path), providers=["CPUExecutionProvider"])
        self.w6_in = self.w6_sess.get_inputs()[0].name
        self.manip_sess = ort.InferenceSession(str(manip_onnx_path), providers=["CPUExecutionProvider"])
        self.manip_in = self.manip_sess.get_inputs()[0].name
        self.gait_bank = GaitBankHelper(str(gait_bank_path))

        lib = np.load(str(gait_bank_path), allow_pickle=True)
        self.walk_leg_q = lib["q_ref"][2].astype(np.float32)
        self.walk_len = int(lib["q_ref"].shape[1])

        carry_arm = np.array(ARM_PRIOR_HUMOTO_CARRY, dtype=np.float32)
        if Path(humoto_prior_path).exists():
            hnpz = np.load(str(humoto_prior_path), allow_pickle=True)
            if "canonical_carry_arm10" in hnpz:
                h_arm = hnpz["canonical_carry_arm10"].astype(np.float32)
                carry_arm[0] = 0.55 * h_arm[0] + 0.45 * carry_arm[0]
                carry_arm[5] = carry_arm[0]
                carry_arm[3] = 0.55 * h_arm[3] + 0.45 * carry_arm[3]
                carry_arm[8] = carry_arm[3]

        self.default_legs = np.array(G1_HOI_DEFAULT_LEGS, dtype=np.float32)
        self.arm_approach = np.array(ARM_PRIOR_APPROACH, dtype=np.float32)
        # Exact training priors used by Week 8 Expert B (v2_m150: 90.5% S1 lift / 92.3% S3 place)
        self.arm_clamp_expB = np.array([-0.26, 0.08, -0.05, 0.58, 0.0, -0.26, -0.08, 0.05, 0.58, 0.0], dtype=np.float32)
        self.arm_carry_expB = np.array([-0.65, 0.16, 0.00, 0.46, 0.0, -0.65, -0.16, 0.00, 0.46, 0.0], dtype=np.float32)
        # Wide open pre-grasp arms during Stage 0 approach so hands never bump box before Stage 1
        self.arm_pregrasp_open = np.array([-0.28, 0.42, 0.00, 0.65, 0.0, -0.28, -0.42, 0.00, 0.65, 0.0], dtype=np.float32)
        # Toe-inward HUMOTO bilateral chest-carry cradle (exact G1 elbow sign: smaller elbow bends forearms UPWARD!)
        self.arm_carry_snug = np.array([-0.74, 0.07, -0.23, 0.25, 0.0, -0.74, -0.07, 0.23, 0.25, 0.0], dtype=np.float32)
        self.arm_carry = carry_arm
        self.arm_release = np.array(ARM_PRIOR_RELEASE, dtype=np.float32)
        self.action_scale = np.array(G1_HOI_ACTION_SCALE, dtype=np.float32)

        self.lf_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.rf_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.lh_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_roll_rubber_hand")
        self.rh_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_roll_rubber_hand")
        self.torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.box_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "carry_box")
        self.table_a_mocap = int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table_a")])
        self.table_b_mocap = int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table_b")])

        ctrl_lo, ctrl_hi = [], []
        for jname in G1_23DOF_JOINT_NAMES:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            lo, hi = model.jnt_range[jid]
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo) * 0.96
            ctrl_lo.append(mid - half)
            ctrl_hi.append(mid + half)
        self.ctrl_lo = np.array(ctrl_lo, dtype=np.float32)
        self.ctrl_hi = np.array(ctrl_hi, dtype=np.float32)

        self.reset_state()

    def reset_state(self) -> None:
        self.stage = 0
        self.stage_steps = 0
        self.lift_hold_steps = 0
        self.place_hold_steps = 0
        self.succeeded = False
        self.gait_phase = 0.0
        self.w6_phase = 0.0
        self.w6_last_filt = np.zeros(23, dtype=np.float32)
        self.filtered_actions = np.zeros(23, dtype=np.float32)
        self.last_filtered_actions = np.zeros(23, dtype=np.float32)
        self.prev_q_target = np.array(G1_HOI_DEFAULT_LEGS + ARM_PRIOR_APPROACH, dtype=np.float32)
        self.handoff_start_q = self.prev_q_target.copy()
        self.handoff_total = 10
        self.handoff_blend = 0
        self.s3_released = False
        self.s2_passed_pre = False

    def setup_scene(
        self,
        data: mujoco.MjData,
        rel_angle_rad: float = 0.90,
        dist_ab: float = 1.85,
        start_dist_a: float = 1.25,
        start_lat: float = 0.0,
        start_yaw_jit: float = 0.0,
    ) -> None:
        self.reset_state()
        ta_yaw = 0.0
        ta_pos = np.array([1.70, 0.0, 0.0], dtype=np.float64)
        fwd_a = np.array([math.cos(ta_yaw), math.sin(ta_yaw)])
        box_a_xy = ta_pos[:2] - fwd_a * (TABLE_HALF_X - BOX_TABLE_FRONT_INSET)
        stand_a_xy = box_a_xy - fwd_a * STANDOFF_DIST

        tb_yaw = wrap_angle_np(ta_yaw + rel_angle_rad)
        fwd_b = np.array([math.cos(tb_yaw), math.sin(tb_yaw)])
        stand_b_xy = stand_a_xy + fwd_b * dist_ab
        goal_b_xy = stand_b_xy + fwd_b * STANDOFF_DIST
        tb_pos = np.array([goal_b_xy[0] + fwd_b[0] * (TABLE_HALF_X - BOX_TABLE_FRONT_INSET),
                           goal_b_xy[1] + fwd_b[1] * (TABLE_HALF_X - BOX_TABLE_FRONT_INSET), 0.0], dtype=np.float64)

        self.configure_tables(ta_pos, ta_yaw, tb_pos, tb_yaw)

        data.mocap_pos[self.table_a_mocap] = ta_pos
        data.mocap_quat[self.table_a_mocap] = yaw_to_quat_np(ta_yaw)
        data.mocap_pos[self.table_b_mocap] = tb_pos
        data.mocap_quat[self.table_b_mocap] = yaw_to_quat_np(tb_yaw)

        left_a = np.array([-math.sin(ta_yaw), math.cos(ta_yaw)])
        rob_xy = stand_a_xy - fwd_a * start_dist_a + left_a * start_lat
        rob_yaw = wrap_angle_np(ta_yaw + start_yaw_jit)

        data.qpos[:] = 0.0
        data.qpos[0:2] = rob_xy
        data.qpos[2] = 0.793
        data.qpos[3:7] = yaw_to_quat_np(rob_yaw)
        data.qpos[7:20] = self.default_legs
        data.qpos[20:30] = self.arm_approach
        data.qpos[30:32] = box_a_xy
        data.qpos[32] = BOX_REST_Z + 0.002
        data.qpos[33:37] = yaw_to_quat_np(ta_yaw)
        data.qvel[:] = 0.0
        data.xfrc_applied[:] = 0.0
        data.ctrl[:13] = self.default_legs
        data.ctrl[13:23] = self.arm_approach
        mujoco.mj_forward(self.model, data)

    def configure_tables(self, ta_pos: np.ndarray, ta_yaw: float, tb_pos: np.ndarray, tb_yaw: float) -> None:
        self.table_a_pos = np.array(ta_pos, dtype=np.float32)
        self.table_a_yaw = float(ta_yaw)
        self.table_b_pos = np.array(tb_pos, dtype=np.float32)
        self.table_b_yaw = float(tb_yaw)
        fwd_a = np.array([math.cos(ta_yaw), math.sin(ta_yaw)], dtype=np.float32)
        fwd_b = np.array([math.cos(tb_yaw), math.sin(tb_yaw)], dtype=np.float32)
        box_a_xy = self.table_a_pos[:2] - fwd_a * (TABLE_HALF_X - BOX_TABLE_FRONT_INSET)
        self.stand_a_xy = box_a_xy - fwd_a * STANDOFF_DIST
        goal_b_xy = self.table_b_pos[:2] - fwd_b * (TABLE_HALF_X - BOX_TABLE_FRONT_INSET)
        self.stand_b_xy = goal_b_xy - fwd_b * STANDOFF_DIST
        self.goal_b_pos = np.array([goal_b_xy[0], goal_b_xy[1], BOX_REST_Z], dtype=np.float32)

    def swap_source_and_target(self) -> None:
        """Reverse mission: pick box from current Table B and carry it back to Table A!"""
        self.configure_tables(self.table_b_pos.copy(), self.table_b_yaw, self.table_a_pos.copy(), self.table_a_yaw)
        self.stage = 0
        self.lift_hold_steps = 0
        self.place_hold_steps = 0
        self.succeeded = False

    def _palm_world(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        off = np.array([0.135, 0.0, 0.0], dtype=np.float32)
        lp = data.xpos[self.lh_bid].astype(np.float32) + data.xmat[self.lh_bid].reshape(3, 3).astype(np.float32) @ off
        rp = data.xpos[self.rh_bid].astype(np.float32) + data.xmat[self.rh_bid].reshape(3, 3).astype(np.float32) @ off
        return lp, rp

    def _compute_nav_and_ref(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        pelvis_xy = data.qpos[0:2].astype(np.float32)
        yaw = quat_to_yaw_np(data.qpos[3:7])

        tgt_xy = self.stand_a_xy if self.stage == 0 else self.stand_b_xy
        tgt_face_yaw = self.table_a_yaw if self.stage == 0 else self.table_b_yaw
        diff_w = np.array([tgt_xy[0] - pelvis_xy[0], tgt_xy[1] - pelvis_xy[1], 0.0], dtype=np.float32)
        diff_l = yaw_rotate_inv_np(yaw, diff_w)
        dist = float(np.linalg.norm(diff_w[:2]))

        travel_yaw = math.atan2(float(diff_w[1]), float(diff_w[0]))
        far = dist > 0.22
        des_yaw = travel_yaw if far else tgt_face_yaw
        yaw_err = wrap_angle_np(des_yaw - yaw)

        max_vx = 0.65 if self.stage == 0 else 0.55
        turn_scale = float(np.clip(1.0 - abs(yaw_err) / 1.50, 0.25, 1.0))
        if far:
            vx = float(np.clip(dist * 1.15, 0.18, 1.0)) * max_vx * turn_scale
            vy = 0.0
        else:
            vx = float(np.clip(diff_l[0] * 1.4, -0.18, 0.28))
            vy = float(np.clip(diff_l[1] * 0.65, -0.15, 0.15))
        wz = float(np.clip(yaw_err * 1.50, -0.80, 0.80))

        if self.stage in (0, 2):
            nav_cmd = np.array([vx, vy, wz], dtype=np.float32)
        else:
            nav_cmd = np.zeros(3, dtype=np.float32)

        speed_mag = math.sqrt(nav_cmd[0] ** 2 + nav_cmd[1] ** 2 + (0.35 * nav_cmd[2]) ** 2)
        walk_blend = float(np.clip(speed_mag / 0.45, 0.0, 1.0))
        idx_f = int(self.gait_phase * self.walk_len) % self.walk_len
        ref_leg = (1.0 - walk_blend) * self.default_legs + walk_blend * self.walk_leg_q[idx_f]

        box_z = float(data.qpos[32])
        box_xy_err = float(np.linalg.norm(data.qpos[30:32] - self.goal_b_pos[:2]))
        ready_release = (self.stage == 3) and (box_z <= BOX_REST_Z + 0.032) and (box_xy_err < 0.14)
        lift_frac = float(np.clip((box_z - BOX_REST_Z) / max(BOX_CARRY_Z - BOX_REST_Z, 0.05), 0.0, 1.0))

        if self.stage == 0:
            ref_arm = self.arm_approach
        elif self.stage == 1:
            ref_arm = (1.0 - lift_frac) * self.arm_clamp_expB + lift_frac * self.arm_carry_expB
        elif self.stage == 2:
            ref_arm = self.arm_carry
        else:
            ref_arm = self.arm_release if ready_release else self.arm_clamp_expB

        ref_q23 = np.concatenate([ref_leg, ref_arm]).astype(np.float32)
        return nav_cmd, ref_q23

    def _step_w6_loco_ctrl(self, data: mujoco.MjData, vx: float, vy: float, wz: float, ex: float = 0.28, ez: float = -0.02) -> np.ndarray:
        """Query Week 6 v2 symmetric gait-bank loco-manipulation policy (88D -> 23D q_target)."""
        speed = math.hypot(vx, vy)
        q_ref, period = self.gait_bank.query(speed, self.w6_phase)
        base_quat = data.qpos[3:7].copy()
        base_ang_vel = data.qvel[3:6].copy()
        proj_grav = quat_rotate_inv_np(base_quat, np.array([0.0, 0.0, -1.0]))
        dof_pos = data.qpos[7:30].copy()
        dof_vel = data.qvel[6:29].copy()
        torso_pos = data.xpos[self.torso_bid].copy()
        torso_quat = data.xquat[self.torso_bid].copy()
        lp_w, rp_w = self._palm_world(data)
        l_palm = quat_rotate_inv_np(torso_quat, lp_w - torso_pos)
        r_palm = quat_rotate_inv_np(torso_quat, rp_w - torso_pos)
        ee_err_l = l_palm - np.array([ex, +EE_TARGET_Y_HALF, ez])
        ee_err_r = r_palm - np.array([ex, -EE_TARGET_Y_HALF, ez])
        dof_pos_rel = np.concatenate([dof_pos[:13] - q_ref, dof_pos[13:23] - G1_LOCOMANIP_DEFAULT_ANGLES[13:23]])
        obs88 = np.concatenate([
            base_ang_vel * 0.25,
            proj_grav,
            np.array([vx * 2.0, vy * 2.0, wz * 0.25], dtype=np.float32),
            np.array([(ex - EE_X_NOMINAL) * 5.0, (ez - EE_Z_NOMINAL) * 5.0], dtype=np.float32),
            dof_pos_rel,
            dof_vel * 0.05,
            self.w6_last_filt,
            np.array([math.sin(2.0 * math.pi * self.w6_phase), math.cos(2.0 * math.pi * self.w6_phase)], dtype=np.float32),
            ee_err_l * 3.0,
            ee_err_r * 3.0,
        ]).astype(np.float32)
        act = np.clip(self.w6_sess.run(None, {self.w6_in: obs88[None, :]})[0][0], -100.0, 100.0).astype(np.float32)
        filt = 0.70 * act + 0.30 * self.w6_last_filt
        base_tgt = np.concatenate([q_ref, G1_LOCOMANIP_DEFAULT_ANGLES[13:23]])
        q_tgt = base_tgt + self.w6_last_filt * G1_LOCOMANIP_ACTION_SCALE
        self.w6_last_filt = filt.copy()
        self.w6_phase = (self.w6_phase + 0.02 / period) % 1.0
        return np.clip(q_tgt, self.ctrl_lo, self.ctrl_hi).astype(np.float32)

    def step_control(self, data: mujoco.MjData) -> dict:
        nav_cmd, ref_q23 = self._compute_nav_and_ref(data)
        pelvis_pos = data.qpos[0:3].astype(np.float32)
        pelvis_quat = data.qpos[3:7].astype(np.float32)
        yaw = quat_to_yaw_np(pelvis_quat)
        base_ang_vel = quat_rotate_inv_np(pelvis_quat, data.qvel[3:6].astype(np.float32))
        proj_grav = quat_rotate_inv_np(pelvis_quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))
        dof_pos = data.qpos[7:30].astype(np.float32)
        dof_vel = data.qvel[6:29].astype(np.float32)

        box_pos = data.qpos[30:33].astype(np.float32)
        box_quat = data.qpos[33:37].astype(np.float32)
        box_vel = data.qvel[29:32].astype(np.float32)
        box_pos_l = yaw_rotate_inv_np(yaw, box_pos - pelvis_pos)
        box_vel_l = yaw_rotate_inv_np(yaw, box_vel)
        R_box = quat_to_mat_np(box_quat)
        box_rot6d = np.concatenate([yaw_rotate_inv_np(yaw, R_box[:, 0]), yaw_rotate_inv_np(yaw, R_box[:, 1])])

        lp_w, rp_w = self._palm_world(data)
        lp_l = yaw_rotate_inv_np(yaw, lp_w - pelvis_pos)
        rp_l = yaw_rotate_inv_np(yaw, rp_w - pelvis_pos)
        side_l = box_pos_l.copy(); side_l[1] += BOX_HALF_Y + 0.030
        side_r = box_pos_l.copy(); side_r[1] -= BOX_HALF_Y + 0.030
        l_err = side_l - lp_l
        r_err = side_r - rp_l

        if self.stage == 0:
            # Stage 0: Bulletproof Week 6 v2 smooth symmetric approach (pure forward+yaw, open shoulder_roll)
            diff_a = self.stand_a_xy - pelvis_pos[:2]
            dist_a_now = float(np.linalg.norm(diff_a))
            fwd_a = np.array([math.cos(self.table_a_yaw), math.sin(self.table_a_yaw)], dtype=np.float32)
            rem_fwd = float(np.dot(diff_a, fwd_a))
            des_yaw = math.atan2(float(diff_a[1]), float(diff_a[0])) if dist_a_now > 0.18 else self.table_a_yaw
            yerr = wrap_angle_np(des_yaw - yaw)
            if rem_fwd <= 0.04 or dist_a_now < 0.12:
                vx_a = 0.0
            else:
                vx_a = float(np.clip(0.36 + 0.45 * dist_a_now, 0.36, 0.70)) * max(0.0, 1.0 - abs(yerr) / 0.85)
            wz_a = float(np.clip(yerr * 1.5, -0.65, 0.65))
            q_w6 = self._step_w6_loco_ctrl(data, vx_a, 0.0, wz_a, ex=0.22, ez=0.14)
            q_w6[14] = max(q_w6[14], 0.38)
            q_w6[19] = min(q_w6[19], -0.38)
            q_target = q_w6
        elif self.stage == 2:
            # Stage 2: Week 6 v2 symmetric legs + PD-damped Raibert foot-placement hip-yaw steering
            #          + HUMOTO bilateral toe-inward chest-carry cradle (100% real friction contact, 0 fake welds!)
            fwd_b = np.array([math.cos(self.table_b_yaw), math.sin(self.table_b_yaw)], dtype=np.float32)
            diff_b = self.stand_b_xy - pelvis_pos[:2]
            dist_b_now = float(np.linalg.norm(diff_b))
            rem_fwd_b = float(np.dot(diff_b, fwd_b))
            pre_b = self.stand_b_xy - 0.38 * fwd_b
            if float(np.linalg.norm(pre_b - pelvis_pos[:2])) < 0.32 or dist_b_now < 0.52:
                self.s2_passed_pre = True
            tgt_xy = self.stand_b_xy if self.s2_passed_pre else pre_b
            diff_t = tgt_xy - pelvis_pos[:2]
            des_yaw = math.atan2(float(diff_t[1]), float(diff_t[0])) if dist_b_now > 0.24 else self.table_b_yaw
            yerr = wrap_angle_np(des_yaw - yaw)
            wz_meas = float(data.qvel[5])

            if rem_fwd_b <= 0.04 or dist_b_now < 0.14:
                vx_c = 0.0
            elif abs(yerr) > 0.45:
                vx_c = 0.22
            else:
                vx_c = float(np.clip(0.36 + 0.25 * dist_b_now, 0.36, 0.52)) * max(0.25, 1.0 - abs(yerr) / 0.85)
            wz_c = float(np.clip(yerr * 1.6, -1.0, 1.0))
            q_w6 = self._step_w6_loco_ctrl(data, vx_c, 0.0, wz_c, ex=0.30, ez=0.08)

            # Balanced PD-damped Raibert foot-placement hip-yaw steering (100% real joint actuators!)
            l_z = float(data.xpos[self.lf_bid, 2])
            r_z = float(data.xpos[self.rf_bid, 2])
            if yerr >= 0.0:
                dyaw = float(np.clip(yerr * 0.14 - 0.05 * wz_meas, -0.06, 0.11))
            else:
                dyaw = float(np.clip(yerr * 0.21 - 0.06 * wz_meas, -0.15, 0.04))
            if l_z > r_z + 0.008:
                q_w6[2] += dyaw; q_w6[8] -= dyaw
            elif r_z > l_z + 0.008:
                q_w6[8] += dyaw; q_w6[2] -= dyaw

            # Closed-loop HUMOTO bilateral cradle using exact G1 elbow sign (-elbow lifts forearms UPWARD!)
            arm_c = self.arm_carry_snug.copy()
            dz_c = float(np.clip((0.975 - float(box_pos[2])) * 2.2, -0.22, 0.28))
            arm_c[0] -= dz_c; arm_c[5] -= dz_c
            arm_c[3] -= dz_c * 0.6; arm_c[8] -= dz_c * 0.6
            dy_c = float(np.clip(float(box_pos_l[1]) * 0.8, -0.10, 0.10))
            arm_c[1] += dy_c; arm_c[6] += dy_c
            q_target = np.concatenate([
                np.clip(q_w6[:13], self.ctrl_lo[:13], self.ctrl_hi[:13]),
                np.clip(arm_c, self.ctrl_lo[13:], self.ctrl_hi[13:]),
            ]).astype(np.float32)
        else:
            # Stages 1 & 3: Week 8 Physical HOI Pick-and-Place RL Expert (116D -> 23D)
            goal_l = yaw_rotate_inv_np(yaw, self.goal_b_pos - pelvis_pos)
            gn = float(np.linalg.norm(goal_l))
            if gn > 3.0:
                goal_l = goal_l * (3.0 / gn)
            b2g_l = yaw_rotate_inv_np(yaw, self.goal_b_pos - box_pos)
            bn = float(np.linalg.norm(b2g_l))
            if bn > 3.0:
                b2g_l = b2g_l * (3.0 / bn)

            stage_oh = np.zeros(4, dtype=np.float32)
            stage_oh[min(self.stage, 3)] = 1.0
            lifted_h = float(np.clip((box_pos[2] - BOX_REST_Z) / 0.16, -0.5, 1.5))
            both_near = 1.0 if (np.linalg.norm(l_err) < 0.085 and np.linalg.norm(r_err) < 0.085) else 0.0

            ta_front = self.table_a_pos.copy()
            ta_front[0] -= math.cos(self.table_a_yaw) * TABLE_HALF_X
            ta_front[1] -= math.sin(self.table_a_yaw) * TABLE_HALF_X
            ta_front[2] = TABLE_TOP_Z
            ta_l = yaw_rotate_inv_np(yaw, ta_front - pelvis_pos)

            tb_front = self.table_b_pos.copy()
            tb_front[0] -= math.cos(self.table_b_yaw) * TABLE_HALF_X
            tb_front[1] -= math.sin(self.table_b_yaw) * TABLE_HALF_X
            tb_front[2] = TABLE_TOP_Z
            tb_l = yaw_rotate_inv_np(yaw, tb_front - pelvis_pos)

            table_feat = np.array([
                np.clip(ta_l[0], -3.0, 3.0), np.clip(ta_l[1], -3.0, 3.0), ta_l[2],
                np.clip(tb_l[0], -3.0, 3.0), np.clip(tb_l[1], -3.0, 3.0), tb_l[2],
            ], dtype=np.float32)

            obs = np.concatenate([
                base_ang_vel * 0.25,
                proj_grav,
                np.zeros(3, dtype=np.float32),
                dof_pos - ref_q23,
                dof_vel * 0.05,
                self.filtered_actions,
                np.array([math.sin(2.0 * math.pi * self.gait_phase), math.cos(2.0 * math.pi * self.gait_phase)], dtype=np.float32),
                np.clip(box_pos_l, -3.0, 3.0),
                np.clip(box_vel_l, -3.0, 3.0),
                box_rot6d,
                np.clip(l_err, -1.5, 1.5),
                np.clip(r_err, -1.5, 1.5),
                goal_l,
                b2g_l,
                stage_oh,
                np.array([lifted_h, both_near], dtype=np.float32),
                table_feat,
            ]).astype(np.float32)
            obs = np.clip(obs, -10.0, 10.0)

            raw_act = self.manip_sess.run(None, {self.manip_in: obs[None, :]})[0][0]
            act = np.clip(raw_act, -3.5, 3.5).astype(np.float32)
            self.filtered_actions = ACTION_EMA_ALPHA_HOI * act + (1.0 - ACTION_EMA_ALPHA_HOI) * self.last_filtered_actions
            q_target = np.clip(ref_q23 + self.last_filtered_actions * self.action_scale, self.ctrl_lo, self.ctrl_hi)
            self.last_filtered_actions = self.filtered_actions.copy()
            # Once box is gently set down on Table B during Stage 3, latch open release arms so robot doesn't re-grab!
            if self.stage == 3:
                xy_err_now = float(np.linalg.norm(box_pos[:2] - self.goal_b_pos[:2]))
                if (BOX_REST_Z - 0.025 <= box_pos[2] <= BOX_REST_Z + 0.035) and (xy_err_now < 0.25) and (float(R_box[2, 2]) > 0.90):
                    self.s3_released = True
                if self.s3_released:
                    q_target[13:23] = self.arm_release

        # Smooth recursive exponential handoff blend across stage transitions
        if self.handoff_blend > 0:
            if self.stage == 2:
                a = 1.0 - (self.handoff_blend - 1) / float(max(1, self.handoff_total))
            else:
                a = 1.0 - self.handoff_blend / float(max(1, self.handoff_total))
            q_target = (1.0 - a) * self.prev_q_target + a * q_target
            self.handoff_blend -= 1
        data.ctrl[:] = q_target
        self.prev_q_target = q_target.copy()
        self.stage_steps += 1

        # Update physical stage transitions
        base_lin_vel = quat_rotate_inv_np(pelvis_quat, data.qvel[0:3].astype(np.float32))
        box_up_z = float(R_box[2, 2])
        hand_span_y = float(abs(lp_l[1] - rp_l[1]))
        b_mid_dist = float(np.linalg.norm(0.5 * (lp_w + rp_w) - box_pos))
        both_clamped = b_mid_dist < 0.16

        if self.stage == 0:
            dist_a = float(np.linalg.norm(pelvis_pos[:2] - self.stand_a_xy))
            head_a = abs(wrap_angle_np(self.table_a_yaw - yaw))
            if dist_a < 0.13 and head_a < 0.22 and np.linalg.norm(base_lin_vel[:2]) < 0.20:
                self.stage = 1; self.stage_steps = 0; self.lift_hold_steps = 0
                self.prev_q_target = np.concatenate([self.default_legs, self.arm_approach]).astype(np.float32)
                self.handoff_total = 10; self.handoff_blend = 10
                self.filtered_actions[:] = 0.0; self.last_filtered_actions[:] = 0.0
        elif self.stage == 1:
            if box_pos[2] >= BOX_REST_Z + 0.105 and b_mid_dist < 0.15 and box_up_z > 0.88:
                self.lift_hold_steps += 1
                if self.lift_hold_steps >= 10:
                    self.stage = 2; self.stage_steps = 0; self.s2_passed_pre = False
                    self.handoff_total = 15; self.handoff_blend = 15
                    self.w6_last_filt[:] = 0.0
            else:
                self.lift_hold_steps = 0
        elif self.stage == 2:
            dist_b = float(np.linalg.norm(pelvis_pos[:2] - self.stand_b_xy))
            head_b = abs(wrap_angle_np(self.table_b_yaw - yaw))
            if self.stage_steps > 40 and dist_b < 0.22 and head_b < 0.42 and np.linalg.norm(base_lin_vel[:2]) < 0.30 and box_pos[2] >= BOX_REST_Z + 0.01:
                self.stage = 3; self.stage_steps = 0; self.s3_released = False
                self.handoff_total = 12; self.handoff_blend = 12
                self.filtered_actions[:] = 0.0; self.last_filtered_actions[:] = 0.0
        elif self.stage == 3:
            xy_err = float(np.linalg.norm(box_pos[:2] - self.goal_b_pos[:2]))
            # Table B top is 52 x 72 cm; box resting squarely on target pad (<= 25 cm -> >= 11 cm inside table) & upright & stationary!
            box_on_b = (BOX_REST_Z - 0.025 <= box_pos[2] <= BOX_REST_Z + 0.035) and (xy_err < 0.25) and (box_up_z > 0.90)
            box_still = float(np.linalg.norm(box_vel)) < 0.12
            if box_on_b and box_still and hand_span_y >= 0.38:
                self.place_hold_steps += 1
                if self.place_hold_steps >= 12:
                    self.succeeded = True
            else:
                self.place_hold_steps = 0

        return {
            "stage": self.stage,
            "succeeded": self.succeeded,
            "box_pos": box_pos.copy(),
            "box_up_z": box_up_z,
            "hand_span_y": hand_span_y,
            "pelvis_pos": pelvis_pos.copy(),
            "goal_xy_err": float(np.linalg.norm(box_pos[:2] - self.goal_b_pos[:2])),
            "robot_fell": (pelvis_pos[2] < 0.42) or (proj_grav[2] > -0.52),
            "box_dropped": box_pos[2] < 0.56,
        }


def overlay_hoi_hud(
    rgb: np.ndarray,
    t_s: float,
    stage: int,
    succeeded: bool,
    box_z: float,
    hand_span_y: float,
    goal_err_cm: float,
    nl_prompt: str = "",
    push_label: str = "",
) -> np.ndarray:
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img, "RGBA")
    w, _ = img.size
    box_h = 98 if nl_prompt else 72
    draw.rectangle([10, 8, w - 10, box_h], fill=(15, 23, 42, 198))
    f_title, f_sub = _get_hud_fonts()
    st_idx = 4 if succeeded else min(stage, 3)
    st_col = (74, 222, 128, 255) if succeeded else (96, 165, 250, 255)
    draw.text((20, 14), f"Week 8 Physical HOI Pick-Carry-Place (HUMOTO + G1 23-DoF)  |  {STAGE_NAMES_ZH[st_idx]}", fill=st_col, font=f_title)
    draw.text(
        (20, 42),
        f"t={t_s:5.2f}s   Box Z={box_z:.3f}m (Table 0.72m)   Palm Span={hand_span_y*100:4.1f}cm   To Goal B={goal_err_cm:5.1f}cm",
        fill=(226, 232, 240, 255),
        font=f_sub,
    )
    if nl_prompt:
        draw.text((20, 68), f"指令: {nl_prompt}", fill=(253, 224, 71, 255), font=f_sub)
    if push_label:
        draw.rectangle([w - 230, box_h + 8, w - 10, box_h + 38], fill=(220, 38, 38, 220))
        draw.text((w - 218, box_h + 15), push_label, fill=(255, 255, 255, 255), font=f_sub)
    return np.asarray(img)


def run_benchmark_and_showcase(
    model: mujoco.MjModel,
    ctrl: HOIPickCarryPlaceController,
    out_dir: Path,
) -> dict:
    """Run 10 diverse Mac MuJoCo 4.1 zero-shot End-to-End Pick-Carry-Place trials + render HD showcase."""
    data = mujoco.MjData(model)
    trials_cfg = [
        (0.85, 1.80, 1.25, 0.00, 0.00, False),
        (-0.85, 1.80, 1.25, 0.00, 0.00, False),
        (0.92, 1.70, 1.25, 0.00, 0.00, False),
        (-0.92, 1.70, 1.25, 0.00, 0.00, False),
        (1.05, 1.85, 1.25, 0.00, 0.00, False),
        (-1.05, 1.85, 1.25, 0.00, 0.00, False),
        (1.12, 1.95, 1.25, 0.00, 0.00, False),
        (-1.12, 1.95, 1.25, 0.00, 0.00, False),
        (0.95, 1.85, 1.25, 0.00, 0.00, True),   # Trial 9: +30 N mid-carry lateral push!
        (-0.95, 1.85, 1.25, 0.00, 0.00, True),  # Trial 10: -30 N mid-carry lateral push!
    ]

    trial_results = []
    for t_idx, (ang, dab, sda, slat, syaw, with_push) in enumerate(trials_cfg, 1):
        ctrl.setup_scene(data, rel_angle_rad=ang, dist_ab=dab, start_dist_a=sda, start_lat=slat, start_yaw_jit=syaw)
        max_stage = 0
        max_box_z = 0.0
        push_done = False
        push_rem = 0
        final_err_cm = 999.0
        comp_s = -1.0
        fell = False
        dropped = False
        last_lf = data.xpos[ctrl.lf_bid, :2].copy()
        last_rf = data.xpos[ctrl.rf_bid, :2].copy()
        slips = []

        for step_i in range(950):
            info = ctrl.step_control(data)
            data.xfrc_applied[:] = 0.0
            if with_push and info["stage"] == 2 and (not push_done) and ctrl.stage_steps >= 100:
                push_done = True
                push_rem = 10
            if push_rem > 0:
                sgn = 1.0 if ang > 0 else -1.0
                data.xfrc_applied[ctrl.pelvis_bid, 0:3] = [0.0, sgn * 30.0, 0.0]
                push_rem -= 1

            for _ in range(4):
                mujoco.mj_step(model, data)

            lf_v = float(np.linalg.norm((data.xpos[ctrl.lf_bid, :2] - last_lf) / 0.02))
            rf_v = float(np.linalg.norm((data.xpos[ctrl.rf_bid, :2] - last_rf) / 0.02))
            last_lf = data.xpos[ctrl.lf_bid, :2].copy()
            last_rf = data.xpos[ctrl.rf_bid, :2].copy()
            st_l = 1.0 if data.xpos[ctrl.lf_bid, 2] < 0.052 else 0.0
            st_r = 1.0 if data.xpos[ctrl.rf_bid, 2] < 0.052 else 0.0
            slips.append((lf_v * st_l + rf_v * st_r) / max(1.0, st_l + st_r))

            max_stage = max(max_stage, info["stage"])
            max_box_z = max(max_box_z, float(info["box_pos"][2]))
            final_err_cm = info["goal_xy_err"] * 100.0
            if info["robot_fell"]:
                fell = True; break
            if info["box_dropped"]:
                dropped = True; break
            if info["succeeded"]:
                comp_s = round(step_i * 0.02, 2)
                break

        res = {
            "trial": t_idx,
            "table_b_angle_deg": round(math.degrees(ang), 1),
            "dist_ab_m": dab,
            "mid_carry_push_30N": with_push,
            "reached_s1_approach": max_stage >= 1 or ctrl.succeeded,
            "reached_s2_lifted": max_stage >= 2 or ctrl.succeeded,
            "reached_s3_carried": max_stage >= 3 or ctrl.succeeded,
            "succeeded_full_pcp": bool(ctrl.succeeded),
            "fell": fell,
            "box_dropped": dropped,
            "max_box_lift_z_m": round(max_box_z, 3),
            "final_goal_xy_err_cm": round(final_err_cm, 2),
            "stance_slip_mps": round(float(np.mean(slips)), 3),
            "completion_s": comp_s,
        }
        trial_results.append(res)
        print(
            f"  [Trial {t_idx:2d}] ang={res['table_b_angle_deg']:+5.1f}deg push={str(with_push):5s} "
            f"S1={int(res['reached_s1_approach'])} S2={int(res['reached_s2_lifted'])} "
            f"S3={int(res['reached_s3_carried'])} SUCC={int(res['succeeded_full_pcp'])} "
            f"liftZ={res['max_box_lift_z_m']:.3f}m err={res['final_goal_xy_err_cm']:4.1f}cm t={comp_s}s",
            flush=True,
        )

    # Render HD Showcase video on Trial 9 (angle=+54 deg, 1.85 m, WITH +30 N mid-carry push!)
    nl_prompt = "把A桌上的物理箱子自主搬运到B桌绿色目标区（途中抗 +30 N 侧向推搡）"
    ctrl.setup_scene(data, rel_angle_rad=0.95, dist_ab=1.85, start_dist_a=1.25, start_lat=0.0, start_yaw_jit=0.0)
    renderer = mujoco.Renderer(model, height=540, width=840)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = ctrl.pelvis_bid
    cam.distance = 2.85
    cam.elevation = -20.0
    cam.azimuth = 132.0

    frames = []
    shots: list[tuple[str, np.ndarray]] = []
    captured_tags: set[str] = set()
    ts_l, bz_l, span_l, stage_l, rob_xy_l, box_xy_l = [], [], [], [], [], []
    push_done, push_rem = False, 0
    post_succ_steps = 0

    for step_i in range(900):
        t_s = step_i * 0.02
        info = ctrl.step_control(data)
        data.xfrc_applied[:] = 0.0
        push_lab = ""
        if info["stage"] == 2 and (not push_done) and ctrl.stage_steps >= 100:
            push_done = True
            push_rem = 10
        if push_rem > 0:
            data.xfrc_applied[ctrl.pelvis_bid, 0:3] = [0.0, 30.0, 0.0]
            push_lab = "MID-CARRY PUSH +30 N"
            push_rem -= 1

        for _ in range(4):
            mujoco.mj_step(model, data)

        ts_l.append(t_s)
        bz_l.append(float(info["box_pos"][2]))
        span_l.append(float(info["hand_span_y"]) * 100.0)
        stage_l.append(4 if info["succeeded"] else info["stage"])
        rob_xy_l.append(info["pelvis_pos"][:2].copy())
        box_xy_l.append(info["box_pos"][:2].copy())

        if step_i % 2 == 0:
            cam.azimuth = 128.0 + 18.0 * math.sin(0.22 * t_s)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            hud = overlay_hoi_hud(
                rgb, t_s, info["stage"], info["succeeded"],
                float(info["box_pos"][2]), float(info["hand_span_y"]), info["goal_xy_err"] * 100.0,
                nl_prompt=nl_prompt, push_label=push_lab,
            )
            frames.append(hud)

            # Capture 8 key storyboard moments
            if "s0" not in captured_tags and step_i >= 24:
                captured_tags.add("s0"); shots.append((f"1. Approach Table A (t={t_s:.1f}s)", hud))
            elif "s1_clamp" not in captured_tags and info["stage"] == 1:
                captured_tags.add("s1_clamp"); shots.append((f"2. Reach & Clamp Box (t={t_s:.1f}s)", hud))
            elif "s1_lift" not in captured_tags and info["stage"] == 1 and info["box_pos"][2] > BOX_REST_Z + 0.09:
                captured_tags.add("s1_lift"); shots.append((f"3. Physical Lift Off A (t={t_s:.1f}s)", hud))
            elif "s2_turn" not in captured_tags and info["stage"] == 2:
                captured_tags.add("s2_turn"); shots.append((f"4. Turn & Carry (HUMOTO, t={t_s:.1f}s)", hud))
            elif "s2_push" not in captured_tags and push_lab:
                captured_tags.add("s2_push"); shots.append((f"5. Mid-Carry +30N Push (t={t_s:.1f}s)", hud))
            elif "s2_arr" not in captured_tags and info["stage"] == 2 and info["goal_xy_err"] < 0.45:
                captured_tags.add("s2_arr"); shots.append((f"6. Arrive at Table B (t={t_s:.1f}s)", hud))
            elif "s3_place" not in captured_tags and info["stage"] == 3 and info["box_pos"][2] < BOX_REST_Z + 0.04:
                captured_tags.add("s3_place"); shots.append((f"7. Lower onto Table B (t={t_s:.1f}s)", hud))
            elif "s3_done" not in captured_tags and info["succeeded"]:
                captured_tags.add("s3_done"); shots.append((f"8. Released & Complete! (t={t_s:.1f}s)", hud))

        if info["succeeded"]:
            post_succ_steps += 1
            if post_succ_steps >= 45:
                break
        if info["robot_fell"] or info["box_dropped"]:
            break

    renderer.close()
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "g1_23dof_hoi_pcp_showcase.mp4"
    gif_path = out_dir / "g1_23dof_hoi_pcp_showcase.gif"
    imageio.mimsave(str(mp4_path), frames, fps=25, macro_block_size=None)
    gif_frames = [np.asarray(Image.fromarray(f).resize((420, 270), Image.Resampling.BILINEAR)) for f in frames[::4]]
    imageio.mimsave(str(gif_path), gif_frames, fps=6.25, loop=0)

    # 8-frame Storyboard Filmstrip
    if shots:
        cols = min(4, len(shots))
        rows = max(1, math.ceil(len(shots) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.0, rows * 2.9), dpi=130)
        axes = np.atleast_2d(axes)
        for i in range(rows * cols):
            ax = axes[i // cols, i % cols]
            if i < len(shots):
                ax.imshow(shots[i][1])
                ax.set_title(shots[i][0], fontsize=9.5, fontweight="bold")
            ax.axis("off")
        fig.suptitle(
            "Week 8: Autonomous Real-Physics Pick-Carry-Place HOI on Unitree G1 23-DoF (HUMOTO + MuJoCo 4.1)\n"
            f"Zero Fake Welds — Bilateral Rubber-Palm Friction Grasp + Mid-Carry +30N Push Recovery | Success={ctrl.succeeded}",
            fontsize=11,
            fontweight="bold",
        )
        plt.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(str(out_dir / "g1_23dof_hoi_pcp_filmstrip.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)

    # 4-Panel Telemetry & 10-Trial Funnel Chart
    fig, axs = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=130)
    axs[0, 0].plot(ts_l, bz_l, color="#d97706", lw=2.0, label="Physical Box Center Z (m)")
    axs[0, 0].axhline(TABLE_TOP_Z, color="#64748b", ls=":", lw=1.2, label="Table Top Surface (0.72 m)")
    axs[0, 0].axhline(BOX_REST_Z, color="#0ea5e9", ls="--", lw=1.2, label="Box Rest Z on Table (0.81 m)")
    axs[0, 0].axhline(BOX_CARRY_Z, color="#10b981", ls="--", lw=1.2, label="HUMOTO Chest-Carry Target (0.965 m)")
    axs[0, 0].set_title("Physical Box Height Trajectory (Lift Off A -> Aerial Carry -> Place On B)", fontsize=9.5)
    axs[0, 0].set_xlabel("Time (s)"); axs[0, 0].set_ylabel("Box Z (m)")
    axs[0, 0].legend(fontsize=8); axs[0, 0].grid(alpha=0.3)

    axs[0, 1].plot(ts_l, span_l, color="#2563eb", lw=2.0, label="Bilateral Palm Span Y (cm)")
    axs[0, 1].axhline(24.0, color="#ef4444", ls="--", lw=1.2, label="Physical Box Width (24.0 cm)")
    axs[0, 1].axhline(39.0, color="#10b981", ls=":", lw=1.2, label="Clean Release Threshold (39.0 cm)")
    axs[0, 1].set_title("Bilateral Rubber-Palm Clamping & Clean Release Span", fontsize=9.5)
    axs[0, 1].set_xlabel("Time (s)"); axs[0, 1].set_ylabel("Palm Span (cm)")
    axs[0, 1].legend(fontsize=8); axs[0, 1].grid(alpha=0.3)

    rxy = np.array(rob_xy_l)
    bxy = np.array(box_xy_l)
    axs[1, 0].plot(rxy[:, 0], rxy[:, 1], color="#2563eb", lw=2.0, label="G1 Pelvis XY")
    axs[1, 0].plot(bxy[:, 0], bxy[:, 1], color="#d97706", lw=2.0, ls="--", label="Physical Box XY")
    axs[1, 0].scatter([ctrl.table_a_pos[0]], [ctrl.table_a_pos[1]], s=180, marker="s", color="#3b82f6", label="Table A (Source)")
    axs[1, 0].scatter([ctrl.table_b_pos[0]], [ctrl.table_b_pos[1]], s=180, marker="s", color="#10b981", label="Table B (Target)")
    axs[1, 0].set_aspect("equal", adjustable="datalim")
    axs[1, 0].set_title("Top-Down Navigation & Object Transport Path (A -> B)", fontsize=9.5)
    axs[1, 0].set_xlabel("World X (m)"); axs[1, 0].set_ylabel("World Y (m)")
    axs[1, 0].legend(fontsize=8); axs[1, 0].grid(alpha=0.3)

    funnel_labels = ["S0: Approach A", "S1: Physical Lift", "S2: Carry to B", "S3: Place & Release"]
    funnel_vals = [
        100.0 * np.mean([r["reached_s1_approach"] for r in trial_results]),
        100.0 * np.mean([r["reached_s2_lifted"] for r in trial_results]),
        100.0 * np.mean([r["reached_s3_carried"] for r in trial_results]),
        100.0 * np.mean([r["succeeded_full_pcp"] for r in trial_results]),
    ]
    bars = axs[1, 1].bar(funnel_labels, funnel_vals, color=["#3b82f6", "#f59e0b", "#8b5cf6", "#10b981"], alpha=0.90)
    for b, v in zip(bars, funnel_vals):
        axs[1, 1].text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", fontweight="bold", fontsize=9.5)
    axs[1, 1].set_ylim(0, 115)
    axs[1, 1].set_ylabel("Zero-Shot Success Rate (%)")
    axs[1, 1].set_title("Mac MuJoCo 4.1 Zero-Shot 10-Trial Funnel (incl. 2x 30N Mid-Carry Pushes)", fontsize=9.5)
    axs[1, 1].grid(axis="y", alpha=0.3)

    fig.suptitle(
        f"Week 8 Mac MuJoCo 4.1 Zero-Shot Physical HOI Verification — Full Pick-Carry-Place Success: {funnel_vals[3]:.0f}% "
        f"({sum(r['succeeded_full_pcp'] for r in trial_results)}/10)",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(str(out_dir / "g1_23dof_hoi_pcp_telemetry.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "num_trials": len(trial_results),
        "s0_approach_rate": round(funnel_vals[0] / 100.0, 4),
        "s1_pick_lift_rate": round(funnel_vals[1] / 100.0, 4),
        "s2_carry_arrive_rate": round(funnel_vals[2] / 100.0, 4),
        "s3_full_pick_carry_place_success_rate": round(funnel_vals[3] / 100.0, 4),
        "mean_max_box_lift_z_m": round(float(np.mean([r["max_box_lift_z_m"] for r in trial_results])), 3),
        "mean_final_goal_xy_err_cm": round(float(np.mean([r["final_goal_xy_err_cm"] for r in trial_results if r["succeeded_full_pcp"]] or [99.0])), 2),
        "mean_stance_slip_mps": round(float(np.mean([r["stance_slip_mps"] for r in trial_results])), 3),
        "trials": trial_results,
    }
    (out_dir / "g1_23dof_hoi_pcp_mac_eval.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[Mac Week 8 HOI DONE] Summary -> {out_dir / 'g1_23dof_hoi_pcp_mac_eval.json'}", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "trials"}, indent=2, ensure_ascii=False), flush=True)
    return summary


def run_interactive_viewer(
    model: mujoco.MjModel,
    ctrl: HOIPickCarryPlaceController,
    w7_onnx: Path | None,
    motion_lib: Path,
    enable_nl: bool = True,
) -> None:
    import mujoco.viewer as mj_viewer

    data = mujoco.MjData(model)
    ctrl.setup_scene(data, rel_angle_rad=0.95, dist_ab=1.85, start_dist_a=1.25)

    # Optional Week 7 v2 Universal Tracker co-loaded for hybrid expressive + physical HOI NL control!
    w7_sess = None
    w7_player = None
    if w7_onnx is not None and w7_onnx.exists():
        w7_sess = ort.InferenceSession(str(w7_onnx), providers=["CPUExecutionProvider"])
        w7_player = SynchronousMotionPlayerV2(motion_lib)
        w7_player.set_clip("ai4anim_idle", smooth=False)

    print("\n================ Week 8 Physical HOI + Week 7 v2 Hybrid Interactive Viewer ================")
    print("  [G] Start autonomous Pick-Carry-Place (Table A -> Table B)")
    print("  [H] Reverse task (carry box from Table B back to Table A!)")
    print("  [N] Randomize Table B layout & reset box on Table A")
    print("  [P/O/K/I] Apply ±35 N torso push  |  [R] Reset  |  Ctrl+Drag mouse")
    if enable_nl:
        print("\n  [双模自然语言控制已开启!] 直接输入中英文指令，例如：")
        print("    > 把箱子从A桌搬到B桌")
        print("    > 把箱子搬回A桌")
        print("    > 先挥手打招呼，再把箱子搬到B桌，最后打一段太极")
        print("    > Move the box from table A to table B then wave hello")
    print("===========================================================================================\n", flush=True)

    task_q: queue.Queue[list[tuple[str, object]]] = queue.Queue()
    stop_evt = threading.Event()

    def _parse_hybrid_nl(text: str) -> list[tuple[str, object]]:
        clauses = [c.strip() for c in re.split(r"[，,。;；!！\n]|然后|接着|再|最后|\bthen\b", text) if c.strip()]
        out: list[tuple[str, object]] = []
        for cl in clauses:
            low = cl.lower()
            if any(k in low for k in ["搬回", "放回a", "back to a", "b桌搬到a", "b to a"]):
                out.append(("HOI_REVERSE", None))
            elif any(k in low for k in ["箱子", "搬到", "搬运", "拿", "抓", "box", "carry", "pick", "table b", "b桌"]):
                out.append(("HOI_PICK_CARRY_PLACE", None))
            elif w7_player is not None:
                steps = parse_natural_language_command(cl, w7_player.names, current_speed=0.0)
                for st in steps:
                    out.append(("W7_SKILL", st))
        return out

    if enable_nl:
        def _nl_loop():
            while not stop_evt.is_set():
                try:
                    line = input("HOI指令 > ").strip()
                except EOFError:
                    break
                if not line:
                    continue
                if line.lower() in ("quit", "exit", "q"):
                    stop_evt.set(); break
                plan = _parse_hybrid_nl(line)
                if plan:
                    print("  [任务规划]:", [(k, v.clip_name if isinstance(v, SkillStep) else "") for k, v in plan], flush=True)
                    task_q.put(plan)
                else:
                    print("  [未识别指令] 请尝试: 把箱子从A桌搬到B桌 / 挥手打招呼 / 打一段太极", flush=True)
        threading.Thread(target=_nl_loop, daemon=True).start()

    state = {
        "mode": "HOI",
        "queue": [],
        "w7_rem": 0,
        "w7_filt": np.zeros(23, dtype=np.float32),
        "w7_last_filt": np.zeros(23, dtype=np.float32),
        "push_vec": np.zeros(3),
        "push_rem": 0,
    }

    def key_cb(keycode: int) -> None:
        if keycode == ord("G"):
            state["mode"] = "HOI"; ctrl.stage = 0; ctrl.succeeded = False
            print("  [Key G] Autonomous Pick-Carry-Place (Table A -> Table B) started!", flush=True)
        elif keycode == ord("H"):
            state["mode"] = "HOI"; ctrl.swap_source_and_target()
            print("  [Key H] Reversed task! Carrying box back to other table!", flush=True)
        elif keycode == ord("N"):
            ang = float(np.random.choice([-1.0, 1.0]) * np.random.uniform(0.7, 1.35))
            dab = float(np.random.uniform(1.60, 2.10))
            ctrl.setup_scene(data, rel_angle_rad=ang, dist_ab=dab, start_dist_a=1.25)
            state["mode"] = "HOI"
            print(f"  [Key N] Randomized Table B: angle={math.degrees(ang):+.1f} deg, dist={dab:.2f} m", flush=True)
        elif keycode == ord("R"):
            ctrl.setup_scene(data, rel_angle_rad=0.95, dist_ab=1.85, start_dist_a=1.25)
            state["mode"] = "HOI"
            print("  [Key R] Scene reset.", flush=True)
        elif keycode in (ord("P"), ord("O"), ord("K"), ord("I")):
            fmap = {ord("P"): [0, 35, 0], ord("O"): [0, -35, 0], ord("K"): [35, 0, 0], ord("I"): [-35, 0, 0]}
            state["push_vec"] = np.array(fmap[keycode], dtype=np.float64)
            state["push_rem"] = 10
            print(f"  [Push] Applying {state['push_vec'].tolist()} N!", flush=True)

    with mj_viewer.launch_passive(model, data, key_callback=key_cb) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = ctrl.pelvis_bid
        viewer.cam.distance = 3.0
        viewer.cam.elevation = -20.0
        viewer.cam.azimuth = 132.0

        while viewer.is_running() and not stop_evt.is_set():
            t0 = time.perf_counter()
            while not task_q.empty():
                state["queue"] = task_q.get_nowait()
                # Pop first item immediately
                kind, payload = state["queue"].pop(0)
                if kind == "HOI_PICK_CARRY_PLACE":
                    state["mode"] = "HOI"; ctrl.stage = 0; ctrl.succeeded = False
                elif kind == "HOI_REVERSE":
                    state["mode"] = "HOI"; ctrl.swap_source_and_target()
                elif kind == "W7_SKILL" and w7_player is not None:
                    state["mode"] = "W7"
                    w7_player.set_clip(payload.clip_name, smooth=True)
                    state["w7_rem"] = max(25, int(round(payload.duration_s / 0.02)))

            if state["mode"] == "HOI":
                info = ctrl.step_control(data)
                if info["succeeded"] and state["queue"]:
                    kind, payload = state["queue"].pop(0)
                    if kind == "W7_SKILL" and w7_player is not None:
                        state["mode"] = "W7"
                        w7_player.set_clip(payload.clip_name, smooth=True)
                        state["w7_rem"] = max(25, int(round(payload.duration_s / 0.02)))
                    elif kind == "HOI_REVERSE":
                        ctrl.swap_source_and_target()
            elif state["mode"] == "W7" and w7_sess is not None and w7_player is not None:
                obs_w7, ref_w7 = build_obs_113_v2(data, w7_player, state["w7_filt"])
                act = np.clip(w7_sess.run(None, {w7_sess.get_inputs()[0].name: obs_w7[None, :]})[0][0], -CLIP_ACTIONS_W7V2, CLIP_ACTIONS_W7V2).astype(np.float32)
                state["w7_filt"] = ACTION_EMA_ALPHA_W7V2 * act + (1.0 - ACTION_EMA_ALPHA_W7V2) * state["w7_last_filt"]
                data.ctrl[:] = np.clip(ref_w7["q"] + state["w7_last_filt"] * G1_UNIVERSAL_V2_ACTION_SCALE, ctrl.ctrl_lo, ctrl.ctrl_hi)
                state["w7_last_filt"] = state["w7_filt"].copy()
                if w7_player.advance():
                    w7_player.set_clip(w7_player.clip_id, smooth=True)
                state["w7_rem"] -= 1
                if state["w7_rem"] <= 0:
                    if state["queue"]:
                        kind, payload = state["queue"].pop(0)
                        if kind == "HOI_PICK_CARRY_PLACE":
                            state["mode"] = "HOI"; ctrl.stage = 0; ctrl.succeeded = False
                        elif kind == "HOI_REVERSE":
                            state["mode"] = "HOI"; ctrl.swap_source_and_target()
                        elif kind == "W7_SKILL":
                            w7_player.set_clip(payload.clip_name, smooth=True)
                            state["w7_rem"] = max(25, int(round(payload.duration_s / 0.02)))
                    else:
                        w7_player.set_clip("ai4anim_idle", smooth=True)
                        state["w7_rem"] = 99999

            data.xfrc_applied[:] = 0.0
            if state["push_rem"] > 0:
                data.xfrc_applied[ctrl.pelvis_bid, 0:3] = state["push_vec"]
                state["push_rem"] -= 1

            for _ in range(4):
                mujoco.mj_step(model, data)

            viewer.sync()
            dt = time.perf_counter() - t0
            if dt < 0.02:
                time.sleep(0.02 - dt)

    stop_evt.set()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--loco_onnx", default=str(REPO_ROOT / "checkpoints/g1_23dof_humanlike_v2_locomanip_mjwarp.onnx"))
    parser.add_argument("--manip_onnx", default=str(REPO_ROOT / "checkpoints/g1_23dof_hoi_pick_place_mjwarp.onnx"))
    parser.add_argument("--w7_onnx", default=str(REPO_ROOT / "checkpoints/g1_23dof_universal_tracker_v2_mjwarp.onnx"))
    parser.add_argument("--gait_bank", default=str(REPO_ROOT / "motion_prior/g1_ai4anim_gait_bank_v2.npz"))
    parser.add_argument("--motion_lib", default=str(REPO_ROOT / "motion_library/g1_universal_motion_lib_v2.npz"))
    parser.add_argument("--humoto_priors", default=str(REPO_ROOT / "motion_library/g1_humoto_hoi_priors.npz"))
    parser.add_argument("--mjcf", default=str(REPO_ROOT / "assets_robots/g1_description/g1_23dof.xml"))
    parser.add_argument("--out_dir", default=str(REPO_ROOT / "assets"))
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--nl", action="store_true")
    args = parser.parse_args()

    model, _ = build_g1_hoi_mjcf_model(args.mjcf, visual_studio=True)
    ctrl = HOIPickCarryPlaceController(model, args.gait_bank, args.humoto_priors, args.loco_onnx, args.manip_onnx)

    if args.viewer:
        run_interactive_viewer(model, ctrl, Path(args.w7_onnx), Path(args.motion_lib), enable_nl=(args.nl or True))
        return

    run_benchmark_and_showcase(model, ctrl, Path(args.out_dir))


if __name__ == "__main__":
    main()
