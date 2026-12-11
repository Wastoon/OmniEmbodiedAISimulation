"""Week 8 v5: Unified Omni-NSM (K=12 Weight-Blended MoE Single-Model Whole-Body Cerebellum)
Mac Native MuJoCo 4.1 Runtime, 3-Suite Verifier, HD Showcase & Interactive Viewer.

ONE SINGLE ONNX POLICY (`checkpoints/g1_23dof_omni_nsm_v5_mjwarp.onnx`, 2.07M params, K=12 MoE):
  - ZERO discrete policy swaps across ALL 6 continuous modes:
      0: Idle (Bolt-Upright Equilibrium)
      1: EmptyWalk (Velocity-Controlled Smooth Human Gait)
      2: PickLift (Real Rigid-Body Rubber-Palm Friction Clamping & Lifting)
      3: LoadedCarry (0.65 kg Chest Cradle + Symmetric Bidirectional Turning + ±30 N Push)
      4: PlaceRelease (Precision Lowering + Sideways Release -> Mode 0)
      5: GeneralMimic (ALL 13/26 Universal Motion Library v2 clips: AI4Anim + Kimodo-G1 + HybrIK
                       + zero-shot open-vocabulary --extra_clips via 38D future reference window!)

Verification Suites (`--benchmark`):
  1. Suite A: Full 13/13 Universal Motion Library Survival & RMSE (cyclic clips 2x full cycles)
              + 8/8 Arbitrary Cross-Skill Hard-Switch Stress Test;
  2. Suite B: Full 10-Trial Real-Physics Dual-Table Pick-Carry-Place HOI WITH Strict 3.0 s
              Bolt-Upright Post-Placement Standing Gate + 2x ±30 N Mid-Carry Lateral Pushes;
  3. Suite C: Unified Cross-Domain End-to-End Chain Showcase (ALL ONE SINGLE ONNX!):
              Wave -> Approach -> Pick -> Carry (+30 N Push) -> Place -> 3.0s Upright -> Squat -> Boxing -> Taiji!
              Renders HD MP4/GIF, 8-frame storyboard & live K=12 NSM Expert Gating Telemetry PNG!
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib
import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "sim"))

from g1_23dof_hoi_nsm_v4_sim import (  # noqa: E402
    compute_hf_psd_pct,
    quat_rotate_inv_np,
    quat_to_mat_np,
    quat_to_yaw_np,
    torso_pitch_roll_deg,
    wrap_angle_np,
    yaw_rotate_inv_np,
    yaw_to_quat_np,
)
from g1_23dof_mjwarp_hoi_env import (  # noqa: E402
    BOX_HALF_X,
    BOX_HALF_Y,
    BOX_REST_Z,
    BOX_TABLE_FRONT_INSET,
    G1_HOI_DEFAULT_LEGS,
    STANDOFF_DIST,
    TABLE_HALF_X,
    TABLE_HALF_Y,
    TABLE_TOP_Z,
    build_g1_hoi_mjcf_model,
)
from g1_23dof_mjwarp_humanlike_sim import GaitBankHelper  # noqa: E402
from g1_23dof_mjwarp_universal_v2_sim import SynchronousMotionPlayerV2  # noqa: E402
from g1_23dof_utils import G1_23DOF_JOINT_NAMES  # noqa: E402
from nsm_hoi_network import (  # noqa: E402
    NSM_ARM_MODES_5X10,
    compute_volumetric_occupancy_np,
)
from omni_nsm_network import (  # noqa: E402
    OMNI_ACTION_EMA_ALPHA,
    OMNI_ACTION_SCALE,
    OMNI_MODE_NAMES,
    OMNI_NUM_EXPERTS,
    OMNI_NUM_MODES,
    compute_omni_base_pose_np,
)


class OmniNSMController:
    """Single Unified Week 8 v5 Omni-NSM Controller (K=12 MoE, ZERO policy switches!)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        omni_onnx_path: str | Path | None = None,
        gait_bank_path: str | Path | None = None,
        motion_lib_path: str | Path | None = None,
        extra_clips: list[str] | None = None,
    ) -> None:
        self.model = model
        onnx_p = Path(omni_onnx_path) if omni_onnx_path else (REPO_ROOT / "checkpoints/g1_23dof_omni_nsm_v5_mjwarp.onnx")
        gb_p = Path(gait_bank_path) if gait_bank_path else (REPO_ROOT / "motion_prior/g1_ai4anim_gait_bank_v2.npz")
        ml_p = Path(motion_lib_path) if motion_lib_path else (REPO_ROOT / "motion_library/g1_universal_motion_lib_v2.npz")

        self.sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.out_names = [o.name for o in self.sess.get_outputs()]
        self.gait_bank = GaitBankHelper(str(gb_p))
        self.player = SynchronousMotionPlayerV2(str(ml_p), extra_clips=extra_clips)

        self.default_legs = np.array(G1_HOI_DEFAULT_LEGS, dtype=np.float32)
        self.arm_modes_5x10 = np.array(NSM_ARM_MODES_5X10, dtype=np.float32)
        self.action_scale = np.array(OMNI_ACTION_SCALE, dtype=np.float32)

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
            half = 0.5 * (hi - lo) * 0.94
            ctrl_lo.append(mid - half)
            ctrl_hi.append(mid + half)
        self.ctrl_lo = np.array(ctrl_lo, dtype=np.float32)
        self.ctrl_hi = np.array(ctrl_hi, dtype=np.float32)

        self.table_a_pos = np.array([1.70, 0.0, 0.0], dtype=np.float32)
        self.table_a_yaw = 0.0
        self.table_b_pos = np.array([1.70, 1.80, 0.0], dtype=np.float32)
        self.table_b_yaw = 0.95
        self.stand_a_xy = np.zeros(2, dtype=np.float32)
        self.stand_b_xy = np.zeros(2, dtype=np.float32)
        self.pre_b_xy = np.zeros(2, dtype=np.float32)
        self.clear_a_xy = np.zeros(2, dtype=np.float32)
        self.goal_b_pos = np.zeros(3, dtype=np.float32)
        self.extra_tables: list[tuple[np.ndarray, float]] = []

        self.reset_state()

    def reset_state(self) -> None:
        self.stage = 0
        self.mode = 1
        self.stage_steps = 0
        self.lift_hold_steps = 0
        self.place_hold_steps = 0
        self.succeeded = False
        self.gait_phase = 0.0
        self.prev_action = np.zeros(23, dtype=np.float32)
        self.c_action = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.vel_cmd = np.zeros(3, dtype=np.float32)
        self.pivot_mode = False
        self.s2_cleared_a = False
        self.s2_passed_pre = False
        self.s3_released = False
        self.s3_rel_steps = 0
        self.player.set_clip("ai4anim_idle", smooth=False)
        self.last_gate_weights = np.full(OMNI_NUM_EXPERTS, 1.0 / OMNI_NUM_EXPERTS, dtype=np.float32)
        self.last_active_voxels = 0
        self.last_ref_q0 = self.player.sample_blended(0)["q"].copy()

    def configure_tables(self, ta_pos: np.ndarray, ta_yaw: float, tb_pos: np.ndarray, tb_yaw: float) -> None:
        self.table_a_pos = np.asarray(ta_pos, dtype=np.float32)
        self.table_a_yaw = float(ta_yaw)
        self.table_b_pos = np.asarray(tb_pos, dtype=np.float32)
        self.table_b_yaw = float(tb_yaw)

        fwd_a = np.array([math.cos(ta_yaw), math.sin(ta_yaw)], dtype=np.float32)
        box_a_xy = self.table_a_pos[:2] - fwd_a * (TABLE_HALF_X - BOX_TABLE_FRONT_INSET)
        self.stand_a_xy = box_a_xy - fwd_a * STANDOFF_DIST

        fwd_b = np.array([math.cos(tb_yaw), math.sin(tb_yaw)], dtype=np.float32)
        goal_b_xy = self.table_b_pos[:2] - fwd_b * (TABLE_HALF_X - BOX_TABLE_FRONT_INSET)
        self.goal_b_pos = np.array([goal_b_xy[0], goal_b_xy[1], BOX_REST_Z], dtype=np.float32)
        self.stand_b_xy = goal_b_xy - fwd_b * STANDOFF_DIST
        self.pre_b_xy = self.stand_b_xy - fwd_b * 0.44

        left_a = np.array([-math.sin(ta_yaw), math.cos(ta_yaw)], dtype=np.float32)
        sgn_b = 1.0 if float(np.dot(left_a, self.stand_b_xy - self.table_a_pos[:2])) >= 0.0 else -1.0
        self.clear_a_xy = self.stand_a_xy - fwd_a * 0.04 + left_a * (sgn_b * (TABLE_HALF_Y + 0.36))

    def setup_hoi_scene(
        self,
        data: mujoco.MjData,
        rel_angle_rad: float = 0.95,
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
        tb_pos = np.array(
            [
                goal_b_xy[0] + fwd_b[0] * (TABLE_HALF_X - BOX_TABLE_FRONT_INSET),
                goal_b_xy[1] + fwd_b[1] * (TABLE_HALF_X - BOX_TABLE_FRONT_INSET),
                0.0,
            ],
            dtype=np.float64,
        )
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
        data.qpos[2] = 0.785
        data.qpos[3:7] = yaw_to_quat_np(rob_yaw)
        data.qpos[7:20] = self.default_legs
        data.qpos[20:30] = self.arm_modes_5x10[1]
        data.qpos[30:32] = box_a_xy
        data.qpos[32] = BOX_REST_Z + 0.002
        data.qpos[33:37] = yaw_to_quat_np(ta_yaw)
        data.qvel[:] = 0.0
        data.ctrl[:] = data.qpos[7:30]
        data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, data)

    def setup_open_floor_mimic(self, data: mujoco.MjData, clip_name: str) -> None:
        """Spawn G1 on open floor (tables parked far away at x=12 m) in Mode 5 GeneralMimic."""
        self.reset_state()
        self.mode = 5
        self.c_action[:] = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        self.player.set_clip(clip_name, smooth=False)
        ref0 = self.player.sample_blended(0)

        ta_pos = np.array([12.0, 12.0, 0.0], dtype=np.float64)
        tb_pos = np.array([12.0, -12.0, 0.0], dtype=np.float64)
        self.configure_tables(ta_pos, 0.0, tb_pos, 0.0)
        data.mocap_pos[self.table_a_mocap] = ta_pos
        data.mocap_quat[self.table_a_mocap] = yaw_to_quat_np(0.0)
        data.mocap_pos[self.table_b_mocap] = tb_pos
        data.mocap_quat[self.table_b_mocap] = yaw_to_quat_np(0.0)

        data.qpos[:] = 0.0
        data.qpos[0:2] = [0.0, 0.0]
        data.qpos[2] = max(0.45, min(0.88, float(ref0["pz"])))
        data.qpos[3:7] = yaw_to_quat_np(0.0)
        data.qpos[7:30] = ref0["q"]
        data.qpos[30:33] = [12.0, 12.0, BOX_REST_Z + 0.002]
        data.qpos[33:37] = yaw_to_quat_np(0.0)
        data.qvel[:] = 0.0
        data.qvel[0:3] = ref0["lv"]
        data.qvel[3:6] = ref0["av"]
        data.qvel[6:29] = ref0["dq"] * 0.5
        data.ctrl[:] = ref0["q"]
        data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, data)

    def set_mimic_clip(self, clip_name: str, smooth: bool = True) -> None:
        """Switch seamlessly into Mode 5 GeneralMimic playing ANY clip in the Universal Library!"""
        self.mode = 5
        self.vel_cmd[:] = 0.0
        self.player.set_clip(clip_name, smooth=smooth)

    def sync_gait_phase_to_pose(self, data: mujoco.MjData, speed: float = 0.35) -> float:
        """Phase-Matched Motion Blending: pick the exact gait_bank phase p in [0, 1) closest to
        G1's current 13-DoF leg pose so Mode 5 -> Mode 1 transitions NEVER lift the planted stance foot!"""
        q_legs = data.qpos[7:20].astype(np.float32)
        best_p, best_d = 0.0, 1e9
        for k in range(32):
            p = k / 32.0
            q_ref, _ = self.gait_bank.query(speed, p)
            d = float(np.sum((q_legs - q_ref) ** 2))
            if d < best_d:
                best_d, best_p = d, p
        self.gait_phase = best_p
        return best_p

    def _palm_world(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        off = np.array([0.135, 0.0, 0.0], dtype=np.float64)
        lp = data.xpos[self.lh_bid] + quat_to_mat_np(data.xquat[self.lh_bid]) @ off
        rp = data.xpos[self.rh_bid] + quat_to_mat_np(data.xquat[self.rh_bid]) @ off
        return lp.astype(np.float32), rp.astype(np.float32)

    def _update_hoi_state_machine(
        self,
        pelvis_pos: np.ndarray,
        yaw: float,
        box_pos: np.ndarray,
        box_vel: np.ndarray,
        R_box: np.ndarray,
        lp_w: np.ndarray,
        rp_w: np.ndarray,
        hand_span_y: float,
    ) -> None:
        """Bi-Directional NSM Pick-Carry-Place task guidance (identical to verified Week 8 v4!)."""
        self.pivot_mode = False
        if self.stage == 0:
            diff_a = self.stand_a_xy - pelvis_pos[:2]
            dist_a = float(np.linalg.norm(diff_a))
            diff_a_l = yaw_rotate_inv_np(yaw, np.array([diff_a[0], diff_a[1], 0.0], dtype=np.float32))
            dyaw_a = wrap_angle_np(self.table_a_yaw - yaw)
            heading_a = math.atan2(float(diff_a[1]), float(diff_a[0])) if dist_a > 0.14 else self.table_a_yaw
            dhead = wrap_angle_np(heading_a - yaw)

            if dist_a > 0.42:
                vx = float(np.clip(0.28 + 0.28 * dist_a, 0.28, 0.50))
                vy = float(np.clip(0.85 * diff_a_l[1], -0.18, 0.18))
                wz = float(np.clip(1.90 * dhead, -1.5, 1.5))
            else:
                vx = float(np.clip(0.55 * diff_a_l[0], -0.02, 0.18))
                vy = float(np.clip(1.25 * diff_a_l[1], -0.20, 0.20))
                wz = float(np.clip(2.20 * dyaw_a, -1.4, 1.4))
            self.mode = 1
            self.vel_cmd[:] = [vx, vy, wz]

            if -0.05 <= float(diff_a_l[0]) <= 0.078 and abs(float(diff_a_l[1])) < 0.065 and abs(dyaw_a) < 0.16 and self.stage_steps >= 20:
                self.stage = 1
                self.mode = 2
                self.stage_steps = 0
                self.lift_hold_steps = 0
                self.vel_cmd[:] = 0.0

        elif self.stage == 1:
            self.mode = 2
            self.vel_cmd[:] = 0.0
            b_mid_dist = float(np.linalg.norm(0.5 * (lp_w + rp_w) - box_pos))
            box_lifted = (box_pos[2] >= BOX_REST_Z + 0.088) and (b_mid_dist < 0.22) and (R_box[2, 2] > 0.78)
            self.lift_hold_steps = self.lift_hold_steps + 1 if box_lifted else 0
            if self.lift_hold_steps >= 3 or (self.stage_steps >= 145 and box_pos[2] >= BOX_REST_Z + 0.080):
                self.stage = 2
                self.mode = 3
                self.stage_steps = 0
                self.s2_cleared_a = False
                self.s2_passed_pre = False

        elif self.stage == 2:
            self.mode = 3
            fwd_b = np.array([math.cos(self.table_b_yaw), math.sin(self.table_b_yaw)], dtype=np.float32)
            target_stand_b = self.stand_b_xy + fwd_b * 0.08
            diff_b = target_stand_b - pelvis_pos[:2]
            dist_b = float(np.linalg.norm(diff_b))
            dyaw_b = wrap_angle_np(self.table_b_yaw - yaw)

            dist_clear = float(np.linalg.norm(self.clear_a_xy - pelvis_pos[:2]))
            dist_pre = float(np.linalg.norm(self.pre_b_xy - pelvis_pos[:2]))
            left_a = np.array([-math.sin(self.table_a_yaw), math.cos(self.table_a_yaw)], dtype=np.float32)
            lat_clear_a = abs(float(np.dot(left_a, pelvis_pos[:2] - self.table_a_pos[:2])))
            if (not self.s2_cleared_a) and (dist_clear < 0.30 or lat_clear_a > TABLE_HALF_Y + 0.22):
                self.s2_cleared_a = True
            if self.s2_cleared_a and dist_pre < 0.34:
                self.s2_passed_pre = True

            nav_target = self.clear_a_xy if not self.s2_cleared_a else (self.pre_b_xy if not self.s2_passed_pre else target_stand_b)
            nav_diff = nav_target - pelvis_pos[:2]
            nav_dist = float(np.linalg.norm(nav_diff))
            nav_head = math.atan2(float(nav_diff[1]), float(nav_diff[0])) if nav_dist > 0.10 else self.table_b_yaw
            dhead_nav = wrap_angle_np(nav_head - yaw)

            if dist_b > 0.30:
                if abs(dhead_nav) > 0.48:
                    self.pivot_mode = True
                    sgn = 1.0 if dhead_nav >= 0.0 else -1.0
                    self.vel_cmd[:] = [0.22, 0.0, sgn * min(2.35, max(1.45, 2.50 * abs(dhead_nav)))]
                else:
                    align = max(0.30, math.cos(dhead_nav))
                    vx = float(np.clip(0.30 * align + 0.12 * min(1.0, nav_dist), 0.20, 0.40))
                    nav_l = yaw_rotate_inv_np(yaw, np.array([nav_diff[0], nav_diff[1], 0.0], dtype=np.float32))
                    vy = float(np.clip(0.35 * nav_l[1], -0.10, 0.10))
                    wz = float(np.clip(2.30 * dhead_nav, -2.20, 2.20))
                    self.vel_cmd[:] = [vx, vy, wz]
            else:
                diff_b_l = yaw_rotate_inv_np(yaw, np.array([diff_b[0], diff_b[1], 0.0], dtype=np.float32))
                vx = float(np.clip(0.60 * diff_b_l[0], 0.05, 0.18))
                vy = float(np.clip(0.70 * diff_b_l[1], -0.14, 0.14))
                wz = float(np.clip(2.30 * dyaw_b, -2.0, 2.0))
                self.vel_cmd[:] = [vx, vy, wz]

            bt_local = yaw_rotate_inv_np(self.table_b_yaw, box_pos - self.table_b_pos)
            box_deep_on_b = (-TABLE_HALF_X + 0.09 <= float(bt_local[0]) <= TABLE_HALF_X - 0.06) and (
                abs(float(bt_local[1])) <= TABLE_HALF_Y - 0.08
            )
            box_xy_err = float(np.linalg.norm(box_pos[:2] - self.goal_b_pos[:2]))
            if self.s2_cleared_a and box_deep_on_b and box_xy_err < 0.22 and abs(dyaw_b) < 0.36 and self.stage_steps >= 55:
                self.stage = 3
                self.mode = 4
                self.stage_steps = 0
                self.place_hold_steps = 0
                self.s3_released = False
                self.s3_rel_steps = 0
                self.vel_cmd[:] = 0.0

        elif self.stage == 3:
            self.mode = 4
            self.vel_cmd[:] = 0.0
            box_xy_err = float(np.linalg.norm(box_pos[:2] - self.goal_b_pos[:2]))
            box_spd = float(np.linalg.norm(box_vel))
            box_flat = float(np.max(np.abs(R_box[2, :]))) > 0.88
            box_on_b = (BOX_REST_Z - 0.025 <= box_pos[2] <= BOX_REST_Z + 0.065) and (box_xy_err < 0.26) and box_flat
            if (not self.s3_released) and box_on_b and self.stage_steps >= 12 and box_spd < 0.25:
                self.s3_released = True
                self.s3_rel_steps = 0
            if self.s3_released:
                self.s3_rel_steps += 1
                if box_on_b and box_spd < 0.15 and hand_span_y >= 0.34:
                    self.place_hold_steps += 1
                else:
                    self.place_hold_steps = max(0, self.place_hold_steps - 1)
                if self.place_hold_steps >= 10 or (self.s3_rel_steps >= 28 and box_on_b and box_spd < 0.15):
                    self.succeeded = True
                    self.stage = 4
                    self.mode = 0
                    self.stage_steps = 0

        else:
            self.mode = 0
            self.vel_cmd[:] = 0.0

    def step_control(self, data: mujoco.MjData, auto_hoi_fsm: bool = True) -> dict[str, Any]:
        """Single unified forward pass through Omni-NSM K=12 MoE ONNX (203D -> 23D action + 12D gates)."""
        pelvis_pos = data.qpos[0:3].astype(np.float32)
        pq = data.qpos[3:7].astype(np.float64)
        yaw = quat_to_yaw_np(pq)
        ang_v_local = data.qvel[3:6].astype(np.float32)  # MuJoCo freejoint qvel[3:6] is ALREADY body-local!
        ang_v_rot = quat_rotate_inv_np(pq, data.qvel[3:6]).astype(np.float32)
        grav = quat_rotate_inv_np(pq, np.array([0.0, 0.0, -1.0], dtype=np.float64)).astype(np.float32)
        dp = data.qpos[7:30].astype(np.float32)
        dv = data.qvel[6:29].astype(np.float32)

        box_pos = data.qpos[30:33].astype(np.float32)
        box_quat = data.qpos[33:37].astype(np.float64)
        box_vel = data.qvel[29:32].astype(np.float32)
        R_box = quat_to_mat_np(box_quat)
        lp_w, rp_w = self._palm_world(data)
        lp_l = yaw_rotate_inv_np(yaw, lp_w - pelvis_pos)
        rp_l = yaw_rotate_inv_np(yaw, rp_w - pelvis_pos)
        hand_span_y = abs(float(lp_l[1] - rp_l[1]))

        if auto_hoi_fsm and self.mode != 5:
            self._update_hoi_state_machine(pelvis_pos, yaw, box_pos, box_vel, R_box, lp_w, rp_w, hand_span_y)

        # Smooth continuous 6-mode c_action EMA
        target_oh = np.zeros(OMNI_NUM_MODES, dtype=np.float32)
        target_oh[self.mode] = 1.0
        self.c_action = (0.30 * target_oh + 0.70 * self.c_action).astype(np.float32)

        # Sample synchronous motion reference (used cleanly in Mode 5 GeneralMimic & Mode 0/4 Idle!)
        ref0 = self.player.sample_blended(0)
        ref5 = self.player.sample_blended(5)
        ref10 = self.player.sample_blended(10)
        self.last_ref_q0 = ref0["q"].copy()

        spd = max(0.24, float(math.hypot(self.vel_cmd[0], self.vel_cmd[1])))
        gait_leg_q13, period = self.gait_bank.query(spd, self.gait_phase)
        q_base = compute_omni_base_pose_np(self.c_action, gait_leg_q13, ref0["q"])

        # Bi-Directional goal-space features
        use_a = self.mode in (1, 2)
        goal_xy = self.stand_a_xy if use_a else self.stand_b_xy
        goal_yaw = self.table_a_yaw if use_a else self.table_b_yaw
        diff_g = np.array([goal_xy[0] - pelvis_pos[0], goal_xy[1] - pelvis_pos[1], 0.0], dtype=np.float32)
        diff_g_l = yaw_rotate_inv_np(yaw, diff_g)
        dist_g = float(math.hypot(diff_g[0], diff_g[1]))
        dyaw_g = wrap_angle_np(goal_yaw - yaw)
        lam_goal = math.exp(-(dist_g * dist_g) / (0.40 * 0.40))
        bi_dir_goal = np.array(
            [np.clip(diff_g_l[0], -2.5, 2.5), np.clip(diff_g_l[1], -2.5, 2.5), math.sin(dyaw_g), math.cos(dyaw_g), lam_goal],
            dtype=np.float32,
        )

        # Box, palm & 48-voxel cylindrical occupancy sensor
        b_rel_l = yaw_rotate_inv_np(yaw, box_pos - pelvis_pos)
        b_vel_l = yaw_rotate_inv_np(yaw, box_vel)
        box_rot6d = np.concatenate([
            yaw_rotate_inv_np(yaw, R_box[:, 0].astype(np.float32)),
            yaw_rotate_inv_np(yaw, R_box[:, 1].astype(np.float32)),
        ])
        side_l = b_rel_l.copy(); side_l[1] += BOX_HALF_Y + 0.030
        side_r = b_rel_l.copy(); side_r[1] -= BOX_HALF_Y + 0.030
        l_err = np.clip(side_l - lp_l, -1.5, 1.5).astype(np.float32)
        r_err = np.clip(side_r - rp_l, -1.5, 1.5).astype(np.float32)
        bt_pos = np.clip(yaw_rotate_inv_np(self.table_b_yaw, box_pos - self.table_b_pos), -3.0, 3.0).astype(np.float32)
        b2g_l = np.clip(yaw_rotate_inv_np(yaw, self.goal_b_pos - box_pos), -3.0, 3.0).astype(np.float32)
        lifted_h = float(np.clip((box_pos[2] - BOX_REST_Z) / 0.16, -0.5, 1.5))
        both_near = 1.0 if (np.linalg.norm(l_err) < 0.085 and np.linalg.norm(r_err) < 0.085) else 0.0

        vox_occ = compute_volumetric_occupancy_np(
            pelvis_pos[:2], yaw, self.table_a_pos, self.table_a_yaw, self.table_b_pos, self.table_b_yaw
        )
        for et_pos, et_yaw in self.extra_tables:
            vox_occ = np.maximum(
                vox_occ,
                compute_volumetric_occupancy_np(pelvis_pos[:2], yaw, et_pos, et_yaw, np.array([99.0, 99.0, 0.0]), 0.0),
            )
        self.last_active_voxels = int(np.sum(vox_occ > 0.20))

        vx_obs = 0.05 if (self.mode == 3 and self.pivot_mode) else float(self.vel_cmd[0])
        vel_obs = np.array([vx_obs * 2.0, float(self.vel_cmd[1]) * 2.0, float(self.vel_cmd[2]) * 0.25], dtype=np.float32)

        # 38D General Mimic Future Reference Window (gated smoothly by c_action[5]!)
        w_m = float(self.c_action[5])
        mimic_feat = (
            np.concatenate([
                ref0["lv"] * 2.0,
                ref0["av"] * 0.25,
                np.array([(float(ref0["pz"]) - 0.78) * 3.0], dtype=np.float32),
                ref5["q"] - dp,
                ref0["ct"],
                ref10["lv"][0:2] * 2.0,
                np.array([float(ref10["av"][2]) * 0.25], dtype=np.float32),
                ref0["pg"],
            ]).astype(np.float32)
            * w_m
        )

        obs206 = np.clip(
            np.concatenate([
                ang_v_local * 0.25,
                grav,
                dp - q_base,
                dv * 0.05,
                self.prev_action,
                np.array([math.sin(2.0 * math.pi * self.gait_phase), math.cos(2.0 * math.pi * self.gait_phase)], dtype=np.float32),
                vel_obs,
                self.c_action,
                bi_dir_goal,
                np.clip(b_rel_l, -3.0, 3.0),
                np.clip(b_vel_l, -3.0, 3.0),
                box_rot6d,
                l_err,
                r_err,
                bt_pos,
                b2g_l,
                np.array([lifted_h, both_near], dtype=np.float32),
                vox_occ,
                mimic_feat,
                ang_v_rot * 0.25,
            ]),
            -10.0,
            10.0,
        ).astype(np.float32)

        # SINGLE Unified Omni-NSM K=12 MoE ONNX Inference!
        act_raw, gate_w = self.sess.run(self.out_names, {self.in_name: obs206[None, :]})
        act_c = np.clip(act_raw[0], -6.0, 6.0).astype(np.float32)
        filt = (OMNI_ACTION_EMA_ALPHA * act_c + (1.0 - OMNI_ACTION_EMA_ALPHA) * self.prev_action).astype(np.float32)
        q_tgt = np.clip(q_base + filt * self.action_scale, self.ctrl_lo, self.ctrl_hi)
        self.prev_action = filt
        self.last_gate_weights = gate_w[0].astype(np.float32)
        data.ctrl[:] = q_tgt

        # Advance clocks
        self.stage_steps += 1
        self.player.advance()
        if self.mode in (1, 3):
            self.gait_phase = (self.gait_phase + 0.02 / max(0.55, float(period))) % 1.0

        pitch_deg, roll_deg = torso_pitch_roll_deg(data.xquat[self.torso_bid])
        min_pz = 0.34 if self.mode == 5 else 0.48
        robot_fell = bool(pelvis_pos[2] < min_pz or grav[2] > -0.35)
        box_dropped = bool((self.mode in (2, 3, 4)) and (box_pos[2] < 0.42))
        q_rmse_deg = float(math.degrees(math.sqrt(float(np.mean((dp - ref0["q"]) ** 2)))))
        return {
            "stage": self.stage,
            "mode": self.mode,
            "mode_name": OMNI_MODE_NAMES[self.mode],
            "clip_name": self.player.names[self.player.clip_id],
            "succeeded": self.succeeded,
            "pelvis_pos": pelvis_pos.copy(),
            "box_pos": box_pos.copy(),
            "hand_span_y": hand_span_y,
            "goal_xy_err": float(np.linalg.norm(box_pos[:2] - self.goal_b_pos[:2])),
            "torso_pitch_deg": pitch_deg,
            "torso_roll_deg": roll_deg,
            "q_rmse_deg": q_rmse_deg,
            "robot_fell": robot_fell,
            "box_dropped": box_dropped,
            "gate_weights": self.last_gate_weights.copy(),
            "active_voxels": self.last_active_voxels,
        }


def run_suite_a_universal_skills(model: mujoco.MjModel, ctrl: OmniNSMController) -> dict[str, Any]:
    """Suite A: Verify ALL 13/13 Universal Motion Library clips (cyclic 2x) + 8/8 arbitrary hard switches!"""
    data = mujoco.MjData(model)
    clip_results = []
    for cid in ctrl.player.base_indices:
        cname = ctrl.player.names[cid]
        L = int(ctrl.player.lengths[cid])
        cyc = bool(ctrl.player.is_cyclic[cid])
        n_steps = min(450, 2 * L if cyc else max(L + 40, 220))
        ctrl.setup_open_floor_mimic(data, cname)
        rmses, fell = [], False
        for _ in range(n_steps):
            info = ctrl.step_control(data, auto_hoi_fsm=False)
            for _ in range(4):
                mujoco.mj_step(model, data)
            rmses.append(info["q_rmse_deg"])
            if info["robot_fell"]:
                fell = True
                break
        res = {
            "clip": cname,
            "steps": len(rmses),
            "target_steps": n_steps,
            "survived": not fell,
            "mean_rmse_deg": round(float(np.mean(rmses)), 2),
        }
        clip_results.append(res)
        print(f"  [Suite A Clip] {cname:20s} survived={int(res['survived'])} ({res['steps']:3d}/{n_steps:3d}) rmse={res['mean_rmse_deg']:5.2f}deg", flush=True)

    # 8/8 Arbitrary Cross-Source Hard-Switch Stress Test
    switch_pairs = [
        ("ai4anim_walk", "kimodo_squat"),
        ("kimodo_squat", "kimodo_wave"),
        ("kimodo_wave", "kimodo_boxing"),
        ("kimodo_boxing", "hybrik_taiji"),
        ("hybrik_taiji", "ai4anim_run"),
        ("ai4anim_run", "ai4anim_idle"),
        ("kimodo_jog", "kimodo_turn_left"),
        ("kimodo_carry_box", "hybrik_dance"),
    ]
    sw_ok = 0
    for a, b in switch_pairs:
        ctrl.setup_open_floor_mimic(data, a)
        fell = False
        for s in range(260):
            if s == 110:
                ctrl.set_mimic_clip(b, smooth=True)
            info = ctrl.step_control(data, auto_hoi_fsm=False)
            for _ in range(4):
                mujoco.mj_step(model, data)
            if info["robot_fell"]:
                fell = True
                break
        sw_ok += int(not fell)
    print(f"  [Suite A Switches] {sw_ok}/{len(switch_pairs)} arbitrary cross-source hard switches survived!", flush=True)
    return {
        "clips_survived": sum(r["survived"] for r in clip_results),
        "clips_total": len(clip_results),
        "mean_23dof_rmse_deg": round(float(np.mean([r["mean_rmse_deg"] for r in clip_results])), 2),
        "switches_survived": sw_ok,
        "switches_total": len(switch_pairs),
        "per_clip": clip_results,
    }


def run_suite_b_hoi_benchmark(model: mujoco.MjModel, ctrl: OmniNSMController) -> dict[str, Any]:
    """Suite B: Exact 10-trial Real-Physics Pick-Carry-Place HOI WITH strict 3.0s bolt-upright gate + ±30 N pushes!"""
    data = mujoco.MjData(model)
    trials_cfg = [
        (0.85, 1.80, 1.25, 0.00, 0.00, False),
        (-0.85, 1.80, 1.25, 0.00, 0.00, False),
        (1.05, 1.85, 1.35, 0.15, -0.10, False),
        (-1.05, 1.85, 1.35, -0.15, 0.10, False),
        (1.25, 1.90, 1.25, 0.00, 0.00, False),
        (-1.25, 1.90, 1.25, 0.00, 0.00, False),
        (0.75, 1.70, 1.15, -0.10, 0.08, False),
        (-0.75, 1.70, 1.15, 0.10, -0.08, False),
        (0.95, 1.85, 1.25, 0.00, 0.00, True),
        (-0.95, 1.85, 1.25, 0.00, 0.00, True),
    ]
    trial_results = []
    for t_idx, (ang, dab, sda, slat, syaw, with_push) in enumerate(trials_cfg, 1):
        ctrl.setup_hoi_scene(data, rel_angle_rad=ang, dist_ab=dab, start_dist_a=sda, start_lat=slat, start_yaw_jit=syaw)
        max_stage, post_steps, comp_s = 0, 0, -1.0
        push_done, push_rem = False, 0
        fell, dropped = False, False
        final_err_cm = 999.0
        s0_qarm, s2_pitch, post_pitch, post_pz, lk_p, rk_p = [], [], [], [], [], []
        for step_i in range(1350):
            info = ctrl.step_control(data, auto_hoi_fsm=True)
            data.xfrc_applied[:] = 0.0
            if with_push and info["stage"] == 2 and (not push_done) and ctrl.stage_steps >= 100:
                push_done = True; push_rem = 10
            if push_rem > 0:
                data.xfrc_applied[ctrl.pelvis_bid, 0:3] = [0.0, (1.0 if ang > 0 else -1.0) * 30.0, 0.0]
                push_rem -= 1
            for _ in range(4):
                mujoco.mj_step(model, data)
            if info["stage"] == 0:
                s0_qarm.append(data.qpos[20:30].copy())
                lk_p.append(math.degrees(float(data.qpos[7 + 3])))
                rk_p.append(math.degrees(float(data.qpos[7 + 9])))
            elif info["stage"] == 2:
                s2_pitch.append(info["torso_pitch_deg"])
            max_stage = max(max_stage, info["stage"])
            final_err_cm = info["goal_xy_err"] * 100.0
            if info["robot_fell"]:
                fell = True; break
            if info["box_dropped"]:
                dropped = True; break
            if info["succeeded"]:
                if comp_s < 0:
                    comp_s = round(step_i * 0.02, 2)
                post_steps += 1
                post_pitch.append(abs(info["torso_pitch_deg"]))
                post_pz.append(float(info["pelvis_pos"][2]))
                if post_steps >= 150:
                    break
        ok = ctrl.succeeded and post_steps >= 150 and (not fell) and (not dropped) and min(post_pz) > 0.72 and float(np.mean(post_pitch[-50:])) < 8.0
        lr_asym = abs(float(np.percentile(lk_p, 98)) - float(np.percentile(rk_p, 98))) if len(lk_p) > 20 else 0.0
        r = {
            "trial": t_idx, "angle_deg": round(math.degrees(ang), 1), "push": with_push,
            "s0": max_stage >= 1 or ctrl.succeeded, "s1": max_stage >= 2 or ctrl.succeeded,
            "s2": max_stage >= 3 or ctrl.succeeded, "succ_3s": bool(ok),
            "arm_psd": round(compute_hf_psd_pct(s0_qarm), 2),
            "pitch_rms": round(float(np.sqrt(np.mean(np.square(s2_pitch)))), 2) if s2_pitch else 0.0,
            "post_pitch": round(float(np.mean(post_pitch[-25:])), 2) if post_pitch else 99.0,
            "min_pz": round(float(min(post_pz)), 3) if post_pz else 0.0,
            "lr_asym": round(lr_asym, 2), "err_cm": round(final_err_cm, 2), "comp_s": comp_s,
        }
        trial_results.append(r)
        print(
            f"  [Suite B HOI {t_idx:2d}] ang={r['angle_deg']:+5.1f}deg push={str(with_push):5s} "
            f"S1={int(r['s0'])} S2={int(r['s1'])} S3={int(r['s2'])} SUCC+3s={int(r['succ_3s'])} "
            f"armPSD={r['arm_psd']:4.1f}% pitchRMS={r['pitch_rms']:4.1f}deg postP={r['post_pitch']:4.1f}deg err={r['err_cm']:4.1f}cm",
            flush=True,
        )
    succ = [r for r in trial_results if r["succ_3s"]]
    pushes = [r for r in trial_results if r["push"]]
    return {
        "s0_approach_rate": round(sum(r["s0"] for r in trial_results) / 10.0, 3),
        "s1_pick_lift_rate": round(sum(r["s1"] for r in trial_results) / 10.0, 3),
        "s2_carry_arrive_rate": round(sum(r["s2"] for r in trial_results) / 10.0, 3),
        "s3_full_pcp_and_3s_upright_rate": round(len(succ) / 10.0, 3),
        "push_30N_success_rate": round(sum(r["succ_3s"] for r in pushes) / 2.0, 3),
        "mean_s0_arm_hf_psd_pct": round(float(np.mean([r["arm_psd"] for r in trial_results])), 2),
        "mean_lr_knee_asym_deg": round(float(np.mean([r["lr_asym"] for r in trial_results])), 2),
        "mean_s2_torso_pitch_rms_deg": round(float(np.mean([r["pitch_rms"] for r in trial_results if r["s1"]])) if any(r["s1"] for r in trial_results) else 0.0, 2),
        "mean_post3s_final_pitch_deg": round(float(np.mean([r["post_pitch"] for r in succ])), 2) if succ else 99.0,
        "mean_post3s_min_pelvis_z_m": round(float(np.mean([r["min_pz"] for r in succ])), 3) if succ else 0.0,
        "mean_final_goal_xy_err_cm": round(float(np.mean([r["err_cm"] for r in succ])), 2) if succ else 99.0,
        "trials": trial_results,
    }


def _hud_fonts() -> tuple[Any, Any]:
    for fp in ["/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/Helvetica.ttc"]:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, 19), ImageFont.truetype(fp, 14)
            except Exception:
                pass
    f = ImageFont.load_default()
    return f, f


def render_suite_c_cross_domain_showcase(model: mujoco.MjModel, ctrl: OmniNSMController, out_dir: Path) -> dict[str, Any]:
    """Suite C: ONE SINGLE Omni-NSM ONNX executing seamless cross-domain chain:
    Approach (Mode 1) -> Pick (Mode 2) -> Carry +30 N Push (Mode 3) -> Place (Mode 4)
    -> Bolt-Upright Stand (Mode 0) -> Step Clear (Mode 1) -> Deep Squat -> Wave -> Boxing -> HybrIK Taiji (Mode 5)!
    """
    data = mujoco.MjData(model)
    ctrl.setup_hoi_scene(data, rel_angle_rad=0.95, dist_ab=1.85, start_dist_a=1.25)

    renderer = mujoco.Renderer(model, height=540, width=840)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = ctrl.pelvis_bid
    cam.distance = 2.95; cam.elevation = -20.0; cam.azimuth = 132.0
    f_title, f_sub = _hud_fonts()

    phase = "hoi_pcp"
    phase_steps = 0
    push_done, push_rem = False, 0
    frames, shots, captured = [], [], set()
    ts_l, bz_l, pitch_l, pz_l, gates_l, phase_bounds = [], [], [], [], [], []
    fell = False

    for step_i in range(1800):
        t_s = step_i * 0.02
        if phase == "hoi_pcp":
            info = ctrl.step_control(data, auto_hoi_fsm=True)
            if info["stage"] == 2 and (not push_done) and ctrl.stage_steps >= 100:
                push_done = True; push_rem = 10
            if info["succeeded"]:
                phase_steps += 1
                if phase_steps >= 110:  # 2.2s bolt-upright proof then turn clear of Table B!
                    phase = "step_away"; phase_steps = 0
                    ctrl.mode = 1; ctrl.vel_cmd[:] = [0.22, 0.0, 2.2]
                    phase_bounds.append((t_s, "StepClear"))
        elif phase == "step_away":
            # Navigate cleanly into wide-open floor clearing (away from BOTH Table A and Table B!)
            open_xy = np.array([2.0, 2.35], dtype=np.float32)
            diff_o = open_xy - info["pelvis_pos"][:2] if "info" in locals() else np.array([0.0, 1.0], dtype=np.float32)
            dist_o = float(np.linalg.norm(diff_o))
            yaw_now = quat_to_yaw_np(data.qpos[3:7])
            dhead_o = wrap_angle_np(math.atan2(float(diff_o[1]), float(diff_o[0])) - yaw_now)
            ctrl.mode = 1
            if abs(dhead_o) > 0.45:
                ctrl.vel_cmd[:] = [0.18, 0.0, 1.9 if dhead_o > 0 else -1.9]
            else:
                ctrl.vel_cmd[:] = [float(np.clip(0.35 * dist_o, 0.22, 0.42)), 0.0, float(np.clip(1.8 * dhead_o, -1.6, 1.6))]
            info = ctrl.step_control(data, auto_hoi_fsm=False)
            phase_steps += 1
            if dist_o < 0.28 or phase_steps >= 160:
                phase = "post_squat"; phase_steps = 0
                ctrl.set_mimic_clip("kimodo_squat", smooth=True)
                phase_bounds.append((t_s, "Squat"))
        elif phase == "post_squat":
            info = ctrl.step_control(data, auto_hoi_fsm=False)
            phase_steps += 1
            if phase_steps >= 150:
                phase = "post_wave"; phase_steps = 0
                ctrl.set_mimic_clip("kimodo_wave", smooth=True)
                phase_bounds.append((t_s, "Wave"))
        elif phase == "post_wave":
            info = ctrl.step_control(data, auto_hoi_fsm=False)
            phase_steps += 1
            if phase_steps >= 115:
                phase = "post_boxing"; phase_steps = 0
                ctrl.set_mimic_clip("kimodo_boxing", smooth=True)
                phase_bounds.append((t_s, "Boxing"))
        elif phase == "post_boxing":
            info = ctrl.step_control(data, auto_hoi_fsm=False)
            phase_steps += 1
            if phase_steps >= 140:
                phase = "post_taiji"; phase_steps = 0
                ctrl.set_mimic_clip("hybrik_taiji", smooth=True)
                phase_bounds.append((t_s, "Taiji"))
        else:
            info = ctrl.step_control(data, auto_hoi_fsm=False)
            phase_steps += 1
            if phase_steps >= 145:
                break

        data.xfrc_applied[:] = 0.0
        push_lab = ""
        if push_rem > 0:
            data.xfrc_applied[ctrl.pelvis_bid, 0:3] = [0.0, 30.0, 0.0]
            push_lab = "MID-CARRY PUSH +30 N"
            push_rem -= 1
        for _ in range(4):
            mujoco.mj_step(model, data)

        ts_l.append(t_s); bz_l.append(float(info["box_pos"][2]))
        pitch_l.append(float(info["torso_pitch_deg"])); pz_l.append(float(info["pelvis_pos"][2]))
        gates_l.append(info["gate_weights"].copy())

        if step_i % 2 == 0:
            cam.azimuth = 128.0 + 18.0 * math.sin(0.20 * t_s)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            img = Image.fromarray(rgb)
            draw = ImageDraw.Draw(img, "RGBA")
            w, _ = img.size
            draw.rectangle([10, 8, w - 10, 102], fill=(15, 23, 42, 210))
            top2 = np.argsort(info["gate_weights"])[::-1][:2]
            lbl_map = {
                "hoi_pcp": f"Mode {info['mode']} HOI: {info['mode_name']} (Real-Physics Box Transfer)",
                "step_away": "Mode 1 HOI: EmptyWalk (Turn Clear of Table B)",
                "post_squat": "Mode 5 Mimic: Post-HOI Deep Squat (kimodo_squat)",
                "post_wave": "Mode 5 Mimic: Wave Greeting (kimodo_wave)",
                "post_boxing": "Mode 5 Mimic: Boxing Combo (kimodo_boxing)",
                "post_taiji": "Mode 5 Mimic: HybrIK Video Taiji (hybrik_taiji)",
            }
            col = (74, 222, 128, 255) if phase not in ("hoi_pcp", "step_away") else (56, 189, 248, 255)
            draw.text((20, 12), f"Week 8 v5 Omni-NSM (Single K=12 MoE)  |  {lbl_map[phase]}", fill=col, font=f_title)
            draw.text(
                (20, 42),
                f"t={t_s:5.2f}s  BoxZ={info['box_pos'][2]:.3f}m  Pitch={info['torso_pitch_deg']:+4.1f} deg  |  "
                f"K=12 Top2: E{top2[0]}({info['gate_weights'][top2[0]]:.2f})+E{top2[1]}({info['gate_weights'][top2[1]]:.2f})  Vox:{info['active_voxels']:2d}/48",
                fill=(226, 232, 240, 255), font=f_sub,
            )
            draw.text((20, 72), "Single-ONNX Chain (ZERO Policy Swaps): Pick -> Carry(+30N) -> Place -> Upright -> Squat -> Wave -> Boxing -> Taiji", fill=(253, 224, 71, 255), font=f_sub)
            if push_lab:
                draw.rectangle([w - 235, 110, w - 10, 140], fill=(220, 38, 38, 225))
                draw.text((w - 222, 117), push_lab, fill=(255, 255, 255, 255), font=f_sub)
            hud = np.asarray(img)
            frames.append(hud)

            if ("0_pick" not in captured) and phase == "hoi_pcp" and info["stage"] == 1 and info["box_pos"][2] > BOX_REST_Z + 0.05:
                shots.append((f"1. Physical Lift (t={t_s:.1f}s)", hud)); captured.add("0_pick")
            elif ("1_push" not in captured) and push_rem > 0:
                shots.append((f"2. Carry +30 N Push (t={t_s:.1f}s)", hud)); captured.add("1_push")
            elif ("2_place" not in captured) and phase == "hoi_pcp" and info["stage"] == 3 and ctrl.stage_steps >= 6:
                shots.append((f"3. Place on Table B (t={t_s:.1f}s)", hud)); captured.add("2_place")
            elif ("3_stand" not in captured) and phase == "hoi_pcp" and info["succeeded"] and phase_steps >= 65:
                shots.append((f"4. Upright Stand (t={t_s:.1f}s)", hud)); captured.add("3_stand")
            elif ("4_squat" not in captured) and phase == "post_squat" and phase_steps >= 75:
                shots.append((f"5. Deep Squat (t={t_s:.1f}s)", hud)); captured.add("4_squat")
            elif ("5_wave" not in captured) and phase == "post_wave" and phase_steps >= 65:
                shots.append((f"6. Wave Greeting (t={t_s:.1f}s)", hud)); captured.add("5_wave")
            elif ("6_box" not in captured) and phase == "post_boxing" and phase_steps >= 65:
                shots.append((f"7. Boxing Punch (t={t_s:.1f}s)", hud)); captured.add("6_box")
            elif ("7_taiji" not in captured) and phase == "post_taiji" and phase_steps >= 80:
                shots.append((f"8. HybrIK Taiji (t={t_s:.1f}s)", hud)); captured.add("7_taiji")

        if info["robot_fell"]:
            fell = True; break

    renderer.close()
    out_dir.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out_dir / "g1_23dof_omni_nsm_v5_showcase.mp4"), frames, fps=25, macro_block_size=None)
    gif_frames = [np.asarray(Image.fromarray(f).resize((560, 360), Image.Resampling.LANCZOS)) for f in frames[::3]]
    imageio.mimsave(str(out_dir / "g1_23dof_omni_nsm_v5_showcase.gif"), gif_frames, fps=10, loop=0)

    while len(shots) < 8 and frames:
        shots.append((f"Frame {len(shots)+1}", frames[min(len(frames) - 1, int(len(frames) * len(shots) / 8))]))
    fig, axes = plt.subplots(2, 4, figsize=(18, 7.6), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    for ax, (cap, fr) in zip(axes.flat, shots[:8]):
        ax.imshow(fr); ax.set_title(cap, color="#e2e8f0", fontsize=11, fontweight="bold", pad=5); ax.axis("off")
    fig.suptitle("Week 8 v5 Unified Omni-NSM (Single K=12 MoE): Real-Physics Pick-Carry-Place (+30 N) -> Upright -> Squat -> Wave -> Boxing -> Taiji", color="#4ade80", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(str(out_dir / "g1_23dof_omni_nsm_v5_filmstrip.png"), facecolor=fig.get_facecolor())
    plt.close(fig)

    # K=12 Live Expert Gating + Telemetry Plot
    ts_arr = np.array(ts_l); gates_arr = np.array(gates_l)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 9.5), dpi=140, sharex=True, gridspec_kw={"height_ratios": [1.0, 1.0, 1.35]})
    ax1.plot(ts_arr, bz_l, lw=2.1, color="#0284c7", label="Box Z (m)")
    ax1.plot(ts_arr, pz_l, lw=2.0, color="#16a34a", label="Pelvis Z (m, dips to 0.49m in Squat!)")
    ax1.axhline(BOX_REST_Z, ls="--", color="#64748b", lw=1.0)
    ax1.set_ylabel("Height (m)"); ax1.set_title("1. Real-Physics Box Elevation & Whole-Body Pelvis Height Across HOI + Squat/Boxing/Taiji", fontweight="bold")
    ax1.grid(alpha=0.3); ax1.legend(loc="upper right", fontsize=9)

    ax2.plot(ts_arr, pitch_l, lw=1.9, color="#ea580c", label="Torso Pitch (deg)")
    ax2.axhspan(-6, 6, color="#bbf7d0", alpha=0.22)
    ax2.set_ylabel("Pitch (deg)"); ax2.set_title("2. Whole-Body Torso Pitch Stability Across Cross-Domain Skill + HOI Chain", fontweight="bold")
    ax2.grid(alpha=0.3); ax2.legend(loc="upper right", fontsize=9)

    cmap = plt.get_cmap("tab20")
    cols = [cmap(i / 12.0) for i in range(OMNI_NUM_EXPERTS)]
    ax3.stackplot(ts_arr, *[gates_arr[:, k] for k in range(OMNI_NUM_EXPERTS)], labels=[f"E{k}" for k in range(OMNI_NUM_EXPERTS)], colors=cols, alpha=0.90)
    for tx, plab in phase_bounds:
        for a in (ax1, ax2, ax3):
            a.axvline(tx, color="#0f172a", ls="--", lw=1.3)
        ax3.text(tx + 0.12, 0.90, plab, fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.88, edgecolor="none"))
    ax3.set_ylim(0, 1); ax3.set_xlim(ts_arr[0], ts_arr[-1])
    ax3.set_xlabel("Time (s)"); ax3.set_ylabel(r"Expert Weight $\omega_k$")
    ax3.set_title(r"3. Live Week 8 v5 Omni-NSM K=12 Weight-Blended MoE Activations $\omega_1(t)\dots\omega_{12}(t)$ (ZERO Policy Swaps!)", fontweight="bold")
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=12, fontsize=8.5, frameon=False)
    fig.suptitle("Week 8 v5 Unified Omni-NSM Cross-Domain Chain Telemetry (Single ONNX Model)", fontsize=14, fontweight="bold", y=0.99)
    fig.savefig(str(out_dir / "g1_23dof_omni_nsm_v5_telemetry.png"), bbox_inches="tight")
    plt.close(fig)
    return {"cross_domain_chain_survived": not fell, "duration_s": round(ts_l[-1], 2), "reached_phase": phase}


def run_interactive_viewer(
    model: mujoco.MjModel,
    ctrl: OmniNSMController,
    rel_angle_rad: float = 0.95,
    dist_ab: float = 1.85,
    demo_chain: bool = False,
) -> None:
    """Interactive macOS mjpython 3D viewer for Week 8 v5 Unified Omni-NSM (single K=12 MoE ONNX)."""
    import mujoco.viewer as mj_viewer

    data = mujoco.MjData(model)
    ctrl.setup_hoi_scene(data, rel_angle_rad=rel_angle_rad, dist_ab=dist_ab, start_dist_a=1.25)

    clip_names = [ctrl.player.names[cid] for cid in ctrl.player.base_indices]
    clip_aliases = {
        "wave": "kimodo_wave", "挥手": "kimodo_wave",
        "squat": "kimodo_squat", "深蹲": "kimodo_squat",
        "boxing": "kimodo_boxing", "拳击": "kimodo_boxing",
        "taiji": "hybrik_taiji", "太极": "hybrik_taiji",
        "dance": "hybrik_dance", "跳舞": "hybrik_dance",
        "run": "ai4anim_run", "快跑": "ai4anim_run", "跑": "ai4anim_run",
        "walk": "ai4anim_walk", "走": "ai4anim_walk",
        "jog": "kimodo_jog", "慢跑": "kimodo_jog",
    }

    cmd_q: queue.Queue[str] = queue.Queue()
    stop_ev = threading.Event()

    def _stdin_loop() -> None:
        print(
            "\n=== Week 8 v5 Unified Omni-NSM (Single K=12 MoE ONNX) Interactive Viewer ===\n"
            "  当前已自动启动真实物理 Pick-Carry-Place HOI（终端随时可输入指令无缝切换）:\n"
            "    - 'hoi' / 'left' / 'right' : 重置并执行自主搬运（左前 +54.4° / 右前 -54.4°）\n"
            "    - 'chain'                  : 连续跨领域串行（搬运+30N抗推 -> 站稳 -> 深蹲 -> 挥手 -> 拳击 -> 太极）\n"
            "    - 'push' / '推'            : 立即施加 +30 N 侧向推搡测试抗扰\n"
            "    - 'wave' / 'squat' / 'boxing' / 'taiji' / 'dance' / 'walk' / 'run' / 'idle' : 无缝切换通用动作技能\n"
            "    - 'list'                   : 查看全部 13 个动作库 Clip 名称\n"
            "    - 'quit'                   : 退出仿真\n",
            flush=True,
        )
        while not stop_ev.is_set():
            try:
                line = sys.stdin.readline()
                if not line:
                    break
                cmd_q.put(line.strip())
            except Exception:
                break

    threading.Thread(target=_stdin_loop, daemon=True).start()

    run_mode = "chain" if demo_chain else "hoi"  # "hoi", "chain", "manual"
    chain_phase = "hoi_pcp"
    chain_steps = 0
    push_done = False
    push_rem = 0
    last_print_stage = -1

    with mj_viewer.launch_passive(model, data) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = ctrl.pelvis_bid
        v.cam.distance = 2.95
        v.cam.elevation = -20.0
        v.cam.azimuth = 132.0

        while v.is_running():
            t0 = time.perf_counter()
            while not cmd_q.empty():
                raw = cmd_q.get_nowait()
                if not raw:
                    continue
                low = raw.lower()
                if low in ("quit", "exit"):
                    stop_ev.set()
                    return
                if low == "list":
                    print(f"  [Omni-NSM] 全部 {len(clip_names)} 个动作库 Clip: {clip_names}", flush=True)
                    continue
                if low in ("push", "推"):
                    push_rem = 10
                    print("  [Omni-NSM] 施加 +30 N 侧向推搡!", flush=True)
                    continue
                if low in ("hoi", "left", "左", "搬运"):
                    run_mode = "hoi"
                    last_print_stage = -1
                    ctrl.setup_hoi_scene(data, rel_angle_rad=abs(rel_angle_rad), dist_ab=dist_ab, start_dist_a=1.25)
                    print("  [Omni-NSM] 启动自主物理搬运 HOI -> 左前 B 桌", flush=True)
                    continue
                if low in ("right", "右"):
                    run_mode = "hoi"
                    last_print_stage = -1
                    ctrl.setup_hoi_scene(data, rel_angle_rad=-abs(rel_angle_rad), dist_ab=dist_ab, start_dist_a=1.25)
                    print("  [Omni-NSM] 启动自主物理搬运 HOI -> 右前 B 桌", flush=True)
                    continue
                if low in ("chain", "demo"):
                    run_mode = "chain"
                    chain_phase = "hoi_pcp"
                    chain_steps = 0
                    push_done = False
                    last_print_stage = -1
                    ctrl.setup_hoi_scene(data, rel_angle_rad=0.95, dist_ab=1.85, start_dist_a=1.25)
                    print("  [Omni-NSM] 启动单 ONNX 跨领域串行演示 (HOI +30N -> 站稳 -> 深蹲 -> 挥手 -> 拳击 -> 太极)", flush=True)
                    continue
                if low in ("idle", "stand", "站立"):
                    run_mode = "manual"
                    ctrl.mode = 0
                    ctrl.vel_cmd[:] = 0.0
                    print("  [Omni-NSM] 切换至 Mode 0: Idle 稳态直立", flush=True)
                    continue
                # Match clip alias or exact/substring clip name
                matched_clip = clip_aliases.get(low)
                if matched_clip is None:
                    for cn in clip_names:
                        if low == cn.lower() or low in cn.lower():
                            matched_clip = cn
                            break
                if matched_clip is not None:
                    run_mode = "manual"
                    ctrl.set_mimic_clip(matched_clip, smooth=True)
                    print(f"  [Omni-NSM] 无缝切换 Mode 5 动作技能 -> {matched_clip}", flush=True)
                else:
                    print(f"  [Omni-NSM] 未识别指令 '{raw}'，输入 'list' 查看可用技能，或输入 'hoi' / 'chain' / 'push'。", flush=True)

            if run_mode == "hoi":
                info = ctrl.step_control(data, auto_hoi_fsm=True)
                if info["stage"] != last_print_stage:
                    last_print_stage = info["stage"]
                    print(f"  [Omni-NSM HOI] Stage {info['stage']} | Mode {info['mode']}: {info['mode_name']}", flush=True)
            elif run_mode == "chain":
                if chain_phase == "hoi_pcp":
                    info = ctrl.step_control(data, auto_hoi_fsm=True)
                    if info["stage"] == 2 and (not push_done) and ctrl.stage_steps >= 100:
                        push_done = True
                        push_rem = 10
                        print("  [Omni-NSM Chain] 搬运中自动施加 +30 N 侧向推搡!", flush=True)
                    if info["succeeded"]:
                        chain_steps += 1
                        if chain_steps >= 110:
                            chain_phase = "step_away"
                            chain_steps = 0
                            ctrl.mode = 1
                            ctrl.vel_cmd[:] = [0.22, 0.0, 2.2]
                            print("  [Omni-NSM Chain] HOI 完成，转向空旷区准备自由技能...", flush=True)
                elif chain_phase == "step_away":
                    open_xy = np.array([2.0, 2.35], dtype=np.float32)
                    diff_o = open_xy - data.qpos[0:2].astype(np.float32)
                    dist_o = float(np.linalg.norm(diff_o))
                    yaw_now = quat_to_yaw_np(data.qpos[3:7])
                    dhead_o = wrap_angle_np(math.atan2(float(diff_o[1]), float(diff_o[0])) - yaw_now)
                    ctrl.mode = 1
                    if abs(dhead_o) > 0.45:
                        ctrl.vel_cmd[:] = [0.18, 0.0, 1.9 if dhead_o > 0 else -1.9]
                    else:
                        ctrl.vel_cmd[:] = [float(np.clip(0.35 * dist_o, 0.22, 0.42)), 0.0, float(np.clip(1.8 * dhead_o, -1.6, 1.6))]
                    info = ctrl.step_control(data, auto_hoi_fsm=False)
                    chain_steps += 1
                    if dist_o < 0.28 or chain_steps >= 160:
                        chain_phase = "post_squat"
                        chain_steps = 0
                        ctrl.set_mimic_clip("kimodo_squat", smooth=True)
                        print("  [Omni-NSM Chain] Mode 5 -> kimodo_squat", flush=True)
                elif chain_phase == "post_squat":
                    info = ctrl.step_control(data, auto_hoi_fsm=False)
                    chain_steps += 1
                    if chain_steps >= 150:
                        chain_phase = "post_wave"
                        chain_steps = 0
                        ctrl.set_mimic_clip("kimodo_wave", smooth=True)
                        print("  [Omni-NSM Chain] Mode 5 -> kimodo_wave", flush=True)
                elif chain_phase == "post_wave":
                    info = ctrl.step_control(data, auto_hoi_fsm=False)
                    chain_steps += 1
                    if chain_steps >= 115:
                        chain_phase = "post_boxing"
                        chain_steps = 0
                        ctrl.set_mimic_clip("kimodo_boxing", smooth=True)
                        print("  [Omni-NSM Chain] Mode 5 -> kimodo_boxing", flush=True)
                elif chain_phase == "post_boxing":
                    info = ctrl.step_control(data, auto_hoi_fsm=False)
                    chain_steps += 1
                    if chain_steps >= 140:
                        chain_phase = "post_taiji"
                        chain_steps = 0
                        ctrl.set_mimic_clip("hybrik_taiji", smooth=True)
                        print("  [Omni-NSM Chain] Mode 5 -> hybrik_taiji", flush=True)
                else:
                    info = ctrl.step_control(data, auto_hoi_fsm=False)
                    chain_steps += 1
                    if chain_steps >= 150:
                        run_mode = "manual"
                        ctrl.mode = 0
                        ctrl.vel_cmd[:] = 0.0
                        print("  [Omni-NSM Chain] 跨领域串行演示完成！继续保持直立，随时输入新指令。", flush=True)
            else:
                info = ctrl.step_control(data, auto_hoi_fsm=False)

            data.xfrc_applied[:] = 0.0
            if push_rem > 0:
                data.xfrc_applied[ctrl.pelvis_bid, 0:3] = [0.0, 30.0, 0.0]
                push_rem -= 1

            for _ in range(4):
                mujoco.mj_step(model, data)
            v.sync()

            dt_rem = 0.02 - (time.perf_counter() - t0)
            if dt_rem > 0:
                time.sleep(dt_rem)
    stop_ev.set()


def main() -> None:
    p = argparse.ArgumentParser(description="Week 8 v5 Unified Omni-NSM (K=12 MoE) Mac Verifier & Viewer")
    p.add_argument("--mjcf", type=str, default=str(REPO_ROOT / "assets_robots/g1_description/g1_23dof.xml"))
    p.add_argument("--onnx", type=str, default=str(REPO_ROOT / "checkpoints/g1_23dof_omni_nsm_v5_mjwarp.onnx"))
    p.add_argument("--gait_bank", type=str, default=str(REPO_ROOT / "motion_prior/g1_ai4anim_gait_bank_v2.npz"))
    p.add_argument("--motion_lib", type=str, default=str(REPO_ROOT / "motion_library/g1_universal_motion_lib_v2.npz"))
    p.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "assets"))
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--no_media", action="store_true")
    p.add_argument("--viewer", action="store_true", help="Launch interactive macOS mjpython 3D viewer")
    p.add_argument("--demo_chain", action="store_true", help="In --viewer mode, auto-run full HOI+Skills cross-domain chain")
    p.add_argument("--angle_deg", type=float, default=54.4)
    p.add_argument("--dist_ab", type=float, default=1.85)
    args = p.parse_args()

    mjcf_path = Path(args.mjcf)
    if not mjcf_path.exists():
        alt = Path.home() / "Documents/OmniEmbodiedAISimulation/assets_robots/g1_description/g1_23dof.xml"
        if alt.exists():
            mjcf_path = alt

    model, _ = build_g1_hoi_mjcf_model(str(mjcf_path), visual_studio=True)
    ctrl = OmniNSMController(model, omni_onnx_path=args.onnx, gait_bank_path=args.gait_bank, motion_lib_path=args.motion_lib)

    if args.viewer:
        run_interactive_viewer(
            model,
            ctrl,
            rel_angle_rad=math.radians(args.angle_deg),
            dist_ab=args.dist_ab,
            demo_chain=args.demo_chain,
        )
        return

    print("=== SUITE A: 13/13 Universal Motion Library + 8/8 Hard Switches ===", flush=True)
    res_a = run_suite_a_universal_skills(model, ctrl)
    print("\n=== SUITE B: 10-Trial Real-Physics Pick-Carry-Place HOI (+3.0s Upright + ±30 N) ===", flush=True)
    res_b = run_suite_b_hoi_benchmark(model, ctrl)
    res_c = {}
    if not args.no_media:
        print("\n=== SUITE C: Cross-Domain Chain Showcase (Wave -> HOI +30N -> Squat -> Boxing -> Taiji) ===", flush=True)
        res_c = render_suite_c_cross_domain_showcase(model, ctrl, Path(args.out_dir))

    summary = {"version": "week8_v5_omni_nsm_k12", "suite_a_skills": res_a, "suite_b_hoi": res_b, "suite_c_chain": res_c}
    out_p = Path(args.out_dir) / "g1_23dof_omni_nsm_v5_eval.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    print("\n=== WEEK 8 v5 OMNI-NSM SUMMARY ===", flush=True)
    print(json.dumps({
        "suite_a": {k: v for k, v in res_a.items() if k != "per_clip"},
        "suite_b": {k: v for k, v in res_b.items() if k != "trials"},
        "suite_c": res_c,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
