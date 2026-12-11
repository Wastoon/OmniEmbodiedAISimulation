"""Week 8 v4: SIGGRAPH Asia 2019 Neural State Machine (NSM-HOI) on Unitree G1 23-DoF
(100% Real Rigid-Body Rubber-Palm Friction Physics, ZERO Fake Welds, Mac Native MuJoCo 4.1).

Single Unified Policy (`checkpoints/g1_23dof_hoi_nsm_v4_mjwarp.onnx`):
  - 48-Voxel Cylindrical Volumetric Scene Occupancy Sensor (3 rings x 8 sectors x 2 heights)
    + Environment Encoder (48 -> 32 -> 16) detecting Table A & Table B in 3D;
  - Bi-Directional Control blending egocentric velocity & continuous 5-mode action vector
    c_action in Delta^4 with goal-centric object-space alignment (lambda = exp(-d^2 / 0.40^2));
  - Gating Network Omega + K=8 Weight-Blended Mixture-of-Experts Motion Network Theta
    (W_l(t) = sum_k omega_k(t) W_l^(k)) trained with Exact Z2 Mirror Symmetry + Online PPO;
  - ZERO discrete policy swaps across all 5 continuous phases:
      Mode 1 (Empty Approach) -> Mode 2 (Pick & Lift) -> Mode 3 (Loaded 0.65 kg Carry + Push Recovery)
      -> Mode 4 (Precision Place & Release) -> Mode 0 (3.0 s Bolt-Upright Standing).

Usage (Interactive Mac mjpython viewer with NL + live pushes):
  conda activate embodied-mac && mjpython sim/g1_23dof_hoi_nsm_v4_sim.py --viewer

Usage (Headless 10-trial benchmark + HD Showcase + 8-Expert NSM Telemetry):
  conda activate embodied-mac && python sim/g1_23dof_hoi_nsm_v4_sim.py --benchmark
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

from g1_23dof_mjwarp_hoi_env import (  # noqa: E402
    BOX_HALF_X,
    BOX_HALF_Y,
    BOX_HALF_Z,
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
from g1_23dof_utils import G1_23DOF_JOINT_NAMES  # noqa: E402
from nsm_hoi_network import (  # noqa: E402
    NSM_ACTION_EMA_ALPHA,
    NSM_ACTION_SCALE,
    NSM_ARM_MODES_5X10,
    NSM_NUM_EXPERTS,
    NSM_NUM_MODES,
    VOXEL_OFFSETS_LOCAL_NP,
    compute_nsm_base_pose_np,
    compute_volumetric_occupancy_np,
)

STAGE_NAMES_ZH = [
    "Stage 0: NSM 空手丝滑走近 A 桌",
    "Stage 1: NSM 双掌物理夹持并抬升",
    "Stage 2: NSM 稳健怀抱搬运并转向 B 桌",
    "Stage 3: NSM 精准轻放并侧向松手",
    "Stage 4: NSM 放稳完成 · 笔直站立 3.0s",
]

MODE_NAMES = ["Idle/Stand", "EmptyWalk", "Pick&Lift", "LoadedCarry", "Place&Release"]


def wrap_angle_np(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def yaw_to_quat_np(yaw: float) -> np.ndarray:
    return np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64)


def quat_to_yaw_np(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_to_mat_np(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_rotate_inv_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return quat_to_mat_np(q).T @ v


def yaw_rotate_inv_np(yaw: float, v: np.ndarray) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]], dtype=np.float32)


def torso_pitch_roll_deg(xquat: np.ndarray) -> tuple[float, float]:
    R = quat_to_mat_np(xquat)
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -float(R[2, 0])))))
    roll = math.degrees(math.atan2(float(R[2, 1]), float(R[2, 2])))
    return pitch, roll


def compute_hf_psd_pct(q_arm_seq: list[np.ndarray], fs: float = 50.0, f_cut: float = 4.0) -> float:
    if len(q_arm_seq) < 16:
        return 0.0
    arr = np.asarray(q_arm_seq, dtype=np.float64)
    arr = arr - np.mean(arr, axis=0, keepdims=True)
    spec = np.abs(np.fft.rfft(arr, axis=0)) ** 2
    freqs = np.fft.rfftfreq(arr.shape[0], d=1.0 / fs)
    tot = float(np.sum(spec[1:]))
    if tot < 1e-10:
        return 0.0
    hf = float(np.sum(spec[freqs >= f_cut]))
    return 100.0 * hf / tot


def parse_nl_hoi_command(text: str) -> dict[str, Any]:
    """Parse Chinese/English natural-language HOI instructions into Table B layout & actions."""
    t = text.strip().lower()
    if any(k in t for k in ["quit", "exit", "退出"]):
        return {"action": "quit"}
    if any(k in t for k in ["push", "推", "干扰", "侧推"]):
        sgn = -1.0 if any(k in t for k in ["right", "右"]) else 1.0
        return {"action": "push", "force": [0.0, sgn * 30.0, 0.0], "label": f"PUSH {sgn * 30.0:+.0f} N"}
    if any(k in t for k in ["left", "左"]):
        return {"action": "mission", "rel_angle_rad": 0.95, "dist_ab": 1.85, "desc": "左前 B 桌 (+54.4°)"}
    if any(k in t for k in ["right", "右"]):
        return {"action": "mission", "rel_angle_rad": -0.95, "dist_ab": 1.85, "desc": "右前 B 桌 (-54.4°)"}
    if any(k in t for k in ["far", "远"]):
        return {"action": "mission", "rel_angle_rad": 1.15, "dist_ab": 1.95, "desc": "远距 B 桌 (+65.9°)"}
    return {"action": "mission", "rel_angle_rad": 0.95, "dist_ab": 1.85, "desc": "标准 B 桌 (+54.4°)"}


class NSMHOIController:
    """Single-policy SIGGRAPH Asia 2019 Neural State Machine (NSM-HOI) controller for G1 23-DoF."""

    def __init__(
        self,
        model: mujoco.MjModel,
        nsm_onnx_path: str | Path | None = None,
        gait_bank_path: str | Path | None = None,
    ) -> None:
        self.model = model
        nsm_p = Path(nsm_onnx_path) if nsm_onnx_path else (REPO_ROOT / "checkpoints/g1_23dof_hoi_nsm_v4_mjwarp.onnx")
        gb_p = Path(gait_bank_path) if gait_bank_path else (REPO_ROOT / "motion_prior/g1_ai4anim_gait_bank_v2.npz")

        self.sess = ort.InferenceSession(str(nsm_p), providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.out_names = [o.name for o in self.sess.get_outputs()]
        self.gait_bank = GaitBankHelper(str(gb_p))

        self.default_legs = np.array(G1_HOI_DEFAULT_LEGS, dtype=np.float32)
        self.arm_modes_5x10 = np.array(NSM_ARM_MODES_5X10, dtype=np.float32)
        self.action_scale = np.array(NSM_ACTION_SCALE, dtype=np.float32)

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
        self.goal_b_pos = np.zeros(3, dtype=np.float32)

        self.reset_state()

    def reset_state(self) -> None:
        # Stage compatibility mapping:
        #   stage 0 -> NSM Mode 1 (EmptyWalk)
        #   stage 1 -> NSM Mode 2 (Pick&Lift)
        #   stage 2 -> NSM Mode 3 (LoadedCarry)
        #   stage 3 -> NSM Mode 4 (Place&Release)
        #   stage 4 -> NSM Mode 0 (Idle/Bolt-Upright Stand)
        self.stage = 0
        self.mode = 1
        self.stage_steps = 0
        self.lift_hold_steps = 0
        self.place_hold_steps = 0
        self.succeeded = False
        self.gait_phase = 0.0
        self.prev_action = np.zeros(23, dtype=np.float32)
        self.c_action = np.array([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.vel_cmd = np.zeros(3, dtype=np.float32)
        self.pivot_mode = False
        self.s0_settling = False
        self.s0_settle_steps = 0
        self.s2_cleared_a = False
        self.s2_passed_pre = False
        self.s3_released = False
        self.s3_rel_steps = 0
        self.last_gate_weights = np.full(NSM_NUM_EXPERTS, 1.0 / NSM_NUM_EXPERTS, dtype=np.float32)
        self.last_active_voxels = 0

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
        # Compute Table-A clearance waypoint on the Table-B side so robot never clips Table A's corner!
        sgn_b = 1.0 if (self.stand_b_xy[1] - self.table_a_pos[1]) >= 0.0 else -1.0
        left_a = np.array([-math.sin(ta_yaw), math.cos(ta_yaw)], dtype=np.float32)
        self.clear_a_xy = self.stand_a_xy - fwd_a * 0.04 + left_a * (sgn_b * (TABLE_HALF_Y + 0.36))

    def setup_scene(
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

    def _palm_world(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        off = np.array([0.135, 0.0, 0.0], dtype=np.float64)
        lp = data.xpos[self.lh_bid] + quat_to_mat_np(data.xquat[self.lh_bid]) @ off
        rp = data.xpos[self.rh_bid] + quat_to_mat_np(data.xquat[self.rh_bid]) @ off
        return lp.astype(np.float32), rp.astype(np.float32)

    def _update_high_level_goal(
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
        """Bi-Directional NSM task progression & continuous velocity guidance (Starke et al. Sec 4.2)."""
        self.pivot_mode = False

        if self.stage == 0:
            # Mode 1: Smooth Empty-Hand Approach toward Table A standoff
            # Keep arms raised wide in Mode 1 while decelerating smoothly (NEVER drop arms through Mode 0 before clamping!)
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
                # Tight Bi-Directional goal-centric centering right in front of Box A!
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
            # Mode 2: Physical Pick & Lift at Table A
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
            # Mode 3: Loaded 0.65 kg Carry + Symmetric Bidirectional Turning to Table B!
            fwd_b = np.array([math.cos(self.table_b_yaw), math.sin(self.table_b_yaw)], dtype=np.float32)
            # Aim 8 cm deeper onto Table B so box lands safely past the front edge (never rolls off front lip!)
            target_stand_b = self.stand_b_xy + fwd_b * 0.08
            diff_b = target_stand_b - pelvis_pos[:2]
            dist_b = float(np.linalg.norm(diff_b))
            dyaw_b = wrap_angle_np(self.table_b_yaw - yaw)

            # Two-waypoint collision-free corridor: clear Table A side -> pre_b_xy -> target_stand_b
            dist_clear = float(np.linalg.norm(self.clear_a_xy - pelvis_pos[:2]))
            dist_pre = float(np.linalg.norm(self.pre_b_xy - pelvis_pos[:2]))
            if (not self.s2_cleared_a) and (dist_clear < 0.30 or abs(pelvis_pos[1] - self.table_a_pos[1]) > TABLE_HALF_Y + 0.22):
                self.s2_cleared_a = True
            if self.s2_cleared_a and dist_pre < 0.34:
                self.s2_passed_pre = True

            if not self.s2_cleared_a:
                nav_target = self.clear_a_xy
            elif not self.s2_passed_pre:
                nav_target = self.pre_b_xy
            else:
                nav_target = target_stand_b

            nav_diff = nav_target - pelvis_pos[:2]
            nav_dist = float(np.linalg.norm(nav_diff))
            nav_head = math.atan2(float(nav_diff[1]), float(nav_diff[0])) if nav_dist > 0.10 else self.table_b_yaw
            dhead_nav = wrap_angle_np(nav_head - yaw)

            if dist_b > 0.30:
                if abs(dhead_nav) > 0.48:
                    # Symmetric in-place pivot toward clearance waypoint (never walks into Table A!)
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
                # Goal-centric fine alignment right in front of Table B (gentle brake before release!)
                diff_b_l = yaw_rotate_inv_np(yaw, np.array([diff_b[0], diff_b[1], 0.0], dtype=np.float32))
                vx = float(np.clip(0.60 * diff_b_l[0], 0.05, 0.18))
                vy = float(np.clip(0.70 * diff_b_l[1], -0.14, 0.14))
                wz = float(np.clip(2.30 * dyaw_b, -2.0, 2.0))
                self.vel_cmd[:] = [vx, vy, wz]

            # REQUIRE box to be safely INSIDE Table B's tabletop boundary (>= 8 cm past front lip!) before Mode 4 release!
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
            # Mode 4: Precision Place & Release at Table B -> transitions smoothly to Mode 0 (Bolt-Upright Idle)!
            self.vel_cmd[:] = 0.0
            box_xy_err = float(np.linalg.norm(box_pos[:2] - self.goal_b_pos[:2]))
            box_spd = float(np.linalg.norm(box_vel))
            box_flat = float(np.max(np.abs(R_box[2, :]))) > 0.88
            box_on_b = (
                (BOX_REST_Z - 0.025 <= box_pos[2] <= BOX_REST_Z + 0.065)
                and (box_xy_err < 0.26)
                and box_flat
            )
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
            # Stage 4 -> Mode 0: Pure Bolt-Upright Idle Standing at Table B!
            self.mode = 0
            self.vel_cmd[:] = 0.0

    def step_control(self, data: mujoco.MjData) -> dict[str, Any]:
        """Compute ONE unified NSM-HOI forward pass (164D -> 23D action + 8D expert gates) and write data.ctrl."""
        pelvis_pos = data.qpos[0:3].astype(np.float32)
        pq = data.qpos[3:7].astype(np.float64)
        yaw = quat_to_yaw_np(pq)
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

        # 1. Update high-level Bi-Directional NSM mode & velocity intent
        self._update_high_level_goal(pelvis_pos, yaw, box_pos, box_vel, R_box, lp_w, rp_w, hand_span_y)

        # 2. Smooth continuous c_action EMA (matches V100 training: 0.30 * one_hot + 0.70 * c_action!)
        target_oh = np.zeros(NSM_NUM_MODES, dtype=np.float32)
        target_oh[self.mode] = 1.0
        self.c_action = (0.30 * target_oh + 0.70 * self.c_action).astype(np.float32)

        # 3. Query symmetric AI4AnimationPy v2 gait bank & compute unified NSM base pose
        spd = max(0.24, float(math.hypot(self.vel_cmd[0], self.vel_cmd[1])))
        gait_leg_q13, period = self.gait_bank.query(spd, self.gait_phase)
        q_base = compute_nsm_base_pose_np(self.c_action, gait_leg_q13)

        # 4. Bi-Directional Goal-Space Features (exact match with V100 env lines 742-756)
        use_a = self.mode in (1, 2)
        goal_xy = self.stand_a_xy if use_a else self.stand_b_xy
        goal_yaw = self.table_a_yaw if use_a else self.table_b_yaw
        diff_g = np.array([goal_xy[0] - pelvis_pos[0], goal_xy[1] - pelvis_pos[1], 0.0], dtype=np.float32)
        diff_g_l = yaw_rotate_inv_np(yaw, diff_g)
        dist_g = float(math.hypot(diff_g[0], diff_g[1]))
        dyaw_g = wrap_angle_np(goal_yaw - yaw)
        lam_goal = math.exp(-(dist_g * dist_g) / (0.40 * 0.40))
        bi_dir_goal = np.array(
            [
                np.clip(diff_g_l[0], -2.5, 2.5),
                np.clip(diff_g_l[1], -2.5, 2.5),
                math.sin(dyaw_g),
                math.cos(dyaw_g),
                lam_goal,
            ],
            dtype=np.float32,
        )

        # 5. Box, bilateral palm & 48-voxel cylindrical volumetric occupancy features
        b_rel_l = yaw_rotate_inv_np(yaw, box_pos - pelvis_pos)
        b_vel_l = yaw_rotate_inv_np(yaw, box_vel)
        box_rot6d = np.concatenate(
            [
                yaw_rotate_inv_np(yaw, R_box[:, 0].astype(np.float32)),
                yaw_rotate_inv_np(yaw, R_box[:, 1].astype(np.float32)),
            ]
        )
        side_l = b_rel_l.copy(); side_l[1] += BOX_HALF_Y + 0.030
        side_r = b_rel_l.copy(); side_r[1] -= BOX_HALF_Y + 0.030
        l_err = np.clip(side_l - lp_l, -1.5, 1.5).astype(np.float32)
        r_err = np.clip(side_r - rp_l, -1.5, 1.5).astype(np.float32)

        bt_pos = np.clip(yaw_rotate_inv_np(self.table_b_yaw, box_pos - self.table_b_pos), -3.0, 3.0).astype(np.float32)
        b2g_l = np.clip(yaw_rotate_inv_np(yaw, self.goal_b_pos - box_pos), -3.0, 3.0).astype(np.float32)
        lifted_h = float(np.clip((box_pos[2] - BOX_REST_Z) / 0.16, -0.5, 1.5))
        both_near = 1.0 if (np.linalg.norm(l_err) < 0.085 and np.linalg.norm(r_err) < 0.085) else 0.0

        vox_occ = compute_volumetric_occupancy_np(
            pelvis_pos[:2],
            yaw,
            self.table_a_pos,
            self.table_a_yaw,
            self.table_b_pos,
            self.table_b_yaw,
        )
        self.last_active_voxels = int(np.sum(vox_occ > 0.20))

        vx_obs = 0.05 if (self.mode == 3 and self.pivot_mode) else float(self.vel_cmd[0])
        vel_obs = np.array([vx_obs * 2.0, float(self.vel_cmd[1]) * 2.0, float(self.vel_cmd[2]) * 0.25], dtype=np.float32)

        obs164 = np.clip(
            np.concatenate(
                [
                    ang_v_rot * 0.25,                                                   # [0:3]
                    grav,                                                               # [3:6]
                    dp - q_base,                                                        # [6:29]
                    dv * 0.05,                                                          # [29:52]
                    self.prev_action,                                                   # [52:75]
                    np.array([math.sin(2.0 * math.pi * self.gait_phase), math.cos(2.0 * math.pi * self.gait_phase)], dtype=np.float32),  # [75:77]
                    vel_obs,                                                            # [77:80]
                    self.c_action,                                                      # [80:85]
                    bi_dir_goal,                                                        # [85:90]
                    np.clip(b_rel_l, -3.0, 3.0),                                        # [90:93]
                    np.clip(b_vel_l, -3.0, 3.0),                                        # [93:96]
                    box_rot6d,                                                          # [96:102]
                    l_err,                                                              # [102:105]
                    r_err,                                                              # [105:108]
                    bt_pos,                                                             # [108:111]
                    b2g_l,                                                              # [111:114]
                    np.array([lifted_h, both_near], dtype=np.float32),                  # [114:116]
                    vox_occ,                                                            # [116:164]
                ]
            ),
            -10.0,
            10.0,
        ).astype(np.float32)

        # 6. SINGLE Unified NSM-HOI ONNX Forward Pass -> (actions [23], gate_weights [8])!
        act_raw, gate_w = self.sess.run(self.out_names, {self.in_name: obs164[None, :]})
        act_c = np.clip(act_raw[0], -6.0, 6.0).astype(np.float32)
        filt = (NSM_ACTION_EMA_ALPHA * act_c + (1.0 - NSM_ACTION_EMA_ALPHA) * self.prev_action).astype(np.float32)
        q_tgt = np.clip(q_base + filt * self.action_scale, self.ctrl_lo, self.ctrl_hi)
        self.prev_action = filt
        self.last_gate_weights = gate_w[0].astype(np.float32)
        data.ctrl[:] = q_tgt

        # 7. Advance continuous gait phase on moving modes (1 & 3)
        self.stage_steps += 1
        if self.mode in (1, 3):
            self.gait_phase = (self.gait_phase + 0.02 / max(0.55, float(period))) % 1.0

        pitch_deg, roll_deg = torso_pitch_roll_deg(data.xquat[self.torso_bid])
        robot_fell = bool(pelvis_pos[2] < 0.48 or grav[2] > -0.40)
        box_dropped = bool(box_pos[2] < 0.42)
        return {
            "stage": self.stage,
            "mode": self.mode,
            "succeeded": self.succeeded,
            "pelvis_pos": pelvis_pos.copy(),
            "box_pos": box_pos.copy(),
            "hand_span_y": hand_span_y,
            "goal_xy_err": float(np.linalg.norm(box_pos[:2] - self.goal_b_pos[:2])),
            "torso_pitch_deg": pitch_deg,
            "torso_roll_deg": roll_deg,
            "robot_fell": robot_fell,
            "box_dropped": box_dropped,
            "gate_weights": self.last_gate_weights.copy(),
            "active_voxels": self.last_active_voxels,
        }


def _get_hud_fonts() -> tuple[Any, Any]:
    for fp in [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ]:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, 20), ImageFont.truetype(fp, 14)
            except Exception:
                pass
    f = ImageFont.load_default()
    return f, f


def overlay_nsm_hud(
    rgb: np.ndarray,
    t_s: float,
    stage: int,
    succeeded: bool,
    box_z: float,
    hand_span_y: float,
    goal_err_cm: float,
    pitch_deg: float,
    gate_weights: np.ndarray,
    active_voxels: int,
    nl_prompt: str = "",
    push_label: str = "",
) -> np.ndarray:
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img, "RGBA")
    w, _ = img.size
    box_h = 104 if nl_prompt else 78
    draw.rectangle([10, 8, w - 10, box_h], fill=(15, 23, 42, 208))
    f_title, f_sub = _get_hud_fonts()
    st_idx = 4 if (succeeded or stage >= 4) else min(stage, 3)
    st_col = (74, 222, 128, 255) if (succeeded or stage >= 4) else (56, 189, 248, 255)
    top2 = np.argsort(gate_weights)[::-1][:2]
    exp_str = f"NSM K=8 Top2: E{top2[0]}({gate_weights[top2[0]]:.2f})+E{top2[1]}({gate_weights[top2[1]]:.2f})  Vox:{active_voxels:2d}/48"

    draw.text((20, 12), f"Week 8 v4 SIGGRAPH'19 NSM-HOI (Unified MoE)  |  {STAGE_NAMES_ZH[st_idx]}", fill=st_col, font=f_title)
    draw.text(
        (20, 42),
        f"t={t_s:5.2f}s  BoxZ={box_z:.3f}m  Pitch={pitch_deg:+4.1f}°  Err={goal_err_cm:4.1f}cm  |  {exp_str}",
        fill=(226, 232, 240, 255),
        font=f_sub,
    )
    if nl_prompt:
        draw.text((20, 72), f"指令: {nl_prompt}", fill=(253, 224, 71, 255), font=f_sub)
    if push_label:
        draw.rectangle([w - 235, box_h + 8, w - 10, box_h + 38], fill=(220, 38, 38, 225))
        draw.text((w - 222, box_h + 15), push_label, fill=(255, 255, 255, 255), font=f_sub)
    return np.asarray(img)


def run_benchmark_and_showcase(
    model: mujoco.MjModel,
    ctrl: NSMHOIController,
    out_dir: Path,
    render_media: bool = True,
) -> dict[str, Any]:
    """Run exact 10-trial Mac MuJoCo 4.1 benchmark WITH strict 3.0s bolt-upright post-placement gate."""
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
        (0.95, 1.85, 1.25, 0.00, 0.00, True),   # Trial 9: +30 N mid-carry lateral push!
        (-0.95, 1.85, 1.25, 0.00, 0.00, True),  # Trial 10: -30 N mid-carry lateral push!
    ]

    trial_results = []
    for t_idx, (ang, dab, sda, slat, syaw, with_push) in enumerate(trials_cfg, 1):
        ctrl.setup_scene(data, rel_angle_rad=ang, dist_ab=dab, start_dist_a=sda, start_lat=slat, start_yaw_jit=syaw)
        max_stage = 0
        max_box_z = 0.0
        push_done, push_rem = False, 0
        final_err_cm = 999.0
        comp_s = -1.0
        fell, dropped = False, False
        post_steps = 0

        last_lf = data.xpos[ctrl.lf_bid, :2].copy()
        last_rf = data.xpos[ctrl.rf_bid, :2].copy()
        slips, s0_qarm, s0_span, s2_bz, s2_pitch, s2_roll, post_pitch, post_pz = [], [], [], [], [], [], [], []
        lk_peaks, rk_peaks = [], []

        for step_i in range(1350):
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

            if info["stage"] == 0:
                s0_qarm.append(data.qpos[20:30].copy())
                s0_span.append(info["hand_span_y"] * 100.0)
                lk_peaks.append(math.degrees(float(data.qpos[7 + 3])))
                rk_peaks.append(math.degrees(float(data.qpos[7 + 9])))
            elif info["stage"] == 2:
                s2_bz.append(float(info["box_pos"][2]) * 100.0)
                s2_pitch.append(info["torso_pitch_deg"])
                s2_roll.append(info["torso_roll_deg"])

            max_stage = max(max_stage, info["stage"])
            max_box_z = max(max_box_z, float(info["box_pos"][2]))
            final_err_cm = info["goal_xy_err"] * 100.0

            if info["robot_fell"]:
                fell = True
                break
            if info["box_dropped"]:
                dropped = True
                break
            if info["succeeded"]:
                if comp_s < 0:
                    comp_s = round(step_i * 0.02, 2)
                post_steps += 1
                post_pitch.append(abs(info["torso_pitch_deg"]))
                post_pz.append(float(info["pelvis_pos"][2]))
                if post_steps >= 150:
                    break

        post_upright_ok = (
            ctrl.succeeded
            and (post_steps >= 150)
            and (not fell)
            and (not dropped)
            and (min(post_pz) > 0.72)
            and (float(np.mean(post_pitch[-50:])) < 8.0)
        )
        lr_asym = abs(float(np.percentile(lk_peaks, 98)) - float(np.percentile(rk_peaks, 98))) if len(lk_peaks) > 20 else 0.0

        res = {
            "trial": t_idx,
            "table_b_angle_deg": round(math.degrees(ang), 1),
            "dist_ab_m": dab,
            "mid_carry_push_30N": with_push,
            "reached_s1_approach": max_stage >= 1 or ctrl.succeeded,
            "reached_s2_lifted": max_stage >= 2 or ctrl.succeeded,
            "reached_s3_carried": max_stage >= 3 or ctrl.succeeded,
            "succeeded_full_pcp": bool(post_upright_ok),
            "post3s_upright_ok": bool(post_upright_ok),
            "post3s_steps": post_steps,
            "post3s_final_pitch_deg": round(float(np.mean(post_pitch[-25:])), 2) if post_pitch else 99.0,
            "post3s_min_pelvis_z_m": round(float(min(post_pz)), 3) if post_pz else 0.0,
            "s0_arm_hf_psd_pct": round(compute_hf_psd_pct(s0_qarm), 2),
            "s0_mean_dspan_cm": round(float(np.mean(np.abs(np.diff(s0_span)))), 3) if len(s0_span) > 2 else 0.0,
            "s2_box_z_std_cm": round(float(np.std(s2_bz)), 2) if s2_bz else 0.0,
            "s2_torso_pitch_rms_deg": round(float(np.sqrt(np.mean(np.square(s2_pitch)))), 2) if s2_pitch else 0.0,
            "s2_torso_roll_rms_deg": round(float(np.sqrt(np.mean(np.square(s2_roll)))), 2) if s2_roll else 0.0,
            "lr_knee_asym_deg": round(lr_asym, 2),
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
            f"S3={int(res['reached_s3_carried'])} SUCC+3s={int(res['succeeded_full_pcp'])} "
            f"armPSD={res['s0_arm_hf_psd_pct']:4.1f}% pitchRMS={res['s2_torso_pitch_rms_deg']:4.1f}deg "
            f"postPitch={res['post3s_final_pitch_deg']:4.1f}deg err={res['final_goal_xy_err_cm']:4.1f}cm t={comp_s}s",
            flush=True,
        )

    n = len(trial_results)
    succ_list = [r for r in trial_results if r["succeeded_full_pcp"]]
    push_list = [r for r in trial_results if r["mid_carry_push_30N"]]
    summary = {
        "version": "week8_v4_nsm_siggraph19",
        "num_trials": n,
        "s0_approach_rate": round(sum(r["reached_s1_approach"] for r in trial_results) / n, 3),
        "s1_pick_lift_rate": round(sum(r["reached_s2_lifted"] for r in trial_results) / n, 3),
        "s2_carry_arrive_rate": round(sum(r["reached_s3_carried"] for r in trial_results) / n, 3),
        "s3_full_pick_carry_place_and_3s_upright_rate": round(len(succ_list) / n, 3),
        "push_30N_success_rate": round(sum(r["succeeded_full_pcp"] for r in push_list) / max(1, len(push_list)), 3),
        "mean_s0_arm_hf_psd_pct": round(float(np.mean([r["s0_arm_hf_psd_pct"] for r in trial_results])), 2),
        "mean_lr_knee_asym_deg": round(float(np.mean([r["lr_knee_asym_deg"] for r in trial_results])), 2),
        "mean_s2_box_z_std_cm": round(float(np.mean([r["s2_box_z_std_cm"] for r in trial_results if r["reached_s2_lifted"]])) if any(r["reached_s2_lifted"] for r in trial_results) else 0.0, 2),
        "mean_s2_torso_pitch_rms_deg": round(float(np.mean([r["s2_torso_pitch_rms_deg"] for r in trial_results if r["reached_s2_lifted"]])) if any(r["reached_s2_lifted"] for r in trial_results) else 0.0, 2),
        "mean_s2_torso_roll_rms_deg": round(float(np.mean([r["s2_torso_roll_rms_deg"] for r in trial_results if r["reached_s2_lifted"]])) if any(r["reached_s2_lifted"] for r in trial_results) else 0.0, 2),
        "mean_post3s_final_pitch_deg": round(float(np.mean([r["post3s_final_pitch_deg"] for r in succ_list])), 2) if succ_list else 99.0,
        "mean_post3s_min_pelvis_z_m": round(float(np.mean([r["post3s_min_pelvis_z_m"] for r in succ_list])), 3) if succ_list else 0.0,
        "mean_final_goal_xy_err_cm": round(float(np.mean([r["final_goal_xy_err_cm"] for r in succ_list])), 2) if succ_list else 99.0,
        "mean_stance_slip_mps": round(float(np.mean([r["stance_slip_mps"] for r in trial_results])), 3),
        "mean_completion_s": round(float(np.mean([r["completion_s"] for r in succ_list])), 2) if succ_list else -1.0,
        "trials": trial_results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "g1_23dof_hoi_pcp_eval.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "g1_23dof_hoi_pcp_v4_eval.json").write_text(json.dumps(summary, indent=2))

    if not render_media:
        return summary

    # =========================================================================
    # HD Showcase Render on Trial 9 (+54.4 deg, 1.85 m, +30 N push + 3.0s stand!)
    # =========================================================================
    nl_prompt = "把A桌上的物理箱子自主搬运到B桌绿色目标区（SIGGRAPH'19 NSM 单一融合网络 · 抗 +30 N 侧推 · 笔直站立 3.0s）"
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
    ts_l, bz_l, span_l, pitch_l, rob_xy_l, box_xy_l, gates_l, stage_l = [], [], [], [], [], [], [], []
    push_done, push_rem = False, 0
    post_succ_steps = 0

    for step_i in range(1200):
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
        pitch_l.append(float(info["torso_pitch_deg"]))
        rob_xy_l.append(info["pelvis_pos"][:2].copy())
        box_xy_l.append(info["box_pos"][:2].copy())
        gates_l.append(info["gate_weights"].copy())
        stage_l.append(int(info["stage"]))

        if step_i % 2 == 0:
            cam.azimuth = 128.0 + 18.0 * math.sin(0.22 * t_s)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            hud_rgb = overlay_nsm_hud(
                rgb,
                t_s,
                info["stage"],
                info["succeeded"],
                float(info["box_pos"][2]),
                float(info["hand_span_y"]),
                info["goal_xy_err"] * 100.0,
                info["torso_pitch_deg"],
                info["gate_weights"],
                info["active_voxels"],
                nl_prompt=nl_prompt,
                push_label=push_lab,
            )
            frames.append(hud_rgb)

            # Capture 8 clean keyframe milestones
            if ("0_s0" not in captured_tags) and info["stage"] == 0 and ctrl.stage_steps >= 45:
                shots.append((f"1. Empty Walk (t={t_s:.1f}s)", hud_rgb)); captured_tags.add("0_s0")
            elif ("1_s1a" not in captured_tags) and info["stage"] == 1 and ctrl.stage_steps >= 1:
                shots.append((f"2. Rubber-Palm Clamp (t={t_s:.1f}s)", hud_rgb)); captured_tags.add("1_s1a")
            elif ("2_s1b" not in captured_tags) and info["stage"] == 1 and info["box_pos"][2] > BOX_REST_Z + 0.06:
                shots.append((f"3. Physical Lift (t={t_s:.1f}s)", hud_rgb)); captured_tags.add("2_s1b")
            elif ("3_s2a" not in captured_tags) and info["stage"] == 2 and ctrl.stage_steps >= 40:
                shots.append((f"4. Symmetric Turn Carry (t={t_s:.1f}s)", hud_rgb)); captured_tags.add("3_s2a")
            elif ("4_push" not in captured_tags) and push_rem > 0:
                shots.append((f"5. +30 N Lateral Push (t={t_s:.1f}s)", hud_rgb)); captured_tags.add("4_push")
            elif ("5_s2b" not in captured_tags) and info["stage"] == 2 and push_done and push_rem == 0 and float(np.linalg.norm(ctrl.stand_b_xy - info["pelvis_pos"][:2])) < 0.70:
                shots.append((f"6. Approach Table B (t={t_s:.1f}s)", hud_rgb)); captured_tags.add("5_s2b")
            elif ("6_s3" not in captured_tags) and info["stage"] == 3 and ctrl.stage_steps >= 6:
                shots.append((f"7. Place & Release (t={t_s:.1f}s)", hud_rgb)); captured_tags.add("6_s3")
            elif ("7_s4" not in captured_tags) and info["succeeded"] and post_succ_steps >= 125:
                shots.append((f"8. 3.0s Upright Stand (t={t_s:.1f}s)", hud_rgb)); captured_tags.add("7_s4")

        if info["robot_fell"] or info["box_dropped"]:
            break
        if info["succeeded"]:
            post_succ_steps += 1
            if post_succ_steps >= 150:
                break

    renderer.close()

    # Save MP4 & GIF
    mp4_path = out_dir / "g1_23dof_hoi_pcp_showcase.mp4"
    gif_path = out_dir / "g1_23dof_hoi_pcp_showcase.gif"
    imageio.mimsave(str(mp4_path), frames, fps=25, macro_block_size=None)
    gif_frames = [np.asarray(Image.fromarray(f).resize((560, 360), Image.Resampling.LANCZOS)) for f in frames[::2]]
    imageio.mimsave(str(gif_path), gif_frames, fps=12, loop=0)

    # Save 8-frame filmstrip
    while len(shots) < 8 and frames:
        idx = min(len(frames) - 1, int(len(frames) * len(shots) / 8))
        shots.append((f"Frame {len(shots)+1}", frames[idx]))
    fig, axes = plt.subplots(2, 4, figsize=(18, 7.6), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    for ax, (cap, fr) in zip(axes.flat, shots[:8]):
        ax.imshow(fr)
        ax.set_title(cap, color="#e2e8f0", fontsize=11, fontweight="bold", pad=5)
        ax.axis("off")
    fig.suptitle(
        "Week 8 v4: SIGGRAPH Asia 2019 Neural State Machine (NSM-HOI) — Single Unified K=8 MoE Policy (+30 N Push + 3.0s Stand)",
        color="#38bdf8",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(str(out_dir / "g1_23dof_hoi_pcp_filmstrip.png"), facecolor=fig.get_facecolor())
    plt.close(fig)

    # Save 5-panel Publication Telemetry WITH Live K=8 NSM Expert Gating Stackplot!
    ts_arr = np.array(ts_l)
    gates_arr = np.array(gates_l)  # [T, 8]
    rob_xy = np.array(rob_xy_l)
    box_xy = np.array(box_xy_l)

    fig = plt.figure(figsize=(15.5, 9.8), dpi=140)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.15], hspace=0.38, wspace=0.22)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(ts_arr, bz_l, lw=2.2, color="#0284c7", label="Box Center Z (m)")
    ax1.axhline(BOX_REST_Z, ls="--", color="#64748b", lw=1.2, label=f"Table Rest Z ({BOX_REST_Z:.2f} m)")
    ax1.set_title("1. Real Rigid-Body Box Elevation Z(t) (ZERO Fake Welds)", fontweight="bold")
    ax1.set_ylabel("Height (m)"); ax1.grid(alpha=0.3); ax1.legend(loc="lower right", fontsize=8)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(ts_arr, pitch_l, lw=2.0, color="#ea580c", label="Torso Pitch (deg)")
    ax2.axhline(0.0, ls="--", color="#64748b", lw=1.0)
    ax2.fill_between(ts_arr, -5.0, 5.0, color="#bbf7d0", alpha=0.25, label="±5° Upright Band")
    ax2.set_title("2. Torso Pitch Stability Across Pick, +30 N Push & 3.0s Post-Place", fontweight="bold")
    ax2.set_ylabel("Pitch (deg)"); ax2.grid(alpha=0.3); ax2.legend(loc="upper right", fontsize=8)

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(ts_arr, span_l, lw=2.0, color="#7c3aed", label="Bilateral Rubber-Palm Span (cm)")
    ax3.axhline(BOX_HALF_Y * 200.0, ls="--", color="#dc2626", lw=1.2, label="Box Width (24.0 cm)")
    ax3.set_title("3. Bilateral Rubber-Palm Span (Clamp -> Carry -> Release)", fontweight="bold")
    ax3.set_ylabel("Span (cm)"); ax3.grid(alpha=0.3); ax3.legend(loc="upper right", fontsize=8)

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(rob_xy[:, 0], rob_xy[:, 1], lw=2.2, color="#0f766e", label="G1 Pelvis Path")
    ax4.plot(box_xy[:, 0], box_xy[:, 1], lw=1.8, ls="--", color="#d97706", label="0.65 kg Box Path")
    ax4.scatter([ctrl.table_a_pos[0]], [ctrl.table_a_pos[1]], s=120, marker="s", color="#3b82f6", label="Table A")
    ax4.scatter([ctrl.table_b_pos[0]], [ctrl.table_b_pos[1]], s=120, marker="s", color="#16a34a", label="Table B Goal")
    ax4.set_title("4. Top-Down Pick-Carry-Place Trajectory (Table A -> Table B)", fontweight="bold")
    ax4.set_xlabel("X (m)"); ax4.set_ylabel("Y (m)"); ax4.axis("equal"); ax4.grid(alpha=0.3); ax4.legend(loc="best", fontsize=8)

    ax5 = fig.add_subplot(gs[2, :])
    colors = ["#2563eb", "#0891b2", "#16a34a", "#84cc16", "#eab308", "#f97316", "#dc2626", "#9333ea"]
    ax5.stackplot(
        ts_arr,
        *[gates_arr[:, k] for k in range(NSM_NUM_EXPERTS)],
        labels=[f"Expert {k}" for k in range(NSM_NUM_EXPERTS)],
        colors=colors,
        alpha=0.88,
    )
    # Mark phase boundaries cleanly on the NSM gating plot
    st_arr = np.array(stage_l)
    for sc in np.where(np.diff(st_arr) != 0)[0]:
        tx = ts_arr[sc + 1]
        ax5.axvline(tx, color="#0f172a", ls="--", lw=1.4)
        ax5.text(tx + 0.08, 0.92, f"S{st_arr[sc+1]}", color="#0f172a", fontsize=9, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.85, edgecolor="none"))
    ax5.set_ylim(0.0, 1.0)
    ax5.set_xlim(ts_arr[0], ts_arr[-1])
    ax5.set_title("5. Live SIGGRAPH Asia 2019 NSM Gating Weights ω₁(t)…ω₈(t) (Continuous Weight-Blended MoE — Zero Policy Swaps!)", fontweight="bold")
    ax5.set_xlabel("Time (s)"); ax5.set_ylabel("Expert Weight ωₖ")
    ax5.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=8, fontsize=8.5, frameon=False)

    fig.suptitle(
        f"Week 8 v4 (NSM-HOI) Mac Native MuJoCo 4.1 Telemetry — 10-Trial Strict 3.0s Gate: {len(succ_list)}/{n} ({100*len(succ_list)/n:.0f}%)",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(str(out_dir / "g1_23dof_hoi_pcp_telemetry.png"), bbox_inches="tight")
    plt.close(fig)
    return summary


def run_interactive_viewer(model: mujoco.MjModel, ctrl: NSMHOIController, rel_angle_rad: float = 0.95, dist_ab: float = 1.85) -> None:
    """Interactive macOS mjpython viewer with natural-language terminal commands & manual lateral pushes."""
    import mujoco.viewer as mj_viewer

    data = mujoco.MjData(model)
    ctrl.setup_scene(data, rel_angle_rad=rel_angle_rad, dist_ab=dist_ab)

    cmd_q: queue.Queue[str] = queue.Queue()
    stop_ev = threading.Event()

    def _stdin_loop() -> None:
        print(
            "\n=== Week 8 v4 (SIGGRAPH Asia 2019 NSM-HOI) Interactive Viewer ===\n"
            "  输入自然语言指令控制任务（随时可回车触发）:\n"
            "    - '左' / 'left'   : 搬运箱子到左前 B 桌 (+54.4°)\n"
            "    - '右' / 'right'  : 搬运箱子到右前 B 桌 (-54.4°)\n"
            "    - '远' / 'far'    : 搬运箱子到远距 B 桌 (+65.9°, 1.95 m)\n"
            "    - '推' / 'push'   : 立即施加 ±30 N 侧向推搡测试抗扰\n"
            "    - 'quit'          : 退出仿真\n",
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

    th = threading.Thread(target=_stdin_loop, daemon=True)
    th.start()

    push_rem = 0
    push_vec = np.zeros(3, dtype=np.float64)

    with mj_viewer.launch_passive(model, data) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = ctrl.pelvis_bid
        v.cam.distance = 2.85
        v.cam.elevation = -20.0
        v.cam.azimuth = 132.0

        while v.is_running():
            t0 = time.perf_counter()
            while not cmd_q.empty():
                raw = cmd_q.get_nowait()
                if not raw:
                    continue
                parsed = parse_nl_hoi_command(raw)
                if parsed["action"] == "quit":
                    stop_ev.set()
                    return
                elif parsed["action"] == "push":
                    push_vec[:] = parsed["force"]
                    push_rem = 10
                    print(f"  [NL] 施加外力推搡: {parsed['label']}", flush=True)
                elif parsed["action"] == "mission":
                    ctrl.setup_scene(data, rel_angle_rad=parsed["rel_angle_rad"], dist_ab=parsed["dist_ab"])
                    print(f"  [NL] 启动 NSM-HOI 自主搬运 -> {parsed['desc']}", flush=True)

            info = ctrl.step_control(data)
            data.xfrc_applied[:] = 0.0
            if push_rem > 0:
                data.xfrc_applied[ctrl.pelvis_bid, 0:3] = push_vec
                push_rem -= 1

            for _ in range(4):
                mujoco.mj_step(model, data)
            v.sync()

            dt_rem = 0.02 - (time.perf_counter() - t0)
            if dt_rem > 0:
                time.sleep(dt_rem)
    stop_ev.set()


def main() -> None:
    p = argparse.ArgumentParser(description="Week 8 v4 SIGGRAPH Asia 2019 NSM-HOI Mac Simulator")
    p.add_argument("--mjcf", type=str, default=str(REPO_ROOT / "assets_robots/g1_description/g1_23dof.xml"))
    p.add_argument("--nsm_onnx", type=str, default=str(REPO_ROOT / "checkpoints/g1_23dof_hoi_nsm_v4_mjwarp.onnx"))
    p.add_argument("--gait_bank", type=str, default=str(REPO_ROOT / "motion_prior/g1_ai4anim_gait_bank_v2.npz"))
    p.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "assets"))
    p.add_argument("--benchmark", action="store_true", help="Run 10-trial benchmark & render showcase/telemetry")
    p.add_argument("--no_media", action="store_true", help="Skip MP4/GIF/PNG rendering (fast eval only)")
    p.add_argument("--viewer", action="store_true", help="Launch interactive macOS mjpython viewer")
    p.add_argument("--angle_deg", type=float, default=54.4)
    p.add_argument("--dist_ab", type=float, default=1.85)
    args = p.parse_args()

    mjcf_path = Path(args.mjcf)
    if not mjcf_path.exists():
        alt = Path.home() / "Documents/OmniEmbodiedAISimulation/assets_robots/g1_description/g1_23dof.xml"
        if alt.exists():
            mjcf_path = alt

    model, _ = build_g1_hoi_mjcf_model(str(mjcf_path), visual_studio=True)
    ctrl = NSMHOIController(model, nsm_onnx_path=args.nsm_onnx, gait_bank_path=args.gait_bank)

    if args.viewer:
        run_interactive_viewer(model, ctrl, rel_angle_rad=math.radians(args.angle_deg), dist_ab=args.dist_ab)
    else:
        summary = run_benchmark_and_showcase(model, ctrl, Path(args.out_dir), render_media=not args.no_media)
        print("\n=== Week 8 v4 (SIGGRAPH Asia 2019 NSM-HOI) 10-Trial Mac Benchmark ===", flush=True)
        print(json.dumps({k: v for k, v in summary.items() if k != "trials"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
