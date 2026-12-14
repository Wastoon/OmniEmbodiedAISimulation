"""Week 20 (Milestone 25): End-to-End Unified Natural-Language Embodied Scene Agent!

Connects the complete 3-layer hierarchy with ZERO policy switching and ZERO teleportation:
  1. Top Brain:    Grasp-Affordance-Aware LLM Task-Graph Planner (`sim/llm_task_graph_planner.py`)
                   parses arbitrary Chinese/English multi-step commands + auto-replans unreachable objects/tables!
  2. Grasp Prior:  Week 19 Plan B `DexGraspAnything-Inspire` Physics-Guided Diffusion ONNX (~70 ms DDIM)
                   synthesizes zero-penetration 5-finger grasp poses for seen & unseen 3D `.stl` objects!
  3. Whole-Body:   Week 20 Unified 41-DoF `Omni-NSM v6` (K=12 Weight-Blended MoE ONNX)
                   drives ALL 41 active DoFs (12 legs + 3 waist + 14 arms + 12 Inspire active fingers -> 53 actuators)
                   at 50 Hz across Mode 0 (LOCO_NAV), Mode 1 (GRASP_LIFT), Mode 2 (CARRY_WALK), Mode 3 (SKILLS)!

Usage on macOS (live MuJoCo 3D room window):
  mjpython sim/w20_unified_nl_scene_agent.py --viewer \
    --prompt "把吧台上的摆件拿到咖啡桌上放稳，然后挥挥手"
  mjpython sim/w20_unified_nl_scene_agent.py --viewer --interactive
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer as mj_viewer
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "sim"))

import g1_29dof_inspire_utils as gu
from dexgrasp_inspire_diffusion import DexGraspAnythingInspireSampler
from dexgrasp_inspire_solver import (
    DexGraspSolution,
    audit_scene_grasp_affordances,
    compute_table_edge_dock,
    solve_dexgrasp_inspire,
)
from esdf_navigator import ESDFMap
from g1_23dof_omni_nsm_v5_sim import quat_to_yaw_np, wrap_angle_np, yaw_to_quat_np
from g1_23dof_sim2sim_mujoco import inv_quat_np, quat_rotate_np
from omni_nsm_v6_41dof_network import ACT_SCALE_41_NP, OBS_DIM_V6
from w18_true_contact_dex_agent import (
    _pick_spawn_for_object,
    _rot_mat_to_quat_wxyz,
    _select_scene_target_from_plan,
    build_true_contact_inspire_room_scene,
)
from w20_omni_nsm_v6_mjwarp_env import (
    ARM14_CARRY_NP,
    INSPIRE_OPEN_12_NP,
    INSPIRE_SQUEEZE_12_NP,
)


class UnifiedOmniNSMv6Executor:
    """50 Hz Whole-Body 41-DoF Unified MoE ONNX Executor inside arbitrary compiled static 3D scenes!"""

    def __init__(
        self,
        g1_inspire_xml: str | Path,
        compiled_dir: str | Path,
        omni_v6_onnx: str | Path,
        spawn_xy: np.ndarray,
        spawn_yaw: float,
        detach_obj_meta: dict[str, Any],
        dest_surface: dict[str, Any] | None = None,
        diff_onnx: str | Path | None = None,
        diff_meta: str | Path | None = None,
        viewer: Any = None,
        viewer_speed: float = 1.0,
        viewer_follow: bool = True,
    ) -> None:
        self.g1_xml = Path(g1_inspire_xml).resolve()
        self.compiled_dir = Path(compiled_dir).resolve()
        self.viewer = viewer
        self.viewer_speed = max(0.1, float(viewer_speed))
        self.viewer_follow = bool(viewer_follow)
        self._last_viewer_t = time.perf_counter()
        self.esdf_map = ESDFMap(self.compiled_dir)

        self.model, self.data, self.meta = build_true_contact_inspire_room_scene(
            self.g1_xml, self.compiled_dir, spawn_xy, spawn_yaw, detach_obj_meta=detach_obj_meta, dest_surface=dest_surface
        )
        self.ik_data = mujoco.MjData(self.model)

        # ONE SINGLE Unified 41-DoF MoE ONNX controlling ALL 41 active DoFs (53 actuators)!
        self.omni_sess = ort.InferenceSession(str(omni_v6_onnx), providers=["CPUExecutionProvider"])
        self.omni_in = self.omni_sess.get_inputs()[0].name

        # Plan B Diffusion ONNX Grasp Generator
        self.diff_onnx = Path(diff_onnx).resolve() if diff_onnx else (REPO_ROOT / "checkpoints/dexgrasp_anything_inspire_diff.onnx")
        self.diff_meta = Path(diff_meta).resolve() if diff_meta else (REPO_ROOT / "checkpoints/dexgrasp_anything_inspire_diff_meta.json")
        self._diff_sampler = (
            DexGraspAnythingInspireSampler(self.diff_onnx, self.diff_meta, self.g1_xml, device="cpu")
            if (self.diff_onnx.exists() and self.diff_meta.exists())
            else None
        )

        # 41-DoF index mappings + 12 mimic links
        self.q41_qpos_idx = [self.meta["jname_to_qpos"][n] for n in gu.G1_41_ACT_JOINTS]
        self.q41_qvel_idx = [self.meta["jname_to_qvel"][n] for n in gu.G1_41_ACT_JOINTS]
        self.q41_act_idx = [self.meta["jname_to_act"][n] for n in gu.G1_41_ACT_JOINTS]
        self.q41_lo = np.array([self.model.jnt_range[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n), 0] for n in gu.G1_41_ACT_JOINTS], dtype=np.float32)
        self.q41_hi = np.array([self.model.jnt_range[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n), 1] for n in gu.G1_41_ACT_JOINTS], dtype=np.float32)
        self.default_41 = gu.G1_41_DEFAULT_ANGLES.copy()
        self.act_scale_41 = ACT_SCALE_41_NP.copy()
        self.mimic_pairs_41 = [
            (self.meta["jname_to_act"][m_j], gu.G1_41_ACT_JOINTS.index(drv_j), float(mult))
            for m_j, (drv_j, mult) in gu.INSPIRE_12_MIMIC_MAP.items()
            if m_j in self.meta["jname_to_act"] and drv_j in gu.G1_41_ACT_JOINTS
        ]

        # Arm indices for precision table-edge docking IK trim
        self.l_arm_qpos = self.q41_qpos_idx[15:22]
        self.r_arm_qpos = self.q41_qpos_idx[22:29]
        self.l_arm_dof = self.q41_qvel_idx[15:22]
        self.r_arm_dof = self.q41_qvel_idx[22:29]
        self.l_arm_lo, self.l_arm_hi = self.q41_lo[15:22], self.q41_hi[15:22]
        self.r_arm_lo, self.r_arm_hi = self.q41_lo[22:29], self.q41_hi[22:29]

        self.torso_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.l_ankle_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.r_ankle_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.obj_bid = self.meta["obj_bid"]
        self.l_hand_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "L_hand_base_link")
        self.r_hand_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "R_hand_base_link")
        self.l_palm_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "L_hand_base_link_palm_site")
        self.r_palm_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "R_hand_base_link_palm_site")
        self.rt_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "R_thumb_distal_tip_site")
        self.ri_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "R_index_intermediate_tip_site")

        self.cmd_scale = np.array([2.0, 2.0, 0.25], dtype=np.float32)
        self.last_act41 = np.zeros(41, dtype=np.float32)
        self.vel_cmd_filt = np.zeros(3, dtype=np.float32)
        self.phase = 0.0
        self.step_idx = 0
        self.fell = False
        self.current_phase = "idle"
        self.max_pen_mm = 0.0
        self.collision_steps = 0
        self.min_esdf_clr_m = 9.9
        self.hit_body_tally: dict[str, int] = {}
        self.max_obj_step_jump_cm = 0.0
        self.prev_obj_pos: np.ndarray | None = None
        self.peak_contact_count = 0
        self.peak_contact_force_n = 0.0
        self.carry_vz_abs_log: list[float] = []
        # Planted-feet stand-still telemetry (Omni-NSM v6.1!)
        self.z_ankle_rest = 0.0384
        self.prev_foot_l_xy: np.ndarray | None = None
        self.prev_foot_r_xy: np.ndarray | None = None
        self.stand_steps = 0
        self.stand_foot_lift_steps = 0
        self.stand_foot_vel_log: list[float] = []
        self.stand_max_foot_lift_mm = 0.0

        self.reset_at_spawn(spawn_xy, spawn_yaw)

    def reset_stand_telemetry(self) -> None:
        self.stand_steps = 0
        self.stand_foot_lift_steps = 0
        self.stand_foot_vel_log = []
        self.stand_max_foot_lift_mm = 0.0

    def reset_at_spawn(self, spawn_xy: np.ndarray, spawn_yaw: float) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = [float(spawn_xy[0]), float(spawn_xy[1]), 0.775]
        self.data.qpos[3:7] = yaw_to_quat_np(float(spawn_yaw))
        q_stance12 = np.array([-0.22, 0.025, 0.0, 0.44, -0.18, -0.025, -0.22, -0.025, 0.0, 0.44, -0.18, 0.025], np.float32)
        for i, qi in enumerate(self.q41_qpos_idx):
            self.data.qpos[qi] = float(q_stance12[i] if i < 12 else self.default_41[i])
        for m_j, (drv_j, mult) in gu.INSPIRE_12_MIMIC_MAP.items():
            self.data.qpos[self.meta["jname_to_qpos"][m_j]] = self.data.qpos[self.meta["jname_to_qpos"][drv_j]] * mult
        self.data.qvel[:] = 0.0
        self.last_act41[:] = 0.0
        self.vel_cmd_filt[:] = 0.0
        self.phase = 0.0

        oq = self.meta["obj_qadr"]
        dm = self.meta["detach_obj_meta"]
        self.data.qpos[oq : oq + 3] = [float(dm["center"][0]), float(dm["center"][1]), float(dm["z_min"]) + 0.5 * float(dm["size_m"][2]) + 0.001]
        self.data.qpos[oq + 3 : oq + 7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(self.model, self.data)
        self.prev_obj_pos = self.data.xpos[self.obj_bid].copy()
        self.prev_foot_l_xy = self.data.xpos[self.l_ankle_bid, 0:2].copy()
        self.prev_foot_r_xy = self.data.xpos[self.r_ankle_bid, 0:2].copy()
        # Brief 18-step (0.36s) planted-feet stand settle so both feet seat solidly on floor
        for _ in range(18):
            self.step_omni_v6(mode_id=0, vel_cmd=(0.0, 0.0, 0.0))
        self.z_ankle_rest = float(0.5 * (self.data.xpos[self.l_ankle_bid, 2] + self.data.xpos[self.r_ankle_bid, 2]))
        self.fell = False
        self.max_obj_step_jump_cm = 0.0
        self.prev_obj_pos = self.data.xpos[self.obj_bid].copy()
        self.reset_stand_telemetry()

    def attach_viewer(self, follow: bool = True, speed: float = 1.0) -> Any:
        try:
            v = mj_viewer.launch_passive(self.model, self.data)
        except RuntimeError as e:
            raise RuntimeError(f"{e}\n[Hint] On macOS run with `mjpython`: mjpython sim/w20_unified_nl_scene_agent.py --viewer") from e
        self.viewer = v
        self.viewer_follow = bool(follow)
        self.viewer_speed = max(0.1, float(speed))
        px, py, pz = float(self.data.qpos[0]), float(self.data.qpos[1]), float(self.data.qpos[2])
        v.cam.lookat[:] = [px, py, max(0.85, pz + 0.15)]
        v.cam.distance = 2.9
        v.cam.elevation = -22.0
        v.cam.azimuth = math.degrees(quat_to_yaw_np(self.data.qpos[3:7])) + 145.0
        v.sync()
        self._last_viewer_t = time.perf_counter()
        return v

    def _measure_hand_object_contacts(self) -> tuple[int, float, int, list[str]]:
        hand_g = self.meta["hand_geom_ids"]
        obj_g = self.meta["obj_geom_ids"]
        sup_g = self.meta["support_geom_ids"] | self.meta["scene_vcol_ids"]
        n_ho, f_ho, n_ot = 0, 0.0, 0
        links = set()
        cf = np.zeros(6, dtype=np.float64)
        for ci in range(int(self.data.ncon)):
            c = self.data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in hand_g and g2 in obj_g) or (g2 in hand_g and g1 in obj_g):
                n_ho += 1
                mujoco.mj_contactForce(self.model, self.data, ci, cf)
                f_ho += max(0.0, float(cf[0]))
                hg = g1 if g1 in hand_g else g2
                links.add(mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[hg])) or "hand")
            elif (g1 in obj_g and g2 in sup_g) or (g2 in obj_g and g1 in sup_g):
                n_ot += 1
        return n_ho, f_ho, n_ot, sorted(links)

    def _solve_arm_ik(
        self,
        l_palm_tgt: np.ndarray | None = None,
        l_hand_rot_tgt: np.ndarray | None = None,
        r_palm_tgt: np.ndarray | None = None,
        r_hand_rot_tgt: np.ndarray | None = None,
        q_arm_seed: np.ndarray | None = None,
        n_iters: int = 8,
    ) -> np.ndarray:
        self.ik_data.qpos[:] = self.data.qpos[:]
        if q_arm_seed is not None:
            for i, qi in enumerate(self.l_arm_qpos):
                self.ik_data.qpos[qi] = float(q_arm_seed[i])
            for i, qi in enumerate(self.r_arm_qpos):
                self.ik_data.qpos[qi] = float(q_arm_seed[7 + i])
        q_rest_l = np.array([-0.45, 0.22, -0.15, 0.35, 0.0, 0.0, 0.0], dtype=np.float64)
        q_rest_r = np.array([-0.45, -0.22, 0.15, 0.35, 0.0, 0.0, 0.0], dtype=np.float64)
        q_out_l = np.array([self.ik_data.qpos[qi] for qi in self.l_arm_qpos], dtype=np.float64)
        q_out_r = np.array([self.ik_data.qpos[qi] for qi in self.r_arm_qpos], dtype=np.float64)
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        for _ in range(n_iters):
            mujoco.mj_kinematics(self.model, self.ik_data)
            mujoco.mj_comPos(self.model, self.ik_data)
            for p_tgt, R_tgt, sid, hbid, q_idx, dof_idx, lo, hi, q_rest, q_cur in [
                (l_palm_tgt, l_hand_rot_tgt, self.l_palm_sid, self.l_hand_bid, self.l_arm_qpos, self.l_arm_dof, self.l_arm_lo, self.l_arm_hi, q_rest_l, q_out_l),
                (r_palm_tgt, r_hand_rot_tgt, self.r_palm_sid, self.r_hand_bid, self.r_arm_qpos, self.r_arm_dof, self.r_arm_lo, self.r_arm_hi, q_rest_r, q_out_r),
            ]:
                if p_tgt is None:
                    continue
                e_pos = np.asarray(p_tgt, dtype=np.float64) - self.ik_data.site_xpos[sid]
                mujoco.mj_jacSite(self.model, self.ik_data, jacp, jacr, sid)
                Jp = jacp[:, dof_idx]
                if R_tgt is not None:
                    q_des = _rot_mat_to_quat_wxyz(R_tgt)
                    e_rot = np.zeros(3, dtype=np.float64)
                    mujoco.mju_subQuat(e_rot, q_des, self.ik_data.xquat[hbid])
                    e_rot_w = self.ik_data.xmat[hbid].reshape(3, 3) @ e_rot
                    J = np.vstack([Jp, 0.22 * jacr[:, dof_idx]])
                    err = np.concatenate([e_pos, 0.22 * e_rot_w])
                else:
                    J, err = Jp, e_pos
                JJt = J @ J.T + 0.0036 * np.eye(J.shape[0])
                J_pinv = J.T @ np.linalg.solve(JJt, np.eye(J.shape[0]))
                dq = np.clip(J_pinv @ err + 0.08 * ((np.eye(7) - J_pinv @ J) @ (q_rest - q_cur)), -0.25, 0.25)
                q_cur[:] = np.clip(q_cur + dq, lo, hi)
                for k_i, qi in enumerate(q_idx):
                    self.ik_data.qpos[qi] = q_cur[k_i]
        return np.concatenate([q_out_l, q_out_r]).astype(np.float32)

    def step_omni_v6(
        self,
        mode_id: int = 0,
        vel_cmd: tuple[float, float, float] = (0.0, 0.0, 0.0),
        l_palm_tgt_torso: np.ndarray | None = None,
        r_palm_tgt_torso: np.ndarray | None = None,
        finger_tgt_12: np.ndarray | None = None,
        squeeze_gate: float = 0.0,
        arm_skill_ref_14: np.ndarray | None = None,
        ik_arm14_assist: np.ndarray | None = None,
        ik_assist_blend: float = 0.0,
    ) -> dict[str, Any]:
        """Execute ONE 50 Hz unified whole-body step driven by our SINGLE 41-DoF Omni-NSM v6.1 MoE ONNX!"""
        # Mode 1 (GRASP_LIFT) & Mode 3 (EXPRESSIVE_SKILL) are strictly planted-feet stationary modes!
        raw_cmd = (0.0, 0.0, 0.0) if mode_id in (1, 3) else vel_cmd
        self.vel_cmd_filt = 0.72 * self.vel_cmd_filt + 0.28 * np.array(raw_cmd, dtype=np.float32)
        if mode_id in (1, 3):
            self.vel_cmd_filt[:] = 0.0
        is_standing = (mode_id in (1, 3)) or (math.hypot(float(self.vel_cmd_filt[0]), float(self.vel_cmd_filt[1])) < 0.05 and abs(float(self.vel_cmd_filt[2])) < 0.06)

        bq = self.data.qpos[3:7].astype(np.float32)
        pg = quat_rotate_np(inv_quat_np(bq), np.array([0.0, 0.0, -1.0], np.float32))
        ang_vel = self.data.qvel[3:6].astype(np.float32)
        q41 = np.array([self.data.qpos[i] for i in self.q41_qpos_idx], dtype=np.float32)
        dq41 = np.array([self.data.qvel[i] for i in self.q41_qvel_idx], dtype=np.float32)

        tp = self.data.xpos[self.torso_bid].astype(np.float32)
        tR = self.data.xmat[self.torso_bid].reshape(3, 3).astype(np.float32)
        l_palm_t = tR.T @ (self.data.site_xpos[self.l_palm_sid].astype(np.float32) - tp)
        r_palm_t = tR.T @ (self.data.site_xpos[self.r_palm_sid].astype(np.float32) - tp)
        pL_tgt = np.array([0.28, 0.16, 0.02], np.float32) if l_palm_tgt_torso is None else np.asarray(l_palm_tgt_torso, np.float32)
        pR_tgt = np.array([0.28, -0.16, 0.02], np.float32) if r_palm_tgt_torso is None else np.asarray(r_palm_tgt_torso, np.float32)
        f12_tgt = INSPIRE_OPEN_12_NP if finger_tgt_12 is None else np.asarray(finger_tgt_12, np.float32)
        sk14 = np.zeros(14, np.float32) if arm_skill_ref_14 is None else np.asarray(arm_skill_ref_14, np.float32)

        obj_p = self.data.xpos[self.obj_bid].astype(np.float32)
        obj_rel_raw = tR.T @ (obj_p - tp)
        # Match v6.1 training distribution: zero obj_rel_t when object is not in-hand (> 0.65m away),
        # and clamp to trained chest-carry envelope when holding high-bar objects!
        if mode_id in (1, 2) and float(np.linalg.norm(obj_rel_raw)) < 0.65:
            obj_rel_t = np.clip(obj_rel_raw, np.array([0.12, -0.25, -0.15], np.float32), np.array([0.48, 0.25, 0.28], np.float32))
        else:
            obj_rel_t = np.zeros(3, np.float32)

        q_rel = q41 - self.default_41
        dq_obs = np.clip(dq41 * 0.05, -5.0, 5.0)
        la_obs = self.last_act41.copy()
        # When walking (`~is_standing`) with precision tabletop IK arm assist active (`ik_assist_blend > 0.15`),
        # feed nominal carry/rest arm obs so legs stay strictly inside trained MoE distribution regardless of object width/height!
        if mode_id in (0, 2) and (not is_standing) and ik_arm14_assist is not None and ik_assist_blend > 0.15:
            q_rel[15:] = 0.0
            dq_obs[15:] = 0.0
            la_obs[15:] = 0.0

        mode_oh = np.zeros(4, dtype=np.float32); mode_oh[mode_id] = 1.0
        # Gated Zero-Phase Standing Clock: [0, 0] when standing/grasping -> routes MoE to planted-feet stance experts!
        ph_rad = self.phase * 2.0 * math.pi
        ph_feat = np.array([0.0, 0.0], np.float32) if is_standing else np.array([math.sin(ph_rad), math.cos(ph_rad)], np.float32)
        obs = np.concatenate([
            ang_vel * 0.25,
            pg,
            self.vel_cmd_filt * self.cmd_scale,
            q_rel,
            dq_obs,
            la_obs,
            ph_feat,
            mode_oh,
            pL_tgt,
            pL_tgt - l_palm_t,
            pR_tgt,
            pR_tgt - r_palm_t,
            f12_tgt,
            obj_rel_t,
            np.array([float(squeeze_gate)], np.float32),
            sk14,
        ]).astype(np.float32)
        obs = np.clip(obs, -10.0, 10.0)

        # SINGLE UNIFIED 41-DoF MoE ONNX FORWARD PASS (ALL 41 DoFs: 12 legs + 3 waist + 14 arms + 12 fingers!)
        act41 = np.clip(self.omni_sess.run(None, {self.omni_in: obs[None, :]})[0][0], -4.5, 4.5)
        self.last_act41 = act41.copy()
        tgt41 = np.clip(self.default_41 + act41 * self.act_scale_41, self.q41_lo, self.q41_hi)

        # Optional surgical arm/finger trim ONLY during precision tabletop contact/carry alignment (legs & waist remain 100% MoE!)
        if ik_arm14_assist is not None and ik_assist_blend > 1e-4:
            b = float(np.clip(ik_assist_blend, 0.0, 1.0))
            tgt41[15:29] = (1.0 - b) * tgt41[15:29] + b * np.asarray(ik_arm14_assist, np.float32)
            if finger_tgt_12 is not None:
                tgt41[29:41] = (1.0 - b) * tgt41[29:41] + b * f12_tgt

        ctrl53 = np.zeros(self.model.nu, dtype=np.float32)
        for i, ai in enumerate(self.q41_act_idx):
            ctrl53[ai] = float(tgt41[i])
        for ma, d41, mult in self.mimic_pairs_41:
            ctrl53[ma] = float(tgt41[d41] * mult)

        fl_pre = self.data.xpos[self.l_ankle_bid, 0:2].copy()
        fr_pre = self.data.xpos[self.r_ankle_bid, 0:2].copy()
        self.data.ctrl[:] = ctrl53
        for _ in range(4):
            mujoco.mj_step(self.model, self.data)
        if not is_standing:
            self.phase = (self.phase + 0.02 / 0.8) % 1.0

        # Real-time planted-feet stand-still telemetry
        if is_standing:
            fl_z = float(self.data.xpos[self.l_ankle_bid, 2])
            fr_z = float(self.data.xpos[self.r_ankle_bid, 2])
            lift_mm = max(0.0, max(fl_z, fr_z) - self.z_ankle_rest) * 1000.0
            fv = 0.5 * (float(np.linalg.norm(self.data.xpos[self.l_ankle_bid, 0:2] - fl_pre)) + float(np.linalg.norm(self.data.xpos[self.r_ankle_bid, 0:2] - fr_pre))) / 0.02
            self.stand_steps += 1
            if lift_mm > 10.0:
                self.stand_foot_lift_steps += 1
            self.stand_max_foot_lift_mm = max(self.stand_max_foot_lift_mm, lift_mm)
            self.stand_foot_vel_log.append(fv)

        # Full-scene collision & zero-teleport physics audit
        vcol_ids = self.meta["scene_vcol_ids"]
        actor_ids = self.meta["robot_geom_ids"]
        max_pen, col_cnt = 0.0, 0
        for ci in range(int(self.data.ncon)):
            c = self.data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in actor_ids and g2 in vcol_ids) or (g2 in actor_ids and g1 in vcol_ids):
                pen = max(0.0, -float(c.dist) * 1000.0)
                col_cnt += 1
                max_pen = max(max_pen, pen)
                rb_g = g1 if g1 in actor_ids else g2
                bn = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[rb_g])) or "body"
                self.hit_body_tally[bn] = self.hit_body_tally.get(bn, 0) + 1
        if col_cnt > 0:
            self.collision_steps += 1
            self.max_pen_mm = max(self.max_pen_mm, max_pen)

        n_ho, f_ho, n_ot, _ = self._measure_hand_object_contacts()
        self.peak_contact_count = max(self.peak_contact_count, n_ho)
        self.peak_contact_force_n = max(self.peak_contact_force_n, f_ho)
        obj_p_now = self.data.xpos[self.obj_bid].copy()
        if self.prev_obj_pos is not None:
            self.max_obj_step_jump_cm = max(self.max_obj_step_jump_cm, float(np.linalg.norm(obj_p_now - self.prev_obj_pos)) * 100.0)
        self.prev_obj_pos = obj_p_now
        if mode_id == 2:
            self.carry_vz_abs_log.append(abs(float(self.data.qvel[2])))

        px, py = float(self.data.qpos[0]), float(self.data.qpos[1])
        clr, _, _ = self.esdf_map.query(px, py)
        self.min_esdf_clr_m = min(self.min_esdf_clr_m, clr)
        if float(self.data.qpos[2]) < 0.48 or float(pg[2]) > -0.55:
            self.fell = True

        self.step_idx += 1
        if self.viewer is not None and self.viewer.is_running():
            if self.viewer_follow:
                self.viewer.cam.lookat[0] = 0.90 * self.viewer.cam.lookat[0] + 0.10 * px
                self.viewer.cam.lookat[1] = 0.90 * self.viewer.cam.lookat[1] + 0.10 * py
                self.viewer.cam.lookat[2] = 0.90 * self.viewer.cam.lookat[2] + 0.10 * max(0.75, float(self.data.qpos[2]) + 0.15)
            self.viewer.sync()
            rem = (0.02 / self.viewer_speed) - (time.perf_counter() - self._last_viewer_t)
            if rem > 0.001:
                time.sleep(min(rem, 0.05))
            self._last_viewer_t = time.perf_counter()
        return {"pen_mm": max_pen, "cols": col_cnt, "esdf_clr": clr, "n_ho": n_ho, "f_ho": f_ho, "n_ot": n_ot}

    def _anchor_hold_cmd(self, anchor_xy: np.ndarray, anchor_yaw: float, min_esdf_guard: float = 0.25) -> tuple[float, float, float]:
        px, py = float(self.data.qpos[0]), float(self.data.qpos[1])
        yaw = quat_to_yaw_np(self.data.qpos[3:7])
        c, s = math.cos(yaw), math.sin(yaw)
        ex, ey = float(anchor_xy[0]) - px, float(anchor_xy[1]) - py
        vx = float(np.clip((c * ex + s * ey) * 1.5, -0.22, 0.22))
        vy = float(np.clip((-s * ex + c * ey) * 1.5, -0.22, 0.22))
        wz = float(np.clip(wrap_angle_np(anchor_yaw - yaw) * 1.5, -0.45, 0.45))
        clr, gx, gy = self.esdf_map.query(px, py)
        if clr < min_esdf_guard:
            st = min(1.0, (min_esdf_guard - clr) / 0.08)
            vx = float(np.clip(min(vx, 0.0) + (c * gx + s * gy) * 0.48 * st, -0.30, 0.18))
            vy = float(np.clip(vy + (-s * gx + c * gy) * 0.48 * st, -0.26, 0.26))
        return (vx, vy, wz)

    def walk_esdf_unified(
        self,
        goal_xy: np.ndarray,
        goal_yaw: float | None = None,
        mode_id: int = 0,
        safety_radius_m: float = 0.46,
        preferred_margin_m: float = 0.95,
        arrive_tol_m: float = 0.16,
        max_spd: float = 0.34,
        max_s: float = 42.0,
        docking_mode: bool = False,
        step_kwargs_fn: Any = None,
    ) -> dict[str, Any]:
        start_xy = self.data.qpos[0:2].astype(np.float32)
        goal_xy = np.asarray(goal_xy, dtype=np.float32)
        if docking_mode:
            path = [start_xy.copy(), goal_xy.copy()]
        else:
            path = self.esdf_map.plan_path(start_xy, goal_xy, safety_radius_m=safety_radius_m, preferred_margin_m=preferred_margin_m)
            if not path:
                path = self.esdf_map.plan_path(start_xy, goal_xy, safety_radius_m=0.26, preferred_margin_m=0.62) or [start_xy.copy(), goal_xy.copy()]
        wp_idx = 1 if len(path) > 1 else 0
        arrived = False
        yaw_int = 0.0
        for _ in range(int(round(max_s * 50))):
            if self.fell:
                break
            pxy = self.data.qpos[0:2].astype(np.float32)
            yaw = quat_to_yaw_np(self.data.qpos[3:7])
            dist_g = float(np.linalg.norm(goal_xy - pxy))
            if dist_g < arrive_tol_m:
                arrived = True
                break
            while wp_idx < len(path) - 1 and float(np.linalg.norm(path[wp_idx] - pxy)) < 0.28:
                wp_idx += 1
            tgt = path[wp_idx]
            dx, dy = float(tgt[0] - pxy[0]), float(tgt[1] - pxy[1])
            c, s = math.cos(yaw), math.sin(yaw)
            if docking_mode:
                des_y = goal_yaw if goal_yaw is not None else math.atan2(dy, dx)
                yerr_d = wrap_angle_np(des_y - yaw)
                yaw_int = float(np.clip(yaw_int + yerr_d * 0.015, -0.38, 0.38))
                vx = float(np.clip((c * dx + s * dy) * 1.35, -max_spd, max_spd))
                vy = float(np.clip((-s * dx + c * dy) * 1.35, -max_spd, max_spd))
                wz = float(np.clip(yerr_d * 1.75 + yaw_int, -0.70, 0.70))
                clr, gx, gy = self.esdf_map.query(float(pxy[0]), float(pxy[1]))
                if clr < 0.22:
                    st = min(1.0, (0.22 - clr) / 0.08)
                    vx = float(np.clip(vx + (c * gx + s * gy) * 0.28 * st, -0.22, 0.22))
                    vy = float(np.clip(vy + (-s * gx + c * gy) * 0.28 * st, -0.22, 0.22))
            else:
                des_y = math.atan2(dy, dx)
                yerr = wrap_angle_np(des_y - yaw)
                yaw_int = float(np.clip(yaw_int + yerr * 0.015, -0.42, 0.42))
                # Keep Mode 2 (`CARRY_WALK` experts) uninterrupted while holding an object — zero Mode-0 switch shock!
                step_mode = mode_id
                if abs(yerr) > 0.60:
                    # Pure in-place pivot (both Mode 0 & Mode 2 natively trained on ±0.75 rad/s in-place pivot in v6.1!)
                    vx, vy, wz = 0.0, 0.0, float(np.clip(yerr * 1.75 + yaw_int, -0.78, 0.78))
                else:
                    spd = float(np.clip(min(math.hypot(dx, dy), dist_g) * 0.95, 0.16, max_spd))
                    vx = spd * math.cos(yerr)
                    vy = float(np.clip(spd * math.sin(yerr) * 0.50, -0.14, 0.14))
                    wz = float(np.clip(yerr * 1.75 + yaw_int, -0.75, 0.75))
                clr, gx, gy = self.esdf_map.query(float(pxy[0]), float(pxy[1]))
                repel_thr = min(0.72, max(0.24, dist_g + 0.05))
                if clr < repel_thr:
                    st = min(1.0, (repel_thr - clr) / 0.24)
                    vx = float(np.clip(vx + (c * gx + s * gy) * 0.34 * st, -0.24, max_spd))
                    vy = float(np.clip(vy + (-s * gx + c * gy) * 0.36 * st, -0.22, 0.22))
            kw = step_kwargs_fn() if callable(step_kwargs_fn) else {}
            self.step_omni_v6(mode_id=(mode_id if docking_mode else step_mode), vel_cmd=(vx, vy, wz), **kw)

        if arrived and goal_yaw is not None and not self.fell:
            axy = self.data.qpos[0:2].astype(np.float32).copy()
            for _ in range(200):
                if self.fell:
                    break
                err = wrap_angle_np(goal_yaw - quat_to_yaw_np(self.data.qpos[3:7]))
                if abs(err) < 0.08:
                    break
                cmd = self._anchor_hold_cmd(axy, quat_to_yaw_np(self.data.qpos[3:7]))
                kw = step_kwargs_fn() if callable(step_kwargs_fn) else {}
                self.step_omni_v6(mode_id=mode_id, vel_cmd=(cmd[0], cmd[1], float(np.clip(err * 1.35, -0.50, 0.50))), **kw)
        return {"arrived": arrived, "final_dist_m": round(float(np.linalg.norm(goal_xy - self.data.qpos[0:2])), 3)}

    def execute_pick_carry_place_unified(
        self,
        obj_meta: dict[str, Any],
        dest_surface: dict[str, Any],
        grasp_mode: str = "auto",
        hand: str = "right",
    ) -> dict[str, Any]:
        """Full 100% Zero-Teleport True-Contact Pick -> Lift -> Unified 41-DoF Carry -> Compliant Place!"""
        obj_c = np.asarray(obj_meta["center"], dtype=np.float32)
        obj_z_min = float(obj_meta["z_min"])
        dock_info = compute_table_edge_dock(self.esdf_map, obj_c, prefer_from_xy=self.data.qpos[0:2])
        if not dock_info["reachable_for_true_contact"]:
            return {"succeeded": False, "failure_code": "GRASP_UNREACHABLE_FOR_TRUE_CONTACT", "reason": dock_info["reason"]}

        # Plan B Diffusion ONNX Grasp Synthesis (~70 ms DDIM + physics guidance!)
        t_s0 = time.perf_counter()
        if self._diff_sampler is not None:
            sol, gdiag = self._diff_sampler.solve_world_grasp(self.compiled_dir / obj_meta["stl"], obj_meta, dock_info, table_z=obj_z_min, grasp_mode=grasp_mode, hand=hand)
        else:
            sol = solve_dexgrasp_inspire(self.g1_xml, self.compiled_dir / obj_meta["stl"], obj_meta, dock_info, table_z=obj_z_min, grasp_mode=grasp_mode, hand=hand)
            gdiag = {"backend": "optimizer"}
        solve_ms = round((time.perf_counter() - t_s0) * 1000.0, 1)
        print(
            f"  [W20 UNIFIED + DIFFUSION ({solve_ms}ms)] mode={sol.grasp_mode} dock={sol.dock_dist_m:.3f}m | "
            f"SPF={sol.spf_mean_mm}mm ERF={sol.erf_max_pen_mm}mm FC={sol.force_closure_score}",
            flush=True,
        )

        # 1) Mode 0 (100% Pure Unified 41-DoF MoE ONNX!) Transit to outer staging
        dock_xy = np.asarray(sol.dock_xy, dtype=np.float32)
        dock_yaw = float(sol.dock_yaw)
        fwd_dock = np.array([math.cos(dock_yaw), math.sin(dock_yaw)], dtype=np.float32)
        stage_xy = dock_xy - 0.50 * fwd_dock
        self.current_phase = f"m0_unified_transit:{obj_meta['id']}"
        self.walk_esdf_unified(stage_xy, goal_yaw=dock_yaw, mode_id=0, arrive_tol_m=0.18, max_spd=0.36)
        if self.fell:
            return {"succeeded": False, "failure_code": "FELL_TRANSIT"}

        # 2) Pre-Docking Hands-High & Table-Edge Docking (Mode 1 Unified MoE!)
        f_open = np.asarray(sol.finger_q12_open, dtype=np.float32)
        f_con = np.asarray(sol.finger_q12_contact, dtype=np.float32)
        f_sq = np.asarray(sol.finger_q12_squeeze, dtype=np.float32)
        q_arm_seed = self.default_41[15:29].copy()
        bimanual = (sol.grasp_mode == "bimanual_power_wrap")
        side_is_R = (sol.hand != "left")
        high_z_rel = max(0.32, (obj_z_min + 0.17) - 0.84)

        def _hands_high_kw():
            nonlocal q_arm_seed
            tp = self.data.xpos[self.torso_bid]
            tR = self.data.xmat[self.torso_bid].reshape(3, 3)
            pL_w = tp + tR @ np.array([0.20, 0.20, high_z_rel], dtype=np.float64)
            pR_w = tp + tR @ np.array([0.20, -0.20, high_z_rel], dtype=np.float64)
            qa = self._solve_arm_ik(pL_w, None, pR_w, None, q_arm_seed=q_arm_seed)
            q_arm_seed = 0.72 * q_arm_seed + 0.28 * qa
            return {
                "l_palm_tgt_torso": np.array([0.20, 0.20, high_z_rel], np.float32),
                "r_palm_tgt_torso": np.array([0.20, -0.20, high_z_rel], np.float32),
                "finger_tgt_12": f_open, "squeeze_gate": 0.0,
                "ik_arm14_assist": q_arm_seed, "ik_assist_blend": 0.90,
            }

        # Raise hands safely above the bar/tabletop BEFORE stepping into the table edge (prevents forearms hitting bar face!),
        # then dock smoothly in Mode 0 (arm obs decoupled at line 341!), then plant both feet cleanly in Mode 1!
        self.current_phase = f"m1_hands_high_prep:{obj_meta['id']}"
        for st in range(30):
            if self.fell: break
            kw = _hands_high_kw()
            kw["ik_assist_blend"] = min(0.92, (st + 1) / 30.0)
            self.step_omni_v6(mode_id=1, vel_cmd=(0.0, 0.0, 0.0), **kw)
        self.current_phase = f"m0_table_edge_dock:{obj_meta['id']}"
        self.walk_esdf_unified(dock_xy, goal_yaw=dock_yaw, mode_id=0, arrive_tol_m=0.07, max_spd=0.24, max_s=10.0, docking_mode=True, step_kwargs_fn=_hands_high_kw)
        if self.fell:
            return {"succeeded": False, "failure_code": "FELL_DOCK"}
        # Plant both feet cleanly in Mode 1 for 0.36s before grasping!
        for _ in range(18):
            if self.fell: break
            self.step_omni_v6(mode_id=1, vel_cmd=(0.0, 0.0, 0.0), **_hands_high_kw())
        if self.fell:
            return {"succeeded": False, "failure_code": "FELL_DOCK"}
        self.reset_stand_telemetry()
        d_obj_dock = float(np.linalg.norm(self.data.qpos[0:2] - obj_c[:2]))
        print(f"  [W20 v6.1 DOCKED] pelvis={np.round(self.data.qpos[0:2], 3)} d_obj={d_obj_dock:.3f}m (target={sol.dock_dist_m:.3f}m)", flush=True)

        # 3) Pre-Grasp -> Contact-Gated Squeeze -> Pure-Physics Vertical Lift (Mode 1 Unified MoE!)
        anchor_xy = self.data.qpos[0:2].astype(np.float32).copy()
        anchor_yaw = math.atan2(float(obj_c[1] - anchor_xy[1]), float(obj_c[0] - anchor_xy[0]))
        off_L_pre = (np.asarray(sol.left_palm_pregrasp, np.float64) - obj_c.astype(np.float64)) if (bimanual or not side_is_R) else None
        off_L_con = (np.asarray(sol.left_palm_contact, np.float64) - obj_c.astype(np.float64)) if (bimanual or not side_is_R) else None
        RL_des = np.asarray(sol.left_wrist_rot, np.float64) if (bimanual or not side_is_R) else None
        n_L_in = (-RL_des[:, 0]) if RL_des is not None else None
        off_R_pre = (np.asarray(sol.right_palm_pregrasp, np.float64) - obj_c.astype(np.float64)) if (bimanual or side_is_R) else None
        off_R_con = (np.asarray(sol.right_palm_contact, np.float64) - obj_c.astype(np.float64)) if (bimanual or side_is_R) else None
        RR_des = np.asarray(sol.right_wrist_rot, np.float64) if (bimanual or side_is_R) else None
        n_R_in = (-RR_des[:, 0]) if RR_des is not None else None

        def _torso_pt(w_pt):
            tp = self.data.xpos[self.torso_bid]; tR = self.data.xmat[self.torso_bid].reshape(3, 3)
            return (tR.T @ (w_pt - tp)).astype(np.float32) if w_pt is not None else np.array([0.24, 0.16, 0.0], np.float32)

        self.current_phase = f"m1_pregrasp:{obj_meta['id']}"
        for _ in range(52):
            if self.fell: break
            op = self.data.xpos[self.obj_bid].copy()
            pL_w = (op + off_L_pre) if off_L_pre is not None else None
            pR_w = (op + off_R_pre) if off_R_pre is not None else None
            qa = self._solve_arm_ik(pL_w, RL_des, pR_w, RR_des, q_arm_seed=q_arm_seed)
            q_arm_seed = 0.70 * q_arm_seed + 0.30 * qa
            self.step_omni_v6(
                mode_id=1, vel_cmd=self._anchor_hold_cmd(anchor_xy, anchor_yaw, min_esdf_guard=0.22),
                l_palm_tgt_torso=_torso_pt(pL_w), r_palm_tgt_torso=_torso_pt(pR_w),
                finger_tgt_12=f_open, squeeze_gate=0.0, ik_arm14_assist=q_arm_seed, ik_assist_blend=1.0,
            )

        self.current_phase = f"m1_contact_approach:{obj_meta['id']}"
        for st in range(50):
            if self.fell: break
            a = min(1.0, (st + 1) / 40.0)
            op = self.data.xpos[self.obj_bid].copy()
            pL_w = (op + (1 - a) * off_L_pre + a * off_L_con) if off_L_con is not None else None
            pR_w = (op + (1 - a) * off_R_pre + a * off_R_con) if off_R_con is not None else None
            qa = self._solve_arm_ik(pL_w, RL_des, pR_w, RR_des, q_arm_seed=q_arm_seed)
            q_arm_seed = 0.65 * q_arm_seed + 0.35 * qa
            info = self.step_omni_v6(
                mode_id=1, vel_cmd=self._anchor_hold_cmd(anchor_xy, anchor_yaw, min_esdf_guard=0.22),
                l_palm_tgt_torso=_torso_pt(pL_w), r_palm_tgt_torso=_torso_pt(pR_w),
                finger_tgt_12=(1 - 0.35 * a) * f_open + (0.35 * a) * f_con, squeeze_gate=a,
                ik_arm14_assist=q_arm_seed, ik_assist_blend=1.0,
            )
            if info["n_ho"] >= 2 and st >= 28:
                break

        self.current_phase = f"m1_contact_squeeze:{obj_meta['id']}"
        squeeze_in_m = 0.024 if bimanual else 0.010
        for st in range(45):
            if self.fell: break
            a = (st + 1) / 45.0
            op = self.data.xpos[self.obj_bid].copy()
            pL_w = (op + off_L_con + (a * squeeze_in_m) * n_L_in) if off_L_con is not None else None
            pR_w = (op + off_R_con + (a * squeeze_in_m) * n_R_in) if off_R_con is not None else None
            qa = self._solve_arm_ik(pL_w, RL_des, pR_w, RR_des, q_arm_seed=q_arm_seed)
            q_arm_seed = 0.65 * q_arm_seed + 0.35 * qa
            self.step_omni_v6(
                mode_id=1, vel_cmd=self._anchor_hold_cmd(anchor_xy, anchor_yaw, min_esdf_guard=0.22),
                l_palm_tgt_torso=_torso_pt(pL_w), r_palm_tgt_torso=_torso_pt(pR_w),
                finger_tgt_12=(1 - a) * f_con + a * f_sq, squeeze_gate=1.0,
                ik_arm14_assist=q_arm_seed, ik_assist_blend=1.0,
            )

        # Pure-Physics Vertical Lift (+16 cm off counter — ZERO obj.qpos write!)
        self.current_phase = f"m1_pure_physics_lift:{obj_meta['id']}"
        z0 = float(self.data.xpos[self.obj_bid][2])
        lift_base_op = self.data.xpos[self.obj_bid].copy()
        for st in range(55):
            if self.fell: break
            a = (st + 1) / 55.0
            tgt_op = lift_base_op + np.array([0.0, 0.0, 0.16 * a], dtype=np.float64)
            pL_w = (tgt_op + off_L_con + squeeze_in_m * n_L_in) if off_L_con is not None else None
            pR_w = (tgt_op + off_R_con + squeeze_in_m * n_R_in) if off_R_con is not None else None
            qa = self._solve_arm_ik(pL_w, RL_des, pR_w, RR_des, q_arm_seed=q_arm_seed)
            q_arm_seed = 0.70 * q_arm_seed + 0.30 * qa
            self.step_omni_v6(
                mode_id=1, vel_cmd=self._anchor_hold_cmd(anchor_xy, anchor_yaw, min_esdf_guard=0.22),
                l_palm_tgt_torso=_torso_pt(pL_w), r_palm_tgt_torso=_torso_pt(pR_w),
                finger_tgt_12=f_sq, squeeze_gate=1.0, ik_arm14_assist=q_arm_seed, ik_assist_blend=1.0,
            )
        z_lifted = float(self.data.xpos[self.obj_bid][2])
        lift_cm = (z_lifted - z0) * 100.0
        n_ho_l, f_ho_l, n_ot_l, _ = self._measure_hand_object_contacts()
        print(f"  [W20 PURE-PHYSICS LIFT] lift={lift_cm:+.2f}cm n_ho={n_ho_l} F={f_ho_l:.1f}N table_con={n_ot_l}", flush=True)
        if lift_cm < 4.0 or n_ho_l < 1:
            return {"succeeded": False, "failure_code": "PURE_PHYSICS_LIFT_SLIPPED", "pure_physics_lift_cm": round(lift_cm, 2), "grasp_solve_ms": solve_ms}

        # 4) Mode 0 Undock -> Mode 2 (`CARRY_WALK` low-bobbing MoE experts!) cross-room carry
        tp_c = self.data.xpos[self.torso_bid].copy()
        tR_c = self.data.xmat[self.torso_bid].reshape(3, 3).copy()
        if bimanual:
            l_loc0 = tR_c.T @ (self.data.site_xpos[self.l_palm_sid] - tp_c)
            r_loc0 = tR_c.T @ (self.data.site_xpos[self.r_palm_sid] - tp_c)
            mid_loc0 = 0.5 * (l_loc0 + r_loc0)
            half_lat_loc = 0.5 * (l_loc0 - r_loc0)
            half_lat_loc[1] = min(abs(half_lat_loc[1]), 0.5 * float(obj_meta["size_m"][1]) + 0.012)
            mid_high_loc = np.array([max(0.28, mid_loc0[0] - 0.02), 0.0, max(0.28, mid_loc0[2])], dtype=np.float64)
            mid_low_loc = np.array([0.27, 0.0, 0.20], dtype=np.float64)
            mid_carry_loc = mid_high_loc.copy()
            RL_t = tR_c.T @ self.data.xmat[self.l_hand_bid].reshape(3, 3)
            RR_t = tR_c.T @ self.data.xmat[self.r_hand_bid].reshape(3, 3)
        else:
            s_sid = self.r_palm_sid if side_is_R else self.l_palm_sid
            s_bid = self.r_hand_bid if side_is_R else self.l_hand_bid
            s_carry_loc = np.array([0.26, -0.14 if side_is_R else 0.14, 0.20], dtype=np.float64)
            RS_t = tR_c.T @ self.data.xmat[s_bid].reshape(3, 3)

        def _live_carry_kw():
            nonlocal q_arm_seed
            tp = self.data.xpos[self.torso_bid]; tR = self.data.xmat[self.torso_bid].reshape(3, 3)
            if bimanual:
                ol = tR.T @ (self.data.xpos[self.obj_bid] - tp)
                ctr = mid_carry_loc.copy()
                if 0.14 <= ol[0] <= 0.44 and -0.12 <= ol[1] <= 0.12 and 0.02 <= ol[2] <= 0.45:
                    ctr[0] = 0.55 * mid_carry_loc[0] + 0.45 * float(np.clip(ol[0], 0.20, 0.36))
                    ctr[1] = 0.50 * float(np.clip(ol[1], -0.06, 0.06))
                    ctr[2] = 0.65 * mid_carry_loc[2] + 0.35 * float(np.clip(ol[2], 0.12, 0.36))
                hl = half_lat_loc.copy(); hl[1] *= 0.84
                pL_t, pR_t = ctr + hl, ctr - hl
                qa = self._solve_arm_ik(tp + tR @ pL_t, tR @ RL_t, tp + tR @ pR_t, tR @ RR_t, q_arm_seed=q_arm_seed, n_iters=5)
            else:
                pL_t = np.array([0.24, 0.16, 0.02]) if side_is_R else s_carry_loc
                pR_t = s_carry_loc if side_is_R else np.array([0.24, -0.16, 0.02])
                qa = self._solve_arm_ik(
                    None if side_is_R else tp + tR @ s_carry_loc, None if side_is_R else tR @ RS_t,
                    tp + tR @ s_carry_loc if side_is_R else None, tR @ RS_t if side_is_R else None,
                    q_arm_seed=q_arm_seed, n_iters=5,
                )
            q_arm_seed = 0.80 * q_arm_seed + 0.20 * qa
            return {
                "l_palm_tgt_torso": pL_t.astype(np.float32), "r_palm_tgt_torso": pR_t.astype(np.float32),
                "finger_tgt_12": f_sq, "squeeze_gate": 1.0,
                "ik_arm14_assist": q_arm_seed, "ik_assist_blend": 1.0,
            }

        # Native Mode-2 backward undock into open aisle (`esdf >= 0.62 m`) — v6.1 Mode 2 natively trained on vx in [-0.32, -0.08]!
        grasp_lift_pct = (100.0 * self.stand_foot_lift_steps / max(1, self.stand_steps))
        grasp_fv_ms = float(np.mean(self.stand_foot_vel_log)) if self.stand_foot_vel_log else 0.0
        grasp_max_fl_mm = float(self.stand_max_foot_lift_mm)
        print(f"  [W20 v6.1 PLANTED-GRASP AUDIT] foot_lift>1cm={grasp_lift_pct:.1f}% max_lift={grasp_max_fl_mm:.2f}mm mean_foot_v={grasp_fv_ms:.4f}m/s", flush=True)

        self.current_phase = f"m2_undock_carry:{obj_meta['id']}"
        for _ in range(180):
            if self.fell: break
            px_u, py_u = float(self.data.qpos[0]), float(self.data.qpos[1])
            clr_u, gx_u, gy_u = self.esdf_map.query(px_u, py_u)
            if clr_u >= 0.62:
                break
            yaw_u = quat_to_yaw_np(self.data.qpos[3:7])
            cu, su = math.cos(yaw_u), math.sin(yaw_u)
            vx_u = float(np.clip((cu * gx_u + su * gy_u) * 0.28, -0.26, 0.20))
            vy_u = float(np.clip((-su * gx_u + cu * gy_u) * 0.22, -0.14, 0.14))
            wz_u = float(np.clip(wrap_angle_np(dock_yaw - yaw_u) * 1.1, -0.35, 0.35))
            self.step_omni_v6(mode_id=2, vel_cmd=(vx_u, vy_u, wz_u), **_live_carry_kw())

        # Smooth chest tuck while planted in Mode 2 (`vel_cmd=(0,0,0)` triggers planted stance!)
        for st in range(50):
            if self.fell: break
            a = (st + 1) / 50.0
            if bimanual:
                mid_carry_loc = (1 - a) * mid_high_loc + a * mid_low_loc
            self.step_omni_v6(mode_id=2, vel_cmd=(0.0, 0.0, 0.0), **_live_carry_kw())

        dc, dh, dtz = dest_surface["center"], dest_surface["half_size"], float(dest_surface["top_z"])
        edge_pts = [
            np.array([float(dc[0]), float(dc[1]) + float(dh[1]) - 0.14, dtz], np.float32),
            np.array([float(dc[0]), float(dc[1]) - float(dh[1]) + 0.14, dtz], np.float32),
            np.array([float(dc[0]) + float(dh[0]) - 0.14, float(dc[1]), dtz], np.float32),
            np.array([float(dc[0]) - float(dh[0]) + 0.14, float(dc[1]), dtz], np.float32),
        ]
        best_dst = None
        for pt in edge_pts:
            dk = compute_table_edge_dock(self.esdf_map, pt, prefer_from_xy=self.data.qpos[0:2])
            if dk["reachable_for_true_contact"] or dk["dock_dist_m"] <= 0.56:
                sc = dk["dock_dist_m"] - 0.30 * dk["dock_esdf_clr_m"]
                if best_dst is None or sc < best_dst[0]:
                    best_dst = (sc, pt, dk)
        if best_dst is None:
            return {"succeeded": False, "failure_code": "DEST_TABLE_UNREACHABLE_EDGE", "pure_physics_lift_cm": round(lift_cm, 2), "grasp_solve_ms": solve_ms}

        _, dst_spot3, dst_dock = best_dst
        dst_dock_xy = np.asarray(dst_dock["dock_xy"], np.float32)
        dst_yaw = float(dst_dock["dock_yaw"])
        dst_fwd = np.array([math.cos(dst_yaw), math.sin(dst_yaw)], np.float32)

        self.current_phase = f"m2_unified_carry:{obj_meta['id']}->{dest_surface['id']}"
        self.walk_esdf_unified(dst_dock_xy - 0.50 * dst_fwd, goal_yaw=dst_yaw, mode_id=2, safety_radius_m=0.56, preferred_margin_m=1.15, arrive_tol_m=0.22, max_spd=0.30, max_s=50.0, step_kwargs_fn=_live_carry_kw)
        if self.fell:
            return {"succeeded": False, "failure_code": "FELL_CARRY", "pure_physics_lift_cm": round(lift_cm, 2), "grasp_solve_ms": solve_ms, "grasp_foot_lift_pct": round(grasp_lift_pct, 2), "grasp_foot_vel_ms": round(grasp_fv_ms, 4)}
        self.walk_esdf_unified(dst_dock_xy - 0.05 * dst_fwd, goal_yaw=dst_yaw, mode_id=2, arrive_tol_m=0.14, max_spd=0.18, max_s=6.0, docking_mode=True, step_kwargs_fn=_live_carry_kw)

        n_ho_arr, f_ho_arr, _, _ = self._measure_hand_object_contacts()
        arr_z = float(self.data.xpos[self.obj_bid][2])
        print(f"  [W20 CARRY ARRIVAL] pelvis={np.round(self.data.qpos[0:2],3)} dst={np.round(dst_dock_xy,3)} obj_z={arr_z:.3f}m n_ho={n_ho_arr} F={f_ho_arr:.1f}N bob_vz={np.mean(self.carry_vz_abs_log) if self.carry_vz_abs_log else 0:.3f}m/s", flush=True)

        # 5) Compliant Outside-Table Lower & Open Release!
        a2_xy = (dst_dock_xy - 0.08 * dst_fwd).astype(np.float32)
        a2_yaw = math.atan2(float(dst_spot3[1] - a2_xy[1]), float(dst_spot3[0] - a2_xy[0]))
        place_z_tgt = dtz + 0.5 * float(obj_meta["size_m"][2]) + 0.004
        cur_op = self.data.xpos[self.obj_bid].copy()
        cur_l_off = (self.data.site_xpos[self.l_palm_sid] - cur_op) if bimanual or not side_is_R else None
        cur_r_off = (self.data.site_xpos[self.r_palm_sid] - cur_op) if bimanual or side_is_R else None
        RL_pl = self.data.xmat[self.l_hand_bid].reshape(3, 3).copy() if cur_l_off is not None else None
        RR_pl = self.data.xmat[self.r_hand_bid].reshape(3, 3).copy() if cur_r_off is not None else None
        place_op_tgt = np.array([float(dst_spot3[0]), float(dst_spot3[1]), place_z_tgt], dtype=np.float64)

        self.current_phase = f"m1_lower:{dest_surface['id']}"
        for st in range(70):
            if self.fell: break
            a = (st + 1) / 70.0
            op_d = (1 - a) * cur_op + a * place_op_tgt
            pL_w = (op_d + cur_l_off) if cur_l_off is not None else None
            pR_w = (op_d + cur_r_off) if cur_r_off is not None else None
            qa = self._solve_arm_ik(pL_w, RL_pl, pR_w, RR_pl, q_arm_seed=q_arm_seed)
            q_arm_seed = 0.72 * q_arm_seed + 0.28 * qa
            info = self.step_omni_v6(
                mode_id=1, vel_cmd=self._anchor_hold_cmd(a2_xy, a2_yaw, min_esdf_guard=0.31),
                l_palm_tgt_torso=_torso_pt(pL_w), r_palm_tgt_torso=_torso_pt(pR_w),
                finger_tgt_12=f_sq, squeeze_gate=1.0, ik_arm14_assist=q_arm_seed, ik_assist_blend=0.92,
            )
            if info["n_ot"] > 0 and float(self.data.xpos[self.obj_bid][2]) <= place_z_tgt + 0.022 and st >= 28:
                break

        self.current_phase = f"m1_open_release:{obj_meta['id']}"
        rel_op = self.data.xpos[self.obj_bid].copy()
        for st in range(42):
            if self.fell: break
            a = (st + 1) / 42.0
            f_now = (1 - a) * f_sq + a * f_open
            pL_w = (rel_op + cur_l_off + (0.10 * a) * self.data.xmat[self.l_hand_bid].reshape(3, 3)[:, 0]) if cur_l_off is not None else None
            pR_w = (rel_op + cur_r_off + (0.10 * a) * self.data.xmat[self.r_hand_bid].reshape(3, 3)[:, 0]) if cur_r_off is not None else None
            qa = self._solve_arm_ik(pL_w, RL_pl, pR_w, RR_pl, q_arm_seed=q_arm_seed)
            q_arm_seed = 0.72 * q_arm_seed + 0.28 * qa
            self.step_omni_v6(
                mode_id=1, vel_cmd=self._anchor_hold_cmd(a2_xy, a2_yaw, min_esdf_guard=0.32),
                l_palm_tgt_torso=_torso_pt(pL_w), r_palm_tgt_torso=_torso_pt(pR_w),
                finger_tgt_12=f_now, squeeze_gate=max(0.0, 1.0 - a), ik_arm14_assist=q_arm_seed, ik_assist_blend=0.92,
            )
        # Return smoothly to 100% pure Mode 0 unified MoE standing!
        for st in range(50):
            if self.fell: break
            a = min(1.0, (st + 1) / 35.0)
            self.step_omni_v6(
                mode_id=0, vel_cmd=self._anchor_hold_cmd(a2_xy, a2_yaw, min_esdf_guard=0.34),
                finger_tgt_12=f_open, ik_arm14_assist=q_arm_seed, ik_assist_blend=max(0.0, 0.90 * (1.0 - a)),
            )

        final_op = self.data.xpos[self.obj_bid].copy()
        err_xy_cm = float(np.linalg.norm(final_op[:2] - dst_spot3[:2])) * 100.0
        err_z_cm = abs(float(final_op[2]) - place_z_tgt) * 100.0
        _, _, n_ot_final, _ = self._measure_hand_object_contacts()
        on_tbl = abs(float(final_op[0]) - float(dc[0])) <= float(dh[0]) + 0.05 and abs(float(final_op[1]) - float(dc[1])) <= float(dh[1]) + 0.05 and err_z_cm < 6.0 and n_ot_final > 0
        return {
            "succeeded": bool((not self.fell) and on_tbl),
            "on_dest_table": bool(on_tbl),
            "zero_teleport_verified": bool(self.max_obj_step_jump_cm < 5.0),
            "grasp_mode": sol.grasp_mode,
            "grasp_solve_ms": solve_ms,
            "pure_physics_lift_cm": round(lift_cm, 2),
            "carry_arrival_obj_z": round(arr_z, 3),
            "carry_arrival_contacts": int(n_ho_arr),
            "carry_mean_bob_vz": round(float(np.mean(self.carry_vz_abs_log)) if self.carry_vz_abs_log else 0.0, 4),
            "peak_hand_obj_contacts": int(self.peak_contact_count),
            "peak_hand_obj_force_n": round(float(self.peak_contact_force_n), 2),
            "max_obj_step_jump_cm": round(float(self.max_obj_step_jump_cm), 2),
            "placement_err_xy_cm": round(err_xy_cm, 2),
            "placement_err_z_cm": round(err_z_cm, 2),
            "final_table_contacts": int(n_ot_final),
            "grasp_foot_lift_pct": round(grasp_lift_pct, 2),
            "grasp_foot_vel_ms": round(grasp_fv_ms, 4),
            "grasp_max_foot_lift_mm": round(grasp_max_fl_mm, 2),
        }

    def execute_skill_unified(self, skill_name: str, duration_s: float = 3.2) -> dict[str, Any]:
        """100% Pure Mode-3 Unified 41-DoF MoE ONNX Expressive Skill Execution (ZERO IK override!)."""
        sk = str(skill_name).lower()
        self.current_phase = f"m3_unified_skill:{sk}"
        axy = self.data.qpos[0:2].astype(np.float32).copy()
        ayaw = quat_to_yaw_np(self.data.qpos[3:7])
        n_steps = int(round(duration_s * 50))
        for st in range(n_steps):
            if self.fell: break
            t = st * 0.02
            env_w = min(1.0, st / 35.0, max(0.0, (n_steps - st) / 30.0))
            osc = math.sin(2.0 * math.pi * 1.35 * t)
            ref14 = np.zeros(14, dtype=np.float32)
            if "celebrate" in sk or "cheer" in sk or "庆祝" in sk:
                ref14[0] = -1.75 + 0.18 * osc; ref14[1] = 0.28; ref14[3] = -0.25
                ref14[7] = -1.75 - 0.18 * osc; ref14[8] = -0.28; ref14[10] = -0.25
            elif "touch" in sk or "reach" in sk or "摸" in sk:
                ref14[7] = -1.05; ref14[8] = 0.08; ref14[10] = -0.22
            else:  # wave / greet / salute
                ref14[7] = -1.85; ref14[8] = -0.33; ref14[9] = -0.15 + 0.35 * osc; ref14[10] = -0.14 + 0.25 * osc; ref14[11] = 0.35 * osc
            self.step_omni_v6(
                mode_id=3, vel_cmd=self._anchor_hold_cmd(axy, ayaw, min_esdf_guard=0.28),
                finger_tgt_12=INSPIRE_OPEN_12_NP, arm_skill_ref_14=ref14 * env_w,
            )
        return {"succeeded": not self.fell, "skill": sk}


def main() -> None:
    ap = argparse.ArgumentParser(description="Week 20 End-to-End Unified 41-DoF MoE + Diffusion + LLM Natural-Language Agent")
    ap.add_argument("--g1_xml", default=str(REPO_ROOT / "assets_robots/g1_description/g1_29dof_inspire.xml"))
    ap.add_argument("--compiled_scene", default=str(REPO_ROOT / "assets_compiled/ai55_002_lounge_v2"))
    ap.add_argument("--omni_v6_onnx", default=str(REPO_ROOT / "checkpoints/g1_41dof_omni_nsm_v6_1_moe.onnx"))
    ap.add_argument("--diff_onnx", default=str(REPO_ROOT / "checkpoints/dexgrasp_anything_inspire_diff.onnx"))
    ap.add_argument("--diff_meta", default=str(REPO_ROOT / "checkpoints/dexgrasp_anything_inspire_diff_meta.json"))
    ap.add_argument("--object_id", default="ai55_002_prop_170")
    ap.add_argument("--dest_surface_id", default="ai55_002_furniture_109")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--use_local_qwen", action="store_true")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--viewer_speed", type=float, default=1.0)
    ap.add_argument("--no_follow", action="store_true")
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args()

    from llm_task_graph_planner import LLMTaskGraphPlanner

    cdir = Path(args.compiled_scene).resolve()
    scene = json.loads((cdir / "compiled_scene.json").read_text())
    em = ESDFMap(cdir)
    affordances = audit_scene_grasp_affordances(cdir, em)
    planner = LLMTaskGraphPlanner(use_local_qwen=args.use_local_qwen)

    def _run_plan_on_exe(exe: UnifiedOmniNSMv6Executor, actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        step_res = []
        for idx, act in enumerate(actions):
            if exe.fell: break
            at = act["action"]
            print(f"  [W20 STEP {idx+1}/{len(actions)}] {at}", flush=True)
            if at in ("explore_find", "navigate_to"):
                if idx + 1 < len(actions) and actions[idx + 1]["action"] == "in_situ_pick_carry_place" and actions[idx + 1]["entity"]["id"] == act["entity"]["id"]:
                    continue
                dk = compute_table_edge_dock(em, np.asarray(act["entity"]["center"], np.float32))
                fwd = np.array([math.cos(dk["dock_yaw"]), math.sin(dk["dock_yaw"])], np.float32)
                r = exe.walk_esdf_unified(np.asarray(dk["dock_xy"], np.float32) - 0.18 * fwd, goal_yaw=dk["dock_yaw"], mode_id=0)
                step_res.append({"action": at, "succeeded": (not exe.fell) and r["arrived"], **r})
            elif at == "in_situ_pick_carry_place":
                r = exe.execute_pick_carry_place_unified(act["entity"], act["dest_surface"], grasp_mode=act.get("grasp_mode", "auto"), hand=act.get("hand", "right"))
                step_res.append({"action": at, **r})
            elif at in ("touch_inspect", "touch_in_situ", "inspect_in_situ"):
                dk = compute_table_edge_dock(em, np.asarray(act["entity"]["center"], np.float32))
                exe.walk_esdf_unified(np.asarray(dk["dock_xy"], np.float32), goal_yaw=dk["dock_yaw"], mode_id=0, max_spd=0.28)
                r = exe.execute_skill_unified("touch", duration_s=2.4)
                step_res.append({"action": at, **r})
            elif at == "perform_skill":
                sk = act.get("clip") or act.get("skill_name") or act.get("skill") or "wave"
                r = exe.execute_skill_unified(sk, duration_s=3.2)
                step_res.append({"action": at, **r})
        return step_res

    if args.interactive:
        print("\n=== WEEK 20 UNIFIED 41-DoF MoE + DIFFUSION + LLM INTERACTIVE SCENE AGENT ===", flush=True)
        print(f"  Scene: {scene['scene_name']} | Cerebellum: {Path(args.omni_v6_onnx).name} (SINGLE 41-DoF K=12 MoE ONNX!)", flush=True)
        print("  Example: 把吧台上的摆件拿到咖啡桌上放稳，然后挥挥手\n", flush=True)
        active_exe, active_oid = None, None
        try:
            while True:
                try:
                    up = input("[Natural Language Command] > ").strip()
                except EOFError:
                    break
                if not up or up.lower() in ("quit", "exit", "q"):
                    break
                plan = planner.plan(up, scene, affordances=affordances)
                obj_m, dst_s, actions = _select_scene_target_from_plan(plan, scene, affordances, args.object_id, args.dest_surface_id, em=em)
                print(f"  [PLAN] {[a['action'] + '(' + (a.get('entity', {}).get('id') or a.get('clip') or a.get('skill', '')) + ')' for a in actions]}", flush=True)
                need_pick = any(a["action"] == "in_situ_pick_carry_place" for a in actions)
                if active_exe is None or (need_pick and obj_m["id"] != active_oid) or active_exe.fell:
                    if active_exe is not None and active_exe.viewer is not None:
                        try: active_exe.viewer.close()
                        except Exception: pass
                    sxy, syaw = _pick_spawn_for_object(em, scene, obj_m)
                    active_exe = UnifiedOmniNSMv6Executor(args.g1_xml, cdir, args.omni_v6_onnx, sxy, syaw, obj_m, dst_s, args.diff_onnx, args.diff_meta)
                    active_oid = obj_m["id"]
                    if args.viewer:
                        active_exe.attach_viewer(follow=(not args.no_follow), speed=args.viewer_speed)
                sres = _run_plan_on_exe(active_exe, actions)
                print(f"  [AUDIT] survived={not active_exe.fell} steps_ok={all(x.get('succeeded', False) for x in sres)} zero_tp={active_exe.max_obj_step_jump_cm < 5.0} max_jump={active_exe.max_obj_step_jump_cm:.2f}cm\n", flush=True)
        finally:
            if active_exe is not None and active_exe.viewer is not None:
                try: active_exe.viewer.close()
                except Exception: pass
        return

    prompt = args.prompt or "把吧台上的摆件拿到咖啡桌上放稳，然后挥挥手"
    plan = planner.plan(prompt, scene, affordances=affordances)
    obj_m, dst_s, actions = _select_scene_target_from_plan(plan, scene, affordances, args.object_id, args.dest_surface_id, em=em)
    sxy, syaw = _pick_spawn_for_object(em, scene, obj_m)
    print(f"\n=== WEEK 20 UNIFIED 41-DoF MoE AGENT ===", flush=True)
    print(f"  Prompt: {prompt}", flush=True)
    print(f"  Plan  : {[a['action'] + '(' + (a.get('entity', {}).get('id') or a.get('clip') or a.get('skill', '')) + ')' for a in actions]}", flush=True)
    exe = UnifiedOmniNSMv6Executor(args.g1_xml, cdir, args.omni_v6_onnx, sxy, syaw, obj_m, dst_s, args.diff_onnx, args.diff_meta)
    if args.viewer:
        exe.attach_viewer(follow=(not args.no_follow), speed=args.viewer_speed)
    sres = _run_plan_on_exe(exe, actions)
    report = {
        "prompt": prompt,
        "scene": scene["scene_name"],
        "object_id": obj_m["id"],
        "dest_surface_id": dst_s["id"],
        "survived": not exe.fell,
        "all_steps_succeeded": (not exe.fell) and all(x.get("succeeded", False) for x in sres),
        "zero_teleport_verified": exe.max_obj_step_jump_cm < 5.0,
        "max_obj_step_jump_cm": round(exe.max_obj_step_jump_cm, 2),
        "max_pen_mm": round(exe.max_pen_mm, 2),
        "collision_steps": exe.collision_steps,
        "duration_s": round(exe.step_idx * 0.02, 2),
        "step_results": sres,
    }
    print(f"  [FINAL W20 AUDIT] {json.dumps(report, indent=2, ensure_ascii=False)}", flush=True)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    if exe.viewer is not None and exe.viewer.is_running():
        print("  [VIEWER] Done — close window or Ctrl+C to exit.", flush=True)
        try:
            while exe.viewer.is_running():
                exe.viewer.sync(); time.sleep(0.03)
        except KeyboardInterrupt:
            pass
        finally:
            try: exe.viewer.close()
            except Exception: pass


if __name__ == "__main__":
    main()
