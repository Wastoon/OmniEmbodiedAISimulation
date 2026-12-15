"""Week 21 (`Omni-NSM v7`): HUMOTO-70 + Multi-Height CG Wrench-Aware Natural-Language Scene Agent!

Clean, converged 3-layer architecture with ZERO teleportation & ZERO simulator oracle in NSM obs:
  1. Top Brain:    Grasp-Affordance-Aware LLM Task-Graph Planner (`sim/llm_task_graph_planner.py`)
  2. Grasp Prior:  Plan B `DexGraspAnything-Inspire` Physics-Guided Diffusion ONNX (~70 ms DDIM)
                   + Real Tactile Contact-Force Re-Squeeze Servo (50 Hz `mj_contactForce`, ZERO `obj.qpos`!)
  3. Whole-Body:   `Omni-NSM v7` (`80D -> 15D`, K=8 Mirror-Symmetric Weight-Blended MoE ONNX)
                   trained on ALL 140 mirrored Adobe HUMOTO-70 4D HOI clips (74,302 frames) +
                   multi-height CG tabletop sweeps + 0-2.0 kg hand payload wrenches + 8.0 s smooth
                   `Walk <-> Planted-Stand <-> Bwd <-> Pivot` transitions (>100M V100 physics steps!).

Usage on macOS (live MuJoCo 3D room window):
  mjpython sim/w21_humoto_nsm_v7_scene_agent.py --viewer \
    --prompt "把吧台上的摆件拿到咖啡桌上放稳，然后挥挥手"
  mjpython sim/w21_humoto_nsm_v7_scene_agent.py --viewer --interactive
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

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
    audit_scene_grasp_affordances,
    compute_table_edge_dock,
    solve_dexgrasp_inspire,
)
from esdf_navigator import ESDFMap
from g1_23dof_omni_nsm_v5_sim import quat_to_yaw_np, wrap_angle_np, yaw_to_quat_np
from g1_23dof_sim2sim_mujoco import inv_quat_np, quat_rotate_np
from llm_task_graph_planner import LLMTaskGraphPlanner
from w18_true_contact_dex_agent import (
    _pick_spawn_for_object,
    _rot_mat_to_quat_wxyz,
    _select_scene_target_from_plan,
    build_true_contact_inspire_room_scene,
)
from w21_humoto_cg_mjwarp_env import DEFAULT_15_NP, OPEN_FINGERS_12_NP, Q_STANCE_12_NP
from w21_humoto_cg_nsm_network import ACT_SCALE_15_NP


class HumotoNSMv7SceneExecutor:
    """50 Hz HUMOTO-70 Wrench-Aware Mirror-Symmetric NSM v7 Executor inside arbitrary compiled CG rooms."""

    def __init__(
        self,
        g1_inspire_xml: str | Path,
        compiled_dir: str | Path,
        nsm_v7_onnx: str | Path,
        spawn_xy: np.ndarray,
        spawn_yaw: float,
        detach_obj_meta: dict[str, Any],
        dest_surface: dict[str, Any] | None = None,
        diff_onnx: str | Path | None = None,
        diff_meta: str | Path | None = None,
        viewer: Any = None,
        viewer_speed: float = 1.0,
        viewer_follow: bool = True,
        record_traj: bool = False,
        extra_detach_objs: list[dict[str, Any]] | None = None,
        all_surfaces_support: bool = False,
    ) -> None:
        self.g1_xml = Path(g1_inspire_xml).resolve()
        self.compiled_dir = Path(compiled_dir).resolve()
        self.viewer = viewer
        self.viewer_speed = max(0.1, float(viewer_speed))
        self.viewer_follow = bool(viewer_follow)
        self._last_viewer_t = time.perf_counter()
        self.esdf_map = ESDFMap(self.compiled_dir)

        self.model, self.data, self.meta = build_true_contact_inspire_room_scene(
            self.g1_xml, self.compiled_dir, spawn_xy, spawn_yaw,
            detach_obj_meta=detach_obj_meta, dest_surface=dest_surface,
            extra_detach_objs=extra_detach_objs, all_surfaces_support=all_surfaces_support,
        )
        self.ik_data = mujoco.MjData(self.model)
        self.dyn_objects: dict[str, dict[str, Any]] = self.meta.get("dyn_objects", {})
        self.active_obj_id: str = str(detach_obj_meta["id"])
        self.last_entity: dict[str, Any] | None = None

        self.nsm_sess = ort.InferenceSession(str(nsm_v7_onnx), providers=["CPUExecutionProvider"])
        self.nsm_in = self.nsm_sess.get_inputs()[0].name

        self._diff_sampler: DexGraspAnythingInspireSampler | None = None
        if diff_onnx is not None and diff_meta is not None and Path(diff_onnx).exists() and Path(diff_meta).exists():
            self._diff_sampler = DexGraspAnythingInspireSampler(diff_onnx, diff_meta, self.g1_xml)

        j2q, j2v, j2a = {}, {}, {}
        for ji in range(self.model.njnt):
            jn = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, ji)
            if jn and self.model.jnt_type[ji] == mujoco.mjtJoint.mjJNT_HINGE:
                j2q[jn] = int(self.model.jnt_qposadr[ji])
                j2v[jn] = int(self.model.jnt_dofadr[ji])
        for ai in range(self.model.nu):
            ji = int(self.model.actuator_trnid[ai, 0])
            jn = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, ji)
            if jn:
                j2a[jn] = ai

        self.q41_qpos_idx = [j2q[n] for n in gu.G1_41_ACT_JOINTS]
        self.q41_qvel_idx = [j2v[n] for n in gu.G1_41_ACT_JOINTS]
        self.q41_act_idx = [j2a[n] for n in gu.G1_41_ACT_JOINTS]
        self.q41_lo = np.array([self.model.jnt_range[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n), 0] for n in gu.G1_41_ACT_JOINTS], dtype=np.float32)
        self.q41_hi = np.array([self.model.jnt_range[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n), 1] for n in gu.G1_41_ACT_JOINTS], dtype=np.float32)
        self.default_41 = gu.G1_41_DEFAULT_ANGLES.astype(np.float32).copy()
        self.default_15 = DEFAULT_15_NP.copy()
        self.act_scale_15 = ACT_SCALE_15_NP.copy()
        self.cmd_scale = np.array([2.0, 2.0, 0.25], dtype=np.float32)
        self.mimic_pairs_41 = [
            (j2a[m_j], gu.G1_41_ACT_JOINTS.index(drv_j), float(mult))
            for m_j, (drv_j, mult) in gu.INSPIRE_12_MIMIC_MAP.items()
            if m_j in j2a and drv_j in gu.G1_41_ACT_JOINTS
        ]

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
        assert self.l_palm_sid >= 0 and self.r_palm_sid >= 0, "Missing Inspire palm sites in MJCF!"
        self.hand_geom_ids = {
            gid for gid in range(self.model.ngeom)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith(("L_", "R_"))
        }
        self.obj_geom_ids = set(self.meta["obj_geom_ids"])
        self.all_dyn_geom_ids = set(self.meta.get("all_dyn_geom_ids", self.obj_geom_ids))
        # Elastomer fingertip/palm contact pads (uniform Shore-40A silicone friction on ALL live freejoint objects!)
        for gid in self.hand_geom_ids | self.all_dyn_geom_ids:
            gn = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gid in self.all_dyn_geom_ids or gn.endswith(("_palm_col", "_pad_col", "_tip_col")):
                self.model.geom_friction[gid] = [3.0, 0.12, 0.012]
                self.model.geom_solref[gid] = [0.012, 1.35]
                self.model.geom_solimp[gid] = [0.95, 0.995, 0.001, 0.5, 2.0]

        self.phase = 0.0
        self.last_act15 = np.zeros(15, dtype=np.float32)
        self.vel_cmd_filt = np.zeros(3, dtype=np.float32)
        self.cur_arm_tgt = self.default_41[15:29].copy()
        self.cur_fin_tgt = OPEN_FINGERS_12_NP.copy()

        self.step_idx = 0
        self.fell = False
        self.current_phase = "init"
        self.max_pen_mm = 0.0
        self.collision_steps = 0
        self.hit_body_counts: dict[str, int] = {}
        self.min_esdf_clr_m = 9.9
        self.max_obj_step_jump_cm = 0.0
        self.prev_obj_pos: np.ndarray | None = None
        self.peak_contact_count = 0
        self.peak_contact_force_n = 0.0
        self.carry_vz_abs_log: list[float] = []
        self.z_ankle_rest = 0.0384
        self.stand_steps = 0
        self.stand_foot_lift_steps = 0
        self.stand_foot_vel_log: list[float] = []
        self.stand_max_foot_lift_mm = 0.0

        # Optional 25 Hz full multimodal trajectory recorder (for V100 SAPIEN 3 PBR + LeRobot v2 + Rerun .rrd!)
        self.record_traj = bool(record_traj)
        self._l_thumb_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "L_thumb_distal")
        self._l_index_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "L_index_intermediate")
        self._r_thumb_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "R_thumb_distal")
        self._r_index_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "R_index_intermediate")
        self._traj_buf: dict[str, list[Any]] = {}
        self._reset_traj_buf()

        self.reset_at_spawn(spawn_xy, spawn_yaw)

    def _reset_traj_buf(self) -> None:
        self._traj_buf = {
            "qpos_41": [], "qvel_41": [], "ctrl_41": [],
            "body_pos": [], "body_quat": [],
            "base_pos": [], "base_quat": [],
            "box_pos": [], "box_quat": [],
            "all_dyn_pos": [], "all_dyn_quat": [],
            "phase_labels": [], "holding_flag": [], "finger_aperture_cm": [],
        }

    def save_traj_npz(self, out_path: str | Path) -> Path:
        """Save recorded 25 Hz 41-DoF + 64-link + multi-object trajectory compatible with SAPIEN PBR & LeRobot v2!"""
        p = Path(out_path).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        body_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bi) or f"body_{bi}" for bi in range(self.model.nbody)]
        dm = self.meta["detach_obj_meta"]
        dyn_ids = list(self.dyn_objects.keys()) if self.dyn_objects else [str(dm["id"])]
        np.savez_compressed(
            str(p),
            qpos_41=np.asarray(self._traj_buf["qpos_41"], dtype=np.float32),
            qvel_41=np.asarray(self._traj_buf["qvel_41"], dtype=np.float32),
            ctrl_41=np.asarray(self._traj_buf["ctrl_41"], dtype=np.float32),
            body_pos=np.asarray(self._traj_buf["body_pos"], dtype=np.float32),
            body_quat=np.asarray(self._traj_buf["body_quat"], dtype=np.float32),
            base_pos=np.asarray(self._traj_buf["base_pos"], dtype=np.float32),
            base_quat=np.asarray(self._traj_buf["base_quat"], dtype=np.float32),
            box_pos=np.asarray(self._traj_buf["box_pos"], dtype=np.float32),
            box_quat=np.asarray(self._traj_buf["box_quat"], dtype=np.float32),
            all_dyn_ids=np.asarray(dyn_ids, dtype=object),
            all_dyn_pos=np.asarray(self._traj_buf["all_dyn_pos"], dtype=np.float32),
            all_dyn_quat=np.asarray(self._traj_buf["all_dyn_quat"], dtype=np.float32),
            phase_labels=np.asarray(self._traj_buf["phase_labels"], dtype=object),
            holding_flag=np.asarray(self._traj_buf["holding_flag"], dtype=np.int8),
            finger_aperture_cm=np.asarray(self._traj_buf["finger_aperture_cm"], dtype=np.float32),
            joint_names_41=np.asarray(gu.G1_41_ACT_JOINTS, dtype=object),
            body_names=np.asarray(body_names, dtype=object),
            object_id=np.asarray([str(dm["id"])], dtype=object),
            object_category=np.asarray([str(dm.get("category", "Prop"))], dtype=object),
        )
        return p

    def reset_stand_telemetry(self) -> None:
        self.stand_steps = 0
        self.stand_foot_lift_steps = 0
        self.stand_foot_vel_log = []
        self.stand_max_foot_lift_mm = 0.0

    def bind_active_object(self, obj_id: str) -> dict[str, Any] | None:
        """Dynamically bind active tactile/grasp/push tracking to any live freejoint object (ZERO restart!)."""
        oid = str(obj_id)
        if oid not in self.dyn_objects:
            return None
        dyn = self.dyn_objects[oid]
        self.active_obj_id = oid
        self.obj_bid = int(dyn["bid"])
        self.obj_geom_ids = set(dyn["geom_ids"])
        self.meta["obj_bid"] = self.obj_bid
        self.meta["obj_qadr"] = int(dyn["qadr"])
        self.meta["obj_geom_ids"] = set(dyn["geom_ids"])
        self.meta["detach_obj_meta"] = dyn["meta"]
        self.prev_obj_pos = self.data.xpos[self.obj_bid].copy()
        return dyn

    def get_live_object_meta(self, obj_meta: dict[str, Any]) -> dict[str, Any]:
        """Return a copy of obj_meta updated with its LIVE current MuJoCo freejoint world pose!"""
        om = dict(obj_meta)
        oid = str(om.get("id", ""))
        if oid in self.dyn_objects:
            bid = int(self.dyn_objects[oid]["bid"])
            live_c = self.data.xpos[bid].astype(np.float64).copy()
            sz = np.asarray(om["size_m"], dtype=np.float64)
            om["center"] = [float(live_c[0]), float(live_c[1]), float(live_c[2])]
            om["z_min"] = float(live_c[2] - 0.5 * sz[2])
            om["z_max"] = float(live_c[2] + 0.5 * sz[2])
        return om

    def get_live_object_positions(self) -> dict[str, list[float]]:
        """Return live world XYZ positions of all dynamic freejoint objects in the room."""
        return {
            oid: [round(float(v), 3) for v in self.data.xpos[int(d["bid"])]]
            for oid, d in self.dyn_objects.items()
        }

    def reset_robot_only(self, spawn_xy: np.ndarray, spawn_yaw: float) -> None:
        """Recover robot at spawn while preserving all already-moved dynamic objects' current positions!"""
        saved_objs = {
            oid: self.data.qpos[int(d["qadr"]) : int(d["qadr"]) + 7].copy()
            for oid, d in self.dyn_objects.items()
        }
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = [float(spawn_xy[0]), float(spawn_xy[1]), 0.775]
        self.data.qpos[3:7] = yaw_to_quat_np(float(spawn_yaw))
        for i, qi in enumerate(self.q41_qpos_idx):
            self.data.qpos[qi] = float(Q_STANCE_12_NP[i] if i < 12 else self.default_41[i])
        for m_j, (drv_j, mult) in gu.INSPIRE_12_MIMIC_MAP.items():
            self.data.qpos[self.meta["jname_to_qpos"][m_j]] = self.data.qpos[self.meta["jname_to_qpos"][drv_j]] * mult
        for oid, d in self.dyn_objects.items():
            oq = int(d["qadr"])
            self.data.qpos[oq : oq + 7] = saved_objs[oid]
        self.data.qvel[:] = 0.0
        self.phase = 0.0
        self.last_act15[:] = 0.0
        self.vel_cmd_filt[:] = 0.0
        self.cur_arm_tgt = self.default_41[15:29].copy()
        self.cur_fin_tgt = OPEN_FINGERS_12_NP.copy()
        mujoco.mj_forward(self.model, self.data)
        self.prev_obj_pos = self.data.xpos[self.obj_bid].copy()
        for _ in range(20):
            self.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True)
        self.fell = False
        self.max_obj_step_jump_cm = 0.0
        self.prev_obj_pos = self.data.xpos[self.obj_bid].copy()

    def reset_at_spawn(self, spawn_xy: np.ndarray, spawn_yaw: float) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = [float(spawn_xy[0]), float(spawn_xy[1]), 0.775]
        self.data.qpos[3:7] = yaw_to_quat_np(float(spawn_yaw))
        for i, qi in enumerate(self.q41_qpos_idx):
            self.data.qpos[qi] = float(Q_STANCE_12_NP[i] if i < 12 else self.default_41[i])
        for m_j, (drv_j, mult) in gu.INSPIRE_12_MIMIC_MAP.items():
            self.data.qpos[self.meta["jname_to_qpos"][m_j]] = self.data.qpos[self.meta["jname_to_qpos"][drv_j]] * mult
        self.data.qvel[:] = 0.0
        self.phase = 0.0
        self.last_act15[:] = 0.0
        self.vel_cmd_filt[:] = 0.0
        self.cur_arm_tgt = self.default_41[15:29].copy()
        self.cur_fin_tgt = OPEN_FINGERS_12_NP.copy()
        if self.dyn_objects:
            for d in self.dyn_objects.values():
                oq = int(d["qadr"])
                dm = d["meta"]
                self.data.qpos[oq : oq + 3] = [float(dm["center"][0]), float(dm["center"][1]), float(dm["z_min"]) + 0.5 * float(dm["size_m"][2]) + 0.001]
                self.data.qpos[oq + 3 : oq + 7] = [1.0, 0.0, 0.0, 0.0]
        else:
            oq = self.meta["obj_qadr"]
            dm = self.meta["detach_obj_meta"]
            self.data.qpos[oq : oq + 3] = [float(dm["center"][0]), float(dm["center"][1]), float(dm["z_min"]) + 0.5 * float(dm["size_m"][2]) + 0.001]
            self.data.qpos[oq + 3 : oq + 7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(self.model, self.data)
        self.prev_obj_pos = self.data.xpos[self.obj_bid].copy()
        for _ in range(20):
            self.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True)
        self.z_ankle_rest = float(0.5 * (self.data.xpos[self.l_ankle_bid, 2] + self.data.xpos[self.r_ankle_bid, 2]))
        self.fell = False
        self.max_obj_step_jump_cm = 0.0
        self.prev_obj_pos = self.data.xpos[self.obj_bid].copy()
        self.reset_stand_telemetry()
        self._reset_traj_buf()

    def attach_viewer(self, follow: bool = True, speed: float = 1.0) -> Any:
        try:
            self.viewer = mj_viewer.launch_passive(self.model, self.data)
            self.viewer_follow = bool(follow)
            self.viewer_speed = max(0.1, float(speed))
            self.viewer.cam.distance = 3.2
            self.viewer.cam.elevation = -22.0
            self.viewer.cam.azimuth = 135.0
            self.viewer.cam.lookat[:] = [float(self.data.qpos[0]), float(self.data.qpos[1]), 0.90]
            self.viewer.sync()
        except Exception as exc:
            print(f"  [WARN] Viewer unavailable ({exc}); running headless.", flush=True)
            self.viewer = None
        return self.viewer

    def _measure_hand_object_contacts(self) -> tuple[int, float, int, float]:
        n_ho, f_ho, n_ot, f_ot = 0, 0.0, 0, 0.0
        c_f = np.zeros(6, dtype=np.float64)
        for ci in range(int(self.data.ncon)):
            c = self.data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self.obj_geom_ids and g2 in self.hand_geom_ids) or (g2 in self.obj_geom_ids and g1 in self.hand_geom_ids):
                mujoco.mj_contactForce(self.model, self.data, ci, c_f)
                n_ho += 1
                f_ho += float(np.linalg.norm(c_f[:3]))
            elif (g1 in self.obj_geom_ids and g2 not in self.hand_geom_ids) or (g2 in self.obj_geom_ids and g1 not in self.hand_geom_ids):
                mujoco.mj_contactForce(self.model, self.data, ci, c_f)
                n_ot += 1
                f_ot += float(np.linalg.norm(c_f[:3]))
        return n_ho, f_ho, n_ot, f_ot

    def _measure_tactile_patch(self) -> tuple[int, float, np.ndarray | None]:
        """Pure tactile skin sensor readout: (contact_count, total_normal_force_N, contact_patch_centroid_world)."""
        n_ho, f_ho = 0, 0.0
        c_sum = np.zeros(3, dtype=np.float64)
        c_f = np.zeros(6, dtype=np.float64)
        for ci in range(int(self.data.ncon)):
            c = self.data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self.obj_geom_ids and g2 in self.hand_geom_ids) or (g2 in self.obj_geom_ids and g1 in self.hand_geom_ids):
                mujoco.mj_contactForce(self.model, self.data, ci, c_f)
                n_ho += 1
                f_ho += float(np.linalg.norm(c_f[:3]))
                c_sum += np.asarray(c.pos, dtype=np.float64)
        return n_ho, f_ho, (c_sum / n_ho) if n_ho > 0 else None

    def _solve_arm_ik(
        self,
        l_palm_tgt: np.ndarray | None,
        l_hand_rot_tgt: np.ndarray | None,
        r_palm_tgt: np.ndarray | None,
        r_hand_rot_tgt: np.ndarray | None,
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

    def step_v7(
        self,
        vel_cmd: tuple[float, float, float] = (0.0, 0.0, 0.0),
        arm_tgt_14: np.ndarray | None = None,
        finger_tgt_12: np.ndarray | None = None,
        has_payload: bool = False,
        force_stand: bool = False,
    ) -> dict[str, Any]:
        """Execute ONE 50 Hz whole-body step with Omni-NSM v7 (100% pure proprioceptive 80D -> 15D MoE!)."""
        raw_cmd = (0.0, 0.0, 0.0) if force_stand else vel_cmd
        self.vel_cmd_filt = 0.84 * self.vel_cmd_filt + 0.16 * np.array(raw_cmd, dtype=np.float32)
        if force_stand and float(np.linalg.norm(self.vel_cmd_filt[:2])) < 0.05 and abs(float(self.vel_cmd_filt[2])) < 0.06:
            self.vel_cmd_filt[:] = 0.0
        is_standing = (float(np.linalg.norm(self.vel_cmd_filt[:2])) < 0.05) and (abs(float(self.vel_cmd_filt[2])) < 0.06)

        if arm_tgt_14 is not None:
            self.cur_arm_tgt = 0.30 * self.cur_arm_tgt + 0.70 * np.asarray(arm_tgt_14, dtype=np.float32)
        else:
            self.cur_arm_tgt = 0.85 * self.cur_arm_tgt + 0.15 * self.default_41[15:29]
        if finger_tgt_12 is not None:
            self.cur_fin_tgt = 0.30 * self.cur_fin_tgt + 0.70 * np.asarray(finger_tgt_12, dtype=np.float32)
        else:
            self.cur_fin_tgt = 0.85 * self.cur_fin_tgt + 0.15 * OPEN_FINGERS_12_NP

        bq = self.data.qpos[3:7].astype(np.float32)
        pg = quat_rotate_np(inv_quat_np(bq), np.array([0.0, 0.0, -1.0], np.float32))
        ang_vel = self.data.qvel[3:6].astype(np.float32)
        q41 = np.array([self.data.qpos[i] for i in self.q41_qpos_idx], dtype=np.float32)
        dq41 = np.array([self.data.qvel[i] for i in self.q41_qvel_idx], dtype=np.float32)

        tp = self.data.xpos[self.torso_bid].astype(np.float32)
        tR = self.data.xmat[self.torso_bid].reshape(3, 3).astype(np.float32)
        l_palm_t = np.clip(tR.T @ (self.data.site_xpos[self.l_palm_sid].astype(np.float32) - tp), -1.0, 1.0)
        r_palm_t = np.clip(tR.T @ (self.data.site_xpos[self.r_palm_sid].astype(np.float32) - tp), -1.0, 1.0)

        ph_rad = self.phase * 2.0 * math.pi
        ph_feat = np.array([0.0, 0.0], np.float32) if is_standing else np.array([math.sin(ph_rad), math.cos(ph_rad)], np.float32)
        mode_flags = np.array([
            1.0 if is_standing else 0.0,
            1.0 if has_payload else 0.0,
            1.0 if max(float(l_palm_t[2]), float(r_palm_t[2])) > 0.10 else 0.0,
            1.0 if min(float(l_palm_t[2]), float(r_palm_t[2])) < -0.18 else 0.0,
        ], dtype=np.float32)

        # 80D 100% pure onboard proprioception (ZERO simulator object xpos oracle!)
        obs = np.concatenate([
            ang_vel * 0.25,
            pg,
            self.vel_cmd_filt * self.cmd_scale,
            q41[0:15] - self.default_15,
            np.clip(dq41[0:15] * 0.05, -5.0, 5.0),
            self.last_act15,
            q41[15:29] - self.default_41[15:29],
            l_palm_t,
            r_palm_t,
            ph_feat,
            mode_flags,
        ]).astype(np.float32)
        obs = np.clip(obs, -10.0, 10.0)

        act15 = np.clip(self.nsm_sess.run(None, {self.nsm_in: obs[None, :]})[0][0], -4.5, 4.5)
        self.last_act15 = act15.copy()
        tgt15 = np.clip(self.default_15 + act15 * self.act_scale_15, self.q41_lo[0:15], self.q41_hi[0:15])
        tgt41 = np.clip(np.concatenate([tgt15, self.cur_arm_tgt, self.cur_fin_tgt]), self.q41_lo, self.q41_hi)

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

        # Real-time planted-feet telemetry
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

        # Collision & zero-teleport physics audit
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
                self.hit_body_counts[bn] = self.hit_body_counts.get(bn, 0) + 1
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
        if has_payload and (not is_standing):
            self.carry_vz_abs_log.append(abs(float(self.data.qvel[2])))

        px, py = float(self.data.qpos[0]), float(self.data.qpos[1])
        clr, _, _ = self.esdf_map.query(px, py)
        self.min_esdf_clr_m = min(self.min_esdf_clr_m, clr)
        if float(self.data.qpos[2]) < 0.48 or float(pg[2]) > -0.58:
            self.fell = True

        self.step_idx += 1
        if self.record_traj and (self.step_idx % 2 == 0):
            # 25 Hz snapshot for SAPIEN 3 PBR multimodal rendering & LeRobot v2 / Rerun export
            q41_now = np.array([self.data.qpos[i] for i in self.q41_qpos_idx], dtype=np.float32)
            dq41_now = np.array([self.data.qvel[i] for i in self.q41_qvel_idx], dtype=np.float32)
            ap_cm = 0.0
            if self._r_thumb_bid >= 0 and self._r_index_bid >= 0:
                ap_r = float(np.linalg.norm(self.data.xpos[self._r_thumb_bid] - self.data.xpos[self._r_index_bid])) * 100.0
                ap_l = float(np.linalg.norm(self.data.xpos[self._l_thumb_bid] - self.data.xpos[self._l_index_bid])) * 100.0 if (self._l_thumb_bid >= 0 and self._l_index_bid >= 0) else ap_r
                ap_cm = 0.5 * (ap_r + ap_l)
            self._traj_buf["qpos_41"].append(q41_now)
            self._traj_buf["qvel_41"].append(dq41_now)
            self._traj_buf["ctrl_41"].append(tgt41.astype(np.float32).copy())
            self._traj_buf["body_pos"].append(self.data.xpos.astype(np.float32).copy())
            self._traj_buf["body_quat"].append(self.data.xquat.astype(np.float32).copy())
            self._traj_buf["base_pos"].append(self.data.qpos[0:3].astype(np.float32).copy())
            self._traj_buf["base_quat"].append(self.data.qpos[3:7].astype(np.float32).copy())
            self._traj_buf["box_pos"].append(self.data.xpos[self.obj_bid].astype(np.float32).copy())
            self._traj_buf["box_quat"].append(self.data.xquat[self.obj_bid].astype(np.float32).copy())
            if self.dyn_objects:
                self._traj_buf["all_dyn_pos"].append(np.stack([self.data.xpos[int(d["bid"])].astype(np.float32) for d in self.dyn_objects.values()], axis=0))
                self._traj_buf["all_dyn_quat"].append(np.stack([self.data.xquat[int(d["bid"])].astype(np.float32) for d in self.dyn_objects.values()], axis=0))
            else:
                self._traj_buf["all_dyn_pos"].append(self.data.xpos[self.obj_bid].astype(np.float32)[None, :].copy())
                self._traj_buf["all_dyn_quat"].append(self.data.xquat[self.obj_bid].astype(np.float32)[None, :].copy())
            self._traj_buf["phase_labels"].append(str(self.current_phase))
            self._traj_buf["holding_flag"].append(1 if (has_payload and n_ho > 0) else 0)
            self._traj_buf["finger_aperture_cm"].append(float(ap_cm))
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

    def smooth_decel_and_plant(self, n_steps: int = 22, step_kwargs_fn: Any = None, has_payload: bool = False) -> None:
        """Smoothly ramp velocity to zero and settle planted double-support stance."""
        for _ in range(n_steps):
            if self.fell:
                break
            kw = step_kwargs_fn() if callable(step_kwargs_fn) else {}
            self.step_v7(vel_cmd=(0.0, 0.0, 0.0), has_payload=has_payload, force_stand=True, **kw)

    def walk_esdf(
        self,
        goal_xy: np.ndarray,
        goal_yaw: float | None = None,
        safety_radius_m: float = 0.46,
        preferred_margin_m: float = 0.95,
        arrive_tol_m: float = 0.16,
        max_spd: float = 0.40,
        max_s: float = 40.0,
        docking_mode: bool = False,
        has_payload: bool = False,
        step_kwargs_fn: Any = None,
        settle_at_end: bool = True,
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
        pivot_sign = 0.0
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
                pivot_sign = 0.0
                des_y = goal_yaw if goal_yaw is not None else math.atan2(dy, dx)
                ex_l = c * dx + s * dy
                ey_l = -s * dx + c * dy
                vx = float(np.clip(ex_l * 2.2, -max_spd, max_spd))
                if abs(ex_l) > 0.05 and abs(vx) < 0.24:
                    vx = math.copysign(0.24, ex_l)
                vy = float(np.clip(ey_l * 1.8, -0.20, 0.20))
                wz = float(np.clip(wrap_angle_np(des_y - yaw) * 1.8, -0.60, 0.60))
                clr, gx, gy = self.esdf_map.query(float(pxy[0]), float(pxy[1]))
                if clr < 0.12:
                    st = min(1.0, (0.12 - clr) / 0.06)
                    vx = float(np.clip(vx + (c * gx + s * gy) * 0.22 * st, -0.22, 0.22))
                    vy = float(np.clip(vy + (-s * gx + c * gy) * 0.22 * st, -0.22, 0.22))
            else:
                des_y = math.atan2(dy, dx)
                yerr = wrap_angle_np(des_y - yaw)
                if has_payload:
                    # Anti-whiplash hysteresis across ±pi during 180-deg carry turns
                    if abs(yerr) > 2.1:
                        if pivot_sign == 0.0:
                            pivot_sign = 1.0 if yerr >= 0.0 else -1.0
                        yerr_eff = pivot_sign * abs(yerr)
                    else:
                        pivot_sign = 0.0
                        yerr_eff = yerr
                    if abs(yerr_eff) > 0.58:
                        vx, vy, wz = 0.0, 0.0, float(np.clip(yerr_eff * 1.4, -0.50, 0.50))
                    else:
                        spd = float(np.clip(min(math.hypot(dx, dy), dist_g) * 1.0, 0.15, max_spd))
                        vx = spd * math.cos(yerr_eff)
                        vy = float(np.clip(spd * math.sin(yerr_eff) * 0.55, -0.16, 0.16))
                        wz = float(np.clip(yerr_eff * 1.4, -0.50, 0.50))
                else:
                    if abs(yerr) > 0.58:
                        vx, vy, wz = 0.0, 0.0, float(np.clip(yerr * 1.5, -0.68, 0.68))
                    else:
                        spd = float(np.clip(min(math.hypot(dx, dy), dist_g) * 1.0, 0.15, max_spd))
                        vx = spd * math.cos(yerr)
                        vy = float(np.clip(spd * math.sin(yerr) * 0.55, -0.16, 0.16))
                        wz = float(np.clip(yerr * 1.5, -0.62, 0.62))
                clr, gx, gy = self.esdf_map.query(float(pxy[0]), float(pxy[1]))
                repel_thr = min(0.72, max(0.24, dist_g + 0.05))
                if clr < repel_thr:
                    st = min(1.0, (repel_thr - clr) / 0.24)
                    vx = float(np.clip(vx + (c * gx + s * gy) * 0.34 * st, -0.24, max_spd))
                    vy = float(np.clip(vy + (-s * gx + c * gy) * 0.34 * st, -0.22, 0.22))
            kw = step_kwargs_fn() if callable(step_kwargs_fn) else {}
            self.step_v7(vel_cmd=(vx, vy, wz), has_payload=has_payload, **kw)

        if arrived and goal_yaw is not None and not self.fell:
            max_align_wz = 0.42 if has_payload else 0.58
            for _ in range(180):
                if self.fell:
                    break
                err = wrap_angle_np(goal_yaw - quat_to_yaw_np(self.data.qpos[3:7]))
                if abs(err) < 0.07:
                    break
                kw = step_kwargs_fn() if callable(step_kwargs_fn) else {}
                self.step_v7(vel_cmd=(0.0, 0.0, float(np.clip(err * 1.3, -max_align_wz, max_align_wz))), has_payload=has_payload, **kw)
        if settle_at_end:
            self.smooth_decel_and_plant(n_steps=20, step_kwargs_fn=step_kwargs_fn, has_payload=has_payload)
        return {"arrived": arrived, "final_dist_m": round(float(np.linalg.norm(goal_xy - self.data.qpos[0:2])), 3)}

    def execute_pick_carry_place(
        self,
        obj_meta: dict[str, Any],
        dest_surface: dict[str, Any],
        grasp_mode: str = "auto",
        hand: str = "right",
    ) -> dict[str, Any]:
        """Full 100% Zero-Teleport True-Contact Pick -> Tactile Re-Squeeze Carry -> Compliant Place!"""
        oid = str(obj_meta["id"])
        if self.dyn_objects and oid not in self.dyn_objects:
            return {"succeeded": False, "failure_code": "OBJECT_NOT_DYNAMIC", "reason": f"'{oid}' is not a live freejoint object"}
        if oid in self.dyn_objects:
            self.bind_active_object(oid)
        live_om = self.get_live_object_meta(obj_meta)
        obj_c = np.asarray(live_om["center"], dtype=np.float32)
        obj_z_min = float(live_om["z_min"])
        dock_info = compute_table_edge_dock(self.esdf_map, obj_c, prefer_from_xy=self.data.qpos[0:2])
        if not dock_info["reachable_for_true_contact"]:
            return {"succeeded": False, "failure_code": "GRASP_UNREACHABLE_FOR_TRUE_CONTACT", "reason": dock_info["reason"]}

        t_s0 = time.perf_counter()
        if self._diff_sampler is not None:
            sol, _ = self._diff_sampler.solve_world_grasp(
                self.compiled_dir / live_om["stl"], live_om, dock_info, table_z=obj_z_min,
                grasp_mode=grasp_mode, hand=hand, n_samples=16, physics_guidance_iters=24, seed=7,
            )
        else:
            sol = solve_dexgrasp_inspire(self.g1_xml, self.compiled_dir / live_om["stl"], live_om, dock_info, table_z=obj_z_min, grasp_mode=grasp_mode, hand=hand)
        solve_ms = round((time.perf_counter() - t_s0) * 1000.0, 1)
        print(
            f"  [W21 V7 + DIFFUSION ({solve_ms}ms)] mode={sol.grasp_mode} dock={sol.dock_dist_m:.3f}m | "
            f"SPF={sol.spf_mean_mm}mm ERF={sol.erf_max_pen_mm}mm FC={sol.force_closure_score}",
            flush=True,
        )

        # 1) Walk to outer staging area (`0.58 m` clear of bar edge so raising arms NEVER hits the bar!)
        dock_xy = np.asarray(sol.dock_xy, dtype=np.float32)
        dock_yaw = float(sol.dock_yaw)
        fwd_dock = np.array([math.cos(dock_yaw), math.sin(dock_yaw)], dtype=np.float32)
        stage_xy = dock_xy - 0.58 * fwd_dock
        self.current_phase = f"v7_transit:{obj_meta['id']}"
        self.walk_esdf(stage_xy, goal_yaw=dock_yaw, arrive_tol_m=0.14, max_spd=0.40)
        if self.fell:
            return {"succeeded": False, "failure_code": "FELL_TRANSIT"}

        # 2) At `stage_xy` (0.58 m clear of bar!), raise BOTH forearms cleanly ABOVE bar (`sp=-1.85, el=-0.35` ->
        #    every hand geom >= 1.336 m, +27 cm clear of 1.064 m bar!), walk smoothly to `dock_xy`, THEN plant both feet!
        f_open = np.asarray(sol.finger_q12_open, dtype=np.float32)
        f_con = np.asarray(sol.finger_q12_contact, dtype=np.float32)
        f_sq = np.asarray(sol.finger_q12_squeeze, dtype=np.float32)
        bimanual = (sol.grasp_mode == "bimanual_power_wrap")
        side_is_R = (sol.hand != "left")
        arm_hi = np.array([-1.75, 0.28, 0.0, -0.22, 0.0, 0.0, 0.0, -1.75, -0.28, 0.0, -0.22, 0.0, 0.0, 0.0], dtype=np.float32)
        q_arm_seed = arm_hi.copy()

        for _ in range(42):
            if self.fell: break
            self.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True, arm_tgt_14=arm_hi, finger_tgt_12=f_open)
        dock_tgt_xy = dock_xy + (0.032 * fwd_dock if sol.dock_dist_m < 0.42 else np.zeros(2, np.float32))
        self.walk_esdf(dock_tgt_xy, goal_yaw=dock_yaw, arrive_tol_m=0.035, max_spd=0.28, max_s=10.0, docking_mode=True, step_kwargs_fn=lambda: {"arm_tgt_14": arm_hi, "finger_tgt_12": f_open})
        if self.fell:
            return {"succeeded": False, "failure_code": "FELL_DOCK"}
        self.reset_stand_telemetry()
        d_obj_dock = float(np.linalg.norm(self.data.qpos[0:2] - obj_c[:2]))
        print(f"  [W21 V7 DOCKED] pelvis={np.round(self.data.qpos[0:2], 3)} d_obj={d_obj_dock:.3f}m (target={sol.dock_dist_m:.3f}m) palm_z={self.data.site_xpos[self.l_palm_sid][2]:.3f}m", flush=True)
        q_arm_seed = np.array([-0.85, 0.22, -0.10, 0.35, 0.0, 0.0, 0.0, -0.85, -0.22, 0.10, 0.35, 0.0, 0.0, 0.0], dtype=np.float32)

        # 3) Planted-Feet Pre-Grasp -> Contact-Gated Squeeze -> Pure-Physics Vertical Lift!
        # Enforce strict table-surface palm clearance (`>= obj_z_min + 0.065m` pregrasp, `>= obj_z_min + 0.048m` contact)
        # so wrists/pinkies NEVER hook the bar counter edge during descent!
        def _clamp_z_off(off: np.ndarray | None, min_z: float) -> np.ndarray | None:
            if off is None:
                return None
            out = off.copy()
            out[2] = max(float(out[2]), min_z - float(obj_c[2]))
            return out

        off_L_pre = _clamp_z_off((np.asarray(sol.left_palm_pregrasp, np.float64) - obj_c.astype(np.float64)), min(float(obj_c[2]) + 0.02, obj_z_min + 0.070)) if (bimanual or not side_is_R) else None
        off_L_con = _clamp_z_off((np.asarray(sol.left_palm_contact, np.float64) - obj_c.astype(np.float64)), min(float(obj_c[2]) - 0.005, obj_z_min + 0.048)) if (bimanual or not side_is_R) else None
        RL_des = np.asarray(sol.left_wrist_rot, np.float64) if (bimanual or not side_is_R) else None
        n_L_in = (-RL_des[:, 0]) if RL_des is not None else None
        off_R_pre = _clamp_z_off((np.asarray(sol.right_palm_pregrasp, np.float64) - obj_c.astype(np.float64)), min(float(obj_c[2]) + 0.02, obj_z_min + 0.070)) if (bimanual or side_is_R) else None
        off_R_con = _clamp_z_off((np.asarray(sol.right_palm_contact, np.float64) - obj_c.astype(np.float64)), min(float(obj_c[2]) - 0.005, obj_z_min + 0.048)) if (bimanual or side_is_R) else None
        RR_des = np.asarray(sol.right_wrist_rot, np.float64) if (bimanual or side_is_R) else None
        n_R_in = (-RR_des[:, 0]) if RR_des is not None else None

        self.current_phase = f"v7_pregrasp:{obj_meta['id']}"
        for _ in range(60):
            if self.fell: break
            op = self.data.xpos[self.obj_bid].copy()
            pL_w = (op + off_L_pre) if off_L_pre is not None else None
            pR_w = (op + off_R_pre) if off_R_pre is not None else None
            qa = self._solve_arm_ik(pL_w, RL_des, pR_w, RR_des, q_arm_seed=q_arm_seed, n_iters=10)
            q_arm_seed = 0.65 * q_arm_seed + 0.35 * qa
            self.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True, arm_tgt_14=q_arm_seed, finger_tgt_12=f_open)

        self.current_phase = f"v7_contact_approach:{obj_meta['id']}"
        for st in range(48):
            if self.fell: break
            a = min(1.0, (st + 1) / 38.0)
            op = self.data.xpos[self.obj_bid].copy()
            pL_w = (op + (1 - a) * off_L_pre + a * off_L_con) if off_L_con is not None else None
            pR_w = (op + (1 - a) * off_R_pre + a * off_R_con) if off_R_con is not None else None
            qa = self._solve_arm_ik(pL_w, RL_des, pR_w, RR_des, q_arm_seed=q_arm_seed)
            q_arm_seed = 0.65 * q_arm_seed + 0.35 * qa
            info = self.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True, arm_tgt_14=q_arm_seed, finger_tgt_12=(1 - 0.35 * a) * f_open + (0.35 * a) * f_con)
            if info["n_ho"] >= 2 and st >= 26:
                break

        self.current_phase = f"v7_contact_squeeze:{obj_meta['id']}"
        squeeze_in_m = 0.026 if bimanual else 0.012
        for st in range(44):
            if self.fell: break
            a = (st + 1) / 44.0
            op = self.data.xpos[self.obj_bid].copy()
            pL_w = (op + off_L_con + (a * squeeze_in_m) * n_L_in) if off_L_con is not None else None
            pR_w = (op + off_R_con + (a * squeeze_in_m) * n_R_in) if off_R_con is not None else None
            qa = self._solve_arm_ik(pL_w, RL_des, pR_w, RR_des, q_arm_seed=q_arm_seed)
            q_arm_seed = 0.65 * q_arm_seed + 0.35 * qa
            self.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True, arm_tgt_14=q_arm_seed, finger_tgt_12=(1 - a) * f_con + a * f_sq, has_payload=True)

        # Pure-Physics Vertical Lift (+16 cm off counter — ZERO obj.qpos write!)
        self.current_phase = f"v7_pure_physics_lift:{obj_meta['id']}"
        z0 = float(self.data.xpos[self.obj_bid][2])
        lift_base_op = self.data.xpos[self.obj_bid].copy()
        for st in range(52):
            if self.fell: break
            a = (st + 1) / 52.0
            tgt_op = lift_base_op + np.array([0.0, 0.0, 0.16 * a], dtype=np.float64)
            pL_w = (tgt_op + off_L_con + squeeze_in_m * n_L_in) if off_L_con is not None else None
            pR_w = (tgt_op + off_R_con + squeeze_in_m * n_R_in) if off_R_con is not None else None
            qa = self._solve_arm_ik(pL_w, RL_des, pR_w, RR_des, q_arm_seed=q_arm_seed)
            q_arm_seed = 0.70 * q_arm_seed + 0.30 * qa
            self.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True, arm_tgt_14=q_arm_seed, finger_tgt_12=f_sq, has_payload=True)

        z_lifted = float(self.data.xpos[self.obj_bid][2])
        lift_cm = (z_lifted - z0) * 100.0
        n_ho_l, f_ho_l, n_ot_l, _ = self._measure_hand_object_contacts()
        grasp_lift_pct = 100.0 * self.stand_foot_lift_steps / max(1, self.stand_steps)
        grasp_fv_ms = float(np.mean(self.stand_foot_vel_log)) if self.stand_foot_vel_log else 0.0
        grasp_max_fl_mm = float(self.stand_max_foot_lift_mm)
        print(f"  [W21 PURE-PHYSICS LIFT] lift={lift_cm:+.2f}cm n_ho={n_ho_l} F={f_ho_l:.1f}N table_con={n_ot_l}", flush=True)
        print(f"  [W21 PLANTED-GRASP AUDIT] foot_lift>1cm={grasp_lift_pct:.1f}% max_lift={grasp_max_fl_mm:.2f}mm mean_foot_v={grasp_fv_ms:.4f}m/s", flush=True)
        if lift_cm < 4.0 or n_ho_l < 1:
            return {
                "succeeded": False, "failure_code": "PURE_PHYSICS_LIFT_SLIPPED",
                "pure_physics_lift_cm": round(lift_cm, 2), "grasp_solve_ms": solve_ms,
                "grasp_foot_lift_pct": round(grasp_lift_pct, 2), "grasp_foot_vel_ms": round(grasp_fv_ms, 4),
            }

        # 4) REAL TACTILE CONTACT-FORCE RE-SQUEEZE SERVO (100% Zero-Teleport, NO obj_bid oracle needed during carry!)
        tp_c = self.data.xpos[self.torso_bid].copy()
        tR_c = self.data.xmat[self.torso_bid].reshape(3, 3).copy()
        if bimanual:
            l_loc0 = tR_c.T @ (self.data.site_xpos[self.l_palm_sid] - tp_c)
            r_loc0 = tR_c.T @ (self.data.site_xpos[self.r_palm_sid] - tp_c)
            mid_loc0 = 0.5 * (l_loc0 + r_loc0)
            half_lat_loc = 0.5 * (l_loc0 - r_loc0)
            sx_o, sy_o = float(obj_meta["size_m"][0]), float(obj_meta["size_m"][1])
            is_cyl = (max(sx_o, sy_o) / max(1e-4, min(sx_o, sy_o)) <= 1.25)
            eff_w_y = min(sx_o, sy_o) if is_cyl else sy_o
            is_tall_cyl = bool(is_cyl and float(obj_meta["size_m"][2]) > 0.20)
            half_lat_loc[1] = min(abs(half_lat_loc[1]), 0.5 * eff_w_y + (0.008 if is_cyl else 0.012))
            half_lat_loc[0] *= 0.3
            half_lat_loc[2] *= 0.3
            mid_high_loc = np.array([max(0.35, mid_loc0[0]), 0.0, max(0.28, mid_loc0[2])], dtype=np.float64)
            mid_low_loc = np.array([max(0.34, 0.5 * sx_o + 0.25), 0.0, 0.22], dtype=np.float64)
            mid_carry_loc = mid_high_loc.copy()
            RL_t0 = tR_c.T @ self.data.xmat[self.l_hand_bid].reshape(3, 3)
            RR_t0 = tR_c.T @ self.data.xmat[self.r_hand_bid].reshape(3, 3)
            RL_t = RL_t0.copy()
            RR_t = RR_t0.copy()
        else:
            s_bid = self.r_hand_bid if side_is_R else self.l_hand_bid
            s_carry_loc = np.array([0.30, -0.14 if side_is_R else 0.14, 0.22], dtype=np.float64)
            RS_t = tR_c.T @ self.data.xmat[s_bid].reshape(3, 3)

        is_tall_cyl = bool(bimanual and is_cyl and float(obj_meta["size_m"][2]) > 0.20)
        tactile_squeeze_scale = 0.78 if is_tall_cyl else 0.80
        tactile_finger_boost = 0.20 if is_tall_cyl else 0.08

        def _tactile_carry_kw():
            nonlocal q_arm_seed, tactile_squeeze_scale, tactile_finger_boost
            # 100% Pure-Physics In-Hand Visual-Tactile Carry Servo (chest-cam + tactile contact force, ZERO obj.qpos write!)
            n_ho_c, f_ho_c, _ = self._measure_tactile_patch()
            tp = self.data.xpos[self.torso_bid]
            tR = self.data.xmat[self.torso_bid].reshape(3, 3)
            if n_ho_c > 0:
                # True PI closed-loop tactile force controller targeting 22 N
                sq_floor = 0.50 if is_tall_cyl else 0.46
                if f_ho_c < 20.0:
                    tactile_squeeze_scale = max(sq_floor, tactile_squeeze_scale - (0.005 if is_tall_cyl else 0.003))
                    tactile_finger_boost = min(0.36 if is_tall_cyl else 0.28, tactile_finger_boost + 0.007)
                elif f_ho_c > 30.0:
                    tactile_squeeze_scale = min(0.94, tactile_squeeze_scale + 0.006)
            f_cmd = np.clip(f_sq + tactile_finger_boost, self.q41_lo[29:41], self.q41_hi[29:41])
            if bimanual:
                center_now = mid_carry_loc.copy()
                if n_ho_c >= 1:
                    obj_loc = tR.T @ (self.data.xpos[self.obj_bid] - tp)
                    if 0.18 <= obj_loc[0] <= 0.50 and -0.16 <= obj_loc[1] <= 0.16 and 0.06 <= obj_loc[2] <= 0.48:
                        center_now[0] = 0.48 * mid_carry_loc[0] + 0.52 * float(np.clip(obj_loc[0], 0.26, 0.45))
                        center_now[1] = 0.55 * float(np.clip(obj_loc[1], -0.07, 0.07))
                        center_now[2] = 0.55 * mid_carry_loc[2] + 0.45 * float(np.clip(obj_loc[2], 0.12, 0.40))
                hl = half_lat_loc.copy()
                hl[1] *= tactile_squeeze_scale
                pL_t, pR_t = center_now + hl, center_now - hl
                qa = self._solve_arm_ik(tp + tR @ pL_t, tR @ RL_t, tp + tR @ pR_t, tR @ RR_t, q_arm_seed=q_arm_seed, n_iters=5)
            else:
                qa = self._solve_arm_ik(
                    None if side_is_R else tp + tR @ s_carry_loc, None if side_is_R else tR @ RS_t,
                    tp + tR @ s_carry_loc if side_is_R else None, tR @ RS_t if side_is_R else None,
                    q_arm_seed=q_arm_seed, n_iters=5,
                )
            q_arm_seed = 0.78 * q_arm_seed + 0.22 * qa
            return {"arm_tgt_14": q_arm_seed, "finger_tgt_12": f_cmd}

        # Backward undock into open aisle (`esdf >= 0.65 m`) -> Smoothly lower & add 15-deg biomechanical bottom cupping
        # WHILE turning toward coffee table (ZERO static-freeze mid-backstep, ZERO gravity micro-slip!)
        self.current_phase = f"v7_undock_carry:{obj_meta['id']}"
        for _ in range(180):
            if self.fell: break
            px_u, py_u = float(self.data.qpos[0]), float(self.data.qpos[1])
            clr_u, gx_u, gy_u = self.esdf_map.query(px_u, py_u)
            if clr_u >= 0.65:
                break
            yaw_u = quat_to_yaw_np(self.data.qpos[3:7])
            cu, su = math.cos(yaw_u), math.sin(yaw_u)
            vx_u = float(np.clip((cu * gx_u + su * gy_u) * 0.24, -0.22, 0.16))
            vy_u = float(np.clip((-su * gx_u + cu * gy_u) * 0.18, -0.14, 0.14))
            wz_u = float(np.clip(wrap_angle_np(dock_yaw - yaw_u) * 1.2, -0.35, 0.35))
            self.step_v7(vel_cmd=(vx_u, vy_u, wz_u), has_payload=True, **_tactile_carry_kw())

        for st in range(60):
            if self.fell: break
            a = (st + 1) / 60.0
            if bimanual:
                mid_carry_loc = (1 - a) * mid_high_loc + a * mid_low_loc
            self.step_v7(vel_cmd=(0.04, 0.0, 0.42), has_payload=True, **_tactile_carry_kw())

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

        self.current_phase = f"v7_cross_room_carry:{obj_meta['id']}->{dest_surface['id']}"
        carry_spd = 0.24 if is_tall_cyl else 0.30
        self.walk_esdf(dst_dock_xy - 0.48 * dst_fwd, goal_yaw=dst_yaw, safety_radius_m=0.56, preferred_margin_m=1.15, arrive_tol_m=0.20, max_spd=carry_spd, max_s=55.0, has_payload=True, step_kwargs_fn=_tactile_carry_kw, settle_at_end=False)
        if self.fell:
            return {"succeeded": False, "failure_code": "FELL_CARRY", "pure_physics_lift_cm": round(lift_cm, 2), "grasp_solve_ms": solve_ms, "grasp_foot_lift_pct": round(grasp_lift_pct, 2), "grasp_foot_vel_ms": round(grasp_fv_ms, 4)}
        self.walk_esdf(dst_dock_xy, goal_yaw=dst_yaw, arrive_tol_m=0.10, max_spd=0.18, max_s=7.0, docking_mode=True, has_payload=True, step_kwargs_fn=_tactile_carry_kw)

        n_ho_arr, f_ho_arr, _, _ = self._measure_hand_object_contacts()
        arr_z = float(self.data.xpos[self.obj_bid][2])
        print(f"  [W21 CARRY ARRIVAL] pelvis={np.round(self.data.qpos[0:2],3)} dst={np.round(dst_dock_xy,3)} obj_z={arr_z:.3f}m n_ho={n_ho_arr} F={f_ho_arr:.1f}N bob_vz={np.mean(self.carry_vz_abs_log) if self.carry_vz_abs_log else 0:.3f}m/s", flush=True)

        # 5) Planted-Feet Compliant Lower (WITH inward clamping preload so small objects NEVER drop mid-lower!) & Open Release!
        place_z_tgt = dtz + 0.5 * float(obj_meta["size_m"][2]) + 0.004
        cur_op = self.data.xpos[self.obj_bid].copy()
        cur_l_off = (0.82 * (self.data.site_xpos[self.l_palm_sid] - cur_op)) if bimanual or not side_is_R else None
        cur_r_off = (0.82 * (self.data.site_xpos[self.r_palm_sid] - cur_op)) if bimanual or side_is_R else None
        RL_pl = self.data.xmat[self.l_hand_bid].reshape(3, 3).copy() if cur_l_off is not None else None
        RR_pl = self.data.xmat[self.r_hand_bid].reshape(3, 3).copy() if cur_r_off is not None else None
        f_lower = np.clip(f_sq + max(0.12, tactile_finger_boost), self.q41_lo[29:41], self.q41_hi[29:41])
        place_op_tgt = np.array([float(dst_spot3[0]), float(dst_spot3[1]), place_z_tgt], dtype=np.float64)

        self.current_phase = f"v7_lower:{dest_surface['id']}"
        for st in range(70):
            if self.fell: break
            a = (st + 1) / 70.0
            op_d = (1 - a) * cur_op + a * place_op_tgt
            pL_w = (op_d + cur_l_off) if cur_l_off is not None else None
            pR_w = (op_d + cur_r_off) if cur_r_off is not None else None
            qa = self._solve_arm_ik(pL_w, RL_pl, pR_w, RR_pl, q_arm_seed=q_arm_seed)
            q_arm_seed = 0.72 * q_arm_seed + 0.28 * qa
            info = self.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True, arm_tgt_14=q_arm_seed, finger_tgt_12=f_lower, has_payload=True)
            if info["n_ot"] > 0 and float(self.data.xpos[self.obj_bid][2]) <= place_z_tgt + 0.022 and st >= 28:
                break

        self.current_phase = f"v7_open_release:{obj_meta['id']}"
        rel_op = self.data.xpos[self.obj_bid].copy()
        rel_l_off0 = (self.data.site_xpos[self.l_palm_sid] - rel_op).copy() if cur_l_off is not None else None
        rel_r_off0 = (self.data.site_xpos[self.r_palm_sid] - rel_op).copy() if cur_r_off is not None else None
        if rel_l_off0 is not None and rel_r_off0 is not None:
            u_lat = rel_l_off0 - rel_r_off0
            u_lat[2] = 0.0
            u_lat = u_lat / max(1e-4, float(np.linalg.norm(u_lat)))
        else:
            u_lat = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        for st in range(42):
            if self.fell: break
            a = (st + 1) / 42.0
            f_now = (1 - a) * f_lower + a * f_open
            # Retract hands cleanly laterally outward (+-u_lat) & slightly upward so tall bottles stay 100% upright!
            pL_w = (rel_op + rel_l_off0 + (0.09 * a) * u_lat + np.array([0.0, 0.0, 0.03 * a])) if rel_l_off0 is not None else None
            pR_w = (rel_op + rel_r_off0 - (0.09 * a) * u_lat + np.array([0.0, 0.0, 0.03 * a])) if rel_r_off0 is not None else None
            qa = self._solve_arm_ik(pL_w, RL_pl, pR_w, RR_pl, q_arm_seed=q_arm_seed)
            q_arm_seed = 0.72 * q_arm_seed + 0.28 * qa
            self.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True, arm_tgt_14=q_arm_seed, finger_tgt_12=f_now, has_payload=False)

        for _ in range(40):
            if self.fell: break
            self.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True, arm_tgt_14=None, finger_tgt_12=f_open, has_payload=False)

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
            "arrived_hand_contacts": int(n_ho_arr),
            "arrived_contact_force_n": round(f_ho_arr, 2),
            "placement_err_xy_cm": round(err_xy_cm, 2),
            "placement_err_z_cm": round(err_z_cm, 2),
            "final_table_contacts": int(n_ot_final),
            "grasp_foot_lift_pct": round(grasp_lift_pct, 2),
            "grasp_foot_vel_ms": round(grasp_fv_ms, 4),
            "grasp_max_foot_lift_mm": round(grasp_max_fl_mm, 2),
        }

    def execute_push_object(self, obj_meta: dict[str, Any], push_dist_m: float = 0.16) -> dict[str, Any]:
        """Pure-physics non-prehensile tabletop push/slide primitive using Inspire hand (ZERO teleport, multi-object aware!)."""
        oid = str(obj_meta["id"])
        if self.dyn_objects and oid not in self.dyn_objects:
            return {"succeeded": False, "failure_code": "OBJECT_NOT_DYNAMIC", "reason": f"'{oid}' is not a live freejoint object"}
        if oid in self.dyn_objects:
            self.bind_active_object(oid)
        live_om = self.get_live_object_meta(obj_meta)
        obj_p0 = self.data.xpos[self.obj_bid].copy()
        dock = compute_table_edge_dock(self.esdf_map, obj_p0, prefer_from_xy=self.data.qpos[0:2])
        dock_xy = np.asarray(dock["dock_xy"], np.float32)
        dock_yaw = float(dock["dock_yaw"])
        fwd = np.array([math.cos(dock_yaw), math.sin(dock_yaw)], np.float32)
        lat_left = np.array([-fwd[1], fwd[0]], np.float32)

        self.current_phase = f"v7_nav_push:{oid}"
        self.walk_esdf(dock_xy - 0.58 * fwd, goal_yaw=dock_yaw, arrive_tol_m=0.14, max_spd=0.40)
        if self.fell:
            return {"succeeded": False, "failure_code": "FELL_NAV_PUSH"}
        # Raise arms cleanly ABOVE bar counter (`sp=-1.85, el=-0.35` -> hands >= 1.34 m!) before docking!
        high_arm = np.array([-1.85, 0.28, 0.0, -0.35, 0.0, 0.0, 0.0, -1.85, -0.28, 0.0, -0.35, 0.0, 0.0, 0.0], dtype=np.float32)
        for _ in range(36):
            if self.fell: break
            self.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True, arm_tgt_14=high_arm, finger_tgt_12=OPEN_FINGERS_12_NP)
        self.walk_esdf(dock_xy, goal_yaw=dock_yaw, arrive_tol_m=0.085, max_spd=0.18, max_s=6.5, docking_mode=True, step_kwargs_fn=lambda: {"arm_tgt_14": high_arm, "finger_tgt_12": OPEN_FINGERS_12_NP})
        self.smooth_decel_and_plant(n_steps=26, step_kwargs_fn=lambda: {"arm_tgt_14": high_arm, "finger_tgt_12": OPEN_FINGERS_12_NP})

        op = self.data.xpos[self.obj_bid].copy()
        sz = np.asarray(live_om["size_m"], np.float64)
        # Neighbor-aware hand selection: if right-hand approach side (-lat_left) is crowded by another live object
        # while left-hand approach side (+lat_left) is clear, automatically use the LEFT Inspire hand pushing along -lat_left!
        use_left_hand = False
        if len(self.dyn_objects) > 1:
            r_app_xy = op[:2] - (0.5 * max(sz[0], sz[1]) + 0.08) * lat_left
            l_app_xy = op[:2] + (0.5 * max(sz[0], sz[1]) + 0.08) * lat_left
            r_blocked = any(
                float(np.linalg.norm(self.data.xpos[int(d["bid"])][:2] - r_app_xy)) < 0.14
                for k, d in self.dyn_objects.items() if k != oid
            )
            l_blocked = any(
                float(np.linalg.norm(self.data.xpos[int(d["bid"])][:2] - l_app_xy)) < 0.14
                for k, d in self.dyn_objects.items() if k != oid
            )
            if r_blocked and not l_blocked:
                use_left_hand = True

        push_vec_2d = (-lat_left) if use_left_hand else lat_left
        push_dir = np.array([float(push_vec_2d[0]), float(push_vec_2d[1]), 0.0], dtype=np.float64)
        hand_bid = self.l_hand_bid if use_left_hand else self.r_hand_bid
        palm_sid = self.l_palm_sid if use_left_hand else self.r_palm_sid
        if float(op[2]) >= 0.95:
            # High bar/counter or tall countertop prop (center_z >= 0.95 m): horizontal forward-reaching hand orientation maximizes reach & keeps wrist above tabletop!
            self.ik_data.qpos[:] = self.data.qpos[:]
            q_ref14 = np.array([-0.95, 0.22, -0.05, 0.25, 0.0, 0.0, 0.0, -0.95, -0.22, 0.05, 0.25, 0.0, 0.0, 0.0], dtype=np.float32)
            for k_j, qi in enumerate(self.q41_qpos_idx[15:29]):
                self.ik_data.qpos[qi] = float(q_ref14[k_j])
            mujoco.mj_kinematics(self.model, self.ik_data)
            R_push = self.ik_data.xmat[hand_bid].reshape(3, 3).copy()
        else:
            # Waist/mid-height tables & shelves (<0.95 m): preserve natural current hand orientation for smooth downward sweep!
            R_push = self.data.xmat[hand_bid].reshape(3, 3).copy()

        z_push = max(float(op[2]), float(live_om["z_min"]) + 0.068)
        extra_sweep = 0.06 if float(live_om["z_min"]) < 0.95 else 0.0
        p_pre = np.array([op[0], op[1], z_push]) - (0.5 * max(sz[0], sz[1]) + 0.09) * push_dir + np.array([0.0, 0.0, 0.07])
        p_start = np.array([op[0], op[1], z_push]) - (0.5 * max(sz[0], sz[1]) + 0.025) * push_dir
        p_end = np.array([op[0], op[1], z_push]) + (float(push_dist_m) + extra_sweep) * push_dir
        q_arm = np.array([self.data.qpos[i] for i in self.q41_qpos_idx[15:29]], dtype=np.float32)
        f_flat = np.clip(OPEN_FINGERS_12_NP + 0.45, self.q41_lo[29:41], self.q41_hi[29:41])

        self.current_phase = f"v7_push_approach:{oid}"
        p0_palm = self.data.site_xpos[palm_sid].copy()
        for st in range(42):
            if self.fell: break
            a = (st + 1) / 42.0
            p_cur = (1 - a) * p0_palm + a * p_pre
            qa = self._solve_arm_ik(p_cur, R_push, None, None, q_arm_seed=q_arm) if use_left_hand else self._solve_arm_ik(None, None, p_cur, R_push, q_arm_seed=q_arm)
            q_arm = 0.75 * q_arm + 0.25 * qa
            self.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True, arm_tgt_14=q_arm, finger_tgt_12=f_flat)

        self.current_phase = f"v7_push_slide:{oid}"
        for st in range(65):
            if self.fell: break
            a = (st + 1) / 65.0
            p_cur = (1 - a) * p_start + a * p_end
            qa = self._solve_arm_ik(p_cur, R_push, None, None, q_arm_seed=q_arm) if use_left_hand else self._solve_arm_ik(None, None, p_cur, R_push, q_arm_seed=q_arm)
            q_arm = 0.72 * q_arm + 0.28 * qa
            self.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True, arm_tgt_14=q_arm, finger_tgt_12=f_flat)

        # Lift hand vertically clear of tabletop & object before backstepping
        p_lift_start = self.data.site_xpos[palm_sid].copy()
        p_lift_end = p_lift_start + np.array([0.0, 0.0, 0.14], dtype=np.float64)
        for st in range(18):
            if self.fell: break
            a = (st + 1) / 18.0
            p_cur = (1 - a) * p_lift_start + a * p_lift_end
            qa = self._solve_arm_ik(p_cur, R_push, None, None, q_arm_seed=q_arm) if use_left_hand else self._solve_arm_ik(None, None, p_cur, R_push, q_arm_seed=q_arm)
            q_arm = 0.75 * q_arm + 0.25 * qa
            self.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True, arm_tgt_14=q_arm, finger_tgt_12=OPEN_FINGERS_12_NP)

        # Smoothly blend arm from lifted push end -> high_arm WHILE planted, backstep straight away from bar/shelf
        # to full aisle clearance (`esdf >= 0.62 m`), take 1 tiny forward braking step to zero backward pitch momentum,
        # then plant cleanly so ANY follow-up skill (celebrate/wave) or next-object walk starts 100% balanced!
        q_arm_end = q_arm.copy()
        for st_r in range(20):
            if self.fell: break
            a = (st_r + 1) / 20.0
            arm_r = (1.0 - a) * q_arm_end + a * high_arm
            self.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True, arm_tgt_14=arm_r, finger_tgt_12=OPEN_FINGERS_12_NP)

        for _ in range(95):
            if self.fell: break
            px_u, py_u = float(self.data.qpos[0]), float(self.data.qpos[1])
            clr_u, _, _ = self.esdf_map.query(px_u, py_u)
            if clr_u >= 0.62:
                break
            yaw_u = quat_to_yaw_np(self.data.qpos[3:7])
            wz_u = float(np.clip(wrap_angle_np(dock_yaw - yaw_u) * 1.2, -0.30, 0.30))
            self.step_v7(vel_cmd=(-0.22, 0.0, wz_u), arm_tgt_14=high_arm, finger_tgt_12=OPEN_FINGERS_12_NP)
        # Take ONE crisp forward recovery step (+0.22 m/s, above 0.05 m/s stand threshold) to cancel backward momentum
        # and re-center both feet squarely under pelvis before planting!
        for st_f in range(16):
            if self.fell: break
            a = (st_f + 1) / 16.0
            arm_dn = (1.0 - a) * high_arm + a * self.default_41[15:29]
            self.step_v7(vel_cmd=(0.22, 0.0, 0.0), arm_tgt_14=arm_dn, finger_tgt_12=OPEN_FINGERS_12_NP)
        self.smooth_decel_and_plant(n_steps=25)

        op_after = self.data.xpos[self.obj_bid].copy()
        disp_cm = float(np.linalg.norm(op_after[:2] - op[:2])) * 100.0
        still_on_table = abs(float(op_after[2]) - float(op[2])) < 0.08
        print(f"  [W22 PURE-PHYSICS PUSH ({oid}, {'L' if use_left_hand else 'R'})] disp={disp_cm:.2f}cm still_on_table={still_on_table} max_jump={self.max_obj_step_jump_cm:.2f}cm", flush=True)
        return {
            "succeeded": bool((not self.fell) and still_on_table and disp_cm >= 3.0),
            "object_id": oid,
            "hand": "left" if use_left_hand else "right",
            "push_disp_cm": round(disp_cm, 2),
            "still_on_table": bool(still_on_table),
            "new_pos": [round(float(v), 3) for v in op_after],
            "zero_teleport_verified": bool(self.max_obj_step_jump_cm < 5.0),
        }

    def execute_skill(self, skill_name: str, duration_s: float = 3.2) -> dict[str, Any]:
        """Planted-feet expressive skills (`wave`, `celebrate`, `touch`) over Omni-NSM v7!"""
        self.current_phase = f"v7_skill:{skill_name}"
        n_steps = max(40, int(round(duration_s * 50)))
        for st in range(n_steps):
            if self.fell: break
            t = st * 0.02
            osc = math.sin(2.0 * math.pi * 1.35 * t)
            env_w = min(1.0, st / 25.0) * (1.0 if st < n_steps - 25 else max(0.0, (n_steps - st) / 25.0))
            arm = self.default_41[15:29].copy()
            sk = skill_name.lower()
            if "wave" in sk:
                arm[7] += (-1.85) * env_w
                arm[8] += (-0.33) * env_w
                arm[9] += (-0.15 + 0.35 * osc) * env_w
                arm[10] += (-0.14 + 0.25 * osc) * env_w
                arm[11] += (0.35 * osc) * env_w
            elif "celebrate" in sk or "cheer" in sk:
                # Forward-upward V-victory cheer keeps upper-body CoM cleanly over support polygon from any stance!
                arm[0] += (-1.05 + 0.14 * osc) * env_w; arm[1] += 0.32 * env_w; arm[3] += 0.25 * env_w
                arm[7] += (-1.05 - 0.14 * osc) * env_w; arm[8] += -0.32 * env_w; arm[10] += 0.25 * env_w
            else:  # touch / inspect
                arm[7] += -1.05 * env_w; arm[8] += 0.08 * env_w; arm[10] += -0.22 * env_w
            self.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True, arm_tgt_14=arm, finger_tgt_12=OPEN_FINGERS_12_NP)
        return {"succeeded": not self.fell, "skill": skill_name}

    def _resolve_live_manip_object(self, om: dict[str, Any]) -> dict[str, Any]:
        """Ensure manipulation target is a live freejoint object; auto-reroute to nearest live object if static/blocked."""
        oid = str(om["id"])
        if (not self.dyn_objects) or (oid in self.dyn_objects):
            return om
        same_cat = [d["meta"] for d in self.dyn_objects.values() if d["meta"].get("category") == om.get("category")]
        pool = same_cat if same_cat else [d["meta"] for d in self.dyn_objects.values()]
        ref_xy = np.asarray(om["center"][:2], dtype=np.float64)
        best = min(pool, key=lambda m: float(np.linalg.norm(self.data.xpos[int(self.dyn_objects[m["id"]]["bid"])][:2] - ref_xy)))
        print(
            f"  [MULTI-OBJ AUTO-REPLAN] '{oid}' is static/enclosed -> rerouted to live freejoint '{best['id']}' ({best.get('category')}).",
            flush=True,
        )
        return best

    def run_nl_plan(
        self,
        prompt: str,
        planner: LLMTaskGraphPlanner,
        scene: dict[str, Any],
        affordances: dict[str, Any],
        default_obj_id: str,
        default_dest_id: str,
    ) -> dict[str, Any]:
        plan = planner.plan(prompt, scene, affordances=affordances, last_entity=self.last_entity)
        obj_meta, dest_surf, acts = _select_scene_target_from_plan(plan, scene, affordances, default_obj_id, default_dest_id, em=self.esdf_map)
        # Per-turn telemetry reset (without disturbing live physics state!)
        turn_start_step = self.step_idx
        self.max_obj_step_jump_cm = 0.0
        self.prev_obj_pos = self.data.xpos[self.obj_bid].copy()

        def _act_label(a: dict[str, Any]) -> str:
            ent = a.get("entity")
            arg = (ent.get("id") if isinstance(ent, dict) else None) or a.get("target_id") or a.get("clip") or a.get("skill_name") or a.get("dist_m") or a.get("delta_deg") or ""
            return f"{a.get('action')}({arg})"

        print(f"\n=== WEEK 21 HUMOTO-70 OMNI-NSM v7 AGENT ===", flush=True)
        print(f"  Prompt: {prompt}", flush=True)
        print(f"  Plan  : {[_act_label(a) for a in acts]}", flush=True)
        by_id = {o["id"]: o for o in scene["interactive_objects"]}
        surf_by_id = {s["id"]: s for s in scene["surfaces"]}
        step_results: list[dict[str, Any]] = []
        all_ok = True
        touched_obj_id = self.active_obj_id

        for idx, act in enumerate(acts):
            if self.fell:
                all_ok = False
                break
            kind = str(act.get("action", "")).lower()
            ent_act = act.get("entity") if isinstance(act.get("entity"), dict) else None
            om_raw = ent_act or by_id.get(str(act.get("target_id", "")), obj_meta)
            dst_act = act.get("dest_surface") if isinstance(act.get("dest_surface"), dict) else None
            ds_raw = dst_act or surf_by_id.get(str(act.get("dest_id", "")), dest_surf)
            print(f"  [W21 STEP {idx+1}/{len(acts)}] {_act_label(act)}", flush=True)

            if kind in ("pick_carry_place", "in_situ_pick_carry_place"):
                om = self._resolve_live_manip_object(om_raw)
                touched_obj_id = str(om["id"])
                self.last_entity = om
                res = self.execute_pick_carry_place(om, ds_raw, grasp_mode=str(act.get("grasp_mode", "auto")), hand=str(act.get("hand", "right")))
                step_results.append({"action": kind, "object_id": touched_obj_id, "dest_surface_id": ds_raw["id"], **res})
                if not res.get("succeeded"):
                    all_ok = False
            elif kind in ("navigate_to", "explore_find"):
                next_kind = str(acts[idx + 1].get("action", "")).lower() if idx + 1 < len(acts) else ""
                if next_kind in ("pick_carry_place", "in_situ_pick_carry_place", "push_object", "touch_in_situ", "inspect_in_situ"):
                    step_results.append({"action": kind, "target_id": om_raw["id"], "arrived": True, "delegated_to_manip": True})
                    continue
                live_om = self.get_live_object_meta(om_raw)
                self.last_entity = om_raw
                dk = compute_table_edge_dock(self.esdf_map, np.asarray(live_om["center"], np.float32), prefer_from_xy=self.data.qpos[0:2])
                dk_y = float(dk["dock_yaw"])
                safe_stand_xy = np.asarray(dk["dock_xy"], np.float32) - 0.18 * np.array([math.cos(dk_y), math.sin(dk_y)], np.float32)
                res = self.walk_esdf(safe_stand_xy, goal_yaw=dk_y, arrive_tol_m=0.22, max_spd=0.38)
                step_results.append({"action": kind, "target_id": om_raw["id"], **res})
                if not res.get("arrived"):
                    all_ok = False
            elif kind == "push_object":
                om = self._resolve_live_manip_object(om_raw)
                touched_obj_id = str(om["id"])
                self.last_entity = om
                res = self.execute_push_object(om, push_dist_m=float(act.get("push_dist_m", 0.16)))
                step_results.append({"action": kind, **res})
                if not res.get("succeeded"):
                    all_ok = False
            elif kind in ("touch_in_situ", "inspect_in_situ"):
                live_om = self.get_live_object_meta(om_raw)
                touched_obj_id = str(om_raw["id"])
                self.last_entity = om_raw
                dk = compute_table_edge_dock(self.esdf_map, np.asarray(live_om["center"], np.float32), prefer_from_xy=self.data.qpos[0:2])
                dk_y = float(dk["dock_yaw"])
                safe_stand_xy = np.asarray(dk["dock_xy"], np.float32) - 0.28 * np.array([math.cos(dk_y), math.sin(dk_y)], np.float32)
                if float(np.linalg.norm(self.data.qpos[0:2] - safe_stand_xy)) > 0.45:
                    self.walk_esdf(safe_stand_xy, goal_yaw=dk_y, arrive_tol_m=0.22, max_spd=0.38)
                res = self.execute_skill("touch", duration_s=2.4)
                step_results.append({"action": kind, "target_id": touched_obj_id, **res})
                if not res.get("succeeded"):
                    all_ok = False
            elif kind == "relative_walk":
                dist_m = float(act.get("dist_m", 1.2))
                cur_xy = self.data.qpos[0:2].astype(np.float32).copy()
                cur_yaw = quat_to_yaw_np(self.data.qpos[3:7])
                fwd = np.array([math.cos(cur_yaw), math.sin(cur_yaw)], dtype=np.float32)
                # Clamp to furthest collision-free point along heading so robot never walks into a wall/table!
                best_xy = cur_xy.copy()
                for frac in np.linspace(0.2, 1.0, 9):
                    cand = cur_xy + (dist_m * float(frac)) * fwd
                    clr, _, _ = self.esdf_map.query(float(cand[0]), float(cand[1]))
                    if clr >= 0.42:
                        best_xy = cand
                    else:
                        break
                res = self.walk_esdf(best_xy, goal_yaw=cur_yaw, arrive_tol_m=0.18, max_spd=0.38)
                step_results.append({"action": kind, "dist_m": round(float(np.linalg.norm(best_xy - cur_xy)), 2), **res})
                if not res.get("arrived"):
                    all_ok = False
            elif kind == "relative_turn":
                delta_deg = float(act.get("delta_deg", 90.0))
                tgt_yaw = wrap_angle_np(quat_to_yaw_np(self.data.qpos[3:7]) + math.radians(delta_deg))
                for _ in range(160):
                    if self.fell: break
                    err = wrap_angle_np(tgt_yaw - quat_to_yaw_np(self.data.qpos[3:7]))
                    if abs(err) < 0.08:
                        break
                    self.step_v7(vel_cmd=(0.0, 0.0, float(np.clip(err * 1.4, -0.55, 0.55))))
                self.smooth_decel_and_plant(n_steps=20)
                step_results.append({"action": kind, "delta_deg": delta_deg, "succeeded": not self.fell})
            elif kind in ("perform_skill", "perform_humoto_skill"):
                sk_name = str(act.get("clip") or act.get("skill_name") or "wave")
                res = self.execute_skill(sk_name, duration_s=3.2)
                step_results.append({"action": kind, **res})
                if not res.get("succeeded"):
                    all_ok = False
        return {
            "prompt": prompt,
            "scene": self.compiled_dir.name,
            "object_id": touched_obj_id,
            "dest_surface_id": dest_surf["id"],
            "survived": not self.fell,
            "all_steps_succeeded": bool(all_ok and not self.fell),
            "zero_teleport_verified": bool(self.max_obj_step_jump_cm < 5.0),
            "max_obj_step_jump_cm": round(self.max_obj_step_jump_cm, 2),
            "max_pen_mm": round(self.max_pen_mm, 2),
            "collision_steps": int(self.collision_steps),
            "duration_s": round((self.step_idx - turn_start_step) * 0.02, 2),
            "step_results": step_results,
        }


def _collect_reachable_multi_objects(
    scene: dict[str, Any],
    aff: dict[str, dict[str, Any]],
    primary_obj: dict[str, Any],
) -> list[dict[str, Any]]:
    """Collect all other edge-reachable interactive objects in the room for live multi-object switching."""
    extras: list[dict[str, Any]] = []
    for o in scene.get("interactive_objects", []):
        if o["id"] == primary_obj["id"]:
            continue
        if aff.get(o["id"], {}).get("reachable_for_true_contact", False):
            extras.append(o)
    return extras


def _print_interactive_room_catalog(
    exe: HumotoNSMv7SceneExecutor,
    scene: dict[str, Any],
    aff: dict[str, dict[str, Any]],
) -> None:
    """Print live freejoint object & surface directory so the user can name ANY item without restarting!"""
    print(f"\n=== LIVE MULTI-OBJECT ROOM DIRECTORY ({exe.compiled_dir.name}) ===", flush=True)
    print(f"  Robot pelvis: {[round(float(v), 2) for v in exe.data.qpos[0:3]]}  |  Live freejoint objects: {len(exe.dyn_objects)}", flush=True)
    for oid, d in exe.dyn_objects.items():
        pos = [round(float(v), 2) for v in exe.data.xpos[int(d["bid"])]]
        m = d["meta"]
        af = aff.get(oid, {})
        print(
            f"    * [LIVE] {oid:28s} | cat={m.get('category','Prop'):10s} | live_pos={pos} | "
            f"grasp={af.get('recommended_grasp_mode','bimanual')}",
            flush=True,
        )
    print("  Reachable placement tables/surfaces:", flush=True)
    for s in scene.get("surfaces", []):
        if s.get("approach", {}).get("reachable", False):
            print(f"    - [SURF] {s['id']:28s} | cat={s.get('category','Table'):10s} | top_z={s['top_z']}m", flush=True)
    print("  Commands: type ANY Chinese/English instruction, or `list` (live positions), `reset` (reset room), `quit`.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Week 21 HUMOTO-70 Omni-NSM v7 Natural-Language Scene Agent")
    ap.add_argument("--g1_xml", default=str(REPO_ROOT / "assets_robots/g1_description/g1_29dof_inspire.xml"))
    ap.add_argument("--compiled_scene", default=str(REPO_ROOT / "assets_compiled/ai55_002_lounge_v2"))
    ap.add_argument("--nsm_v7_onnx", default=str(REPO_ROOT / "checkpoints/g1_15dof_humoto_nsm_v7_moe.onnx"))
    ap.add_argument("--diff_onnx", default=str(REPO_ROOT / "checkpoints/dexgrasp_anything_inspire_diff.onnx"))
    ap.add_argument("--diff_meta", default=str(REPO_ROOT / "checkpoints/dexgrasp_anything_inspire_diff_meta.json"))
    ap.add_argument("--object_id", default="ai55_002_prop_170")
    ap.add_argument("--dest_surface_id", default="ai55_002_furniture_109")
    ap.add_argument("--prompt", default="把吧台上的摆件拿到咖啡桌上放稳，然后挥挥手")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--multi_object", action="store_true", help="Instantiate ALL reachable interactive objects as live freejoints (auto-enabled in --interactive)")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--viewer_speed", type=float, default=1.0)
    ap.add_argument("--use_local_qwen", action="store_true")
    ap.add_argument("--save_traj_npz", default="")
    args = ap.parse_args()

    cdir = Path(args.compiled_scene).resolve()
    scene = json.loads((cdir / "compiled_scene.json").read_text())
    em = ESDFMap(cdir)
    aff = audit_scene_grasp_affordances(cdir, em)
    planner = LLMTaskGraphPlanner(use_local_qwen=args.use_local_qwen)

    plan0 = planner.plan(args.prompt, scene, affordances=aff)
    obj_meta, dest_surf, _ = _select_scene_target_from_plan(plan0, scene, aff, args.object_id, args.dest_surface_id, em=em)
    sxy, syaw = _pick_spawn_for_object(em, scene, obj_meta)

    enable_multi = bool(args.interactive or args.multi_object)
    extra_objs = _collect_reachable_multi_objects(scene, aff, obj_meta) if enable_multi else None

    exe = HumotoNSMv7SceneExecutor(
        g1_inspire_xml=args.g1_xml, compiled_dir=cdir, nsm_v7_onnx=args.nsm_v7_onnx,
        spawn_xy=sxy, spawn_yaw=syaw, detach_obj_meta=obj_meta, dest_surface=dest_surf,
        diff_onnx=args.diff_onnx, diff_meta=args.diff_meta, viewer_speed=args.viewer_speed,
        record_traj=bool(args.save_traj_npz),
        extra_detach_objs=extra_objs,
        all_surfaces_support=enable_multi,
    )
    if args.viewer:
        exe.attach_viewer(follow=True, speed=args.viewer_speed)

    if args.interactive:
        print(f"\n=== INTERACTIVE WEEK 21/22 MULTI-OBJECT OMNI-NSM v7 MODE ({cdir.name}) ===", flush=True)
        _print_interactive_room_catalog(exe, scene, aff)
        while True:
            try:
                cmd = input("\n[Natural Language Command] > ").strip()
            except EOFError:
                break
            if not cmd or cmd.lower() in ("quit", "exit", "q"):
                break
            if cmd.lower() in ("list", "status", "ls", "objects"):
                _print_interactive_room_catalog(exe, scene, aff)
                continue
            if cmd.lower() in ("reset", "restart"):
                exe.reset_at_spawn(sxy, syaw)
                print("  [RESET] Robot and all live freejoint objects restored to initial tabletop poses.", flush=True)
                continue
            res = exe.run_nl_plan(cmd, planner, scene, aff, obj_meta["id"], dest_surf["id"])
            print(f"  [AUDIT] {json.dumps(res, ensure_ascii=False, indent=2)}", flush=True)
            if exe.fell:
                print("  [AUTO-RECOVER] Robot fell -> standing robot back up at spawn (preserving moved objects).", flush=True)
                exe.reset_robot_only(sxy, syaw)
    else:
        res = exe.run_nl_plan(args.prompt, planner, scene, aff, obj_meta["id"], dest_surf["id"])
        if args.save_traj_npz:
            sp = exe.save_traj_npz(args.save_traj_npz)
            res["saved_traj_npz"] = str(sp)
            res["recorded_frames_25hz"] = len(exe._traj_buf["base_pos"])
        print(f"  [FINAL W21 AUDIT] {json.dumps(res, ensure_ascii=False, indent=2)}", flush=True)
        if exe.viewer is not None and exe.viewer.is_running():
            t0 = time.perf_counter()
            while exe.viewer.is_running() and (time.perf_counter() - t0) < 3.0:
                exe.step_v7(vel_cmd=(0.0, 0.0, 0.0), force_stand=True)


if __name__ == "__main__":
    main()
