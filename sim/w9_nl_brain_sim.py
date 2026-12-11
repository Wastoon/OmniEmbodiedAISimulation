"""Week 9: Natural-Language Interactive Brain (Vision-Free, Powered by Single Unified Omni-NSM v5).

Features:
  - 3-Zone Multi-Color Real-Physics Room (ZERO fake welds):
      * Zone A (Source Table, Red/Orange Box `box_red`)
      * Zone B (Left Green Target Platform, +54 deg)
      * Zone C (Right Blue Target Platform, -54 deg)
  - Language-to-Skill Behavior-Tree Executor (`sim/w9_nl_brain_planner.py`) running 100% on ONE
    single unified Week 8 v5 `Omni-NSM` ONNX (`checkpoints/g1_23dof_omni_nsm_v5_mjwarp.onnx`):
      * Fast-run-to-walk gait deceleration (`Navigate(run) -> Walk -> Idle -> Pick`)
      * 2D A* obstacle-avoidance path planning around all 3 tables
      * Seamless multi-step HOI + Expressive/Video Skills (`kimodo_wave`, `kimodo_squat`,
        `kimodo_boxing`, `hybrik_taiji`, `hybrik_dance`, `ai4anim_bigsteps`, `kimodo_jog`...)
      * Live mid-execution command interruption & online replanning!
  - Acceptance Benchmark (`--benchmark`):
      12 diverse multi-step Chinese/English NL instructions (including unseen paraphrases,
      video-clip motions, fast-run deceleration, AND 2 live mid-execution interruptions),
      targeting >= 85% end-to-end completion!
  - Interactive macOS `mjpython` viewer (`--viewer`): live terminal NL chat + 3D window!
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "sim"))

from g1_23dof_hoi_nsm_v4_sim import quat_to_yaw_np, wrap_angle_np, yaw_rotate_inv_np, yaw_to_quat_np  # noqa: E402
from g1_23dof_mjwarp_hoi_env import (  # noqa: E402
    BOX_HALF_X,
    BOX_HALF_Y,
    BOX_HALF_Z,
    BOX_REST_Z,
    BOX_TABLE_FRONT_INSET,
    STANDOFF_DIST,
    TABLE_HALF_X,
    TABLE_HALF_Y,
    TABLE_TOP_Z,
    prepare_g1_23dof_clean_xml,
)
from g1_23dof_omni_nsm_v5_sim import OmniNSMController  # noqa: E402
from g1_23dof_utils import G1_23DOF_EFFORT_LIMITS, G1_23DOF_JOINT_NAMES, G1_23DOF_KDS, G1_23DOF_KPS  # noqa: E402
from llm_task_planner import LLMTaskGraphPlanner, TaskGraph  # noqa: E402
from w9_nl_brain_planner import (  # noqa: E402
    BTNode,
    SceneZone,
    parse_nl_to_behavior_tree,
    plan_2d_astar_path,
)


def build_g1_w9_3zone_mjcf_model(mjcf_path: str | Path, visual_studio: bool = True) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Build 3-Zone Real-Physics Room MJCF sharing 100% bit-for-bit identical physics with Week 8 HOI."""
    clean_xml = prepare_g1_23dof_clean_xml(mjcf_path)
    spec = mujoco.MjSpec.from_file(str(clean_xml))
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if visual_studio:
        spec.visual.global_.offwidth = 1280
        spec.visual.global_.offheight = 720
        tex = spec.add_texture()
        tex.name = "grid_tex"; tex.type = mujoco.mjtTexture.mjTEXTURE_2D
        tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
        tex.rgb1 = [0.28, 0.34, 0.44]; tex.rgb2 = [0.38, 0.45, 0.56]; tex.width = 512; tex.height = 512
        mat = spec.add_material(); mat.name = "grid_mat"
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid_tex"; mat.texrepeat = [32.0, 32.0]; mat.reflectance = 0.10
        kl = spec.worldbody.add_light(); kl.name = "studio_key"; kl.pos = [3.0, -3.0, 5.0]; kl.dir = [-0.4, 0.4, -1.0]; kl.diffuse = [0.95, 0.95, 0.95]; kl.specular = [0.30, 0.30, 0.30]
        fl = spec.worldbody.add_light(); fl.name = "studio_fill"; fl.pos = [-2.5, 2.5, 4.0]; fl.dir = [0.4, -0.4, -1.0]; fl.diffuse = [0.45, 0.48, 0.55]

    floor = spec.worldbody.add_geom()
    floor.name = "floor"; floor.type = mujoco.mjtGeom.mjGEOM_PLANE; floor.size = [40.0, 40.0, 0.1]
    floor.contype = 1; floor.conaffinity = 10; floor.friction = [1.0, 0.005, 0.0001]
    if visual_studio:
        floor.material = "grid_mat"
    else:
        floor.rgba = [0.22, 0.26, 0.32, 1.0]

    for bname, y_in in [("left_wrist_roll_rubber_hand", -1.0), ("right_wrist_roll_rubber_hand", +1.0)]:
        body = spec.body(bname)
        for nm, pos, sz, fric, rgba in [
            ("palm_pad", [0.135, y_in * 0.015, 0.0], [0.064, 0.018, 0.052], [2.2, 0.04, 0.004], [0.14, 0.17, 0.22, 1.0]),
            ("tip_lip", [0.205, y_in * 0.030, 0.0], [0.010, 0.022, 0.048], [2.0, 0.04, 0.004], [0.12, 0.14, 0.18, 1.0]),
            ("bottom_ledge", [0.135, y_in * 0.036, -0.052], [0.064, 0.026, 0.010], [2.4, 0.05, 0.005], [0.14, 0.17, 0.22, 1.0]),
        ]:
            g = body.add_geom(); g.name = f"{bname}_{nm}"; g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.pos = pos; g.size = sz; g.contype = 4; g.conaffinity = 8; g.friction = fric; g.solref = [0.010, 1.0]; g.rgba = rgba; g.density = 0.0

    def _add_table(name: str, pos: list[float], top_rgba: list[float], mat_rgba: list[float]) -> None:
        tb = spec.worldbody.add_body(); tb.name = name; tb.mocap = True; tb.pos = pos
        top = tb.add_geom(); top.name = f"{name}_top"; top.type = mujoco.mjtGeom.mjGEOM_BOX
        top.pos = [0.0, 0.0, TABLE_TOP_Z - 0.02]; top.size = [TABLE_HALF_X, TABLE_HALF_Y, 0.02]
        top.contype = 16; top.conaffinity = 10; top.friction = [0.9, 0.005, 0.0001]; top.rgba = top_rgba
        ped = tb.add_geom(); ped.name = f"{name}_pedestal"; ped.type = mujoco.mjtGeom.mjGEOM_BOX
        ped.pos = [0.0, 0.0, (TABLE_TOP_Z - 0.04) * 0.5]; ped.size = [TABLE_HALF_X - 0.04, TABLE_HALF_Y - 0.04, (TABLE_TOP_Z - 0.04) * 0.5]
        ped.contype = 16; ped.conaffinity = 2; ped.rgba = [0.20, 0.23, 0.28, 1.0]
        zm = tb.add_geom(); zm.name = f"{name}_zone_mat"; zm.type = mujoco.mjtGeom.mjGEOM_BOX
        zm.pos = [-(TABLE_HALF_X - BOX_TABLE_FRONT_INSET), 0.0, TABLE_TOP_Z + 0.0015]; zm.size = [0.125, 0.145, 0.0015]
        zm.contype = 0; zm.conaffinity = 0; zm.rgba = mat_rgba

    _add_table("table_a", [1.70, 0.0, 0.0], [0.36, 0.45, 0.58, 1.0], [0.88, 0.25, 0.18, 0.95])
    _add_table("table_b", [2.55, 1.85, 0.0], [0.22, 0.62, 0.36, 1.0], [0.06, 0.78, 0.48, 0.95])
    _add_table("table_c", [2.55, -1.85, 0.0], [0.18, 0.44, 0.85, 1.0], [0.14, 0.56, 0.96, 0.95])

    box = spec.worldbody.add_body(); box.name = "carry_box"
    box.pos = [1.70 - (TABLE_HALF_X - BOX_TABLE_FRONT_INSET), 0.0, BOX_REST_Z + 0.002]
    bj = box.add_freejoint(); bj.name = "carry_box_free"
    bg = box.add_geom(); bg.name = "carry_box_geom"; bg.type = mujoco.mjtGeom.mjGEOM_BOX
    bg.size = [BOX_HALF_X, BOX_HALF_Y, BOX_HALF_Z]; bg.mass = 0.65
    bg.contype = 8; bg.conaffinity = 21; bg.friction = [1.8, 0.03, 0.003]; bg.solref = [0.010, 1.0]; bg.rgba = [0.92, 0.22, 0.14, 1.0]

    kp_map = dict(zip(G1_23DOF_JOINT_NAMES, G1_23DOF_KPS))
    kd_map = dict(zip(G1_23DOF_JOINT_NAMES, G1_23DOF_KDS))
    eff_map = dict(zip(G1_23DOF_JOINT_NAMES, G1_23DOF_EFFORT_LIMITS))
    for act in spec.actuators:
        jname = act.target
        if jname in kp_map:
            kp, kd, eff = float(kp_map[jname]), float(kd_map[jname]), float(eff_map[jname])
            act.dyntype = mujoco.mjtDyn.mjDYN_NONE; act.gaintype = mujoco.mjtGain.mjGAIN_FIXED; act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0] = kp; act.biasprm[0] = 0.0; act.biasprm[1] = -kp; act.biasprm[2] = -kd
            act.forcelimited = True; act.forcerange = [-eff, eff]
    model = spec.compile()
    model.dof_damping[:6] = 0.0; model.dof_armature[:6] = 0.0; model.dof_frictionloss[:6] = 0.0
    model.dof_damping[29:35] = 0.0; model.dof_armature[29:35] = 0.0; model.dof_frictionloss[29:35] = 0.0
    return model, mujoco.MjData(model)


class Week9NLBrainExecutor:
    """Executes multi-step Behavior-Tree plans on ONE unified Omni-NSM v5 ONNX with live replanning."""

    def __init__(
        self,
        model: mujoco.MjModel,
        ctrl: OmniNSMController,
        llm_planner: LLMTaskGraphPlanner | None = None,
    ) -> None:
        self.model = model
        self.ctrl = ctrl
        self.llm_planner = llm_planner
        self.last_task_graph: TaskGraph | None = None
        self.table_c_mocap = int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table_c")])
        self.zones: dict[str, SceneZone] = {}
        self.box_zone = "A"
        self.plan: list[BTNode] = []
        self.node_idx = 0
        self.node_steps = 0
        self.active_waypoints: list[np.ndarray] = []
        self.wp_idx = 0
        self.active_instruction = ""
        self.completed_nodes: list[str] = []
        self.plan_done = False
        self.replan_count = 0
        self._bridge_steps = 0
        self._settle_steps = 0
        self._align_pre_a = False
        self._clear_table_steps = 0
        self._clear_target_xy = np.zeros(2, dtype=np.float32)

    def setup_room(self, data: mujoco.MjData, start_dist_a: float = 1.25, start_lat: float = 0.0) -> None:
        self.ctrl.reset_state()
        self._bridge_steps = 0
        self._settle_steps = 0
        self._align_pre_a = False
        self._clear_table_steps = 0
        ta_yaw = 0.0
        ta_pos = np.array([1.70, 0.0, 0.0], dtype=np.float64)
        fwd_a = np.array([1.0, 0.0])
        box_a_xy = ta_pos[:2] - fwd_a * (TABLE_HALF_X - BOX_TABLE_FRONT_INSET)
        stand_a_xy = box_a_xy - fwd_a * STANDOFF_DIST

        # Zone B: Left Green Platform (+54.4 deg, 1.85 m)
        tb_yaw = 0.95
        fwd_b = np.array([math.cos(tb_yaw), math.sin(tb_yaw)])
        stand_b_xy = stand_a_xy + fwd_b * 1.85
        goal_b_xy = stand_b_xy + fwd_b * STANDOFF_DIST
        tb_pos = np.array([goal_b_xy[0] + fwd_b[0] * (TABLE_HALF_X - BOX_TABLE_FRONT_INSET), goal_b_xy[1] + fwd_b[1] * (TABLE_HALF_X - BOX_TABLE_FRONT_INSET), 0.0])

        # Zone C: Right Blue Platform (-54.4 deg, 1.85 m)
        tc_yaw = -0.95
        fwd_c = np.array([math.cos(tc_yaw), math.sin(tc_yaw)])
        stand_c_xy = stand_a_xy + fwd_c * 1.85
        goal_c_xy = stand_c_xy + fwd_c * STANDOFF_DIST
        tc_pos = np.array([goal_c_xy[0] + fwd_c[0] * (TABLE_HALF_X - BOX_TABLE_FRONT_INSET), goal_c_xy[1] + fwd_c[1] * (TABLE_HALF_X - BOX_TABLE_FRONT_INSET), 0.0])

        self.zones = {
            "A": SceneZone("A", ("a", "red", "红"), ta_pos[:2].astype(np.float32), ta_yaw, color_name="Zone A (Source)"),
            "B": SceneZone("B", ("b", "green", "绿", "左"), tb_pos[:2].astype(np.float32), tb_yaw, color_name="Zone B (Left Green)"),
            "C": SceneZone("C", ("c", "blue", "蓝", "右"), tc_pos[:2].astype(np.float32), tc_yaw, color_name="Zone C (Right Blue)"),
        }
        self.box_zone = "A"
        self.ctrl.configure_tables(ta_pos, ta_yaw, tb_pos, tb_yaw)
        self.ctrl.extra_tables = [(tc_pos.astype(np.float32), tc_yaw)]

        data.mocap_pos[self.ctrl.table_a_mocap] = ta_pos; data.mocap_quat[self.ctrl.table_a_mocap] = yaw_to_quat_np(ta_yaw)
        data.mocap_pos[self.ctrl.table_b_mocap] = tb_pos; data.mocap_quat[self.ctrl.table_b_mocap] = yaw_to_quat_np(tb_yaw)
        data.mocap_pos[self.table_c_mocap] = tc_pos; data.mocap_quat[self.table_c_mocap] = yaw_to_quat_np(tc_yaw)

        data.qpos[:] = 0.0
        data.qpos[0:2] = stand_a_xy - fwd_a * start_dist_a + np.array([0.0, start_lat])
        data.qpos[2] = 0.785
        data.qpos[3:7] = yaw_to_quat_np(0.0)
        data.qpos[7:30] = self.ctrl.player.sample_blended(0)["q"]
        data.qpos[30:32] = box_a_xy; data.qpos[32] = BOX_REST_Z + 0.002
        data.qpos[33:37] = yaw_to_quat_np(ta_yaw)
        data.qvel[:] = 0.0
        data.ctrl[:] = data.qpos[7:30]
        data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, data)

        # CRITICAL STABILITY FIX: Always hold open-space idle in Universal Mode 5 `ai4anim_idle`
        # (NEVER out-of-distribution HOI Mode 0, which assumes close proximity to Table B!).
        self.ctrl.set_mimic_clip("ai4anim_idle", smooth=False)
        self.plan = []; self.node_idx = 0; self.node_steps = 0
        self.completed_nodes = []; self.plan_done = False; self.replan_count = 0

    def _build_scene_graph(self, data: mujoco.MjData) -> dict[str, Any]:
        carrying = (self.ctrl.stage == 2) and (float(data.qpos[32]) > BOX_REST_Z + 0.06)
        return {
            "room": "Week 9 3-Zone Real-Physics Manipulation Room",
            "robot_pos_xy": [round(float(data.qpos[0]), 2), round(float(data.qpos[1]), 2)],
            "robot_carrying": "red_box" if carrying else None,
            "objects": [
                {
                    "id": "red_box",
                    "surface": self.box_zone,
                    "query": "red box",
                    "aliases": ["红箱", "红色箱子", "箱子", "盒子", "box", "red box", "crate", "parcel"],
                }
            ],
            "surfaces": [
                {"id": "A", "query": "source table A", "aliases": ["A", "A区", "源桌", "起点", "zone a", "table a"]},
                {"id": "B", "query": "left green platform", "aliases": ["B", "B区", "绿", "绿色平台", "左侧", "左", "green", "left", "zone b"]},
                {"id": "C", "query": "right blue platform", "aliases": ["C", "C区", "蓝", "蓝色平台", "右侧", "右", "blue", "right", "zone c"]},
            ],
        }

    def _task_graph_to_bt(self, tg: TaskGraph) -> list[BTNode]:
        bt: list[BTNode] = []
        for sn in tg.nodes:
            if sn.skill_type == "navigate":
                tz = sn.goal_surface if sn.goal_surface in self.zones else self.box_zone
                bt.append(BTNode("navigate", {"target_zone": tz, "gait": sn.gait or "walk", "settle_after_s": sn.settle_after_s}, sn.label))
            elif sn.skill_type == "pick_carry_place":
                sz = sn.src_surface if sn.src_surface in self.zones else self.box_zone
                dz = sn.goal_surface if sn.goal_surface in self.zones else ("B" if sz != "B" else "C")
                bt.append(BTNode("carry_place", {"src_zone": sz, "dst_zone": dz, "settle_after_s": sn.settle_after_s}, sn.label))
            elif sn.skill_type == "perform_skill":
                bt.append(BTNode("perform_skill", {"clip": sn.clip or "kimodo_wave", "duration_s": sn.duration_s, "settle_after_s": sn.settle_after_s}, sn.label))
            else:
                bt.append(BTNode("perform_skill", {"clip": "ai4anim_idle", "duration_s": sn.duration_s, "settle_after_s": 0.4}, sn.label))
        return bt

    def _obstacles(self) -> list[tuple[np.ndarray, float, float, float]]:
        return [(z.pos_xy, z.yaw, z.half_x, z.half_y) for z in self.zones.values()]

    def set_instruction(self, text: str, data: mujoco.MjData, interrupt: bool = False) -> list[BTNode]:
        """Compile natural language via Real LLM Task-Graph Planner (or fallback) with LIVE interruption!"""
        if self.llm_planner is not None and self.llm_planner.active_backend != "rule_fallback":
            tg = self.llm_planner.plan(text, self._build_scene_graph(data))
            self.last_task_graph = tg
            new_plan = self._task_graph_to_bt(tg)
        else:
            new_plan = parse_nl_to_behavior_tree(text, self.zones, default_src=self.box_zone, default_dst="B" if self.box_zone != "B" else "C")
            self.last_task_graph = None
        self.active_instruction = text
        if interrupt:
            self.replan_count += 1
            # If currently carrying the box in Stage 2 and user redirects destination, smoothly retarget Table B -> new dst!
            if (
                self.node_idx < len(self.plan)
                and self.plan[self.node_idx].kind == "carry_place"
                and self.ctrl.stage == 2
                and any(n.kind == "carry_place" for n in new_plan)
            ):
                cp_node = next(n for n in new_plan if n.kind == "carry_place")
                dst_z = cp_node.params["dst_zone"]
                src_z = self.plan[self.node_idx].params["src_zone"]
                self._configure_hoi_pair(src_z, dst_z)
                self.ctrl.s2_passed_pre = False
                # Keep executing from current Stage 2 carry, then run any post-place skills in new_plan!
                tail = [n for n in new_plan if n is not cp_node and n.kind != "navigate"]
                self.plan = [BTNode("carry_place", {"src_zone": src_z, "dst_zone": dst_z}, f"中途重规划搬运 → {dst_z}")] + tail
                self.node_idx = 0
                self.plan_done = False
                return self.plan
        self.plan = new_plan
        self.node_idx = 0
        self.node_steps = 0
        self.plan_done = False
        if self.plan:
            self._enter_node(self.plan[0], data)
        return self.plan

    def _configure_hoi_pair(self, src_id: str, dst_id: str) -> None:
        zs, zd = self.zones[src_id], self.zones[dst_id]
        ta = np.array([zs.pos_xy[0], zs.pos_xy[1], 0.0], dtype=np.float32)
        tb = np.array([zd.pos_xy[0], zd.pos_xy[1], 0.0], dtype=np.float32)
        self.ctrl.configure_tables(ta, zs.yaw, tb, zd.yaw)
        # Right-hand turns (dst_y < src_y, e.g. Zone C) have a slightly wider pivot arc around Table A's
        # front corner than left-hand turns (Zone B); pull clear_a_xy slightly further back on right turns.
        fwd_a = np.array([math.cos(zs.yaw), math.sin(zs.yaw)], dtype=np.float32)
        left_a = np.array([-math.sin(zs.yaw), math.cos(zs.yaw)], dtype=np.float32)
        sgn_b = 1.0 if (self.ctrl.stand_b_xy[1] - ta[1]) >= 0.0 else -1.0
        if sgn_b < 0.0:
            self.ctrl.stand_a_xy = self.ctrl.stand_a_xy - fwd_a * 0.015
            self.ctrl.clear_a_xy = self.ctrl.stand_a_xy - fwd_a * 0.18 + left_a * (sgn_b * (TABLE_HALF_Y + 0.38))
        self.ctrl.extra_tables = []

    def _enter_node(self, node: BTNode, data: mujoco.MjData) -> None:
        self.node_steps = 0
        self._bridge_steps = 0
        self._align_pre_a = False
        self._clear_table_steps = 0
        pelvis_xy = data.qpos[0:2].astype(np.float32)
        yaw = quat_to_yaw_np(data.qpos[3:7])
        box_z = float(data.qpos[32])

        if node.kind == "navigate":
            tz = self.zones[node.params["target_zone"]]
            self.active_waypoints = plan_2d_astar_path(pelvis_xy, tz.stand_xy, self._obstacles())
            self.wp_idx = 0
            dist = float(np.linalg.norm(tz.stand_xy - pelvis_xy))
            if node.params.get("gait") == "run" and dist > 1.30:
                self.ctrl.set_mimic_clip("ai4anim_run", smooth=True)
            else:
                self.ctrl.mode = 1
        elif node.kind == "carry_place":
            src_z = node.params["src_zone"]
            dst_z = node.params["dst_zone"]
            already_carrying = (self.ctrl.stage == 2) and (box_z > BOX_REST_Z + 0.06)
            self._configure_hoi_pair(src_z, dst_z)
            if already_carrying:
                self.ctrl.stage = 2
                self.ctrl.mode = 3
                self.ctrl.s2_passed_pre = False
                self.ctrl.succeeded = False
                if pelvis_xy[1] * self.zones[dst_z].pos_xy[1] < 0.0:
                    self.ctrl.s2_cleared_a = False
            else:
                # Universal Mode 5 -> Mode 1 Motion Blending:
                #   - Bridge forward-moving clips (run/jog/bigsteps/walk) through ai4anim_walk (28 steps) + Phase Match!
                #   - Bridge in-place/expressive clips (wave/squat/taiji/dance/boxing) through ai4anim_idle (25 steps) + Phase Match!
                if self.ctrl.mode == 5:
                    cur_clip = self.ctrl.player.names[self.ctrl.player.clip_id]
                    if cur_clip == "ai4anim_idle":
                        # Already settled in universal equilibrium -> directly phase-match into smooth EMA Mode 1!
                        self.ctrl.sync_gait_phase_to_pose(data, speed=0.35)
                        self.ctrl.mode = 1
                        self._bridge_steps = 0
                    elif any(k in cur_clip for k in ("run", "jog", "bigsteps", "walk")):
                        self.ctrl.set_mimic_clip("ai4anim_walk", smooth=True)
                        self._bridge_steps = 25
                    elif "mirror" in cur_clip:
                        self.ctrl.set_mimic_clip("ai4anim_idle", smooth=True)
                        self._bridge_steps = 26
                    else:
                        self.ctrl.set_mimic_clip("ai4anim_idle", smooth=True)
                        self._bridge_steps = 25
                else:
                    self.ctrl.mode = 1
                self.ctrl.stage = 0
                self.ctrl.stage_steps = 0
                self.ctrl.succeeded = False
                self.ctrl.s2_cleared_a = False
                self.ctrl.s2_passed_pre = False
                self.ctrl.s3_released = False
                self.ctrl.s3_rel_steps = 0
                self.ctrl.lift_hold_steps = 0
                self.ctrl.place_hold_steps = 0
                dyaw_src = abs(wrap_angle_np(self.zones[src_z].yaw - yaw))
                lat_src = abs(float(pelvis_xy[1] - self.zones[src_z].pos_xy[1]))
                if dyaw_src > 0.45 or lat_src > 0.32:
                    self._align_pre_a = True
            self.active_waypoints = plan_2d_astar_path(pelvis_xy, self.zones[src_z].stand_xy, self._obstacles())
            self.wp_idx = 0
        elif node.kind == "perform_skill":
            clip = node.params["clip"]
            # Cap wide-arm skills right in front of a placed destination table so arms never sweep the placed box.
            if self.box_zone != "A":
                if clip == "kimodo_boxing":
                    node.params["duration_s"] = min(float(node.params.get("duration_s", 3.6)), 2.2)
                elif clip == "hybrik_taiji":
                    node.params["duration_s"] = min(float(node.params.get("duration_s", 4.4)), 2.6)
                elif clip == "hybrik_dance":
                    node.params["duration_s"] = min(float(node.params.get("duration_s", 4.4)), 1.6)
            self.ctrl.set_mimic_clip(clip, smooth=True)
        else:
            self.ctrl.mode = 0

    def _ensure_safe_idle(self) -> None:
        """Hold universal Mode 5 `ai4anim_idle` equilibrium (never out-of-distribution HOI Mode 0!)."""
        cur_clip = self.ctrl.player.names[self.ctrl.player.clip_id]
        if self.ctrl.mode != 5 or cur_clip != "ai4anim_idle":
            self.ctrl.set_mimic_clip("ai4anim_idle", smooth=True)

    def step(self, data: mujoco.MjData) -> dict[str, Any]:
        if self.plan_done or self.node_idx >= len(self.plan):
            self._ensure_safe_idle()
            info = self.ctrl.step_control(data, auto_hoi_fsm=False)
            info["bt_node"] = "IDLE_READY" if not self.plan else "DONE"
            info["plan_done"] = True
            return info

        # Smooth momentum-damping settle bridge between consecutive Task-Graph nodes
        if self._settle_steps > 0:
            self._settle_steps -= 1
            self._ensure_safe_idle()
            info = self.ctrl.step_control(data, auto_hoi_fsm=False)
            info["bt_node"] = "SETTLE_BRIDGE"
            info["plan_done"] = False
            if self._settle_steps == 0 and self.node_idx < len(self.plan):
                self._enter_node(self.plan[self.node_idx], data)
            return info

        node = self.plan[self.node_idx]
        self.node_steps += 1
        pelvis_xy = data.qpos[0:2].astype(np.float32)
        yaw = quat_to_yaw_np(data.qpos[3:7])
        advance = False

        if node.kind == "navigate":
            tz = self.zones[node.params["target_zone"]]
            dist_goal = float(np.linalg.norm(tz.stand_xy - pelvis_xy))
            dyaw = wrap_angle_np(tz.yaw - yaw)
            # Smooth Run -> Decelerate Walk (ai4anim_walk, zero yaw spin!) -> Phase-Matched Mode 1!
            if self.ctrl.mode == 5 and self._bridge_steps == 0 and (dist_goal < 1.35 or abs(dyaw) > 0.45 or self.node_steps >= 30):
                self.ctrl.set_mimic_clip("ai4anim_walk", smooth=True)
                self._bridge_steps = 30
            if self._bridge_steps > 0:
                self._bridge_steps -= 1
                info = self.ctrl.step_control(data, auto_hoi_fsm=False)
                if self._bridge_steps == 0:
                    self.ctrl.sync_gait_phase_to_pose(data, speed=0.35)
                    self.ctrl.mode = 1
                    if self.node_idx + 1 < len(self.plan) and self.plan[self.node_idx + 1].kind == "carry_place":
                        advance = True
            else:
                if self.ctrl.mode == 1:
                    wp = self.active_waypoints[min(self.wp_idx, len(self.active_waypoints) - 1)]
                    if float(np.linalg.norm(wp - pelvis_xy)) < 0.25 and self.wp_idx < len(self.active_waypoints) - 1:
                        self.wp_idx += 1
                        wp = self.active_waypoints[self.wp_idx]
                    diff = wp - pelvis_xy
                    d_wp = float(np.linalg.norm(diff))
                    diff_l = yaw_rotate_inv_np(yaw, np.array([diff[0], diff[1], 0.0], dtype=np.float32))
                    head = math.atan2(float(diff[1]), float(diff[0])) if d_wp > 0.14 else tz.yaw
                    dhead = wrap_angle_np(head - yaw)
                    if dist_goal > 0.40:
                        self.ctrl.vel_cmd[:] = [np.clip(0.32 + 0.25 * d_wp, 0.28, 0.50), np.clip(0.75 * diff_l[1], -0.16, 0.16), np.clip(1.9 * dhead, -1.5, 1.5)]
                    else:
                        self.ctrl.vel_cmd[:] = [np.clip(0.55 * diff_l[0], -0.02, 0.18), np.clip(1.1 * diff_l[1], -0.18, 0.18), np.clip(2.2 * dyaw, -1.4, 1.4)]
                info = self.ctrl.step_control(data, auto_hoi_fsm=False)
                if dist_goal < 0.20 and abs(dyaw) < 0.22:
                    advance = True
                elif self.node_steps >= 350:
                    advance = True

        elif node.kind == "carry_place":
            if self._bridge_steps > 0:
                self._bridge_steps -= 1
                info = self.ctrl.step_control(data, auto_hoi_fsm=False)
                if self._bridge_steps == 0:
                    self.ctrl.sync_gait_phase_to_pose(data, speed=0.35)
                    self.ctrl.mode = 1
                    self.ctrl.stage = 0
                    self.ctrl.stage_steps = 0
            elif self._align_pre_a:
                # Re-center cleanly onto Table A's front approach axis using NSM's trained vy=0 turning gait.
                zs = self.zones[node.params["src_zone"]]
                lat_err = float(zs.pos_xy[1] - pelvis_xy[1])
                dyaw_s = wrap_angle_np(zs.yaw - yaw)
                # Aim at an intercept point on Table A's centerline ahead of the robot (never behind!)
                intercept_x = min(float(zs.stand_xy[0]) - 0.55, max(float(pelvis_xy[0]) + 0.10, float(zs.stand_xy[0]) - 0.85))
                if abs(lat_err) > 0.22:
                    pre_a = np.array([intercept_x, float(zs.pos_xy[1])], dtype=np.float32)
                    diff_p = pre_a - pelvis_xy
                    head_p = math.atan2(float(diff_p[1]), float(diff_p[0]))
                    dhead_p = wrap_angle_np(head_p - yaw)
                    self.ctrl.mode = 1
                    if abs(dhead_p) > 0.35:
                        sgn = 1.0 if dhead_p >= 0.0 else -1.0
                        self.ctrl.vel_cmd[:] = [0.22, 0.0, sgn * min(2.35, max(1.45, 2.40 * abs(dhead_p)))]
                    else:
                        self.ctrl.vel_cmd[:] = [0.30, 0.0, float(np.clip(2.20 * dhead_p, -2.0, 2.0))]
                else:
                    # Near centerline: straighten yaw toward Table A before handing off to Stage 0!
                    self.ctrl.mode = 1
                    self.ctrl.vel_cmd[:] = [0.22, float(np.clip(0.8 * lat_err, -0.10, 0.10)), float(np.clip(2.30 * dyaw_s, -2.0, 2.0))]
                info = self.ctrl.step_control(data, auto_hoi_fsm=False)
                if (abs(lat_err) < 0.15 and abs(dyaw_s) < 0.18) or self.node_steps > 260:
                    self._align_pre_a = False
                    self.ctrl.stage = 0
                    self.ctrl.stage_steps = 0
            else:
                info = self.ctrl.step_control(data, auto_hoi_fsm=True)
                if info["succeeded"]:
                    if not hasattr(self, "_cp_hold"):
                        self._cp_hold = 0
                    self._cp_hold += 1
                    if self._cp_hold >= 90:
                        self._cp_hold = 0
                        self.box_zone = node.params["dst_zone"]
                        advance = True
                else:
                    self._cp_hold = 0
                if self.node_steps >= 1450:
                    self._cp_hold = 0
                    advance = True

        elif node.kind == "perform_skill":
            if self._clear_table_steps > 0:
                diff_o = self._clear_target_xy - pelvis_xy
                dist_o = float(np.linalg.norm(diff_o))
                dhead_o = wrap_angle_np(math.atan2(float(diff_o[1]), float(diff_o[0])) - yaw)
                self.ctrl.mode = 1
                if abs(dhead_o) > 0.45:
                    self.ctrl.vel_cmd[:] = [0.18, 0.0, 1.9 if dhead_o > 0 else -1.9]
                else:
                    self.ctrl.vel_cmd[:] = [float(np.clip(0.35 * dist_o, 0.22, 0.42)), 0.0, float(np.clip(1.8 * dhead_o, -1.6, 1.6))]
                info = self.ctrl.step_control(data, auto_hoi_fsm=False)
                self._clear_table_steps -= 1
                if dist_o < 0.30 or self._clear_table_steps == 0:
                    self._clear_table_steps = 0
                    self.node_steps = 0
                    self.ctrl.set_mimic_clip(node.params["clip"], smooth=True)
            else:
                info = self.ctrl.step_control(data, auto_hoi_fsm=False)
                target_steps = int(round(node.params.get("duration_s", 3.2) * 50))
                if self.node_steps >= target_steps:
                    advance = True
        else:
            info = self.ctrl.step_control(data, auto_hoi_fsm=False)
            if self.node_steps >= 60:
                advance = True

        if advance:
            self.completed_nodes.append(node.label)
            self.node_idx += 1
            if self.node_idx >= len(self.plan):
                self.plan_done = True
                self._ensure_safe_idle()
            else:
                next_node = self.plan[self.node_idx]
                # Insert smooth equilibrium damping bridge between incompatible skills (skip if navigating right into carry_place!)
                settle_s = float(node.params.get("settle_after_s", 0.0))
                if settle_s > 0.0 and not (node.kind == "navigate" and next_node.kind == "carry_place"):
                    self._settle_steps = int(round(settle_s * 50))
                    self._ensure_safe_idle()
                else:
                    self._enter_node(next_node, data)

        info["bt_node"] = node.label
        info["plan_done"] = self.plan_done
        return info


def run_week9_benchmark(model: mujoco.MjModel, ctrl: OmniNSMController, out_dir: Path, render_media: bool = True) -> dict[str, Any]:
    """Run >= 12 diverse multi-step NL instructions (including unseen paraphrases + 2 live mid-task interruptions!)."""
    data = mujoco.MjData(model)
    exe = Week9NLBrainExecutor(model, ctrl)

    # 12 comprehensive multi-step natural-language tasks!
    tasks = [
        {"id": 1, "name": "FastRun_CarryBlue_Wave", "nl": "快跑到红色箱子旁边，把它搬到右侧蓝色平台上，然后停下来挥挥手", "start_d": 1.95, "interrupt": None, "expect_dst": "C"},
        {"id": 2, "name": "VideoMotion_CarryB", "nl": "用视频里那个动作走两步，再把A区的箱子搬去B区", "start_d": 1.25, "interrupt": None, "expect_dst": "B"},
        {"id": 3, "name": "Wave_CarryGreen_Squat_Taiji", "nl": "先左手挥手打招呼，然后把红色箱子搬到左侧绿色平台，最后深蹲一次再打一段太极", "start_d": 1.25, "interrupt": None, "expect_dst": "B"},
        {"id": 4, "name": "English_Unseen_Paraphrase_Blue", "nl": "Sprint to the red box, haul it onto the right blue platform, then throw two punches", "start_d": 1.95, "interrupt": None, "expect_dst": "C"},
        {"id": 5, "name": "English_Unseen_Paraphrase_Green", "nl": "Greet me with a wave, relocate the box to the left green table, finally crouch once", "start_d": 1.25, "interrupt": None, "expect_dst": "B"},
        {"id": 6, "name": "CarryRight_Boxing_Wave", "nl": "把A桌的箱子搬到C区蓝色平台，放稳后打两拳再挥手", "start_d": 1.25, "interrupt": None, "expect_dst": "C"},
        {"id": 7, "name": "Squat_CarryLeft_Dance", "nl": "先深蹲一下，然后把红色箱子送到B区绿色平台，最后跳一段视频里的街舞", "start_d": 1.25, "interrupt": None, "expect_dst": "B"},
        {"id": 8, "name": "BigSteps_CarryRight_Stand", "nl": "先迈大步走2秒，再把箱子移到右侧蓝色平台并站稳", "start_d": 2.00, "interrupt": None, "expect_dst": "C"},
        {"id": 9, "name": "PureMultiSkill_Combo", "nl": "先挥挥手，然后深蹲一次，接着打两拳，最后打一段太极", "start_d": 1.35, "interrupt": None, "expect_dst": None},
        {"id": 10, "name": "CarryGreen_Push30N_Taiji", "nl": "把A区的箱子搬去左侧绿色平台，然后打一段太极", "start_d": 1.25, "interrupt": None, "expect_dst": "B", "push": 30.0},
        {"id": 11, "name": "MidTask_Interrupt_Redirect_B_to_C", "nl": "把箱子搬到左侧绿色平台，然后挥手", "start_d": 1.25, "interrupt": (110, "改主意了，搬到右侧蓝色平台上，然后深蹲一次"), "expect_dst": "C"},
        {"id": 12, "name": "MidTask_Interrupt_Wave_to_CarryB", "nl": "先打一段太极，再打两拳", "start_d": 1.25, "interrupt": (85, "别打了，快把红色箱子搬到B区绿色平台，然后挥挥手"), "expect_dst": "B"},
    ]

    results = []
    for t in tasks:
        exe.setup_room(data, start_dist_a=t["start_d"])
        plan0 = exe.set_instruction(t["nl"], data, interrupt=False)
        fell, dropped, push_done, push_rem = False, False, False, 0
        interrupted = False

        for step_i in range(2200):
            if t["interrupt"] is not None and (not interrupted) and step_i == t["interrupt"][0]:
                exe.set_instruction(t["interrupt"][1], data, interrupt=True)
                interrupted = True
            info = exe.step(data)
            data.xfrc_applied[:] = 0.0
            if t.get("push") and ctrl.stage == 2 and (not push_done) and ctrl.stage_steps >= 100:
                push_done = True; push_rem = 10
            if push_rem > 0:
                data.xfrc_applied[ctrl.pelvis_bid, 0:3] = [0.0, float(t["push"]), 0.0]
                push_rem -= 1
            for _ in range(4):
                mujoco.mj_step(model, data)
            if info["robot_fell"]:
                fell = True; break
            if info["box_dropped"]:
                dropped = True; break
            if info["plan_done"]:
                break

        dst_ok = True
        err_cm = 0.0
        if t["expect_dst"] is not None:
            gz = exe.zones[t["expect_dst"]]
            bpos = data.qpos[30:33]
            err_cm = float(np.linalg.norm(bpos[:2] - gz.box_xy)) * 100.0
            dst_ok = (BOX_REST_Z - 0.03 <= float(bpos[2]) <= BOX_REST_Z + 0.07) and (err_cm < 28.0)

        succ = bool(exe.plan_done and (not fell) and (not dropped) and dst_ok)
        res = {
            "id": t["id"], "name": t["name"], "nl": t["nl"],
            "interrupted": interrupted, "succeeded": succ, "fell": fell, "dropped": dropped,
            "dst_ok": dst_ok, "err_cm": round(err_cm, 1), "steps_completed": len(exe.completed_nodes),
            "duration_s": round(step_i * 0.02, 2),
        }
        results.append(res)
        print(
            f"  [W9 Task {t['id']:2d}] {t['name']:34s} SUCC={int(succ)} fell={int(fell)} "
            f"dstOK={int(dst_ok)} err={err_cm:4.1f}cm nodes={len(exe.completed_nodes)} t={res['duration_s']:5.1f}s",
            flush=True,
        )

    n_ok = sum(r["succeeded"] for r in results)
    summary = {
        "version": "week9_nl_brain_omni_nsm_v5",
        "num_tasks": len(results),
        "succeeded_tasks": n_ok,
        "completion_rate": round(n_ok / len(results), 3),
        "interrupt_tasks_ok": sum(r["succeeded"] for r in results if r["interrupted"]),
        "tasks": results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "w9_nl_brain_eval.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    if render_media:
        # Render HD Showcase on Task 1 ("快跑到红色箱子旁边，把它搬到右侧蓝色平台上，然后停下来挥挥手")!
        _render_w9_showcase(model, ctrl, exe, tasks[0], out_dir)
    return summary


def _render_w9_showcase(model: mujoco.MjModel, ctrl: OmniNSMController, exe: Week9NLBrainExecutor, task: dict[str, Any], out_dir: Path) -> None:
    data = mujoco.MjData(model)
    exe.setup_room(data, start_dist_a=task["start_d"])
    exe.set_instruction(task["nl"], data, interrupt=False)

    renderer = mujoco.Renderer(model, height=540, width=840)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; cam.trackbodyid = ctrl.pelvis_bid
    cam.distance = 3.05; cam.elevation = -22.0; cam.azimuth = 135.0
    for fp in ["/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf"]:
        if Path(fp).exists():
            f_t, f_s = ImageFont.truetype(fp, 19), ImageFont.truetype(fp, 14)
            break
    else:
        f_t = f_s = ImageFont.load_default()

    def _en_bt_label(ex: Week9NLBrainExecutor) -> str:
        if ex.plan_done or ex.node_idx >= len(ex.plan):
            return "MISSION COMPLETE (Upright)"
        nd = ex.plan[ex.node_idx]
        if nd.kind == "navigate":
            return f"Navigate(gait={nd.params.get('gait', 'walk')}) -> Zone {nd.params.get('target_zone', 'A')}"
        if nd.kind == "carry_place":
            return f"Physical Pick-Carry-Place ({nd.params.get('src_zone')} -> {nd.params.get('dst_zone')})"
        if nd.kind == "perform_skill":
            return f"PerformSkill({nd.params.get('clip')})"
        return nd.kind

    frames, rob_xy, box_xy = [], [], []
    for step_i in range(1800):
        t_s = step_i * 0.02
        info = exe.step(data)
        for _ in range(4):
            mujoco.mj_step(model, data)
        rob_xy.append(info["pelvis_pos"][:2].copy())
        box_xy.append(info["box_pos"][:2].copy())
        if step_i % 2 == 0:
            cam.azimuth = 135.0 + 16.0 * math.sin(0.18 * t_s)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            img = Image.fromarray(rgb)
            draw = ImageDraw.Draw(img, "RGBA")
            w, _ = img.size
            draw.rectangle([10, 8, w - 10, 102], fill=(15, 23, 42, 210))
            draw.text((20, 12), f"Week 9 NL Brain + Omni-NSM v5  |  BT: {_en_bt_label(exe)}", fill=(74, 222, 128, 255), font=f_t)
            draw.text((20, 42), f"t={t_s:5.2f}s  Mode={info['mode_name']}  Clip={info['clip_name']}  BoxZ={info['box_pos'][2]:.3f}m  Pitch={info['torso_pitch_deg']:+4.1f} deg", fill=(226, 232, 240, 255), font=f_s)
            draw.text((20, 72), "NL Cmd: Run fast to red box -> Carry to right blue platform (Zone C) -> Stop & wave!", fill=(253, 224, 71, 255), font=f_s)
            frames.append(np.asarray(img))
        if info["robot_fell"] or info["plan_done"]:
            break
    renderer.close()

    imageio.mimsave(str(out_dir / "w9_nl_brain_showcase.mp4"), frames, fps=25, macro_block_size=None)
    gif_f = [np.asarray(Image.fromarray(f).resize((560, 360), Image.Resampling.LANCZOS)) for f in frames[::3]]
    imageio.mimsave(str(out_dir / "w9_nl_brain_showcase.gif"), gif_f, fps=10, loop=0)

    # 6-Frame Keyframe Filmstrip (Run -> Approach -> Lift -> Carry -> Place -> Wave)
    if frames:
        idxs = [0, int(len(frames) * 0.20), int(len(frames) * 0.36), int(len(frames) * 0.60), int(len(frames) * 0.80), max(0, len(frames) - 35)]
        caps = ["1. Fast Run (Jog)", "2. Decelerate to Box", "3. Physical Pick", "4. Carry to Zone C", "5. Place on Blue Pad", "6. Stop & Wave"]
        fig_fs, axes_fs = plt.subplots(2, 3, figsize=(15.5, 7.6), dpi=130)
        fig_fs.patch.set_facecolor("#0f172a")
        for ax, idx, cap in zip(axes_fs.flat, idxs, caps):
            ax.imshow(frames[idx]); ax.set_title(cap, color="#e2e8f0", fontsize=11, fontweight="bold"); ax.axis("off")
        fig_fs.suptitle("Week 9 Natural-Language Brain + Single Omni-NSM v5: Fast Run -> Carry Red Box to Right Blue Platform -> Wave", color="#4ade80", fontsize=13, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        fig_fs.savefig(str(out_dir / "w9_nl_brain_filmstrip.png"), facecolor=fig_fs.get_facecolor())
        plt.close(fig_fs)

    # Top-down 3-Zone 2D A* Room Map + Trajectory Chart
    rxy = np.array(rob_xy); bxy = np.array(box_xy)
    fig, ax = plt.subplots(figsize=(9.5, 7.2), dpi=135)
    for zid, z, col in [("A", exe.zones["A"], "#ef4444"), ("B", exe.zones["B"], "#16a34a"), ("C", exe.zones["C"], "#2563eb")]:
        ax.scatter([z.pos_xy[0]], [z.pos_xy[1]], s=280, marker="s", color=col, label=z.color_name)
    ax.plot(rxy[:, 0], rxy[:, 1], lw=2.5, color="#0f766e", label="G1 Pelvis Path (Run->Walk->Pick->Carry->Place->Wave)")
    ax.plot(bxy[:, 0], bxy[:, 1], lw=2.0, ls="--", color="#f97316", label="Red Box 0.65 kg Path")
    ax.set_title("Week 9 NL Brain Top-Down 2D A* Execution Map\n(Task 1: Run to Red Box -> Carry to Right Blue Platform -> Wave)", fontweight="bold", fontsize=12)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.axis("equal"); ax.grid(alpha=0.3); ax.legend(loc="best", fontsize=9)
    fig.savefig(str(out_dir / "w9_nl_brain_map.png"), bbox_inches="tight")
    plt.close(fig)


def run_interactive_viewer(
    model: mujoco.MjModel,
    ctrl: OmniNSMController,
    init_prompt: str | None = None,
    llm_backend: str = "auto",
) -> None:
    import mujoco.viewer as mj_viewer

    planner = LLMTaskGraphPlanner(backend=llm_backend)
    data = mujoco.MjData(model)
    exe = Week9NLBrainExecutor(model, ctrl, llm_planner=planner)
    exe.setup_room(data)
    if init_prompt:
        plan = exe.set_instruction(init_prompt, data, interrupt=False)
        if exe.last_task_graph is not None:
            print(f"  [LLM TaskGraph | {exe.last_task_graph.backend} | {exe.last_task_graph.latency_ms:.0f}ms] {exe.last_task_graph.intent_summary}", flush=True)
        print(f"  [W9 Brain] 初始指令已规划 {len(plan)} 步: {[n.label for n in plan]}", flush=True)

    cmd_q: queue.Queue[str] = queue.Queue()
    tg_q: queue.Queue[tuple[str, TaskGraph | None, bool]] = queue.Queue()
    stop_ev = threading.Event()

    def _stdin() -> None:
        print(
            f"\n=== Week 9: LLM Task-Graph Brain + 50Hz Omni-NSM v5 (Brain: {planner.active_backend}) ===\n"
            "  机器人已以 Mode 5 (ai4anim_idle) 全域稳态直立待命，随时输入任意中/英文自然语言指令（支持中途打断！）:\n"
            "    示例1: 快跑到红色箱子旁边，把它搬到右侧蓝色平台上，然后停下来挥挥手\n"
            "    示例2: 用视频里那个动作走两步，再把A区的箱子搬去B区\n"
            "    示例3: 先左手挥手打招呼，再搬到左侧绿色平台，最后深蹲一次打太极\n"
            "    输入 'reset' 重置房间，'quit' 退出。\n",
            flush=True,
        )
        while not stop_ev.is_set():
            line = sys.stdin.readline()
            if not line:
                break
            cmd_q.put(line.strip())

    def _async_llm_plan(raw_text: str, sg_snap: dict[str, Any], is_interrupt: bool) -> None:
        tg = planner.plan(raw_text, sg_snap) if planner.active_backend != "rule_fallback" else None
        tg_q.put((raw_text, tg, is_interrupt))

    threading.Thread(target=_stdin, daemon=True).start()
    with mj_viewer.launch_passive(model, data) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; v.cam.trackbodyid = ctrl.pelvis_bid
        v.cam.distance = 3.05; v.cam.elevation = -22.0; v.cam.azimuth = 135.0
        while v.is_running():
            t0 = time.perf_counter()
            while not cmd_q.empty():
                raw = cmd_q.get_nowait()
                if not raw:
                    continue
                if raw.lower() in ("quit", "exit"):
                    stop_ev.set(); return
                if raw.lower() == "reset":
                    exe.setup_room(data); print("  [W9] 房间已重置（稳态待命）。", flush=True); continue
                is_int = (not exe.plan_done) and (len(exe.plan) > 0)
                if planner.active_backend != "rule_fallback":
                    print(f"  [LLM Brain] 正在理解意图并规划 Task Graph ({planner.active_backend})...", flush=True)
                    sg_snap = exe._build_scene_graph(data)
                    threading.Thread(target=_async_llm_plan, args=(raw, sg_snap, is_int), daemon=True).start()
                else:
                    plan = exe.set_instruction(raw, data, interrupt=is_int)
                    print(f"  [W9 Brain] 已规划 {len(plan)} 步: {[n.label for n in plan]}", flush=True)

            while not tg_q.empty():
                raw_text, tg, is_int = tg_q.get_nowait()
                if tg is not None:
                    exe.last_task_graph = tg
                    new_plan = exe._task_graph_to_bt(tg)
                    exe.active_instruction = raw_text
                    if is_int:
                        exe.replan_count += 1
                    exe.plan = new_plan
                    exe.node_idx = 0
                    exe.node_steps = 0
                    exe._settle_steps = 0
                    exe.plan_done = False
                    if exe.plan:
                        exe._enter_node(exe.plan[0], data)
                    print(f"  [LLM TaskGraph | {tg.backend} | {tg.latency_ms:.0f}ms] {tg.intent_summary}", flush=True)
                    print(f"    -> Reasoning: {tg.reasoning}", flush=True)
                    print(f"    -> Nodes ({len(new_plan)}): {[n.label for n in new_plan]}", flush=True)
                else:
                    plan = exe.set_instruction(raw_text, data, interrupt=is_int)
                    print(f"  [W9 Brain] 已规划 {len(plan)} 步: {[n.label for n in plan]}", flush=True)

            exe.step(data)
            for _ in range(4):
                mujoco.mj_step(model, data)
            v.sync()
            rem = 0.02 - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)
    stop_ev.set()


def main() -> None:
    p = argparse.ArgumentParser(description="Week 9 LLM Task-Graph Interactive Brain on Omni-NSM v5")
    p.add_argument("--mjcf", type=str, default=str(REPO_ROOT / "assets_robots/g1_description/g1_23dof.xml"))
    p.add_argument("--onnx", type=str, default=str(REPO_ROOT / "checkpoints/g1_23dof_omni_nsm_v5_mjwarp.onnx"))
    p.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "assets"))
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--no_media", action="store_true")
    p.add_argument("--viewer", action="store_true", help="Launch interactive macOS mjpython 3D viewer + LLM NL terminal")
    p.add_argument("--interactive", action="store_true", help="Alias for --viewer (interactive LLM NL terminal + 3D viewer)")
    p.add_argument("--prompt", type=str, default=None, help="Optional initial natural-language command to run immediately in --viewer")
    p.add_argument("--llm_backend", type=str, default="auto", choices=["auto", "local_qwen", "api", "rule"], help="High-level LLM backend (default: auto -> local Qwen2.5 MPS or API)")
    args = p.parse_args()

    mjcf_path = Path(args.mjcf)
    if not mjcf_path.exists():
        alt = Path.home() / "Documents/OmniEmbodiedAISimulation/assets_robots/g1_description/g1_23dof.xml"
        if alt.exists():
            mjcf_path = alt

    model, _ = build_g1_w9_3zone_mjcf_model(str(mjcf_path), visual_studio=True)
    ctrl = OmniNSMController(model, omni_onnx_path=args.onnx)
    if args.viewer or args.interactive:
        run_interactive_viewer(model, ctrl, init_prompt=args.prompt, llm_backend=args.llm_backend)
    else:
        summary = run_week9_benchmark(model, ctrl, Path(args.out_dir), render_media=not args.no_media)
        print("\n=== WEEK 9 NL BRAIN BENCHMARK SUMMARY ===", flush=True)
        print(json.dumps({k: v for k, v in summary.items() if k != "tasks"}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
