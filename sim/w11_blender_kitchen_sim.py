"""Week 11: Real Blender Kitchen Room (`AI043_001_Blender.blend`) Embodied AI Interactive Simulator
powered by:
  - High-Level LLM Task-Graph Planner (`sim/llm_task_planner.py`, Qwen2.5 MPS / Cloud API / Safe Validator)
  - 160-deg Wide-FOV Equidistant Fisheye RGB-D + Unwarped SigLIP 3D Grounder (`sim/fisheye_camera.py`)
  - 50 Hz Single Unified `Omni-NSM v5` K=12 Weight-Blended MoE Cerebellum + Mode 5 `ai4anim_idle` Equilibrator
  - Real 1:1 Metric Meshes exported from `~/Downloads/AI43_001/AI043_001_Blender.blend`
  - 50 Hz Full-Body Physics Trajectory Recorder (`--export_blend`) -> Bakes G1 + Interacted Objects directly
    into non-destructive linked Blender project `AI043_001_G1_Interactive.blend`!
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import subprocess
import sys
import threading
import time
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

from fisheye_camera import EquidistantFisheyeCamera, attach_fisheye_rig_to_spec  # noqa: E402
from g1_23dof_hoi_nsm_v4_sim import quat_to_yaw_np, wrap_angle_np, yaw_to_quat_np  # noqa: E402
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
from llm_task_planner import LLMTaskGraphPlanner, SkillNode, TaskGraph  # noqa: E402
from w10_vlm_grounding import SigLIPFisheye3DGrounder  # noqa: E402

# Exact 1:1 Metric coordinates inside AI043_001_Blender.blend (Oak Dining Table front edge Y=+0.723, Z=0.719m!)
KITCHEN_GOAL_B_XY = np.array([-0.96, 0.723 + BOX_TABLE_FRONT_INSET], dtype=np.float64)  # [-0.96, +0.863] on real oak dining table!
KITCHEN_TB_YAW = math.pi * 0.5  # +90 deg (+Y into oak dining table)
KITCHEN_STAND_B_XY = KITCHEN_GOAL_B_XY - np.array([0.0, STANDOFF_DIST], dtype=np.float64)  # [-0.96, +0.563]
KITCHEN_TB_POS = np.array([KITCHEN_GOAL_B_XY[0], KITCHEN_GOAL_B_XY[1] + (TABLE_HALF_X - BOX_TABLE_FRONT_INSET), 0.0], dtype=np.float64)

KITCHEN_REL_ANGLE = 0.95  # +54.4 deg (Omni-NSM sweet spot!)
KITCHEN_DIST_AB = 1.85
KITCHEN_TA_YAW = KITCHEN_TB_YAW - KITCHEN_REL_ANGLE  # +0.6208 rad (+35.6 deg)
_FWD_A = np.array([math.cos(KITCHEN_TA_YAW), math.sin(KITCHEN_TA_YAW)], dtype=np.float64)
KITCHEN_STAND_A_XY = KITCHEN_STAND_B_XY - np.array([0.0, KITCHEN_DIST_AB], dtype=np.float64)  # [-0.96, -1.287]
KITCHEN_BOX_A_XY = KITCHEN_STAND_A_XY + _FWD_A * STANDOFF_DIST  # [-0.716, -1.112]
KITCHEN_TA_POS = np.array(
    [
        KITCHEN_BOX_A_XY[0] + _FWD_A[0] * (TABLE_HALF_X - BOX_TABLE_FRONT_INSET),
        KITCHEN_BOX_A_XY[1] + _FWD_A[1] * (TABLE_HALF_X - BOX_TABLE_FRONT_INSET),
        0.0,
    ],
    dtype=np.float64,
)


def build_g1_blender_kitchen_mjcf_model(
    mjcf_path: str | Path,
    kitchen_assets_dir: str | Path,
    visual_studio: bool = True,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Build MuJoCo 4.1 model combining Unitree G1 23-DoF + 160-deg Fisheye Rig + REAL AI043_001 Kitchen Meshes."""
    clean_xml = prepare_g1_23dof_clean_xml(mjcf_path)
    kdir = Path(kitchen_assets_dir).resolve()
    spec = mujoco.MjSpec.from_file(str(clean_xml))
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    if visual_studio:
        spec.visual.global_.offwidth = 1280
        spec.visual.global_.offheight = 720
        kl = spec.worldbody.add_light()
        kl.name = "kitchen_window_sun"; kl.pos = [-3.2, -0.5, 2.4]; kl.dir = [0.7, 0.25, -0.65]
        kl.diffuse = [0.98, 0.96, 0.92]; kl.specular = [0.22, 0.22, 0.22]
        fl = spec.worldbody.add_light()
        fl.name = "kitchen_ceiling"; fl.pos = [-0.5, 0.2, 2.45]; fl.dir = [0.0, 0.0, -1.0]
        fl.diffuse = [0.65, 0.67, 0.70]; fl.specular = [0.15, 0.15, 0.15]

    # Walkable flat floor plane (matches Ai43_floor Z=0.00m exact collision bitmask!)
    floor = spec.worldbody.add_geom()
    floor.name = "floor"; floor.type = mujoco.mjtGeom.mjGEOM_PLANE; floor.size = [20.0, 20.0, 0.1]
    floor.contype = 1; floor.conaffinity = 10; floor.friction = [1.0, 0.005, 0.0001]
    floor.rgba = [0.91, 0.92, 0.92, 1.0]

    # Attach 160-deg Equidistant Fisheye 5-face rig + visor to G1's head
    attach_fisheye_rig_to_spec(spec, body_name="torso_link")
    torso = spec.body("torso_link")
    visor = torso.add_geom()
    visor.name = "head_fisheye_visor"; visor.type = mujoco.mjtGeom.mjGEOM_BOX
    visor.pos = [0.095, 0.0, 0.445]; visor.size = [0.025, 0.052, 0.020]
    visor.rgba = [0.06, 0.76, 0.96, 1.0]; visor.contype = 0; visor.conaffinity = 0; visor.density = 0.0

    # Add Studio Overview Camera matching VRayCam001.001 inside AI043_001_Blender.blend!
    scam = spec.worldbody.add_camera()
    scam.name = "kitchen_studio_cam"
    scam.pos = [-1.15, -3.15, 1.48]
    scam.quat = [0.79335, 0.60876, 0.0, 0.0]  # rot_x(+75 deg): looks straight into +Y, pitched -15 deg down
    scam.fovy = 48.0

    # Bilateral high-friction rubber palm pads (100% identical to Omni-NSM v5 physics!)
    for bname, y_in in [("left_wrist_roll_rubber_hand", -1.0), ("right_wrist_roll_rubber_hand", +1.0)]:
        body = spec.body(bname)
        for nm, pos, sz, fric, rgba in [
            ("palm_pad", [0.135, y_in * 0.015, 0.0], [0.064, 0.018, 0.052], [2.2, 0.04, 0.004], [0.14, 0.17, 0.22, 1.0]),
            ("tip_lip", [0.205, y_in * 0.030, 0.0], [0.010, 0.022, 0.048], [2.0, 0.04, 0.004], [0.12, 0.14, 0.18, 1.0]),
            ("bottom_ledge", [0.135, y_in * 0.036, -0.052], [0.064, 0.026, 0.010], [2.4, 0.05, 0.005], [0.14, 0.17, 0.22, 1.0]),
        ]:
            g = body.add_geom(); g.name = f"{bname}_{nm}"; g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.pos = pos; g.size = sz; g.contype = 4; g.conaffinity = 8; g.friction = fric; g.solref = [0.010, 1.0]; g.rgba = rgba; g.density = 0.0

    # Import REAL Blender Kitchen Visual Meshes (contype=0 visual meshes + exact analytical collision tables below!)
    mesh_specs = [
        ("kitchen_room_shell", "kitchen_room_shell.stl", [0.89, 0.90, 0.90, 1.0]),
        ("kitchen_cabinets", "kitchen_cabinets.stl", [0.60, 0.78, 0.77, 1.0]),   # Mint Scandinavian cabinets!
        ("oak_dining_table", "oak_dining_table.stl", [0.76, 0.60, 0.40, 1.0]),   # Warm oak dining table!
        ("side_console", "side_console.stl", [0.78, 0.68, 0.52, 1.0]),           # Pine console table
        ("dining_chairs", "dining_chairs.stl", [0.22, 0.42, 0.34, 1.0]),         # Bentwood/teal dining chairs
    ]
    for mname, fname, rgba in mesh_specs:
        fpath = kdir / fname
        if fpath.exists():
            m = spec.add_mesh()
            m.name = mname
            m.file = str(fpath)
            vg = spec.worldbody.add_geom()
            vg.name = f"{mname}_vis"
            vg.type = mujoco.mjtGeom.mjGEOM_MESH
            vg.meshname = mname
            vg.rgba = rgba
            vg.contype = 0
            vg.conaffinity = 0

    # 1. Source Kitchen Prep Side Table (`table_a`, Scandinavian warm oak, exact height 0.72 m!)
    ta = spec.worldbody.add_body(); ta.name = "table_a"; ta.mocap = True
    ta.pos = KITCHEN_TA_POS.tolist(); ta.quat = yaw_to_quat_np(KITCHEN_TA_YAW).tolist()
    top_a = ta.add_geom(); top_a.name = "table_a_top"; top_a.type = mujoco.mjtGeom.mjGEOM_BOX
    top_a.pos = [0.0, 0.0, TABLE_TOP_Z - 0.02]; top_a.size = [TABLE_HALF_X, TABLE_HALF_Y, 0.02]
    top_a.contype = 16; top_a.conaffinity = 10; top_a.friction = [0.9, 0.005, 0.0001]; top_a.rgba = [0.78, 0.64, 0.45, 1.0]
    ped_a = ta.add_geom(); ped_a.name = "table_a_pedestal"; ped_a.type = mujoco.mjtGeom.mjGEOM_BOX
    ped_a.pos = [0.0, 0.0, (TABLE_TOP_Z - 0.04) * 0.5]; ped_a.size = [TABLE_HALF_X - 0.04, TABLE_HALF_Y - 0.04, (TABLE_TOP_Z - 0.04) * 0.5]
    ped_a.contype = 16; ped_a.conaffinity = 2; ped_a.rgba = [0.64, 0.78, 0.76, 1.0]  # Matches mint kitchen cabinets!

    # 2. Target Real Oak Dining Table Contact Proxy (`table_b`, invisible collision proxy perfectly aligned with real oak_dining_table.stl!)
    tb = spec.worldbody.add_body(); tb.name = "table_b"; tb.mocap = True
    tb.pos = KITCHEN_TB_POS.tolist(); tb.quat = yaw_to_quat_np(KITCHEN_TB_YAW).tolist()
    top_b = tb.add_geom(); top_b.name = "table_b_top"; top_b.type = mujoco.mjtGeom.mjGEOM_BOX
    top_b.pos = [0.0, 0.0, TABLE_TOP_Z - 0.02]; top_b.size = [TABLE_HALF_X, TABLE_HALF_Y, 0.02]
    top_b.contype = 16; top_b.conaffinity = 10; top_b.friction = [0.9, 0.005, 0.0001]; top_b.rgba = [0.76, 0.60, 0.40, 0.0]
    ped_b = tb.add_geom(); ped_b.name = "table_b_pedestal"; ped_b.type = mujoco.mjtGeom.mjGEOM_BOX
    ped_b.pos = [0.0, 0.0, (TABLE_TOP_Z - 0.04) * 0.5]; ped_b.size = [TABLE_HALF_X - 0.04, TABLE_HALF_Y - 0.04, (TABLE_TOP_Z - 0.04) * 0.5]
    ped_b.contype = 16; ped_b.conaffinity = 2; ped_b.rgba = [0.5, 0.5, 0.5, 0.0]
    # Subtle woven placemat on the real oak dining table indicating the target drop zone
    pm = tb.add_geom(); pm.name = "table_b_placemat"; pm.type = mujoco.mjtGeom.mjGEOM_BOX
    pm.pos = [-(TABLE_HALF_X - BOX_TABLE_FRONT_INSET), 0.0, TABLE_TOP_Z + 0.002]; pm.size = [0.14, 0.16, 0.002]
    pm.contype = 0; pm.conaffinity = 0; pm.rgba = [0.16, 0.52, 0.48, 0.85]

    # 3. Free-body Physical 0.65 kg Terracotta Wooden Kitchen Storage Crate (exact 20x24x18 cm solid box!)
    box = spec.worldbody.add_body(); box.name = "carry_box"
    box.pos = [float(KITCHEN_BOX_A_XY[0]), float(KITCHEN_BOX_A_XY[1]), BOX_REST_Z + 0.002]
    box.quat = yaw_to_quat_np(KITCHEN_TA_YAW).tolist()
    bj = box.add_freejoint(); bj.name = "carry_box_free"
    bg = box.add_geom(); bg.name = "carry_box_geom"; bg.type = mujoco.mjtGeom.mjGEOM_BOX
    bg.size = [BOX_HALF_X, BOX_HALF_Y, BOX_HALF_Z]; bg.mass = 0.65
    bg.contype = 8; bg.conaffinity = 21; bg.friction = [1.8, 0.03, 0.003]; bg.solref = [0.010, 1.0]
    bg.rgba = [0.80, 0.28, 0.16, 1.0]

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


class BlenderKitchenEmbodiedAgent:
    """Natural-Language LLM Task-Graph + 160-deg Fisheye Vision + 50 Hz Omni-NSM Agent inside AI043_001 Kitchen!"""

    def __init__(
        self,
        model: mujoco.MjModel,
        ctrl: OmniNSMController,
        llm_backend: str = "auto",
        use_siglip: bool = False,
    ) -> None:
        self.model = model
        self.ctrl = ctrl
        self.planner = LLMTaskGraphPlanner(backend=llm_backend)
        self.fisheye_cam = EquidistantFisheyeCamera(model, out_size=320, sub_size=144, fov_deg=160.0)
        self.fisheye_grounder = SigLIPFisheye3DGrounder(use_siglip=use_siglip)

        self.nodes: list[SkillNode] = []
        self.node_idx = 0
        self.node_steps = 0
        self.settle_steps = 0
        self.cp_post_hold = 0
        self.box_on_dining = False
        self.last_tg: TaskGraph | None = None
        self.last_fe = None
        self.last_safety: dict[str, Any] = {}
        self.active_label = "IDLE_READY"

        # Cache G1 robot body IDs (pelvis + 23 links) for clean 50 Hz Blender animation export!
        self.robot_body_ids: list[int] = []
        self.robot_body_names: list[str] = []
        for bid in range(1, model.nbody):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if bname and bname not in ("table_a", "table_b", "carry_box"):
                self.robot_body_ids.append(bid)
                self.robot_body_names.append(bname)
        self.box_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "carry_box")

    def close(self) -> None:
        self.fisheye_cam.close()

    def _ensure_safe_idle(self) -> None:
        if self.ctrl.mode != 5 or self.ctrl.player.names[self.ctrl.player.clip_id] != "ai4anim_idle":
            self.ctrl.set_mimic_clip("ai4anim_idle", smooth=True)

    def setup_kitchen(self, data: mujoco.MjData, start_dist_a: float = 1.25) -> None:
        self.ctrl.reset_state()
        self.ctrl.configure_tables(KITCHEN_TA_POS, KITCHEN_TA_YAW, KITCHEN_TB_POS, KITCHEN_TB_YAW)
        self.ctrl.extra_tables = []

        data.mocap_pos[self.ctrl.table_a_mocap] = KITCHEN_TA_POS
        data.mocap_quat[self.ctrl.table_a_mocap] = yaw_to_quat_np(KITCHEN_TA_YAW)
        data.mocap_pos[self.ctrl.table_b_mocap] = KITCHEN_TB_POS
        data.mocap_quat[self.ctrl.table_b_mocap] = yaw_to_quat_np(KITCHEN_TB_YAW)

        data.qpos[:] = 0.0
        data.qpos[0:2] = KITCHEN_STAND_A_XY - _FWD_A * start_dist_a
        data.qpos[2] = 0.785
        data.qpos[3:7] = yaw_to_quat_np(KITCHEN_TA_YAW)
        data.qpos[7:30] = self.ctrl.player.sample_blended(0)["q"]
        data.qpos[30:32] = KITCHEN_BOX_A_XY
        data.qpos[32] = BOX_REST_Z + 0.002
        data.qpos[33:37] = yaw_to_quat_np(KITCHEN_TA_YAW)
        data.qvel[:] = 0.0
        data.ctrl[:] = data.qpos[7:30]
        data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, data)

        # Universal Mode 5 `ai4anim_idle` on startup (ZERO fall!)
        self.ctrl.set_mimic_clip("ai4anim_idle", smooth=False)
        self.nodes = []
        self.node_idx = 0
        self.node_steps = 0
        self.settle_steps = 0
        self.cp_post_hold = 0
        self.box_on_dining = False
        self.active_label = "IDLE_READY"

    def scene_graph(self, data: mujoco.MjData) -> dict[str, Any]:
        return {
            "room": "Scandinavian Kitchen & Dining Room (AI043_001_Blender.blend)",
            "robot_pos_xy": [round(float(data.qpos[0]), 2), round(float(data.qpos[1]), 2)],
            "robot_carrying": None,
            "objects": [
                {
                    "id": "wooden_crate",
                    "surface": "oak_dining_table" if self.box_on_dining else "prep_side_table",
                    "query": "terracotta wooden kitchen storage crate",
                    "aliases": ["木箱", "储物箱", "箱子", "红箱", "盒子", "crate", "box", "wooden box", "storage box"],
                }
            ],
            "surfaces": [
                {"id": "prep_side_table", "query": "kitchen prep side table", "aliases": ["备菜桌", "边桌", "小桌", "prep table", "side table", "console"]},
                {"id": "oak_dining_table", "query": "oak wooden dining table", "aliases": ["餐桌", "橡木餐桌", "大桌子", "大餐桌", "dining table", "oak table"]},
            ],
        }

    def set_instruction(self, text: str, data: mujoco.MjData) -> TaskGraph:
        tg = self.planner.plan(text, self.scene_graph(data))
        self.last_tg = tg
        self.nodes = list(tg.nodes)
        self.node_idx = 0
        self.node_steps = 0
        self.settle_steps = 0
        self.cp_post_hold = 0
        if self.nodes:
            self._enter_node(self.nodes[0], data)
        return tg

    def _enter_node(self, nd: SkillNode, data: mujoco.MjData) -> None:
        self.node_steps = 0
        self.active_label = nd.label
        if nd.skill_type == "pick_carry_place":
            self.cp_post_hold = 0
            self.ctrl.sync_gait_phase_to_pose(data, speed=0.35)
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
        elif nd.skill_type == "perform_skill":
            clip = nd.clip or "kimodo_wave"
            if self.box_on_dining:
                if clip == "kimodo_boxing":
                    nd.duration_s = min(nd.duration_s, 2.2)
                elif clip == "hybrik_taiji":
                    nd.duration_s = min(nd.duration_s, 2.6)
                elif clip == "hybrik_dance":
                    nd.duration_s = min(nd.duration_s, 1.6)
            self.ctrl.set_mimic_clip(clip, smooth=True)
        else:
            self._ensure_safe_idle()

    def step(self, data: mujoco.MjData, step_i: int, capture_fisheye: bool = True) -> dict[str, Any]:
        pelvis_pos = data.qpos[0:3].astype(np.float32)
        yaw = quat_to_yaw_np(data.qpos[3:7])

        # Capture 160-deg Fisheye + live hands & obstacle safety analysis
        if capture_fisheye and (step_i % 10 == 0):
            fe = self.fisheye_cam.capture(data)
            self.last_fe = fe
            lp_w, rp_w = self.ctrl._palm_world(data)
            self.last_safety = self.fisheye_cam.analyze_front_obstacles_and_hands(fe, pelvis_pos, yaw, lp_w, rp_w)

        if self.settle_steps > 0:
            self.settle_steps -= 1
            self._ensure_safe_idle()
            info = self.ctrl.step_control(data, auto_hoi_fsm=False)
            self.active_label = "SETTLE_EQUILIBRIUM"
            if self.settle_steps == 0 and self.node_idx < len(self.nodes):
                self._enter_node(self.nodes[self.node_idx], data)
            info["kitchen_node"] = self.active_label
            info["plan_done"] = False
            return info

        if self.node_idx >= len(self.nodes):
            self._ensure_safe_idle()
            info = self.ctrl.step_control(data, auto_hoi_fsm=False)
            self.active_label = "IDLE_READY" if not self.nodes else "MISSION_COMPLETE"
            info["kitchen_node"] = self.active_label
            info["plan_done"] = True
            return info

        nd = self.nodes[self.node_idx]
        self.node_steps += 1
        advance = False
        if nd.skill_type == "pick_carry_place":
            info = self.ctrl.step_control(data, auto_hoi_fsm=True)
            if info["succeeded"]:
                self.cp_post_hold += 1
                if self.cp_post_hold >= 85:
                    self.box_on_dining = True
                    advance = True
            if self.node_steps >= 1450:
                advance = True
        elif nd.skill_type == "perform_skill":
            info = self.ctrl.step_control(data, auto_hoi_fsm=False)
            if self.node_steps >= int(round(nd.duration_s * 50)):
                advance = True
        else:
            self._ensure_safe_idle()
            info = self.ctrl.step_control(data, auto_hoi_fsm=False)
            if self.node_steps >= int(round(nd.duration_s * 50)):
                advance = True

        if advance:
            self.node_idx += 1
            if self.node_idx >= len(self.nodes):
                self._ensure_safe_idle()
                self.active_label = "MISSION_COMPLETE"
            else:
                self.settle_steps = int(round(nd.settle_after_s * 50))
                self._ensure_safe_idle()

        info["kitchen_node"] = self.active_label
        info["plan_done"] = (self.node_idx >= len(self.nodes)) and (self.settle_steps == 0)
        return info


def run_kitchen_demo_and_record(
    model: mujoco.MjModel,
    ctrl: OmniNSMController,
    out_dir: Path,
    prompt: str = "把边桌上的木箱搬到橡木餐桌上放稳，然后挥挥手打招呼，最后打一段太极",
    llm_backend: str = "auto",
    render_media: bool = True,
) -> tuple[dict[str, Any], Path]:
    """Execute full LLM Task-Graph physical interaction inside AI043_001 Kitchen, record 50 Hz trajectory, and render dual-view showcase!"""
    agent = BlenderKitchenEmbodiedAgent(model, ctrl, llm_backend=llm_backend, use_siglip=False)
    data = mujoco.MjData(model)
    agent.setup_kitchen(data, start_dist_a=1.25)
    tg = agent.set_instruction(prompt, data)
    print(f"  [Kitchen LLM | {tg.backend} | {tg.latency_ms:.0f}ms] Nodes: {[n.label for n in tg.nodes]}", flush=True)

    # Record every G1 body + interacted wooden crate at 25 FPS (every 2 control steps) for Blender baking!
    body_pos_log, body_quat_log, box_pos_log, box_quat_log, label_log = [], [], [], [], []
    frames, shots, captured = [], [], set()

    ext_renderer = mujoco.Renderer(model, height=480, width=640) if render_media else None
    for fp in ["/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf"]:
        if Path(fp).exists():
            f_t, f_s = ImageFont.truetype(fp, 17), ImageFont.truetype(fp, 13)
            break
    else:
        f_t = f_s = ImageFont.load_default()

    fell = False
    post_done_steps = 0
    for step_i in range(2100):
        t_s = step_i * 0.02
        info = agent.step(data, step_i, capture_fisheye=render_media or (step_i == 0))
        for _ in range(4):
            mujoco.mj_step(model, data)

        if step_i % 2 == 0:
            body_pos_log.append(data.xpos[agent.robot_body_ids].copy().astype(np.float32))
            body_quat_log.append(data.xquat[agent.robot_body_ids].copy().astype(np.float32))
            box_pos_log.append(data.xpos[agent.box_bid].copy().astype(np.float32))
            box_quat_log.append(data.xquat[agent.box_bid].copy().astype(np.float32))
            label_log.append(str(info["kitchen_node"]))

            if render_media and ext_renderer is not None and agent.last_fe is not None:
                fe_rgb = Image.fromarray(agent.last_fe.rgb).resize((240, 240), Image.Resampling.BILINEAR)
                fd = ImageDraw.Draw(fe_rgb, "RGBA")
                fd.rectangle([0, 0, 240, 22], fill=(15, 23, 42, 205))
                fd.text((6, 4), f"160° Fisheye (Hands:{int(agent.last_safety.get('both_hands_visible', False))})", fill=(74, 222, 128, 255), font=f_s)

                d_norm = np.clip((agent.last_fe.dist_m - 0.25) / 3.5, 0.0, 1.0)
                dep_rgb = (plt.get_cmap("turbo")(1.0 - d_norm)[:, :, :3] * 255 * agent.last_fe.valid_mask[:, :, None]).astype(np.uint8)
                dep_img = Image.fromarray(dep_rgb).resize((240, 240), Image.Resampling.BILINEAR)
                dd = ImageDraw.Draw(dep_img, "RGBA")
                dd.rectangle([0, 0, 240, 22], fill=(15, 23, 42, 205))
                dd.text((6, 4), f"Fisheye Depth (Obs:{agent.last_safety.get('min_front_obstacle_m', 2.0):.2f}m)", fill=(250, 204, 21, 255), font=f_s)
                left_col = np.concatenate([np.asarray(fe_rgb), np.asarray(dep_img)], axis=0)

                ext_renderer.update_scene(data, camera="kitchen_studio_cam")
                ext_img = Image.fromarray(ext_renderer.render())
                xd = ImageDraw.Draw(ext_img, "RGBA")
                xd.rectangle([8, 8, 632, 82], fill=(15, 23, 42, 205))
                xd.text((16, 12), f"Week 11 Real Blender Kitchen (AI043_001) | {info['kitchen_node'][:38]}", fill=(74, 222, 128, 255), font=f_t)
                xd.text((16, 37), f"t={t_s:5.2f}s  Mode={info['mode_name']}  BoxZ={info['box_pos'][2]:.3f}m  Pitch={info['torso_pitch_deg']:+4.1f}deg", fill=(226, 232, 240, 255), font=f_s)
                xd.text((16, 58), "LLM TaskGraph: Pick Crate (Prep Table) -> Carry -> Place (Oak Dining Table) -> Wave -> Taiji -> Idle", fill=(253, 224, 71, 255), font=f_s)
                comb = np.concatenate([left_col, np.asarray(ext_img)], axis=1)
                frames.append(comb)

                if ("0_app" not in captured) and ctrl.stage == 0 and step_i >= 70:
                    shots.append((f"1. Approach Prep Table (t={t_s:.1f}s)", comb)); captured.add("0_app")
                elif ("1_pick" not in captured) and ctrl.stage == 1 and info["box_pos"][2] > BOX_REST_Z + 0.04:
                    shots.append((f"2. Lift Crate (t={t_s:.1f}s)", comb)); captured.add("1_pick")
                elif ("2_carry" not in captured) and ctrl.stage == 2 and ctrl.stage_steps >= 140:
                    shots.append((f"3. Carry Across Kitchen (t={t_s:.1f}s)", comb)); captured.add("2_carry")
                elif ("3_place" not in captured) and ctrl.stage == 3 and ctrl.stage_steps >= 8:
                    shots.append((f"4. Place on Oak Table (t={t_s:.1f}s)", comb)); captured.add("3_place")
                elif ("4_wave" not in captured) and agent.box_on_dining and ctrl.player.names[ctrl.player.clip_id] == "kimodo_wave" and agent.node_steps >= 45:
                    shots.append((f"5. Wave Greeting (t={t_s:.1f}s)", comb)); captured.add("4_wave")
                elif ("5_taiji" not in captured) and agent.box_on_dining and ctrl.player.names[ctrl.player.clip_id] == "hybrik_taiji" and agent.node_steps >= 45:
                    shots.append((f"6. Post-Task Taiji (t={t_s:.1f}s)", comb)); captured.add("5_taiji")

        if info["robot_fell"]:
            fell = True
            break
        if info["plan_done"]:
            post_done_steps += 1
            if post_done_steps >= 100:  # 2.0s post-mission bolt-upright proof
                break

    if ext_renderer is not None:
        ext_renderer.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = out_dir / "w11_kitchen_g1_traj.npz"
    np.savez_compressed(
        traj_path,
        fps=np.array([25.0], dtype=np.float32),
        body_names=np.array(agent.robot_body_names),
        body_pos=np.stack(body_pos_log, axis=0),
        body_quat=np.stack(body_quat_log, axis=0),
        box_pos=np.stack(box_pos_log, axis=0),
        box_quat=np.stack(box_quat_log, axis=0),
        prep_table_pos=KITCHEN_TA_POS.astype(np.float32),
        prep_table_yaw=np.array([KITCHEN_TA_YAW], dtype=np.float32),
        dining_goal_xy=KITCHEN_GOAL_B_XY.astype(np.float32),
        labels=np.array(label_log),
    )

    if render_media and frames:
        imageio.mimsave(str(out_dir / "w11_kitchen_mujoco_dualview.mp4"), frames, fps=25, macro_block_size=None)
        gif_f = [np.asarray(Image.fromarray(f).resize((560, 305), Image.Resampling.LANCZOS)) for f in frames[::3]]
        imageio.mimsave(str(out_dir / "w11_kitchen_mujoco_dualview.gif"), gif_f, fps=10, loop=0)
        while len(shots) < 6:
            shots.append((f"Frame {len(shots)+1}", frames[min(len(frames) - 1, int(len(frames) * len(shots) / 6))]))
        fig, axes = plt.subplots(2, 3, figsize=(16.5, 7.6), dpi=130)
        fig.patch.set_facecolor("#0f172a")
        for ax, (cap, fr) in zip(axes.flat, shots[:6]):
            ax.imshow(fr); ax.set_title(cap, color="#e2e8f0", fontsize=11, fontweight="bold", pad=4); ax.axis("off")
        fig.suptitle("Week 11 Real Blender Kitchen (AI043_001): LLM Task-Graph + 160° Fisheye + 50Hz Omni-NSM", color="#4ade80", fontsize=13, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(str(out_dir / "w11_kitchen_mujoco_filmstrip.png"), facecolor=fig.get_facecolor())
        plt.close(fig)

    final_box_xy = data.qpos[30:32]
    final_box_z = float(data.qpos[32])
    err_cm = float(np.linalg.norm(final_box_xy - KITCHEN_GOAL_B_XY)) * 100.0
    on_oak_table = (BOX_REST_Z - 0.03 <= final_box_z <= BOX_REST_Z + 0.07) and (err_cm < 30.0)
    summary = {
        "scene": "AI043_001_Blender.blend",
        "prompt": prompt,
        "llm_backend": tg.backend,
        "task_graph_nodes": [n.label for n in tg.nodes],
        "camera_fov_deg": 160.0,
        "both_hands_visible": bool(agent.last_safety.get("both_hands_visible", False)),
        "survived": not fell,
        "post_mission_upright_s": round(post_done_steps * 0.02, 2),
        "placed_on_oak_dining_table": bool(on_oak_table),
        "final_placement_err_cm": round(err_cm, 2),
        "final_pelvis_z_m": round(float(data.qpos[2]), 3),
        "recorded_frames_25fps": len(body_pos_log),
        "duration_s": round(len(body_pos_log) / 25.0, 2),
    }
    (out_dir / "w11_kitchen_eval.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    agent.close()
    return summary, traj_path


def run_interactive_kitchen_viewer(
    model: mujoco.MjModel,
    ctrl: OmniNSMController,
    llm_backend: str = "auto",
    init_prompt: str | None = None,
) -> None:
    import mujoco.viewer as mj_viewer

    agent = BlenderKitchenEmbodiedAgent(model, ctrl, llm_backend=llm_backend, use_siglip=False)
    data = mujoco.MjData(model)
    agent.setup_kitchen(data, start_dist_a=1.25)
    if init_prompt:
        tg = agent.set_instruction(init_prompt, data)
        print(f"  [Kitchen LLM | {tg.backend}] 初始规划 {len(tg.nodes)} 步: {[n.label for n in tg.nodes]}", flush=True)

    cmd_q: queue.Queue[str] = queue.Queue()
    stop_ev = threading.Event()

    def _stdin_loop() -> None:
        print(
            f"\n=== Week 11: Real Blender Kitchen (AI043_001) Interactive Viewer (Brain: {agent.planner.active_backend}) ===\n"
            "  机器人已在真实北欧厨房地板稳态直立待命（160° 鱼眼相机在线，按 '[' / ']' 可切室内摄影机/鱼眼视角）:\n"
            "    示例1: 先挥挥手打招呼，然后把边桌上的木箱搬到橡木餐桌上放稳，最后打一段太极\n"
            "    示例2: 把储物箱搬到大餐桌上，然后深蹲一次\n"
            "    输入 'reset' 重置厨房，'quit' 退出。\n",
            flush=True,
        )
        while not stop_ev.is_set():
            line = sys.stdin.readline()
            if not line:
                break
            cmd_q.put(line.strip())

    threading.Thread(target=_stdin_loop, daemon=True).start()
    step_i = 0
    try:
        with mj_viewer.launch_passive(model, data) as v:
            v.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            v.cam.fixedcamid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "kitchen_studio_cam")
            while v.is_running():
                t0 = time.perf_counter()
                while not cmd_q.empty():
                    raw = cmd_q.get_nowait()
                    if not raw:
                        continue
                    if raw.lower() in ("quit", "exit"):
                        stop_ev.set(); return
                    if raw.lower() == "reset":
                        agent.setup_kitchen(data, start_dist_a=1.25)
                        print("  [Kitchen] 厨房场景已重置（稳态直立待命）。", flush=True)
                        continue
                    tg = agent.set_instruction(raw, data)
                    print(f"  [Kitchen LLM | {tg.backend} | {tg.latency_ms:.0f}ms] {tg.intent_summary} -> {[n.label for n in tg.nodes]}", flush=True)
                agent.step(data, step_i, capture_fisheye=False)
                step_i += 1
                for _ in range(4):
                    mujoco.mj_step(model, data)
                v.sync()
                rem = 0.02 - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)
    finally:
        stop_ev.set()
        agent.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Week 11 Real Blender Kitchen Interactive Embodied AI Simulator")
    p.add_argument("--mjcf", type=str, default=str(REPO_ROOT / "assets_robots/g1_description/g1_23dof.xml"))
    p.add_argument("--onnx", type=str, default=str(REPO_ROOT / "checkpoints/g1_23dof_omni_nsm_v5_mjwarp.onnx"))
    p.add_argument("--kitchen_assets", type=str, default=str(REPO_ROOT / "assets_kitchen"))
    p.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "assets"))
    p.add_argument("--llm_backend", type=str, default="auto", choices=["auto", "local_qwen", "api", "rule"])
    p.add_argument("--prompt", type=str, default="把边桌上的木箱搬到橡木餐桌上放稳，然后挥挥手打招呼，最后打一段太极")
    p.add_argument("--viewer", action="store_true", help="Launch live macOS mjpython 3D viewer in the real Blender kitchen")
    p.add_argument("--no_media", action="store_true")
    p.add_argument("--export_blend", type=str, default=None, help="Output linked .blend path (e.g. /Users/.../AI043_001_G1_Interactive.blend)")
    p.add_argument("--source_blend", type=str, default=str(Path.home() / "Downloads/AI43_001/AI043_001_Blender.blend"))
    args = p.parse_args()

    mjcf_path = Path(args.mjcf)
    if not mjcf_path.exists():
        alt = Path.home() / "Documents/OmniEmbodiedAISimulation/assets_robots/g1_description/g1_23dof.xml"
        if alt.exists():
            mjcf_path = alt

    model, _ = build_g1_blender_kitchen_mjcf_model(str(mjcf_path), args.kitchen_assets, visual_studio=True)
    ctrl = OmniNSMController(model, omni_onnx_path=args.onnx)

    if args.viewer:
        run_interactive_kitchen_viewer(model, ctrl, llm_backend=args.llm_backend, init_prompt=None)
        return

    summary, traj_path = run_kitchen_demo_and_record(
        model,
        ctrl,
        Path(args.out_dir),
        prompt=args.prompt,
        llm_backend=args.llm_backend,
        render_media=not args.no_media,
    )
    print("\n=== WEEK 11 BLENDER KITCHEN SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    if args.export_blend:
        blender_bin = "/Applications/Blender.app/Contents/MacOS/Blender"
        bake_script = str(REPO_ROOT / "sim/blender_kitchen_bake.py")
        cmd = [
            blender_bin, "--background", "--python", bake_script, "--",
            "--source_blend", args.source_blend,
            "--traj_npz", str(traj_path),
            "--g1_mjcf", str(mjcf_path),
            "--out_blend", args.export_blend,
            "--render_dir", str(Path(args.out_dir)),
        ]
        print(f"\n=== Baking 50 Hz Trajectory into Linked Blender Project: {args.export_blend} ===", flush=True)
        subprocess.run(cmd, check=False)
        out_b = Path(args.export_blend)
        assert out_b.exists() and out_b.stat().st_size > 100_000, f"Blender export failed: {out_b}"
        meta_p = Path(args.out_dir) / "_blender_render_meta.json"
        if meta_p.exists():
            meta = json.loads(meta_p.read_text())
            fig, axes = plt.subplots(2, 3, figsize=(16.5, 7.6), dpi=130)
            fig.patch.set_facecolor("#0f172a")
            for ax, (fp, cap) in zip(axes.flat, meta["frames"][:6]):
                ax.imshow(np.asarray(Image.open(fp)))
                ax.set_title(cap, color="#e2e8f0", fontsize=11, fontweight="bold", pad=4)
                ax.axis("off")
                Path(fp).unlink(missing_ok=True)
            fig.suptitle("Week 11 Real Blender 4.5 EEVEE Next Studio Renders: Unitree G1 Interacting Inside AI043_001 Kitchen", color="#38bdf8", fontsize=13, fontweight="bold", y=0.98)
            plt.tight_layout(rect=[0, 0, 1, 0.94])
            fig.savefig(str(Path(args.out_dir) / "w11_blender_eevee_filmstrip.png"), facecolor=fig.get_facecolor())
            plt.close(fig)
            meta_p.unlink(missing_ok=True)
            print("Saved assets/w11_blender_eevee_filmstrip.png OK!", flush=True)


if __name__ == "__main__":
    main()
