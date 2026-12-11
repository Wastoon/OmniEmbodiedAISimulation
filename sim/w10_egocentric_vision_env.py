"""Week 10: Egocentric Head RGB-D Vision Multi-Distractor Room MJCF for Unitree G1 23-DoF.

Mounts a real pinhole RGB-D camera (`head_rgbd_cam`, 320x240, fovy=68 deg, pitched -26 deg)
on G1's upper torso/head mount inside a randomized multi-distractor room sharing 100%
bit-for-bit identical contact/PD physics with our verified Week 8 v5 Omni-NSM:
  - Source Table (`table_a`) holding the target physical 0.65 kg Red Box PLUS a colored
    distractor box (`distractor_box`, Yellow) on an adjacent distractor table (`table_d`);
  - Two distinct colored target platforms (`table_b` Green, `table_c` Blue) whose left/right
    positions, angles, and distances are randomized every trial!
  - ZERO oracle coordinates are ever passed to the perception or planning modules at inference!
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))

from g1_23dof_mjwarp_hoi_env import (  # noqa: E402
    BOX_HALF_X,
    BOX_HALF_Y,
    BOX_HALF_Z,
    BOX_REST_Z,
    BOX_TABLE_FRONT_INSET,
    TABLE_HALF_X,
    TABLE_HALF_Y,
    TABLE_TOP_Z,
    prepare_g1_23dof_clean_xml,
)
from g1_23dof_utils import G1_23DOF_EFFORT_LIMITS, G1_23DOF_JOINT_NAMES, G1_23DOF_KDS, G1_23DOF_KPS  # noqa: E402
sys.path.insert(0, str(REPO_ROOT / "sim"))
from fisheye_camera import attach_fisheye_rig_to_spec  # noqa: E402

HEAD_CAM_NAME = "head_rgbd_cam"
HEAD_CAM_W = 320
HEAD_CAM_H = 240
HEAD_CAM_FOVY = 68.0


def build_g1_w10_egocentric_mjcf_model(
    mjcf_path: str | Path,
    visual_studio: bool = True,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Build Unitree G1 23-DoF MJCF with Egocentric Head RGB-D Camera + Multi-Distractor Room."""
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
        tex.rgb1 = [0.24, 0.28, 0.35]; tex.rgb2 = [0.32, 0.37, 0.45]; tex.width = 512; tex.height = 512
        mat = spec.add_material(); mat.name = "grid_mat"
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid_tex"; mat.texrepeat = [32.0, 32.0]; mat.reflectance = 0.08
        kl = spec.worldbody.add_light(); kl.name = "studio_key"; kl.pos = [3.0, -3.0, 5.0]; kl.dir = [-0.4, 0.4, -1.0]; kl.diffuse = [0.95, 0.95, 0.95]; kl.specular = [0.25, 0.25, 0.25]
        fl = spec.worldbody.add_light(); fl.name = "studio_fill"; fl.pos = [-2.5, 2.5, 4.0]; fl.dir = [0.4, -0.4, -1.0]; fl.diffuse = [0.48, 0.50, 0.56]

    # Floor (identical bitmask to Week 8 HOI!)
    floor = spec.worldbody.add_geom()
    floor.name = "floor"; floor.type = mujoco.mjtGeom.mjGEOM_PLANE; floor.size = [40.0, 40.0, 0.1]
    floor.contype = 1; floor.conaffinity = 10; floor.friction = [1.0, 0.005, 0.0001]
    if visual_studio:
        floor.material = "grid_mat"
    else:
        floor.rgba = [0.22, 0.26, 0.32, 1.0]

    # 1. Mount Egocentric Head RGB-D Pinhole Camera + 5-Face 160-deg Fisheye Rig on `torso_link`
    torso = spec.body("torso_link")
    cam = torso.add_camera()
    cam.name = HEAD_CAM_NAME
    cam.pos = [0.11, 0.0, 0.42]
    cam.quat = [0.599661, 0.37471, -0.37471, -0.599661]  # exact xyaxes [0,-1,0, 0.4384,0,0.8988] (-26 deg pitch)
    cam.fovy = HEAD_CAM_FOVY
    attach_fisheye_rig_to_spec(spec, body_name="torso_link")
    visor = torso.add_geom()
    visor.name = "head_rgbd_visor"; visor.type = mujoco.mjtGeom.mjGEOM_BOX
    visor.pos = [0.09, 0.0, 0.42]; visor.size = [0.025, 0.055, 0.018]
    visor.rgba = [0.08, 0.72, 0.96, 1.0]; visor.contype = 0; visor.conaffinity = 0; visor.density = 0.0

    # 2. Bilateral high-friction rubber palm pads + under-lip ledge (100% identical to Week 8 HOI!)
    for bname, y_in in [("left_wrist_roll_rubber_hand", -1.0), ("right_wrist_roll_rubber_hand", +1.0)]:
        body = spec.body(bname)
        for nm, pos, sz, fric, rgba in [
            ("palm_pad", [0.135, y_in * 0.015, 0.0], [0.064, 0.018, 0.052], [2.2, 0.04, 0.004], [0.14, 0.17, 0.22, 1.0]),
            ("tip_lip", [0.205, y_in * 0.030, 0.0], [0.010, 0.022, 0.048], [2.0, 0.04, 0.004], [0.12, 0.14, 0.18, 1.0]),
            ("bottom_ledge", [0.135, y_in * 0.036, -0.052], [0.064, 0.026, 0.010], [2.4, 0.05, 0.005], [0.14, 0.17, 0.22, 1.0]),
        ]:
            g = body.add_geom(); g.name = f"{bname}_{nm}"; g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.pos = pos; g.size = sz; g.contype = 4; g.conaffinity = 8; g.friction = fric; g.solref = [0.010, 1.0]; g.rgba = rgba; g.density = 0.0

    # 3. Tables (Table A neutral gray, Table B vivid Green, Table C vivid Blue, Table D distractor)
    def _add_table(name: str, pos: list[float], top_rgba: list[float]) -> None:
        tb = spec.worldbody.add_body(); tb.name = name; tb.mocap = True; tb.pos = pos
        top = tb.add_geom(); top.name = f"{name}_top"; top.type = mujoco.mjtGeom.mjGEOM_BOX
        top.pos = [0.0, 0.0, TABLE_TOP_Z - 0.02]; top.size = [TABLE_HALF_X, TABLE_HALF_Y, 0.02]
        top.contype = 16; top.conaffinity = 10; top.friction = [0.9, 0.005, 0.0001]; top.rgba = top_rgba
        ped = tb.add_geom(); ped.name = f"{name}_pedestal"; ped.type = mujoco.mjtGeom.mjGEOM_BOX
        ped.pos = [0.0, 0.0, (TABLE_TOP_Z - 0.04) * 0.5]; ped.size = [TABLE_HALF_X - 0.04, TABLE_HALF_Y - 0.04, (TABLE_TOP_Z - 0.04) * 0.5]
        ped.contype = 16; ped.conaffinity = 2; ped.rgba = [0.22, 0.25, 0.30, 1.0]

    _add_table("table_a", [1.70, 0.0, 0.0], [0.42, 0.45, 0.50, 1.0])     # Neutral gray source table
    _add_table("table_b", [2.55, 1.85, 0.0], [0.10, 0.80, 0.32, 1.0])    # Vivid Green platform
    _add_table("table_c", [2.55, -1.85, 0.0], [0.12, 0.46, 0.96, 1.0])   # Vivid Blue platform
    _add_table("table_d", [1.72, 1.15, 0.0], [0.42, 0.45, 0.50, 1.0])    # Distractor table

    # 4. Distractor Yellow Box (mocap)
    db = spec.worldbody.add_body(); db.name = "distractor_box"; db.mocap = True
    db.pos = [1.72 - (TABLE_HALF_X - BOX_TABLE_FRONT_INSET), 1.15, BOX_REST_Z + 0.002]
    dg = db.add_geom(); dg.name = "distractor_box_geom"; dg.type = mujoco.mjtGeom.mjGEOM_BOX
    dg.size = [BOX_HALF_X, BOX_HALF_Y, BOX_HALF_Z]; dg.contype = 0; dg.conaffinity = 0; dg.rgba = [0.95, 0.82, 0.10, 1.0]

    # 5. Free-body Physical 0.65 kg Target Red Box (ZERO fake welds!)
    box = spec.worldbody.add_body(); box.name = "carry_box"
    box.pos = [1.70 - (TABLE_HALF_X - BOX_TABLE_FRONT_INSET), 0.0, BOX_REST_Z + 0.002]
    bj = box.add_freejoint(); bj.name = "carry_box_free"
    bg = box.add_geom(); bg.name = "carry_box_geom"; bg.type = mujoco.mjtGeom.mjGEOM_BOX
    bg.size = [BOX_HALF_X, BOX_HALF_Y, BOX_HALF_Z]; bg.mass = 0.65
    bg.contype = 8; bg.conaffinity = 21; bg.friction = [1.8, 0.03, 0.003]; bg.solref = [0.010, 1.0]; bg.rgba = [0.94, 0.16, 0.12, 1.0]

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
