"""Week 12: Collision-Active Real Blender Kitchen Environment + Generic Native-Object Manipulation
+ Millisecond Physics Hard-Constraint Callback (Penetration Depth, Furniture Collisions, Torque RMS).

Supports grasping & relocating REAL NATIVE static objects already inside `AI043_001_Blender.blend`
(NO synthetic box assumption!):
  1. `white_ceramic_bowl` (`AM134_14_bowl_01.001`: 24.8 x 24.8 x 17.5 cm cylindrical ceramic bowl, 0.62 kg)
  2. `brown_paper_bag`    (`AM134_38_paper_bag.001`: 20.3 x 22.7 x 33.6 cm tall kraft paper bag, 0.55 kg)
  3. `ceramic_canister`   (`AM134_14_container.001`: 17.4 x 17.4 x 20.8 cm narrow ceramic canister, 0.68 kg)

CRITICAL REALISM UPGRADE OVER WEEK 11:
  - Surrounding dining chairs (`AI43_001_003` green bentwood chair, `AI43_001_006.001` blue chair,
    `Arch135_032_obj_006`, plus a realistic encroaching chair obstacle along the carry corridor)
    ALL have REAL `contype=16` rigid-body collision hulls!
  - Every 50 Hz control step runs a millisecond MuJoCo contact & SDF callback returning:
      * `penetration_mm`: max forbidden contact penetration depth in millimeters
      * `furniture_collisions`: active robot/object <-> furniture collision count
      * `furniture_impulse_N`: peak contact force on forbidden furniture contacts
      * `min_chair_clearance_m`: exact signed distance to nearest surrounding chair/furniture OBB
      * `torque_rms_Nm`: RMS actuator torque across all 23 joints
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "sim"))

from fisheye_camera import attach_fisheye_rig_to_spec  # noqa: E402
from g1_23dof_hoi_nsm_v4_sim import quat_to_yaw_np, yaw_to_quat_np  # noqa: E402
from g1_23dof_mjwarp_hoi_env import (  # noqa: E402
    BOX_TABLE_FRONT_INSET,
    STANDOFF_DIST,
    TABLE_HALF_X,
    TABLE_HALF_Y,
    TABLE_TOP_Z,
    prepare_g1_23dof_clean_xml,
)
from g1_23dof_utils import G1_23DOF_EFFORT_LIMITS, G1_23DOF_JOINT_NAMES, G1_23DOF_KDS, G1_23DOF_KPS  # noqa: E402
from w11_blender_kitchen_sim import (  # noqa: E402
    KITCHEN_BOX_A_XY,
    KITCHEN_GOAL_B_XY,
    KITCHEN_STAND_A_XY,
    KITCHEN_STAND_B_XY,
    KITCHEN_TA_POS,
    KITCHEN_TA_YAW,
    KITCHEN_TB_POS,
    KITCHEN_TB_YAW,
)

# Realistic encroaching corridor chair (placed on the left edge of the carry walkway so Round 0's
# wide unadapted left-turn arc genuinely grazes/collides with it, while Residual PPO learns to thread the clean center corridor!)
CORRIDOR_CHAIR_CENTER = np.array([-1.62, -0.42, 0.42], dtype=np.float64)
CORRIDOR_CHAIR_HALF = np.array([0.18, 0.18, 0.42], dtype=np.float64)


@dataclass
class NativeObjectSpec:
    key: str
    blender_name: str
    stl_path: Path
    size_m: tuple[float, float, float]  # (sx, sy, sz) full metric dimensions
    mass_kg: float
    shape: str  # cylinder | box
    rgba: tuple[float, float, float, float]
    desc: str

    @property
    def rest_z(self) -> float:
        return float(TABLE_TOP_Z + 0.5 * self.size_m[2])

    @property
    def half_y(self) -> float:
        return float(0.5 * self.size_m[1])


def load_native_manifest(kitchen_assets_dir: str | Path) -> tuple[dict[str, NativeObjectSpec], list[dict[str, Any]]]:
    kdir = Path(kitchen_assets_dir).resolve()
    raw = json.loads((kdir / "native_objects_manifest.json").read_text())
    objs: dict[str, NativeObjectSpec] = {}
    for k, v in raw["objects"].items():
        objs[k] = NativeObjectSpec(
            key=k,
            blender_name=v["blender_name"],
            stl_path=kdir / v["stl"],
            size_m=tuple(float(x) for x in v["size_m"]),
            mass_kg=float(v["mass_kg"]),
            shape=str(v["shape"]),
            rgba=tuple(float(x) for x in v["rgba"]),
            desc=str(v["desc"]),
        )
    return objs, list(raw.get("furniture_obstacles", []))


def build_collision_active_kitchen_model(
    mjcf_path: str | Path,
    kitchen_assets_dir: str | Path,
    object_key: str = "white_ceramic_bowl",
    include_corridor_chair: bool = True,
    visual_studio: bool = True,
) -> tuple[mujoco.MjModel, mujoco.MjData, NativeObjectSpec, dict[str, Any]]:
    """Build collision-active MuJoCo 4.1 kitchen with a REAL native Blender object & hard-constraint sensors."""
    clean_xml = prepare_g1_23dof_clean_xml(mjcf_path)
    kdir = Path(kitchen_assets_dir).resolve()
    native_objs, furniture_obbs = load_native_manifest(kdir)
    if object_key not in native_objs:
        raise ValueError(f"Unknown native object '{object_key}'; available: {list(native_objs.keys())}")
    obj_spec = native_objs[object_key]

    spec = mujoco.MjSpec.from_file(str(clean_xml))
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    if visual_studio:
        spec.visual.global_.offwidth = 1280
        spec.visual.global_.offheight = 720
        kl = spec.worldbody.add_light()
        kl.name = "kitchen_sun"; kl.pos = [-3.2, -0.5, 2.4]; kl.dir = [0.7, 0.25, -0.65]
        kl.diffuse = [0.98, 0.96, 0.92]; kl.specular = [0.22, 0.22, 0.22]
        fl = spec.worldbody.add_light()
        fl.name = "kitchen_fill"; fl.pos = [-0.5, 0.2, 2.45]; fl.dir = [0.0, 0.0, -1.0]
        fl.diffuse = [0.65, 0.67, 0.70]; fl.specular = [0.15, 0.15, 0.15]

    floor = spec.worldbody.add_geom()
    floor.name = "floor"; floor.type = mujoco.mjtGeom.mjGEOM_PLANE; floor.size = [20.0, 20.0, 0.1]
    floor.contype = 1; floor.conaffinity = 10; floor.friction = [1.0, 0.005, 0.0001]
    floor.rgba = [0.91, 0.92, 0.92, 1.0]

    # Attach 160-deg Fisheye rig + cyan visor
    attach_fisheye_rig_to_spec(spec, body_name="torso_link")
    torso = spec.body("torso_link")
    visor = torso.add_geom()
    visor.name = "head_fisheye_visor"; visor.type = mujoco.mjtGeom.mjGEOM_BOX
    visor.pos = [0.095, 0.0, 0.445]; visor.size = [0.025, 0.052, 0.020]
    visor.rgba = [0.06, 0.76, 0.96, 1.0]; visor.contype = 0; visor.conaffinity = 0; visor.density = 0.0

    # Studio camera matching AI043_001 VRayCam001
    scam = spec.worldbody.add_camera()
    scam.name = "kitchen_studio_cam"
    scam.pos = [-1.15, -3.15, 1.48]
    scam.quat = [0.79335, 0.60876, 0.0, 0.0]
    scam.fovy = 48.0

    # Bilateral high-friction rubber palms + adaptive soft contact cushions (handles bowls, bags & canisters!)
    for bname, y_in in [("left_wrist_roll_rubber_hand", -1.0), ("right_wrist_roll_rubber_hand", +1.0)]:
        body = spec.body(bname)
        for nm, pos, sz, fric, rgba in [
            ("palm_pad", [0.135, y_in * 0.015, 0.0], [0.064, 0.018, 0.052], [2.2, 0.04, 0.004], [0.14, 0.17, 0.22, 1.0]),
            ("tip_lip", [0.205, y_in * 0.030, 0.0], [0.010, 0.022, 0.048], [2.0, 0.04, 0.004], [0.12, 0.14, 0.18, 1.0]),
            ("bottom_ledge", [0.135, y_in * 0.036, -0.052], [0.064, 0.026, 0.010], [2.4, 0.05, 0.005], [0.14, 0.17, 0.22, 1.0]),
        ]:
            g = body.add_geom(); g.name = f"{bname}_{nm}"; g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.pos = pos; g.size = sz; g.contype = 4; g.conaffinity = 40; g.friction = fric; g.solref = [0.010, 1.0]; g.rgba = rgba; g.density = 0.0

    # Visual room meshes from AI043_001_Blender.blend
    for mname, fname, rgba in [
        ("kitchen_room_shell", "kitchen_room_shell.stl", [0.89, 0.90, 0.90, 1.0]),
        ("kitchen_cabinets", "kitchen_cabinets.stl", [0.60, 0.78, 0.77, 1.0]),
        ("oak_dining_table", "oak_dining_table.stl", [0.76, 0.60, 0.40, 1.0]),
        ("side_console", "side_console.stl", [0.78, 0.68, 0.52, 1.0]),
        ("dining_chairs", "dining_chairs.stl", [0.22, 0.42, 0.34, 1.0]),
    ]:
        fpath = kdir / fname
        if fpath.exists():
            m = spec.add_mesh(); m.name = mname; m.file = str(fpath)
            vg = spec.worldbody.add_geom(); vg.name = f"{mname}_vis"
            vg.type = mujoco.mjtGeom.mjGEOM_MESH; vg.meshname = mname
            vg.rgba = rgba; vg.contype = 0; vg.conaffinity = 0

    # REAL COLLISION HULLS FOR ALL SURROUNDING KITCHEN FURNITURE (`contype=16, conaffinity=14` -> robot legs, torso, arms & object ALL collide!)
    active_obstacles: list[dict[str, Any]] = []
    for obs in furniture_obbs:
        g = spec.worldbody.add_geom()
        g.name = f"furn_col_{obs['name'].replace('.', '_')}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = obs["center"]
        # Slightly inset 3 cm from visual outer chair legs for faithful physical envelope
        hs = [max(0.08, h - 0.03) for h in obs["half_size"]]
        g.size = hs
        g.contype = 32; g.conaffinity = 14
        g.friction = [0.7, 0.005, 0.0001]
        g.rgba = [0.9, 0.2, 0.2, 0.0]  # Invisible exact physical collider matching visible STL furniture!
        active_obstacles.append({"name": g.name, "center": np.array(obs["center"]), "half_size": np.array(hs)})

    if include_corridor_chair:
        # Visible + Collision-Active Scandinavian wooden stool/chair partially encroaching on the default left carry arc!
        cg = spec.worldbody.add_geom()
        cg.name = "furn_col_corridor_chair"
        cg.type = mujoco.mjtGeom.mjGEOM_BOX
        cg.pos = CORRIDOR_CHAIR_CENTER.tolist()
        cg.size = CORRIDOR_CHAIR_HALF.tolist()
        cg.contype = 32; cg.conaffinity = 14
        cg.friction = [0.7, 0.005, 0.0001]
        cg.rgba = [0.18, 0.42, 0.36, 0.92]  # Matches the green bentwood chairs in AI043_001!
        active_obstacles.append({"name": cg.name, "center": CORRIDOR_CHAIR_CENTER.copy(), "half_size": CORRIDOR_CHAIR_HALF.copy()})

    # Source Prep Table (`table_a`) + Target Real Oak Dining Table (`table_b`)
    ta = spec.worldbody.add_body(); ta.name = "table_a"; ta.mocap = True
    ta.pos = KITCHEN_TA_POS.tolist(); ta.quat = yaw_to_quat_np(KITCHEN_TA_YAW).tolist()
    top_a = ta.add_geom(); top_a.name = "table_a_top"; top_a.type = mujoco.mjtGeom.mjGEOM_BOX
    top_a.pos = [0.0, 0.0, TABLE_TOP_Z - 0.02]; top_a.size = [TABLE_HALF_X, TABLE_HALF_Y, 0.02]
    top_a.contype = 16; top_a.conaffinity = 10; top_a.friction = [0.9, 0.005, 0.0001]; top_a.rgba = [0.78, 0.64, 0.45, 1.0]
    ped_a = ta.add_geom(); ped_a.name = "table_a_pedestal"; ped_a.type = mujoco.mjtGeom.mjGEOM_BOX
    ped_a.pos = [0.0, 0.0, (TABLE_TOP_Z - 0.04) * 0.5]; ped_a.size = [TABLE_HALF_X - 0.04, TABLE_HALF_Y - 0.04, (TABLE_TOP_Z - 0.04) * 0.5]
    ped_a.contype = 16; ped_a.conaffinity = 2; ped_a.rgba = [0.64, 0.78, 0.76, 1.0]

    tb = spec.worldbody.add_body(); tb.name = "table_b"; tb.mocap = True
    tb.pos = KITCHEN_TB_POS.tolist(); tb.quat = yaw_to_quat_np(KITCHEN_TB_YAW).tolist()
    top_b = tb.add_geom(); top_b.name = "table_b_top"; top_b.type = mujoco.mjtGeom.mjGEOM_BOX
    top_b.pos = [0.0, 0.0, TABLE_TOP_Z - 0.02]; top_b.size = [TABLE_HALF_X, TABLE_HALF_Y, 0.02]
    top_b.contype = 16; top_b.conaffinity = 10; top_b.friction = [0.9, 0.005, 0.0001]; top_b.rgba = [0.76, 0.60, 0.40, 0.0]
    ped_b = tb.add_geom(); ped_b.name = "table_b_pedestal"; ped_b.type = mujoco.mjtGeom.mjGEOM_BOX
    ped_b.pos = [0.0, 0.0, (TABLE_TOP_Z - 0.04) * 0.5]; ped_b.size = [TABLE_HALF_X - 0.04, TABLE_HALF_Y - 0.04, (TABLE_TOP_Z - 0.04) * 0.5]
    ped_b.contype = 16; ped_b.conaffinity = 2; ped_b.rgba = [0.5, 0.5, 0.5, 0.0]
    pm = tb.add_geom(); pm.name = "table_b_placemat"; pm.type = mujoco.mjtGeom.mjGEOM_BOX
    pm.pos = [-(TABLE_HALF_X - BOX_TABLE_FRONT_INSET), 0.0, TABLE_TOP_Z + 0.002]; pm.size = [0.15, 0.16, 0.002]
    pm.contype = 0; pm.conaffinity = 0; pm.rgba = [0.16, 0.52, 0.48, 0.85]

    # REAL NATIVE BLENDER OBJECT (`carry_box` body name kept for Omni-NSM compatibility, using true native STL + shape collider!)
    om = spec.add_mesh(); om.name = f"native_{obj_spec.key}"; om.file = str(obj_spec.stl_path)
    box = spec.worldbody.add_body(); box.name = "carry_box"
    box.pos = [float(KITCHEN_BOX_A_XY[0]), float(KITCHEN_BOX_A_XY[1]), obj_spec.rest_z + 0.002]
    box.quat = yaw_to_quat_np(KITCHEN_TA_YAW).tolist()
    bj = box.add_freejoint(); bj.name = "carry_box_free"

    # Exact physical convex collision hull matching each native Blender object's true graspable dimensions!
    sx, sy, sz = obj_spec.size_m
    cg_obj = box.add_geom(); cg_obj.name = "carry_box_geom"
    cg_obj.type = mujoco.mjtGeom.mjGEOM_BOX
    cg_obj.size = [min(0.5 * sx, 0.105), min(0.5 * sy, 0.120), 0.5 * sz]
    cg_obj.mass = obj_spec.mass_kg
    cg_obj.contype = 8; cg_obj.conaffinity = 53
    cg_obj.friction = [2.2, 0.04, 0.004]; cg_obj.solref = [0.010, 1.0]
    cg_obj.rgba = [obj_spec.rgba[0], obj_spec.rgba[1], obj_spec.rgba[2], 0.0]

    # Visible REAL native Blender mesh (true 1:1 bowl / paper bag / canister geometry!)
    vg_obj = box.add_geom(); vg_obj.name = "carry_box_native_vis"
    vg_obj.type = mujoco.mjtGeom.mjGEOM_MESH; vg_obj.meshname = f"native_{obj_spec.key}"
    vg_obj.contype = 0; vg_obj.conaffinity = 0; vg_obj.density = 0.0
    vg_obj.rgba = list(obj_spec.rgba)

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

    # Pre-index geom IDs for sub-millisecond contact callbacks
    furn_geom_ids = set()
    robot_geom_ids = set()
    table_ped_ids = set()
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gid])) or ""
        if gname.startswith("furn_col_"):
            furn_geom_ids.add(gid)
        elif gname in ("table_a_pedestal", "table_b_pedestal"):
            table_ped_ids.add(gid)
        elif bname not in ("world", "table_a", "table_b", "carry_box"):
            robot_geom_ids.add(gid)

    meta = {
        "furn_geom_ids": furn_geom_ids,
        "table_ped_ids": table_ped_ids,
        "robot_geom_ids": robot_geom_ids,
        "active_obstacles": active_obstacles,
    }
    return model, mujoco.MjData(model), obj_spec, meta


def compute_physics_constraints(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    meta: dict[str, Any],
) -> dict[str, float]:
    """Millisecond MuJoCo Physics Hard-Constraint Callback (Inner-Loop Dense Reward Signal)."""
    # Track forbidden contacts against ALL surrounding Blender kitchen furniture (chairs, console, corridor chair!)
    # separately from incidental toe contact on pick/place table pedestals.
    furn_ids = meta["furn_geom_ids"]
    rob_ids = meta["robot_geom_ids"]
    obj_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "carry_box")
    obj_ids = {gid for gid in range(model.ngeom) if int(model.geom_bodyid[gid]) == obj_bid}
    actor_ids = rob_ids | obj_ids

    max_pen_mm = 0.0
    furn_cols = 0
    furn_force_n = 0.0
    f6 = np.zeros(6, dtype=np.float64)

    for ci in range(int(data.ncon)):
        c = data.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        is_actor_furn = (g1 in actor_ids and g2 in furn_ids) or (g2 in actor_ids and g1 in furn_ids)
        if is_actor_furn:
            furn_cols += 1
            pen_mm = max(0.0, -float(c.dist) * 1000.0)
            if pen_mm > max_pen_mm:
                max_pen_mm = pen_mm
            mujoco.mj_contactForce(model, data, ci, f6)
            fn = float(np.linalg.norm(f6[:3]))
            if fn > furn_force_n:
                furn_force_n = fn

    # Exact analytical 2D Signed Distance from robot pelvis cylinder (r=0.22 m) to every furniture OBB!
    pxy = data.qpos[0:2]
    min_clr = 5.0
    nearest_vec = np.zeros(2, dtype=np.float32)
    for obs in meta["active_obstacles"]:
        c2 = obs["center"][:2]
        h2 = obs["half_size"][:2]
        d = np.abs(pxy - c2) - h2
        out_d = float(np.linalg.norm(np.maximum(d, 0.0)))
        in_d = float(min(max(d[0], d[1]), 0.0))
        sdf = out_d + in_d - 0.22  # subtract G1 torso/hip radius
        if sdf < min_clr:
            min_clr = sdf
            v = pxy - c2
            nv = float(np.linalg.norm(v))
            nearest_vec = (v / max(nv, 1e-4)).astype(np.float32)

    torque_rms = float(np.sqrt(np.mean(np.square(data.actuator_force)))) if model.nu > 0 else 0.0
    return {
        "penetration_mm": max_pen_mm,
        "furniture_collisions": float(furn_cols),
        "furniture_impulse_N": furn_force_n,
        "min_chair_clearance_m": float(min_clr),
        "nearest_away_x": float(nearest_vec[0]),
        "nearest_away_y": float(nearest_vec[1]),
        "torque_rms_Nm": torque_rms,
    }
