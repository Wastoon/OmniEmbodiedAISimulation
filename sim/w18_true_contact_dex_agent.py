"""Week 18 (Plan A): TRUE-CONTACT, ZERO-TELEPORTATION Unitree G1 29-DoF + Inspire 5-Finger
DexGraspAnything Scene Interaction Agent!

Root-cause fixes over Week 17:
  1. ZERO `obj.qpos` TELEPORTATION: `self.data.qpos[oq:...]` is NEVER overwritten after spawn!
     Every millimeter the object lifts, rides across the room, lowers onto the destination surface,
     and settles under gravity comes 100% from real MuJoCo 4.1.0 contact forces & friction!
  2. Two-Radius ESDF + Table-Edge Docking: keeps 0.50-0.90 m furniture clearance during transit,
     then executes precision Table-Edge Docking (`pelvis` 0.36-0.46 m from object, `clr >= 0.24 m`)
     so G1's 0.47-0.55 m arms physically reach the tabletop object with zero furniture penetration!
  3. DexGraspAnything Physics-Guided Grasp Synthesis (`sim/dexgrasp_inspire_solver.py`):
     Solves `SPF + ERF + SRF + Table-Clearance + Antipodal Force-Closure` directly on the real
     object `.stl` surface cloud -> Pre-Grasp (8.5 cm backed-off, open fingers) -> Contact pose `h*`.
  4. Whole-Body Damped Least-Squares Jacobian IK (`mujoco.mj_jacSite`) + Contact-Gated State Machine:
     Approaches along palm normal until real MuJoCo hand-object contact (`ncon > 0`, `F_n > 0`)
     is detected -> curls all Inspire fingers to squeeze -> pure-physics lift (`+16 cm` gate!) ->
     pure-physics carry -> destination docking -> IK lower until real object-table contact ->
     smooth open-finger release -> outward retract!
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
from dexgrasp_inspire_solver import (
    DexGraspSolution,
    audit_scene_grasp_affordances,
    compute_table_edge_dock,
    solve_dexgrasp_inspire,
)
from esdf_navigator import ESDFMap
from g1_23dof_omni_nsm_v5_sim import quat_to_yaw_np, wrap_angle_np, yaw_to_quat_np
from g1_23dof_sim2sim_mujoco import inv_quat_np, quat_rotate_np
from g1_23dof_utils import G1_23DOF_DEFAULT_ANGLES
from w17_g1_inspire_dex_grasp_mjwarp_env import DEX_26_JOINT_NAMES


def _rot_mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).reshape(9))
    return q


def build_true_contact_inspire_room_scene(
    g1_inspire_xml: str | Path,
    compiled_dir: str | Path,
    spawn_xy: np.ndarray,
    spawn_yaw: float,
    detach_obj_meta: dict[str, Any],
    dest_surface: dict[str, Any] | None = None,
    extra_detach_objs: list[dict[str, Any]] | None = None,
    all_surfaces_support: bool = False,
) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, Any]]:
    """Build zero-ghost MuJoCo room with exact-height object support pads & high-grip Inspire pads.

    When `extra_detach_objs` is provided (e.g. interactive multi-object mode), ALL non-overlapping
    reachable interactive objects are simultaneously instantiated as independent `freejoint` rigid
    bodies so the user can name, push, pick, carry, and place different objects in the SAME window
    without ever restarting MuJoCo!
    """
    cdir = Path(compiled_dir).resolve()
    compiled = json.loads((cdir / "compiled_scene.json").read_text())

    spec = mujoco.MjSpec.from_file(str(g1_inspire_xml))
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.iterations = 60
    spec.option.ls_iterations = 30
    # Crisp architectural studio lighting + wider offscreen framebuffer for clean interactive & offline views
    spec.visual.global_.offwidth = max(int(spec.visual.global_.offwidth), 1280)
    spec.visual.global_.offheight = max(int(spec.visual.global_.offheight), 720)
    spec.visual.headlight.ambient = [0.42, 0.42, 0.42]
    spec.visual.headlight.diffuse = [0.72, 0.70, 0.68]
    spec.visual.headlight.specular = [0.18, 0.18, 0.18]
    wb = spec.worldbody

    fl = wb.add_geom()
    fl.name = "room_floor"
    fl.type = mujoco.mjtGeom.mjGEOM_PLANE
    fl.size = [30.0, 30.0, 0.1]
    fl.pos = [0.0, 0.0, 0.0]
    fl.rgba = [0.80, 0.78, 0.74, 1.0]
    fl.contype = 1
    fl.conaffinity = 15

    # Visual static room meshes (watertight DECIMATE topology; furniture excludes interactive objects -> zero ghost!)
    for mname, fname, rgba in [
        ("room_shell_mesh", "room_shell.stl", [0.90, 0.89, 0.86, 1.0]),
        ("room_furniture_mesh", "room_furniture.stl", [0.68, 0.56, 0.45, 1.0]),
    ]:
        p = cdir / fname
        if p.exists():
            am = spec.add_mesh()
            am.name = mname
            am.file = str(p)
            vg = wb.add_geom()
            vg.name = mname.replace("_mesh", "_vis")
            vg.type = mujoco.mjtGeom.mjGEOM_MESH
            vg.meshname = mname
            vg.contype = 0
            vg.conaffinity = 0
            vg.rgba = rgba

    # Assemble deduplicated, non-overlapping list of ALL live dynamic rigid objects (primary first!)
    dyn_obj_list: list[dict[str, Any]] = [detach_obj_meta]
    dyn_ids_set: set[str] = {str(detach_obj_meta["id"])}
    for eo in (extra_detach_objs or []):
        eoid = str(eo["id"])
        if eoid in dyn_ids_set:
            continue
        ec = np.asarray(eo["center"], dtype=np.float64)
        es = np.asarray(eo["size_m"], dtype=np.float64)
        # Skip only if 3D bounding box physically overlaps an already-detached object (avoids spawn pop-out)
        overlaps = False
        for prev_o in dyn_obj_list:
            pc = np.asarray(prev_o["center"], dtype=np.float64)
            ps = np.asarray(prev_o["size_m"], dtype=np.float64)
            if (
                abs(ec[0] - pc[0]) < 0.5 * (es[0] + ps[0]) + 0.0015
                and abs(ec[1] - pc[1]) < 0.5 * (es[1] + ps[1]) + 0.0015
                and abs(ec[2] - pc[2]) < 0.5 * (es[2] + ps[2]) + 0.0015
            ):
                overlaps = True
                break
        if not overlaps:
            dyn_obj_list.append(eo)
            dyn_ids_set.add(eoid)

    # Visual-only meshes for all OTHER non-detached interactive room objects so MuJoCo viewer shows the full room!
    for idx_o, o_other in enumerate(compiled.get("interactive_objects", [])):
        if str(o_other["id"]) in dyn_ids_set:
            continue
        ostl = cdir / o_other["stl"]
        if not ostl.exists():
            continue
        om_s = spec.add_mesh()
        om_s.name = f"static_prop_mesh_{idx_o:03d}"
        om_s.file = str(ostl)
        vg_s = wb.add_geom()
        vg_s.name = f"static_prop_vis_{idx_o:03d}"
        vg_s.type = mujoco.mjtGeom.mjGEOM_MESH
        vg_s.meshname = om_s.name
        oc_s = o_other["center"]
        os_s = o_other["size_m"]
        vg_s.pos = [float(oc_s[0]), float(oc_s[1]), float(o_other["z_min"]) + 0.5 * float(os_s[2])]
        vg_s.contype = 0
        vg_s.conaffinity = 0
        vg_s.rgba = list(o_other.get("rgba", [0.75, 0.72, 0.68, 1.0]))

    # Collect all surfaces needing clean tabletop airspace & object support pads
    support_surfs: list[dict[str, Any]] = []
    seen_sids: set[str] = set()
    if dest_surface is not None:
        support_surfs.append(dest_surface)
        seen_sids.add(str(dest_surface["id"]))
    if all_surfaces_support:
        for s_it in compiled.get("surfaces", []):
            if str(s_it["id"]) not in seen_sids and s_it.get("approach", {}).get("reachable", False):
                support_surfs.append(s_it)
                seen_sids.add(str(s_it["id"]))

    # Full-scene rigid voxel colliders:
    # Preserve 100% of furniture/counter solids below the tabletop, while splitting any 2D-merged
    # upper-shelf extrusion that mistakenly sealed the open manipulation airspace above any live
    # dynamic object or reachable destination tabletop!
    added_vcols = 0
    for idx, vc in enumerate(compiled.get("voxel_colliders", [])):
        cx, cy, cz = [float(v) for v in vc["center"]]
        hx, hy, hz = [float(v) for v in vc["half_size"]]
        if hx < 0.015 or hy < 0.015 or hz < 0.02:
            continue
        skip_vc = False
        for dom in dyn_obj_list:
            dox, doy = float(dom["center"][0]), float(dom["center"][1])
            dzm = float(dom["z_min"])
            z_lo, z_hi = cz - hz, cz + hz
            if abs(cx - dox) < hx + 0.42 and abs(cy - doy) < hy + 0.42 and z_hi > dzm - 0.008:
                new_hi = dzm - 0.012
                if new_hi <= z_lo + 0.02:
                    skip_vc = True
                    break
                cz = 0.5 * (z_lo + new_hi)
                hz = 0.5 * (new_hi - z_lo)
        if skip_vc:
            continue
        for surf in support_surfs:
            dc = surf["center"]
            dh = surf["half_size"]
            dtz = float(surf["top_z"])
            if abs(cx - dc[0]) < hx + dh[0] + 0.12 and abs(cy - dc[1]) < hy + dh[1] + 0.12 and (cz + hz) > dtz - 0.008:
                new_hi = dtz - 0.012
                if new_hi <= (cz - hz) + 0.02:
                    skip_vc = True
                    break
                z_lo2 = cz - hz
                cz = 0.5 * (z_lo2 + new_hi)
                hz = 0.5 * (new_hi - z_lo2)
        if skip_vc:
            continue
        cg = wb.add_geom()
        cg.name = f"scene_vcol_{idx:03d}"
        cg.type = mujoco.mjtGeom.mjGEOM_BOX
        cg.pos = [cx, cy, cz]
        cg.size = [hx, hy, hz]
        cg.contype = 32
        cg.conaffinity = 15
        cg.rgba = [0.2, 0.5, 0.9, 0.0]
        added_vcols += 1

    # Exact-height object-only support pads (contype=1, conaffinity=8 -> ONLY supports objects, zero robot interference!)
    pad_half = 0.34 if len(dyn_obj_list) > 1 else 0.22
    for di, dom in enumerate(dyn_obj_list):
        dox, doy = float(dom["center"][0]), float(dom["center"][1])
        dzm = float(dom["z_min"])
        sp_src = wb.add_geom()
        sp_src.name = "obj_support_src" if di == 0 else f"obj_support_dyn_{di:02d}"
        sp_src.type = mujoco.mjtGeom.mjGEOM_BOX
        sp_src.pos = [dox, doy, dzm - 0.005]
        sp_src.size = [pad_half, pad_half, 0.005]
        sp_src.contype = 1
        sp_src.conaffinity = 8
        sp_src.friction = [1.0, 0.02, 0.002]
        sp_src.rgba = [0.0, 0.0, 0.0, 0.0]

    for si, surf in enumerate(support_surfs):
        dc = surf["center"]
        dh = surf["half_size"]
        dtz = float(surf["top_z"])
        sp_dst = wb.add_geom()
        sp_dst.name = "obj_support_dst" if si == 0 else f"obj_support_surf_{si:02d}"
        sp_dst.type = mujoco.mjtGeom.mjGEOM_BOX
        sp_dst.pos = [float(dc[0]), float(dc[1]), dtz - 0.005]
        sp_dst.size = [float(dh[0]) + 0.04, float(dh[1]) + 0.04, 0.005]
        sp_dst.contype = 1
        sp_dst.conaffinity = 8
        sp_dst.friction = [1.2, 0.03, 0.003]
        sp_dst.rgba = [0.0, 0.0, 0.0, 0.0]
        # Solid table-body collider under destination tabletop (`z=[0, top_z-0.02]`) so legs physically stay outside table!
        if dtz > 0.15 and float(dh[0]) > 0.08 and float(dh[1]) > 0.08:
            tb_dst = wb.add_geom()
            tb_dst.name = "dest_table_solid_body" if si == 0 else f"surf_solid_body_{si:02d}"
            tb_dst.type = mujoco.mjtGeom.mjGEOM_BOX
            tb_dst.pos = [float(dc[0]), float(dc[1]), 0.5 * (dtz - 0.02)]
            tb_dst.size = [float(dh[0]) - 0.02, float(dh[1]) - 0.02, 0.5 * (dtz - 0.02)]
            tb_dst.contype = 33
            tb_dst.conaffinity = 63
            tb_dst.rgba = [0.0, 0.0, 0.0, 0.0]

    # Instantiate EVERY live dynamic interactive object as an independent freejoint rigid body matching EXACT STL extents!
    dyn_spec_records: list[tuple[str, str, str, dict[str, Any]]] = []
    for di, dom in enumerate(dyn_obj_list):
        doid = str(dom["id"])
        dox, doy = float(dom["center"][0]), float(dom["center"][1])
        dsx, dsy, dsz = [float(v) for v in dom["size_m"]]
        dzm = float(dom["z_min"])
        bname = "carry_box" if di == 0 else f"dyn_obj_{di:02d}"
        jname = "carry_box_free" if di == 0 else f"dyn_obj_free_{di:02d}"
        gname = "carry_box_geom" if di == 0 else f"dyn_obj_geom_{di:02d}"
        box = wb.add_body()
        box.name = bname
        box.pos = [dox, doy, dzm + 0.5 * dsz + 0.001]
        bj = box.add_freejoint()
        bj.name = jname

        cg_o = box.add_geom()
        cg_o.name = gname
        aspect = max(dsx, dsy) / max(1e-4, min(dsx, dsy))
        if aspect > 1.25:
            cg_o.type = mujoco.mjtGeom.mjGEOM_BOX
            cg_o.size = [0.5 * dsx, 0.5 * dsy, 0.5 * dsz]
        else:
            cg_o.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            cg_o.size = [0.5 * min(dsx, dsy), 0.5 * dsz, 0.0]
        cg_o.mass = float(np.clip(dom.get("mass_kg", 0.22), 0.16, 0.28))
        cg_o.contype = 8
        cg_o.conaffinity = 45  # collides with support(1), Inspire hands(4), obj(8), scene_vcol(32)!
        cg_o.friction = [2.8, 0.12, 0.012]
        cg_o.solref = [0.012, 1.35]
        cg_o.solimp = [0.95, 0.995, 0.001, 0.5, 2.0]
        rgba_o = list(dom.get("rgba", [0.75, 0.72, 0.68, 1.0]))
        cg_o.rgba = [rgba_o[0], rgba_o[1], rgba_o[2], 0.0]

        stl_p = cdir / dom["stl"]
        if stl_p.exists():
            mname = "in_situ_obj_mesh" if di == 0 else f"dyn_obj_mesh_{di:02d}"
            om = spec.add_mesh()
            om.name = mname
            om.file = str(stl_p)
            vg_o = box.add_geom()
            vg_o.name = "in_situ_obj_vis" if di == 0 else f"dyn_obj_vis_{di:02d}"
            vg_o.type = mujoco.mjtGeom.mjGEOM_MESH
            vg_o.meshname = mname
            vg_o.contype = 0
            vg_o.conaffinity = 0
            vg_o.density = 0.0
            vg_o.rgba = rgba_o
        dyn_spec_records.append((doid, bname, jname, dom))

    model = spec.compile()
    # Strengthen Inspire finger actuator gains for rock-solid pure-physics force closure!
    for ai in range(model.nu):
        ji = int(model.actuator_trnid[ai, 0])
        jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, ji) or ""
        if jn.startswith("L_") or jn.startswith("R_"):
            model.actuator_gainprm[ai, 0] = 42.0
            model.actuator_biasprm[ai, 1] = -42.0
            model.actuator_biasprm[ai, 2] = -2.2
        elif "wrist" in jn:
            model.actuator_gainprm[ai, 0] = 65.0
            model.actuator_biasprm[ai, 1] = -65.0
            model.actuator_biasprm[ai, 2] = -3.5
        elif "shoulder" in jn or "elbow" in jn:
            model.actuator_gainprm[ai, 0] = 110.0
            model.actuator_biasprm[ai, 1] = -110.0
            model.actuator_biasprm[ai, 2] = -6.0

    # Boost silicone finger pad friction & stiffness slightly for reliable zero-slip contact
    for gid in range(model.ngeom):
        gn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if gn.endswith("_palm_col") or gn.endswith("_pad_col") or gn.endswith("_tip_col"):
            model.geom_friction[gid] = [3.0, 0.12, 0.012]
            model.geom_solref[gid] = [0.012, 1.35]
            model.geom_solimp[gid] = [0.95, 0.995, 0.001, 0.5, 2.0]

    data = mujoco.MjData(model)

    jname_to_qpos, jname_to_qvel, jname_to_act = {}, {}, {}
    for ji in range(model.njnt):
        jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, ji)
        if jn and model.jnt_type[ji] == mujoco.mjtJoint.mjJNT_HINGE:
            jname_to_qpos[jn] = int(model.jnt_qposadr[ji])
            jname_to_qvel[jn] = int(model.jnt_dofadr[ji])
    for ai in range(model.nu):
        ji = int(model.actuator_trnid[ai, 0])
        jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, ji)
        if jn:
            jname_to_act[jn] = ai

    model.dof_damping[:6] = 0.0
    model.dof_armature[:6] = 0.0

    dyn_objects: dict[str, dict[str, Any]] = {}
    bid_to_dyn_id: dict[int, str] = {}
    for doid, bname, jname, dom in dyn_spec_records:
        djid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        dqadr = int(model.jnt_qposadr[djid])
        dvadr = int(model.jnt_dofadr[djid])
        dbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        model.dof_damping[dvadr : dvadr + 6] = 0.0
        model.dof_armature[dvadr : dvadr + 6] = 0.0
        dyn_objects[doid] = {
            "id": doid,
            "body_name": bname,
            "joint_name": jname,
            "bid": dbid,
            "qadr": dqadr,
            "vadr": dvadr,
            "geom_ids": set(),
            "meta": dom,
        }
        bid_to_dyn_id[dbid] = doid

    prim_dyn = dyn_objects[str(detach_obj_meta["id"])]
    obj_qadr, obj_vadr, obj_bid = prim_dyn["qadr"], prim_dyn["vadr"], prim_dyn["bid"]

    scene_vcol_ids, robot_geom_ids, hand_geom_ids, support_geom_ids = set(), set(), set(), set()
    all_dyn_geom_ids: set[int] = set()
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        bid = int(model.geom_bodyid[gid])
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if gname.startswith("scene_vcol_"):
            scene_vcol_ids.add(gid)
        elif gname.startswith("obj_support_"):
            support_geom_ids.add(gid)
        elif bid in bid_to_dyn_id:
            dyn_objects[bid_to_dyn_id[bid]]["geom_ids"].add(gid)
            all_dyn_geom_ids.add(gid)
        elif bname != "world":
            robot_geom_ids.add(gid)
            if bname.startswith("L_") or bname.startswith("R_"):
                hand_geom_ids.add(gid)
    obj_geom_ids = set(prim_dyn["geom_ids"])

    meta = {
        "compiled": compiled,
        "jname_to_qpos": jname_to_qpos,
        "jname_to_qvel": jname_to_qvel,
        "jname_to_act": jname_to_act,
        "obj_qadr": obj_qadr,
        "obj_vadr": obj_vadr,
        "obj_bid": obj_bid,
        "dyn_objects": dyn_objects,
        "all_dyn_geom_ids": all_dyn_geom_ids,
        "scene_vcol_ids": scene_vcol_ids,
        "support_geom_ids": support_geom_ids,
        "robot_geom_ids": robot_geom_ids,
        "hand_geom_ids": hand_geom_ids,
        "obj_geom_ids": obj_geom_ids,
        "num_vcols": added_vcols,
        "detach_obj_meta": detach_obj_meta,
        "spawn_xy": np.array(spawn_xy, dtype=np.float32),
        "spawn_yaw": float(spawn_yaw),
        "dex26_qpos_idx": [jname_to_qpos[n] for n in DEX_26_JOINT_NAMES],
        "dex26_qvel_idx": [jname_to_qvel[n] for n in DEX_26_JOINT_NAMES],
        "dex26_act_idx": [jname_to_act[n] for n in DEX_26_JOINT_NAMES],
        "dex26_lo": np.array([model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n), 0] for n in DEX_26_JOINT_NAMES], dtype=np.float32),
        "dex26_hi": np.array([model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n), 1] for n in DEX_26_JOINT_NAMES], dtype=np.float32),
        "mimic_pairs": [
            (jname_to_act[m_j], DEX_26_JOINT_NAMES.index(drv_j), float(mult))
            for m_j, (drv_j, mult) in gu.INSPIRE_12_MIMIC_MAP.items()
            if m_j in jname_to_act and drv_j in DEX_26_JOINT_NAMES
        ],
    }
    return model, data, meta


class TrueContactDexExecutor:
    """ZERO-TELEPORTATION Whole-Body G1 29-DoF + Inspire 5-Finger Executor with Jacobian IK & Contact Gating!"""

    def __init__(
        self,
        g1_inspire_xml: str | Path,
        compiled_dir: str | Path,
        loco_onnx: str | Path,
        spawn_xy: np.ndarray,
        spawn_yaw: float,
        detach_obj_meta: dict[str, Any],
        dest_surface: dict[str, Any] | None = None,
        viewer: Any = None,
        viewer_speed: float = 1.0,
        viewer_follow: bool = True,
        grasp_backend: str = "auto",
        diff_onnx: str | Path | None = None,
        diff_meta: str | Path | None = None,
    ) -> None:
        self.g1_xml = Path(g1_inspire_xml).resolve()
        self.compiled_dir = Path(compiled_dir).resolve()
        self.viewer = viewer
        self.viewer_speed = max(0.1, float(viewer_speed))
        self.viewer_follow = bool(viewer_follow)
        self._last_viewer_t = time.perf_counter()
        self.diff_onnx = Path(diff_onnx).resolve() if diff_onnx else (REPO_ROOT / "checkpoints/dexgrasp_anything_inspire_diff.onnx")
        self.diff_meta = Path(diff_meta).resolve() if diff_meta else (REPO_ROOT / "checkpoints/dexgrasp_anything_inspire_diff_meta.json")
        if grasp_backend == "auto":
            self.grasp_backend = "diffusion" if (self.diff_onnx.exists() and self.diff_meta.exists()) else "optimizer"
        else:
            self.grasp_backend = grasp_backend
        self._diff_sampler = None
        if self.grasp_backend == "diffusion" and self.diff_onnx.exists() and self.diff_meta.exists():
            from dexgrasp_inspire_diffusion import DexGraspAnythingInspireSampler
            self._diff_sampler = DexGraspAnythingInspireSampler(self.diff_onnx, self.diff_meta, self.g1_xml, device="cpu")
        self.esdf_map = ESDFMap(self.compiled_dir)
        self.model, self.data, self.meta = build_true_contact_inspire_room_scene(
            self.g1_xml, self.compiled_dir, spawn_xy, spawn_yaw, detach_obj_meta=detach_obj_meta, dest_surface=dest_surface
        )
        self.ik_data = mujoco.MjData(self.model)

        self.loco_sess = ort.InferenceSession(str(loco_onnx), providers=["CPUExecutionProvider"])
        self.loco_in = self.loco_sess.get_inputs()[0].name
        self.q23_qpos_idx = [self.meta["jname_to_qpos"][n] for n in gu.G1_23_IN_29_NAMES]
        self.q23_qvel_idx = [self.meta["jname_to_qvel"][n] for n in gu.G1_23_IN_29_NAMES]
        self.q23_act_idx = [self.meta["jname_to_act"][n] for n in gu.G1_23_IN_29_NAMES]
        self.cmd_scale = np.array([2.0, 2.0, 0.25], dtype=np.float32)

        self.default_ctrl_53 = np.zeros(self.model.nu, dtype=np.float32)
        for jn, val in zip(gu.G1_29DOF_BODY_JOINTS, gu.G1_29DOF_DEFAULT_ANGLES):
            self.default_ctrl_53[self.meta["jname_to_act"][jn]] = float(val)
        for jn, val in zip(gu.INSPIRE_12_ACT_JOINTS, gu.INSPIRE_12_OPEN_ANGLES):
            self.default_ctrl_53[self.meta["jname_to_act"][jn]] = float(val)
        for m_j, (drv_j, mult) in gu.INSPIRE_12_MIMIC_MAP.items():
            self.default_ctrl_53[self.meta["jname_to_act"][m_j]] = self.default_ctrl_53[self.meta["jname_to_act"][drv_j]] * mult

        self.default_dex26 = np.array([self.default_ctrl_53[a] for a in self.meta["dex26_act_idx"]], dtype=np.float32)

        # Arm & waist indices for damped least-squares Jacobian IK
        self.l_arm_names = DEX_26_JOINT_NAMES[0:7]
        self.r_arm_names = DEX_26_JOINT_NAMES[7:14]
        self.l_arm_qpos = [self.meta["jname_to_qpos"][n] for n in self.l_arm_names]
        self.r_arm_qpos = [self.meta["jname_to_qpos"][n] for n in self.r_arm_names]
        self.l_arm_dof = [self.meta["jname_to_qvel"][n] for n in self.l_arm_names]
        self.r_arm_dof = [self.meta["jname_to_qvel"][n] for n in self.r_arm_names]
        self.l_arm_lo = self.meta["dex26_lo"][0:7]
        self.l_arm_hi = self.meta["dex26_hi"][0:7]
        self.r_arm_lo = self.meta["dex26_lo"][7:14]
        self.r_arm_hi = self.meta["dex26_hi"][7:14]

        self.torso_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.obj_bid = self.meta["obj_bid"]
        self.l_hand_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "L_hand_base_link")
        self.r_hand_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "R_hand_base_link")
        self.l_palm_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "L_hand_base_link_palm_site")
        self.r_palm_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "R_hand_base_link_palm_site")
        self.rt_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "R_thumb_distal_tip_site")
        self.ri_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "R_index_intermediate_tip_site")

        self.robot_body_ids, self.robot_body_names = [], []
        for bid in range(1, self.model.nbody):
            bn = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if bn and bn != "carry_box":
                self.robot_body_ids.append(bid)
                self.robot_body_names.append(bn)

        self.q41_qpos_idx = [self.meta["jname_to_qpos"][n] for n in gu.G1_41_ACT_JOINTS]
        self.q41_qvel_idx = [self.meta["jname_to_qvel"][n] for n in gu.G1_41_ACT_JOINTS]
        self.q41_act_idx = [self.meta["jname_to_act"][n] for n in gu.G1_41_ACT_JOINTS]

        # Buffers & honest contact / anti-teleport audit
        self.traj_bpos, self.traj_bquat = [], []
        self.traj_opos, self.traj_oquat = [], []
        self.traj_base_pos, self.traj_base_quat = [], []
        self.traj_q41, self.traj_dq41, self.traj_ctrl41 = [], [], []
        self.traj_phase, self.traj_holding, self.traj_finger_aperture_cm = [], [], []
        self.traj_hand_obj_contacts, self.traj_hand_obj_force_n, self.traj_palm_obj_dist_cm = [], [], []
        self.exec_xy, self.planned_paths = [], []

        self.current_phase = "idle"
        self.step_idx = 0
        self.loco_phase_step = 0
        self.last_loco_act = np.zeros(23, dtype=np.float32)
        self.vel_cmd_filt = np.zeros(3, dtype=np.float32)
        self.fell = False
        self.max_pen_mm = 0.0
        self.collision_steps = 0
        self.min_esdf_clr_m = 9.9
        self.hit_body_tally: dict[str, int] = {}
        self.max_obj_step_jump_cm = 0.0
        self.prev_obj_pos: np.ndarray | None = None
        self.peak_contact_count = 0
        self.peak_contact_force_n = 0.0

        self.reset_at_spawn(spawn_xy, spawn_yaw)

    def reset_at_spawn(self, spawn_xy: np.ndarray, spawn_yaw: float) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = [float(spawn_xy[0]), float(spawn_xy[1]), 0.80]
        self.data.qpos[3:7] = yaw_to_quat_np(float(spawn_yaw))
        for jn, val in zip(gu.G1_29DOF_BODY_JOINTS, gu.G1_29DOF_DEFAULT_ANGLES):
            self.data.qpos[self.meta["jname_to_qpos"][jn]] = float(val)
        for jn, val in zip(gu.INSPIRE_12_ACT_JOINTS, gu.INSPIRE_12_OPEN_ANGLES):
            self.data.qpos[self.meta["jname_to_qpos"][jn]] = float(val)
        for m_j, (drv_j, mult) in gu.INSPIRE_12_MIMIC_MAP.items():
            self.data.qpos[self.meta["jname_to_qpos"][m_j]] = self.data.qpos[self.meta["jname_to_qpos"][drv_j]] * mult
        self.data.qvel[:] = 0.0
        self.last_loco_act[:] = 0.0
        self.vel_cmd_filt[:] = 0.0
        self.loco_phase_step = 0

        # ONLY place where obj qpos is initialized (spawn)! NEVER touched again!
        oq = self.meta["obj_qadr"]
        dm = self.meta["detach_obj_meta"]
        self.data.qpos[oq : oq + 3] = [float(dm["center"][0]), float(dm["center"][1]), float(dm["z_min"]) + 0.5 * float(dm["size_m"][2]) + 0.001]
        self.data.qpos[oq + 3 : oq + 7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(self.model, self.data)
        self.prev_obj_pos = self.data.xpos[self.obj_bid].copy()

    def _measure_hand_object_contacts(self) -> tuple[int, float, int, list[str]]:
        """Measure REAL MuJoCo contact pairs & normal forces (N) between Inspire hands and object!"""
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
        damping: float = 0.06,
        rot_weight: float = 0.22,
    ) -> np.ndarray:
        """Whole-body damped least-squares Jacobian IK on L/R 7-DoF arms using exact MuJoCo `mj_jacSite`!"""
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

            for side, p_tgt, R_tgt, sid, hbid, q_idx, dof_idx, lo, hi, q_rest, q_cur in [
                ("L", l_palm_tgt, l_hand_rot_tgt, self.l_palm_sid, self.l_hand_bid, self.l_arm_qpos, self.l_arm_dof, self.l_arm_lo, self.l_arm_hi, q_rest_l, q_out_l),
                ("R", r_palm_tgt, r_hand_rot_tgt, self.r_palm_sid, self.r_hand_bid, self.r_arm_qpos, self.r_arm_dof, self.r_arm_lo, self.r_arm_hi, q_rest_r, q_out_r),
            ]:
                if p_tgt is None:
                    continue
                e_pos = np.asarray(p_tgt, dtype=np.float64) - self.ik_data.site_xpos[sid]
                mujoco.mj_jacSite(self.model, self.ik_data, jacp, jacr, sid)
                Jp = jacp[:, dof_idx]  # (3, 7)
                if R_tgt is not None:
                    q_now = self.ik_data.xquat[hbid]
                    q_des = _rot_mat_to_quat_wxyz(R_tgt)
                    e_rot = np.zeros(3, dtype=np.float64)
                    mujoco.mju_subQuat(e_rot, q_des, q_now)  # axis-angle error in body/world
                    # Rotate body-frame error to world frame
                    R_now = self.ik_data.xmat[hbid].reshape(3, 3)
                    e_rot_w = R_now @ e_rot
                    J = np.vstack([Jp, rot_weight * jacr[:, dof_idx]])  # (6, 7)
                    err = np.concatenate([e_pos, rot_weight * e_rot_w])
                else:
                    J = Jp
                    err = e_pos

                # Damped least-squares step + null-space posture regularization
                JJt = J @ J.T + (damping * damping) * np.eye(J.shape[0])
                J_pinv = J.T @ np.linalg.solve(JJt, np.eye(J.shape[0]))
                N_null = np.eye(7) - J_pinv @ J
                dq = J_pinv @ err + 0.08 * (N_null @ (q_rest - q_cur))
                dq = np.clip(dq, -0.25, 0.25)
                q_cur[:] = np.clip(q_cur + dq, lo, hi)
                for k_i, qi in enumerate(q_idx):
                    self.ik_data.qpos[qi] = q_cur[k_i]

        return np.concatenate([q_out_l, q_out_r]).astype(np.float32)

    def _step_once(
        self,
        vel_cmd: tuple[float, float, float] = (0.0, 0.0, 0.0),
        dex26_override: np.ndarray | None = None,
        dex26_blend: float = 0.0,
        waist_pitch_lean: float = 0.0,
        record_traj: bool = True,
    ) -> dict[str, Any]:
        cmd_raw = np.array(vel_cmd, dtype=np.float32)
        self.vel_cmd_filt = 0.72 * self.vel_cmd_filt + 0.28 * cmd_raw
        bq = self.data.qpos[3:7].astype(np.float32)
        pg = quat_rotate_np(inv_quat_np(bq), np.array([0.0, 0.0, -1.0], np.float32))
        ang_vel = self.data.qvel[3:6].astype(np.float32)
        qj = np.array([self.data.qpos[i] for i in self.q23_qpos_idx], dtype=np.float32)
        dqj = np.array([self.data.qvel[i] for i in self.q23_qvel_idx], dtype=np.float32)
        ph = (self.loco_phase_step * 0.02 % 0.8) / 0.8

        # Upper-body observation decoupling when manipulation IK drives arms (prevents legs reacting to arm extension!)
        q_rel = qj - G1_23DOF_DEFAULT_ANGLES
        dq_obs = dqj * 0.05
        la_obs = self.last_loco_act.copy()
        if dex26_override is not None and dex26_blend > 0.15:
            q_rel[13:23] = 0.0
            dq_obs[13:23] = 0.0
            la_obs[13:23] = 0.0

        obs = np.concatenate([
            ang_vel * 0.25, pg, self.vel_cmd_filt * self.cmd_scale,
            q_rel, dq_obs, la_obs,
            np.array([math.sin(2 * math.pi * ph), math.cos(2 * math.pi * ph)], np.float32),
        ]).astype(np.float32)
        act23 = np.clip(self.loco_sess.run(None, {self.loco_in: obs[None, :]})[0][0], -6.0, 6.0)
        self.last_loco_act = act23.copy()
        tgt23 = G1_23DOF_DEFAULT_ANGLES + act23 * 0.25

        ctrl53 = self.default_ctrl_53.copy()
        for i, ai in enumerate(self.q23_act_idx):
            ctrl53[ai] = float(tgt23[i])
        if dex26_override is not None and dex26_blend > 1e-4:
            for k_i, ai in enumerate(self.meta["dex26_act_idx"]):
                ctrl53[ai] = float((1.0 - dex26_blend) * ctrl53[ai] + dex26_blend * dex26_override[k_i])
            for ma, d26, mult in self.meta["mimic_pairs"]:
                ctrl53[ma] = float((1.0 - dex26_blend) * self.default_ctrl_53[ma] + dex26_blend * (dex26_override[d26] * mult))
        if abs(waist_pitch_lean) > 1e-4 and "waist_pitch_joint" in self.meta["jname_to_act"]:
            ctrl53[self.meta["jname_to_act"]["waist_pitch_joint"]] = float(waist_pitch_lean)

        self.data.ctrl[:] = ctrl53
        for _ in range(4):
            mujoco.mj_step(self.model, self.data)
        self.loco_phase_step += 1

        # Full-scene collision audit against ALL rigid scene voxels!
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

        # Real MuJoCo Hand-Object Contact & Anti-Teleport Jump Audit!
        n_ho, f_ho, n_ot, _ = self._measure_hand_object_contacts()
        self.peak_contact_count = max(self.peak_contact_count, n_ho)
        self.peak_contact_force_n = max(self.peak_contact_force_n, f_ho)
        obj_p = self.data.xpos[self.obj_bid].copy()
        if self.prev_obj_pos is not None:
            jump_cm = float(np.linalg.norm(obj_p - self.prev_obj_pos)) * 100.0
            self.max_obj_step_jump_cm = max(self.max_obj_step_jump_cm, jump_cm)
        self.prev_obj_pos = obj_p

        px, py = float(self.data.qpos[0]), float(self.data.qpos[1])
        clr, _, _ = self.esdf_map.query(px, py)
        self.min_esdf_clr_m = min(self.min_esdf_clr_m, clr)
        if float(self.data.qpos[2]) < 0.48 or float(pg[2]) > -0.55:
            self.fell = True

        self.exec_xy.append([px, py])
        if record_traj and (self.step_idx % 2 == 0):
            self.traj_bpos.append(self.data.xpos[self.robot_body_ids].copy().astype(np.float32))
            self.traj_bquat.append(self.data.xquat[self.robot_body_ids].copy().astype(np.float32))
            self.traj_opos.append(obj_p.astype(np.float32))
            self.traj_oquat.append(self.data.xquat[self.obj_bid].copy().astype(np.float32))
            self.traj_base_pos.append(self.data.qpos[0:3].copy().astype(np.float32))
            self.traj_base_quat.append(self.data.qpos[3:7].copy().astype(np.float32))
            self.traj_q41.append(np.array([self.data.qpos[i] for i in self.q41_qpos_idx], dtype=np.float32))
            self.traj_dq41.append(np.array([self.data.qvel[i] for i in self.q41_qvel_idx], dtype=np.float32))
            self.traj_ctrl41.append(np.array([self.data.ctrl[i] for i in self.q41_act_idx], dtype=np.float32))
            self.traj_phase.append(self.current_phase)
            self.traj_holding.append(1 if (n_ho >= 2 and n_ot == 0) else 0)
            ap_cm = float(np.linalg.norm(self.data.site_xpos[self.rt_sid] - self.data.site_xpos[self.ri_sid])) * 100.0
            self.traj_finger_aperture_cm.append(ap_cm)
            self.traj_hand_obj_contacts.append(int(n_ho))
            self.traj_hand_obj_force_n.append(round(float(f_ho), 3))
            d_l = float(np.linalg.norm(self.data.site_xpos[self.l_palm_sid] - obj_p)) * 100.0
            d_r = float(np.linalg.norm(self.data.site_xpos[self.r_palm_sid] - obj_p)) * 100.0
            self.traj_palm_obj_dist_cm.append(round(min(d_l, d_r), 2))

        self.step_idx += 1
        if self.viewer is not None and self.viewer.is_running():
            if self.viewer_follow:
                self.viewer.cam.lookat[0] = 0.90 * self.viewer.cam.lookat[0] + 0.10 * px
                self.viewer.cam.lookat[1] = 0.90 * self.viewer.cam.lookat[1] + 0.10 * py
                self.viewer.cam.lookat[2] = 0.90 * self.viewer.cam.lookat[2] + 0.10 * max(0.75, float(self.data.qpos[2]) + 0.15)
            self.viewer.sync()
            target_dt = 0.02 / self.viewer_speed
            now = time.perf_counter()
            rem = target_dt - (now - self._last_viewer_t)
            if rem > 0.001:
                time.sleep(min(rem, 0.05))
            self._last_viewer_t = time.perf_counter()
        return {"pen_mm": max_pen, "cols": col_cnt, "esdf_clr": clr, "n_ho": n_ho, "f_ho": f_ho, "n_ot": n_ot}

    def _anchor_hold_cmd(self, anchor_xy: np.ndarray, anchor_yaw: float, min_esdf_guard: float = 0.25) -> tuple[float, float, float]:
        px, py = float(self.data.qpos[0]), float(self.data.qpos[1])
        yaw = quat_to_yaw_np(self.data.qpos[3:7])
        c, s = math.cos(yaw), math.sin(yaw)
        ex, ey = float(anchor_xy[0]) - px, float(anchor_xy[1]) - py
        vx = float(np.clip((c * ex + s * ey) * 1.6, -0.24, 0.24))
        vy = float(np.clip((-s * ex + c * ey) * 1.6, -0.24, 0.24))
        wz = float(np.clip(wrap_angle_np(anchor_yaw - yaw) * 1.6, -0.50, 0.50))
        clr, gx, gy = self.esdf_map.query(px, py)
        if clr < min_esdf_guard:
            st = min(1.0, (min_esdf_guard - clr) / 0.08)
            vx_rep = (c * gx + s * gy) * 0.52 * st
            vy_rep = (-s * gx + c * gy) * 0.52 * st
            vx = float(np.clip(min(vx, 0.0) + vx_rep, -0.32, 0.20))
            vy = float(np.clip(vy + vy_rep, -0.28, 0.28))
        return (vx, vy, wz)

    def turn_in_place_to_yaw(self, target_yaw: float, max_s: float = 6.0, tol_rad: float = 0.08, dex26_fn: Any = None, blend: float = 0.0) -> None:
        axy = self.data.qpos[0:2].astype(np.float32).copy()
        for _ in range(int(round(max_s * 50))):
            if self.fell: break
            yaw = quat_to_yaw_np(self.data.qpos[3:7])
            err = wrap_angle_np(target_yaw - yaw)
            if abs(err) < tol_rad:
                break
            cmd = self._anchor_hold_cmd(axy, yaw)
            d26 = dex26_fn() if callable(dex26_fn) else dex26_fn
            self._step_once(vel_cmd=(cmd[0], cmd[1], float(np.clip(err * 1.4, -0.60, 0.60))), dex26_override=d26, dex26_blend=blend)

    def walk_esdf_path(
        self,
        goal_xy: np.ndarray,
        goal_yaw: float | None = None,
        safety_radius_m: float = 0.44,
        preferred_margin_m: float = 0.92,
        arrive_tol_m: float = 0.16,
        max_spd: float = 0.36,
        max_s: float = 40.0,
        docking_mode: bool = False,
        dex26_fn: Any = None,
        blend: float = 0.0,
    ) -> dict[str, Any]:
        start_xy = self.data.qpos[0:2].astype(np.float32)
        goal_xy = np.asarray(goal_xy, dtype=np.float32)
        if docking_mode:
            path = [start_xy.copy(), goal_xy.copy()]
        else:
            path = self.esdf_map.plan_path(start_xy, goal_xy, safety_radius_m=safety_radius_m, preferred_margin_m=preferred_margin_m)
            if not path:
                path = self.esdf_map.plan_path(start_xy, goal_xy, safety_radius_m=0.26, preferred_margin_m=0.62) or [start_xy.copy(), goal_xy.copy()]
        self.planned_paths.append(path)

        wp_idx = 1 if len(path) > 1 else 0
        arrived = False
        for _ in range(int(round(max_s * 50))):
            if self.fell: break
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
            d_wp = math.hypot(dx, dy)
            c, s = math.cos(yaw), math.sin(yaw)

            if docking_mode:
                # Omnidirectional precision docking keeping yaw locked on target object!
                des_y = goal_yaw if goal_yaw is not None else math.atan2(dy, dx)
                yerr = wrap_angle_np(des_y - yaw)
                vx = float(np.clip((c * dx + s * dy) * 1.15, -max_spd, max_spd))
                vy = float(np.clip((-s * dx + c * dy) * 1.15, -max_spd, max_spd))
                wz = float(np.clip(yerr * 1.5, -0.50, 0.50))
                # Hard pelvis safety barrier during docking: keep legs/torso collision-free!
                clr, gx, gy = self.esdf_map.query(float(pxy[0]), float(pxy[1]))
                if clr < 0.22:
                    st = min(1.0, (0.22 - clr) / 0.08)
                    vx = float(np.clip(vx + (c * gx + s * gy) * 0.28 * st, -0.22, 0.22))
                    vy = float(np.clip(vy + (-s * gx + c * gy) * 0.28 * st, -0.22, 0.22))
            else:
                des_yaw = math.atan2(dy, dx)
                yerr = wrap_angle_np(des_yaw - yaw)
                if abs(yerr) > 0.60:
                    vx, vy, wz = 0.05, 0.0, float(np.clip(yerr * 1.35, -0.60, 0.60))
                else:
                    spd = float(np.clip(min(d_wp, dist_g) * 0.90, 0.14, max_spd))
                    vx = spd * math.cos(yerr)
                    vy = float(np.clip(spd * math.sin(yerr) * 0.55, -0.16, 0.16))
                    wz = float(np.clip(yerr * 1.45, -0.58, 0.58))
                clr, gx, gy = self.esdf_map.query(float(pxy[0]), float(pxy[1]))
                if clr < 0.72:
                    st = min(1.0, (0.72 - clr) / 0.26)
                    vx = float(np.clip(vx + (c * gx + s * gy) * 0.36 * st, -0.26, max_spd))
                    vy = float(np.clip(vy + (-s * gx + c * gy) * 0.38 * st, -0.24, 0.24))

            d26 = dex26_fn() if callable(dex26_fn) else dex26_fn
            self._step_once(vel_cmd=(vx, vy, wz), dex26_override=d26, dex26_blend=blend)

        if arrived and goal_yaw is not None and not self.fell:
            self.turn_in_place_to_yaw(goal_yaw, max_s=4.5, tol_rad=0.08, dex26_fn=dex26_fn, blend=blend)
        return {"arrived": arrived, "final_dist_m": round(float(np.linalg.norm(goal_xy - self.data.qpos[0:2])), 3)}

    def execute_true_contact_pick_carry_place(
        self,
        obj_meta: dict[str, Any],
        dest_surface: dict[str, Any],
        grasp_mode: str = "auto",
        hand: str = "right",
    ) -> dict[str, Any]:
        """100% ZERO-TELEPORTATION TRUE-CONTACT PICK -> PURE-PHYSICS LIFT -> PURE-PHYSICS CARRY -> COMPLIANT RELEASE!"""
        obj_c = np.asarray(obj_meta["center"], dtype=np.float32)
        obj_z_min = float(obj_meta["z_min"])

        # 1) Table-Edge Docking Audit + DexGraspAnything SPF/ERF/SRF Grasp Synthesis!
        dock_info = compute_table_edge_dock(self.esdf_map, obj_c, prefer_from_xy=self.data.qpos[0:2])
        if not dock_info["reachable_for_true_contact"]:
            return {
                "succeeded": False,
                "failure_code": "GRASP_UNREACHABLE_FOR_TRUE_CONTACT",
                "reason": dock_info["reason"],
                "dock_info": dock_info,
            }

        t_solve0 = time.perf_counter()
        if self._diff_sampler is not None:
            sol, grasp_diag = self._diff_sampler.solve_world_grasp(
                self.compiled_dir / obj_meta["stl"], obj_meta, dock_info, table_z=obj_z_min, grasp_mode=grasp_mode, hand=hand
            )
            solve_ms = round((time.perf_counter() - t_solve0) * 1000.0, 2)
            print(
                f"  [DexGraspAnything-DIFFUSION SOLVED in {solve_ms:.1f}ms (DDIM={grasp_diag['ddim_ms']:.1f}ms, div={grasp_diag['pos_diversity_cm']}cm)] "
                f"mode={sol.grasp_mode} hand={sol.hand} dock_dist={sol.dock_dist_m:.3f}m | "
                f"SPF={sol.spf_mean_mm}mm ERF={sol.erf_max_pen_mm}mm SRF={sol.srf_min_dist_mm}mm tbl_clr={sol.table_clearance_cm}cm FC={sol.force_closure_score}",
                flush=True,
            )
        else:
            sol = solve_dexgrasp_inspire(
                self.g1_xml, self.compiled_dir / obj_meta["stl"], obj_meta, dock_info, table_z=obj_z_min, grasp_mode=grasp_mode, hand=hand
            )
            solve_ms = round((time.perf_counter() - t_solve0) * 1000.0, 2)
            grasp_diag = {"backend": "DexGraspAnything-Optimizer(PlanA)", "total_ms": solve_ms}
            print(
                f"  [DexGraspAnything-OPTIMIZER SOLVED in {solve_ms:.1f}ms] mode={sol.grasp_mode} hand={sol.hand} dock_dist={sol.dock_dist_m:.3f}m | "
                f"SPF={sol.spf_mean_mm}mm ERF={sol.erf_max_pen_mm}mm SRF={sol.srf_min_dist_mm}mm tbl_clr={sol.table_clearance_cm}cm FC={sol.force_closure_score}",
                flush=True,
            )

        # 2) Two-Radius ESDF Transit -> Outer Staging -> Precision Table-Edge Docking!
        dock_xy = np.asarray(sol.dock_xy, dtype=np.float32)
        dock_yaw = float(sol.dock_yaw)
        fwd_dock = np.array([math.cos(dock_yaw), math.sin(dock_yaw)], dtype=np.float32)
        stage_xy = dock_xy - 0.50 * fwd_dock

        self.current_phase = f"transit_to_stage:{obj_meta['id']}"
        nav_stage = self.walk_esdf_path(stage_xy, goal_yaw=dock_yaw, safety_radius_m=0.44, preferred_margin_m=0.95, arrive_tol_m=0.18, max_spd=0.38)
        if self.fell:
            return {"succeeded": False, "failure_code": "FELL_TRANSIT", "nav_stage": nav_stage}

        # Pre-Docking Hands-High Stage: lift open hands ABOVE counter top (`z >= table_z + 0.12 m`)
        # while still 0.50 m back from counter so arms NEVER clip the front bar panel during docking!
        f_open = np.asarray(sol.finger_q12_open, dtype=np.float32)
        f_con = np.asarray(sol.finger_q12_contact, dtype=np.float32)
        f_sq = np.asarray(sol.finger_q12_squeeze, dtype=np.float32)
        q_arm_seed = self.default_dex26[:14].copy()
        bimanual = (sol.grasp_mode == "bimanual_power_wrap")
        side_is_R = (sol.hand != "left")
        high_z_rel = max(0.32, (obj_z_min + 0.17) - 0.84)  # cleanly above counter top!

        def _hands_high_dock_dex26() -> np.ndarray:
            nonlocal q_arm_seed
            tp = self.data.xpos[self.torso_bid]
            tR = self.data.xmat[self.torso_bid].reshape(3, 3)
            pL_h = tp + tR @ np.array([0.20, 0.20, high_z_rel], dtype=np.float64)
            pR_h = tp + tR @ np.array([0.20, -0.20, high_z_rel], dtype=np.float64)
            q_arm = self._solve_arm_ik(
                l_palm_tgt=pL_h if (bimanual or not side_is_R) else None,
                r_palm_tgt=pR_h if (bimanual or side_is_R) else None,
                q_arm_seed=q_arm_seed, n_iters=5,
            )
            q_arm_seed = 0.72 * q_arm_seed + 0.28 * q_arm
            return np.concatenate([q_arm_seed, f_open]).astype(np.float32)

        self.current_phase = f"raise_hands_above_counter:{obj_meta['id']}"
        s_axy = self.data.qpos[0:2].astype(np.float32).copy()
        for st in range(35):
            if self.fell: break
            a = (st + 1) / 35.0
            self._step_once(vel_cmd=self._anchor_hold_cmd(s_axy, dock_yaw), dex26_override=_hands_high_dock_dex26(), dex26_blend=float(a))

        self.current_phase = f"table_edge_dock:{obj_meta['id']}"
        nav_dock = self.walk_esdf_path(dock_xy, goal_yaw=dock_yaw, arrive_tol_m=0.05, max_spd=0.18, max_s=12.0, docking_mode=True, dex26_fn=_hands_high_dock_dex26, blend=1.0)
        if self.fell:
            return {"succeeded": False, "failure_code": "FELL_DOCK", "nav_dock": nav_dock}

        # Measure real pelvis-to-object distance after docking!
        axy = self.data.qpos[0:2].astype(np.float32).copy()
        obj_live0 = self.data.xpos[self.obj_bid].copy()
        ayaw = math.atan2(float(obj_live0[1] - axy[1]), float(obj_live0[0] - axy[0]))
        self.turn_in_place_to_yaw(ayaw, max_s=3.5, tol_rad=0.06, dex26_fn=_hands_high_dock_dex26, blend=1.0)
        pelvis_obj_dist = float(np.linalg.norm(obj_live0[:2] - self.data.qpos[0:2]))
        print(f"  [TABLE-EDGE DOCKED] pelvis_to_obj={pelvis_obj_dist:.3f}m esdf={self.esdf_map.query(float(self.data.qpos[0]), float(self.data.qpos[1]))[0]:.3f}m", flush=True)

        # Compute palm targets relative to live object center & solved DexGraspAnything geometry!
        if bimanual:
            off_L_con = np.asarray(sol.left_palm_contact, dtype=np.float64) - obj_c.astype(np.float64)
            off_R_con = np.asarray(sol.right_palm_contact, dtype=np.float64) - obj_c.astype(np.float64)
            off_L_pre = np.asarray(sol.left_palm_pregrasp, dtype=np.float64) - obj_c.astype(np.float64)
            off_R_pre = np.asarray(sol.right_palm_pregrasp, dtype=np.float64) - obj_c.astype(np.float64)
            R_L_des = np.asarray(sol.left_wrist_rot, dtype=np.float64)
            R_R_des = np.asarray(sol.right_wrist_rot, dtype=np.float64)
            n_L_in = -R_L_des[:, 0]
            n_R_in = -R_R_des[:, 0]
        else:
            off_S_con = (np.asarray(sol.right_palm_contact if side_is_R else sol.left_palm_contact, dtype=np.float64) - obj_c.astype(np.float64))
            off_S_pre = (np.asarray(sol.right_palm_pregrasp if side_is_R else sol.left_palm_pregrasp, dtype=np.float64) - obj_c.astype(np.float64))
            R_S_des = np.asarray(sol.right_wrist_rot if side_is_R else sol.left_wrist_rot, dtype=np.float64)
            n_S_in = -R_S_des[:, 0]

        # 3) Stage A: Open-Finger Pre-Grasp IK Approach (1.1 s)
        self.current_phase = f"ik_pregrasp_open:{obj_meta['id']}"
        for st in range(55):
            if self.fell: break
            a = (st + 1) / 55.0
            op = self.data.xpos[self.obj_bid].copy()
            if bimanual:
                q_arm = self._solve_arm_ik(op + off_L_pre, R_L_des, op + off_R_pre, R_R_des, q_arm_seed=q_arm_seed)
            else:
                q_arm = self._solve_arm_ik(
                    l_palm_tgt=None if side_is_R else op + off_S_pre, l_hand_rot_tgt=None if side_is_R else R_S_des,
                    r_palm_tgt=op + off_S_pre if side_is_R else None, r_hand_rot_tgt=R_S_des if side_is_R else None,
                    q_arm_seed=q_arm_seed,
                )
            q_arm_seed = 0.7 * q_arm_seed + 0.3 * q_arm
            d26 = np.concatenate([q_arm_seed, f_open]).astype(np.float32)
            self._step_once(vel_cmd=self._anchor_hold_cmd(axy, ayaw), dex26_override=d26, dex26_blend=1.0)

        # 4) Stage B: Normal-Axis Contact Approach — STOPS ON REAL PHYSICAL CONTACT (1.0 s)
        self.current_phase = f"ik_contact_approach:{obj_meta['id']}"
        first_contact_step = -1
        for st in range(50):
            if self.fell: break
            a = min(1.0, (st + 1) / 40.0)
            op = self.data.xpos[self.obj_bid].copy()
            if bimanual:
                pL = op + (1 - a) * off_L_pre + a * off_L_con
                pR = op + (1 - a) * off_R_pre + a * off_R_con
                q_arm = self._solve_arm_ik(pL, R_L_des, pR, R_R_des, q_arm_seed=q_arm_seed)
            else:
                pS = op + (1 - a) * off_S_pre + a * off_S_con
                q_arm = self._solve_arm_ik(
                    l_palm_tgt=None if side_is_R else pS, l_hand_rot_tgt=None if side_is_R else R_S_des,
                    r_palm_tgt=pS if side_is_R else None, r_hand_rot_tgt=R_S_des if side_is_R else None,
                    q_arm_seed=q_arm_seed,
                )
            q_arm_seed = 0.65 * q_arm_seed + 0.35 * q_arm
            f_now = (1 - 0.35 * a) * f_open + (0.35 * a) * f_con
            d26 = np.concatenate([q_arm_seed, f_now]).astype(np.float32)
            info = self._step_once(vel_cmd=self._anchor_hold_cmd(axy, ayaw), dex26_override=d26, dex26_blend=1.0)
            if info["n_ho"] >= 2 and first_contact_step < 0:
                first_contact_step = st
                if st >= 28:
                    break

        # 5) Stage C: Pure-Physics 5-Finger Closure & Compliant Force-Closure Squeeze (0.9 s — ZERO obj.qpos write!)
        self.current_phase = f"pure_physics_squeeze:{obj_meta['id']}"
        squeeze_in_m = 0.024 if bimanual else 0.010
        for st in range(45):
            if self.fell: break
            a = (st + 1) / 45.0
            op = self.data.xpos[self.obj_bid].copy()
            if bimanual:
                pL = op + off_L_con + (a * squeeze_in_m) * n_L_in
                pR = op + off_R_con + (a * squeeze_in_m) * n_R_in
                q_arm = self._solve_arm_ik(pL, R_L_des, pR, R_R_des, q_arm_seed=q_arm_seed)
            else:
                pS = op + off_S_con + (a * squeeze_in_m) * n_S_in
                q_arm = self._solve_arm_ik(
                    l_palm_tgt=None if side_is_R else pS, l_hand_rot_tgt=None if side_is_R else R_S_des,
                    r_palm_tgt=pS if side_is_R else None, r_hand_rot_tgt=R_S_des if side_is_R else None,
                    q_arm_seed=q_arm_seed,
                )
            q_arm_seed = 0.65 * q_arm_seed + 0.35 * q_arm
            f_now = (1 - a) * f_con + a * f_sq
            d26 = np.concatenate([q_arm_seed, f_now]).astype(np.float32)
            self._step_once(vel_cmd=self._anchor_hold_cmd(axy, ayaw), dex26_override=d26, dex26_blend=1.0)

        n_ho_prelift, f_ho_prelift, _, links_prelift = self._measure_hand_object_contacts()
        print(f"  [CONTACT-GATED SQUEEZE] n_contacts={n_ho_prelift} F_normal={f_ho_prelift:.2f}N links={links_prelift}", flush=True)

        # 6) Stage D: PURE-PHYSICS VERTICAL LIFT (+16 cm) — HARD ANTI-CHEAT GATE (ZERO obj.qpos write!)
        self.current_phase = f"pure_physics_lift:{obj_meta['id']}"
        obj_z_before_lift = float(self.data.xpos[self.obj_bid][2])
        lift_base_op = self.data.xpos[self.obj_bid].copy()
        lift_height_m = 0.16
        for st in range(55):
            if self.fell: break
            a = (st + 1) / 55.0
            tgt_op = lift_base_op + np.array([0.0, 0.0, a * lift_height_m], dtype=np.float64)
            if bimanual:
                pL = tgt_op + off_L_con + squeeze_in_m * n_L_in
                pR = tgt_op + off_R_con + squeeze_in_m * n_R_in
                q_arm = self._solve_arm_ik(pL, R_L_des, pR, R_R_des, q_arm_seed=q_arm_seed)
            else:
                pS = tgt_op + off_S_con + squeeze_in_m * n_S_in
                q_arm = self._solve_arm_ik(
                    l_palm_tgt=None if side_is_R else pS, l_hand_rot_tgt=None if side_is_R else R_S_des,
                    r_palm_tgt=pS if side_is_R else None, r_hand_rot_tgt=R_S_des if side_is_R else None,
                    q_arm_seed=q_arm_seed,
                )
            q_arm_seed = 0.70 * q_arm_seed + 0.30 * q_arm
            d26 = np.concatenate([q_arm_seed, f_sq]).astype(np.float32)
            self._step_once(vel_cmd=self._anchor_hold_cmd(axy, ayaw), dex26_override=d26, dex26_blend=1.0)

        obj_z_after_lift = float(self.data.xpos[self.obj_bid][2])
        pure_physics_lift_cm = (obj_z_after_lift - obj_z_before_lift) * 100.0
        n_ho_lift, f_ho_lift, n_ot_lift, _ = self._measure_hand_object_contacts()
        print(
            f"  [PURE-PHYSICS LIFT AUDIT] lift={pure_physics_lift_cm:+.2f}cm | n_ho={n_ho_lift} F_n={f_ho_lift:.2f}N table_con={n_ot_lift} max_jump={self.max_obj_step_jump_cm:.2f}cm",
            flush=True,
        )
        if pure_physics_lift_cm < 6.0 or n_ho_lift < 2:
            return {
                "succeeded": False,
                "failure_code": "PURE_PHYSICS_LIFT_SLIPPED",
                "pure_physics_lift_cm": round(pure_physics_lift_cm, 2),
                "n_ho_lift": n_ho_lift,
                "f_ho_lift": round(f_ho_lift, 2),
                "sol": asdict(sol),
            }

        # 7) Step cleanly backward out of the counter BEFORE tucking arms down to CoM chest-carry height!
        torso_p0 = self.data.xpos[self.torso_bid].copy()
        torso_R0 = self.data.xmat[self.torso_bid].reshape(3, 3).copy()
        if bimanual:
            l_loc0 = torso_R0.T @ (self.data.site_xpos[self.l_palm_sid] - torso_p0)
            r_loc0 = torso_R0.T @ (self.data.site_xpos[self.r_palm_sid] - torso_p0)
            mid_loc0 = 0.5 * (l_loc0 + r_loc0)
            half_lat_loc = 0.5 * (l_loc0 - r_loc0)
            # Keep EXACT lifted wrist orientation (ZERO orientation jump!) + steady inward clamping preload!
            mid_high_loc = np.array([max(0.28, mid_loc0[0] - 0.02), 0.0, max(0.28, mid_loc0[2])], dtype=np.float64)
            mid_low_loc = np.array([0.27, 0.0, 0.20], dtype=np.float64)
            mid_carry_loc = mid_high_loc.copy()
            # Ensure lateral palm separation always applies positive inward compression across object width!
            half_lat_loc[1] = min(abs(half_lat_loc[1]), 0.5 * float(obj_meta["size_m"][1]) + 0.012)
            RL_loc = torso_R0.T @ self.data.xmat[self.l_hand_bid].reshape(3, 3)
            RR_loc = torso_R0.T @ self.data.xmat[self.r_hand_bid].reshape(3, 3)
        else:
            s_sid = self.r_palm_sid if side_is_R else self.l_palm_sid
            s_bid = self.r_hand_bid if side_is_R else self.l_hand_bid
            s_loc0 = torso_R0.T @ (self.data.site_xpos[s_sid] - torso_p0)
            s_carry_loc = np.array([0.26, -0.14 if side_is_R else 0.14, 0.20], dtype=np.float64)
            RS_loc = torso_R0.T @ self.data.xmat[s_bid].reshape(3, 3)

        def _live_carry_dex26() -> np.ndarray:
            nonlocal q_arm_seed
            tp = self.data.xpos[self.torso_bid]
            tR = self.data.xmat[self.torso_bid].reshape(3, 3)
            if bimanual:
                # Closed-loop proprioceptive micro-drift tracking (100% pure physics, ZERO qpos write!):
                # Keep hands gently centered on live object X/Z so gait vibrations never let object slide past fingertips!
                obj_loc = tR.T @ (self.data.xpos[self.obj_bid] - tp)
                center_now = mid_carry_loc.copy()
                if 0.14 <= obj_loc[0] <= 0.44 and -0.12 <= obj_loc[1] <= 0.12 and 0.02 <= obj_loc[2] <= 0.45:
                    center_now[0] = 0.55 * mid_carry_loc[0] + 0.45 * float(np.clip(obj_loc[0], 0.20, 0.36))
                    center_now[1] = 0.50 * float(np.clip(obj_loc[1], -0.06, 0.06))
                    center_now[2] = 0.65 * mid_carry_loc[2] + 0.35 * float(np.clip(obj_loc[2], 0.12, 0.36))
                hl_tight = half_lat_loc.copy()
                hl_tight[1] *= 0.84
                pL = tp + tR @ (center_now + hl_tight)
                pR = tp + tR @ (center_now - hl_tight)
                q_arm = self._solve_arm_ik(pL, tR @ RL_loc, pR, tR @ RR_loc, q_arm_seed=q_arm_seed, n_iters=5)
            else:
                pS = tp + tR @ s_carry_loc
                q_arm = self._solve_arm_ik(
                    l_palm_tgt=None if side_is_R else pS, l_hand_rot_tgt=None if side_is_R else tR @ RS_loc,
                    r_palm_tgt=pS if side_is_R else None, r_hand_rot_tgt=tR @ RS_loc if side_is_R else None,
                    q_arm_seed=q_arm_seed, n_iters=4,
                )
            q_arm_seed = 0.82 * q_arm_seed + 0.18 * q_arm
            return np.concatenate([q_arm_seed, f_sq]).astype(np.float32)

        # Step back cleanly into open aisle (`esdf >= 0.65 m`) along outward ESDF normal BEFORE tucking arms!
        self.current_phase = f"pure_physics_undock:{obj_meta['id']}"
        for _ in range(200):
            if self.fell: break
            px, py = float(self.data.qpos[0]), float(self.data.qpos[1])
            clr_u, gx_u, gy_u = self.esdf_map.query(px, py)
            if clr_u >= 0.65:
                break
            yaw_u = quat_to_yaw_np(self.data.qpos[3:7])
            cu, su = math.cos(yaw_u), math.sin(yaw_u)
            vx_u = float(np.clip((cu * gx_u + su * gy_u) * 0.38, -0.36, 0.36))
            vy_u = float(np.clip((-su * gx_u + cu * gy_u) * 0.34, -0.28, 0.28))
            wz_u = float(np.clip(wrap_angle_np(dock_yaw - yaw_u) * 1.2, -0.35, 0.35))
            self._step_once(vel_cmd=(vx_u, vy_u, wz_u), dex26_override=_live_carry_dex26(), dex26_blend=1.0)

        # Now cleanly in open aisle (`esdf >= 0.68 m`) -> gently tuck over 1.2 s (60 steps) with zero counter collision!
        self.current_phase = f"pure_physics_tuck_chest:{obj_meta['id']}"
        tuck_xy = self.data.qpos[0:2].astype(np.float32).copy()
        tuck_yaw = quat_to_yaw_np(self.data.qpos[3:7])
        for st in range(60):
            if self.fell: break
            a = (st + 1) / 60.0
            if bimanual:
                mid_carry_loc = (1 - a) * mid_high_loc + a * mid_low_loc
            self._step_once(vel_cmd=self._anchor_hold_cmd(tuck_xy, tuck_yaw), dex26_override=_live_carry_dex26(), dex26_blend=1.0)

        # Pick closest reachable edge spot on destination surface (`top_z` ~0.96m bar or ~0.67m cafe table)
        dc = np.asarray(dest_surface["center"], dtype=np.float32)
        dh = np.asarray(dest_surface["half_size"], dtype=np.float32)
        dtz = float(dest_surface["top_z"])
        best_dst = None
        for edge_pt in [
            np.array([dc[0], dc[1] + dh[1] - 0.14, dtz + 0.5 * float(obj_meta["size_m"][2])], np.float32),
            np.array([dc[0], dc[1] - dh[1] + 0.14, dtz + 0.5 * float(obj_meta["size_m"][2])], np.float32),
            np.array([dc[0] + dh[0] - 0.14, dc[1], dtz + 0.5 * float(obj_meta["size_m"][2])], np.float32),
            np.array([dc[0] - dh[0] + 0.14, dc[1], dtz + 0.5 * float(obj_meta["size_m"][2])], np.float32),
        ]:
            di = compute_table_edge_dock(self.esdf_map, edge_pt, prefer_from_xy=self.data.qpos[0:2])
            if di["reachable_for_true_contact"]:
                sc_d = di["dock_dist_m"] + 0.08 * float(np.linalg.norm(np.asarray(di["dock_xy"]) - self.data.qpos[0:2]))
                if best_dst is None or sc_d < best_dst[0]:
                    best_dst = (sc_d, edge_pt, di)
        if best_dst is None:
            return {"succeeded": False, "failure_code": "DEST_TABLE_UNREACHABLE_EDGE"}

        _, dst_spot3, dst_dock = best_dst
        dst_dock_xy = np.asarray(dst_dock["dock_xy"], dtype=np.float32)
        dst_yaw = float(dst_dock["dock_yaw"])
        dst_fwd = np.array([math.cos(dst_yaw), math.sin(dst_yaw)], dtype=np.float32)
        dst_stage_xy = dst_dock_xy - 0.50 * dst_fwd

        self.current_phase = f"pure_physics_carry:{obj_meta['id']}->{dest_surface['id']}"
        nav_carry = self.walk_esdf_path(dst_stage_xy, goal_yaw=dst_yaw, safety_radius_m=0.56, preferred_margin_m=1.15, arrive_tol_m=0.18, max_spd=0.22, max_s=50.0, dex26_fn=_live_carry_dex26, blend=1.0)
        if self.fell:
            return {"succeeded": False, "failure_code": "FELL_CARRY", "nav_carry": nav_carry}

        self.current_phase = f"dest_table_dock:{dest_surface['id']}"
        self.walk_esdf_path(dst_dock_xy - 0.05 * dst_fwd, goal_yaw=dst_yaw, arrive_tol_m=0.14, max_spd=0.16, max_s=4.0, docking_mode=True, dex26_fn=_live_carry_dex26, blend=1.0)

        # Verify object is STILL physically held in Inspire hands on arrival (zero drops during walk!)
        n_ho_arr, f_ho_arr, _, _ = self._measure_hand_object_contacts()
        arr_obj_z = float(self.data.xpos[self.obj_bid][2])
        print(f"  [PURE-PHYSICS CARRY ARRIVAL] obj_z={arr_obj_z:.3f}m n_ho={n_ho_arr} F_n={f_ho_arr:.2f}N", flush=True)

        # 9) Stage E: Anchor strictly outside Cafe Table 2 edge (`y ~ -3.89`, 28 cm outside `-4.17`!) while arms reach onto table top (`y = -4.30`)!
        self.current_phase = f"ik_lower_to_table:{dest_surface['id']}"
        a2_xy = (dst_dock_xy - 0.08 * dst_fwd).astype(np.float32)
        a2_yaw = math.atan2(float(dst_spot3[1] - a2_xy[1]), float(dst_spot3[0] - a2_xy[0]))
        place_z_tgt = dtz + 0.5 * float(obj_meta["size_m"][2]) + 0.004
        # Current palm-to-object offsets so lowering aims the object's bottom directly onto `dtz`!
        cur_op = self.data.xpos[self.obj_bid].copy()
        if bimanual:
            cur_l_off = self.data.site_xpos[self.l_palm_sid] - cur_op
            cur_r_off = self.data.site_xpos[self.r_palm_sid] - cur_op
            RL_pl = self.data.xmat[self.l_hand_bid].reshape(3, 3).copy()
            RR_pl = self.data.xmat[self.r_hand_bid].reshape(3, 3).copy()
        else:
            s_sid = self.r_palm_sid if side_is_R else self.l_palm_sid
            s_bid = self.r_hand_bid if side_is_R else self.l_hand_bid
            cur_s_off = self.data.site_xpos[s_sid] - cur_op
            RS_pl = self.data.xmat[s_bid].reshape(3, 3).copy()

        place_op_tgt = np.array([float(dst_spot3[0]), float(dst_spot3[1]), place_z_tgt], dtype=np.float64)
        for st in range(75):
            if self.fell: break
            a = (st + 1) / 75.0
            op_des = (1 - a) * cur_op + a * place_op_tgt
            if bimanual:
                q_arm = self._solve_arm_ik(op_des + cur_l_off, RL_pl, op_des + cur_r_off, RR_pl, q_arm_seed=q_arm_seed)
            else:
                q_arm = self._solve_arm_ik(
                    l_palm_tgt=None if side_is_R else op_des + cur_s_off, l_hand_rot_tgt=None if side_is_R else RS_pl,
                    r_palm_tgt=op_des + cur_s_off if side_is_R else None, r_hand_rot_tgt=RS_pl if side_is_R else None,
                    q_arm_seed=q_arm_seed,
                )
            q_arm_seed = 0.72 * q_arm_seed + 0.28 * q_arm
            info = self._step_once(vel_cmd=self._anchor_hold_cmd(a2_xy, a2_yaw, min_esdf_guard=0.31), dex26_override=np.concatenate([q_arm_seed, f_sq]).astype(np.float32), dex26_blend=1.0)
            if info["n_ot"] > 0 and float(self.data.xpos[self.obj_bid][2]) <= place_z_tgt + 0.020 and st >= 30:
                break

        # Open all 10 Inspire fingers smoothly & back palms outward 10 cm so object settles cleanly under real gravity!
        self.current_phase = f"pure_physics_open_release:{obj_meta['id']}"
        rel_op = self.data.xpos[self.obj_bid].copy()
        for st in range(45):
            if self.fell: break
            a = (st + 1) / 45.0
            f_now = (1 - a) * f_sq + a * f_open
            if bimanual:
                nL_out = self.data.xmat[self.l_hand_bid].reshape(3, 3)[:, 0]  # local +X = outward!
                nR_out = self.data.xmat[self.r_hand_bid].reshape(3, 3)[:, 0]
                pL = rel_op + cur_l_off + (0.10 * a) * nL_out
                pR = rel_op + cur_r_off + (0.10 * a) * nR_out
                q_arm = self._solve_arm_ik(pL, RL_pl, pR, RR_pl, q_arm_seed=q_arm_seed)
            else:
                nS_out = self.data.xmat[s_bid].reshape(3, 3)[:, 0]
                pS = rel_op + cur_s_off + (0.10 * a) * nS_out
                q_arm = self._solve_arm_ik(
                    l_palm_tgt=None if side_is_R else pS, l_hand_rot_tgt=None if side_is_R else RS_pl,
                    r_palm_tgt=pS if side_is_R else None, r_hand_rot_tgt=RS_pl if side_is_R else None,
                    q_arm_seed=q_arm_seed,
                )
            q_arm_seed = 0.72 * q_arm_seed + 0.28 * q_arm
            self._step_once(vel_cmd=self._anchor_hold_cmd(a2_xy, a2_yaw, min_esdf_guard=0.32), dex26_override=np.concatenate([q_arm_seed, f_now]).astype(np.float32), dex26_blend=1.0)

        # Relax arms back to neutral standing & let object settle 1.2 s under real gravity!
        self.current_phase = "post_release_verify"
        for st in range(60):
            if self.fell: break
            a = min(1.0, (st + 1) / 40.0)
            self._step_once(vel_cmd=self._anchor_hold_cmd(a2_xy, a2_yaw, min_esdf_guard=0.34), dex26_override=np.concatenate([q_arm_seed, f_open]).astype(np.float32), dex26_blend=max(0.0, 1.0 - a))

        final_op = self.data.xpos[self.obj_bid].copy()
        err_xy_cm = float(np.linalg.norm(final_op[:2] - dst_spot3[:2])) * 100.0
        err_z_cm = abs(float(final_op[2]) - place_z_tgt) * 100.0
        _, _, n_ot_final, _ = self._measure_hand_object_contacts()
        on_dest_table = (
            abs(float(final_op[0]) - float(dc[0])) <= float(dh[0]) + 0.05
            and abs(float(final_op[1]) - float(dc[1])) <= float(dh[1]) + 0.05
            and err_z_cm < 6.0
            and n_ot_final > 0
        )
        ok_place = (not self.fell) and on_dest_table
        return {
            "succeeded": bool(ok_place),
            "on_dest_table": bool(on_dest_table),
            "zero_teleport_verified": bool(self.max_obj_step_jump_cm < 5.0),
            "grasp_mode": sol.grasp_mode,
            "hand": sol.hand,
            "pelvis_dock_dist_m": round(pelvis_obj_dist, 3),
            "first_contact_step": first_contact_step,
            "pure_physics_lift_cm": round(pure_physics_lift_cm, 2),
            "peak_hand_obj_contacts": int(self.peak_contact_count),
            "peak_hand_obj_force_n": round(float(self.peak_contact_force_n), 2),
            "carry_arrival_contacts": int(n_ho_arr),
            "max_obj_step_jump_cm": round(float(self.max_obj_step_jump_cm), 2),
            "placement_err_xy_cm": round(err_xy_cm, 2),
            "placement_err_z_cm": round(err_z_cm, 2),
            "final_table_contacts": int(n_ot_final),
            "obj_final_xyz": [round(float(v), 3) for v in final_op],
            "grasp_solve_ms": solve_ms,
            "grasp_diag": grasp_diag,
            "dexgrasp_solution": asdict(sol),
        }

    def export_trajectory_dict(self) -> dict[str, Any]:
        dm = self.meta["detach_obj_meta"]
        return {
            "robot_variant": np.array(["unitree_g1_29dof_inspire_5finger_true_contact"]),
            "body_names": np.array(self.robot_body_names),
            "joint_names_41": np.array(gu.G1_41_ACT_JOINTS),
            "body_pos": np.array(self.traj_bpos, dtype=np.float32),
            "body_quat": np.array(self.traj_bquat, dtype=np.float32),
            "base_pos": np.array(self.traj_base_pos, dtype=np.float32),
            "base_quat": np.array(self.traj_base_quat, dtype=np.float32),
            "qpos_41": np.array(self.traj_q41, dtype=np.float32),
            "qvel_41": np.array(self.traj_dq41, dtype=np.float32),
            "ctrl_41": np.array(self.traj_ctrl41, dtype=np.float32),
            "finger_aperture_cm": np.array(self.traj_finger_aperture_cm, dtype=np.float32),
            "hand_obj_contacts": np.array(self.traj_hand_obj_contacts, dtype=np.int16),
            "hand_obj_force_n": np.array(self.traj_hand_obj_force_n, dtype=np.float32),
            "palm_obj_dist_cm": np.array(self.traj_palm_obj_dist_cm, dtype=np.float32),
            "box_pos": np.array(self.traj_opos, dtype=np.float32),
            "box_quat": np.array(self.traj_oquat, dtype=np.float32),
            "phase_labels": np.array(self.traj_phase),
            "holding_flag": np.array(self.traj_holding, dtype=np.int8),
            "unit_scale": np.array([float(self.esdf_map.scene.get("unit_scale", 1.0))], dtype=np.float32),
            "floor_z_original": np.array([float(self.esdf_map.scene["floor_z_original"])], dtype=np.float32),
            "spawn_xy": self.meta["spawn_xy"],
            "no_synthetic_props": np.array([1], dtype=np.int32),
            "has_detached_obj": np.array([1], dtype=np.int32),
            "object_stl": np.array([str(self.compiled_dir / dm["stl"])]),
            "object_id": np.array([dm["id"]]),
            "object_category": np.array([dm["category"]]),
            "object_blender_name": np.array([dm.get("blender_name", dm["id"])]),
            "object_size_m": np.array(dm["size_m"], dtype=np.float32),
            "object_rgba": np.array(dm["rgba"], dtype=np.float32),
        }

    def save_contact_diagnostics_plot(self, out_png: str | Path, tag: str) -> None:
        t = np.arange(len(self.traj_opos), dtype=np.float32) / 25.0
        fig, axs = plt.subplots(3, 1, figsize=(11, 8.2), sharex=True)
        axs[0].plot(t, [p[2] * 100.0 for p in self.traj_opos], color="#e74c3c", lw=2.0, label="Object Z height (cm)")
        axs[0].plot(t, self.traj_palm_obj_dist_cm, color="#2980b9", lw=1.6, ls="--", label="Min Palm-to-Object Dist (cm)")
        axs[0].set_ylabel("cm")
        axs[0].set_title(f"TRUE-CONTACT ZERO-TELEPORT AUDIT [{tag}] | max_jump={self.max_obj_step_jump_cm:.2f}cm | pen={self.max_pen_mm:.2f}mm ({self.collision_steps} cols)")
        axs[0].legend(loc="upper right", fontsize=9)
        axs[0].grid(True, alpha=0.3)

        axs[1].plot(t, self.traj_hand_obj_contacts, color="#27ae60", lw=1.8, label="Inspire Hand <-> Object Contact Pairs")
        ax1r = axs[1].twinx()
        ax1r.plot(t, self.traj_hand_obj_force_n, color="#f39c12", lw=1.5, alpha=0.85, label="Normal Contact Force (N)")
        axs[1].set_ylabel("Contacts")
        ax1r.set_ylabel("Force (N)")
        axs[1].legend(loc="upper left", fontsize=9)
        ax1r.legend(loc="upper right", fontsize=9)
        axs[1].grid(True, alpha=0.3)

        axs[2].plot(t, self.traj_finger_aperture_cm, color="#8e44ad", lw=1.8, label="Right Thumb-Index Aperture (cm)")
        axs[2].set_xlabel("Time (s)")
        axs[2].set_ylabel("Aperture (cm)")
        axs[2].legend(loc="upper right", fontsize=9)
        axs[2].grid(True, alpha=0.3)
        plt.tight_layout()
        Path(out_png).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(out_png), dpi=135)
        plt.close(fig)

    def attach_viewer(self, follow: bool = True, speed: float = 1.0) -> Any:
        """Launch interactive MuJoCo 3D viewer (run via `mjpython` on macOS)."""
        try:
            v = mj_viewer.launch_passive(self.model, self.data)
        except RuntimeError as e:
            raise RuntimeError(
                f"{e}\n[Hint] On macOS, launch with `mjpython` instead of `python`:\n"
                f"  mjpython sim/w18_true_contact_dex_agent.py --viewer"
            ) from e
        self.viewer = v
        self.viewer_follow = bool(follow)
        self.viewer_speed = max(0.1, float(speed))
        px, py, pz = float(self.data.qpos[0]), float(self.data.qpos[1]), float(self.data.qpos[2])
        yaw_deg = math.degrees(quat_to_yaw_np(self.data.qpos[3:7]))
        v.cam.lookat[:] = [px, py, max(0.85, pz + 0.15)]
        v.cam.distance = 2.9
        v.cam.elevation = -22.0
        v.cam.azimuth = yaw_deg + 145.0
        v.sync()
        self._last_viewer_t = time.perf_counter()
        return v

    def execute_navigate_to(self, entity: dict[str, Any], max_s: float = 35.0) -> dict[str, Any]:
        """Collision-free ESDF navigation to face any object/furniture/landmark in the room."""
        center = np.asarray(entity["center"], dtype=np.float32)
        dock = compute_table_edge_dock(self.esdf_map, center)
        dock_xy = np.asarray(dock["dock_xy"], dtype=np.float32)
        dock_yaw = float(dock["dock_yaw"])
        fwd = np.array([math.cos(dock_yaw), math.sin(dock_yaw)], dtype=np.float32)
        goal_xy = dock_xy - 0.18 * fwd
        self.current_phase = f"navigate_to:{entity['id']}"
        nav = self.walk_esdf_path(goal_xy, goal_yaw=dock_yaw, safety_radius_m=0.46, preferred_margin_m=0.95, arrive_tol_m=0.18, max_spd=0.36, max_s=max_s)
        if not self.fell:
            self.turn_in_place_to_yaw(dock_yaw, max_s=4.0)
        return {"succeeded": (not self.fell) and bool(nav.get("arrived", False)), "target": entity["id"], "nav": nav}

    def execute_touch_inspect(self, entity: dict[str, Any]) -> dict[str, Any]:
        """Walk to table-edge dock, reach right Inspire 5-finger hand via Jacobian IK to touch/inspect, then retract."""
        center = np.asarray(entity["center"], dtype=np.float32)
        dock = compute_table_edge_dock(self.esdf_map, center)
        dock_xy = np.asarray(dock["dock_xy"], dtype=np.float32)
        dock_yaw = float(dock["dock_yaw"])
        fwd = np.array([math.cos(dock_yaw), math.sin(dock_yaw)], dtype=np.float32)
        stage_xy = dock_xy - 0.36 * fwd
        self.current_phase = f"touch_approach:{entity['id']}"
        self.walk_esdf_path(stage_xy, goal_yaw=dock_yaw, safety_radius_m=0.46, preferred_margin_m=0.95, arrive_tol_m=0.16, max_spd=0.34, max_s=35.0)
        if self.fell:
            return {"succeeded": False, "failure_code": "FELL_APPROACH"}
        self.turn_in_place_to_yaw(dock_yaw, max_s=4.0)
        self.walk_esdf_path(dock_xy, goal_yaw=dock_yaw, arrive_tol_m=0.10, max_spd=0.18, max_s=6.0, docking_mode=True)
        if self.fell:
            return {"succeeded": False, "failure_code": "FELL_DOCK"}

        self.current_phase = f"touch_inspect:{entity['id']}"
        axy = self.data.qpos[0:2].astype(np.float32).copy()
        ayaw = math.atan2(float(center[1] - axy[1]), float(center[0] - axy[0]))
        f_open = np.array(gu.INSPIRE_12_OPEN_ANGLES, dtype=np.float32)
        q_arm_seed = self.default_dex26[:14].copy()
        p_start = self.data.site_xpos[self.r_palm_sid].copy()
        sz = entity.get("size_m", [0.15, 0.15, 0.20])
        p_touch = np.array([float(center[0]) - 0.10 * float(fwd[0]), float(center[1]) - 0.10 * float(fwd[1]), float(center[2]) + 0.15 * float(sz[2])], dtype=np.float64)
        for st in range(55):
            if self.fell:
                break
            a = min(1.0, (st + 1) / 40.0)
            p_des = (1.0 - a) * p_start + a * p_touch
            q_arm = self._solve_arm_ik(r_palm_tgt=p_des, q_arm_seed=q_arm_seed)
            q_arm_seed = 0.72 * q_arm_seed + 0.28 * q_arm
            self._step_once(vel_cmd=self._anchor_hold_cmd(axy, ayaw, min_esdf_guard=0.26), dex26_override=np.concatenate([q_arm_seed, f_open]).astype(np.float32), dex26_blend=a)
        for st in range(45):
            if self.fell:
                break
            a = min(1.0, (st + 1) / 35.0)
            self._step_once(vel_cmd=self._anchor_hold_cmd(axy, ayaw, min_esdf_guard=0.28), dex26_override=np.concatenate([q_arm_seed, f_open]).astype(np.float32), dex26_blend=max(0.0, 1.0 - a))
        return {"succeeded": not self.fell, "target": entity["id"]}

    def execute_perform_skill(self, skill_name: str, duration_s: float = 3.6) -> dict[str, Any]:
        """Execute expressive whole-body 29-DoF + Inspire 5-finger skills (`wave`, `celebrate`, `bow`, `salute`)."""
        sk = str(skill_name).lower()
        self.current_phase = f"perform_skill:{sk}"
        axy = self.data.qpos[0:2].astype(np.float32).copy()
        ayaw = quat_to_yaw_np(self.data.qpos[3:7])
        f_open = np.array(gu.INSPIRE_12_OPEN_ANGLES, dtype=np.float32)
        n_steps = int(round(duration_s * 50))
        for st in range(n_steps):
            if self.fell:
                break
            t = st * 0.02
            env = min(1.0, st / 25.0, max(0.0, (n_steps - st) / 25.0))
            d26 = self.default_dex26.copy()
            d26[14:26] = f_open
            w_lean = 0.0
            if "wave" in sk or "greet" in sk or "挥" in sk:
                # Raise right arm high & wave forearm/wrist smoothly with open 5-finger hand!
                d26[7] = -1.65  # right_shoulder_pitch
                d26[8] = -0.55  # right_shoulder_roll
                d26[9] = -0.15 + 0.35 * math.sin(2.0 * math.pi * 1.45 * t)  # right_shoulder_yaw
                d26[10] = 0.38 + 0.25 * math.sin(2.0 * math.pi * 1.45 * t)  # right_elbow
                d26[11] = 0.35 * math.sin(2.0 * math.pi * 1.45 * t)  # right_wrist_roll
            elif "celebrate" in sk or "cheer" in sk or "欢呼" in sk:
                osc = 0.22 * math.sin(2.0 * math.pi * 1.6 * t)
                d26[0] = -2.05 + osc; d26[1] = 0.45; d26[3] = 0.20
                d26[7] = -2.05 - osc; d26[8] = -0.45; d26[10] = 0.20
            elif "bow" in sk or "鞠躬" in sk:
                w_lean = 0.22 * env
                d26[0] = 0.15; d26[7] = 0.15
            else:
                # Default expressive right-hand salute / wave
                d26[7] = -1.45; d26[8] = -0.35; d26[10] = 0.55 + 0.20 * math.sin(2.0 * math.pi * 1.2 * t)
            self._step_once(vel_cmd=self._anchor_hold_cmd(axy, ayaw, min_esdf_guard=0.28), dex26_override=d26, dex26_blend=env, waist_pitch_lean=w_lean)
        return {"succeeded": not self.fell, "skill": sk}


def _pick_spawn_for_object(em: ESDFMap, scene: dict[str, Any], obj_meta: dict[str, Any]) -> tuple[np.ndarray, float]:
    dock0 = compute_table_edge_dock(em, np.asarray(obj_meta["center"], dtype=np.float32))
    spawns = scene.get("spawn_candidates", [])
    best_sp = None
    for sp in spawns:
        px, py = (float(sp["xy"][0]), float(sp["xy"][1])) if isinstance(sp, dict) else (float(sp[0]), float(sp[1]))
        clr_sp, _, _ = em.query(px, py)
        d_dock = math.hypot(px - dock0["dock_xy"][0], py - dock0["dock_xy"][1])
        if 1.6 <= d_dock <= 3.8 and clr_sp >= 0.75:
            if best_sp is None or abs(d_dock - 2.3) < best_sp[0]:
                best_sp = (abs(d_dock - 2.3), np.array([px, py], dtype=np.float32))
    spawn_xy = best_sp[1] if best_sp else np.array([float(dock0["dock_xy"][0]) - 1.5, float(dock0["dock_xy"][1])], dtype=np.float32)
    spawn_yaw = math.atan2(float(obj_meta["center"][1] - spawn_xy[1]), float(obj_meta["center"][0] - spawn_xy[0]))
    return spawn_xy, spawn_yaw


def _surface_has_reachable_edge(em: ESDFMap, surf: dict[str, Any]) -> bool:
    dc = surf["center"]
    dh = surf["half_size"]
    dtz = float(surf["top_z"])
    edge_pts = [
        np.array([float(dc[0]), float(dc[1]) + float(dh[1]) - 0.14, dtz], dtype=np.float32),
        np.array([float(dc[0]), float(dc[1]) - float(dh[1]) + 0.14, dtz], dtype=np.float32),
        np.array([float(dc[0]) + float(dh[0]) - 0.14, float(dc[1]), dtz], dtype=np.float32),
        np.array([float(dc[0]) - float(dh[0]) + 0.14, float(dc[1]), dtz], dtype=np.float32),
    ]
    for pt in edge_pts:
        d = compute_table_edge_dock(em, pt)
        if d["reachable_for_true_contact"] or d["dock_dist_m"] <= 0.56:
            return True
    return False


def _select_scene_target_from_plan(
    plan: dict[str, Any],
    scene: dict[str, Any],
    affordances: dict[str, dict[str, Any]],
    fallback_obj_id: str,
    fallback_dest_id: str,
    em: ESDFMap | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Extract the primary manipulable object & destination surface from an LLM task graph, auto-replanning unreachable picks/tables."""
    from llm_task_graph_planner import LLMTaskGraphPlanner

    actions = list(plan.get("actions", []))
    obj_by_id = {o["id"]: o for o in scene.get("interactive_objects", [])}
    surf_by_id = {s["id"]: s for s in scene.get("surfaces", [])}
    chosen_obj = obj_by_id.get(fallback_obj_id, scene["interactive_objects"][0])
    chosen_dst = surf_by_id.get(fallback_dest_id, scene["surfaces"][0])
    replan_helper = LLMTaskGraphPlanner(use_local_qwen=False)

    fixed_actions = []
    reroute_map: dict[str, dict[str, Any]] = {}
    for act in actions:
        a = dict(act)
        if a["action"] == "push_object" and "entity" in a:
            ent = a["entity"]
            af = affordances.get(ent["id"], {})
            if not af.get("reachable_for_true_contact", False):
                rec = replan_helper.replan_on_grasp_failure(
                    plan, a, {"failure_code": "GRASP_UNREACHABLE_FOR_TRUE_CONTACT", "reason": af.get("reach_status", "too far from table edge")}, scene, affordances
                )
                print(
                    f"  [GRASP-AWARE LLM AUTO-REPLAN] Push target '{ent['id']}' unreachable (dock={af.get('dock_dist_m', 9.9):.2f}m) -> "
                    f"{rec['recovery_note']}",
                    flush=True,
                )
                orig_id = ent["id"]
                a = rec["updated_action"]
                ent = a["entity"]
                reroute_map[orig_id] = ent
            if ent["id"] in obj_by_id:
                chosen_obj = obj_by_id[ent["id"]]
        elif a["action"] == "in_situ_pick_carry_place":
            ent = a["entity"]
            af = affordances.get(ent["id"], {})
            if not af.get("reachable_for_true_contact", False):
                rec = replan_helper.replan_on_grasp_failure(
                    plan, a, {"failure_code": "GRASP_UNREACHABLE_FOR_TRUE_CONTACT", "reason": af.get("reach_status", "too far from table edge")}, scene, affordances
                )
                print(
                    f"  [GRASP-AWARE LLM AUTO-REPLAN] '{ent['id']}' unreachable (dock={af.get('dock_dist_m', 9.9):.2f}m) -> "
                    f"{rec['recovery_note']}",
                    flush=True,
                )
                orig_id = ent["id"]
                a = rec["updated_action"]
                ent = a["entity"]
                reroute_map[orig_id] = ent
            if ent["id"] in obj_by_id:
                chosen_obj = obj_by_id[ent["id"]]
            cand_dst = surf_by_id.get(a["dest_surface"]["id"]) if a.get("dest_surface") else chosen_dst
            if cand_dst is None:
                cand_dst = chosen_dst
            if em is not None and not _surface_has_reachable_edge(em, cand_dst):
                # Auto-reroute armchair-blocked destination table -> closest edge-reachable table/surface!
                valid_surfs = [
                    s for s in scene.get("surfaces", [])
                    if s["id"] != cand_dst["id"] and _surface_has_reachable_edge(em, s)
                    and math.hypot(s["center"][0] - chosen_obj["center"][0], s["center"][1] - chosen_obj["center"][1]) > 1.2
                ]
                if valid_surfs:
                    # Prefer fallback_dest_id if reachable, else closest reachable table
                    pref = [s for s in valid_surfs if s["id"] == fallback_dest_id]
                    new_dst = pref[0] if pref else min(
                        valid_surfs,
                        key=lambda s: math.hypot(s["center"][0] - cand_dst["center"][0], s["center"][1] - cand_dst["center"][1]),
                    )
                    print(
                        f"  [GRASP-AWARE LLM AUTO-REPLAN] Destination '{cand_dst['id']}' edge blocked by chairs -> "
                        f"rerouted to edge-reachable '{new_dst['id']}' (top_z={new_dst['top_z']}m).",
                        flush=True,
                    )
                    cand_dst = new_dst
            chosen_dst = cand_dst
            a["dest_surface"] = chosen_dst
        fixed_actions.append(a)
    if reroute_map:
        for a in fixed_actions:
            if a["action"] in ("explore_find", "navigate_to") and a.get("entity", {}).get("id") in reroute_map:
                a["entity"] = reroute_map[a["entity"]["id"]]
    return chosen_obj, chosen_dst, fixed_actions


def _execute_task_graph(
    exe: TrueContactDexExecutor,
    plan: dict[str, Any],
    actions: list[dict[str, Any]],
    scene: dict[str, Any],
    affordances: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Execute every step in the Grasp-Aware LLM task graph with live closed-loop failure recovery."""
    from llm_task_graph_planner import LLMTaskGraphPlanner

    step_results: list[dict[str, Any]] = []
    pick_res: dict[str, Any] | None = None
    replan_helper = LLMTaskGraphPlanner(use_local_qwen=False)
    for idx, act in enumerate(actions):
        if exe.fell:
            break
        atype = act["action"]
        print(f"  [STEP {idx + 1}/{len(actions)}] {atype} ...", flush=True)
        if atype in ("explore_find", "navigate_to"):
            # Skip redundant navigate_to immediately preceding pick_carry_place on the same object
            if idx + 1 < len(actions) and actions[idx + 1]["action"] == "in_situ_pick_carry_place":
                if actions[idx + 1]["entity"]["id"] == act["entity"]["id"]:
                    print(f"    -> merged into true-contact table-edge approach for {act['entity']['id']}", flush=True)
                    continue
            r = exe.execute_navigate_to(act["entity"])
            step_results.append({"action": atype, **r})
        elif atype == "in_situ_pick_carry_place":
            obj_m = act["entity"]
            dst_s = act["dest_surface"]
            gmode = act.get("grasp_mode", "auto")
            ghand = act.get("hand", "both" if gmode == "bimanual_power_wrap" else "right")
            r = exe.execute_true_contact_pick_carry_place(obj_m, dst_s, grasp_mode=gmode, hand=ghand)
            if (not r.get("succeeded", False)) and r.get("failure_code") == "PURE_PHYSICS_LIFT_SLIPPED" and gmode == "single_hand_pinch":
                rec = replan_helper.replan_on_grasp_failure(plan, act, r, scene, affordances)
                print(f"  [CLOSED-LOOP GRASP RECOVERY] {rec['recovery_note']}", flush=True)
                ra = rec["updated_action"]
                r = exe.execute_true_contact_pick_carry_place(ra["entity"], dst_s, grasp_mode=ra["grasp_mode"], hand=ra["hand"])
            pick_res = r
            step_results.append({"action": atype, **r})
        elif atype in ("touch_inspect", "touch_in_situ", "inspect_in_situ"):
            r = exe.execute_touch_inspect(act["entity"])
            step_results.append({"action": atype, **r})
        elif atype == "perform_skill":
            sk = act.get("clip") or act.get("skill_name") or act.get("skill") or "wave"
            r = exe.execute_perform_skill(sk)
            step_results.append({"action": atype, **r})
        else:
            print(f"    -> unsupported action '{atype}', skipping", flush=True)

    all_ok = (not exe.fell) and all(sr.get("succeeded", False) for sr in step_results)
    out = dict(pick_res) if pick_res is not None else {
        "succeeded": all_ok,
        "zero_teleport_verified": bool(exe.max_obj_step_jump_cm < 5.0),
        "max_obj_step_jump_cm": round(float(exe.max_obj_step_jump_cm), 2),
        "peak_hand_obj_contacts": int(exe.peak_contact_count),
        "peak_hand_obj_force_n": round(float(exe.peak_contact_force_n), 2),
    }
    out["succeeded"] = bool(all_ok)
    out["plan_backend"] = plan.get("backend", "LLMTaskGraphPlanner")
    out["step_results"] = step_results
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Week 18 True-Contact Zero-Teleport DexGraspAnything G1-Inspire Agent")
    ap.add_argument("--g1_xml", default=str(REPO_ROOT / "assets_robots/g1_description/g1_29dof_inspire.xml"))
    ap.add_argument("--compiled_scene", default=str(REPO_ROOT / "assets_compiled/ai55_002_lounge_v2"))
    ap.add_argument("--loco_onnx", default=str(REPO_ROOT / "checkpoints/g1_23dof_policy.onnx"))
    ap.add_argument("--object_id", default="ai55_002_prop_170")
    ap.add_argument("--dest_surface_id", default="ai55_002_furniture_109")
    ap.add_argument("--grasp_mode", default="auto", choices=["auto", "single_hand_pinch", "bimanual_power_wrap"])
    ap.add_argument("--hand", default="right", choices=["right", "left", "both"])
    ap.add_argument("--grasp_backend", default="auto", choices=["auto", "diffusion", "optimizer"], help="Use Plan B ONNX Physics-Guided Diffusion (default when checkpoint exists) or Plan A online optimizer")
    ap.add_argument("--diff_onnx", default=str(REPO_ROOT / "checkpoints/dexgrasp_anything_inspire_diff.onnx"))
    ap.add_argument("--diff_meta", default=str(REPO_ROOT / "checkpoints/dexgrasp_anything_inspire_diff_meta.json"))
    ap.add_argument("--prompt", default=None, help="Natural language Chinese/English command planned by Grasp-Aware LLM Task-Graph Planner")
    ap.add_argument("--interactive", action="store_true", help="Interactive terminal + live MuJoCo 3D viewer REPL for natural language commands")
    ap.add_argument("--use_local_qwen", action="store_true", help="Enable local Qwen2.5 LLM inside LLMTaskGraphPlanner (otherwise fast multi-clause grasp-aware planner)")
    ap.add_argument("--viewer", action="store_true", help="Open live MuJoCo 3D viewer (run with `mjpython` on macOS)")
    ap.add_argument("--viewer_speed", type=float, default=1.0, help="Playback speed multiplier in live viewer (default 1.0x real time)")
    ap.add_argument("--no_follow", action="store_true", help="Disable camera auto-follow on robot pelvis")
    ap.add_argument("--out_dir", default=str(REPO_ROOT / "runs/w18_local"))
    ap.add_argument("--tag", default="w18_true_contact_prop170")
    args = ap.parse_args()

    cdir = Path(args.compiled_scene).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = json.loads((cdir / "compiled_scene.json").read_text())
    em = ESDFMap(cdir)

    if args.interactive:
        from llm_task_graph_planner import LLMTaskGraphPlanner

        affordances = audit_scene_grasp_affordances(cdir, em)
        planner = LLMTaskGraphPlanner(use_local_qwen=args.use_local_qwen)
        reachable = [oid for oid, af in affordances.items() if af.get("reachable_for_true_contact")]
        surfs = [f"{s['id']}({s.get('name', s['id'])})" for s in scene.get("surfaces", [])[:6]]
        print("\n=== WEEK 18 INTERACTIVE TRUE-CONTACT NATURAL-LANGUAGE AGENT ===", flush=True)
        print(f"  Scene     : {scene['scene_name']} ({len(scene.get('interactive_objects', []))} native props)", flush=True)
        print(f"  Reachable : {', '.join(reachable)}", flush=True)
        print(f"  Surfaces  : {', '.join(surfs)}", flush=True)
        print("  Examples  :")
        print("    1) 把吧台上的摆件拿到咖啡桌上放稳，然后挥挥手")
        print("    2) 走到雕塑旁边摸一下，再挥挥手")
        print("    3) 挥挥手")
        print("  Type a Chinese/English command (or 'quit' to exit):\n", flush=True)

        active_exe: TrueContactDexExecutor | None = None
        active_obj_id: str | None = None
        turn = 0
        try:
            while True:
                try:
                    user_prompt = input("[Natural Language Command] > ").strip()
                except EOFError:
                    break
                if not user_prompt or user_prompt.lower() in ("quit", "exit", "q"):
                    break
                turn += 1
                plan = planner.plan(user_prompt, scene, affordances=affordances)
                obj_meta, dest_surf, actions = _select_scene_target_from_plan(
                    plan, scene, affordances, args.object_id, args.dest_surface_id, em=em
                )
                print(f"  [PLAN ({plan.get('backend')})] {[a['action'] + '(' + (a.get('entity', {}).get('id') or a.get('clip') or a.get('skill_name') or a.get('skill', '')) + ')' for a in actions]}", flush=True)

                need_pick = any(a["action"] == "in_situ_pick_carry_place" for a in actions)
                if active_exe is None or (need_pick and obj_meta["id"] != active_obj_id) or active_exe.fell:
                    if active_exe is not None and active_exe.viewer is not None:
                        try:
                            active_exe.viewer.close()
                        except Exception:
                            pass
                    spawn_xy, spawn_yaw = _pick_spawn_for_object(em, scene, obj_meta)
                    active_exe = TrueContactDexExecutor(
                        args.g1_xml, cdir, args.loco_onnx, spawn_xy, spawn_yaw,
                        detach_obj_meta=obj_meta, dest_surface=dest_surf,
                        grasp_backend=args.grasp_backend, diff_onnx=args.diff_onnx, diff_meta=args.diff_meta,
                    )
                    active_obj_id = obj_meta["id"]
                    if args.viewer:
                        active_exe.attach_viewer(follow=(not args.no_follow), speed=args.viewer_speed)

                res = _execute_task_graph(active_exe, plan, actions, scene, affordances)
                print(
                    f"  [TURN {turn} AUDIT] survived={not active_exe.fell} succ={res.get('succeeded')} "
                    f"zero_teleport={res.get('zero_teleport_verified', True)} lift={res.get('pure_physics_lift_cm', 0):+.2f}cm "
                    f"peak_con={res.get('peak_hand_obj_contacts', 0)} pen={active_exe.max_pen_mm:.2f}mm\n",
                    flush=True,
                )
        finally:
            if active_exe is not None and active_exe.viewer is not None:
                try:
                    active_exe.viewer.close()
                except Exception:
                    pass
        return

    if args.prompt:
        from llm_task_graph_planner import LLMTaskGraphPlanner

        affordances = audit_scene_grasp_affordances(cdir, em)
        planner = LLMTaskGraphPlanner(use_local_qwen=args.use_local_qwen)
        plan = planner.plan(args.prompt, scene, affordances=affordances)
        obj_meta, dest_surf, actions = _select_scene_target_from_plan(
            plan, scene, affordances, args.object_id, args.dest_surface_id, em=em
        )
        spawn_xy, spawn_yaw = _pick_spawn_for_object(em, scene, obj_meta)
        print(f"\n=== W18 TRUE-CONTACT NATURAL-LANGUAGE AGENT [{args.tag}] ===", flush=True)
        print(f"  Prompt : {args.prompt}", flush=True)
        print(f"  Plan   : {[a['action'] + '(' + (a.get('entity', {}).get('id') or a.get('clip') or a.get('skill_name') or a.get('skill', '')) + ')' for a in actions]}", flush=True)
        print(f"  Object : {obj_meta['id']} | Dest: {dest_surf['id']} | Spawn: [{spawn_xy[0]:.2f}, {spawn_xy[1]:.2f}]", flush=True)
        exe = TrueContactDexExecutor(
            args.g1_xml, cdir, args.loco_onnx, spawn_xy, spawn_yaw,
            detach_obj_meta=obj_meta, dest_surface=dest_surf,
            grasp_backend=args.grasp_backend, diff_onnx=args.diff_onnx, diff_meta=args.diff_meta,
        )
        if args.viewer:
            exe.attach_viewer(follow=(not args.no_follow), speed=args.viewer_speed)
        res = _execute_task_graph(exe, plan, actions, scene, affordances)
        prompt_str = args.prompt
    else:
        obj_meta = next(o for o in scene["interactive_objects"] if o["id"] == args.object_id)
        dest_surf = next(s for s in scene["surfaces"] if s["id"] == args.dest_surface_id)
        spawn_xy, spawn_yaw = _pick_spawn_for_object(em, scene, obj_meta)

        print(f"\n=== W18 TRUE-CONTACT ZERO-TELEPORT AGENT [{args.tag}] ===", flush=True)
        print(f"  Object : {obj_meta['id']} ({obj_meta['category']}, size={obj_meta['size_m']}, z=[{obj_meta['z_min']},{obj_meta['z_max']}])", flush=True)
        print(f"  Dest   : {dest_surf['id']} (top_z={dest_surf['top_z']}m)", flush=True)
        print(f"  Spawn  : [{spawn_xy[0]:.2f}, {spawn_xy[1]:.2f}] yaw={spawn_yaw:.2f}rad", flush=True)

        exe = TrueContactDexExecutor(
            args.g1_xml, cdir, args.loco_onnx, spawn_xy, spawn_yaw,
            detach_obj_meta=obj_meta, dest_surface=dest_surf,
            grasp_backend=args.grasp_backend, diff_onnx=args.diff_onnx, diff_meta=args.diff_meta,
        )
        if args.viewer:
            exe.attach_viewer(follow=(not args.no_follow), speed=args.viewer_speed)
        res = exe.execute_true_contact_pick_carry_place(obj_meta, dest_surf, grasp_mode=args.grasp_mode, hand=args.hand)
        prompt_str = f"走到吧台边缘近距离用Inspire五指灵巧手真实接触并纯物理抓起摆件{obj_meta['id']}，零瞬移搬运到咖啡桌{dest_surf['id']}上轻放"

    report = {
        "tag": args.tag,
        "scene_name": scene["scene_name"],
        "prompt": prompt_str,
        "object_id": obj_meta["id"],
        "dest_surface_id": dest_surf["id"],
        "survived": not exe.fell,
        "succeeded": bool(res.get("succeeded", False)),
        "zero_teleport_verified": bool(res.get("zero_teleport_verified", False)),
        "max_penetration_mm": round(exe.max_pen_mm, 2),
        "collision_steps": int(exe.collision_steps),
        "min_esdf_clearance_m": round(exe.min_esdf_clr_m, 3),
        "hit_bodies": exe.hit_body_tally,
        "duration_s": round(exe.step_idx * 0.02, 2),
        "result": res,
    }
    (out_dir / f"{args.tag}_eval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    np.savez_compressed(out_dir / f"{args.tag}_traj.npz", **exe.export_trajectory_dict())
    exe.save_contact_diagnostics_plot(out_dir / f"{args.tag}_contact_audit.png", args.tag)
    print(
        f"  [FINAL TRUE-CONTACT AUDIT] survived={report['survived']} succ={report['succeeded']} zero_teleport={report['zero_teleport_verified']} | "
        f"lift={res.get('pure_physics_lift_cm', 0):+.2f}cm peak_con={res.get('peak_hand_obj_contacts', 0)} peak_F={res.get('peak_hand_obj_force_n', 0):.1f}N | "
        f"pen={report['max_penetration_mm']:.2f}mm cols={report['collision_steps']} max_jump={res.get('max_obj_step_jump_cm', 0):.2f}cm | hits={report['hit_bodies']}",
        flush=True,
    )
    if exe.viewer is not None and exe.viewer.is_running():
        print("  [VIEWER] Simulation complete — close the MuJoCo window (or Ctrl+C) to exit.", flush=True)
        try:
            while exe.viewer.is_running():
                exe.viewer.sync()
                time.sleep(0.03)
        except KeyboardInterrupt:
            pass
        finally:
            try:
                exe.viewer.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
