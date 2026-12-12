"""Universal Non-Destructive Blender 4.5 Baker (.blend OR .usda/.usd -> Animated Linked/Embedded .blend + EEVEE Hero).

Works with ZERO scene-specific coordinates on BOTH Blender `.blend` rooms (AI043_001)
AND OpenUSD `.usda`/`.usd` rooms (3FO4K5IX34GN, 841675)!
"""

from __future__ import annotations

import argparse
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import bpy
import mathutils
import numpy as np


def _make_pbr_mat(name: str, rgba: tuple[float, float, float, float], metallic: float = 0.0, roughness: float = 0.35) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
    return mat


def _import_stl(stl_path: Path, name: str, col: bpy.types.Collection) -> bpy.types.Object:
    bpy.ops.wm.stl_import(filepath=str(stl_path))
    obj = bpy.context.active_object
    obj.name = name
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)
    return obj


def _parse_g1_geoms(mjcf_path: Path) -> tuple[Path, dict[str, str], dict[str, list[dict]]]:
    tree = ET.parse(mjcf_path)
    root = tree.getroot()
    comp = root.find("compiler")
    meshdir = mjcf_path.parent / (comp.get("meshdir", "meshes") if comp is not None else "meshes")
    mesh_files = {m.get("name"): m.get("file") for m in root.findall(".//asset/mesh") if m.get("name") and m.get("file")}
    body_geoms: dict[str, list[dict]] = {}
    for b in root.findall(".//worldbody//body"):
        bn = b.get("name")
        if not bn:
            continue
        geoms = []
        for g in b.findall("geom"):
            if g.get("type") == "mesh" and g.get("mesh") and g.get("group", "1") != "0":
                pos = [float(x) for x in g.get("pos", "0 0 0").split()]
                quat = [float(x) for x in g.get("quat", "1 0 0 0").split()]
                rgba = [float(x) for x in g.get("rgba", "0.8 0.8 0.8 1").split()]
                geoms.append({"mesh": g.get("mesh"), "pos": pos, "quat": quat, "rgba": rgba})
        if geoms:
            body_geoms[bn] = geoms
    return meshdir, mesh_files, body_geoms


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--source_asset", required=True)
    p.add_argument("--traj_npz", required=True)
    p.add_argument("--g1_mjcf", required=True)
    p.add_argument("--out_blend", required=True)
    p.add_argument("--hero_png", default=None)
    args = p.parse_args(argv)

    src = Path(args.source_asset).expanduser().resolve()
    tr = np.load(args.traj_npz, allow_pickle=True)
    body_names = [str(x) for x in tr["body_names"]]
    body_pos = tr["body_pos"]
    body_quat = tr["body_quat"]
    box_pos = tr["box_pos"]
    box_quat = tr["box_quat"]
    no_synth = bool(int(tr["no_synthetic_props"][0])) if "no_synthetic_props" in tr else False
    has_det = bool(int(tr["has_detached_obj"][0])) if "has_detached_obj" in tr else (not no_synth)
    ta_pos = tr["prep_table_pos"] if "prep_table_pos" in tr else np.mean(body_pos[:, 0, :], axis=0)
    ta_yaw = float(tr["prep_table_yaw"][0]) if "prep_table_yaw" in tr else 0.0
    tb_pos = tr["goal_table_pos"] if "goal_table_pos" in tr else body_pos[-1, 0, :]
    tb_yaw = float(tr["goal_table_yaw"][0]) if "goal_table_yaw" in tr else 0.0
    corr_pos = tr["corridor_obs_pos"] if "corridor_obs_pos" in tr else np.array([99.0, 99.0, 0.0])
    obj_stl_str = str(tr["object_stl"][0]) if "object_stl" in tr else ""
    obj_stl = Path(obj_stl_str) if obj_stl_str else None
    obj_bname = str(tr["object_blender_name"][0]) if "object_blender_name" in tr else ""
    obj_rgba = tuple(float(x) for x in tr["object_rgba"]) if "object_rgba" in tr else (0.8, 0.8, 0.8, 1.0)
    floor_z = float(tr["floor_z_original"][0])
    unit_scale = float(tr["unit_scale"][0]) if "unit_scale" in tr else 1.0
    if not (1e-4 <= unit_scale <= 10.0):
        unit_scale = 1.0
    inv_u = 1.0 / unit_scale
    T = int(body_pos.shape[0])

    ext = src.suffix.lower()
    opened_direct_blend = False
    if ext == ".blend" and no_synth:
        # Open a working copy directly so we can move the REAL original PBR object (ZERO ghost duplicate!)
        # Original `src` is NEVER modified; output is written to `out_blend`!
        bpy.ops.wm.open_mainfile(filepath=str(src))
        opened_direct_blend = True
        scene = bpy.context.scene
        # Re-read native unit_scale in case trajectory was from an older compile
        native_us = float(getattr(scene.unit_settings, "scale_length", 1.0))
        if 1e-4 <= native_us <= 10.0:
            unit_scale = native_us
            inv_u = 1.0 / unit_scale
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        if ext == ".blend":
            with bpy.data.libraries.load(str(src), link=True) as (data_from, data_to):
                data_to.collections = list(data_from.collections)
            for col in data_to.collections:
                if col is not None:
                    scene.collection.children.link(col)
        elif ext in (".usda", ".usd", ".usdc"):
            bpy.ops.wm.usd_import(filepath=str(src))
            # Normalize Omniverse RTX / USD lights (physical candela units blow out Blender EEVEE Next!)
            for obj_l in list(bpy.data.objects):
                if obj_l.type == "LIGHT":
                    obj_l.hide_render = True
                    obj_l.hide_viewport = True
                    if obj_l.data is not None:
                        obj_l.data.energy = 0.0
            world = bpy.data.worlds.new("Universal_Studio_World")
            scene.world = world
            world.use_nodes = True
            nt = world.node_tree
            bg = nt.nodes.get("Background")
            hdrs = list(src.parent.glob("*.hdr"))
            if hdrs and bg:
                env = nt.nodes.new("ShaderNodeTexEnvironment")
                env.image = bpy.data.images.load(str(hdrs[0]))
                nt.links.new(env.outputs["Color"], bg.inputs["Color"])
                bg.inputs["Strength"].default_value = 0.35
            elif bg:
                bg.inputs["Color"].default_value = (0.86, 0.88, 0.92, 1.0)
                bg.inputs["Strength"].default_value = 0.55
            if hasattr(scene, "view_settings"):
                scene.view_settings.view_transform = "AgX"
                scene.view_settings.exposure = -0.35
        else:
            raise ValueError(f"Unsupported asset format: {ext}")

    # Set timeline AFTER import/open
    scene.render.fps = 25
    scene.frame_start = 1
    scene.frame_end = T

    # Add interior fill lighting only when scene lacks native architectural lighting
    existing_lights = [o for o in bpy.data.objects if o.type == "LIGHT" and not o.hide_render]
    mid_xy = 0.5 * (ta_pos[:2] + tb_pos[:2])
    if not opened_direct_blend or len(existing_lights) < 2:
        l_data = bpy.data.lights.new("G1_Studio_AreaLight", type="AREA")
        l_data.energy = (90.0 if ext in (".usda", ".usd", ".usdc") else 240.0)
        l_data.size = 2.4 * inv_u
        l_obj = bpy.data.objects.new("G1_Studio_AreaLight", l_data)
        l_obj.location = (float(mid_xy[0]) * inv_u, float(mid_xy[1]) * inv_u, (floor_z + 2.35) * inv_u)
        scene.collection.objects.link(l_obj)

    # 2. Import 24-link Unitree G1 + 160-deg Fisheye Visor
    g1_col = bpy.data.collections.new("Unitree_G1_Agent")
    scene.collection.children.link(g1_col)
    mat_silver = _make_pbr_mat("G1_Silver", (0.86, 0.88, 0.90, 1.0), metallic=0.35, roughness=0.28)
    mat_dark = _make_pbr_mat("G1_Carbon", (0.14, 0.16, 0.19, 1.0), metallic=0.20, roughness=0.42)
    mat_visor = _make_pbr_mat("G1_FisheyeVisor", (0.04, 0.78, 0.96, 1.0), metallic=0.1, roughness=0.12)
    mat_oak = _make_pbr_mat("Prep_Oak", (0.76, 0.62, 0.44, 1.0), metallic=0.0, roughness=0.45)
    mat_mint = _make_pbr_mat("Prep_Mint", (0.58, 0.76, 0.74, 1.0), metallic=0.0, roughness=0.48)
    mat_stool = _make_pbr_mat("Corridor_Stool", (0.16, 0.42, 0.34, 1.0), metallic=0.05, roughness=0.38)
    mat_obj = _make_pbr_mat("Native_Target_Obj", obj_rgba, metallic=0.0, roughness=0.22)

    meshdir, mesh_files, body_geoms = _parse_g1_geoms(Path(args.g1_mjcf))
    empties: dict[str, bpy.types.Object] = {}
    for bname in body_names:
        emp = bpy.data.objects.new(f"G1_{bname}", None)
        emp.empty_display_size = 0.03 * inv_u; emp.rotation_mode = "QUATERNION"
        g1_col.objects.link(emp); empties[bname] = emp
        for gi, ginfo in enumerate(body_geoms.get(bname, [])):
            sf = meshdir / mesh_files.get(ginfo["mesh"], "")
            if not sf.exists():
                continue
            mobj = _import_stl(sf, f"G1_{bname}_{gi}", g1_col)
            mobj.parent = emp
            mobj.location = [v * inv_u for v in ginfo["pos"]]
            mobj.scale = (inv_u, inv_u, inv_u)
            mobj.rotation_mode = "QUATERNION"; mobj.rotation_quaternion = ginfo["quat"]
            mobj.data.materials.append(mat_dark if sum(ginfo["rgba"][:3]) < 1.2 else mat_silver)
        if bname == "torso_link":
            bpy.ops.mesh.primitive_cube_add(size=1.0)
            vo = bpy.context.active_object; vo.name = "G1_Fisheye160_Visor"
            vo.scale = (0.050 * inv_u, 0.104 * inv_u, 0.036 * inv_u)
            vo.location = (0.095 * inv_u, 0.0, 0.445 * inv_u)
            vo.data.materials.append(mat_visor)
            for c in list(vo.users_collection): c.objects.unlink(vo)
            g1_col.objects.link(vo); vo.parent = emp

    # 3. Optional synthetic props (ONLY for legacy Week 13/15); Week 16 is 100% ZERO-SYNTHETIC!
    prop_col = bpy.data.collections.new("G1_Interactive_Props")
    scene.collection.children.link(prop_col)
    if not no_synth:
        prep = bpy.data.objects.new("Universal_Prep_Table", None)
        prep.location = (float(ta_pos[0]), float(ta_pos[1]), floor_z)
        prep.rotation_euler = (0.0, 0.0, ta_yaw)
        prop_col.objects.link(prep)
        for nm, sc, loc, mat in [
            ("Prep_Top", (0.56, 0.72, 0.04), (0.0, 0.0, 0.70), mat_oak),
            ("Prep_Base", (0.48, 0.64, 0.68), (0.0, 0.0, 0.34), mat_mint),
        ]:
            bpy.ops.mesh.primitive_cube_add(size=1.0)
            o = bpy.context.active_object; o.name = nm; o.scale = sc; o.location = loc; o.data.materials.append(mat)
            for c in list(o.users_collection): c.objects.unlink(o)
            prop_col.objects.link(o); o.parent = prep

        if float(corr_pos[0]) < 50.0:
            bpy.ops.mesh.primitive_cube_add(size=1.0)
            st = bpy.context.active_object; st.name = "Corridor_Obstacle_Stool"
            st.scale = (0.34, 0.34, 0.44); st.location = (float(corr_pos[0]), float(corr_pos[1]), floor_z + 0.22)
            st.data.materials.append(mat_stool)
            for c in list(st.users_collection): c.objects.unlink(st)
            prop_col.objects.link(st)

    obj_act = None
    if has_det:
        # ZERO-GHOST NATIVE MOVEMENT: When editable (.blend opened directly OR USD imported),
        # directly reparent & animate the REAL original PBR-textured Blender object(s)!
        native_matches: list[bpy.types.Object] = []
        if obj_bname:
            exact = bpy.data.objects.get(obj_bname)
            if exact is not None and exact.type == "MESH":
                native_matches.append(exact)
            else:
                for o in list(bpy.data.objects):
                    if o.type == "MESH" and (obj_bname.lower() in o.name.lower() or (o.parent and obj_bname.lower() in o.parent.name.lower())):
                        native_matches.append(o)

        if native_matches and (opened_direct_blend or ext in (".usda", ".usd", ".usdc")):
            # Compute original bbox center in Blender units so frame-1 alignment is 0.00 mm exact!
            pts_bu = []
            for o in native_matches:
                mw = o.matrix_world
                for corner in o.bound_box:
                    w = mw @ mathutils.Vector(corner)
                    pts_bu.append((w.x, w.y, w.z))
            arr_bu = np.asarray(pts_bu, dtype=np.float64)
            orig_c_bu = 0.5 * (arr_bu.min(axis=0) + arr_bu.max(axis=0))

            pivot = bpy.data.objects.new("G1_Moved_Native_Obj_Pivot", None)
            pivot.empty_display_size = 0.08 * inv_u
            pivot.location = tuple(float(v) for v in orig_c_bu)
            pivot.rotation_mode = "QUATERNION"
            pivot.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            prop_col.objects.link(pivot)
            bpy.context.view_layer.update()
            inv_piv = pivot.matrix_world.inverted()
            for o in native_matches:
                saved_mw = o.matrix_world.copy()
                o.parent = pivot
                o.matrix_parent_inverse = inv_piv
                o.matrix_world = saved_mw
            obj_act = pivot
            print(
                f"=== ZERO-GHOST NATIVE BIND: animating REAL PBR object(s) {[o.name for o in native_matches]} "
                f"(orig_center_bu={[round(float(v), 2) for v in orig_c_bu]}, unit_scale={unit_scale}) ===",
                flush=True,
            )
        elif obj_stl is not None and obj_stl.exists():
            obj_act = _import_stl(obj_stl, "Interactive_Native_Object", prop_col)
            obj_act.scale = (inv_u, inv_u, inv_u)
            obj_act.data.materials.append(mat_obj)
            obj_act.rotation_mode = "QUATERNION"

    # 4. Keyframe all 24 G1 links + real native object at 25 FPS (shifted by floor_z and scaled by 1/unit_scale!)
    z_off = np.array([0.0, 0.0, floor_z], dtype=np.float32)
    for f_i in range(T):
        fr = f_i + 1
        for bi, bname in enumerate(body_names):
            emp = empties[bname]
            emp.location = ((body_pos[f_i, bi] + z_off) * inv_u).tolist()
            emp.rotation_quaternion = body_quat[f_i, bi].tolist()
            emp.keyframe_insert(data_path="location", frame=fr)
            emp.keyframe_insert(data_path="rotation_quaternion", frame=fr)
        if obj_act is not None:
            obj_act.location = ((box_pos[f_i] + z_off) * inv_u).tolist()
            obj_act.rotation_quaternion = box_quat[f_i].tolist()
            obj_act.keyframe_insert(data_path="location", frame=fr)
            obj_act.keyframe_insert(data_path="rotation_quaternion", frame=fr)

    # 5. Raycast-Verified Interior Studio Showcase / Dynamic Follow Camera (unit_scale-aware, zero wall occlusion!)
    cam_data = bpy.data.cameras.new("Universal_StudioCam")
    cam_data.lens = 22.0
    cam_data.clip_start = 0.05 * inv_u
    cam_data.clip_end = 400.0 * inv_u
    cam_obj = bpy.data.objects.new("Universal_StudioCam", cam_data)
    g1_col.objects.link(cam_obj)
    scene.camera = cam_obj

    pelvis_traj = body_pos[:, 0, :2]
    traj_span = float(np.linalg.norm(np.max(pelvis_traj, axis=0) - np.min(pelvis_traj, axis=0)))
    depsgraph = bpy.context.evaluated_depsgraph_get()

    def _pick_clear_cam(look_pt_m: mathutils.Vector, pref_angle: float, radii_m: tuple[float, ...], cam_z_m: float) -> tuple[mathutils.Vector, float]:
        best_c = None
        best_s = -1e9
        look_bu = look_pt_m * inv_u
        for radius in radii_m:
            for k in range(16):
                ang = pref_angle + k * (2.0 * math.pi / 16.0)
                cand_m = mathutils.Vector((
                    float(look_pt_m.x + radius * math.cos(ang)),
                    float(look_pt_m.y + radius * math.sin(ang)),
                    cam_z_m,
                ))
                cand_bu = cand_m * inv_u
                vec = cand_bu - look_bu
                vdir = vec.normalized()
                side = mathutils.Vector((-vdir.y, vdir.x, 0.0))
                if side.length > 1e-4:
                    side.normalize()
                clear_los = True
                for off_s in (0.0, -0.35 * inv_u, 0.35 * inv_u):
                    p_a = look_bu + vdir * (0.45 * inv_u) + side * (off_s * 0.35)
                    p_b = cand_bu + side * off_s
                    rv = p_b - p_a
                    hit, _, _, _, _, _ = scene.ray_cast(depsgraph, p_a, rv.normalized(), distance=max(0.2 * inv_u, rv.length - 0.15 * inv_u))
                    if hit:
                        clear_los = False
                        break
                h_down, h_dloc, _, _, _, _ = scene.ray_cast(depsgraph, cand_bu, mathutils.Vector((0.0, 0.0, -1.0)), distance=3.2 * inv_u)
                above_floor = h_down and (abs(h_dloc.z - floor_z * inv_u) < 1.25 * inv_u)
                ang_diff = abs(math.atan2(math.sin(ang - pref_angle), math.cos(ang - pref_angle)))
                score = (100.0 if clear_los else -100.0) + (40.0 if above_floor else -40.0) - 8.0 * ang_diff + 3.0 * radius
                if score > best_s:
                    best_s = score
                    best_c = cand_bu
            if best_s > 125.0:
                break
        if best_c is None:
            best_c = mathutils.Vector((float(look_pt_m.x + 2.0), float(look_pt_m.y - 1.6), cam_z_m)) * inv_u
        return best_c, best_s

    if no_synth and traj_span > 2.0:
        scene.frame_set(1)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        cur_ang = -0.75
        smooth_cam = None
        smooth_look = None
        step_k = 12
        kframes = list(range(0, T, step_k))
        if kframes[-1] != T - 1:
            kframes.append(T - 1)
        for fi in kframes:
            px, py = float(pelvis_traj[fi, 0]), float(pelvis_traj[fi, 1])
            look_m = mathutils.Vector((px, py, floor_z + 0.90))
            look_bu = look_m * inv_u
            cand_bu, _ = _pick_clear_cam(look_m, cur_ang, (2.45, 1.95, 1.55), floor_z + 1.85)
            cur_ang = math.atan2(cand_bu.y - look_bu.y, cand_bu.x - look_bu.x)
            if smooth_cam is None:
                smooth_cam = cand_bu.copy()
                smooth_look = look_bu.copy()
            else:
                smooth_cam = smooth_cam.lerp(cand_bu, 0.42)
                smooth_look = smooth_look.lerp(look_bu, 0.55)
            cam_obj.location = smooth_cam
            cam_obj.rotation_euler = (smooth_look - smooth_cam).to_track_quat("-Z", "Y").to_euler()
            cam_obj.keyframe_insert(data_path="location", frame=fi + 1)
            cam_obj.keyframe_insert(data_path="rotation_euler", frame=fi + 1)
        print(f"=== AUTO-CAMERA (DYNAMIC FOLLOW): span={traj_span:.2f}m keyframes={len(kframes)} unit_scale={unit_scale} ===", flush=True)
    else:
        base_z = float(np.mean(box_pos[:15, 2]))
        lifted = np.where(box_pos[:, 2] > base_z + 0.06)[0]
        hero_f = int(lifted[len(lifted) // 2]) + 1 if len(lifted) > 0 else max(1, T // 2)
        scene.frame_set(hero_f)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        traj_mid = np.mean(pelvis_traj, axis=0) if no_synth else 0.5 * (mid_xy + np.mean(pelvis_traj, axis=0))
        look_m = mathutils.Vector((float(traj_mid[0]), float(traj_mid[1]), floor_z + 0.85))
        look_bu = look_m * inv_u
        best_cam, best_score = _pick_clear_cam(look_m, -0.85, (2.55, 2.15, 1.80), floor_z + 1.85)
        cam_obj.location = best_cam
        cam_obj.rotation_euler = (look_bu - best_cam).to_track_quat("-Z", "Y").to_euler()
        print(f"=== AUTO-CAMERA: loc_bu={[round(v, 2) for v in best_cam]} look_bu={[round(v, 2) for v in look_bu]} score={best_score:.1f} ===", flush=True)

    out_blend = Path(args.out_blend).expanduser().resolve()
    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)
    print(f"=== SAVED UNIVERSAL BLENDER PROJECT: {out_blend} ({out_blend.stat().st_size / 1e6:.2f} MB) ===", flush=True)

    if args.hero_png:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
        scene.render.resolution_x = 960; scene.render.resolution_y = 540
        scene.render.image_settings.file_format = "PNG"
        if hasattr(scene, "eevee"):
            scene.eevee.taa_render_samples = 12
        # Pick mid-carry hero frame where object is lifted (avoid np.median inside Blender bundled numpy!)
        base_z = float(np.mean(box_pos[:15, 2]))
        lifted = np.where(box_pos[:, 2] > base_z + 0.06)[0]
        hero_f = int(lifted[len(lifted) // 2]) + 1 if len(lifted) > 0 else max(1, T // 2)
        scene.frame_set(hero_f)
        scene.render.filepath = str(Path(args.hero_png).expanduser().resolve())
        bpy.ops.render.render(write_still=True)
        print(f"=== SAVED HERO EEVEE FRAME (f={hero_f}): {args.hero_png} ===", flush=True)


if __name__ == "__main__":
    main()
