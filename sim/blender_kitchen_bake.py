"""Bake MuJoCo 50 Hz Physically Simulated Unitree G1 23-DoF + Interacted Kitchen Crate
directly into a lightweight, NON-DESTRUCTIVE Linked Blender 4.5 Project:
  `AI043_001_G1_Interactive.blend` (< 12 MB!)

Key Properties:
  - 100% NON-DESTRUCTIVE: Original `AI043_001_Blender.blend` (586 MB) is NEVER modified!
  - Uses Blender Library Linking (`link=True`) for all 348 room objects (skipping only the single
    walkway chair `AI43_001_014.001` so G1 has a clear physical path to the Oak Dining Table).
  - Imports all real Unitree G1 23-DoF STL link meshes + cyan 160-deg fisheye visor + real wooden crate.
  - Keyframes every G1 body & the 6-DoF rigid-body crate at 25 FPS from MuJoCo's physics trajectory.
  - Renders a 6-frame photorealistic Blender EEVEE studio storyboard PNG!

Usage:
  /Applications/Blender.app/Contents/MacOS/Blender --background --python sim/blender_kitchen_bake.py -- \
      --source_blend ~/Downloads/AI43_001/AI043_001_Blender.blend \
      --traj_npz assets/w11_kitchen_g1_traj.npz \
      --g1_mjcf assets_robots/g1_description/g1_23dof.xml \
      --out_blend ~/Downloads/AI43_001/AI043_001_G1_Interactive.blend \
      --render_dir assets
"""

from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import bpy
import mathutils
import numpy as np


def _parse_args() -> dict[str, str]:
    argv = sys.argv
    extra = argv[argv.index("--") + 1 :] if "--" in argv else []
    out: dict[str, str] = {}
    i = 0
    while i < len(extra):
        if extra[i].startswith("--") and i + 1 < len(extra):
            out[extra[i][2:]] = extra[i + 1]
            i += 2
        else:
            i += 1
    return out


def _make_pbr_mat(name: str, color: tuple[float, float, float, float], metallic: float = 0.0, roughness: float = 0.45, emission: float = 0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
        if emission > 0.0 and "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = color
            bsdf.inputs["Emission Strength"].default_value = emission
    return mat


def _parse_g1_xml_geoms(mjcf_path: Path) -> tuple[Path, dict[str, str], dict[str, list[dict]]]:
    """Parse meshdir, mesh name -> STL file, and body name -> list of visual mesh geoms."""
    tree = ET.parse(mjcf_path)
    root = tree.getroot()
    comp = root.find("compiler")
    meshdir = mjcf_path.parent / (comp.attrib.get("meshdir", "meshes") if comp is not None else "meshes")
    mesh_files: dict[str, str] = {}
    asset = root.find("asset")
    if asset is not None:
        for m in asset.findall("mesh"):
            f = m.attrib.get("file", "")
            n = m.attrib.get("name") or Path(f).stem
            mesh_files[n] = f

    body_geoms: dict[str, list[dict]] = {}
    for body in root.iter("body"):
        bname = body.attrib.get("name")
        if not bname:
            continue
        seen_meshes = set()
        glist = []
        for g in body.findall("geom"):
            mname = g.attrib.get("mesh")
            if not mname or mname in seen_meshes:
                continue
            seen_meshes.add(mname)
            pos = [float(x) for x in g.attrib.get("pos", "0 0 0").split()]
            quat = [float(x) for x in g.attrib.get("quat", "1 0 0 0").split()]
            rgba = [float(x) for x in g.attrib.get("rgba", "0.7 0.7 0.7 1").split()]
            glist.append({"mesh": mname, "pos": pos, "quat": quat, "rgba": rgba})
        body_geoms[bname] = glist
    return meshdir, mesh_files, body_geoms


def _import_stl_obj(stl_path: Path, name: str, collection) -> bpy.types.Object:
    before = set(bpy.data.objects)
    bpy.ops.wm.stl_import(filepath=str(stl_path))
    created = [o for o in bpy.data.objects if o not in before]
    obj = created[0]
    obj.name = name
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    collection.objects.link(obj)
    return obj


def main() -> None:
    args = _parse_args()
    source_blend = Path(args["source_blend"]).resolve()
    traj_npz = Path(args["traj_npz"]).resolve()
    g1_mjcf = Path(args["g1_mjcf"]).resolve()
    out_blend = Path(args["out_blend"]).resolve()
    render_dir = Path(args.get("render_dir", str(traj_npz.parent))).resolve()

    # 1. Start from an empty scene (fast, < 6 MB output!)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    # 2. Link ALL original kitchen room objects NON-DESTRUCTIVELY from AI043_001_Blender.blend!
    room_col = bpy.data.collections.new("AI043_001_Kitchen_Linked")
    scene.collection.children.link(room_col)

    skip_names = {"AI43_001_013", "AI43_001_014.001", "AI43_001_015"}  # Cleared single walkway chair (frame + seat cushion) for unobstructed G1 approach!
    with bpy.data.libraries.load(str(source_blend), link=True) as (data_from, data_to):
        data_to.objects = [n for n in data_from.objects if n not in skip_names]

    linked_cam = None
    for obj in data_to.objects:
        if obj is None:
            continue
        room_col.objects.link(obj)
        if obj.type == "CAMERA" and linked_cam is None:
            linked_cam = obj

    # Add bright Scandinavian daylight studio fill lights (ensure crisp EEVEE & Cycles lighting!)
    light_col = bpy.data.collections.new("G1_Studio_Lights")
    scene.collection.children.link(light_col)

    def _add_area_light(name: str, loc: tuple, rot_deg: tuple, energy: float, size: float, color=(1.0, 0.98, 0.95)):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.size = size
        ld.color = color
        lo = bpy.data.objects.new(name=name, object_data=ld)
        lo.location = loc
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        light_col.objects.link(lo)

    _add_area_light("Kitchen_Window_Key", (-2.6, -0.8, 1.9), (62, 0, -72), energy=260.0, size=2.2)
    _add_area_light("Kitchen_Ceiling_Fill", (-0.6, -0.4, 2.35), (0, 0, 0), energy=180.0, size=2.8, color=(0.96, 0.98, 1.0))
    _add_area_light("Kitchen_Front_Bounce", (-1.1, -2.8, 1.7), (72, 0, 0), energy=120.0, size=2.0)

    # Set clean bright world ambient
    world = bpy.data.worlds.new("Kitchen_World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.85, 0.88, 0.90, 1.0)
        bg.inputs["Strength"].default_value = 0.75

    # 3. Load MuJoCo 50 Hz -> 25 FPS physics rollout
    tr = np.load(str(traj_npz), allow_pickle=True)
    fps = int(round(float(tr["fps"][0])))
    body_names = [str(x) for x in tr["body_names"]]
    body_pos = tr["body_pos"]    # [T, N, 3]
    body_quat = tr["body_quat"]  # [T, N, 4] (w, x, y, z)
    box_pos = tr["box_pos"]      # [T, 3]
    box_quat = tr["box_quat"]    # [T, 4]
    ta_pos = tr["prep_table_pos"]
    ta_yaw = float(tr["prep_table_yaw"][0])
    T = int(body_pos.shape[0])

    scene.render.fps = fps
    scene.frame_start = 1
    scene.frame_end = T

    # 4. Build Unitree G1 23-DoF Robot Collection with real STL links!
    g1_col = bpy.data.collections.new("Unitree_G1_23DoF_OmniNSM")
    scene.collection.children.link(g1_col)

    mat_silver = _make_pbr_mat("G1_Titanium_Silver", (0.76, 0.78, 0.82, 1.0), metallic=0.72, roughness=0.28)
    mat_dark = _make_pbr_mat("G1_Carbon_Obsidian", (0.10, 0.11, 0.13, 1.0), metallic=0.35, roughness=0.40)
    mat_visor = _make_pbr_mat("G1_Fisheye_Visor_Cyan", (0.04, 0.76, 0.98, 1.0), metallic=0.1, roughness=0.12, emission=3.5)
    mat_oak = _make_pbr_mat("Kitchen_Oak_Top", (0.68, 0.49, 0.29, 1.0), metallic=0.0, roughness=0.42)
    mat_mint = _make_pbr_mat("Kitchen_Mint_Base", (0.48, 0.68, 0.67, 1.0), metallic=0.0, roughness=0.38)
    mat_crate = _make_pbr_mat("Kitchen_Terracotta_Crate", (0.72, 0.22, 0.12, 1.0), metallic=0.0, roughness=0.52)

    meshdir, mesh_files, body_geoms = _parse_g1_xml_geoms(g1_mjcf)
    body_empties: dict[str, bpy.types.Object] = {}

    for bname in body_names:
        emp = bpy.data.objects.new(f"G1_{bname}", None)
        emp.empty_display_size = 0.03
        emp.rotation_mode = "QUATERNION"
        g1_col.objects.link(emp)
        body_empties[bname] = emp

        for gi, ginfo in enumerate(body_geoms.get(bname, [])):
            stl_f = meshdir / mesh_files.get(ginfo["mesh"], "")
            if not stl_f.exists():
                continue
            mobj = _import_stl_obj(stl_f, f"G1_{bname}_{ginfo['mesh']}_{gi}", g1_col)
            mobj.parent = emp
            mobj.location = ginfo["pos"]
            mobj.rotation_mode = "QUATERNION"
            mobj.rotation_quaternion = ginfo["quat"]
            is_dark = sum(ginfo["rgba"][:3]) < 1.2
            mobj.data.materials.append(mat_dark if is_dark else mat_silver)

        # Attach glowing cyan 160-deg Fisheye head camera visor on torso_link!
        if bname == "torso_link":
            bpy.ops.mesh.primitive_cube_add(size=1.0)
            vobj = bpy.context.active_object
            vobj.name = "G1_Fisheye160_Visor"
            vobj.scale = (0.050, 0.104, 0.036)
            vobj.location = (0.095, 0.0, 0.445)
            vobj.data.materials.append(mat_visor)
            for c in list(vobj.users_collection):
                c.objects.unlink(vobj)
            g1_col.objects.link(vobj)
            vobj.parent = emp

    # 5. Add Scandinavian Prep Side Table + Interacted Real Wooden Kitchen Crate!
    prop_col = bpy.data.collections.new("G1_Interactive_Props")
    scene.collection.children.link(prop_col)

    # Prep table (exact 0.72 m top matching MuJoCo table_a)
    prep_root = bpy.data.objects.new("Kitchen_Prep_SideTable", None)
    prep_root.location = (float(ta_pos[0]), float(ta_pos[1]), 0.0)
    prep_root.rotation_euler = (0.0, 0.0, ta_yaw)
    prop_col.objects.link(prep_root)

    bpy.ops.mesh.primitive_cube_add(size=1.0)
    t_top = bpy.context.active_object
    t_top.name = "PrepTable_OakTop"
    t_top.scale = (0.56, 0.72, 0.04)
    t_top.location = (0.0, 0.0, 0.70)
    t_top.data.materials.append(mat_oak)
    for c in list(t_top.users_collection): c.objects.unlink(t_top)
    prop_col.objects.link(t_top); t_top.parent = prep_root

    bpy.ops.mesh.primitive_cube_add(size=1.0)
    t_ped = bpy.context.active_object
    t_ped.name = "PrepTable_MintBase"
    t_ped.scale = (0.48, 0.64, 0.68)
    t_ped.location = (0.0, 0.0, 0.34)
    t_ped.data.materials.append(mat_mint)
    for c in list(t_ped.users_collection): c.objects.unlink(t_ped)
    prop_col.objects.link(t_ped); t_ped.parent = prep_root

    # Interacted Object: REAL NATIVE Blender Kitchen Object (white_ceramic_bowl / brown_paper_bag / ceramic_canister) OR solid wooden crate!
    native_obj_key = args.get("native_object", "")
    obj_stl_str = str(tr["object_stl"][0]) if "object_stl" in tr else ""
    obj_stl_path = Path(obj_stl_str) if obj_stl_str else None

    if native_obj_key and obj_stl_path is not None and obj_stl_path.exists():
        crate_obj = _import_stl_obj(obj_stl_path, f"Native_{native_obj_key}", prop_col)
        if "bowl" in native_obj_key:
            mat_nat = _make_pbr_mat("Native_Porcelain_White", (0.94, 0.94, 0.91, 1.0), metallic=0.0, roughness=0.14)
        elif "bag" in native_obj_key:
            mat_nat = _make_pbr_mat("Native_Kraft_PaperBag", (0.58, 0.40, 0.22, 1.0), metallic=0.0, roughness=0.78)
        else:
            mat_nat = _make_pbr_mat("Native_Ceramic_Canister", (0.86, 0.88, 0.84, 1.0), metallic=0.0, roughness=0.22)
        crate_obj.data.materials.append(mat_nat)
    else:
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        crate_obj = bpy.context.active_object
        crate_obj.name = "Interactive_Kitchen_Crate"
        crate_obj.scale = (0.20, 0.24, 0.18)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        bev = crate_obj.modifiers.new("Bevel", "BEVEL")
        bev.width = 0.008
        bev.segments = 2
        for c in list(crate_obj.users_collection):
            c.objects.unlink(crate_obj)
        prop_col.objects.link(crate_obj)
        crate_obj.data.materials.append(mat_crate)
    crate_obj.rotation_mode = "QUATERNION"

    # Optional Corridor Chair Obstacle (when baking Week 12 Bi-Level Collision-Free Scene!)
    if args.get("include_corridor_chair", "0") == "1":
        mat_chair = _make_pbr_mat("Corridor_Bentwood_Green", (0.12, 0.34, 0.26, 1.0), metallic=0.05, roughness=0.36)
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        ch_seat = bpy.context.active_object
        ch_seat.name = "Corridor_Obstacle_Stool"
        ch_seat.scale = (0.36, 0.36, 0.44)
        ch_seat.location = (-1.62, -0.42, 0.22)
        ch_seat.data.materials.append(mat_chair)
        for c in list(ch_seat.users_collection): c.objects.unlink(ch_seat)
        prop_col.objects.link(ch_seat)

    # 6. Keyframe ALL 24 G1 links + Interacted Kitchen Crate at 25 FPS!
    for f_idx in range(T):
        frame = f_idx + 1
        for bi, bname in enumerate(body_names):
            emp = body_empties[bname]
            emp.location = body_pos[f_idx, bi].tolist()
            emp.rotation_quaternion = body_quat[f_idx, bi].tolist()
            emp.keyframe_insert(data_path="location", frame=frame)
            emp.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        crate_obj.location = box_pos[f_idx].tolist()
        crate_obj.rotation_quaternion = box_quat[f_idx].tolist()
        crate_obj.keyframe_insert(data_path="location", frame=frame)
        crate_obj.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    # 7. Create Studio Showcase Camera aimed at G1 + Oak Dining Table + Kitchen
    cam_data = bpy.data.cameras.new("G1_Kitchen_StudioCam")
    cam_data.lens = 28.0
    cam_obj = bpy.data.objects.new("G1_Kitchen_StudioCam", cam_data)
    cam_obj.location = (-1.18, -3.22, 1.52)
    direction = mathutils.Vector((-0.82, 0.15, 0.78)) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    g1_col.objects.link(cam_obj)
    scene.camera = cam_obj

    # 8. Save lightweight non-destructive Linked Blender Project!
    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)
    print(f"=== SAVED LINKED BLENDER PROJECT: {out_blend} ({out_blend.stat().st_size / 1e6:.2f} MB) ===", flush=True)

    # 9. Render 6 Photorealistic Studio Keyframes via Blender 4.5 EEVEE Next!
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = 960
    scene.render.resolution_y = 540
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    if hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = 16

    # Pick 6 meaningful story frames across the rollout (Approach -> Lift -> Carry -> Place -> Wave -> Taiji)
    box_z_arr = box_pos[:, 2]
    lift_idxs = np.where(box_z_arr > 0.88)[0]
    lift_f = int(lift_idxs[min(len(lift_idxs) - 1, 6)]) + 1 if len(lift_idxs) > 0 else int(T * 0.25)
    carry_f = int(lift_idxs[len(lift_idxs) // 2]) + 1 if len(lift_idxs) > 0 else int(T * 0.44)
    place_f = int(lift_idxs[-1]) + 14 if len(lift_idxs) > 0 else int(T * 0.62)
    place_f = max(1, min(T, place_f))
    wave_f = max(1, min(T, int(place_f + (T - place_f) * 0.35)))
    taiji_f = max(1, min(T, int(place_f + (T - place_f) * 0.72)))

    pick_frames = [
        (max(1, min(T, 38)), "1. Approach Prep Table"),
        (max(1, min(T, lift_f)), "2. Lift Kitchen Crate"),
        (max(1, min(T, carry_f)), "3. Carry Across Kitchen"),
        (place_f, "4. Place on Oak Dining Table"),
        (wave_f, "5. Wave Greeting"),
        (taiji_f, "6. Post-Task Taiji"),
    ]
    rendered_paths = []
    for fi, (fr, cap) in enumerate(pick_frames):
        scene.frame_set(fr)
        fp = render_dir / f"_blender_kf_{fi}.png"
        scene.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        rendered_paths.append((str(fp), f"{cap} (f={fr})"))

    # Also save hero full-res still (Carry frame)
    hero_name = "w12_blender_native_hero.png" if args.get("native_object") else "w11_blender_kitchen_hero.png"
    scene.frame_set(pick_frames[2][0])
    scene.render.filepath = str(render_dir / hero_name)
    bpy.ops.render.render(write_still=True)

    # Also save placement still when native_object is baked!
    if args.get("native_object"):
        scene.frame_set(pick_frames[3][0])
        scene.render.filepath = str(render_dir / "w12_blender_native_placed.png")
        bpy.ops.render.render(write_still=True)

    meta = {"out_blend": str(out_blend), "size_mb": round(out_blend.stat().st_size / 1e6, 2), "frames": rendered_paths}
    (render_dir / "_blender_render_meta.json").write_text(__import__("json").dumps(meta, indent=2))
    print("=== BLENDER EEVEE KEYFRAME RENDERS DONE ===", flush=True)


if __name__ == "__main__":
    main()
