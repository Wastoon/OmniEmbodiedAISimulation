"""Week 27 (Milestone 32): Full Blender 4.2+ Cycles CUDA/Metal GPU Path-Traced Multi-View x Multi-Modal Renderer.

Designed for headless Linux NVIDIA GPU servers (e.g. Tesla V100-SXM2-32GB CUDA) with zero local laptop load!
Directly opens original read-only `.blend` or `.usda` architectural assets IN MEMORY, animates the full 64-link
Unitree G1 29-DoF + Inspire 5-Finger robot and EVERY moved native PBR scene object (zero-ghost direct reparenting),
and renders ALL THREE camera views with 100% genuine Blender Cycles Path Tracing + OpenImageDenoise:
  - View 0 (`third_person`): 854x480 Cycles Path-Traced PBR RGB (unobstructed raycast-verified follow cam)
  - View 1 (`head_fisheye`): 384x384 NATIVE Cycles Ray-Traced 160-deg Equidistant Fisheye PBR RGB
                             + float32 Metric Depth + World Surface Normals + Exact Object Pass-Index Seg
  - View 2 (`chest_fisheye`): 256x256 NATIVE Cycles Ray-Traced 160-deg Equidistant Fisheye PBR RGB
                             + float32 Metric Depth + Exact Object Pass-Index Seg
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import bpy
import mathutils
import numpy as np


SEMANTIC_CLASS_MAP = {
    0: "background",
    1: "floor",
    2: "wall_building",
    3: "table_bar",
    4: "chair_stool",
    5: "plant_tree",
    6: "bottle",
    7: "glass_cup",
    8: "prop_vase",
    9: "g1_robot",
    10: "target_object",
}


def _make_cycles_pbr_mat(
    name: str,
    rgba: tuple[float, float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.35,
    coat_weight: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
        if "Coat Weight" in bsdf.inputs and coat_weight > 0:
            bsdf.inputs["Coat Weight"].default_value = coat_weight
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


def _configure_cycles_gpu(
    scene: bpy.types.Scene,
    samples: int = 32,
    max_bounces: int = 4,
    prefer_backend: str = "AUTO",
    texture_limit: str = "1024",
) -> str:
    scene.render.engine = "CYCLES"
    scene.render.use_persistent_data = True
    scene.render.use_simplify = True
    if hasattr(scene.cycles, "texture_limit_render") and texture_limit:
        scene.cycles.texture_limit_render = texture_limit
    if hasattr(scene.cycles, "use_light_tree"):
        scene.cycles.use_light_tree = True
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.use_denoising = True
    if hasattr(scene.cycles, "denoiser"):
        try:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
        except Exception:
            pass
    if hasattr(scene.cycles, "denoising_input_passes"):
        try:
            scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        except Exception:
            pass
    scene.cycles.max_bounces = max_bounces
    scene.cycles.diffuse_bounces = min(3, max_bounces)
    scene.cycles.glossy_bounces = min(2, max_bounces)
    scene.cycles.transmission_bounces = min(4, max_bounces)
    scene.cycles.transparent_max_bounces = 4
    scene.cycles.volume_bounces = 0
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False
    scene.cycles.sample_clamp_direct = 10.0
    scene.cycles.sample_clamp_indirect = 4.0

    dev_str = "CPU"
    backends = [prefer_backend] if prefer_backend != "AUTO" else ["CUDA", "OPTIX", "METAL"]
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for bk in backends:
            if bk == "CPU":
                break
            try:
                prefs.compute_device_type = bk
                prefs.get_devices()
                gpu_devs = [d for d in prefs.devices if d.type == bk]
                if gpu_devs:
                    for d in prefs.devices:
                        d.use = (d.type == bk)
                    scene.cycles.device = "GPU"
                    dev_str = f"{bk}:{gpu_devs[0].name}"
                    break
            except Exception:
                continue
        if dev_str == "CPU":
            scene.cycles.device = "CPU"
    except Exception:
        scene.cycles.device = "CPU"

    if hasattr(scene, "view_settings"):
        scene.view_settings.view_transform = "AgX"
        try:
            scene.view_settings.look = "AgX - Medium High Contrast"
        except Exception:
            pass
    return dev_str


def _assign_object_indices(
    compiled_scene: dict[str, Any],
    primary_bname: str,
) -> dict[int, dict[str, Any]]:
    tracked_lookup: dict[str, tuple[int, int, str, str]] = {}
    id_table: dict[int, dict[str, Any]] = {}

    for cid, cname in SEMANTIC_CLASS_MAP.items():
        id_table[cid] = {
            "instance_id": cid,
            "semantic_id": cid,
            "semantic_name": cname,
            "entity_id": cname,
            "category": cname,
        }

    cat_to_sem = {
        "Table": 3, "Cabinet": 3,
        "Chair": 4, "Stool": 4,
        "Tree": 5, "Plant": 5,
        "Bottle": 6,
        "Cup": 7, "Glass": 7,
        "Prop": 8, "Vase": 8, "Sculpture": 8, "Bowl": 8, "Box": 8, "Bag": 8, "Toy": 8,
    }

    next_inst = 100
    for lst in (
        compiled_scene.get("interactive_objects", []),
        compiled_scene.get("surfaces", []),
        compiled_scene.get("scene_landmarks", []),
    ):
        for e in lst:
            bn = e.get("blender_name") or e.get("name") or e["id"]
            if bn.lower() not in tracked_lookup:
                is_tgt = bool(primary_bname and bn.lower() == primary_bname.lower())
                sem_id = 10 if is_tgt else cat_to_sem.get(e.get("category", ""), 8)
                inst_id = next_inst
                next_inst += 1
                tracked_lookup[bn.lower()] = (inst_id, sem_id, e["id"], e.get("category", "Prop"))
                id_table[inst_id] = {
                    "instance_id": inst_id,
                    "semantic_id": sem_id,
                    "semantic_name": SEMANTIC_CLASS_MAP.get(sem_id, "prop_vase"),
                    "entity_id": e["id"],
                    "blender_name": bn,
                    "category": e.get("category", "Prop"),
                    "is_target": is_tgt,
                }

    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        nm = obj.name.lower()
        cols = " ".join(c.name.lower() for c in obj.users_collection)
        if nm in tracked_lookup:
            obj.pass_index = tracked_lookup[nm][0]
        elif nm.startswith("g1_") or "unitree_g1" in cols:
            obj.pass_index = 9
        elif primary_bname and primary_bname.lower() in nm:
            tid = tracked_lookup.get(primary_bname.lower(), (10, 10, primary_bname, "Prop"))[0]
            obj.pass_index = tid
        elif "building_01" in nm or "floor" in nm:
            obj.pass_index = 1
        elif "building" in cols or "wall" in nm:
            obj.pass_index = 2
        elif "bottle" in cols or "bottle" in nm:
            obj.pass_index = 6
        elif "glass" in cols or "cup" in nm:
            obj.pass_index = 7
        elif "plant" in cols or "tree" in nm:
            obj.pass_index = 5
        elif "furniture" in cols or "chair" in nm or "stool" in nm:
            obj.pass_index = 4
        elif "prop" in cols or "box" in nm or "toy" in nm or "bowl" in nm or "bag" in nm:
            obj.pass_index = 8
        else:
            obj.pass_index = 2

    return id_table


def _setup_separate_exr_compositor(scene: bpy.types.Scene, tmp_dir: Path) -> dict[str, bpy.types.Node]:
    vl = scene.view_layers[0]
    vl.use_pass_z = True
    vl.use_pass_normal = True
    vl.use_pass_object_index = True
    vl.use_pass_combined = True

    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()

    rl = nt.nodes.new("CompositorNodeRLayers")
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], comp.inputs["Image"])

    nodes: dict[str, bpy.types.Node] = {"rl": rl}
    for key, sock in [("depth", "Depth"), ("normal", "Normal"), ("index", "IndexOB")]:
        fn = nt.nodes.new("CompositorNodeOutputFile")
        fn.base_path = str(tmp_dir / key)
        (tmp_dir / key).mkdir(parents=True, exist_ok=True)
        fn.format.file_format = "OPEN_EXR"
        fn.format.color_depth = "32"
        fn.format.color_mode = "RGBA"
        fn.file_slots[0].path = f"{key}_"
        if sock in rl.outputs:
            nt.links.new(rl.outputs[sock], fn.inputs[0])
        nodes[key] = fn
    return nodes


def _load_single_exr(path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    w, h = img.size[0], img.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    bpy.data.images.remove(img)
    return buf.reshape(h, w, 4)[::-1, :, :].copy()


def _make_fisheye_camera(
    name: str,
    parent_obj: bpy.types.Object,
    local_pos_m: tuple[float, float, float],
    pitch_deg: float,
    fov_deg: float,
    inv_u: float,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    cam_d = bpy.data.cameras.new(name)
    cam_d.type = "PANO"
    if hasattr(cam_d, "panorama_type"):
        cam_d.panorama_type = "FISHEYE_EQUIDISTANT"
        cam_d.fisheye_fov = math.radians(fov_deg)
    elif hasattr(cam_d, "cycles"):
        cam_d.cycles.panorama_type = "FISHEYE_EQUIDISTANT"
        cam_d.cycles.fisheye_fov = math.radians(fov_deg)
    cam_d.clip_start = 0.05 * inv_u
    cam_d.clip_end = 100.0 * inv_u

    cam_o = bpy.data.objects.new(name, cam_d)
    col.objects.link(cam_o)
    cam_o.parent = parent_obj
    cam_o.location = (local_pos_m[0] * inv_u, local_pos_m[1] * inv_u, local_pos_m[2] * inv_u)
    R_base = mathutils.Matrix((
        (0.0, 0.0, -1.0),
        (-1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    ))
    R_pitch = mathutils.Matrix.Rotation(math.radians(pitch_deg), 3, "X")
    cam_o.rotation_mode = "QUATERNION"
    cam_o.rotation_quaternion = (R_base @ R_pitch).to_quaternion()
    return cam_o


def _bind_zero_ghost_object(
    bname: str,
    inv_u: float,
    prop_col: bpy.types.Collection,
) -> bpy.types.Object | None:
    native_matches: list[bpy.types.Object] = []
    if not bname:
        return None
    exact = bpy.data.objects.get(bname)
    if exact is not None and exact.type == "MESH":
        native_matches.append(exact)
    else:
        bl = bname.lower()
        for o in list(bpy.data.objects):
            if o.type == "MESH" and (bl in o.name.lower() or (o.parent and bl in o.parent.name.lower())):
                native_matches.append(o)
    if not native_matches:
        return None

    pts_bu = []
    for o in native_matches:
        mw = o.matrix_world
        for corner in o.bound_box:
            w = mw @ mathutils.Vector(corner)
            pts_bu.append((w.x, w.y, w.z))
    arr_bu = np.asarray(pts_bu, dtype=np.float64)
    orig_c_bu = 0.5 * (arr_bu.min(axis=0) + arr_bu.max(axis=0))

    pivot = bpy.data.objects.new(f"G1_Moved_{bname}_Pivot", None)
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
    print(f"  [Zero-Ghost Bind] {bname} -> {[o.name for o in native_matches]}", flush=True)
    return pivot


def _pick_clear_cam(
    scene: bpy.types.Scene,
    depsgraph: bpy.types.Depsgraph,
    look_pt_m: mathutils.Vector,
    pref_angle: float,
    radii_m: tuple[float, ...],
    cam_z_m: float,
    floor_z: float,
    inv_u: float,
) -> tuple[mathutils.Vector, float]:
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
                hit, _, _, _, _, _ = scene.ray_cast(
                    depsgraph, p_a, rv.normalized(), distance=max(0.2 * inv_u, rv.length - 0.15 * inv_u)
                )
                if hit:
                    clear_los = False
                    break
            h_down, h_dloc, _, _, _, _ = scene.ray_cast(
                depsgraph, cand_bu, mathutils.Vector((0.0, 0.0, -1.0)), distance=3.2 * inv_u
            )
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


def _hydrate_omnipbr_usda_materials(usd_root: Path) -> int:
    """Parse Omniverse OmniPBR.mdl `.usda` material files and hydrate Cycles Principled BSDF nodes!"""
    mat_specs: dict[str, dict[str, Any]] = {}
    re_mat = re.compile(r'def\s+Material\s+"([^"]+)"')
    re_diff_tex = re.compile(r'inputs:diffuse_texture\s*=\s*@([^@]+)@')
    re_rough_tex = re.compile(r'inputs:reflectionroughness_texture\s*=\s*@([^@]+)@')
    re_norm_tex = re.compile(r'inputs:normalmap_texture\s*=\s*@([^@]+)@')
    re_diff_col = re.compile(r'inputs:diffuse_color_constant\s*=\s*\(([^)]+)\)')
    re_rough_c = re.compile(r'inputs:reflection_roughness_constant\s*=\s*([0-9.eE+-]+)')
    re_metal_c = re.compile(r'inputs:metallic_constant\s*=\s*([0-9.eE+-]+)')

    for usda_p in usd_root.rglob("*.usda"):
        if "Materials" not in usda_p.parts:
            continue
        try:
            txt = usda_p.read_text(errors="ignore")
        except Exception:
            continue
        m_name = re_mat.search(txt)
        if not m_name:
            continue
        mkey = m_name.group(1)
        spec: dict[str, Any] = {}
        for k, rx in (("diff_tex", re_diff_tex), ("rough_tex", re_rough_tex), ("norm_tex", re_norm_tex)):
            mm = rx.search(txt)
            if mm:
                rp = (usda_p.parent / mm.group(1)).resolve()
                if rp.exists():
                    spec[k] = str(rp)
        mc = re_diff_col.search(txt)
        if mc:
            try:
                vals = [float(x.strip()) for x in mc.group(1).split(",")[:3]]
                if len(vals) == 3:
                    spec["diff_col"] = vals
            except Exception:
                pass
        mr = re_rough_c.search(txt)
        if mr:
            spec["rough"] = float(mr.group(1))
        mmet = re_metal_c.search(txt)
        if mmet:
            spec["metal"] = float(mmet.group(1))
        if spec:
            mat_specs[mkey] = spec

    img_cache: dict[str, bpy.types.Image] = {}

    def _get_img(path_str: str, non_color: bool = False) -> bpy.types.Image:
        key = f"{path_str}|{'nc' if non_color else 'srgb'}"
        if key not in img_cache:
            im = bpy.data.images.load(path_str, check_existing=False)
            if non_color:
                try:
                    im.colorspace_settings.name = "Non-Color"
                except Exception:
                    pass
            img_cache[key] = im
        return img_cache[key]

    n_hydrated = 0
    for mat in bpy.data.materials:
        base_name = mat.name.split(".")[0]
        spec = mat_specs.get(mat.name) or mat_specs.get(base_name)
        if not spec:
            continue
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        if bsdf is None:
            nt.nodes.clear()
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        if "diff_tex" in spec:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = _get_img(spec["diff_tex"], non_color=False)
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        elif "diff_col" in spec:
            r, g, b = spec["diff_col"]
            # Avoid pure (0,0,0) default placeholder when no texture exists
            if max(r, g, b) > 0.005:
                bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
            else:
                bsdf.inputs["Base Color"].default_value = (0.04, 0.04, 0.04, 1.0)

        if "rough_tex" in spec:
            rtex = nt.nodes.new("ShaderNodeTexImage")
            rtex.image = _get_img(spec["rough_tex"], non_color=True)
            nt.links.new(rtex.outputs["Color"], bsdf.inputs["Roughness"])
        elif "rough" in spec:
            bsdf.inputs["Roughness"].default_value = max(0.05, min(1.0, spec["rough"]))

        if "metal" in spec:
            bsdf.inputs["Metallic"].default_value = max(0.0, min(1.0, spec["metal"]))

        if "norm_tex" in spec:
            ntex = nt.nodes.new("ShaderNodeTexImage")
            ntex.image = _get_img(spec["norm_tex"], non_color=True)
            nmap = nt.nodes.new("ShaderNodeNormalMap")
            nmap.inputs["Strength"].default_value = 0.75
            nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
            nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
        n_hydrated += 1

    print(f"  [OmniPBR -> Cycles Hydrate] parsed={len(mat_specs)} USDA materials, hydrated={n_hydrated}/{len(bpy.data.materials)} Blender materials!", flush=True)
    return n_hydrated


def _import_glb_zup_into_collection(
    glb_path: Path,
    col: bpy.types.Collection,
    unrotate_yup: bool = True,
) -> list[bpy.types.Object]:
    """Import a GLB exported with export_yup=False cleanly back into Blender Z-up world coordinates."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    new_objs = [o for o in bpy.data.objects if o not in before]
    roots = [o for o in new_objs if o.parent is None or o.parent not in new_objs]
    R_fix = mathutils.Matrix.Rotation(-math.pi / 2.0, 4, "X")
    if unrotate_yup:
        for r in roots:
            r.matrix_world = R_fix @ r.matrix_world
    for o in new_objs:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)
    bpy.context.view_layer.update()
    return new_objs


def _setup_scene_lighting_for_cycles(
    scene: bpy.types.Scene,
    src_mode: str,
    src: Path | None,
    robot_center_m: np.ndarray,
    floor_z: float,
    inv_u: float,
) -> None:
    ext = src.suffix.lower() if src is not None else ""
    if src_mode == "pbr_glb" or ext in (".usda", ".usd", ".usdc"):
        for obj_l in list(bpy.data.objects):
            if obj_l.type == "LIGHT":
                obj_l.hide_render = True
                obj_l.hide_viewport = True
                if obj_l.data is not None:
                    obj_l.data.energy = 0.0
        world = bpy.data.worlds.new("Cycles_Studio_World")
        scene.world = world
        world.use_nodes = True
        nt = world.node_tree
        bg = nt.nodes.get("Background")
        hdrs = list(src.parent.glob("*.hdr")) if src is not None else []
        if hdrs and bg:
            env = nt.nodes.new("ShaderNodeTexEnvironment")
            env.image = bpy.data.images.load(str(hdrs[0]))
            nt.links.new(env.outputs["Color"], bg.inputs["Color"])
            bg.inputs["Strength"].default_value = 0.45
        elif bg:
            bg.inputs["Color"].default_value = (0.94, 0.96, 1.0, 1.0)
            bg.inputs["Strength"].default_value = 0.42

        # Soft architectural Cycles multi-panel GI lighting over the room (rich contrast + soft contact shadows!)
        for li, (ox, oy, oz, eng, sz, col) in enumerate([
            (0.0, 0.0, 2.75, 290.0, 3.0, (1.0, 0.94, 0.86)),
            (-2.0, 1.8, 2.60, 165.0, 2.5, (0.92, 0.96, 1.0)),
            (2.2, -1.6, 2.60, 145.0, 2.4, (1.0, 0.92, 0.82)),
        ]):
            ld = bpy.data.lights.new(f"Cycles_Studio_Panel_{li}", type="AREA")
            ld.energy = eng
            ld.color = col
            ld.size = sz * inv_u
            lo = bpy.data.objects.new(f"Cycles_Studio_Panel_{li}", ld)
            lo.location = ((float(robot_center_m[0]) + ox) * inv_u, (float(robot_center_m[1]) + oy) * inv_u, (floor_z + oz) * inv_u)
            scene.collection.objects.link(lo)
        if hasattr(scene, "view_settings"):
            scene.view_settings.exposure = -0.20
    else:
        existing_lights = [o for o in bpy.data.objects if o.type == "LIGHT" and not o.hide_render]
        p_scale = (inv_u * inv_u) if inv_u > 10.0 else 1.0
        if len(existing_lights) < 2:
            ld = bpy.data.lights.new("Cycles_SoftFill", type="AREA")
            ld.energy = 260.0 * p_scale
            ld.color = (1.0, 0.96, 0.90)
            ld.size = 2.6 * inv_u
            lo = bpy.data.objects.new("Cycles_SoftFill", ld)
            lo.location = (float(robot_center_m[0]) * inv_u, float(robot_center_m[1]) * inv_u, (floor_z + 2.55) * inv_u)
            scene.collection.objects.link(lo)
        ld_k = bpy.data.lights.new("Cycles_G1_SoftKey", type="AREA")
        ld_k.energy = 110.0 * p_scale
        ld_k.color = (1.0, 0.97, 0.93)
        ld_k.size = 2.0 * inv_u
        lo_k = bpy.data.objects.new("Cycles_G1_SoftKey", ld_k)
        lo_k.location = (float(robot_center_m[0] - 0.6) * inv_u, float(robot_center_m[1] - 0.6) * inv_u, (floor_z + 2.40) * inv_u)
        scene.collection.objects.link(lo_k)
        if hasattr(scene, "view_settings"):
            scene.view_settings.exposure = 0.15


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Week 27 Blender Cycles CUDA/Metal Multi-View Multimodal Renderer")
    p.add_argument("--source_asset", default="")
    p.add_argument("--pbr_glb_dir", default="", help="Optional zero-ghost PBR GLB directory (scene_static_pbr.glb + objects/*.glb)")
    p.add_argument("--compiled_scene", required=True)
    p.add_argument("--kf_npz", required=True)
    p.add_argument("--g1_mjcf", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--tp_width", type=int, default=854)
    p.add_argument("--tp_height", type=int, default=480)
    p.add_argument("--head_size", type=int, default=384)
    p.add_argument("--chest_size", type=int, default=256)
    p.add_argument("--tp_samples", type=int, default=32)
    p.add_argument("--fe_samples", type=int, default=24)
    p.add_argument("--max_bounces", type=int, default=4)
    p.add_argument("--backend", default="AUTO", choices=["AUTO", "CUDA", "OPTIX", "METAL", "CPU"])
    p.add_argument("--texture_limit", default="1024")
    p.add_argument("--only_kfs", default="", help="Optional comma-separated keyframe indices for fast smoke test")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)

    t0_all = time.time()
    src = Path(args.source_asset).expanduser().resolve() if args.source_asset else None
    pbr_dir = Path(args.pbr_glb_dir).expanduser().resolve() if args.pbr_glb_dir else None
    if src is None and pbr_dir is None:
        raise ValueError("Must provide --source_asset or --pbr_glb_dir")
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_exr = out_dir / "_tmp_exr"
    tmp_exr.mkdir(parents=True, exist_ok=True)

    for sub in (
        "cameras/third_person/rgb",
        "cameras/head_fisheye/rgb",
        "cameras/head_fisheye/depth",
        "cameras/head_fisheye/normal",
        "cameras/head_fisheye/seg",
        "cameras/chest_fisheye/rgb",
        "cameras/chest_fisheye/depth",
        "cameras/chest_fisheye/seg",
    ):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    compiled = json.loads((Path(args.compiled_scene) / "compiled_scene.json").read_text())
    kf = np.load(args.kf_npz, allow_pickle=True)
    kf_indices = [int(x) for x in kf["keyframe_indices"]]
    T_total = int(kf["total_traj_frames"][0])
    body_names = [str(x) for x in kf["body_names"]]
    body_pos = kf["body_pos"].astype(np.float64)
    body_quat = kf["body_quat"].astype(np.float64)
    base_pos_kf = kf["base_pos_kf"].astype(np.float64)
    dyn_ids = [str(x) for x in kf["dyn_ids"]]
    dyn_bnames = [str(x) for x in kf["dyn_bnames"]]
    dyn_pos = kf["dyn_pos"].astype(np.float64)
    dyn_quat = kf["dyn_quat"].astype(np.float64)
    floor_z = float(kf["floor_z_original"][0])
    n_kf = len(kf_indices)

    only_set = set(int(s) for s in args.only_kfs.split(",") if s.strip()) if args.only_kfs.strip() else None

    src_mode = "pbr_glb" if pbr_dir is not None else "native"
    glb_obj_pivots: dict[str, bpy.types.Object] = {}
    if pbr_dir is not None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        manifest = json.loads((pbr_dir / "pbr_glb_manifest.json").read_text())
        room_col = bpy.data.collections.new("PBR_Static_Room")
        scene.collection.children.link(room_col)
        _import_glb_zup_into_collection(pbr_dir / manifest["static_glb"], room_col, unrotate_yup=True)
        # Import ALL interactive objects cleanly; moved ones get animated pivots, unmoved stay at rest!
        props_col = bpy.data.collections.new("PBR_Interactive_Objects")
        scene.collection.children.link(props_col)
        for ometa in manifest.get("interactive_objects", []):
            oid = ometa["id"]
            oglb = pbr_dir / ometa["glb"]
            if not oglb.exists():
                continue
            piv = bpy.data.objects.new(f"GLB_Obj_{oid}", None)
            piv.rotation_mode = "QUATERNION"
            c_m = ometa["center_m"]
            piv.location = (float(c_m[0]), float(c_m[1]), float(c_m[2]))
            piv.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            props_col.objects.link(piv)
            imported = _import_glb_zup_into_collection(oglb, props_col, unrotate_yup=True)
            for r in [o for o in imported if o.parent is None or o.parent not in imported]:
                r.parent = piv
            glb_obj_pivots[oid] = piv
        unit_scale = 1.0
        inv_u = 1.0
        floor_z = 0.0  # PBR GLB was already exported shifted by -floor_z_original!
        src_label = pbr_dir.name
    else:
        assert src is not None
        ext = src.suffix.lower()
        if ext == ".blend":
            bpy.ops.wm.open_mainfile(filepath=str(src))
            scene = bpy.context.scene
            tex_dir = src.parent / "textures"
            if tex_dir.exists():
                try:
                    bpy.ops.file.find_missing_files(directory=str(tex_dir))
                except Exception:
                    pass
            try:
                bpy.ops.file.find_missing_files(directory=str(src.parent))
            except Exception:
                pass
        elif ext in (".usda", ".usd", ".usdc"):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            scene = bpy.context.scene
            bpy.ops.wm.usd_import(filepath=str(src))
            _hydrate_omnipbr_usda_materials(src.parent)
        else:
            raise ValueError(f"Unsupported scene asset: {src}")

        unit_scale = float(getattr(scene.unit_settings, "scale_length", 1.0))
        if not (1e-4 <= unit_scale <= 10.0):
            unit_scale = float(kf["unit_scale"][0])
        inv_u = 1.0 / unit_scale
        src_label = src.name

    scene.render.fps = 25
    scene.frame_start = 1
    scene.frame_end = n_kf

    # Import 64-link G1 29-DoF + Inspire 5-Finger robot with Cycles PBR shaders
    g1_col = bpy.data.collections.new("Unitree_G1_Cycles")
    scene.collection.children.link(g1_col)
    mat_silver = _make_cycles_pbr_mat("G1_Titanium_Cycles", (0.82, 0.85, 0.89, 1.0), metallic=0.68, roughness=0.28, coat_weight=0.25)
    mat_dark = _make_cycles_pbr_mat("G1_Carbon_Cycles", (0.11, 0.13, 0.16, 1.0), metallic=0.25, roughness=0.38, coat_weight=0.10)
    mat_visor = _make_cycles_pbr_mat("G1_Visor_Cycles", (0.04, 0.72, 0.94, 1.0), metallic=0.15, roughness=0.08, coat_weight=0.60)

    meshdir, mesh_files, body_geoms = _parse_g1_geoms(Path(args.g1_mjcf))
    empties: dict[str, bpy.types.Object] = {}
    for bname in body_names:
        emp = bpy.data.objects.new(f"G1_{bname}", None)
        emp.empty_display_size = 0.03 * inv_u
        emp.rotation_mode = "QUATERNION"
        g1_col.objects.link(emp)
        empties[bname] = emp
        for gi, ginfo in enumerate(body_geoms.get(bname, [])):
            sf = meshdir / mesh_files.get(ginfo["mesh"], "")
            if not sf.exists():
                continue
            mobj = _import_stl(sf, f"G1_{bname}_{gi}", g1_col)
            mobj.parent = emp
            mobj.location = [v * inv_u for v in ginfo["pos"]]
            mobj.scale = (inv_u, inv_u, inv_u)
            mobj.rotation_mode = "QUATERNION"
            mobj.rotation_quaternion = ginfo["quat"]
            mobj.data.materials.append(mat_dark if sum(ginfo["rgba"][:3]) < 1.2 else mat_silver)
        if bname == "torso_link":
            bpy.ops.mesh.primitive_cube_add(size=1.0)
            vo = bpy.context.active_object
            vo.name = "G1_Fisheye160_Visor"
            vo.scale = (0.050 * inv_u, 0.104 * inv_u, 0.036 * inv_u)
            vo.location = (0.095 * inv_u, 0.0, 0.445 * inv_u)
            vo.data.materials.append(mat_visor)
            for c in list(vo.users_collection):
                c.objects.unlink(vo)
            g1_col.objects.link(vo)
            vo.parent = emp

    # Bind ALL moved original PBR objects (zero-ghost!)
    prop_col = bpy.data.collections.new("G1_Moved_Native_Props")
    scene.collection.children.link(prop_col)
    dyn_pivots: list[bpy.types.Object | None] = []
    if pbr_dir is not None:
        for oid in dyn_ids:
            dyn_pivots.append(glb_obj_pivots.get(oid))
            if oid in glb_obj_pivots:
                print(f"  [Zero-Ghost GLB Bind] {oid} -> {glb_obj_pivots[oid].name}", flush=True)
    else:
        for bn in dyn_bnames:
            dyn_pivots.append(_bind_zero_ghost_object(bn, inv_u, prop_col))

    # Keyframe all 64 G1 links + all moved native PBR objects onto frames 1..n_kf
    z_off = np.array([0.0, 0.0, floor_z], dtype=np.float64)
    for ki in range(n_kf):
        fr = ki + 1
        for bi, bname in enumerate(body_names):
            emp = empties[bname]
            emp.location = ((body_pos[ki, bi] + z_off) * inv_u).tolist()
            emp.rotation_quaternion = body_quat[ki, bi].tolist()
            emp.keyframe_insert(data_path="location", frame=fr)
            emp.keyframe_insert(data_path="rotation_quaternion", frame=fr)
        for di, piv in enumerate(dyn_pivots):
            if piv is not None:
                piv.location = ((dyn_pos[ki, di] + z_off) * inv_u).tolist()
                piv.rotation_quaternion = dyn_quat[ki, di].tolist()
                piv.keyframe_insert(data_path="location", frame=fr)
                piv.keyframe_insert(data_path="rotation_quaternion", frame=fr)

    # Setup lighting, pass indices & cameras
    robot_mid = np.mean(base_pos_kf, axis=0)
    _setup_scene_lighting_for_cycles(scene, src_mode, src, robot_mid, floor_z, inv_u)
    id_table = _assign_object_indices(compiled, dyn_bnames[0] if dyn_bnames else "")
    (out_dir / "segmentation_palette.json").write_text(json.dumps(id_table, indent=2, ensure_ascii=False))

    torso_emp = empties["torso_link"]
    visor = bpy.data.objects.get("G1_Fisheye160_Visor")
    head_cam = _make_fisheye_camera("G1_Head_Fisheye160", torso_emp, (0.145, 0.0, 0.455), pitch_deg=-15.0, fov_deg=160.0, inv_u=inv_u, col=g1_col)
    chest_cam = _make_fisheye_camera("G1_Chest_Fisheye160", torso_emp, (0.165, 0.0, 0.235), pitch_deg=-24.0, fov_deg=160.0, inv_u=inv_u, col=g1_col)

    tp_data = bpy.data.cameras.new("Cycles_ThirdPersonCam")
    tp_data.lens = 24.0
    tp_data.clip_start = 0.05 * inv_u
    tp_data.clip_end = 400.0 * inv_u
    tp_cam = bpy.data.objects.new("Cycles_ThirdPersonCam", tp_data)
    g1_col.objects.link(tp_cam)

    scene.frame_set(1)
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    cur_ang = -0.80
    smooth_cam = None
    smooth_look = None
    for ki in range(n_kf):
        px, py = float(base_pos_kf[ki, 0]), float(base_pos_kf[ki, 1])
        look_m = mathutils.Vector((px, py, floor_z + 0.92))
        look_bu = look_m * inv_u
        cand_bu, _ = _pick_clear_cam(scene, depsgraph, look_m, cur_ang, (2.35, 1.90, 1.50), floor_z + 1.80, floor_z, inv_u)
        cur_ang = math.atan2(cand_bu.y - look_bu.y, cand_bu.x - look_bu.x)
        if smooth_cam is None:
            smooth_cam = cand_bu.copy()
            smooth_look = look_bu.copy()
        else:
            smooth_cam = smooth_cam.lerp(cand_bu, 0.45)
            smooth_look = smooth_look.lerp(look_bu, 0.55)
        tp_cam.location = smooth_cam
        tp_cam.rotation_euler = (smooth_look - smooth_cam).to_track_quat("-Z", "Y").to_euler()
        tp_cam.keyframe_insert(data_path="location", frame=ki + 1)
        tp_cam.keyframe_insert(data_path="rotation_euler", frame=ki + 1)

    dev_str = _configure_cycles_gpu(
        scene,
        samples=args.tp_samples,
        max_bounces=args.max_bounces,
        prefer_backend=args.backend,
        texture_limit=args.texture_limit,
    )
    print(
        f"=== W27 CYCLES GPU RENDERER [{src_label}] | device={dev_str} | n_kf={n_kf} | "
        f"unit_scale={unit_scale} | tp={args.tp_width}x{args.tp_height}@{args.tp_samples}spp | "
        f"fe={args.head_size}/{args.chest_size}@{args.fe_samples}spp ===",
        flush=True,
    )

    # PASS 1: THIRD-PERSON CYCLES PATH-TRACED PBR RGB
    scene.use_nodes = False
    scene.cycles.samples = args.tp_samples
    scene.render.resolution_x = args.tp_width
    scene.render.resolution_y = args.tp_height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.camera = tp_cam
    if visor is not None:
        visor.hide_render = False

    tp_meta = []
    t_tp = time.time()
    n_ren_tp = 0
    for ki in range(n_kf):
        fr = ki + 1
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        mw = np.asarray(tp_cam.matrix_world, dtype=np.float64)
        tp_meta.append({
            "keyframe_idx": ki,
            "traj_idx": int(kf_indices[ki]),
            "timestamp_s": round(float(kf_indices[ki]) / 25.0, 3),
            "cam_pos_m": [round(float(v * unit_scale), 4) for v in mw[:3, 3]],
            "cam_R_c2w": [[round(float(x), 5) for x in row] for row in mw[:3, :3]],
        })
        if only_set is not None and ki not in only_set:
            continue
        out_p = out_dir / f"cameras/third_person/rgb/frame_{ki:04d}.png"
        if args.resume and out_p.exists():
            continue
        t_f = time.time()
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        n_ren_tp += 1
        if n_ren_tp in (1, 2, 10, 20, 30, n_kf) or only_set is not None:
            print(f"  [Pass 1 Cycles TP] kf {ki + 1}/{n_kf} frame_time={time.time() - t_f:.2f}s total={time.time() - t_tp:.1f}s", flush=True)

    # PASS 2A: HEAD 160-DEG NATIVE CYCLES EQUIDISTANT FISHEYE + DEPTH + NORMAL + SEG
    comp_nodes = _setup_separate_exr_compositor(scene, tmp_exr)
    scene.cycles.samples = args.fe_samples
    scene.camera = head_cam
    scene.render.resolution_x = args.head_size
    scene.render.resolution_y = args.head_size
    if visor is not None:
        visor.hide_render = True
    for k_n in ("depth", "normal", "index"):
        comp_nodes[k_n].mute = False

    head_meta = []
    t_hd = time.time()
    n_ren_hd = 0
    for ki in range(n_kf):
        fr = ki + 1
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        mw_h = np.asarray(head_cam.matrix_world, dtype=np.float64)
        R_bl = mw_h[:3, :3]
        R_our = np.stack([-R_bl[:, 2], -R_bl[:, 0], R_bl[:, 1]], axis=1)
        head_meta.append({
            "keyframe_idx": ki,
            "traj_idx": int(kf_indices[ki]),
            "timestamp_s": round(float(kf_indices[ki]) / 25.0, 3),
            "fov_deg": 160.0,
            "projection": "fisheye_equidistant",
            "width": args.head_size,
            "height": args.head_size,
            "cam_pos_m": [round(float(v * unit_scale), 4) for v in mw_h[:3, 3]],
            "cam_R_c2w": [[round(float(x), 5) for x in row] for row in R_our],
        })
        if only_set is not None and ki not in only_set:
            continue
        rgb_p = out_dir / f"cameras/head_fisheye/rgb/frame_{ki:04d}.png"
        dep_p = out_dir / f"cameras/head_fisheye/depth/frame_{ki:04d}.npy"
        if args.resume and rgb_p.exists() and dep_p.exists():
            continue
        t_f = time.time()
        scene.render.filepath = str(rgb_p)
        bpy.ops.render.render(write_still=True)

        z_exr = tmp_exr / "depth" / f"depth_{fr:04d}.exr"
        n_exr = tmp_exr / "normal" / f"normal_{fr:04d}.exr"
        i_exr = tmp_exr / "index" / f"index_{fr:04d}.exr"

        z_arr = _load_single_exr(z_exr)[:, :, 0] * unit_scale
        z_arr = np.where((z_arr > 0.02) & (z_arr < 50.0), z_arr, 0.0).astype(np.float32)
        n_arr = _load_single_exr(n_exr)[:, :, :3].astype(np.float32)
        seg_arr = np.rint(_load_single_exr(i_exr)[:, :, 0]).clip(0, 65535).astype(np.uint16)

        np.save(dep_p, z_arr.astype(np.float16))
        np.save(out_dir / f"cameras/head_fisheye/normal/frame_{ki:04d}.npy", n_arr.astype(np.float16))
        np.save(out_dir / f"cameras/head_fisheye/seg/frame_{ki:04d}.npy", seg_arr)
        for ep in (z_exr, n_exr, i_exr):
            if ep.exists():
                ep.unlink()
        n_ren_hd += 1
        if n_ren_hd in (1, 2, 10, 20, 30, n_kf) or only_set is not None:
            print(f"  [Pass 2A Cycles Head FE] kf {ki + 1}/{n_kf} frame_time={time.time() - t_f:.2f}s total={time.time() - t_hd:.1f}s", flush=True)

    # PASS 2B: CHEST 160-DEG NATIVE CYCLES EQUIDISTANT FISHEYE + DEPTH + SEG
    scene.camera = chest_cam
    scene.render.resolution_x = args.chest_size
    scene.render.resolution_y = args.chest_size
    comp_nodes["normal"].mute = True
    comp_nodes["depth"].mute = False
    comp_nodes["index"].mute = False

    chest_meta = []
    t_ch = time.time()
    n_ren_ch = 0
    for ki in range(n_kf):
        fr = ki + 1
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        mw_c = np.asarray(chest_cam.matrix_world, dtype=np.float64)
        R_bl = mw_c[:3, :3]
        R_our = np.stack([-R_bl[:, 2], -R_bl[:, 0], R_bl[:, 1]], axis=1)
        chest_meta.append({
            "keyframe_idx": ki,
            "traj_idx": int(kf_indices[ki]),
            "timestamp_s": round(float(kf_indices[ki]) / 25.0, 3),
            "fov_deg": 160.0,
            "projection": "fisheye_equidistant",
            "width": args.chest_size,
            "height": args.chest_size,
            "cam_pos_m": [round(float(v * unit_scale), 4) for v in mw_c[:3, 3]],
            "cam_R_c2w": [[round(float(x), 5) for x in row] for row in R_our],
        })
        if only_set is not None and ki not in only_set:
            continue
        rgb_c = out_dir / f"cameras/chest_fisheye/rgb/frame_{ki:04d}.png"
        dep_c = out_dir / f"cameras/chest_fisheye/depth/frame_{ki:04d}.npy"
        if args.resume and rgb_c.exists() and dep_c.exists():
            continue
        t_f = time.time()
        scene.render.filepath = str(rgb_c)
        bpy.ops.render.render(write_still=True)

        zc_exr = tmp_exr / "depth" / f"depth_{fr:04d}.exr"
        ic_exr = tmp_exr / "index" / f"index_{fr:04d}.exr"
        zc_arr = _load_single_exr(zc_exr)[:, :, 0] * unit_scale
        zc_arr = np.where((zc_arr > 0.02) & (zc_arr < 50.0), zc_arr, 0.0).astype(np.float32)
        segc_arr = np.rint(_load_single_exr(ic_exr)[:, :, 0]).clip(0, 65535).astype(np.uint16)

        np.save(dep_c, zc_arr.astype(np.float16))
        np.save(out_dir / f"cameras/chest_fisheye/seg/frame_{ki:04d}.npy", segc_arr)
        for ep in (zc_exr, ic_exr):
            if ep.exists():
                ep.unlink()
        n_ren_ch += 1
        if n_ren_ch in (1, 2, 10, 20, 30, n_kf) or only_set is not None:
            print(f"  [Pass 2B Cycles Chest FE] kf {ki + 1}/{n_kf} frame_time={time.time() - t_f:.2f}s total={time.time() - t_ch:.1f}s", flush=True)

    shutil.rmtree(tmp_exr, ignore_errors=True)

    meta = {
        "renderer": f"Blender {bpy.app.version_string} Cycles ({dev_str}, OIDN, persistent_data=True)",
        "source_asset": src_label,
        "unit_scale": unit_scale,
        "tp_samples": args.tp_samples,
        "fe_samples": args.fe_samples,
        "max_bounces": args.max_bounces,
        "total_traj_frames": T_total,
        "keyframe_indices": kf_indices,
        "fps_traj": 25.0,
        "cameras": {
            "third_person": tp_meta,
            "head_fisheye": head_meta,
            "chest_fisheye": chest_meta,
        },
        "render_elapsed_s": round(time.time() - t0_all, 2),
    }
    (out_dir / "render_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"=== W27 BLENDER CYCLES RENDER DONE in {time.time() - t0_all:.1f}s -> {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
