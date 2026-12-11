"""Export lightweight MuJoCo-ready meshes + Metric Scene Graph from a real Blender room (.blend).

Designed for `AI043_001_Blender.blend` (Scandinavian Kitchen & Dining Room,
1:1 METRIC scale, floor Z=0.00m, Oak Dining Table Z=0.72m!).
Runs headlessly via `/Applications/Blender.app/Contents/MacOS/Blender --background <file.blend> --python sim/blender_kitchen_exporter.py -- --out_dir assets_kitchen`.

Outputs (< 6 MB total, 100% read-only on source .blend):
  - `assets_kitchen/kitchen_room_shell.stl`   : Walls + floor + window frame
  - `assets_kitchen/kitchen_cabinets.stl`     : Mint cabinets + countertop + stove
  - `assets_kitchen/oak_dining_table.stl`     : Real Oak Dining Table (`AM_138_039_obj_01.001`, top Z=0.72m)
  - `assets_kitchen/side_console.stl`         : Real Wooden Side Console (`AM122_037_02.001`)
  - `assets_kitchen/dining_chairs.stl`        : Real Dining Chairs (excluding 1 cleared front walkway chair)
  - `assets_kitchen/kitchen_crate.stl`        : Real Wooden Crate (`AM134_38_crate_wood_1`) normalized to 20x24x18 cm
  - `assets_kitchen/kitchen_scene_graph.json` : Exact 1:1 world bounds, surfaces, obstacles & studio camera pose
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bmesh
import bpy
import mathutils


def _parse_args() -> Path:
    argv = sys.argv
    out_dir = Path("assets_kitchen")
    if "--" in argv:
        extra = argv[argv.index("--") + 1 :]
        for i, a in enumerate(extra):
            if a == "--out_dir" and i + 1 < len(extra):
                out_dir = Path(extra[i + 1])
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _bbox_world(obj) -> tuple[list[float], list[float]]:
    pts = [obj.matrix_world @ mathutils.Vector(c) for c in obj.bound_box]
    mn = [min(p[i] for p in pts) for i in range(3)]
    mx = [max(p[i] for p in pts) for i in range(3)]
    return mn, mx


def _export_group_stl(objs: list, out_path: Path, decimate_ratio: float = 1.0, normalize_box_size: tuple[float, float, float] | None = None) -> int:
    """Merge selected Blender mesh objects (with world transforms baked), optionally decimate, and write binary STL."""
    bm_all = bmesh.new()
    deps = bpy.context.evaluated_depsgraph_get()

    for obj in objs:
        if obj is None or obj.type != "MESH":
            continue
        eval_obj = obj.evaluated_get(deps)
        me = eval_obj.to_mesh()
        if me is None or len(me.polygons) == 0:
            eval_obj.to_mesh_clear()
            continue
        bm_tmp = bmesh.new()
        bm_tmp.from_mesh(me)
        bmesh.ops.transform(bm_tmp, matrix=obj.matrix_world, verts=bm_tmp.verts)
        bmesh.ops.triangulate(bm_tmp, faces=bm_tmp.faces[:])
        # Copy into bm_all via temp mesh
        me_tmp = bpy.data.meshes.new("_tmp_export_part")
        bm_tmp.to_mesh(me_tmp)
        bm_tmp.free()
        bm_all.from_mesh(me_tmp)
        bpy.data.meshes.remove(me_tmp)
        eval_obj.to_mesh_clear()

    if normalize_box_size is not None and len(bm_all.verts) > 0:
        xs = [v.co.x for v in bm_all.verts]
        ys = [v.co.y for v in bm_all.verts]
        zs = [v.co.z for v in bm_all.verts]
        cx, cy, cz = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), 0.5 * (min(zs) + max(zs))
        sx = normalize_box_size[0] / max(max(xs) - min(xs), 1e-4)
        sy = normalize_box_size[1] / max(max(ys) - min(ys), 1e-4)
        sz = normalize_box_size[2] / max(max(zs) - min(zs), 1e-4)
        for v in bm_all.verts:
            v.co.x = (v.co.x - cx) * sx
            v.co.y = (v.co.y - cy) * sy
            v.co.z = (v.co.z - cz) * sz

    me_out = bpy.data.meshes.new("_merged_export")
    bm_all.to_mesh(me_out)
    bm_all.free()

    tmp_obj = bpy.data.objects.new("_tmp_export_obj", me_out)
    bpy.context.collection.objects.link(tmp_obj)

    if decimate_ratio < 0.99 and len(me_out.polygons) > 600:
        mod = tmp_obj.modifiers.new("Decimate", "DECIMATE")
        mod.ratio = decimate_ratio
        bpy.context.view_layer.update()

    bpy.ops.object.select_all(action="DESELECT")
    tmp_obj.select_set(True)
    bpy.context.view_layer.objects.active = tmp_obj
    bpy.ops.wm.stl_export(filepath=str(out_path), export_selected_objects=True, ascii_format=False, apply_modifiers=True)

    eval_final = tmp_obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    m_fin = eval_final.to_mesh()
    n_tri = len(m_fin.polygons)
    eval_final.to_mesh_clear()

    bpy.data.objects.remove(tmp_obj, do_unlink=True)
    bpy.data.meshes.remove(me_out, do_unlink=True)
    return n_tri


def main() -> None:
    out_dir = _parse_args()
    by_name = {o.name: o for o in bpy.data.objects if o.type == "MESH"}

    def _pick(names: list[str]) -> list:
        return [by_name[n] for n in names if n in by_name]

    # 1. Room architectural shell (floor + walls + window frame)
    shell_names = ["AI43_walls", "Ai43_floor", "AI43_window_frame", "AI43_001_004.001", "AI43_001_002"]
    # 2. Mint kitchen cabinets + marble countertop + stove
    cab_names = ["AI43_001_001.001", "AI43_001_005.001", "ArchModels_68_039_obj_01.001", "ArchModels_68_039_obj_05.001", "ArchModels_68_039_obj_04"]
    # 3. Oak Dining Table (exact Z = 0.72 m!)
    table_names = ["AM_138_039_obj_01.001"]
    # 4. Left Side Console Table
    console_names = ["AM122_037_02.001"]
    # 5. Dining Chairs (keep surrounding chairs, clear front-left chair AI43_001_014.001 for clean robot approach walkway to Oak Dining Table!)
    chair_names = ["AI43_001_003", "AI43_001_006.001", "Arch135_032_obj_006", "AI43_001_007", "AI43_001_008.001", "Arch135_032_obj_008"]
    # 6. Graspable wooden crate mesh + 3 REAL NATIVE BLENDER OBJECTS (true 1:1 native proportions!)
    crate_names = ["AM134_38_crate_wood_1"]
    native_objs_spec = {
        "white_ceramic_bowl": {"blender_obj": "AM134_14_bowl_01.001", "stl": "native_white_bowl.stl", "decimate": 0.70, "mass_kg": 0.62, "shape": "cylinder", "rgba": [0.94, 0.94, 0.92, 1.0], "desc": "white ceramic mixing bowl"},
        "brown_paper_bag": {"blender_obj": "AM134_38_paper_bag.001", "stl": "native_paper_bag.stl", "decimate": 0.25, "mass_kg": 0.55, "shape": "box", "rgba": [0.64, 0.45, 0.28, 1.0], "desc": "brown kraft grocery paper bag"},
        "ceramic_canister": {"blender_obj": "AM134_14_container.001", "stl": "native_ceramic_canister.stl", "decimate": 0.70, "mass_kg": 0.68, "shape": "cylinder", "rgba": [0.88, 0.89, 0.86, 1.0], "desc": "ceramic kitchen utensil canister"},
    }

    stats = {}
    stats["kitchen_room_shell.stl"] = _export_group_stl(_pick(shell_names), out_dir / "kitchen_room_shell.stl", decimate_ratio=1.0)
    stats["kitchen_cabinets.stl"] = _export_group_stl(_pick(cab_names), out_dir / "kitchen_cabinets.stl", decimate_ratio=0.35)
    stats["oak_dining_table.stl"] = _export_group_stl(_pick(table_names), out_dir / "oak_dining_table.stl", decimate_ratio=0.45)
    stats["side_console.stl"] = _export_group_stl(_pick(console_names), out_dir / "side_console.stl", decimate_ratio=0.12)
    stats["dining_chairs.stl"] = _export_group_stl(_pick(chair_names), out_dir / "dining_chairs.stl", decimate_ratio=0.15)
    stats["kitchen_crate.stl"] = _export_group_stl(_pick(crate_names), out_dir / "kitchen_crate.stl", decimate_ratio=0.80, normalize_box_size=(0.20, 0.24, 0.18))

    native_manifest = {}
    for key, spec in native_objs_spec.items():
        bname = spec["blender_obj"]
        if bname not in by_name:
            continue
        mn, mx = _bbox_world(by_name[bname])
        sx, sy, sz = mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]
        # Center at local origin (0,0,0) while preserving EXACT 1:1 native metric dimensions!
        stats[spec["stl"]] = _export_group_stl([by_name[bname]], out_dir / spec["stl"], decimate_ratio=spec["decimate"], normalize_box_size=(sx, sy, sz))
        native_manifest[key] = {
            "blender_name": bname,
            "stl": spec["stl"],
            "size_m": [round(sx, 4), round(sy, 4), round(sz, 4)],
            "orig_world_pos": [round(0.5 * (mn[0] + mx[0]), 4), round(0.5 * (mn[1] + mx[1]), 4), round(0.5 * (mn[2] + mx[2]), 4)],
            "mass_kg": spec["mass_kg"],
            "shape": spec["shape"],
            "rgba": spec["rgba"],
            "desc": spec["desc"],
        }

    # Export real collision bounding boxes for surrounding dining chairs & furniture (for hard-constraint physics!)
    furniture_obstacles = []
    for cname in ["AI43_001_003", "AI43_001_006.001", "Arch135_032_obj_006", "AI43_001_007", "AI43_001_008.001", "Arch135_032_obj_008", "AM122_037_02.001"]:
        if cname in by_name:
            mn, mx = _bbox_world(by_name[cname])
            furniture_obstacles.append({
                "name": cname,
                "center": [round(0.5 * (mn[i] + mx[i]), 4) for i in range(3)],
                "half_size": [round(0.5 * (mx[i] - mn[i]), 4) for i in range(3)],
            })
    (out_dir / "native_objects_manifest.json").write_text(json.dumps({"objects": native_manifest, "furniture_obstacles": furniture_obstacles}, indent=2, ensure_ascii=False))

    # Extract exact bounding boxes for Scene Graph
    dt_mn, dt_mx = _bbox_world(by_name["AM_138_039_obj_01.001"])
    sc_mn, sc_mx = _bbox_world(by_name["AM122_037_02.001"])
    kc_mn, kc_mx = _bbox_world(by_name["AI43_001_005.001"])
    fl_mn, fl_mx = _bbox_world(by_name["Ai43_floor"])

    cam_obj = next((o for o in bpy.data.objects if o.type == "CAMERA"), None)
    cam_info = {
        "name": cam_obj.name if cam_obj else "VRayCam001.001",
        "loc": [round(float(v), 3) for v in cam_obj.location] if cam_obj else [-1.13, -3.11, 1.22],
        "rot_euler": [round(float(v), 3) for v in cam_obj.rotation_euler] if cam_obj else [1.57, 0.0, 0.0],
        "lens_mm": round(float(cam_obj.data.lens), 1) if cam_obj else 40.0,
    }

    scene_graph = {
        "source_blend": "AI043_001_Blender.blend",
        "units": "METRIC_1.0",
        "floor_bounds": {"min": [round(v, 3) for v in fl_mn], "max": [round(v, 3) for v in fl_mx]},
        "oak_dining_table_bounds": {"min": [round(v, 3) for v in dt_mn], "max": [round(v, 3) for v in dt_mx]},
        "side_console_bounds": {"min": [round(v, 3) for v in sc_mn], "max": [round(v, 3) for v in sc_mx]},
        "kitchen_counter_bounds": {"min": [round(v, 3) for v in kc_mn], "max": [round(v, 3) for v in kc_mx]},
        "studio_camera": cam_info,
        "cleared_walkway_chair": "AI43_001_014.001",
        "exported_triangles": stats,
    }
    (out_dir / "kitchen_scene_graph.json").write_text(json.dumps(scene_graph, indent=2, ensure_ascii=False))
    print("=== EXPORTED BLENDER KITCHEN ASSETS ===", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
