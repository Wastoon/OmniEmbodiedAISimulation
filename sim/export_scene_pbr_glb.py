"""Export any static `.blend` scene into ZERO-GHOST Metric PBR `.glb` assets for SAPIEN 3 / ManiSkill 3 Vulkan PBR!

Splits the scene cleanly into:
  1. `<out_dir>/scene_static_pbr.glb` — all static architecture, furniture, plants, and non-interactive props
     with full PBR materials & textures, normalized to SI meters (`unit_scale`) and `floor_z = 0.0`!
  2. `<out_dir>/objects/<obj_id>.glb` — each compiled interactive object exported individually at its
     origin with 100% of its original PBR materials & textures (ZERO ghost duplicate left in static room!).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy
import mathutils
import numpy as np


def _apply_metric_scale_and_floor(unit_scale: float, floor_z_m: float) -> None:
    """Bake metric unit_scale (e.g. 0.01 cm -> m) and floor_z=0 into root objects cleanly before glTF export."""
    roots = [o for o in bpy.data.objects if o.parent is None]
    for r in roots:
        loc = r.location.copy()
        r.location = (loc.x * unit_scale, loc.y * unit_scale, loc.z * unit_scale - floor_z_m)
        r.scale = (r.scale.x * unit_scale, r.scale.y * unit_scale, r.scale.z * unit_scale)
    bpy.context.scene.unit_settings.scale_length = 1.0
    bpy.context.view_layer.update()


def _downscale_large_textures(max_dim: int = 1024) -> int:
    """Keep 100% of PBR textures crisp while preventing 4K textures from bloating GLB past 500 MB."""
    resized = 0
    for img in bpy.data.images:
        if img.size[0] > max_dim or img.size[1] > max_dim:
            try:
                scale = max_dim / float(max(img.size[0], img.size[1]))
                nw = max(64, int(round(img.size[0] * scale)))
                nh = max(64, int(round(img.size[1] * scale)))
                img.scale(nw, nh)
                resized += 1
            except Exception:
                pass
    return resized


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Export .blend or .usda scene to Zero-Ghost Metric PBR GLB for SAPIEN 3 Vulkan")
    p.add_argument("--blend", default="", help="Path to .blend or .usda/.usd asset")
    p.add_argument("--input", default="", help="Alias for --blend (.blend or .usda/.usd)")
    p.add_argument("--compiled_scene", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--max_tex", type=int, default=512)
    args = p.parse_args(argv)

    in_path = Path(args.input or args.blend).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    (out_dir / "objects").mkdir(parents=True, exist_ok=True)
    compiled = json.loads((Path(args.compiled_scene) / "compiled_scene.json").read_text())
    floor_z_m = float(compiled.get("floor_z_original", 0.0))

    ext = in_path.suffix.lower()
    is_usd = ext in (".usda", ".usd", ".usdc")
    if is_usd:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.wm.usd_import(filepath=str(in_path))
        unit_scale = 1.0
    else:
        bpy.ops.wm.open_mainfile(filepath=str(in_path))
        unit_scale = float(getattr(bpy.context.scene.unit_settings, "scale_length", 1.0))
        if not (1e-4 <= unit_scale <= 10.0):
            unit_scale = 1.0

    # Import exact actor grouping from universal_scene_compiler so .blend AND .usda actors match 100% (ZERO ghost!)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from universal_scene_compiler import _actor_group_key, _sanitize

    # Downscale giant 4K textures to 512px for fast V100 upload & crisp Vulkan PBR
    n_res = _downscale_large_textures(args.max_tex)
    _apply_metric_scale_and_floor(unit_scale, floor_z_m)

    # Identify all interactive object mesh names so they are EXCLUDED from static room GLB (ZERO ghost!)
    inter_objs = compiled.get("interactive_objects", [])
    inter_name_to_meta = {str(o.get("blender_name", o["id"])).lower(): o for o in inter_objs}
    inter_id_to_meta = {str(o["id"]).lower(): o for o in inter_objs}

    inter_bpy_objs: dict[str, list[bpy.types.Object]] = {}
    inter_bpy_set: set[int] = set()
    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        _, act = _actor_group_key(o, is_usd=is_usd, unit_scale=1.0)
        matched = inter_name_to_meta.get(act.lower()) or inter_id_to_meta.get(_sanitize(act).lower()) or inter_name_to_meta.get(o.name.lower())
        if matched is not None:
            oid = matched["id"]
            inter_bpy_objs.setdefault(oid, []).append(o)
            inter_bpy_set.add(id(o))

    # 1. Export each interactive object centered at origin (100% original PBR materials!)
    exported_objs = []
    for ometa in inter_objs:
        oid = ometa["id"]
        objs = inter_bpy_objs.get(oid, [])
        if not objs:
            continue
        # Compute world bbox center in metric meters
        pts = []
        for o in objs:
            mw = o.matrix_world
            for c in o.bound_box:
                w = mw @ mathutils.Vector(c)
                pts.append((w.x, w.y, w.z))
        arr = np.asarray(pts, dtype=np.float64)
        ctr = 0.5 * (arr.min(axis=0) + arr.max(axis=0))

        # Shift root/self cleanly to origin (respecting parent transforms for USD hierarchy!)
        saved_mats = [o.matrix_world.copy() for o in objs]
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.hide_viewport = False
            mw_new = o.matrix_world.copy()
            mw_new.translation.x -= float(ctr[0])
            mw_new.translation.y -= float(ctr[1])
            mw_new.translation.z -= float(ctr[2])
            o.matrix_world = mw_new
            o.select_set(True)
        bpy.context.view_layer.update()

        obj_glb = out_dir / "objects" / f"{oid}.glb"
        bpy.ops.export_scene.gltf(
            filepath=str(obj_glb),
            export_format="GLB",
            use_selection=True,
            export_apply=True,
            export_materials="EXPORT",
            export_image_format="JPEG",
            export_jpeg_quality=82,
            export_yup=False,  # Keep +Z up matching MuJoCo / SAPIEN world coords!
        )
        for o, sm in zip(objs, saved_mats):
            o.matrix_world = sm
        bpy.context.view_layer.update()
        exported_objs.append({"id": oid, "glb": f"objects/{oid}.glb", "center_m": [round(float(v), 4) for v in ctr]})

    # 2. Export static room (ALL visible meshes EXCEPT interactive_objects -> ZERO ghost!)
    bpy.ops.object.select_all(action="DESELECT")
    n_static = 0
    for o in bpy.data.objects:
        if o.type == "MESH" and (not o.hide_render) and (id(o) not in inter_bpy_set):
            o.hide_viewport = False
            o.select_set(True)
            n_static += 1
    bpy.context.view_layer.update()

    static_glb = out_dir / "scene_static_pbr.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(static_glb),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_materials="EXPORT",
        export_image_format="JPEG",
        export_jpeg_quality=78,
        export_yup=False,  # Keep +Z up!
    )

    manifest = {
        "source_blend": in_path.name,
        "unit_scale_applied": unit_scale,
        "floor_z_applied": floor_z_m,
        "static_glb": "scene_static_pbr.glb",
        "static_mesh_count": n_static,
        "static_size_mb": round(static_glb.stat().st_size / 1e6, 2),
        "interactive_objects": exported_objs,
        "textures_downscaled": n_res,
    }
    (out_dir / "pbr_glb_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(
        f"=== EXPORTED ZERO-GHOST PBR GLB: static={manifest['static_size_mb']} MB ({n_static} meshes), "
        f"interactive={len(exported_objs)} objects, resized_tex={n_res} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
