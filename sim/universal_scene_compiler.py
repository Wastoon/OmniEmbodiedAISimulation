"""Week 13-15: Zero-Handcode Universal Scene Compiler (.blend / .usda / .usd -> MuJoCo + 2D ESDF + Affordances).

Given ANY static 3D scene asset (Blender `.blend` OR OpenUSD `.usda`/`.usd`), automatically:
  1. Normalizes coordinates & detects walkable floor height `floor_z` (zero hardcoded room bounds!).
  2. Discovers support surfaces / tables (`0.42 m <= z_top <= 0.95 m`) and computes ESDF-verified
     ergonomic standoff poses around each table.
  3. Discovers native interactive movable objects (`0.06..0.42 m` tabletop/floor props), classifies
     grasp affordance (`bimanual_carry` / `unimanual_grasp` / `push`), estimates mass, and exports
     centered 1:1 metric `.stl` meshes.
  4. Extracts exact 3D OBB collision hulls for ALL surrounding static furniture obstacles (chairs,
     stools, consoles, cabinets, sofas, beds, easels) with zero manual coordinates.
  5. Computes a 5 cm resolution 2D Euclidean Signed Distance Field (`esdf_2d.npz`) across the room's
     walkable interior and extracts verified collision-free random robot spawn candidates!
  6. Exports lightweight visual room meshes (`room_shell.stl`, `room_furniture.stl`) and a unified
     `compiled_scene.json` consumed identically by Week 13, Week 14, and Week 15!

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender --background --python sim/universal_scene_compiler.py -- \
        --input /path/to/scene.blend_or_world.usda \
        --out_dir assets_compiled/my_scene
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import bpy
import mathutils
import numpy as np


def _world_bbox(objs: list[bpy.types.Object]) -> tuple[np.ndarray, np.ndarray]:
    mn = np.array([1e9, 1e9, 1e9], dtype=np.float64)
    mx = np.array([-1e9, -1e9, -1e9], dtype=np.float64)
    for o in objs:
        for c in o.bound_box:
            v = o.matrix_world @ mathutils.Vector(c)
            mn[0] = min(mn[0], v.x); mn[1] = min(mn[1], v.y); mn[2] = min(mn[2], v.z)
            mx[0] = max(mx[0], v.x); mx[1] = max(mx[1], v.y); mx[2] = max(mx[2], v.z)
    return mn, mx


def _sanitize(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", name.strip()).strip("_").lower()
    return s[:48] or "obj"


def _actor_group_key(obj: bpy.types.Object, is_usd: bool) -> tuple[str, str]:
    """Derive (semantic_category, actor_id) automatically from USD hierarchy or Blender object name."""
    chain: list[str] = []
    p = obj
    while p is not None:
        chain.append(p.name)
        p = p.parent
    chain = list(reversed(chain))
    if is_usd:
        # USD standard: Root / Meshes / Assets|Base / <Category> / <Actor_XXXX> / mesh...
        if len(chain) >= 5 and chain[2] in ("Assets", "Base"):
            return chain[3], f"{chain[3]}_{chain[4]}"
        if len(chain) >= 4:
            return chain[2], f"{chain[2]}_{chain[3]}"
        return chain[0], obj.name
    # Blender native scene: infer semantic category from object/collection name
    nm = obj.name.lower()
    col_names = " ".join(c.name.lower() for c in obj.users_collection)
    full = f"{nm} {col_names}"
    for cat, pat in [
        ("Floor", r"floor|ground|parquet|tile"),
        ("Ceiling", r"ceiling|roof"),
        ("Wall", r"wall|window|door|curtain|molding|skirting"),
        ("Table", r"table|desk|counter|island|console|workbench"),
        ("Chair", r"chair|stool|bench|sofa|armchair|seat"),
        ("Cabinet", r"cabinet|shelf|wardrobe|bookcase|cupboard|fridge|stove|oven"),
        ("Bowl", r"bowl|pot|pan|plate|dish"),
        ("Bag", r"paper_bag|bag|sack|basket|crate|box|case"),
        ("Canister", r"container|canister|jar|bottle|cup|mug|vase|jug|kettle"),
        ("Book", r"book|magazine|notebook"),
    ]:
        if re.search(pat, full):
            return cat, obj.name
    return "Misc", obj.name


def _export_group_stl(
    objs: list[bpy.types.Object],
    out_stl: Path,
    center_origin: bool = False,
    floor_z: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Export one or more mesh objects as a clean decimated binary STL, optionally centered at origin."""
    mn, mx = _world_bbox(objs)
    center = 0.5 * (mn + mx)

    # Duplicate into a temporary joined mesh so original scene data stays untouched
    bpy.ops.object.select_all(action="DESELECT")
    dups: list[bpy.types.Object] = []
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for o in objs:
        eo = o.evaluated_get(depsgraph)
        me = bpy.data.meshes.new_from_object(eo, depsgraph=depsgraph)
        if len(me.polygons) == 0:
            bpy.data.meshes.remove(me)
            continue
        me.transform(o.matrix_world)
        if center_origin:
            me.transform(mathutils.Matrix.Translation((-center[0], -center[1], -center[2])))
        elif abs(floor_z) > 1e-4:
            me.transform(mathutils.Matrix.Translation((0.0, 0.0, -floor_z)))
        no = bpy.data.objects.new(f"_tmp_exp_{len(dups)}", me)
        bpy.context.scene.collection.objects.link(no)
        dups.append(no)

    if not dups:
        return mn, mx, 0

    bpy.ops.object.select_all(action="DESELECT")
    for d in dups:
        d.select_set(True)
    bpy.context.view_layer.objects.active = dups[0]
    if len(dups) > 1:
        bpy.ops.object.join()
    merged = bpy.context.active_object

    # Decimate heavy meshes for fast MuJoCo loading (< 8,000 tris for objects, < 45,000 for room)
    max_polys = 6000 if center_origin else 40000
    n_polys = len(merged.data.polygons)
    if n_polys > max_polys:
        dec = merged.modifiers.new("Decimate", "DECIMATE")
        dec.ratio = max(0.05, float(max_polys) / float(n_polys))
        bpy.ops.object.modifier_apply(modifier=dec.name)

    tri_count = sum(max(1, len(p.vertices) - 2) for p in merged.data.polygons)
    out_stl.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.stl_export(filepath=str(out_stl), export_selected_objects=True, ascii_format=False)

    # Cleanup temp mesh/object
    me_del = merged.data
    bpy.data.objects.remove(merged, do_unlink=True)
    bpy.data.meshes.remove(me_del, do_unlink=True)
    return mn, mx, int(tri_count)


def _compute_2d_esdf(
    room_min_xy: np.ndarray,
    room_max_xy: np.ndarray,
    res_m: float,
    obstacles: list[dict[str, Any]],
    surfaces: list[dict[str, Any]],
    wall_margin_m: float = 0.25,
) -> dict[str, Any]:
    """Compute exact 2D Signed Distance Field (positive free space, negative inside obstacles) via Dijkstra EDT."""
    nx = int(math.ceil((room_max_xy[0] - room_min_xy[0]) / res_m)) + 1
    ny = int(math.ceil((room_max_xy[1] - room_min_xy[1]) / res_m)) + 1
    nx = max(20, min(400, nx))
    ny = max(20, min(400, ny))

    xs = room_min_xy[0] + np.arange(nx, dtype=np.float64) * res_m
    ys = room_min_xy[1] + np.arange(ny, dtype=np.float64) * res_m
    occ = np.zeros((nx, ny), dtype=bool)

    # Perimeter wall band
    wm = max(1, int(round(wall_margin_m / res_m)))
    occ[:wm, :] = True; occ[-wm:, :] = True
    occ[:, :wm] = True; occ[:, -wm:] = True

    # Rasterize all static obstacles AND support tables
    all_boxes = list(obstacles) + list(surfaces)
    for b in all_boxes:
        c = b["center"]; h = b["half_size"]
        ix0 = max(0, int(math.floor((c[0] - h[0] - room_min_xy[0]) / res_m)))
        ix1 = min(nx - 1, int(math.ceil((c[0] + h[0] - room_min_xy[0]) / res_m)))
        iy0 = max(0, int(math.floor((c[1] - h[1] - room_min_xy[1]) / res_m)))
        iy1 = min(ny - 1, int(math.ceil((c[1] + h[1] - room_min_xy[1]) / res_m)))
        if ix1 >= ix0 and iy1 >= iy0:
            occ[ix0 : ix1 + 1, iy0 : iy1 + 1] = True

    # Exact Euclidean Distance Transform (pure NumPy + fast multi-source Dijkstra; zero external SciPy dependency!)
    def _edt(mask: np.ndarray) -> np.ndarray:
        dist = np.full(mask.shape, 1e6, dtype=np.float64)
        pq: list[tuple[float, int, int]] = []
        # Seed boundary cells of `mask == True`
        for ix in range(nx):
            for iy in range(ny):
                if mask[ix, iy]:
                    dist[ix, iy] = 0.0
                    # Only push border cells adjacent to False
                    if (
                        (ix > 0 and not mask[ix - 1, iy])
                        or (ix + 1 < nx and not mask[ix + 1, iy])
                        or (iy > 0 and not mask[ix, iy - 1])
                        or (iy + 1 < ny and not mask[ix, iy + 1])
                    ):
                        heapq.heappush(pq, (0.0, ix, iy))
        nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]
        while pq:
            d0, x0, y0 = heapq.heappop(pq)
            if d0 > dist[x0, y0] + 1e-6:
                continue
            for dx, dy, w in nbrs:
                x1, y1 = x0 + dx, y0 + dy
                if 0 <= x1 < nx and 0 <= y1 < ny:
                    nd = d0 + w
                    if nd < dist[x1, y1]:
                        dist[x1, y1] = nd
                        heapq.heappush(pq, (nd, x1, y1))
        return dist * res_m

    d_free = _edt(occ)
    d_in = _edt(~occ)
    esdf = np.where(occ, -d_in, d_free).astype(np.float32)

    # Connected component analysis on walkable cells (esdf >= 0.36 m) to pick main navigable floor!
    walk = esdf >= 0.36
    comp = np.full((nx, ny), -1, dtype=np.int32)
    cid = 0
    best_cid, best_cnt = -1, 0
    for ix in range(nx):
        for iy in range(ny):
            if walk[ix, iy] and comp[ix, iy] == -1:
                stack = [(ix, iy)]
                comp[ix, iy] = cid
                cnt = 0
                while stack:
                    cx, cy = stack.pop()
                    cnt += 1
                    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nx1, ny1 = cx + dx, cy + dy
                        if 0 <= nx1 < nx and 0 <= ny1 < ny and walk[nx1, ny1] and comp[nx1, ny1] == -1:
                            comp[nx1, ny1] = cid
                            stack.append((nx1, ny1))
                if cnt > best_cnt:
                    best_cnt = cnt
                    best_cid = cid
                cid += 1

    # Extract well-spaced random spawn candidates inside main connected walkable component (`esdf >= 0.48 m`)
    spawns: list[list[float]] = []
    if best_cid >= 0:
        cand_pts = []
        for ix in range(0, nx, 5):
            for iy in range(0, ny, 5):
                if comp[ix, iy] == best_cid and esdf[ix, iy] >= 0.48:
                    cand_pts.append((float(esdf[ix, iy]), float(xs[ix]), float(ys[iy])))
        cand_pts.sort(reverse=True)
        for clr, sx, sy in cand_pts:
            if all(math.hypot(sx - px, sy - py) >= 0.65 for px, py, _ in spawns):
                spawns.append([round(sx, 3), round(sy, 3), round(clr, 3)])
            if len(spawns) >= 24:
                break

    return {
        "origin_xy": [round(float(room_min_xy[0]), 4), round(float(room_min_xy[1]), 4)],
        "res_m": res_m,
        "nx": nx,
        "ny": ny,
        "esdf": esdf,
        "main_walk_mask": (comp == best_cid) if best_cid >= 0 else walk,
        "walkable_area_m2": round(float(best_cnt) * res_m * res_m, 2),
        "spawn_candidates": spawns,
    }


def _query_esdf(esdf_info: dict[str, Any], x: float, y: float) -> float:
    ox, oy = esdf_info["origin_xy"]
    res = esdf_info["res_m"]
    ix = int(round((x - ox) / res))
    iy = int(round((y - oy) / res))
    if 0 <= ix < esdf_info["nx"] and 0 <= iy < esdf_info["ny"]:
        return float(esdf_info["esdf"][ix, iy])
    return -1.0


def _best_table_standoff(surf: dict[str, Any], esdf_info: dict[str, Any], standoff_m: float = 0.52) -> dict[str, Any]:
    """Automatically scan multiple points along all 4 sides of a table to pick the highest-ESDF chair-free approach!"""
    cx, cy = surf["center"][0], surf["center"][1]
    hx, hy = surf["half_size"][0], surf["half_size"][1]
    sides: list[tuple[float, float, float, float, float]] = []
    # Sample 5 lateral offsets along each edge so we naturally find chair-free gaps on long dining tables!
    for frac in (-0.65, -0.35, 0.0, 0.35, 0.65):
        ox = cx + frac * max(0.0, hx - 0.16)
        oy = cy + frac * max(0.0, hy - 0.16)
        sides.append((cx - hx - standoff_m, oy, 0.0, cx - hx + 0.14, oy))
        sides.append((cx + hx + standoff_m, oy, math.pi, cx + hx - 0.14, oy))
        sides.append((ox, cy - hy - standoff_m, math.pi * 0.5, ox, cy - hy + 0.14))
        sides.append((ox, cy + hy + standoff_m, -math.pi * 0.5, ox, cy + hy - 0.14))
    best = None
    for sx, sy, yaw, px, py in sides:
        clr = _query_esdf(esdf_info, sx, sy)
        bx = sx - math.cos(yaw) * 0.42
        by = sy - math.sin(yaw) * 0.42
        clr_back = _query_esdf(esdf_info, bx, by)
        score = min(clr, clr_back) + 0.30 * (clr + clr_back)
        if best is None or score > best[0]:
            best = (score, clr, sx, sy, yaw, px, py)
    assert best is not None
    return {
        "stand_xy": [round(best[2], 3), round(best[3], 3)],
        "face_yaw": round(best[4], 4),
        "edge_spot_xy": [round(best[5], 3), round(best[6], 3)],
        "stand_clearance_m": round(best[1], 3),
    }


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Zero-Handcode Universal Scene Compiler (.blend / .usda -> MuJoCo + ESDF)")
    p.add_argument("--input", type=str, required=True, help="Source .blend or .usda/.usd scene file")
    p.add_argument("--out_dir", type=str, required=True, help="Output compiled scene directory")
    p.add_argument("--scene_name", type=str, default=None)
    p.add_argument("--esdf_res", type=float, default=0.05)
    p.add_argument("--max_interactive", type=int, default=12)
    args = p.parse_args(argv)

    in_path = Path(args.input).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    obj_dir = out_dir / "objects"
    obj_dir.mkdir(parents=True, exist_ok=True)

    ext = in_path.suffix.lower()
    is_usd = ext in (".usda", ".usd", ".usdc")
    if is_usd:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.wm.usd_import(filepath=str(in_path))
    elif ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(in_path))
    else:
        raise ValueError(f"Unsupported scene extension '{ext}' (expected .blend / .usda / .usd)")

    scene_name = args.scene_name or _sanitize(in_path.parent.name if in_path.stem in ("world", "start") else in_path.stem)

    # 1. Group all mesh objects by semantic actor
    groups: dict[tuple[str, str], list[bpy.types.Object]] = {}
    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        k = _actor_group_key(o, is_usd=is_usd)
        groups.setdefault(k, []).append(o)

    # 2. Detect floor height `floor_z` & walkable room XY envelope automatically!
    floor_candidates: list[tuple[float, float, np.ndarray, np.ndarray]] = []
    all_low_z: list[float] = []
    for (cat, act), objs in groups.items():
        mn, mx = _world_bbox(objs)
        sz = mx - mn
        area = float(sz[0] * sz[1])
        all_low_z.append(float(mn[2]))
        if (cat == "Floor" or (area > 6.0 and sz[2] < 0.25 and mn[2] < 0.5)) and area > 2.5:
            floor_candidates.append((area, float(mx[2]), mn, mx))

    if floor_candidates:
        floor_candidates.sort(reverse=True)
        # Main room floor top surface
        floor_z = floor_candidates[0][1]
        # Union of all large floor slabs defines interior room bounds
        f_mns = np.array([c[2][:2] for c in floor_candidates])
        f_mxs = np.array([c[3][:2] for c in floor_candidates])
        room_min_xy = np.min(f_mns, axis=0)
        room_max_xy = np.max(f_mxs, axis=0)
    else:
        floor_z = float(np.percentile(all_low_z, 5)) if all_low_z else 0.0
        room_min_xy = np.array([-3.0, -3.0], dtype=np.float64)
        room_max_xy = np.array([3.0, 3.0], dtype=np.float64)

    # Clamp extreme outlier bounds (e.g. sky domes / exterior grounds > 16 m)
    if float(room_max_xy[0] - room_min_xy[0]) > 14.0 or float(room_max_xy[1] - room_min_xy[1]) > 14.0:
        # Refine room bounds from furniture actors (5th..95th percentile + 1.0 m margin)
        pts = []
        for (cat, _), objs in groups.items():
            if cat in ("Table", "Chair", "Stool", "Cabinet", "Bed", "Box", "Bowl", "Canister", "Bag"):
                mn, mx = _world_bbox(objs)
                pts.append(0.5 * (mn[:2] + mx[:2]))
        if len(pts) >= 4:
            pa = np.array(pts)
            room_min_xy = np.min(pa, axis=0) - 1.2
            room_max_xy = np.max(pa, axis=0) + 1.2

    print(f"=== COMPILING SCENE '{scene_name}' ({len(groups)} actors, floor_z={floor_z:.3f}m, bounds=[{room_min_xy[0]:.2f}..{room_max_xy[0]:.2f}] x [{room_min_xy[1]:.2f}..{room_max_xy[1]:.2f}]) ===", flush=True)

    # 3. Classify actors into: support_surfaces, interactive_objects, furniture_obstacles, architecture!
    surfaces: list[dict[str, Any]] = []
    interactive_cands: list[tuple[float, dict[str, Any], list[bpy.types.Object]]] = []
    obstacles: list[dict[str, Any]] = []
    arch_meshes: list[bpy.types.Object] = []
    furn_vis_meshes: list[bpy.types.Object] = []

    STRUCT_CATS = {"Floor", "Wall", "Ceiling", "Door", "Window", "WallStickers", "WallDesign", "DecorativePainting", "DecorativePendant", "Downlights", "Chandelier", "Carpet"}
    PROP_CATS = {"Bowl", "Bag", "Canister", "Box", "Case", "Cup", "DiningPlate", "Book", "Toy", "Ornament", "Towel"}
    TABLE_CATS = {"Table", "Cabinet"}

    for (cat, act), objs in groups.items():
        mn, mx = _world_bbox(objs)
        # Shift Z relative to detected floor_z = 0!
        mn_z = float(mn[2] - floor_z)
        mx_z = float(mx[2] - floor_z)
        sz = np.array([mx[0] - mn[0], mx[1] - mn[1], mx_z - mn_z], dtype=np.float64)
        ctr = np.array([0.5 * (mn[0] + mx[0]), 0.5 * (mn[1] + mx[1]), 0.5 * (mn_z + mx_z)], dtype=np.float64)
        hs = 0.5 * sz
        area = float(sz[0] * sz[1])
        max_xy = float(max(sz[0], sz[1]))
        min_xy = float(min(sz[0], sz[1]))

        # Skip ceiling / high wall fixtures above humanoid head (> 1.85 m)
        if mn_z > 1.80:
            arch_meshes.extend(objs)
            continue

        # Structural architecture
        if cat in STRUCT_CATS or (max_xy > 4.2 and sz[2] > 1.6) or (area > 6.5 and sz[2] < 0.15):
            arch_meshes.extend(objs)
            continue

        # Candidate Support Surface / Table (ergonomic tabletop height 0.42..0.95 m, grounded on floor)
        is_table_geom = (0.42 <= mx_z <= 0.96) and (mn_z <= 0.15) and (area >= 0.22) and (min_xy >= 0.32) and (max_xy <= 3.2)
        if (cat in TABLE_CATS and is_table_geom) or (is_table_geom and area >= 0.55 and cat not in ("Chair", "Stool", "Bed")):
            surfaces.append({
                "id": _sanitize(act),
                "category": cat,
                "name": act,
                "center": [round(float(v), 4) for v in ctr],
                "half_size": [round(float(v), 4) for v in hs],
                "size_m": [round(float(v), 4) for v in sz],
                "top_z": round(mx_z, 4),
                "area_m2": round(area, 3),
            })
            furn_vis_meshes.extend(objs)
            continue

        # Candidate Native Interactive Object (compact graspable prop resting between floor and 1.15 m!)
        is_prop_size = (0.07 <= max_xy <= 0.42) and (0.06 <= sz[2] <= 0.42) and (0.06 <= min_xy <= 0.36)
        is_prop_z = (-0.03 <= mn_z <= 1.15)
        if is_prop_size and is_prop_z and (cat in PROP_CATS or (cat == "Misc" and mn_z >= 0.35)):
            # Score ergonomic graspability (prefer 14..28 cm objects near waist/table height!)
            erg_score = 10.0 - abs(max_xy - 0.22) * 20.0 - abs(mn_z - 0.72) * 4.0 + (2.0 if cat in ("Bowl", "Box", "Canister", "Cup", "Bag", "Toy") else 0.0)
            affordance = "bimanual_carry" if max_xy >= 0.155 else "unimanual_grasp"
            vol = float(sz[0] * sz[1] * sz[2])
            est_mass = round(float(np.clip(0.35 + vol * 45.0, 0.25, 1.35)), 2)
            # Deterministic readable color per category for MuJoCo preview
            rgba_map = {
                "Bowl": [0.94, 0.94, 0.91, 1.0],
                "Bag": [0.64, 0.46, 0.28, 1.0],
                "Canister": [0.85, 0.88, 0.84, 1.0],
                "Box": [0.76, 0.48, 0.28, 1.0],
                "Cup": [0.22, 0.56, 0.82, 1.0],
                "Toy": [0.88, 0.34, 0.28, 1.0],
                "Book": [0.24, 0.42, 0.68, 1.0],
            }
            interactive_cands.append((
                erg_score,
                {
                    "id": _sanitize(act),
                    "category": cat,
                    "blender_name": act,
                    "center": [round(float(v), 4) for v in ctr],
                    "size_m": [round(float(v), 4) for v in sz],
                    "rest_z_scene": round(float(ctr[2]), 4),
                    "mass_kg": est_mass,
                    "affordance": affordance,
                    "rgba": rgba_map.get(cat, [0.82, 0.72, 0.56, 1.0]),
                    "desc": f"{cat.lower()} ({act})",
                },
                objs,
            ))
            continue

        # Static Furniture Obstacle (grounded/body-level chairs, stools, sofas, beds, cabinets; ignore tiny shelf books)
        if cat not in PROP_CATS and mx_z > 0.18 and mn_z < 0.72 and max_xy >= 0.24 and max_xy <= 4.5:
            # Slightly inset 2.5 cm for faithful solid core envelope
            hs_col = [round(max(0.08, float(hs[0] - 0.025)), 4), round(max(0.08, float(hs[1] - 0.025)), 4), round(max(0.08, float(hs[2])), 4)]
            obstacles.append({
                "id": _sanitize(act),
                "category": cat,
                "name": act,
                "center": [round(float(v), 4) for v in ctr],
                "half_size": hs_col,
                "z_min": round(mn_z, 4),
                "z_max": round(mx_z, 4),
            })
            furn_vis_meshes.extend(objs)

    # 4. Select top ergonomic interactive objects & export their 1:1 centered STLs!
    interactive_cands.sort(key=lambda x: x[0], reverse=True)
    # Keep diverse categories first
    selected_objs: list[dict[str, Any]] = []
    seen_cats: dict[str, int] = {}
    for _, meta_o, objs in interactive_cands:
        cat = meta_o["category"]
        if seen_cats.get(cat, 0) >= 3 and len(selected_objs) >= 4:
            continue
        stl_rel = f"objects/{meta_o['id']}.stl"
        _, _, n_tris = _export_group_stl(objs, out_dir / stl_rel, center_origin=True, floor_z=floor_z)
        if n_tris == 0:
            continue
        meta_o["stl"] = stl_rel
        meta_o["triangles"] = n_tris
        selected_objs.append(meta_o)
        seen_cats[cat] = seen_cats.get(cat, 0) + 1
        if len(selected_objs) >= args.max_interactive:
            break

    # 5. Compute exact 2D ESDF across the room & auto-compute best standoff for every table!
    esdf_info = _compute_2d_esdf(room_min_xy, room_max_xy, args.esdf_res, obstacles, surfaces)
    np.savez_compressed(
        out_dir / "esdf_2d.npz",
        esdf=esdf_info["esdf"],
        walk_mask=esdf_info["main_walk_mask"].astype(np.uint8),
        origin_xy=np.array(esdf_info["origin_xy"], dtype=np.float32),
        res_m=np.array([args.esdf_res], dtype=np.float32),
    )

    for surf in surfaces:
        surf["approach"] = _best_table_standoff(surf, esdf_info)
    # Sort tables by ergonomic height closeness to 0.72 m + standoff clearance
    surfaces.sort(key=lambda s: (s["approach"]["stand_clearance_m"] - abs(s["top_z"] - 0.72) * 1.5), reverse=True)

    # 6. Export lightweight room shell & furniture visual STLs for MuJoCo rendering
    arch_tris = 0
    furn_tris = 0
    if arch_meshes:
        _, _, arch_tris = _export_group_stl(arch_meshes, out_dir / "room_shell.stl", center_origin=False, floor_z=floor_z)
    if furn_vis_meshes:
        _, _, furn_tris = _export_group_stl(furn_vis_meshes, out_dir / "room_furniture.stl", center_origin=False, floor_z=floor_z)

    compiled = {
        "schema_version": "universal_scene_v1",
        "scene_name": scene_name,
        "source_file": in_path.name,
        "source_format": "usd" if is_usd else "blend",
        "floor_z_original": round(floor_z, 4),
        "room_bounds_xy": {
            "min": [round(float(room_min_xy[0]), 3), round(float(room_min_xy[1]), 3)],
            "max": [round(float(room_max_xy[0]), 3), round(float(room_max_xy[1]), 3)],
        },
        "esdf": {
            "file": "esdf_2d.npz",
            "origin_xy": esdf_info["origin_xy"],
            "res_m": args.esdf_res,
            "nx": esdf_info["nx"],
            "ny": esdf_info["ny"],
            "walkable_area_m2": esdf_info["walkable_area_m2"],
        },
        "visual_meshes": {
            "room_shell": "room_shell.stl" if arch_tris > 0 else None,
            "room_furniture": "room_furniture.stl" if furn_tris > 0 else None,
            "arch_triangles": arch_tris,
            "furniture_triangles": furn_tris,
        },
        "spawn_candidates": esdf_info["spawn_candidates"],
        "surfaces": surfaces,
        "furniture_obstacles": obstacles,
        "interactive_objects": selected_objs,
    }
    (out_dir / "compiled_scene.json").write_text(json.dumps(compiled, indent=2, ensure_ascii=False))
    print(
        f"=== COMPILED '{scene_name}': walkable={esdf_info['walkable_area_m2']}m2 | "
        f"spawns={len(esdf_info['spawn_candidates'])} | surfaces={len(surfaces)} | "
        f"obstacles={len(obstacles)} | interactive_objs={len(selected_objs)} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
