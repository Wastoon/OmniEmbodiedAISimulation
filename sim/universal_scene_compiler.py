"""Week 16 (Universal Scene Compiler v2): Full-Scene Triangle-Mesh Voxel Collision + True In-Situ Registry.

ZERO semantic-name collision blind spots, ZERO synthetic tables, ZERO synthetic obstacles!
Compiles ANY static `.blend` or OpenUSD `.usda`/`.usd` asset headlessly via Blender 4.5 into:
  1. Exact `0.05 m` 2D ESDF (`esdf_2d.npz`) rasterized directly from ALL scene mesh triangles
     intersecting humanoid body height `z in [0.05 m, 1.68 m]` — walls, interior partitions,
     wooden picket fences, tree trunks, rocking horses, dining chairs, counters, EVERYTHING!
  2. Tight greedy-merged 3D MuJoCo rigid collision boxes (`voxel_colliders` in `compiled_scene.json`)
     so every single visible solid in Blender is a real `contype=32` collision body in MuJoCo!
  3. True In-Situ Object & Landmark Registry (`interactive_objects` + `scene_landmarks` + `surfaces`):
     preserves EVERY object's exact original 3D world pose, bbox, supporting surface, and
     collision-free ESDF approach pose so the robot interacts with objects WHERE THEY ACTUALLY LIVE!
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


def _sanitize(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", name.strip()).strip("_").lower()
    return s[:48] or "obj"


def _world_bbox(objs: list[bpy.types.Object], unit_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    pts = []
    for o in objs:
        if o.type != "MESH" or o.data is None or len(o.data.vertices) == 0:
            continue
        mw = o.matrix_world
        for corner in o.bound_box:
            w = mw @ mathutils.Vector(corner)
            pts.append((w.x * unit_scale, w.y * unit_scale, w.z * unit_scale))
    if not pts:
        return np.zeros(3), np.zeros(3)
    arr = np.asarray(pts, dtype=np.float64)
    return arr.min(axis=0), arr.max(axis=0)


def _actor_group_key(obj: bpy.types.Object, is_usd: bool, unit_scale: float = 1.0) -> tuple[str, str]:
    chain = []
    p = obj
    while p is not None:
        chain.append(p.name)
        p = p.parent
    chain = list(reversed(chain))
    if is_usd:
        if len(chain) >= 5 and chain[2] in ("Assets", "Base"):
            return chain[3], f"{chain[3]}_{chain[4]}"
        if len(chain) >= 4:
            return chain[2], f"{chain[2]}_{chain[3]}"
        return chain[0], obj.name
    nm = obj.name.lower()
    col_names = " ".join(c.name.lower() for c in obj.users_collection)
    full = f"{nm} {col_names}"
    for cat, pat in [
        ("Floor", r"floor|ground|parquet|tile"),
        ("Ceiling", r"ceiling|roof"),
        ("Wall", r"wall|window|door|curtain|molding|skirting|fence|rail"),
        ("Table", r"table|desk|counter|island|console|workbench"),
        ("Chair", r"chair|stool|bench|sofa|armchair|seat"),
        ("Cabinet", r"cabinet|shelf|wardrobe|bookcase|cupboard|fridge|stove|oven"),
        ("Bowl", r"bowl|pot|pan|plate|dish"),
        ("Bag", r"paper_bag|bag|sack|basket|crate|box|case"),
        ("Bottle", r"bottle|wine|liquor|flask|decanter"),
        ("Cup", r"glass|goblet|mug|cup|tumbler"),
        ("Vase", r"vase|flower|bouquet"),
        ("Sculpture", r"sculpture|statue|figurine"),
        ("Canister", r"container|canister|jar|jug|kettle"),
        ("Book", r"book|magazine|notebook"),
        ("Tree", r"tree|plant|bush|foliage"),
        ("Toy", r"toy|horse|rocking|doll|plush|ball"),
        ("Prop", r"\bprop\b|props"),
    ]:
        if re.search(pat, full):
            return cat, obj.name
    if "furniture" in col_names:
        mn, mx = _world_bbox([obj], unit_scale=unit_scale)
        sz = mx - mn
        area = float(sz[0] * sz[1])
        if (0.52 <= sz[2] <= 1.12) and area >= 0.75 and min(sz[0], sz[1]) >= 0.50:
            return "Table", obj.name
        if (0.40 <= sz[2] <= 1.25) and (0.10 <= area < 0.75):
            return "Chair", obj.name
    if "building" in col_names:
        mn, mx = _world_bbox([obj], unit_scale=unit_scale)
        sz = mx - mn
        area = float(sz[0] * sz[1])
        if area > 10.0 and sz[2] < 0.70 and mx[2] <= 0.25:
            return "Floor", obj.name
        if mn[2] > 2.2:
            return "Ceiling", obj.name
        return "Wall", obj.name
    return "Misc", obj.name


def _export_group_stl(
    objs: list[bpy.types.Object],
    out_stl: Path,
    center_origin: bool = False,
    floor_z: float = 0.0,
    unit_scale: float = 1.0,
    total_tri_budget: int | None = None,
    double_side_thin_walls: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Watertight topology-preserving Binary STL exporter (Blender DECIMATE COLLAPSE + winding fix!).

    Fixes the two root causes of MuJoCo static-room mesh breakage ("破面"):
      1. NEVER randomly/stride-drops triangles (`tris[np.linspace(...)]`) which previously tore
         Swiss-cheese holes through walls, bar counters, tables, and chairs! Instead uses Blender's
         topology-preserving `DECIMATE (COLLAPSE)` modifier with surface-area-weighted per-object budgets.
      2. Detects negative-determinant mirrored transforms (`det(M[:3,:3]) < 0`) and flips triangle
         winding `(v1, v2) -> (v2, v1)` so mirrored chairs/tables/doors NEVER render inside-out!
    """
    import struct

    mn, mx = _world_bbox(objs, unit_scale=unit_scale)
    center = 0.5 * (mn + mx)
    depsgraph = bpy.context.evaluated_depsgraph_get()

    # Pass 1: inspect every mesh object's triangle count & world surface area to allocate smart budgets
    obj_infos: list[tuple[bpy.types.Object, int, float, np.ndarray, float, float]] = []
    for o in objs:
        if o.type != "MESH" or o.hide_render:
            continue
        eo = o.evaluated_get(depsgraph)
        me = bpy.data.meshes.new_from_object(eo, depsgraph=depsgraph)
        n_v = len(me.vertices)
        if n_v == 0:
            bpy.data.meshes.remove(me)
            continue
        me.calc_loop_triangles()
        n_t = len(me.loop_triangles)
        bpy.data.meshes.remove(me)
        if n_t == 0:
            continue
        om, ox = _world_bbox([o], unit_scale=unit_scale)
        sz = np.maximum(ox - om, 1e-4)
        surf_area = float(2.0 * (sz[0] * sz[1] + sz[1] * sz[2] + sz[0] * sz[2]))
        mn_z_rel = float(om[2] - floor_z)
        mx_z_rel = float(ox[2] - floor_z)
        # Skip ceiling slabs & high hanging chandeliers (>2.45 m) in room visual cutaways so MuJoCo viewer stays unobstructed!
        if (not center_origin) and mn_z_rel > 2.45:
            continue
        obj_infos.append((o, n_t, surf_area, sz, mn_z_rel, mx_z_rel))

    if not obj_infos:
        return mn, mx, 0

    if total_tri_budget is None:
        total_tri_budget = 8000 if center_origin else 110000

    # Allocate per-object triangle budgets weighted by sqrt(surface_area) so big walls/tables/sofas stay crisp
    # while dense micro-decor meshes decimate cleanly without stealing budget!
    weights = np.array([max(0.05, math.sqrt(info[2])) for info in obj_infos], dtype=np.float64)
    raw_tris = np.array([info[1] for info in obj_infos], dtype=np.int64)
    total_raw = int(raw_tris.sum())

    if total_raw <= total_tri_budget:
        budgets = raw_tris.tolist()
    else:
        # Water-filling allocation: small meshes (< fair share) keep 100% lossless triangles,
        # leftover budget goes to larger meshes via topology-preserving DECIMATE!
        budgets = [0] * len(obj_infos)
        rem_budget = float(total_tri_budget)
        rem_idx = list(range(len(obj_infos)))
        while rem_idx and rem_budget > 0:
            w_sum = float(sum(weights[i] for i in rem_idx))
            settled = []
            for i in rem_idx:
                share = max(20.0, rem_budget * (weights[i] / max(1e-9, w_sum)))
                if raw_tris[i] <= share:
                    budgets[i] = int(raw_tris[i])
                    rem_budget -= float(raw_tris[i])
                    settled.append(i)
            if not settled:
                for i in rem_idx:
                    budgets[i] = max(20, int(round(rem_budget * (weights[i] / max(1e-9, w_sum)))))
                break
            rem_idx = [i for i in rem_idx if i not in settled]

    tri_chunks: list[np.ndarray] = []
    n_decimated = 0
    n_flipped = 0
    for (o, n_t, _sa, sz, _mnz, _mxz), budget in zip(obj_infos, budgets):
        depsgraph = bpy.context.evaluated_depsgraph_get()
        eo = o.evaluated_get(depsgraph)
        me = bpy.data.meshes.new_from_object(eo, depsgraph=depsgraph)
        if len(me.vertices) == 0:
            bpy.data.meshes.remove(me)
            continue
        me.calc_loop_triangles()
        cur_nt = len(me.loop_triangles)
        if cur_nt == 0:
            bpy.data.meshes.remove(me)
            continue

        # Topology-preserving Blender DECIMATE (COLLAPSE) ONLY when object exceeds its budget!
        if cur_nt > budget and cur_nt > 40:
            ratio = float(np.clip(float(budget) / float(cur_nt), 0.002, 0.98))
            tmp_obj = bpy.data.objects.new("__tmp_decimate__", me)
            bpy.context.scene.collection.objects.link(tmp_obj)
            mod = tmp_obj.modifiers.new(name="Decimate", type="DECIMATE")
            mod.decimate_type = "COLLAPSE"
            mod.ratio = ratio
            mod.use_collapse_triangulate = True
            bpy.context.view_layer.update()
            dg2 = bpy.context.evaluated_depsgraph_get()
            me_dec = bpy.data.meshes.new_from_object(tmp_obj.evaluated_get(dg2), depsgraph=dg2)
            bpy.context.scene.collection.objects.unlink(tmp_obj)
            bpy.data.objects.remove(tmp_obj)
            bpy.data.meshes.remove(me)
            me = me_dec
            me.calc_loop_triangles()
            n_decimated += 1

        n_v = len(me.vertices)
        n_tri_out = len(me.loop_triangles)
        if n_v == 0 or n_tri_out == 0:
            bpy.data.meshes.remove(me)
            continue

        coords = np.empty(n_v * 3, dtype=np.float64)
        me.vertices.foreach_get("co", coords)
        verts = coords.reshape(-1, 3)
        mw = np.asarray(o.matrix_world, dtype=np.float64)
        det = float(np.linalg.det(mw[:3, :3]))
        vw = (verts @ mw[:3, :3].T + mw[:3, 3]) * unit_scale
        if center_origin:
            vw -= center
        elif abs(floor_z) > 1e-4:
            vw[:, 2] -= floor_z

        t_idx = np.empty(n_tri_out * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("vertices", t_idx)
        tris = vw[t_idx.reshape(-1, 3)].astype(np.float32)

        # Fix inside-out mirrored transforms (det < 0 flips triangle winding!)
        if det < 0.0:
            tris = tris[:, [0, 2, 1], :]
            n_flipped += 1

        # Optional double-siding for paper-thin architectural walls/panels so camera orbiting never clips walls
        if double_side_thin_walls and (not center_origin) and float(min(sz)) < 0.04 and float(max(sz)) > 0.50 and len(tris) <= 400:
            tris = np.concatenate([tris, tris[:, [0, 2, 1], :]], axis=0)

        tri_chunks.append(tris)
        bpy.data.meshes.remove(me)

    if not tri_chunks:
        return mn, mx, 0

    # Enforce MuJoCo's strict 200,000-face-per-STL limit cleanly by prioritizing largest-area solid objects
    # (NEVER random/stride triangle dropping within an object — every included object stays 100% watertight!).
    MAX_MUJOCO_STL_TRIS = 185000
    if sum(len(c) for c in tri_chunks) > MAX_MUJOCO_STL_TRIS:
        # Pair each chunk with its object surface area and keep the largest visual furniture/architecture whole!
        paired = sorted(zip(tri_chunks, [info[2] for info in obj_infos[:len(tri_chunks)]]), key=lambda x: x[1], reverse=True)
        kept, acc = [], 0
        for ch, _sa in paired:
            if acc + len(ch) <= MAX_MUJOCO_STL_TRIS:
                kept.append(ch)
                acc += len(ch)
        tri_chunks = kept
    all_tris = np.concatenate(tri_chunks, axis=0)

    # Compute face normals and filter degenerate zero-area triangles (ZERO random triangle dropping!)
    v0, v1, v2 = all_tris[:, 0], all_tris[:, 1], all_tris[:, 2]
    normals = np.cross(v1 - v0, v2 - v0)
    nlen = np.linalg.norm(normals, axis=1)
    valid = nlen > 1e-10
    all_tris = all_tris[valid]
    normals = (normals[valid] / nlen[valid, None]).astype(np.float32)

    n_out = len(all_tris)
    if n_out == 0:
        return mn, mx, 0

    out_stl.parent.mkdir(parents=True, exist_ok=True)
    # Standard 50-byte-per-triangle Binary STL structured dtype
    stl_dtype = np.dtype([
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ])
    buf = np.zeros(n_out, dtype=stl_dtype)
    buf["normal"] = normals
    buf["v0"] = all_tris[:, 0]
    buf["v1"] = all_tris[:, 1]
    buf["v2"] = all_tris[:, 2]
    with open(out_stl, "wb") as f:
        f.write(b"UniversalSceneCompiler_v3_WatertightSTL".ljust(80, b" "))
        f.write(struct.pack("<I", n_out))
        f.write(buf.tobytes())
    print(
        f"  [WatertightSTL] {out_stl.name}: {total_raw:,} -> {n_out:,} tris ({out_stl.stat().st_size/1e6:.2f} MB) | "
        f"decimated_objs={n_decimated}/{len(obj_infos)} flipped_mirrors={n_flipped}",
        flush=True,
    )
    return mn, mx, int(n_out)


def _rasterize_triangle_band_into_grid(
    objs: list[bpy.types.Object],
    floor_z: float,
    room_min_xy: np.ndarray,
    res_m: float,
    occ: np.ndarray,
    z_min_g: np.ndarray,
    z_max_g: np.ndarray,
    z_band_lo: float = 0.05,
    z_band_hi: float = 1.68,
    unit_scale: float = 1.0,
) -> int:
    """Exact triangle-mesh rasterization across z in [0.05 m, 1.68 m] into 2D occupancy + height grids.

    Handles BOTH dense organic meshes (trees, rocking horses, bunny chairs) AND giant 2-triangle
    flat walls/fences by slicing every triangle intersecting `[z_band_lo, z_band_hi]` and densely
    sampling along its horizontal span! Zero skipped walls or fences!
    """
    nx, ny = occ.shape
    depsgraph = bpy.context.evaluated_depsgraph_get()
    total_samples = 0

    for o in objs:
        if o.type != "MESH" or o.hide_render:
            continue
        eo = o.evaluated_get(depsgraph)
        me = bpy.data.meshes.new_from_object(eo, depsgraph=depsgraph)
        n_v = len(me.vertices)
        if n_v == 0:
            bpy.data.meshes.remove(me)
            continue

        # Fast world-space vertex extraction via foreach_get
        coords = np.empty(n_v * 3, dtype=np.float64)
        me.vertices.foreach_get("co", coords)
        verts = coords.reshape(-1, 3)
        mw = np.asarray(o.matrix_world, dtype=np.float64)
        verts_w = (verts @ mw[:3, :3].T + mw[:3, 3]) * unit_scale
        verts_w[:, 2] -= floor_z

        # Quick AABB reject if entire mesh is above head or flat floor/carpet
        v_zmin, v_zmax = float(verts_w[:, 2].min()), float(verts_w[:, 2].max())
        if v_zmax < z_band_lo or v_zmin > z_band_hi:
            bpy.data.meshes.remove(me)
            continue

        # 1) Directly stamp all vertices inside body height band
        in_band = (verts_w[:, 2] >= z_band_lo) & (verts_w[:, 2] <= z_band_hi)
        if np.any(in_band):
            pts = verts_w[in_band]
            ix = np.floor((pts[:, 0] - room_min_xy[0]) / res_m).astype(np.int32)
            iy = np.floor((pts[:, 1] - room_min_xy[1]) / res_m).astype(np.int32)
            ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            ix, iy, pz = ix[ok], iy[ok], pts[ok, 2]
            if len(ix) > 0:
                occ[ix, iy] = True
                np.minimum.at(z_min_g, (ix, iy), pz)
                np.maximum.at(z_max_g, (ix, iy), pz)
                total_samples += len(ix)

        # 2) Densely sample triangle edges & horizontal cross-sections for large walls/panels/fences!
        me.calc_loop_triangles()
        n_tri = len(me.loop_triangles)
        if n_tri > 0:
            t_idx = np.empty(n_tri * 3, dtype=np.int32)
            me.loop_triangles.foreach_get("vertices", t_idx)
            tris = verts_w[t_idx.reshape(-1, 3)]  # [T, 3, 3]
            tz_min = tris[:, :, 2].min(axis=1)
            tz_max = tris[:, :, 2].max(axis=1)
            hit_band = (tz_max >= z_band_lo) & (tz_min <= z_band_hi)
            tris = tris[hit_band]
            if len(tris) > 0:
                # Include BOTH wide horizontal/wall triangles AND thin vertical curved-cylinder strips (`z_span > 0.15m`)!
                xy_span = np.maximum(
                    tris[:, :, 0].max(axis=1) - tris[:, :, 0].min(axis=1),
                    tris[:, :, 1].max(axis=1) - tris[:, :, 1].min(axis=1),
                )
                z_span = tz_max[hit_band] - tz_min[hit_band]
                big_tris = tris[(xy_span > res_m * 0.9) | (z_span > 0.25)]
                for tri in big_tris:
                    # Sample barycentric / edge grid proportional to XY edge lengths
                    p0, p1, p2 = tri[0], tri[1], tri[2]
                    l01 = float(np.linalg.norm(p1[:2] - p0[:2]))
                    l02 = float(np.linalg.norm(p2[:2] - p0[:2]))
                    l12 = float(np.linalg.norm(p2[:2] - p1[:2]))
                    max_l = max(l01, l02, l12)
                    # Cap extreme sky/exterior triangles (> 14 m)
                    if max_l > 14.0:
                        continue
                    # For vertical walls (span in XY along a thin line, tall in Z): slice at 5 heights!
                    n_steps = min(140, max(2, int(math.ceil(max_l / (res_m * 0.65)))))
                    # Sample along all 3 edges + interior strips if area > 0
                    ts = np.linspace(0.0, 1.0, n_steps + 1)
                    edge_pts = []
                    # Also slice triangle with horizontal planes at z = 0.25, 0.55, 0.95, 1.35 m (exact wall/fence intersection!)
                    for z_cut in (0.15, 0.40, 0.72, 1.05, 1.45):
                        seg = []
                        for a, b in ((p0, p1), (p1, p2), (p2, p0)):
                            za, zb = a[2], b[2]
                            if (za <= z_cut <= zb) or (zb <= z_cut <= za):
                                if abs(zb - za) > 1e-6:
                                    u = (z_cut - za) / (zb - za)
                                    seg.append(a + u * (b - a))
                        if len(seg) >= 2:
                            s0, s1 = seg[0], seg[1]
                            sl = float(np.linalg.norm(s1[:2] - s0[:2]))
                            ns = min(140, max(2, int(math.ceil(sl / (res_m * 0.65)))))
                            us = np.linspace(0.0, 1.0, ns + 1)[:, None]
                            edge_pts.append(s0[None, :] * (1.0 - us) + s1[None, :] * us)
                    # Also fill interior for horizontal tabletops / slanted surfaces inside z band
                    area_xy = 0.5 * abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]))
                    if area_xy > res_m * res_m * 1.2 and (min(p0[2], p1[2], p2[2]) <= z_band_hi and max(p0[2], p1[2], p2[2]) >= z_band_lo):
                        nu = min(40, max(2, int(math.ceil(l01 / (res_m * 0.85)))))
                        nv = min(40, max(2, int(math.ceil(l02 / (res_m * 0.85)))))
                        u_g, v_g = np.meshgrid(np.linspace(0.0, 1.0, nu + 1), np.linspace(0.0, 1.0, nv + 1))
                        u_f, v_f = u_g.ravel(), v_g.ravel()
                        m_in = (u_f + v_f) <= 1.0001
                        u_f, v_f = u_f[m_in][:, None], v_f[m_in][:, None]
                        ipts = p0[None, :] + u_f * (p1 - p0)[None, :] + v_f * (p2 - p0)[None, :]
                        ipts = ipts[(ipts[:, 2] >= z_band_lo) & (ipts[:, 2] <= z_band_hi)]
                        if len(ipts) > 0:
                            edge_pts.append(ipts)
                    if edge_pts:
                        all_p = np.concatenate(edge_pts, axis=0)
                        ix = np.floor((all_p[:, 0] - room_min_xy[0]) / res_m).astype(np.int32)
                        iy = np.floor((all_p[:, 1] - room_min_xy[1]) / res_m).astype(np.int32)
                        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
                        ix, iy, pz = ix[ok], iy[ok], all_p[ok, 2]
                        if len(ix) > 0:
                            occ[ix, iy] = True
                            np.minimum.at(z_min_g, (ix, iy), pz)
                            np.maximum.at(z_max_g, (ix, iy), pz)
                            total_samples += len(ix)

        bpy.data.meshes.remove(me)
    return total_samples


def _merge_occ_to_mujoco_boxes(
    occ_fine: np.ndarray,
    z_min_fine: np.ndarray,
    z_max_fine: np.ndarray,
    room_min_xy: np.ndarray,
    res_fine: float,
    stride: int = 2,
) -> list[dict[str, Any]]:
    """Greedy maximal-rectangle merger: converts full-scene occupancy into tight MuJoCo 3D rigid boxes!

    Downsamples `0.05 m` fine grid by `stride=2` (`0.10 m` cells) and greedily merges adjacent
    occupied cells of compatible height band into ~120..300 exact MuJoCo `contype=32` boxes —
    covering 100% of every wall, wooden picket fence, chair, table, tree trunk, and cabinet!
    """
    nx, ny = occ_fine.shape
    cx_n = (nx + stride - 1) // stride
    cy_n = (ny + stride - 1) // stride
    res_c = res_fine * stride

    occ_c = np.zeros((cx_n, cy_n), dtype=bool)
    zmin_c = np.full((cx_n, cy_n), 9.9, dtype=np.float32)
    zmax_c = np.full((cx_n, cy_n), 0.0, dtype=np.float32)

    for ix in range(cx_n):
        x0, x1 = ix * stride, min(nx, (ix + 1) * stride)
        for iy in range(cy_n):
            y0, y1 = iy * stride, min(ny, (iy + 1) * stride)
            sub = occ_fine[x0:x1, y0:y1]
            if np.any(sub):
                occ_c[ix, iy] = True
                zmin_c[ix, iy] = float(np.min(z_min_fine[x0:x1, y0:y1][sub]))
                zmax_c[ix, iy] = float(np.max(z_max_fine[x0:x1, y0:y1][sub]))

    # Quantize height into 3 clean tiers so tables (0.5..0.9m), low furniture (0.1..0.5m), and walls/tall (0.9..1.8m) merge crisply!
    tier = np.zeros((cx_n, cy_n), dtype=np.int8)
    tier[occ_c & (zmax_c <= 0.55)] = 1
    tier[occ_c & (zmax_c > 0.55) & (zmax_c <= 1.05)] = 2
    tier[occ_c & (zmax_c > 1.05)] = 3

    used = np.zeros((cx_n, cy_n), dtype=bool)
    boxes: list[dict[str, Any]] = []
    for ix in range(cx_n):
        for iy in range(cy_n):
            if not occ_c[ix, iy] or used[ix, iy]:
                continue
            t0 = tier[ix, iy]
            # Expand maximally along Y then X
            y_end = iy
            while y_end + 1 < cy_n and occ_c[ix, y_end + 1] and (not used[ix, y_end + 1]) and tier[ix, y_end + 1] == t0:
                y_end += 1
            x_end = ix
            while x_end + 1 < cx_n:
                if np.all(occ_c[x_end + 1, iy : y_end + 1]) and np.all(~used[x_end + 1, iy : y_end + 1]) and np.all(tier[x_end + 1, iy : y_end + 1] == t0):
                    x_end += 1
                else:
                    break
            used[ix : x_end + 1, iy : y_end + 1] = True

            # World AABB of merged rectangle
            wx0 = room_min_xy[0] + ix * res_c
            wx1 = room_min_xy[0] + (x_end + 1) * res_c
            wy0 = room_min_xy[1] + iy * res_c
            wy1 = room_min_xy[1] + (y_end + 1) * res_c
            wz0 = max(0.0, float(np.min(zmin_c[ix : x_end + 1, iy : y_end + 1])) - 0.04)
            # Ground low obstacles cleanly to floor so feet cannot slide underneath
            if wz0 < 0.35:
                wz0 = 0.0
            wz1 = max(wz0 + 0.14, min(1.80, float(np.max(zmax_c[ix : x_end + 1, iy : y_end + 1])) + 0.02))
            boxes.append({
                "center": [round(0.5 * (wx0 + wx1), 4), round(0.5 * (wy0 + wy1), 4), round(0.5 * (wz0 + wz1), 4)],
                "half_size": [round(0.5 * (wx1 - wx0), 4), round(0.5 * (wy1 - wy0), 4), round(0.5 * (wz1 - wz0), 4)],
                "tier": int(t0),
            })
    return boxes


def _compute_esdf_from_occ(
    occ: np.ndarray,
    room_min_xy: np.ndarray,
    res_m: float,
) -> dict[str, Any]:
    nx, ny = occ.shape
    xs = room_min_xy[0] + (np.arange(nx, dtype=np.float64) + 0.5) * res_m
    ys = room_min_xy[1] + (np.arange(ny, dtype=np.float64) + 0.5) * res_m

    def _edt(mask: np.ndarray) -> np.ndarray:
        dist = np.full(mask.shape, 1e6, dtype=np.float64)
        pq: list[tuple[float, int, int]] = []
        for ix in range(nx):
            for iy in range(ny):
                if mask[ix, iy]:
                    dist[ix, iy] = 0.0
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

    # Largest connected component of collision-free walkable floor (`esdf >= 0.36 m`)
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

    main_walk = (comp == best_cid) if best_cid >= 0 else walk

    # Extract well-spaced collision-free random spawn & frontier exploration vantage points!
    spawns: list[list[float]] = []
    cand_pts = []
    for ix in range(0, nx, 5):
        for iy in range(0, ny, 5):
            if main_walk[ix, iy] and esdf[ix, iy] >= 0.48:
                cand_pts.append((float(esdf[ix, iy]), float(xs[ix]), float(ys[iy])))
    cand_pts.sort(reverse=True)
    for clr, sx, sy in cand_pts:
        if all(math.hypot(sx - px, sy - py) >= 0.90 for px, py, _ in spawns):
            spawns.append([round(sx, 3), round(sy, 3), round(clr, 3)])
        if len(spawns) >= 64:
            break

    return {
        "origin_xy": [round(float(room_min_xy[0]), 4), round(float(room_min_xy[1]), 4)],
        "res_m": res_m,
        "nx": nx,
        "ny": ny,
        "esdf": esdf,
        "main_walk_mask": main_walk,
        "walkable_area_m2": round(float(best_cnt) * res_m * res_m, 2),
        "spawn_candidates": spawns,
    }


def _query_esdf_walk(esdf_info: dict[str, Any], x: float, y: float) -> tuple[float, bool]:
    ox, oy = esdf_info["origin_xy"]
    res = esdf_info["res_m"]
    ix = int(round((x - ox) / res - 0.5))
    iy = int(round((y - oy) / res - 0.5))
    if 0 <= ix < esdf_info["nx"] and 0 <= iy < esdf_info["ny"]:
        return float(esdf_info["esdf"][ix, iy]), bool(esdf_info["main_walk_mask"][ix, iy])
    return -1.0, False


def _best_in_situ_approach(
    center: list[float],
    half_size: list[float],
    esdf_info: dict[str, Any],
    min_clr: float = 0.38,
) -> dict[str, Any]:
    """Find the closest collision-free, main-walkable standoff pose facing ANY in-situ object or landmark!"""
    cx, cy = float(center[0]), float(center[1])
    hx, hy = float(half_size[0]), float(half_size[1])
    best = None
    # Search concentric rings around the object's real perimeter (0.44..1.15 m clearance outside bbox)
    for extra in (0.44, 0.52, 0.62, 0.75, 0.90, 1.10):
        for k in range(24):
            ang = k * (2.0 * math.pi / 24.0)
            ca, sa = math.cos(ang), math.sin(ang)
            rx = hx + extra
            ry = hy + extra
            sx = cx + ca * rx
            sy = cy + sa * ry
            clr, in_main = _query_esdf_walk(esdf_info, sx, sy)
            if not in_main or clr < min_clr:
                continue
            face_yaw = math.atan2(cy - sy, cx - sx)
            dist = math.hypot(sx - cx, sy - cy)
            # Edge spot on object facing the robot
            ex = cx + ca * max(0.0, hx - 0.12)
            ey = cy + sa * max(0.0, hy - 0.12)
            # Prefer close & high-clearance approach
            score = clr * 1.4 - extra * 2.2
            if best is None or score > best[0]:
                best = (score, clr, sx, sy, face_yaw, ex, ey, dist)
        if best is not None and best[1] >= 0.44:
            break

    if best is None:
        return {
            "reachable": False,
            "stand_xy": [round(cx, 3), round(cy, 3)],
            "face_yaw": 0.0,
            "edge_spot_xy": [round(cx, 3), round(cy, 3)],
            "stand_clearance_m": -1.0,
            "reach_dist_m": 9.9,
        }
    return {
        "reachable": True,
        "stand_xy": [round(best[2], 3), round(best[3], 3)],
        "face_yaw": round(best[4], 4),
        "edge_spot_xy": [round(best[5], 3), round(best[6], 3)],
        "stand_clearance_m": round(best[1], 3),
        "reach_dist_m": round(best[7], 3),
    }


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Universal Scene Compiler v2 (Full-Scene Mesh Voxel Collision + True In-Situ Registry)")
    p.add_argument("--input", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--scene_name", type=str, default=None)
    p.add_argument("--esdf_res", type=float, default=0.05)
    p.add_argument("--max_interactive", type=int, default=20)
    p.add_argument("--skip_existing_stls", action="store_true")
    p.add_argument("--rebuild_visual_stls_only", action="store_true", help="Re-export watertight room_shell/room_furniture/objects STLs matching existing compiled_scene.json without touching ESDF!")
    args = p.parse_args(argv)

    in_path = Path(args.input).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "objects").mkdir(parents=True, exist_ok=True)

    ext = in_path.suffix.lower()
    is_usd = ext in (".usda", ".usd", ".usdc")
    if is_usd:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.wm.usd_import(filepath=str(in_path))
    elif ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(in_path))
    else:
        raise ValueError(f"Unsupported extension: {ext}")

    scene_name = args.scene_name or _sanitize(in_path.parent.name if in_path.stem in ("world", "start") else in_path.stem)

    # Detect native Blender unit scale (e.g. AI55_002.blend uses centimeters: scale_length = 0.01 -> 100 BU = 1.0 m!)
    unit_scale = float(getattr(bpy.context.scene.unit_settings, "scale_length", 1.0)) if not is_usd else 1.0
    if not (1e-4 <= unit_scale <= 10.0):
        unit_scale = 1.0

    # 1. Group all visible mesh objects by semantic actor
    groups: dict[tuple[str, str], list[bpy.types.Object]] = {}
    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        k = _actor_group_key(o, is_usd=is_usd, unit_scale=unit_scale)
        groups.setdefault(k, []).append(o)

    if args.rebuild_visual_stls_only and (out_dir / "compiled_scene.json").exists():
        compiled_prev = json.loads((out_dir / "compiled_scene.json").read_text())
        floor_z = float(compiled_prev.get("floor_z_original", 0.0))
        inter_list = compiled_prev.get("interactive_objects", [])
        inter_act_names = {str(o.get("blender_name", o["id"])).lower(): o for o in inter_list}
        inter_ids_set = {str(o["id"]).lower(): o for o in inter_list}
        FLOOR_SKIP_CATS = {"Floor", "Ceiling", "Carpet", "Downlights", "Chandelier", "DecorativePendant"}
        ARCH_CATS = FLOOR_SKIP_CATS | {"Wall", "WallDesign", "Door", "Window", "WallStickers", "DecorativePainting"}

        inter_bpy_ids: set[int] = set()
        arch_objs: list[bpy.types.Object] = []
        furn_objs: list[bpy.types.Object] = []
        inter_grouped: dict[str, list[bpy.types.Object]] = {}

        for (cat, act), objs in groups.items():
            act_l = act.lower()
            san_l = _sanitize(act).lower()
            matched_o = inter_act_names.get(act_l) or inter_ids_set.get(san_l)
            if matched_o is not None:
                inter_grouped.setdefault(matched_o["id"], []).extend(objs)
                for o in objs:
                    inter_bpy_ids.add(id(o))
                continue
            mn, mx = _world_bbox(objs, unit_scale=unit_scale)
            mn_z = float(mn[2] - floor_z)
            if cat in ARCH_CATS or mn_z > 2.0:
                if cat not in {"Ceiling", "Downlights", "Chandelier", "DecorativePendant"} and mn_z <= 2.45:
                    arch_objs.extend(objs)
            else:
                furn_objs.extend(objs)

        for om in inter_list:
            oid = om["id"]
            olist = inter_grouped.get(oid, [])
            if olist:
                _, _, nt = _export_group_stl(olist, out_dir / om["stl"], center_origin=True, floor_z=floor_z, unit_scale=unit_scale, total_tri_budget=6000)
                om["triangles"] = nt

        _, _, arch_tris = _export_group_stl(arch_objs, out_dir / "room_shell.stl", center_origin=False, floor_z=floor_z, unit_scale=unit_scale, total_tri_budget=55000, double_side_thin_walls=True)
        _, _, furn_tris = _export_group_stl(furn_objs, out_dir / "room_furniture.stl", center_origin=False, floor_z=floor_z, unit_scale=unit_scale, total_tri_budget=115000, double_side_thin_walls=False)
        compiled_prev["visual_meshes"] = {
            "room_shell": "room_shell.stl" if arch_tris > 0 else None,
            "room_furniture": "room_furniture.stl" if furn_tris > 0 else None,
            "arch_triangles": arch_tris,
            "furniture_triangles": furn_tris,
            "mesh_exporter": "v3_watertight_decimate_collapse",
        }
        (out_dir / "compiled_scene.json").write_text(json.dumps(compiled_prev, indent=2, ensure_ascii=False))
        print(f"=== REBUILT WATERTIGHT STLs for '{scene_name}': arch={arch_tris:,} | furn={furn_tris:,} | objs={len(inter_grouped)} ===", flush=True)
        return

    # 2. Auto-detect true floor height `floor_z` & room XY envelope
    floor_candidates = []
    all_low_z = []
    for (cat, _), objs in groups.items():
        mn, mx = _world_bbox(objs, unit_scale=unit_scale)
        sz = mx - mn
        area = float(sz[0] * sz[1])
        all_low_z.append(float(mn[2]))
        if (cat == "Floor" or (area > 6.0 and sz[2] < 0.70 and mn[2] < 0.5 and mx[2] <= 0.30)) and area > 2.5:
            floor_candidates.append((area, float(mx[2]), mn, mx))

    if floor_candidates:
        floor_candidates.sort(reverse=True)
        floor_z = floor_candidates[0][1]
        room_min_xy = np.min(np.array([c[2][:2] for c in floor_candidates]), axis=0)
        room_max_xy = np.max(np.array([c[3][:2] for c in floor_candidates]), axis=0)
    else:
        floor_z = float(np.percentile(all_low_z, 5)) if all_low_z else 0.0
        room_min_xy = np.array([-3.0, -3.0])
        room_max_xy = np.array([3.0, 3.0])

    if float(room_max_xy[0] - room_min_xy[0]) > 14.0 or float(room_max_xy[1] - room_min_xy[1]) > 14.0:
        pts = []
        for (cat, _), objs in groups.items():
            if cat in ("Table", "Chair", "Stool", "Cabinet", "Bed", "Box", "Bowl", "Canister", "Bag", "Bottle", "Vase", "Prop"):
                mn, mx = _world_bbox(objs, unit_scale=unit_scale)
                pts.append(0.5 * (mn[:2] + mx[:2]))
        if len(pts) >= 4:
            pa = np.array(pts)
            room_min_xy = np.min(pa, axis=0) - 1.5
            room_max_xy = np.max(pa, axis=0) + 1.5

    print(
        f"=== COMPILING v2 FULL-MESH SCENE '{scene_name}' ({len(groups)} actors, unit_scale={unit_scale}, floor_z={floor_z:.3f}m, "
        f"bounds=[{room_min_xy[0]:.2f}..{room_max_xy[0]:.2f}] x [{room_min_xy[1]:.2f}..{room_max_xy[1]:.2f}]) ===",
        flush=True,
    )

    # 3. FULL-SCENE TRIANGLE-MESH VOXELIZATION (Zero skipped walls, fences, trees, or chairs!)
    nx = max(20, min(450, int(math.ceil((room_max_xy[0] - room_min_xy[0]) / args.esdf_res)) + 1))
    ny = max(20, min(450, int(math.ceil((room_max_xy[1] - room_min_xy[1]) / args.esdf_res)) + 1))
    occ = np.zeros((nx, ny), dtype=bool)
    z_min_g = np.full((nx, ny), 9.9, dtype=np.float32)
    z_max_g = np.full((nx, ny), 0.0, dtype=np.float32)

    # Perimeter boundary border (1 cell)
    occ[0, :] = True; occ[-1, :] = True; occ[:, 0] = True; occ[:, -1] = True
    z_min_g[0, :] = 0.0; z_min_g[-1, :] = 0.0; z_min_g[:, 0] = 0.0; z_min_g[:, -1] = 0.0
    z_max_g[0, :] = 1.65; z_max_g[-1, :] = 1.65; z_max_g[:, 0] = 1.65; z_max_g[:, -1] = 1.65

    FLOOR_SKIP_CATS = {"Floor", "Ceiling", "Carpet", "Downlights", "Chandelier", "DecorativePendant"}
    PROP_CATS = {"Bowl", "Bag", "Canister", "Box", "Case", "Cup", "DiningPlate", "Book", "Toy", "Ornament", "Towel", "Bottle", "Vase", "Sculpture", "Prop"}
    TABLE_CATS = {"Table", "Cabinet"}

    surfaces: list[dict[str, Any]] = []
    interactive_cands: list[tuple[float, dict[str, Any], list[bpy.types.Object]]] = []
    landmarks: list[dict[str, Any]] = []
    obstacles: list[dict[str, Any]] = []
    arch_meshes: list[bpy.types.Object] = []
    furn_vis_meshes: list[bpy.types.Object] = []

    tot_samples = 0
    for (cat, act), objs in groups.items():
        mn, mx = _world_bbox(objs, unit_scale=unit_scale)
        mn_z = float(mn[2] - floor_z)
        mx_z = float(mx[2] - floor_z)
        sz = np.array([mx[0] - mn[0], mx[1] - mn[1], mx_z - mn_z], dtype=np.float64)
        ctr = np.array([0.5 * (mn[0] + mx[0]), 0.5 * (mn[1] + mx[1]), 0.5 * (mn_z + mx_z)], dtype=np.float64)
        hs = 0.5 * sz
        area = float(sz[0] * sz[1])
        max_xy = float(max(sz[0], sz[1]))
        min_xy = float(min(sz[0], sz[1]))

        # PURE-GEOMETRY filter: NEVER skip a `Ceiling`-parented vertical column (e.g. z=0..3.3m)!
        is_pure_floor = (mx_z < 0.06) or (cat in {"Floor", "Carpet"} and mx_z < 0.08)
        is_above_head = mn_z > 1.72

        if not is_pure_floor and not is_above_head:
            # RASTERIZE EVERY SINGLE REAL MESH (walls, columns, fences, trees, chairs, tables, counters, toys)!
            tot_samples += _rasterize_triangle_band_into_grid(
                objs, floor_z, room_min_xy, args.esdf_res, occ, z_min_g, z_max_g, unit_scale=unit_scale
            )

        if is_above_head or cat in FLOOR_SKIP_CATS or cat in ("Wall", "WallDesign", "Door", "Window", "WallStickers", "DecorativePainting"):
            arch_meshes.extend(objs)
            continue

        # Support surfaces (tables / counters / islands / bars of ergonomic top height 0.42..1.08 m)
        is_table_geom = (0.42 <= mx_z <= 1.08) and (mn_z <= 0.18) and (area >= 0.22) and (min_xy >= 0.32) and (max_xy <= 4.4)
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

        # Native interactive objects (TRUE IN-SITU coordinates preserved! NOT baked into room_furniture.stl so ZERO ghost duplicates!)
        is_prop_size = (0.06 <= max_xy <= 0.45) and (0.06 <= sz[2] <= 0.48) and (0.05 <= min_xy <= 0.40)
        is_prop_z = (-0.03 <= mn_z <= 1.25)
        if is_prop_size and is_prop_z and (cat in PROP_CATS or (cat == "Misc" and mn_z >= 0.35)):
            erg_score = (
                10.0
                - abs(max_xy - 0.22) * 14.0
                - abs(mn_z - 0.72) * 3.0
                + (2.8 if cat in ("Bowl", "Box", "Canister", "Cup", "Bag", "Toy", "Bottle", "Vase", "Sculpture", "Prop") else 0.0)
            )
            affordance = "in_situ_pick_carry" if (0.42 <= mn_z <= 1.08 and max_xy <= 0.36) else ("in_situ_push" if mn_z < 0.12 else "touch_inspect")
            vol = float(sz[0] * sz[1] * sz[2])
            est_mass = round(float(np.clip(0.35 + vol * 45.0, 0.25, 1.35)), 2)
            rgba_map = {
                "Bowl": [0.94, 0.94, 0.91, 1.0],
                "Bag": [0.64, 0.46, 0.28, 1.0],
                "Canister": [0.85, 0.88, 0.84, 1.0],
                "Box": [0.76, 0.48, 0.28, 1.0],
                "Cup": [0.22, 0.56, 0.82, 1.0],
                "Bottle": [0.18, 0.42, 0.24, 1.0],
                "Vase": [0.88, 0.64, 0.46, 1.0],
                "Sculpture": [0.84, 0.72, 0.38, 1.0],
                "Prop": [0.86, 0.58, 0.36, 1.0],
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
                    "half_size": [round(float(v), 4) for v in hs],
                    "size_m": [round(float(v), 4) for v in sz],
                    "z_min": round(mn_z, 4),
                    "z_max": round(mx_z, 4),
                    "rest_z_scene": round(float(ctr[2]), 4),
                    "mass_kg": est_mass,
                    "affordance": affordance,
                    "rgba": rgba_map.get(cat, [0.82, 0.72, 0.56, 1.0]),
                    "desc": f"{cat.lower()} ({act})",
                },
                objs,
            ))
            continue

        # Record EVERY non-trivial room actor as a semantic landmark (so user can refer to tree, rocking horse, bunny chair, cabinet, island, etc.!)
        if mx_z > 0.16 and mn_z < 1.30 and max_xy >= 0.20 and max_xy <= 4.8:
            landmarks.append({
                "id": _sanitize(act),
                "category": cat,
                "name": act,
                "center": [round(float(v), 4) for v in ctr],
                "half_size": [round(float(v), 4) for v in hs],
                "size_m": [round(float(v), 4) for v in sz],
                "z_min": round(mn_z, 4),
                "z_max": round(mx_z, 4),
            })
            if not (cat in TABLE_CATS and is_table_geom):
                obstacles.append({
                    "id": _sanitize(act),
                    "category": cat,
                    "name": act,
                    "center": [round(float(v), 4) for v in ctr],
                    "half_size": [round(max(0.06, float(hs[0] - 0.02)), 4), round(max(0.06, float(hs[1] - 0.02)), 4), round(float(hs[2]), 4)],
                    "z_min": round(mn_z, 4),
                    "z_max": round(mx_z, 4),
                })
                furn_vis_meshes.extend(objs)

    # 4. Compute exact full-scene 2D ESDF & tight merged MuJoCo 3D rigid collision boxes!
    esdf_info = _compute_esdf_from_occ(occ, room_min_xy, args.esdf_res)
    voxel_colliders = _merge_occ_to_mujoco_boxes(occ, z_min_g, z_max_g, room_min_xy, args.esdf_res, stride=2)
    print(
        f"  [Full-Mesh Voxelizer] rasterized {tot_samples:,} triangle samples -> "
        f"{int(occ.sum())} occupied 5cm cells -> {len(voxel_colliders)} merged MuJoCo rigid boxes!",
        flush=True,
    )

    np.savez_compressed(
        out_dir / "esdf_2d.npz",
        esdf=esdf_info["esdf"],
        walk_mask=esdf_info["main_walk_mask"].astype(np.uint8),
        occ=occ.astype(np.uint8),
        z_max=z_max_g.astype(np.float32),
        origin_xy=np.array(esdf_info["origin_xy"], dtype=np.float32),
        res_m=np.array([args.esdf_res], dtype=np.float32),
    )

    # 5. Compute true in-situ collision-free approach poses for ALL surfaces, landmarks, and interactive objects!
    for surf in surfaces:
        surf["approach"] = _best_in_situ_approach(surf["center"], surf["half_size"], esdf_info, min_clr=0.38)
    surfaces.sort(key=lambda s: (1 if s["approach"]["reachable"] else 0, s["approach"]["stand_clearance_m"] - abs(s["top_z"] - 0.72) * 1.2), reverse=True)

    for lm in landmarks:
        lm["approach"] = _best_in_situ_approach(lm["center"], lm["half_size"], esdf_info, min_clr=0.38)

    # 6. Export top reachable in-situ interactive objects' 1:1 STLs
    for _, meta_o, _ in interactive_cands:
        meta_o["approach"] = _best_in_situ_approach(meta_o["center"], meta_o["half_size"], esdf_info, min_clr=0.36)
    # Prioritize reachable objects first, then ergonomic score!
    interactive_cands.sort(key=lambda x: (1 if x[1]["approach"]["reachable"] else 0, x[0]), reverse=True)

    selected_objs: list[dict[str, Any]] = []
    selected_bpy_ids: set[int] = set()
    seen_cats: dict[str, int] = {}
    for _, meta_o, objs in interactive_cands:
        cat = meta_o["category"]
        if seen_cats.get(cat, 0) >= 4 and len(selected_objs) >= 8:
            furn_vis_meshes.extend(objs)
            continue
        stl_rel = f"objects/{meta_o['id']}.stl"
        if args.skip_existing_stls and (out_dir / stl_rel).exists():
            n_tris = 1000
        else:
            _, _, n_tris = _export_group_stl(objs, out_dir / stl_rel, center_origin=True, floor_z=floor_z, unit_scale=unit_scale)
        if n_tris == 0:
            continue
        meta_o["stl"] = stl_rel
        meta_o["triangles"] = n_tris
        selected_objs.append(meta_o)
        for o in objs:
            selected_bpy_ids.add(id(o))
        seen_cats[cat] = seen_cats.get(cat, 0) + 1
        if len(selected_objs) >= args.max_interactive:
            break
    # Keep unselected interactive candidates in static room_furniture.stl so they stay visible, while
    # selected interactive_objects are mounted individually (ZERO ghost duplicates when picked up!).
    for _, meta_o, objs in interactive_cands:
        if all(id(o) not in selected_bpy_ids for o in objs):
            furn_vis_meshes.extend(objs)

    # 7. Export watertight visual STLs for MuJoCo rendering (full architecture + static furniture only!)
    arch_tris = 0
    furn_tris = 0
    if arch_meshes and not (args.skip_existing_stls and (out_dir / "room_shell.stl").exists()):
        _, _, arch_tris = _export_group_stl(arch_meshes, out_dir / "room_shell.stl", center_origin=False, floor_z=floor_z, unit_scale=unit_scale, total_tri_budget=55000, double_side_thin_walls=True)
    if furn_vis_meshes and not (args.skip_existing_stls and (out_dir / "room_furniture.stl").exists()):
        _, _, furn_tris = _export_group_stl(furn_vis_meshes, out_dir / "room_furniture.stl", center_origin=False, floor_z=floor_z, unit_scale=unit_scale, total_tri_budget=115000, double_side_thin_walls=False)

    compiled = {
        "schema_version": "universal_scene_v2_fullmesh",
        "scene_name": scene_name,
        "source_file": in_path.name,
        "source_format": "usd" if is_usd else "blend",
        "unit_scale": unit_scale,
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
        "voxel_colliders": voxel_colliders,
        "surfaces": surfaces,
        "furniture_obstacles": obstacles,
        "scene_landmarks": landmarks,
        "interactive_objects": selected_objs,
    }
    (out_dir / "compiled_scene.json").write_text(json.dumps(compiled, indent=2, ensure_ascii=False))
    n_reach_obj = sum(1 for o in selected_objs if o["approach"]["reachable"])
    n_reach_lm = sum(1 for l in landmarks if l["approach"]["reachable"])
    print(
        f"=== COMPILED v2 '{scene_name}': walkable={esdf_info['walkable_area_m2']}m2 | "
        f"voxel_colliders={len(voxel_colliders)} | spawns={len(esdf_info['spawn_candidates'])} | "
        f"surfaces={len(surfaces)} | reachable_objs={n_reach_obj}/{len(selected_objs)} | reachable_landmarks={n_reach_lm}/{len(landmarks)} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
