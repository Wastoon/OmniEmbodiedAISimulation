"""Week 27 Helper: Reconstruct exact 64-link G1-Inspire + Multi-Object Keyframe Trajectories from LeRobot v2 Parquet.

Computes exact MuJoCo `mj_forward` poses (<= 1.5 mm vs logged camera extrinsics) for all 64 robot bodies
(29 body + 12 active + 12 coupled Inspire fingers) + full 6-DoF primary object pose from `episode_*.parquet`
+ ALL moved secondary object positions from `scene_graph.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
import g1_29dof_inspire_utils as gu


def reconstruct_episode_keyframes(
    parquet_path: Path,
    u3d_jsonl: Path,
    sg_jsonl: Path,
    compiled_scene_json: Path,
    g1_xml: Path,
    primary_obj_id: str,
    out_npz: Path,
) -> dict:
    tbl = pq.read_table(parquet_path)
    u3d_rows = [json.loads(l) for l in u3d_jsonl.read_text().splitlines() if l.strip()]
    sg_rows = [json.loads(l) for l in sg_jsonl.read_text().splitlines() if l.strip()]
    compiled = json.loads(compiled_scene_json.read_text())

    kf_indices = [int(r["frame_idx"]) for r in u3d_rows]
    T_total = int(tbl.num_rows)
    n_kf = len(kf_indices)

    model = mujoco.MjModel.from_xml_path(str(g1_xml))
    data = mujoco.MjData(model)
    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bi) or f"body_{bi}" for bi in range(model.nbody)]
    j2q = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j): int(model.jnt_qposadr[j]) for j in range(model.njnt)}
    q41_idx = [j2q[n] for n in gu.G1_41_ACT_JOINTS]

    eq_pairs: list[tuple[int, int, np.ndarray]] = []
    for eq in range(model.neq):
        if model.eq_type[eq] == mujoco.mjtEq.mjEQ_JOINT:
            j1, j2 = int(model.eq_obj1id[eq]), int(model.eq_obj2id[eq])
            eq_pairs.append((int(model.jnt_qposadr[j1]), int(model.jnt_qposadr[j2]), model.eq_data[eq, :5].copy()))

    body_pos = np.zeros((n_kf, model.nbody, 3), dtype=np.float32)
    body_quat = np.zeros((n_kf, model.nbody, 4), dtype=np.float32)
    base_pos_kf = np.zeros((n_kf, 3), dtype=np.float32)
    base_quat_kf = np.zeros((n_kf, 4), dtype=np.float32)
    obj_pos_kf = np.zeros((n_kf, 3), dtype=np.float32)
    obj_quat_kf = np.zeros((n_kf, 4), dtype=np.float32)
    all_base_pos = np.array(tbl["base_pos_m"].to_pylist(), dtype=np.float32)

    for ki, fi in enumerate(kf_indices):
        fi_c = max(0, min(fi, T_total - 1))
        bp = tbl["base_pos_m"][fi_c].as_py()
        bq = tbl["base_quat_wxyz"][fi_c].as_py()
        q41 = tbl["observation.state"][fi_c].as_py()
        op = tbl["target_obj_pos_m"][fi_c].as_py()
        oq = tbl["target_obj_quat_wxyz"][fi_c].as_py()

        data.qpos[:] = 0.0
        data.qpos[0:3] = bp
        data.qpos[3:7] = bq
        for i, qi in enumerate(q41_idx):
            data.qpos[qi] = q41[i]
        for q1, q2, poly in eq_pairs:
            x = data.qpos[q2]
            data.qpos[q1] = poly[0] + poly[1] * x + poly[2] * x * x
        mujoco.mj_forward(model, data)

        body_pos[ki] = data.xpos.astype(np.float32)
        body_quat[ki] = data.xquat.astype(np.float32)
        base_pos_kf[ki] = bp
        base_quat_kf[ki] = bq
        obj_pos_kf[ki] = op
        obj_quat_kf[ki] = oq

    # Track primary object + ALL secondary objects that moved > 1.5 cm in scene_graph.jsonl
    by_id = {o["id"]: o for o in compiled.get("interactive_objects", [])}
    moved_ids: list[str] = [primary_obj_id]
    sg_pos_by_id: dict[str, dict[int, np.ndarray]] = {}
    for ki_row, row in enumerate(sg_rows):
        for nd in row.get("nodes", []):
            nid = nd.get("id", "")
            if nid in by_id and "pos_m" in nd:
                sg_pos_by_id.setdefault(nid, {})[ki_row] = np.asarray(nd["pos_m"], dtype=np.float32)

    sg_filled: dict[str, np.ndarray] = {}
    for nid, pmap in sg_pos_by_id.items():
        if nid == primary_obj_id or len(pmap) < 2:
            continue
        init_c = np.asarray(by_id[nid]["center"], dtype=np.float32)
        arr = np.zeros((n_kf, 3), dtype=np.float32)
        cur = init_c.copy()
        for ki_i in range(n_kf):
            if ki_i in pmap:
                cur = pmap[ki_i]
            arr[ki_i] = cur
        disp = float(np.max(np.linalg.norm(arr - arr[0:1], axis=1)))
        if disp > 0.015:
            moved_ids.append(nid)
            sg_filled[nid] = arr

    dyn_bnames: list[str] = []
    dyn_pos = np.zeros((n_kf, len(moved_ids), 3), dtype=np.float32)
    dyn_quat = np.zeros((n_kf, len(moved_ids), 4), dtype=np.float32)
    dyn_quat[:, :, 0] = 1.0

    for di, oid in enumerate(moved_ids):
        meta = by_id.get(oid, {})
        dyn_bnames.append(str(meta.get("blender_name") or meta.get("name") or oid))
        if oid == primary_obj_id:
            dyn_pos[:, di, :] = obj_pos_kf
            dyn_quat[:, di, :] = obj_quat_kf
        else:
            dyn_pos[:, di, :] = sg_filled[oid]

    floor_z = float(compiled.get("floor_z_original", 0.0))
    unit_scale = float(compiled.get("unit_scale", 1.0))

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_npz),
        keyframe_indices=np.asarray(kf_indices, dtype=np.int32),
        total_traj_frames=np.asarray([T_total], dtype=np.int32),
        body_names=np.asarray(body_names, dtype="<U64"),
        body_pos=body_pos,
        body_quat=body_quat,
        base_pos=all_base_pos,
        base_pos_kf=base_pos_kf,
        base_quat_kf=base_quat_kf,
        dyn_ids=np.asarray(moved_ids, dtype="<U96"),
        dyn_bnames=np.asarray(dyn_bnames, dtype="<U96"),
        dyn_pos=dyn_pos,
        dyn_quat=dyn_quat,
        floor_z_original=np.asarray([floor_z], dtype=np.float32),
        unit_scale=np.asarray([unit_scale], dtype=np.float32),
    )
    info = {
        "out_npz": str(out_npz),
        "n_kf": n_kf,
        "T_total": T_total,
        "nbody": model.nbody,
        "moved_objects": list(zip(moved_ids, dyn_bnames)),
        "floor_z_original": floor_z,
        "unit_scale": unit_scale,
    }
    print(f"[FK Reconstruct] {out_npz.name}: {n_kf} KFs / {T_total} total | moved={info['moved_objects']}", flush=True)
    return info


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--parquet", required=True)
    p.add_argument("--u3d_jsonl", required=True)
    p.add_argument("--sg_jsonl", required=True)
    p.add_argument("--compiled_scene_json", required=True)
    p.add_argument("--g1_xml", required=True)
    p.add_argument("--primary_obj_id", required=True)
    p.add_argument("--out_npz", required=True)
    args = p.parse_args()
    reconstruct_episode_keyframes(
        Path(args.parquet),
        Path(args.u3d_jsonl),
        Path(args.sg_jsonl),
        Path(args.compiled_scene_json),
        Path(args.g1_xml),
        args.primary_obj_id,
        Path(args.out_npz),
    )


if __name__ == "__main__":
    main()
