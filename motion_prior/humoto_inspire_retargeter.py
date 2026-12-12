"""HUMOTO -> Unitree G1 29-DoF + Inspire 5-Finger DFQ Analytical & Object-Centric Retargeter.

Parses REAL Adobe HUMOTO 4D Hand-Object Interaction `.glb` files (69 Mixamo/SMPL-X body + 30
articulated 5-finger bones + synchronized 6-DoF object tracks) with ZERO external Blender/FBX deps,
and retargets them into a 50 Hz G1 29-DoF + Inspire 12-actuated-finger atomic skill library:
  `motion_prior/g1_29dof_inspire_humoto_bank.npz`
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
import g1_29dof_inspire_utils as gu  # noqa: E402


CURATED_HUMOTO_SKILLS: list[tuple[str, str, str]] = [
    ("humoto_vase_grasp_transfer", "carry_vase_right_hand_transfer_to_left_hand_transfer_to_right_hand_walk_around-942", "Single-hand vase cylindrical grasp + hand-to-hand transfer + walk"),
    ("humoto_mug_power_grasp", "drinking_from_mug_with_right_hand-815", "Right-hand cylindrical power grasp + smooth lift + hold + lower"),
    ("humoto_bimanual_chest_carry", "carry_organizer_with_both_hands_at_chest_height-436", "Bimanual 5-finger wrap + chest carry + turn"),
    ("humoto_table_touch_grasp", "grasp_and_touch_notebook_with_right_hand_from_side_table-670", "Tabletop approach + precision pinch grasp & touch"),
    ("humoto_shelf_reach_transfer", "grasp_and_transfer_woven_basket_from_top_shelf_to_ground_while_stretch-767", "High shelf bimanual grasp + smooth lowering transfer"),
    ("humoto_table_inspect", "checking_organizer_medium_on_table-289", "Tabletop visual & tactile object inspection"),
    ("humoto_furniture_push_drag", "drag_side_table_walk_around-994", "Bimanual furniture contact push/pull"),
    ("humoto_wrist_pour_scoop", "baking_with_spatula_mixing_bowl_and_scooping_to_tray-244", "Dexterous wrist pronation/supination pour & bimanual manipulation"),
]


def _quat_xyzw_to_mat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-8:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _read_accessor(gltf: dict[str, Any], bin_buf: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    ctype = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[acc["componentType"]]
    nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    stride = bv.get("byteStride", 0)
    item_sz = np.dtype(ctype).itemsize * nc
    if stride and stride != item_sz:
        out = np.empty((count, nc), dtype=ctype)
        for i in range(count):
            out[i] = np.frombuffer(bin_buf, dtype=ctype, count=nc, offset=offset + i * stride)
    else:
        out = np.frombuffer(bin_buf, dtype=ctype, count=count * nc, offset=offset).reshape(count, nc).copy()
    return out[:, 0] if nc == 1 else out


def parse_humoto_glb(glb_path: Path, target_hz: float = 50.0, max_dur_s: float = 8.0) -> dict[str, Any]:
    """Parse a real Adobe HUMOTO `.glb` into 50 Hz world-space 3D joint positions (Z-up meters) + object pose."""
    raw = glb_path.read_bytes()
    c0_len, _ = struct.unpack_from("<II", raw, 12)
    gltf = json.loads(raw[20 : 20 + c0_len].decode("utf-8"))
    c1_off = 20 + c0_len
    c1_len, _ = struct.unpack_from("<II", raw, c1_off)
    bin_buf = raw[c1_off + 8 : c1_off + 8 + c1_len]

    nodes = gltf["nodes"]
    n_nodes = len(nodes)
    parent_of = [-1] * n_nodes
    for pi, nd in enumerate(nodes):
        for ch in nd.get("children", []):
            parent_of[ch] = pi
    node_names = [nd.get("name", f"n_{i}") for i, nd in enumerate(nodes)]

    # Base local TRS
    base_t = [np.array(nd.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64) for nd in nodes]
    base_r = [np.array(nd.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64) for nd in nodes]  # xyzw
    base_s = [np.array(nd.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64) for nd in nodes]

    # Collect animation tracks per (node_idx, path)
    tracks: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
    t_max = 0.0
    for anim in gltf.get("animations", []):
        samplers = anim["samplers"]
        for ch in anim["channels"]:
            tgt = ch["target"]
            if "node" not in tgt:
                continue
            ni, path = int(tgt["node"]), str(tgt["path"])
            if path not in ("translation", "rotation", "scale"):
                continue
            smp = samplers[ch["sampler"]]
            ts = _read_accessor(gltf, bin_buf, smp["input"]).astype(np.float64)
            vs = _read_accessor(gltf, bin_buf, smp["output"]).astype(np.float64)
            if len(ts) > 0:
                t_max = max(t_max, float(ts[-1]))
                tracks[(ni, path)] = (ts, vs)

    dur = min(max_dur_s, max(1.0, t_max))
    n_frames = max(25, int(round(dur * target_hz)))
    t_grid = np.linspace(0.0, dur, n_frames)

    # Topological order (parents before children)
    topo = []
    vis = [False] * n_nodes
    def _dfs(i: int) -> None:
        if vis[i]:
            return
        if parent_of[i] >= 0:
            _dfs(parent_of[i])
        vis[i] = True
        topo.append(i)
    for i in range(n_nodes):
        _dfs(i)

    # glTF is Y-up; rotate +90 deg around X -> MuJoCo Z-up: (x, y, z)_gltf -> (x, -z, y)_mujoco
    R_yup_to_zup = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)

    world_pos = np.zeros((n_frames, n_nodes, 3), dtype=np.float32)
    world_rot = np.zeros((n_frames, n_nodes, 3, 3), dtype=np.float32)

    # Pre-interpolate all animated channels
    interp_t: dict[int, np.ndarray] = {}
    interp_r: dict[int, np.ndarray] = {}
    interp_s: dict[int, np.ndarray] = {}
    for (ni, path), (ts, vs) in tracks.items():
        if len(ts) == 1:
            arr = np.repeat(vs[:1], n_frames, axis=0)
        else:
            idx = np.clip(np.searchsorted(ts, t_grid, side="right") - 1, 0, len(ts) - 2)
            t0, t1 = ts[idx], ts[idx + 1]
            alpha = np.clip((t_grid - t0) / np.maximum(t1 - t0, 1e-8), 0.0, 1.0)[:, None]
            v0, v1 = vs[idx], vs[idx + 1]
            if path == "rotation":
                # Hemisphere-aligned nlerp
                dots = np.sum(v0 * v1, axis=-1, keepdims=True)
                v1 = np.where(dots < 0.0, -v1, v1)
                arr = (1.0 - alpha) * v0 + alpha * v1
                arr = arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)
            else:
                arr = (1.0 - alpha) * v0 + alpha * v1
        if path == "translation":
            interp_t[ni] = arr
        elif path == "rotation":
            interp_r[ni] = arr
        elif path == "scale":
            interp_s[ni] = arr

    for fi in range(n_frames):
        mats = [None] * n_nodes
        for ni in topo:
            t_l = interp_t[ni][fi] if ni in interp_t else base_t[ni]
            r_l = interp_r[ni][fi] if ni in interp_r else base_r[ni]
            s_l = interp_s[ni][fi] if ni in interp_s else base_s[ni]
            M = np.eye(4, dtype=np.float64)
            M[:3, :3] = _quat_xyzw_to_mat(r_l) * s_l[None, :]
            M[:3, 3] = t_l
            pi = parent_of[ni]
            Mw = (mats[pi] @ M) if pi >= 0 else M
            mats[ni] = Mw
            world_pos[fi, ni] = (R_yup_to_zup @ Mw[:3, 3]).astype(np.float32)
            # Extract pure rotation
            R_w = R_yup_to_zup @ Mw[:3, :3]
            c_norms = np.maximum(np.linalg.norm(R_w, axis=0, keepdims=True), 1e-8)
            world_rot[fi, ni] = (R_w / c_norms).astype(np.float32)

    # Identify main object node (non-mixamorig, non-Armature node with animation or mesh)
    obj_node = -1
    for ni, nm in enumerate(node_names):
        if (not nm.startswith("mixamorig:")) and nm.lower() not in ("armature", "scene", "root"):
            if (ni, "translation") in tracks or (ni, "rotation") in tracks or "mesh" in nodes[ni]:
                obj_node = ni
                break

    return {
        "node_names": node_names,
        "name_to_idx": {nm: i for i, nm in enumerate(node_names)},
        "world_pos": world_pos,
        "world_rot": world_rot,
        "obj_node": obj_node,
        "obj_name": node_names[obj_node] if obj_node >= 0 else "object",
        "fps": target_hz,
    }


def _vec_angle(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    c = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.acos(c)


def retarget_humoto_to_g1_inspire(parsed: dict[str, Any]) -> dict[str, np.ndarray]:
    """Analytically retarget HUMOTO 69-bone body + 30-bone 5-finger hands -> G1 29-DoF + Inspire 12-actuated-finger!"""
    idx = parsed["name_to_idx"]
    P = parsed["world_pos"]  # [T, N, 3]
    T = P.shape[0]

    def _p(name: str) -> np.ndarray:
        return P[:, idx[name], :]

    hips = _p("mixamorig:Hips")
    spine2 = _p("mixamorig:Spine2")
    l_sh, l_el, l_ha = _p("mixamorig:LeftArm"), _p("mixamorig:LeftForeArm"), _p("mixamorig:LeftHand")
    r_sh, r_el, r_ha = _p("mixamorig:RightArm"), _p("mixamorig:RightForeArm"), _p("mixamorig:RightHand")
    l_hip, l_kn, l_ft = _p("mixamorig:LeftUpLeg"), _p("mixamorig:LeftLeg"), _p("mixamorig:LeftFoot")
    r_hip, r_kn, r_ft = _p("mixamorig:RightUpLeg"), _p("mixamorig:RightLeg"), _p("mixamorig:RightFoot")

    q41 = np.tile(gu.G1_41_DEFAULT_ANGLES[None, :], (T, 1)).astype(np.float32)
    hand_contact = np.zeros((T, 2), dtype=np.float32)  # [left_contact, right_contact]
    obj_rel = np.zeros((T, 3), dtype=np.float32)

    obj_p = P[:, parsed["obj_node"], :] if parsed["obj_node"] >= 0 else np.zeros((T, 3), dtype=np.float32)

    for t in range(T):
        # Build torso local orthonormal frame: +Z up (hips->spine2), +Y left (r_sh->l_sh), +X forward
        up = spine2[t] - hips[t]
        up = up / max(float(np.linalg.norm(up)), 1e-6)
        left_raw = l_sh[t] - r_sh[t]
        fwd = np.cross(left_raw, up)
        fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-6)
        left = np.cross(up, fwd)
        R_torso = np.stack([fwd, left, up], axis=1)  # columns are +X,+Y,+Z in world

        # Object position relative to torso
        if parsed["obj_node"] >= 0:
            obj_rel[t] = (R_torso.T @ (obj_p[t] - spine2[t])).astype(np.float32)
            dl = float(np.linalg.norm(obj_p[t] - l_ha[t]))
            dr = float(np.linalg.norm(obj_p[t] - r_ha[t]))
            hand_contact[t, 0] = 1.0 if dl < 0.24 else 0.0
            hand_contact[t, 1] = 1.0 if dr < 0.24 else 0.0

        # Waist pitch/roll from spine tilt relative to world Z
        q41[t, 13] = float(np.clip(-up[1] * 0.35, -0.25, 0.25))  # waist_roll
        q41[t, 14] = float(np.clip(math.asin(np.clip(fwd[2], -0.5, 0.5)) * 0.45, -0.30, 0.35))  # waist_pitch

        # Legs (gentle balanced knee/hip flexion matching HUMOTO crouch/stance!)
        for side_i, (hp, kn, ft, base_j) in enumerate([(l_hip[t], l_kn[t], l_ft[t], 0), (r_hip[t], r_kn[t], r_ft[t], 6)]):
            thigh = R_torso.T @ (kn - hp)
            shin = R_torso.T @ (ft - kn)
            knee_ang = float(np.clip(_vec_angle(thigh, shin), 0.12, 1.35))
            hip_p = float(np.clip(-math.atan2(thigh[0], -thigh[2]) - 0.15, -0.95, 0.55))
            q41[t, base_j + 0] = hip_p
            q41[t, base_j + 3] = knee_ang
            q41[t, base_j + 4] = float(np.clip(-hip_p - 0.55 * knee_ang, -0.60, 0.40))

        # Both 7-DoF Arms + 3-DoF Wrists!
        for side_name, sh, el, ha, sign_y, j0 in [
            ("Left", l_sh[t], l_el[t], l_ha[t], +1.0, 15),
            ("Right", r_sh[t], r_el[t], r_ha[t], -1.0, 22),
        ]:
            ua = R_torso.T @ (el - sh)
            fa = R_torso.T @ (ha - el)
            ua_n = ua / max(float(np.linalg.norm(ua)), 1e-6)
            fa_n = fa / max(float(np.linalg.norm(fa)), 1e-6)

            # G1 shoulder_pitch: 0=down, -pi/2=forward (+X), +pi/2=back
            sh_p = float(np.clip(-math.atan2(ua_n[0], -ua_n[2]), -2.2, 1.2))
            # G1 shoulder_roll: +outward for Left (+Y), -outward for Right (-Y)
            sh_r_out = math.atan2(sign_y * ua_n[1], math.hypot(ua_n[0], ua_n[2]))
            sh_r = float(np.clip(sign_y * max(0.05, sh_r_out), -1.35, 1.35))
            # Elbow flexion: G1 elbow=0 is ~90 deg bent; G1 elbow=+1.05 is straight!
            bend_human = _vec_angle(ua_n, fa_n)  # 0=straight, pi/2=90deg bent
            elbow_g1 = float(np.clip(1.05 - bend_human, -0.55, 1.45))
            # Shoulder yaw: inward forearm sweep toward chest/object
            sh_y = float(np.clip(sign_y * (-fa_n[1] * sign_y) * 0.95, -1.2, 1.2))

            # Wrist roll/pitch/yaw from real HUMOTO Hand -> Middle1 & Index1->Pinky1 palm plane!
            m1 = P[t, idx[f"mixamorig:{side_name}HandMiddle1"]]
            i1 = P[t, idx[f"mixamorig:{side_name}HandIndex1"]]
            p1 = P[t, idx[f"mixamorig:{side_name}HandPinky1"]]
            hand_fwd = R_torso.T @ (m1 - ha)
            hand_lat = R_torso.T @ (i1 - p1)
            hand_fwd_n = hand_fwd / max(float(np.linalg.norm(hand_fwd)), 1e-6)
            hand_lat_n = hand_lat / max(float(np.linalg.norm(hand_lat)), 1e-6)
            w_pitch = float(np.clip(math.asin(np.clip(hand_fwd_n[2] - fa_n[2], -0.8, 0.8)) * 0.85, -1.1, 1.1))
            w_roll = float(np.clip(math.atan2(hand_lat_n[2], max(0.15, abs(hand_lat_n[1]))) * 0.7 * sign_y, -1.3, 1.3))
            w_yaw = float(np.clip((hand_fwd_n[1] - fa_n[1]) * 0.8, -0.9, 0.9))

            q41[t, j0 : j0 + 7] = [sh_p, sh_r, sh_y, elbow_g1, w_roll, w_pitch, w_yaw]

        # REAL 5-FINGER HUMOTO -> INSPIRE DFQ 12-DoF ARTICULATED RETARGETING!
        for side_name, f_base in [("Left", 29), ("Right", 35)]:
            ha_p = P[t, idx[f"mixamorig:{side_name}Hand"]]
            m1_p = P[t, idx[f"mixamorig:{side_name}HandMiddle1"]]
            i1_p = P[t, idx[f"mixamorig:{side_name}HandIndex1"]]
            p1_p = P[t, idx[f"mixamorig:{side_name}HandPinky1"]]
            palm_fwd = m1_p - ha_p
            palm_lat = i1_p - p1_p

            # Thumb opposition yaw + flexion pitch from real HUMOTO Thumb1->2->3->4 bones!
            th1 = P[t, idx[f"mixamorig:{side_name}HandThumb1"]]
            th2 = P[t, idx[f"mixamorig:{side_name}HandThumb2"]]
            th3 = P[t, idx[f"mixamorig:{side_name}HandThumb3"]]
            th4 = P[t, idx[f"mixamorig:{side_name}HandThumb4"]]
            th_bend = _vec_angle(th2 - th1, th3 - th2) + 0.8 * _vec_angle(th3 - th2, th4 - th3)
            # Thumb opposition: how closely thumb tip faces index/middle palm plane
            th_opp = _vec_angle(th2 - th1, palm_lat)
            thumb_yaw = float(np.clip(0.35 + (math.pi * 0.5 - abs(th_opp - math.pi * 0.5)) * 0.65 + 0.25 * th_bend, 0.10, 1.25))
            thumb_pitch = float(np.clip(th_bend * 0.42, 0.0, 0.58))
            q41[t, f_base + 0] = thumb_yaw
            q41[t, f_base + 1] = thumb_pitch

            # 4 Fingers (Index, Middle, Ring, Pinky): exact MCP+PIP bend from real HUMOTO bones!
            for fi_k, fname in enumerate(["Index", "Middle", "Ring", "Pinky"]):
                b1 = P[t, idx[f"mixamorig:{side_name}Hand{fname}1"]]
                b2 = P[t, idx[f"mixamorig:{side_name}Hand{fname}2"]]
                b3 = P[t, idx[f"mixamorig:{side_name}Hand{fname}3"]]
                b4 = P[t, idx[f"mixamorig:{side_name}Hand{fname}4"]]
                mcp_bend = _vec_angle(b1 - ha_p, b2 - b1)
                pip_bend = _vec_angle(b2 - b1, b3 - b2)
                dip_bend = _vec_angle(b3 - b2, b4 - b3)
                # Map cumulative human finger curl into Inspire proximal [0.0..1.65] (which drives intermediate 1:1!)
                curl = float(np.clip(0.55 * mcp_bend + 0.72 * pip_bend + 0.35 * dip_bend, 0.04, 1.65))
                q41[t, f_base + 2 + fi_k] = curl

    # Gentle Savitzky-like moving average smoothing (window 5 = 0.10s) to remove mocap jitter
    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
    q41_sm = np.copy(q41)
    for j in range(41):
        q41_sm[:, j] = np.convolve(np.pad(q41[:, j], (2, 2), mode="edge"), kernel, mode="valid")

    return {
        "q41": q41_sm,
        "hand_contact": hand_contact,
        "obj_rel_torso": obj_rel,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Retarget real Adobe HUMOTO 5-finger HOI GLBs -> G1 29-DoF + Inspire bank")
    ap.add_argument("--humoto_dir", required=True)
    ap.add_argument("--g1_xml", required=True)
    ap.add_argument("--out_npz", required=True)
    args = ap.parse_args()

    hdir = Path(args.humoto_dir).expanduser().resolve()
    m = mujoco.MjModel.from_xml_path(str(Path(args.g1_xml).expanduser().resolve()))
    d = mujoco.MjData(m)
    j_names_53 = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, m.njnt)]
    rt_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "R_thumb_distal_tip_site")
    ri_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "R_index_intermediate_tip_site")
    lt_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "L_thumb_distal_tip_site")
    li_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "L_index_intermediate_tip_site")

    all_q41, all_contact, all_obj_rel = [], [], []
    clip_names, clip_descs, clip_offsets, clip_lengths = [], [], [], []
    offset = 0

    for skill_name, seq_dir, desc in CURATED_HUMOTO_SKILLS:
        glb_p = hdir / seq_dir / f"{seq_dir}.glb"
        if not glb_p.exists():
            print(f"  [SKIP] missing {glb_p}", flush=True)
            continue
        parsed = parse_humoto_glb(glb_p, target_hz=50.0, max_dur_s=7.0)
        ret = retarget_humoto_to_g1_inspire(parsed)
        q41 = ret["q41"]
        T = len(q41)

        # MuJoCo FK verification across clip!
        r_aps, l_aps = [], []
        for fi in range(0, T, 5):
            d.qpos[7:] = gu.expand_41_to_53_targets(q41[fi], j_names_53)
            mujoco.mj_forward(m, d)
            r_aps.append(float(np.linalg.norm(d.site_xpos[rt_sid] - d.site_xpos[ri_sid])) * 100.0)
            l_aps.append(float(np.linalg.norm(d.site_xpos[lt_sid] - d.site_xpos[li_sid])) * 100.0)

        print(
            f"  [HUMOTO->Inspire] {skill_name:28s} T={T:3d} ({T/50:.1f}s) obj={parsed['obj_name']:14s} | "
            f"R_aperture=[{min(r_aps):.1f}..{max(r_aps):.1f}]cm L_aperture=[{min(l_aps):.1f}..{max(l_aps):.1f}]cm | "
            f"R_curl=[{q41[:,37].min():.2f}..{q41[:,37].max():.2f}]rad",
            flush=True,
        )
        all_q41.append(q41)
        all_contact.append(ret["hand_contact"])
        all_obj_rel.append(ret["obj_rel_torso"])
        clip_names.append(skill_name)
        clip_descs.append(desc)
        clip_offsets.append(offset)
        clip_lengths.append(T)
        offset += T

    out_p = Path(args.out_npz).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p,
        q41=np.concatenate(all_q41, axis=0).astype(np.float32),
        hand_contact=np.concatenate(all_contact, axis=0).astype(np.float32),
        obj_rel_torso=np.concatenate(all_obj_rel, axis=0).astype(np.float32),
        clip_names=np.array(clip_names),
        clip_descs=np.array(clip_descs),
        clip_offsets=np.array(clip_offsets, dtype=np.int64),
        clip_lengths=np.array(clip_lengths, dtype=np.int64),
        joint_names_41=np.array(gu.G1_41_ACT_JOINTS),
        fps=np.array([50.0], dtype=np.float32),
    )
    print(f"=== SAVED HUMOTO G1-29DoF+INSPIRE BANK: {out_p} ({len(clip_names)} real HUMOTO clips, {offset} frames @ 50 Hz) ===", flush=True)


if __name__ == "__main__":
    main()
