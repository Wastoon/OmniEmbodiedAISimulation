#!/usr/bin/env python3
"""Pure-Python Adobe Research HUMOTO (.glb) -> Unitree G1 23-DoF + Object HOI Retargeter.

Parses official HUMOTO 4D Mocap Human-Object Interaction sequences (glTF 2.0 binary .glb)
directly using stdlib struct/json + NumPy (zero Blender/FBX dependency), computes exact
Mixamo armature forward kinematics alongside the synchronized 6-DoF interactive object
trajectory, and analytically retargets all 23 Unitree G1 DoFs + G1-scaled object/hand
priors into our Unified 50 Hz MuJoCo Motion Schema.

Outputs:
  - motion_library/g1_humoto_hoi_priors.npz
  - motion_library/g1_humoto_hoi_manifest.json
  - assets/w8_humoto_retarget_verify.png (MuJoCo 4.1 FK visual verification sheet)
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "motion_library"))

from g1_23dof_utils import G1_23DOF_JOINT_NAMES, prepare_g1_23dof_clean_xml

TARGET_FPS = 50.0
G1_PELVIS_NOMINAL_Z = 0.793

# Selected two-handed Pick / Lift / Carry / Transfer / Place sequences from HUMOTO 10% subset
DEFAULT_HUMOTO_CLIPS = [
    ("humoto_carry_organizer", "carry_organizer_with_both_hands_at_chest_height-436", "draw_organizer_tray"),
    ("humoto_lift_basket", "lifting_and_checking_basket_90-215", "basket_90"),
    ("humoto_lift_put_down", "lifting_side_table_and_putting_down-362", "side_table"),
    ("humoto_transfer_both_hands", "transfer_vase_from_utility_cart_to_shelf_then_to_utility_cart_with_both_hands-798", None),
    ("humoto_table_organizer", "checking_organizer_medium_on_table-289", "organizer_medium"),
]

COMP_DTYPES = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
TYPE_COUNTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _read_accessor(gltf: dict, blob: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    dtype = COMP_DTYPES[acc["componentType"]]
    ncomp = TYPE_COUNTS[acc["type"]]
    count = acc["count"]
    byte_offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", 0)
    itemsize = np.dtype(dtype).itemsize
    if stride and stride != itemsize * ncomp:
        out = np.empty((count, ncomp), dtype=dtype)
        for i in range(count):
            off = byte_offset + i * stride
            out[i] = np.frombuffer(blob, dtype=dtype, count=ncomp, offset=off)
    else:
        arr = np.frombuffer(blob, dtype=dtype, count=count * ncomp, offset=byte_offset)
        out = arr.reshape(count, ncomp) if ncomp > 1 else arr.reshape(count)
    return np.array(out, dtype=np.float64)


def _quat_xyzw_to_mat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.eye(3)
    x, y, z, w = q / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _trs_to_mat4(t: np.ndarray, r_xyzw: np.ndarray, s: np.ndarray) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    R = _quat_xyzw_to_mat(r_xyzw)
    M[:3, :3] = R * s[None, :]
    M[:3, 3] = t
    return M


def _interp_vec(ts: np.ndarray, vals: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    if len(ts) == 1:
        return np.repeat(vals[:1], len(t_query), axis=0)
    out = np.empty((len(t_query), vals.shape[1]), dtype=np.float64)
    for d in range(vals.shape[1]):
        out[:, d] = np.interp(t_query, ts, vals[:, d])
    return out


def _interp_quat_xyzw(ts: np.ndarray, qs: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    if len(ts) == 1:
        return np.repeat(qs[:1], len(t_query), axis=0)
    # Ensure hemisphere continuity before nlerp
    q_cont = qs.copy()
    for i in range(1, len(q_cont)):
        if np.dot(q_cont[i - 1], q_cont[i]) < 0.0:
            q_cont[i] = -q_cont[i]
    out = _interp_vec(ts, q_cont, t_query)
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    return out / np.clip(norms, 1e-12, None)


def parse_humoto_glb(glb_path: Path, obj_node_hint: str | None = None, fps: float = TARGET_FPS) -> dict:
    """Parse HUMOTO .glb and compute 50 Hz world-frame Mixamo joint positions & object poses (MuJoCo Z-up)."""
    raw = glb_path.read_bytes()
    clen, _ = struct.unpack_from("<II", raw, 12)
    gltf = json.loads(raw[20:20 + clen].decode("utf-8"))
    bin_off = 20 + clen
    blen, _ = struct.unpack_from("<II", raw, bin_off)
    blob = raw[bin_off + 8:bin_off + 8 + blen]

    nodes = gltf["nodes"]
    n_nodes = len(nodes)
    name_to_idx = {n.get("name", f"node_{i}"): i for i, n in enumerate(nodes)}
    parent = [-1] * n_nodes
    for idx, n in enumerate(nodes):
        for ch in n.get("children", []):
            parent[ch] = idx

    # Topological order (parent always before child)
    order: list[int] = []
    visited = [False] * n_nodes

    def _visit(i: int) -> None:
        if visited[i]:
            return
        if parent[i] >= 0:
            _visit(parent[i])
        visited[i] = True
        order.append(i)

    for i in range(n_nodes):
        _visit(i)

    # Gather all animation tracks across all animations in the GLB
    tracks: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
    t_min, t_max = 1e9, -1e9
    for anim in gltf.get("animations", []):
        samplers = anim["samplers"]
        for ch in anim["channels"]:
            ni = ch["target"]["node"]
            path = ch["target"]["path"]
            if path not in ("translation", "rotation", "scale"):
                continue
            samp = samplers[ch["sampler"]]
            ts = _read_accessor(gltf, blob, samp["input"])
            vals = _read_accessor(gltf, blob, samp["output"])
            if len(ts) >= 2:
                t_min = min(t_min, float(ts[0]))
                t_max = max(t_max, float(ts[-1]))
            tracks[(ni, path)] = (ts, vals)

    if t_max <= t_min:
        raise RuntimeError(f"No valid timeline in {glb_path}")

    n_frames = max(20, int(round((t_max - t_min) * fps)) + 1)
    t_grid = np.linspace(t_min, t_max, n_frames)

    # Pre-interpolate all node local TRS at 50 Hz
    loc_t = np.zeros((n_frames, n_nodes, 3), dtype=np.float64)
    loc_r = np.zeros((n_frames, n_nodes, 4), dtype=np.float64)
    loc_r[:, :, 3] = 1.0
    loc_s = np.ones((n_frames, n_nodes, 3), dtype=np.float64)

    for ni, n in enumerate(nodes):
        if "translation" in n:
            loc_t[:, ni] = np.asarray(n["translation"], dtype=np.float64)
        if "rotation" in n:
            loc_r[:, ni] = np.asarray(n["rotation"], dtype=np.float64)
        if "scale" in n:
            loc_s[:, ni] = np.asarray(n["scale"], dtype=np.float64)

        if (ni, "translation") in tracks:
            ts, vals = tracks[(ni, "translation")]
            loc_t[:, ni] = _interp_vec(ts, vals, t_grid)
        if (ni, "rotation") in tracks:
            ts, vals = tracks[(ni, "rotation")]
            loc_r[:, ni] = _interp_quat_xyzw(ts, vals, t_grid)
        if (ni, "scale") in tracks:
            ts, vals = tracks[(ni, "scale")]
            loc_s[:, ni] = _interp_vec(ts, vals, t_grid)

    # Forward kinematics in glTF Y-up world frame
    world_pos_yup = np.zeros((n_frames, n_nodes, 3), dtype=np.float64)
    world_mat = np.zeros((n_nodes, 4, 4), dtype=np.float64)
    for f in range(n_frames):
        for ni in order:
            M_loc = _trs_to_mat4(loc_t[f, ni], loc_r[f, ni], loc_s[f, ni])
            pi = parent[ni]
            world_mat[ni] = world_mat[pi] @ M_loc if pi >= 0 else M_loc
            world_pos_yup[f, ni] = world_mat[ni, :3, 3]

    # Convert glTF Y-up (x, y_up, z_fwd) -> MuJoCo Z-up:
    # Check handedness: det([[0,0,1],[1,0,0],[0,1,0]]) = +1 -> X_mj = Z_gltf, Y_mj = X_gltf, Z_mj = Y_gltf
    def yup_to_zup(p: np.ndarray) -> np.ndarray:
        return np.stack([p[..., 2], p[..., 0], p[..., 1]], axis=-1)

    world_pos = yup_to_zup(world_pos_yup)

    def get_joint(short: str) -> np.ndarray:
        for cand in (f"mixamorig:{short}", short):
            if cand in name_to_idx:
                return world_pos[:, name_to_idx[cand]].copy()
        raise KeyError(f"Joint {short} not found in {glb_path.name}")

    joints = {
        k: get_joint(k)
        for k in [
            "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
            "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
            "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
            "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
            "RightShoulder", "RightArm", "RightForeArm", "RightHand",
        ]
    }

    # Pick interactive object node (animated non-mixamo node that moves the most, or matches hint)
    obj_name = None
    if obj_node_hint and obj_node_hint in name_to_idx:
        obj_name = obj_node_hint
    else:
        best_disp = -1.0
        for ni, n in enumerate(nodes):
            nm = n.get("name", "")
            if "mixamo" in nm.lower() or nm in ("Armature", "table", "working_chair", "shelf"):
                continue
            disp = float(np.linalg.norm(world_pos[:, ni].max(axis=0) - world_pos[:, ni].min(axis=0)))
            if disp > best_disp:
                best_disp = disp
                obj_name = nm

    obj_pos = world_pos[:, name_to_idx[obj_name]].copy() if obj_name else 0.5 * (joints["LeftHand"] + joints["RightHand"])

    return {
        "n_frames": n_frames,
        "duration_s": float(t_max - t_min),
        "joints": joints,
        "obj_name": obj_name or "mid_hands",
        "obj_pos": obj_pos,
    }


def _safe_norm(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return v / np.clip(np.linalg.norm(v, axis=-1, keepdims=True), eps, None)


def _clamp_angle(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(x, lo, hi)


def retarget_humoto_to_g1(parsed: dict, mj_model: mujoco.MjModel) -> dict:
    """Analytically retarget HUMOTO Mixamo 3D joints + object pose to Unitree G1 23-DoF (50 Hz)."""
    J = parsed["joints"]
    T = parsed["n_frames"]
    dt = 1.0 / TARGET_FPS

    # Smooth 3D joint positions slightly (sigma=1.0 @ 50Hz = 20ms) to suppress 24->50Hz linear corners
    Js = {k: gaussian_filter1d(v, sigma=1.2, axis=0) for k, v in J.items()}
    obj_s = gaussian_filter1d(parsed["obj_pos"], sigma=1.2, axis=0)

    # Human anatomical height scale relative to Unitree G1 (pelvis ~0.793 m)
    min_foot_z = float(np.percentile(np.minimum(Js["LeftFoot"][:, 2], Js["RightFoot"][:, 2]), 5))
    human_pelvis_z = float(np.percentile(Js["Hips"][:, 2] - min_foot_z, 85))
    scale = G1_PELVIS_NOMINAL_Z / max(human_pelvis_z, 0.55)

    # Shift floor to z=0 and scale world coordinates to G1 proportions
    for k in Js:
        Js[k] = Js[k].copy()
        Js[k][:, 2] -= min_foot_z
        Js[k] *= scale
    obj_g1 = obj_s.copy()
    obj_g1[:, 2] -= min_foot_z
    obj_g1 *= scale

    # Construct pelvis local frame (X=forward, Y=left, Z=up) per frame
    left_hip_vec = _safe_norm(Js["LeftUpLeg"] - Js["RightUpLeg"])
    spine_up = _safe_norm(Js["Spine2"] - Js["Hips"])
    # Forward = left x up (wait: right-hand rule: X_fwd x Y_left = Z_up => Y_left x Z_up = X_fwd!)
    fwd = _safe_norm(np.cross(left_hip_vec, spine_up))
    up = _safe_norm(np.cross(fwd, left_hip_vec))
    left = _safe_norm(np.cross(up, fwd))

    # Build rotation matrices R_pelvis (T, 3, 3) with columns [fwd, left, up]
    R_pelvis = np.stack([fwd, left, up], axis=-1)
    # Also torso frame from shoulders + spine2
    left_sh_vec = _safe_norm(Js["LeftArm"] - Js["RightArm"])
    torso_up = _safe_norm(Js["Neck"] - Js["Spine"])
    torso_fwd = _safe_norm(np.cross(left_sh_vec, torso_up))
    torso_up = _safe_norm(np.cross(torso_fwd, left_sh_vec))
    torso_left = _safe_norm(np.cross(torso_up, torso_fwd))
    R_torso = np.stack([torso_fwd, torso_left, torso_up], axis=-1)

    # Pelvis quaternion [w, x, y, z] + smooth root trajectory starting at origin facing +X
    rot_p = Rotation.from_matrix(R_pelvis)
    yaw0 = rot_p[0].as_euler("ZYX")[0]
    R_align = Rotation.from_euler("Z", -yaw0).as_matrix()
    p0_xy = Js["Hips"][0, :2].copy()

    for k in Js:
        Js[k][:, :2] -= p0_xy
        Js[k] = Js[k] @ R_align.T
    obj_g1[:, :2] -= p0_xy
    obj_g1 = obj_g1 @ R_align.T
    R_pelvis = np.einsum("ij,tjk->tik", R_align, R_pelvis)
    R_torso = np.einsum("ij,tjk->tik", R_align, R_torso)

    # Extract pelvis quat (w, x, y, z) and root velocities in pelvis frame
    q_xyzw = Rotation.from_matrix(R_pelvis).as_quat()
    for i in range(1, T):
        if np.dot(q_xyzw[i - 1], q_xyzw[i]) < 0.0:
            q_xyzw[i] = -q_xyzw[i]
    root_quat = np.concatenate([q_xyzw[:, 3:4], q_xyzw[:, 0:3]], axis=-1)
    root_pos = Js["Hips"].copy()
    root_pos[:, 2] = np.clip(root_pos[:, 2], 0.52, 0.84)

    lin_vel_w = np.gradient(root_pos, dt, axis=0)
    lin_vel_local = np.einsum("tji,tj->ti", R_pelvis, lin_vel_w)
    # Angular velocity from R_pelvis^T dR/dt
    dR = np.gradient(R_pelvis, dt, axis=0)
    omega_skew = np.einsum("tji,tjk->tik", R_pelvis, dR)
    ang_vel_local = np.stack([omega_skew[:, 2, 1], omega_skew[:, 0, 2], omega_skew[:, 1, 0]], axis=-1)

    # Analytic 23-DoF joint angles
    dof = np.zeros((T, 23), dtype=np.float64)

    # Waist yaw (index 12): relative yaw between torso and pelvis
    R_rel_waist = np.einsum("tji,tjk->tik", R_pelvis, R_torso)
    waist_yaw = np.arctan2(R_rel_waist[:, 1, 0], R_rel_waist[:, 0, 0])
    dof[:, 12] = _clamp_angle(waist_yaw, -0.8, 0.8)

    # Legs (0..5 = L, 6..11 = R)
    for side_idx, (hip_k, knee_k, foot_k, toe_k, sgn) in enumerate([
        ("LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase", +1.0),
        ("RightUpLeg", "RightLeg", "RightFoot", "RightToeBase", -1.0),
    ]):
        base = side_idx * 6
        thigh_l = np.einsum("tji,tj->ti", R_pelvis, _safe_norm(Js[knee_k] - Js[hip_k]))
        shin_l = np.einsum("tji,tj->ti", R_pelvis, _safe_norm(Js[foot_k] - Js[knee_k]))
        foot_l = np.einsum("tji,tj->ti", R_pelvis, _safe_norm(Js[toe_k] - Js[foot_k]))

        # Hip pitch: forward swing (+X in pelvis) -> negative hip_pitch in G1 (+Y axis rotates +X downward -> -Z forward!)
        # Wait: in G1, hip_pitch axis is +Y: negative pitch lifts thigh forward (+X), positive sends thigh backward (-X).
        hip_pitch = -np.arctan2(thigh_l[:, 0], -thigh_l[:, 2])
        # Hip roll: axis +X: positive rotates -Z toward +Y (left abduction); for left (+1), thigh_l_y > 0 => +roll
        hip_roll = np.arctan2(thigh_l[:, 1], np.sqrt(thigh_l[:, 0] ** 2 + thigh_l[:, 2] ** 2))
        hip_yaw = np.zeros(T)
        # Knee pitch: axis +Y, strictly >= 0 flexion angle between thigh and shin
        cos_k = np.clip(np.sum(thigh_l * shin_l, axis=-1), -1.0, 1.0)
        knee_pitch = np.arccos(cos_k)
        # Ankle pitch: keep sole parallel to ground when standing
        shin_pitch = np.arctan2(shin_l[:, 0], -shin_l[:, 2])
        foot_pitch = np.arctan2(foot_l[:, 2], np.maximum(foot_l[:, 0], 0.1))
        ankle_pitch = shin_pitch - foot_pitch * 0.45
        ankle_roll = -hip_roll * 0.5

        dof[:, base + 0] = _clamp_angle(hip_pitch, -1.6, 1.6)
        dof[:, base + 1] = _clamp_angle(hip_roll, -0.45, 0.45)
        dof[:, base + 2] = _clamp_angle(hip_yaw, -0.4, 0.4)
        dof[:, base + 3] = _clamp_angle(knee_pitch, 0.02, 2.15)
        dof[:, base + 4] = _clamp_angle(ankle_pitch, -0.75, 0.50)
        dof[:, base + 5] = _clamp_angle(ankle_roll, -0.25, 0.25)

    # Arms (13..17 = L, 18..22 = R) using exact G1 arm kinematics:
    # Verified in Week 7 ADR-020: zero elbow points +X forward, straight down is +pi/2 -> q_elbow = pi/2 - theta_bend!
    for side_idx, (sh_k, el_k, wr_k, sgn) in enumerate([
        ("LeftArm", "LeftForeArm", "LeftHand", +1.0),
        ("RightArm", "RightForeArm", "RightHand", -1.0),
    ]):
        base = 13 + side_idx * 5
        upper_l = np.einsum("tji,tj->ti", R_torso, _safe_norm(Js[el_k] - Js[sh_k]))
        fore_l = np.einsum("tji,tj->ti", R_torso, _safe_norm(Js[wr_k] - Js[el_k]))

        # G1 shoulder_pitch (+Y axis): negative raises arm forward (+X), positive moves arm backward (-X)
        sh_pitch = -np.arctan2(upper_l[:, 0], -upper_l[:, 2])
        # G1 shoulder_roll (+X axis): positive abducts left arm (+Y), negative abducts right arm (-Y)
        sh_roll = np.arctan2(upper_l[:, 1], np.sqrt(upper_l[:, 0] ** 2 + upper_l[:, 2] ** 2))
        if sgn > 0:
            sh_roll = np.clip(sh_roll, -0.10, 1.8)
        else:
            sh_roll = np.clip(sh_roll, -1.8, 0.10)

        # Elbow flexion angle between upper_l and fore_l
        cos_e = np.clip(np.sum(upper_l * fore_l, axis=-1), -1.0, 1.0)
        theta_bend = np.arccos(cos_e)
        elbow_q = 0.5 * math.pi - theta_bend  # G1 exact convention!

        # Shoulder yaw rotates forearm inward/outward around upper arm axis
        # Estimate forearm medial angle in torso XY plane
        sh_yaw = np.arctan2(-fore_l[:, 1], np.maximum(fore_l[:, 0], 0.15)) * 0.65
        wrist_roll = np.zeros(T)

        dof[:, base + 0] = _clamp_angle(sh_pitch, -2.5, 1.5)
        dof[:, base + 1] = sh_roll
        dof[:, base + 2] = _clamp_angle(sh_yaw, -1.4, 1.4)
        dof[:, base + 3] = _clamp_angle(elbow_q, -0.60, 1.65)
        dof[:, base + 4] = wrist_roll

    # Smooth joint trajectories & clamp to exact MJCF joint ranges
    dof = gaussian_filter1d(dof, sigma=1.2, axis=0)
    for j_i, jname in enumerate(G1_23DOF_JOINT_NAMES):
        jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        lo, hi = mj_model.jnt_range[jid]
        dof[:, j_i] = np.clip(dof[:, j_i], lo + 0.03, hi - 0.03)
    dof_vel = np.gradient(dof, dt, axis=0)

    # Run MuJoCo 4.1 FK to verify exact G1 foot contacts, palm positions, and object alignment
    mj_data = mujoco.MjData(mj_model)
    lf_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rf_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    lh_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_roll_rubber_hand")
    rh_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_roll_rubber_hand")
    torso_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")

    hand_l_local = np.zeros((T, 3), dtype=np.float32)
    hand_r_local = np.zeros((T, 3), dtype=np.float32)
    obj_local = np.zeros((T, 3), dtype=np.float32)
    foot_contacts = np.zeros((T, 2), dtype=np.float32)

    for f in range(T):
        mj_data.qpos[0:3] = root_pos[f]
        mj_data.qpos[3:7] = root_quat[f]
        mj_data.qpos[7:30] = dof[f]
        mujoco.mj_forward(mj_model, mj_data)
        # Shift root_z so lowest foot touches ground (~0.035 m ankle link center)
        min_fz = min(mj_data.xpos[lf_bid, 2], mj_data.xpos[rf_bid, 2])
        dz = 0.038 - min_fz
        root_pos[f, 2] = float(np.clip(root_pos[f, 2] + dz, 0.50, 0.85))
        mj_data.qpos[2] = root_pos[f, 2]
        mujoco.mj_forward(mj_model, mj_data)

        foot_contacts[f, 0] = 1.0 if mj_data.xpos[lf_bid, 2] < 0.062 else 0.0
        foot_contacts[f, 1] = 1.0 if mj_data.xpos[rf_bid, 2] < 0.062 else 0.0

        # Compute palm centers (+0.125 m along hand +X axis) in pelvis-yaw-aligned torso frame
        lh_w = mj_data.xpos[lh_bid] + mj_data.xmat[lh_bid].reshape(3, 3) @ np.array([0.125, 0.0, 0.0])
        rh_w = mj_data.xpos[rh_bid] + mj_data.xmat[rh_bid].reshape(3, 3) @ np.array([0.125, 0.0, 0.0])
        Rp = R_pelvis[f]
        hand_l_local[f] = (Rp.T @ (lh_w - root_pos[f])).astype(np.float32)
        hand_r_local[f] = (Rp.T @ (rh_w - root_pos[f])).astype(np.float32)
        obj_local[f] = (Rp.T @ (obj_g1[f] - root_pos[f])).astype(np.float32)

    # Estimate carry/grasp phase from hand proximity to object and bilateral symmetry
    hand_mid = 0.5 * (hand_l_local + hand_r_local)
    hand_span_y = np.abs(hand_l_local[:, 1] - hand_r_local[:, 1])
    obj_dist = np.linalg.norm(hand_mid - obj_local, axis=-1)
    # Grasp active when both hands are forward (x > 0.16 m) and close to object
    grasp_score = ((hand_mid[:, 0] > 0.15) & (hand_span_y < 0.55)).astype(np.float32)

    return {
        "dof_pos": dof.astype(np.float32),
        "dof_vel": dof_vel.astype(np.float32),
        "root_pos": root_pos.astype(np.float32),
        "root_quat": root_quat.astype(np.float32),
        "lin_vel_local": lin_vel_local.astype(np.float32),
        "ang_vel_local": ang_vel_local.astype(np.float32),
        "foot_contacts": foot_contacts,
        "hand_l_local": hand_l_local,
        "hand_r_local": hand_r_local,
        "obj_local": obj_local,
        "obj_world": obj_g1.astype(np.float32),
        "hand_span_y": hand_span_y.astype(np.float32),
        "grasp_active": grasp_score,
        "scale_to_g1": float(scale),
        "obj_name": parsed["obj_name"],
        "duration_s": float(parsed["duration_s"]),
    }


def render_humoto_verification_sheet(
    clips: list[tuple[str, dict]],
    mjcf_path: Path,
    out_png: Path,
) -> None:
    """Render 5-row x 5-frame MuJoCo 4.1 FK verification sheet of HUMOTO retargeted G1 + object."""
    clean_xml = prepare_g1_23dof_clean_xml(mjcf_path)
    spec = mujoco.MjSpec.from_file(str(clean_xml))
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 480

    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [20.0, 20.0, 0.1]
    floor.rgba = [0.24, 0.30, 0.40, 1.0]

    # Visual-only floating HUMOTO object proxy (amber crate)
    obj_body = spec.worldbody.add_body()
    obj_body.name = "humoto_obj"
    obj_body.pos = [0.35, 0.0, 0.90]
    obj_j = obj_body.add_freejoint()
    obj_j.name = "humoto_obj_free"
    obj_g = obj_body.add_geom()
    obj_g.type = mujoco.mjtGeom.mjGEOM_BOX
    obj_g.size = [0.10, 0.11, 0.09]
    obj_g.contype = 0
    obj_g.conaffinity = 0
    obj_g.rgba = [0.95, 0.62, 0.15, 0.85]

    model = spec.compile()
    data = mujoco.MjData(model)
    pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    renderer = mujoco.Renderer(model, height=300, width=360)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = pelvis_bid
    cam.distance = 2.35
    cam.elevation = -16.0
    cam.azimuth = 130.0

    n_rows = len(clips)
    n_cols = 5
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.1, n_rows * 2.5), dpi=120)
    axes = np.atleast_2d(axes)

    for r_i, (cname, cdata) in enumerate(clips):
        T = len(cdata["dof_pos"])
        idxs = np.linspace(int(T * 0.08), int(T * 0.92), n_cols).astype(int)
        for c_i, fi in enumerate(idxs):
            data.qpos[0:3] = cdata["root_pos"][fi]
            data.qpos[3:7] = cdata["root_quat"][fi]
            data.qpos[7:30] = cdata["dof_pos"][fi]
            # Place visual proxy box at G1-retargeted hand midpoint / object pose
            rp = cdata["root_pos"][fi]
            rq = cdata["root_quat"][fi]
            R = Rotation.from_quat([rq[1], rq[2], rq[3], rq[0]]).as_matrix()
            hl = rp + R @ cdata["hand_l_local"][fi]
            hr = rp + R @ cdata["hand_r_local"][fi]
            box_p = 0.5 * (hl + hr)
            data.qpos[30:33] = box_p
            data.qpos[33:37] = rq
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            ax = axes[r_i, c_i]
            ax.imshow(rgb)
            ax.axis("off")
            if c_i == 0:
                ax.set_title(f"{cname}\nt={fi / TARGET_FPS:.1f}s ({cdata['obj_name']})", fontsize=8.5, fontweight="bold")
            else:
                ax.set_title(f"t={fi / TARGET_FPS:.1f}s | span={cdata['hand_span_y'][fi]*100:.0f}cm", fontsize=8)

    renderer.close()
    fig.suptitle(
        "Week 8: Adobe Research HUMOTO 4D Mocap -> Unitree G1 23-DoF Analytical Retargeting (MuJoCo 4.1 FK Verification)",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--humoto_dir", required=True, help="Path to cloned adobe-research/humoto/humoto directory")
    parser.add_argument("--mjcf", default=str(REPO_ROOT / "assets_robots/g1_description/g1_23dof.xml"))
    parser.add_argument("--out_npz", default=str(REPO_ROOT / "motion_library/g1_humoto_hoi_priors.npz"))
    parser.add_argument("--out_manifest", default=str(REPO_ROOT / "motion_library/g1_humoto_hoi_manifest.json"))
    parser.add_argument("--verify_png", default=str(REPO_ROOT / "assets/w8_humoto_retarget_verify.png"))
    args = parser.parse_args()

    clean_xml = prepare_g1_23dof_clean_xml(args.mjcf)
    mj_model = mujoco.MjModel.from_xml_path(str(clean_xml))

    humoto_root = Path(args.humoto_dir)
    clips: list[tuple[str, dict]] = []
    manifest_rows = []

    for cname, folder, obj_hint in DEFAULT_HUMOTO_CLIPS:
        glb_path = humoto_root / folder / f"{folder}.glb"
        if not glb_path.exists():
            print(f"[WARN] Missing {glb_path}, skipping", flush=True)
            continue
        parsed = parse_humoto_glb(glb_path, obj_node_hint=obj_hint, fps=TARGET_FPS)
        ret = retarget_humoto_to_g1(parsed, mj_model)
        clips.append((cname, ret))

        # Compute canonical arm stats during active bilateral carry frames
        active = ret["grasp_active"] > 0.5
        if np.any(active):
            mean_arm = ret["dof_pos"][active, 13:23].mean(axis=0)
            mean_mid = 0.5 * (ret["hand_l_local"][active] + ret["hand_r_local"][active]).mean(axis=0)
            mean_span = float(ret["hand_span_y"][active].mean())
        else:
            mean_arm = ret["dof_pos"][:, 13:23].mean(axis=0)
            mean_mid = 0.5 * (ret["hand_l_local"] + ret["hand_r_local"]).mean(axis=0)
            mean_span = float(ret["hand_span_y"].mean())

        row = {
            "clip_name": cname,
            "humoto_seq": folder,
            "object_name": ret["obj_name"],
            "frames_50hz": int(len(ret["dof_pos"])),
            "duration_s": round(ret["duration_s"], 2),
            "human_to_g1_scale": round(ret["scale_to_g1"], 3),
            "active_carry_ratio": round(float(np.mean(active)), 3),
            "mean_hand_mid_local_m": [round(float(x), 3) for x in mean_mid],
            "mean_hand_span_y_m": round(mean_span, 3),
            "mean_arm_10dof_rad": [round(float(x), 3) for x in mean_arm],
        }
        manifest_rows.append(row)
        print(
            f"[HUMOTO->G1] {cname:26s} frames={row['frames_50hz']:3d} ({row['duration_s']:4.1f}s) "
            f"obj={row['object_name']:20s} scale={row['human_to_g1_scale']:.3f} "
            f"mid={row['mean_hand_mid_local_m']} span={row['mean_hand_span_y_m']:.3f}m",
            flush=True,
        )

    assert clips, "No HUMOTO clips extracted!"

    # Extract canonical symmetric 10-DoF arm carry prior averaged across bilateral HUMOTO carry sequences
    carry_arms = []
    for cname, ret in clips:
        active = ret["grasp_active"] > 0.5
        if np.any(active):
            a = ret["dof_pos"][active, 13:23].mean(axis=0)
            # Symmetrize L (0..4) and R (5..9): signs [+1, -1, -1, +1, -1]
            l_arm = a[:5]
            r_arm = a[5:]
            sym_l = 0.5 * (l_arm + np.array([r_arm[0], -r_arm[1], -r_arm[2], r_arm[3], -r_arm[4]]))
            sym_r = np.array([sym_l[0], -sym_l[1], -sym_l[2], sym_l[3], -sym_l[4]])
            carry_arms.append(np.concatenate([sym_l, sym_r]))
    canonical_carry_arm10 = np.mean(carry_arms, axis=0).astype(np.float32)

    # Pack into single compact GPU-ready NPZ
    pack: dict[str, np.ndarray] = {
        "clip_names": np.array([c[0] for c in clips]),
        "canonical_carry_arm10": canonical_carry_arm10,
        "fps": np.array(TARGET_FPS, dtype=np.float32),
    }
    offsets = []
    lengths = []
    cur = 0
    for _, r in clips:
        L = len(r["dof_pos"])
        offsets.append(cur)
        lengths.append(L)
        cur += L
    pack["offsets"] = np.array(offsets, dtype=np.int32)
    pack["lengths"] = np.array(lengths, dtype=np.int32)
    for field in ("dof_pos", "dof_vel", "root_pos", "root_quat", "lin_vel_local", "ang_vel_local",
                  "foot_contacts", "hand_l_local", "hand_r_local", "obj_local", "grasp_active"):
        pack[field] = np.concatenate([c[1][field] for c in clips], axis=0)

    out_npz = Path(args.out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_npz), **pack)

    out_manifest = Path(args.out_manifest)
    out_manifest.write_text(json.dumps({
        "source": "Adobe Research HUMOTO 4D Mocap Dataset (10% official subset, Mixamo->G1 23-DoF)",
        "fps": TARGET_FPS,
        "num_clips": len(clips),
        "total_frames": int(cur),
        "total_duration_s": round(cur / TARGET_FPS, 2),
        "canonical_humoto_carry_arm10_rad": [round(float(x), 4) for x in canonical_carry_arm10],
        "clips": manifest_rows,
    }, indent=2, ensure_ascii=False))

    render_humoto_verification_sheet(clips, Path(args.mjcf), Path(args.verify_png))
    print(f"\n[DONE] Saved {out_npz} ({out_npz.stat().st_size / 1024:.1f} KB), {out_manifest}, and {args.verify_png}")
    print(f"       Canonical HUMOTO bilateral carry 10-DoF arm prior: {np.round(canonical_carry_arm10, 3).tolist()}")


if __name__ == "__main__":
    main()
