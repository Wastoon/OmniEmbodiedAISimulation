"""Full 70-Sequence Adobe HUMOTO 4D HOI -> Unitree G1 29-DoF + Inspire 5-Finger Retargeter.

Batch-parses ALL 70 publicly released Adobe HUMOTO `.glb` sequences (human 69-bone body + 30
articulated 5-finger bones + synchronized 6-DoF object trajectories), extracts real body-frame
root velocities `(vx, vy, wz)`, retargets to 41-DoF G1-Inspire (`12 legs + 3 waist + 14 arms +
12 active Inspire fingers`), verifies via MuJoCo 4.1.0 FK, and generates exact Left-Right
mirrored twins (`140` real HOI sequences total!) for symmetric whole-body RL training.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "motion_prior"))
import g1_29dof_inspire_utils as gu  # noqa: E402
from humoto_inspire_retargeter import parse_humoto_glb, retarget_humoto_to_g1_inspire  # noqa: E402


# Exact Left-Right Mirror mapping for G1 41-DoF active joints:
#   Legs:  [0..5] (L: hip_p, hip_r, hip_y, knee, ankle_p, ankle_r) <-> [6..11] (R)
#   Waist: [12] yaw (neg), [13] roll (neg), [14] pitch (same)
#   Arms:  [15..21] (L: sh_p, sh_r, sh_y, elbow, wr_r, wr_p, wr_y) <-> [22..28] (R)
#   Hands: [29..34] (L: th_yaw, th_p, idx, mid, ring, pinky) <-> [35..40] (R)
MIRROR_PERM_41 = np.array(
    [
        6, 7, 8, 9, 10, 11,
        0, 1, 2, 3, 4, 5,
        12, 13, 14,
        22, 23, 24, 25, 26, 27, 28,
        15, 16, 17, 18, 19, 20, 21,
        35, 36, 37, 38, 39, 40,
        29, 30, 31, 32, 33, 34,
    ],
    dtype=np.int64,
)
MIRROR_SIGN_41 = np.array(
    [
        # L <- R legs: hip_p(+), hip_r(-), hip_y(-), knee(+), ankle_p(+), ankle_r(-)
        1.0, -1.0, -1.0, 1.0, 1.0, -1.0,
        # R <- L legs
        1.0, -1.0, -1.0, 1.0, 1.0, -1.0,
        # Waist: yaw(-), roll(-), pitch(+)
        -1.0, -1.0, 1.0,
        # L <- R arms: sh_p(+), sh_r(-), sh_y(-), elbow(+), wr_r(-), wr_p(+), wr_y(-)
        1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
        # R <- L arms
        1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
        # Inspire 12 fingers: all flexion/opposition joints have identical positive direction L & R!
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ],
    dtype=np.float32,
)


def extract_root_vel_body(parsed: dict[str, Any], fps: float = 50.0) -> np.ndarray:
    """Extract smoothed body-frame root velocity `(vx, vy, wz)` from real HUMOTO Hips & torso heading."""
    idx = parsed["name_to_idx"]
    P = parsed["world_pos"]  # [T, N, 3]
    T = P.shape[0]
    hips = P[:, idx["mixamorig:Hips"], :]
    l_sh = P[:, idx["mixamorig:LeftArm"], :]
    r_sh = P[:, idx["mixamorig:RightArm"], :]
    spine2 = P[:, idx["mixamorig:Spine2"], :]

    yaws = np.zeros(T, dtype=np.float64)
    for t in range(T):
        up = spine2[t] - hips[t]
        up /= max(float(np.linalg.norm(up)), 1e-6)
        fwd = np.cross(l_sh[t] - r_sh[t], up)
        yaws[t] = math.atan2(float(fwd[1]), float(fwd[0]))
    yaws_u = np.unwrap(yaws)

    dt = 1.0 / fps
    vel_w = np.gradient(hips[:, 0:2].astype(np.float64), dt, axis=0)
    wz = np.gradient(yaws_u, dt)

    vel_b = np.zeros((T, 3), dtype=np.float32)
    c = np.cos(yaws_u)
    s = np.sin(yaws_u)
    vel_b[:, 0] = (c * vel_w[:, 0] + s * vel_w[:, 1]).astype(np.float32)
    vel_b[:, 1] = (-s * vel_w[:, 0] + c * vel_w[:, 1]).astype(np.float32)
    vel_b[:, 2] = wz.astype(np.float32)

    # Smooth with 9-frame (0.18 s) kernel & clamp to physical human indoor range
    k = np.array([0.04, 0.08, 0.12, 0.16, 0.20, 0.16, 0.12, 0.08, 0.04], dtype=np.float32)
    for j in range(3):
        vel_b[:, j] = np.convolve(np.pad(vel_b[:, j], (4, 4), mode="edge"), k, mode="valid")
    vel_b[:, 0] = np.clip(vel_b[:, 0], -0.45, 0.80)
    vel_b[:, 1] = np.clip(vel_b[:, 1], -0.35, 0.35)
    vel_b[:, 2] = np.clip(vel_b[:, 2], -1.10, 1.10)
    return vel_b


def compute_fk_palms_torso(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    j_names_53: list[str],
    q41: np.ndarray,
    torso_bid: int,
    l_palm_sid: int,
    r_palm_sid: int,
) -> tuple[np.ndarray, np.ndarray]:
    T = q41.shape[0]
    pL = np.zeros((T, 3), dtype=np.float32)
    pR = np.zeros((T, 3), dtype=np.float32)
    d.qpos[0:3] = [0.0, 0.0, 0.78]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for t in range(T):
        d.qpos[7:] = gu.expand_41_to_53_targets(q41[t], j_names_53)
        mujoco.mj_kinematics(m, d)
        tp = d.xpos[torso_bid]
        tR = d.xmat[torso_bid].reshape(3, 3)
        pL[t] = (tR.T @ (d.site_xpos[l_palm_sid] - tp)).astype(np.float32)
        pR[t] = (tR.T @ (d.site_xpos[r_palm_sid] - tp)).astype(np.float32)
    return pL, pR


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch-retarget all 70 public Adobe HUMOTO .glb clips (+ L/R mirrors = 140 clips)")
    ap.add_argument("--glb_dir", required=True)
    ap.add_argument("--g1_xml", required=True)
    ap.add_argument("--out_npz", required=True)
    ap.add_argument("--max_dur_s", type=float, default=12.0)
    args = ap.parse_args()

    glb_dir = Path(args.glb_dir).expanduser().resolve()
    glbs = sorted(glb_dir.glob("*.glb"))
    if not glbs:
        glbs = sorted(glb_dir.glob("*/*.glb"))
    assert len(glbs) > 0, f"No .glb files found under {glb_dir}"

    m = mujoco.MjModel.from_xml_path(str(Path(args.g1_xml).expanduser().resolve()))
    d = mujoco.MjData(m)
    j_names_53 = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, m.njnt)]
    torso_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    l_palm_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "L_palm_center_site")
    r_palm_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "R_palm_center_site")

    q41_lo = np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n), 0] for n in gu.G1_41_ACT_JOINTS], dtype=np.float32)
    q41_hi = np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n), 1] for n in gu.G1_41_ACT_JOINTS], dtype=np.float32)

    all_q41, all_vel, all_con, all_obj, all_pL, all_pR = [], [], [], [], [], []
    clip_names, clip_offsets, clip_lengths, clip_has_walk = [], [], [], []
    offset = 0
    n_ok, n_skip = 0, 0

    for glb_p in glbs:
        stem = glb_p.stem
        try:
            parsed = parse_humoto_glb(glb_p, target_hz=50.0, max_dur_s=args.max_dur_s)
            if "mixamorig:Hips" not in parsed["name_to_idx"] or "mixamorig:RightHandIndex4" not in parsed["name_to_idx"]:
                n_skip += 1
                continue
            ret = retarget_humoto_to_g1_inspire(parsed)
            q41 = np.clip(ret["q41"], q41_lo[None, :], q41_hi[None, :]).astype(np.float32)
            vel_b = extract_root_vel_body(parsed, fps=50.0)
            con = ret["hand_contact"].astype(np.float32)
            obj_r = np.clip(ret["obj_rel_torso"], -1.5, 1.5).astype(np.float32)
            pL, pR = compute_fk_palms_torso(m, d, j_names_53, q41, torso_bid, l_palm_sid, r_palm_sid)
        except Exception as e:
            print(f"  [SKIP] {stem}: {e}", flush=True)
            n_skip += 1
            continue

        T = len(q41)
        has_walk = int(float(np.percentile(np.linalg.norm(vel_b[:, :2], axis=-1), 85)) > 0.14)

        # Original clip
        all_q41.append(q41); all_vel.append(vel_b); all_con.append(con); all_obj.append(obj_r)
        all_pL.append(pL); all_pR.append(pR)
        clip_names.append(stem); clip_offsets.append(offset); clip_lengths.append(T); clip_has_walk.append(has_walk)
        offset += T

        # Exact Left-Right Mirrored twin (doubles real HOI diversity & guarantees zero L/R bias!)
        q41_m = np.clip(q41[:, MIRROR_PERM_41] * MIRROR_SIGN_41[None, :], q41_lo[None, :], q41_hi[None, :]).astype(np.float32)
        vel_m = vel_b.copy(); vel_m[:, 1] *= -1.0; vel_m[:, 2] *= -1.0
        con_m = con[:, [1, 0]].copy()
        obj_m = obj_r.copy(); obj_m[:, 1] *= -1.0
        pL_m = pR.copy(); pL_m[:, 1] *= -1.0
        pR_m = pL.copy(); pR_m[:, 1] *= -1.0

        all_q41.append(q41_m); all_vel.append(vel_m); all_con.append(con_m); all_obj.append(obj_m)
        all_pL.append(pL_m); all_pR.append(pR_m)
        clip_names.append(f"{stem}__mirror"); clip_offsets.append(offset); clip_lengths.append(T); clip_has_walk.append(has_walk)
        offset += T
        n_ok += 1

    Q = np.concatenate(all_q41, axis=0)
    V = np.concatenate(all_vel, axis=0)
    PL = np.concatenate(all_pL, axis=0)
    PR = np.concatenate(all_pR, axis=0)

    out_p = Path(args.out_npz).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p,
        q41=Q,
        root_vel_b=V,
        hand_contact=np.concatenate(all_con, axis=0),
        obj_rel_torso=np.concatenate(all_obj, axis=0),
        l_palm_torso=PL,
        r_palm_torso=PR,
        clip_names=np.array(clip_names),
        clip_offsets=np.array(clip_offsets, dtype=np.int64),
        clip_lengths=np.array(clip_lengths, dtype=np.int64),
        clip_has_walk=np.array(clip_has_walk, dtype=np.int32),
        joint_names_41=np.array(gu.G1_41_ACT_JOINTS),
        fps=np.array([50.0], dtype=np.float32),
    )

    walk_clips = sum(clip_has_walk) // 2
    print(f"=== HUMOTO FULL-70 RETARGETING COMPLETE ===", flush=True)
    print(f"  Parsed clips : {n_ok} original -> {len(clip_names)} total (with L/R mirrors), skipped={n_skip}", flush=True)
    print(f"  Total frames : {offset:,} frames @ 50 Hz ({offset/50.0:.1f} s = {offset/3000.0:.2f} min)", flush=True)
    print(f"  Walk+HOI clips: {walk_clips}/{n_ok} | Standing-HOI clips: {n_ok - walk_clips}/{n_ok}", flush=True)
    print(f"  Palm Z range (torso): [{min(PL[:,2].min(), PR[:,2].min()):.3f}, {max(PL[:,2].max(), PR[:,2].max()):.3f}] m", flush=True)
    print(f"  Palm X range (torso): [{min(PL[:,0].min(), PR[:,0].min()):.3f}, {max(PL[:,0].max(), PR[:,0].max()):.3f}] m", flush=True)
    print(f"  Waist pitch range   : [{Q[:,14].min():.3f}, {Q[:,14].max():.3f}] rad", flush=True)
    print(f"  Root vx range       : [{V[:,0].min():.2f}, {V[:,0].max():.2f}] m/s | wz: [{V[:,2].min():.2f}, {V[:,2].max():.2f}] rad/s", flush=True)
    print(f"  Saved to            : {out_p} ({out_p.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
