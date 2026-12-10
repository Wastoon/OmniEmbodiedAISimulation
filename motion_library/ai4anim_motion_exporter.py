#!/usr/bin/env python3
"""
AI4AnimationPy -> Unified Unitree G1 23-DoF Full-Body Motion Exporter (Walk / BigSteps / Run / Idle).

Extracts full 23-DoF (legs + waist + swinging arms) 50 Hz clips from both:
  1) Meta FAIR's pretrained neural locomotion generator (Demos/Authoring/Models/Network.pt)
     across styles ('Neutral', 'BigSteps')
  2) Real Geno mocap clips bundled inside ai4animationpy (e.g. run1_subject2.npz for athletic running!)
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from g1_motion_schema import (
    G1_23DOF_Q_MAX,
    G1_23DOF_Q_MIN,
    normalize_heading_and_build_clip,
    resample_clip_to_50hz,
    retarget_human_pose_to_g1_23dof,
    save_clip,
)

G1_GENO_SCALE = 0.755 / 0.844


def _geno_pts_dict(local_pos_mj: np.ndarray, idx: dict[str, int]) -> dict[str, np.ndarray]:
    return {
        "l_hip": local_pos_mj[idx["LeftUpLeg"]],
        "l_knee": local_pos_mj[idx["LeftLeg"]],
        "l_ankle": local_pos_mj[idx["LeftFoot"]],
        "l_toe": local_pos_mj[idx["LeftToeBase"]],
        "r_hip": local_pos_mj[idx["RightUpLeg"]],
        "r_knee": local_pos_mj[idx["RightLeg"]],
        "r_ankle": local_pos_mj[idx["RightFoot"]],
        "r_toe": local_pos_mj[idx["RightToeBase"]],
        "l_shoulder": local_pos_mj[idx["LeftArm"]],
        "l_elbow": local_pos_mj[idx["LeftForeArm"]],
        "l_wrist": local_pos_mj[idx["LeftHand"]],
        "r_shoulder": local_pos_mj[idx["RightArm"]],
        "r_elbow": local_pos_mj[idx["RightForeArm"]],
        "r_wrist": local_pos_mj[idx["RightHand"]],
    }


def _patch_torch_cpu():
    orig = torch.load
    def _safe(*a, **kw):
        if not torch.cuda.is_available() and "map_location" not in kw:
            kw["map_location"] = torch.device("cpu")
        return orig(*a, **kw)
    torch.load = _safe


def export_ai4anim_network_clips(
    ai4anim_repo: str | Path,
    mjcf_path: str | Path,
    out_dir: str | Path,
) -> list[dict[str, Any]]:
    """Export Idle, Neutral Walk (0.75 m/s), and BigSteps Walk (0.95 m/s) from ai4animationpy Network.pt."""
    _patch_torch_cpu()
    repo = str(Path(ai4anim_repo).resolve())
    auth_dir = os.path.join(repo, "Demos", "Authoring")
    orig_cwd = os.getcwd()
    if repo not in sys.path:
        sys.path.insert(0, repo)
    if auth_dir not in sys.path:
        sys.path.insert(0, auth_dir)
    os.chdir(auth_dir)

    from ai4animation import AI4Animation, Rotation as A4Rot, Time, Transform, Vector3
    from MotionController import MotionController

    class _D:
        def Start(self): pass
        def Update(self): pass

    _app = AI4Animation(_D(), mode=AI4Animation.Mode.MANUAL)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clips: list[dict[str, Any]] = []

    # 1) Calm standing idle clip (3.0 s)
    T_idle = 150
    q_idle = np.zeros((T_idle, 23), dtype=np.float32)
    q_idle[:, [0, 6]] = -0.12
    q_idle[:, [3, 9]] = +0.24
    q_idle[:, [4, 10]] = -0.12
    q_idle[:, 13] = +0.15; q_idle[:, 14] = +0.18; q_idle[:, 16] = +1.15
    q_idle[:, 18] = +0.15; q_idle[:, 19] = -0.18; q_idle[:, 21] = +1.15
    rp_idle = np.tile(np.array([[0.0, 0.0, 0.755]], dtype=np.float32), (T_idle, 1))
    rq_idle = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (T_idle, 1))
    c_idle = normalize_heading_and_build_clip(
        q_idle, rp_idle, rq_idle, mjcf_path, "ai4anim_idle",
        "facebookresearch/ai4animationpy", "A person stands calmly in place.", is_cyclic=True
    )
    save_clip(c_idle, out_dir / "ai4anim_idle.npz")
    clips.append(c_idle)
    print(f"  [OK] ai4anim_idle | T={T_idle}", flush=True)

    # 2) Neural-generated Neutral Walk (0.75 m/s) & BigSteps (0.95 m/s)
    specs = [
        ("ai4anim_walk", "Neutral", 0.85, 6.5, "A person walks forward smoothly in neutral style."),
        ("ai4anim_bigsteps", "BigSteps", 1.15, 6.5, "A person walks forward with energetic big steps."),
    ]
    fps = 50
    dt = 1.0 / fps
    for cname, style, v_human, dur, prompt in specs:
        Time.TotalTime = 0.0
        Time.DeltaTime = dt
        mc = MotionController()
        names = list(mc.Actor.Skeleton.Hierarchy.BoneNames)
        idx = {n: i for i, n in enumerate(names)}
        guidance = mc.GuidanceTemplates[style].Positions.copy()

        # Calibrate standing hip_roll and foot_pitch bias
        p0_a = Transform.GetPosition(mc.Actor.Skeleton.GetTransforms())
        p0_m = np.stack([p0_a[:, 2], p0_a[:, 0], p0_a[:, 1]], axis=-1)
        hr_b, fp_b = [], []
        for hk, kk, fk, tk in [("LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase"),
                               ("RightUpLeg", "RightLeg", "RightFoot", "RightToeBase")]:
            vt = p0_m[idx[kk]] - p0_m[idx[hk]]; vt /= max(np.linalg.norm(vt), 1e-6)
            qhp = math.atan2(-vt[0], -vt[2])
            cp, sp = math.cos(-qhp), math.sin(-qhp)
            hr_b.append(math.atan2(vt[1], -(-sp * vt[0] + cp * vt[2])))
            vf = p0_m[idx[tk]] - p0_m[idx[fk]]; vf /= max(np.linalg.norm(vf), 1e-6)
            fp_b.append(math.atan2(-vf[2], max(vf[0], 1e-4)))

        start_pos = Vector3.Create(0.0, 0.0, 0.0)
        mc.Actor.Skeleton.SetRoot(Transform.TR(start_pos, A4Rot.Identity()))
        mc.Actor.Entity.SetPosition(start_pos)
        for series in (mc.SimulationObject, mc.RootControl):
            for i in range(series.SampleCount):
                ti = float(series.Timestamps[i])
                series.SetPosition(Vector3.Create(0.0, 0.0, v_human * ti), i)
                series.SetDirection(Vector3.Create(0.0, 0.0, 1.0), i)
                series.SetVelocity(Vector3.Create(0.0, 0.0, v_human), i)

        n_steps = int(round(dur * fps))
        q_seq = np.zeros((n_steps, 23), dtype=np.float32)
        rp_seq = np.zeros((n_steps, 3), dtype=np.float32)
        rq_seq = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n_steps, 1))

        for k in range(n_steps):
            Time.TotalTime = (k + 1) * dt
            Time.DeltaTime = dt
            goal = Transform.TR(Vector3.Create(0.0, 0.0, v_human * (Time.TotalTime + 0.5)), A4Rot.Identity())
            mc.Update(goal, control_strength=2.0, guidance_pose=guidance, dt=dt, prediction_frequency=10)
            root_tf = mc.Actor.Skeleton.Root
            loc_a = Transform.GetPosition(Transform.TransformationTo(mc.Actor.Skeleton.GetTransforms(), root_tf))
            loc_m = np.stack([loc_a[:, 2], loc_a[:, 0], loc_a[:, 1]], axis=-1)
            q_seq[k] = retarget_human_pose_to_g1_23dof(_geno_pts_dict(loc_m, idx), (hr_b[0], hr_b[1]), (fp_b[0], fp_b[1]))
            rpos_a = Transform.GetPosition(root_tf)
            rp_seq[k] = [float(rpos_a[2]) * G1_GENO_SCALE, float(rpos_a[0]) * G1_GENO_SCALE, float(loc_m[idx["Hips"], 2]) * G1_GENO_SCALE]

        # Keep steady-state slice t in [2.0s, dur]
        s0 = int(2.0 * fps)
        q_s = q_seq[s0:]
        # Zero-center hip_roll & ankle_roll to prevent knock-knees
        for jr in (1, 5, 7, 11):
            q_s[:, jr] -= float(np.mean(q_s[:, jr]))
        c = normalize_heading_and_build_clip(
            q_s, rp_seq[s0:], rq_seq[s0:], mjcf_path, cname,
            f"facebookresearch/ai4animationpy ({style})", prompt, is_cyclic=False, fps=50.0
        )
        save_clip(c, out_dir / f"{cname}.npz")
        clips.append(c)
        print(
            f"  [OK] {cname} | T={len(q_s)} ({len(q_s)/50:.1f}s) | "
            f"vx={np.mean(c['root_lin_vel_local'][:,0]):.2f} m/s | foot_z_max={c['fk_foot_z_max_cm']:.1f}cm",
            flush=True,
        )

    os.chdir(orig_cwd)
    return clips


def export_ai4anim_run_mocap(
    run_npz: str | Path,
    mjcf_path: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Extract a clean straight athletic running clip from ai4animationpy's real Geno run1_subject2.npz."""
    d = np.load(str(run_npz), allow_pickle=True)
    fps_src = float(d["framerate"])
    pos = d["positions"].astype(np.float64)  # (N, 23, 3) in (Left=X, Up=Y, Fwd=Z)
    names = [str(x) for x in d["bone_names"]]
    idx = {n: i for i, n in enumerate(names)}

    # Find the cleanest 4.0s straight steady-speed running window (speed ~1.6-2.4 m/s, low curvature)
    hips = pos[:, idx["Hips"], :]  # (N, 3)
    vel_xz = np.gradient(hips[:, [0, 2]], 1.0 / fps_src, axis=0)
    spd = np.linalg.norm(vel_xz, axis=-1)
    win = int(round(4.0 * fps_src))
    best_s, best_score = 0, -1e9
    # Compute actual body forward facing direction from pelvis/hips lateral vector (L_hip - R_hip) x Up
    l_hip_mj = np.stack([pos[:, idx["LeftUpLeg"], 2], pos[:, idx["LeftUpLeg"], 0], pos[:, idx["LeftUpLeg"], 1]], axis=-1)
    r_hip_mj = np.stack([pos[:, idx["RightUpLeg"], 2], pos[:, idx["RightUpLeg"], 0], pos[:, idx["RightUpLeg"], 1]], axis=-1)
    lat_xy = l_hip_mj[:, :2] - r_hip_mj[:, :2]  # points +Y (left)
    # Forward (+X) is 90 deg clockwise from +Y: (lat_y, -lat_x)
    fwd_xy = np.stack([lat_xy[:, 1], -lat_xy[:, 0]], axis=-1)
    fwd_xy /= np.maximum(np.linalg.norm(fwd_xy, axis=-1, keepdims=True), 1e-6)
    vel_mj_all = np.stack([vel_xz[:, 1], vel_xz[:, 0]], axis=-1)
    fwd_speed_all = np.sum(vel_mj_all * fwd_xy, axis=-1)

    for s in range(0, len(hips) - win - 1, int(fps_src)):
        seg_spd = spd[s : s + win]
        seg_fspd = fwd_speed_all[s : s + win]
        mean_v = float(np.mean(seg_spd))
        if mean_v < 1.35 or mean_v > 2.35:
            continue
        # Must be strictly FORWARD running (no backward/sideways/jumping turns!)
        if float(np.min(seg_fspd)) < 0.85:
            continue
        lf_y = pos[s : s + win, idx["LeftFoot"], 1]
        rf_y = pos[s : s + win, idx["RightFoot"], 1]
        if float(np.max(np.minimum(lf_y, rf_y))) > 0.18:
            continue
        # Measure straightness via net displacement / path length
        disp = np.linalg.norm(hips[s + win - 1, [0, 2]] - hips[s, [0, 2]])
        path = float(np.sum(seg_spd) / fps_src)
        straight = disp / max(path, 1e-4)
        score = straight * 5.0 - abs(mean_v - 1.75) - float(np.std(seg_fspd))
        if score > best_score:
            best_score = score
            best_s = s

    seg_pos = pos[best_s : best_s + win]  # (W, 23, 3)
    W = len(seg_pos)
    q_raw = np.zeros((W, 23), dtype=np.float32)
    rp_raw = np.zeros((W, 3), dtype=np.float32)
    rq_raw = np.zeros((W, 4), dtype=np.float32)

    # Compute running heading yaw directly from pelvis anatomical facing direction (never backward!)
    h_seg = seg_pos[:, idx["Hips"], :]
    h_mj = np.stack([h_seg[:, 2], h_seg[:, 0], h_seg[:, 1]], axis=-1) * G1_GENO_SCALE
    yaws = np.arctan2(fwd_xy[best_s : best_s + win, 1], fwd_xy[best_s : best_s + win, 0])
    from scipy.ndimage import gaussian_filter1d
    yaws = np.unwrap(yaws)
    yaws_smooth = gaussian_filter1d(yaws, sigma=6.0, mode="nearest")

    for k in range(W):
        # Transform all 23 bones into pelvis-yaw-aligned MuJoCo local frame
        p_a = seg_pos[k] - seg_pos[k, idx["Hips"]]
        p_m = np.stack([p_a[:, 2], p_a[:, 0], p_a[:, 1]], axis=-1)
        cy, sy = math.cos(-yaws_smooth[k]), math.sin(-yaws_smooth[k])
        p_loc = np.empty_like(p_m)
        p_loc[:, 0] = cy * p_m[:, 0] - sy * p_m[:, 1]
        p_loc[:, 1] = sy * p_m[:, 0] + cy * p_m[:, 1]
        p_loc[:, 2] = p_m[:, 2]
        q_raw[k] = retarget_human_pose_to_g1_23dof(_geno_pts_dict(p_loc, idx))
        rp_raw[k] = h_mj[k]
        # Scale horizontal run speed gently to G1 physical sweet spot (~1.25 m/s)
        rq_raw[k] = [math.cos(0.5 * yaws_smooth[k]), 0.0, 0.0, math.sin(0.5 * yaws_smooth[k])]

    # Scale horizontal displacement slightly to match G1 leg length + dynamic run range (~1.25 m/s)
    rp_raw[:, 0:2] = rp_raw[0, 0:2] + 0.78 * (rp_raw[:, 0:2] - rp_raw[0, 0:2])
    for jr in (1, 5, 7, 11):
        q_raw[:, jr] -= float(np.mean(q_raw[:, jr]))

    q50, rp50, rq50 = resample_clip_to_50hz(q_raw, rp_raw, rq_raw, src_fps=fps_src, dst_fps=50.0, smooth_sigma=1.0)
    clip = normalize_heading_and_build_clip(
        q50, rp50, rq50, mjcf_path, "ai4anim_run",
        "facebookresearch/ai4animationpy (run1_subject2.npz mocap)",
        "A person jogs and runs forward athletically.",
        is_cyclic=False, fps=50.0,
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_clip(clip, out_dir / "ai4anim_run.npz")
    print(
        f"  [OK] ai4anim_run (from run1_subject2.npz @ {fps_src:.0f}Hz) | T={len(q50)} ({len(q50)/50:.1f}s) | "
        f"vx={np.mean(clip['root_lin_vel_local'][:,0]):.2f} m/s | foot_z_max={clip['fk_foot_z_max_cm']:.1f}cm",
        flush=True,
    )
    return clip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ai4anim-repo", required=True)
    parser.add_argument("--mjcf", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    export_ai4anim_network_clips(args.ai4anim_repo, args.mjcf, args.out_dir)
    run_npz = Path(args.ai4anim_repo) / "Demos/_ASSETS_/Geno/Motions/run1_subject2.npz"
    if run_npz.exists():
        export_ai4anim_run_mocap(run_npz, args.mjcf, args.out_dir)


if __name__ == "__main__":
    main()
