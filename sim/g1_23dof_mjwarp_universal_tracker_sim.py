#!/usr/bin/env python3
"""Mac MuJoCo 4.1.0 Sim2Sim Verification, Multi-Skill Chaining Showcase & Interactive Viewer
for Week 7: Single Universal Unitree G1 23-DoF Whole-Body Motion Tracker.

Supports:
  1. Offline Multi-Skill Chaining Showcase + Cross-Engine Per-Clip Benchmark:
       python sim/g1_23dof_mjwarp_universal_tracker_sim.py \
         --onnx checkpoints/g1_23dof_universal_tracker_mjwarp.onnx \
         --motion_lib motion_library/g1_universal_motion_lib.npz \
         --mjcf assets_robots/g1_description/g1_23dof.xml \
         --out_dir assets
  2. Real-Time Interactive MuJoCo 4.1 Viewer (macOS requires `mjpython`):
       mjpython sim/g1_23dof_mjwarp_universal_tracker_sim.py \
         --onnx checkpoints/g1_23dof_universal_tracker_mjwarp.onnx \
         --motion_lib motion_library/g1_universal_motion_lib.npz \
         --mjcf assets_robots/g1_description/g1_23dof.xml \
         --viewer
     Controls inside --viewer:
       1..9, 0, -, = : Seamlessly switch to any skill (0.35 s cosine blend)
       C             : Toggle auto-chaining multi-source demo
       P / O / K / I : Apply ±45 N lateral/fore-aft torso push (0.20 s)
       R             : Reset robot cleanly
       Ctrl + Drag   : MuJoCo native interactive mouse force/torque perturbation
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "train") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "train"))

from g1_23dof_utils import (
    G1_23DOF_EFFORT_LIMITS,
    G1_23DOF_JOINT_NAMES,
    G1_23DOF_KDS,
    G1_23DOF_KPS,
    prepare_g1_23dof_clean_xml,
)

ACTION_EMA_ALPHA_W7 = 0.70
G1_UNIVERSAL_ACTION_SCALE = np.array([0.25] * 13 + [0.35] * 10, dtype=np.float32)
G1_UNIVERSAL_DEFAULT_ANGLES = np.array([
    -0.10, 0.0, 0.0, 0.25, -0.15, 0.0,
    -0.10, 0.0, 0.0, 0.25, -0.15, 0.0,
    0.0,
    0.15, 0.20, 0.0, 0.90, 0.0,
    0.15, -0.20, 0.0, 0.90, 0.0,
], dtype=np.float32)


def quat_rotate_inv_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q_w = q[0]
    q_vec = q[1:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = np.cross(q_vec, v) * q_w * 2.0
    c = q_vec * np.dot(q_vec, v) * 2.0
    return a - b + c


def build_g1_universal_mjcf_model(mjcf_path: str | Path) -> tuple[mujoco.MjModel, mujoco.MjData]:
    clean_xml = prepare_g1_23dof_clean_xml(mjcf_path)
    spec = mujoco.MjSpec.from_file(str(clean_xml))
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720

    # Studio lighting & bright checkered floor for crisp showcase rendering (visual-only, zero physics impact)
    tex = spec.add_texture()
    tex.name = "grid_tex"
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.rgb1 = [0.28, 0.36, 0.48]
    tex.rgb2 = [0.40, 0.49, 0.62]
    tex.width = 512
    tex.height = 512
    mat = spec.add_material()
    mat.name = "grid_mat"
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid_tex"
    mat.texrepeat = [40.0, 40.0]
    mat.reflectance = 0.12

    light = spec.worldbody.add_light()
    light.name = "studio_key"
    light.pos = [2.5, -2.5, 4.5]
    light.dir = [-0.4, 0.4, -1.0]
    light.diffuse = [0.95, 0.95, 0.95]
    light.specular = [0.35, 0.35, 0.35]

    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [60.0, 60.0, 0.1]
    floor.contype = 1
    floor.conaffinity = 2
    floor.friction = [1.0, 0.005, 0.0001]
    floor.material = "grid_mat"

    kp_map = dict(zip(G1_23DOF_JOINT_NAMES, G1_23DOF_KPS))
    kd_map = dict(zip(G1_23DOF_JOINT_NAMES, G1_23DOF_KDS))
    eff_map = dict(zip(G1_23DOF_JOINT_NAMES, G1_23DOF_EFFORT_LIMITS))
    for act in spec.actuators:
        jname = act.target
        if jname in kp_map:
            kp, kd, eff = float(kp_map[jname]), float(kd_map[jname]), float(eff_map[jname])
            act.dyntype = mujoco.mjtDyn.mjDYN_NONE
            act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0] = kp
            act.biasprm[0] = 0.0
            act.biasprm[1] = -kp
            act.biasprm[2] = -kd
            act.forcelimited = True
            act.forcerange = [-eff, eff]

    model = spec.compile()
    model.dof_damping[:6] = 0.0
    model.dof_armature[:6] = 0.0
    model.dof_frictionloss[:6] = 0.0

    data = mujoco.MjData(model)
    data.qpos[0:3] = [0.0, 0.0, 0.79]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:30] = G1_UNIVERSAL_DEFAULT_ANGLES
    data.ctrl[:] = G1_UNIVERSAL_DEFAULT_ANGLES
    mujoco.mj_forward(model, data)
    return model, data


class MotionLibraryPlayer:
    """Manages seamless multi-skill playback with 0.35 s cosine blending across clips."""

    def __init__(self, lib_path: str | Path, blend_frames: int = 18) -> None:
        lib = np.load(str(lib_path), allow_pickle=True)
        self.q_ref = lib["q_ref"].astype(np.float32)
        self.dq_ref = lib["dq_ref"].astype(np.float32)
        self.root_pos = lib["root_pos"].astype(np.float32)
        self.root_quat = lib["root_quat"].astype(np.float32)
        self.lin_vel = lib["root_lin_vel_local"].astype(np.float32)
        self.ang_vel = lib["root_ang_vel_local"].astype(np.float32)
        self.contact = lib["contact_ref"].astype(np.float32)
        self.offsets = lib["clip_offsets"].astype(np.int64)
        self.lengths = lib["clip_lengths"].astype(np.int64)
        self.is_cyclic = lib["clip_is_cyclic"].astype(bool)
        self.names = [str(s) for s in lib["clip_names"]]
        self.sources = [str(s) for s in lib["clip_sources"]]
        self.prompts = [str(s) for s in lib["clip_prompts"]]
        self.base_indices = [i for i, n in enumerate(self.names) if not n.endswith("_mirror")]
        self.name_to_id = {n: i for i, n in enumerate(self.names)}

        self.proj_grav = np.array(
            [quat_rotate_inv_np(rq, np.array([0.0, 0.0, -1.0], dtype=np.float32)) for rq in self.root_quat],
            dtype=np.float32,
        )

        self.blend_frames = blend_frames
        self.clip_id = self.base_indices[0]
        self.frame_id = 0
        self.blend_rem = 0
        self._src_state: dict[str, np.ndarray | float] | None = None

    def _raw_sample(self, cid: int, fid: int) -> dict[str, np.ndarray | float]:
        L = int(self.lengths[cid])
        if self.is_cyclic[cid]:
            f = fid % L
        else:
            f = min(max(fid, 0), L - 1)
        g = int(self.offsets[cid]) + f
        return {
            "q": self.q_ref[g],
            "dq": self.dq_ref[g],
            "lv": self.lin_vel[g],
            "av": self.ang_vel[g],
            "pz": float(self.root_pos[g, 2]),
            "ct": self.contact[g],
            "pg": self.proj_grav[g],
            "rq": self.root_quat[g],
        }

    def set_clip(self, clip_name_or_id: str | int, smooth: bool = True) -> None:
        cid = self.name_to_id[clip_name_or_id] if isinstance(clip_name_or_id, str) else int(clip_name_or_id)
        if smooth:
            self._src_state = self.get_current()
            self.blend_rem = self.blend_frames
        else:
            self._src_state = None
            self.blend_rem = 0
        self.clip_id = cid
        self.frame_id = 0

    def get_current(self) -> dict[str, np.ndarray | float]:
        cur = self._raw_sample(self.clip_id, self.frame_id)
        if self.blend_rem > 0 and self._src_state is not None:
            alpha = 0.5 * (1.0 - math.cos(math.pi * (1.0 - self.blend_rem / max(1, self.blend_frames))))
            src = self._src_state
            pg = (1.0 - alpha) * src["pg"] + alpha * cur["pg"]
            pg = pg / max(float(np.linalg.norm(pg)), 1e-6)
            return {
                "q": ((1.0 - alpha) * src["q"] + alpha * cur["q"]).astype(np.float32),
                "dq": ((1.0 - alpha) * src["dq"] + alpha * cur["dq"]).astype(np.float32),
                "lv": ((1.0 - alpha) * src["lv"] + alpha * cur["lv"]).astype(np.float32),
                "av": ((1.0 - alpha) * src["av"] + alpha * cur["av"]).astype(np.float32),
                "pz": float((1.0 - alpha) * src["pz"] + alpha * cur["pz"]),
                "ct": cur["ct"],
                "pg": pg.astype(np.float32),
                "rq": cur["rq"],
            }
        return cur

    def get_future(self, offset_frames: int) -> dict[str, np.ndarray | float]:
        return self._raw_sample(self.clip_id, self.frame_id + offset_frames)

    def advance(self) -> bool:
        """Advance 1 frame (20 ms). Returns True if a non-cyclic clip reached its end."""
        self.frame_id += 1
        if self.blend_rem > 0:
            self.blend_rem -= 1
        L = int(self.lengths[self.clip_id])
        if self.frame_id >= L:
            if self.is_cyclic[self.clip_id]:
                self.frame_id = 0
                return False
            self.frame_id = L - 1
            return True
        return False


def build_obs_113(
    data: mujoco.MjData,
    player: MotionLibraryPlayer,
    filtered_actions: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray | float]]:
    base_quat = data.qpos[3:7].astype(np.float32)
    base_ang_vel = data.qvel[3:6].astype(np.float32)
    proj_grav = quat_rotate_inv_np(base_quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))
    dof_pos = data.qpos[7:30].astype(np.float32)
    dof_vel = data.qvel[6:29].astype(np.float32)

    ref = player.get_current()
    ref5 = player.get_future(5)
    ref10 = player.get_future(10)

    obs = np.concatenate([
        base_ang_vel * 0.25,                           # 0:3
        proj_grav,                                     # 3:6
        ref["lv"] * 2.0,                               # 6:9
        ref["av"] * 0.25,                              # 9:12
        np.array([(ref["pz"] - 0.78) * 3.0], dtype=np.float32),  # 12:13
        (dof_pos - ref["q"]) * 1.0,                    # 13:36
        dof_vel * 0.05,                                # 36:59
        filtered_actions.astype(np.float32),           # 59:82
        (ref5["q"] - dof_pos) * 1.0,                   # 82:105
        ref["ct"].astype(np.float32),                  # 105:107
        ref10["lv"][0:2] * 2.0,                        # 107:109
        ref10["av"][2:3] * 0.25,                       # 109:110
        ref["pg"].astype(np.float32),                  # 110:113
    ]).astype(np.float32)
    return obs, ref


def overlay_hud(
    frame_rgb: np.ndarray,
    t_s: float,
    clip_name: str,
    source: str,
    q23_rmse_deg: float,
    vx: float,
    ref_vx: float,
    push_label: str = "",
) -> np.ndarray:
    img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    draw.rectangle([12, 10, w - 12, 74], fill=(15, 23, 42, 185))
    try:
        f_title = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
        f_sub = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
    except Exception:
        f_title = ImageFont.load_default()
        f_sub = ImageFont.load_default()

    src_badge = "NVIDIA Kimodo-G1" if "Kimodo" in source else ("Meta AI4Anim" if "ai4anim" in source.lower() else "HybrIK Video")
    draw.text((22, 16), f"Week 7 Universal G1 23-DoF Tracker  |  Skill: {clip_name}  [{src_badge}]", fill=(248, 250, 252, 255), font=f_title)
    draw.text(
        (22, 44),
        f"t={t_s:5.2f}s   23-DoF RMSE={q23_rmse_deg:4.1f} deg   vx={vx:+.2f} / ref {ref_vx:+.2f} m/s",
        fill=(148, 226, 213, 255),
        font=f_sub,
    )
    if push_label:
        draw.rectangle([w - 220, 82, w - 12, 114], fill=(220, 38, 38, 215))
        draw.text((w - 208, 90), push_label, fill=(255, 255, 255, 255), font=f_sub)
    return np.asarray(img)


def run_per_clip_mac_benchmark(
    model: mujoco.MjModel,
    sess: ort.InferenceSession,
    player: MotionLibraryPlayer,
) -> list[dict]:
    """Deterministic zero-push Mac MuJoCo 4.1.0 benchmark across EVERY base clip."""
    data = mujoco.MjData(model)
    lf_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rf_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    in_name = sess.get_inputs()[0].name
    results = []

    for cid in player.base_indices:
        player.set_clip(cid, smooth=False)
        ref0 = player.get_current()
        data.qpos[:] = 0.0
        data.qpos[2] = float(np.clip(ref0["pz"] + 0.015, 0.52, 0.92))
        data.qpos[3:7] = ref0["rq"]
        data.qpos[7:30] = ref0["q"]
        data.qvel[:] = 0.0
        data.qvel[0:3] = ref0["lv"]
        data.qvel[3:6] = ref0["av"]
        data.xfrc_applied[:] = 0.0
        data.ctrl[:] = ref0["q"]
        mujoco.mj_forward(model, data)

        filt = np.zeros(23, dtype=np.float32)
        last_filt = np.zeros(23, dtype=np.float32)
        last_act = np.zeros(23, dtype=np.float32)
        last_last_act = np.zeros(23, dtype=np.float32)
        last_lf = data.xpos[lf_bid, :2].copy()
        last_rf = data.xpos[rf_bid, :2].copy()

        L = int(player.lengths[cid])
        survived = True
        q23_rmses, leg_rmses, arm_rmses, vel_errs, slips, jerks = [], [], [], [], [], []
        act_hist = []

        for step_i in range(L):
            obs, ref = build_obs_113(data, player, filt)
            act = np.clip(sess.run(None, {in_name: obs[None, :]})[0][0], -100.0, 100.0).astype(np.float32)
            filt = ACTION_EMA_ALPHA_W7 * act + (1.0 - ACTION_EMA_ALPHA_W7) * last_filt
            target = ref["q"] + last_filt * G1_UNIVERSAL_ACTION_SCALE
            data.ctrl[:] = target

            jerk = float(np.sqrt(np.mean((act - 2.0 * last_act + last_last_act) ** 2)))
            last_last_act = last_act.copy()
            last_act = act.copy()
            last_filt = filt.copy()
            act_hist.append(act.copy())

            for _ in range(4):
                mujoco.mj_step(model, data)
            player.frame_id = min(player.frame_id + 1, L - 1)

            pg = quat_rotate_inv_np(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
            if data.qpos[2] < 0.30 or pg[2] > -0.45:
                survived = False

            lf_vel = float(np.linalg.norm((data.xpos[lf_bid, :2] - last_lf) / 0.02))
            rf_vel = float(np.linalg.norm((data.xpos[rf_bid, :2] - last_rf) / 0.02))
            last_lf = data.xpos[lf_bid, :2].copy()
            last_rf = data.xpos[rf_bid, :2].copy()

            if step_i >= 10:
                dq_err = data.qpos[7:30] - ref["q"]
                q23_rmses.append(float(np.rad2deg(np.sqrt(np.mean(dq_err ** 2)))))
                leg_rmses.append(float(np.rad2deg(np.sqrt(np.mean(dq_err[:13] ** 2)))))
                arm_rmses.append(float(np.rad2deg(np.sqrt(np.mean(dq_err[13:] ** 2)))))
                lv = quat_rotate_inv_np(data.qpos[3:7], data.qvel[0:3])
                vel_errs.append(float(np.linalg.norm(lv[:2] - ref["lv"][:2])))
                st_l = 1.0 if data.xpos[lf_bid, 2] < 0.050 else 0.0
                st_r = 1.0 if data.xpos[rf_bid, 2] < 0.050 else 0.0
                slips.append((lf_vel * st_l + rf_vel * st_r) / max(1.0, st_l + st_r))
                jerks.append(jerk)

        # High-frequency >6 Hz PSD ratio
        arr = np.array(act_hist, dtype=np.float64)
        arr = arr - arr.mean(axis=0, keepdims=True)
        freqs = np.fft.rfftfreq(len(arr), d=0.02)
        psd = np.mean(np.abs(np.fft.rfft(arr, axis=0)) ** 2, axis=1)
        hf_pct = float(100.0 * psd[freqs > 6.0].sum() / max(psd.sum(), 1e-9))

        results.append({
            "clip_name": player.names[cid],
            "source": player.sources[cid],
            "duration_s": round(L / 50.0, 2),
            "survived": survived,
            "q23_rmse_deg": round(float(np.mean(q23_rmses)), 2),
            "leg_rmse_deg": round(float(np.mean(leg_rmses)), 2),
            "arm_rmse_deg": round(float(np.mean(arm_rmses)), 2),
            "vel_xy_mae_mps": round(float(np.mean(vel_errs)), 3),
            "stance_slip_mps": round(float(np.mean(slips)), 3),
            "action_jerk_rms": round(float(np.mean(jerks)), 4),
            "hf_gt6hz_pct": round(hf_pct, 2),
        })
    return results


def run_showcase_chaining(
    model: mujoco.MjModel,
    sess: ort.InferenceSession,
    player: MotionLibraryPlayer,
    out_dir: Path,
    mac_per_clip: list[dict],
) -> dict:
    """Single continuous multi-skill chaining rollout across ALL 3 motion sources + 2x ±40N pushes."""
    desired_chain = [
        ("ai4anim_idle", 2.0),
        ("ai4anim_walk", 3.5),
        ("kimodo_walk", 3.5),
        ("kimodo_turn_left", 3.5),
        ("kimodo_carry_box", 3.5),
        ("kimodo_squat", 4.0),
        ("kimodo_wave", 3.0),
        ("kimodo_boxing", 3.0),
        ("hybrik_taiji", 4.0),
        ("hybrik_dance", 3.5),
    ]
    chain = [(n, d) for (n, d) in desired_chain if n in player.name_to_id]
    if not chain:
        chain = [(player.names[cid], 3.0) for cid in player.base_indices[:6]]

    data = mujoco.MjData(model)
    pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    lf_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rf_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    in_name = sess.get_inputs()[0].name

    player.set_clip(chain[0][0], smooth=False)
    ref0 = player.get_current()
    data.qpos[:] = 0.0
    data.qpos[2] = float(np.clip(ref0["pz"] + 0.015, 0.52, 0.92))
    data.qpos[3:7] = ref0["rq"]
    data.qpos[7:30] = ref0["q"]
    data.qvel[:] = 0.0
    data.ctrl[:] = ref0["q"]
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=480, width=720)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = pelvis_bid
    cam.distance = 2.75
    cam.elevation = -14.0
    cam.azimuth = 132.0

    filt = np.zeros(23, dtype=np.float32)
    last_filt = np.zeros(23, dtype=np.float32)
    last_act = np.zeros(23, dtype=np.float32)
    last_last_act = np.zeros(23, dtype=np.float32)
    last_lf = data.xpos[lf_bid, :2].copy()
    last_rf = data.xpos[rf_bid, :2].copy()

    # Schedule segment boundaries
    seg_ends = []
    acc = 0.0
    for n, d in chain:
        acc += d
        seg_ends.append((acc, n))
    total_s = acc
    total_steps = int(round(total_s / 0.02))

    # 2x ±40 N lateral torso pushes (0.20 s each) during Kimodo Walk and Kimodo Wave
    pushes = [
        (6.8, 7.00, np.array([0.0, 40.0, 0.0]), "PUSH +40N (Left)"),
        (21.2, 21.40, np.array([0.0, -40.0, 0.0]), "PUSH -40N (Right)"),
    ]

    frames_rgb = []
    filmstrip_shots: list[tuple[str, np.ndarray]] = []
    shot_times = [round(t_end - d * 0.45, 2) for (_, d), (t_end, _) in zip(chain, seg_ends)]
    shot_taken = [False] * len(shot_times)

    ts, vxs, ref_vxs, wzs, ref_wzs, pzs, ref_pzs, q_rmses, slips, seg_labels = [], [], [], [], [], [], [], [], [], []
    cur_seg_idx = 0
    survived = True

    for step_i in range(total_steps):
        t_s = step_i * 0.02
        # Check skill transition
        while cur_seg_idx + 1 < len(seg_ends) and t_s >= seg_ends[cur_seg_idx][0]:
            cur_seg_idx += 1
            player.set_clip(seg_ends[cur_seg_idx][1], smooth=True)

        obs, ref = build_obs_113(data, player, filt)
        act = np.clip(sess.run(None, {in_name: obs[None, :]})[0][0], -100.0, 100.0).astype(np.float32)
        filt = ACTION_EMA_ALPHA_W7 * act + (1.0 - ACTION_EMA_ALPHA_W7) * last_filt
        data.ctrl[:] = ref["q"] + last_filt * G1_UNIVERSAL_ACTION_SCALE
        last_last_act = last_act.copy()
        last_act = act.copy()
        last_filt = filt.copy()

        # External push check
        data.xfrc_applied[:] = 0.0
        push_label = ""
        for p0, p1, fvec, plab in pushes:
            if p0 <= t_s < p1:
                data.xfrc_applied[pelvis_bid, 0:3] = fvec
                push_label = plab

        for _ in range(4):
            mujoco.mj_step(model, data)
        player.advance()

        pg = quat_rotate_inv_np(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        if data.qpos[2] < 0.30 or pg[2] > -0.45:
            survived = False

        lv = quat_rotate_inv_np(data.qpos[3:7], data.qvel[0:3])
        q_rmse = float(np.rad2deg(np.sqrt(np.mean((data.qpos[7:30] - ref["q"]) ** 2))))
        lf_vel = float(np.linalg.norm((data.xpos[lf_bid, :2] - last_lf) / 0.02))
        rf_vel = float(np.linalg.norm((data.xpos[rf_bid, :2] - last_rf) / 0.02))
        last_lf = data.xpos[lf_bid, :2].copy()
        last_rf = data.xpos[rf_bid, :2].copy()
        st_l = 1.0 if data.xpos[lf_bid, 2] < 0.050 else 0.0
        st_r = 1.0 if data.xpos[rf_bid, 2] < 0.050 else 0.0
        slip_val = (lf_vel * st_l + rf_vel * st_r) / max(1.0, st_l + st_r)

        cname = player.names[player.clip_id]
        csrc = player.sources[player.clip_id]
        ts.append(t_s); vxs.append(float(lv[0])); ref_vxs.append(float(ref["lv"][0]))
        wzs.append(float(data.qvel[5])); ref_wzs.append(float(ref["av"][2]))
        pzs.append(float(data.qpos[2])); ref_pzs.append(float(ref["pz"]))
        q_rmses.append(q_rmse); slips.append(slip_val); seg_labels.append(cname)

        # Render at 25 fps (every 2nd control step)
        if step_i % 2 == 0:
            cam.azimuth = 130.0 + 18.0 * math.sin(0.28 * t_s)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            hud = overlay_hud(rgb, t_s, cname, csrc, q_rmse, float(lv[0]), float(ref["lv"][0]), push_label)
            frames_rgb.append(hud)

            for idx_s, st in enumerate(shot_times):
                if (not shot_taken[idx_s]) and t_s >= st:
                    shot_taken[idx_s] = True
                    filmstrip_shots.append((f"{cname} (t={t_s:.1f}s)", hud))

    renderer.close()

    # Save MP4 & GIF
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "g1_23dof_universal_tracker_showcase.mp4"
    gif_path = out_dir / "g1_23dof_universal_tracker_showcase.gif"
    imageio.mimsave(str(mp4_path), frames_rgb, fps=25, macro_block_size=None)
    # Compact GIF (12.5 fps, 480x320)
    gif_frames = [np.asarray(Image.fromarray(f).resize((480, 320), Image.Resampling.BILINEAR)) for f in frames_rgb[::2]]
    imageio.mimsave(str(gif_path), gif_frames, fps=12.5, loop=0)

    # Save Filmstrip PNG (up to 10 frames -> 2x5 grid)
    n_shots = len(filmstrip_shots)
    cols = 5 if n_shots > 8 else 4
    rows = max(1, math.ceil(n_shots / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 2.7), dpi=130)
    axes = np.atleast_2d(axes)
    for idx in range(rows * cols):
        ax = axes[idx // cols, idx % cols]
        if idx < n_shots:
            ax.imshow(filmstrip_shots[idx][1])
            ax.set_title(filmstrip_shots[idx][0], fontsize=9, fontweight="bold")
        ax.axis("off")
    fig.suptitle(
        "Week 7 Single Universal G1 23-DoF Tracker — Seamless 10-Skill Multi-Source Chaining (Mac MuJoCo 4.1.0)\n"
        "AI4Anim (Idle/Walk) + NVIDIA Kimodo-G1 (Walk/Turn/Carry/Squat/Wave/Boxing) + HybrIK Video (Tai Chi/Dance) + 2x ±40 N Pushes",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    filmstrip_path = out_dir / "g1_23dof_universal_tracker_filmstrip.png"
    fig.savefig(str(filmstrip_path), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # Save 4-panel Telemetry PNG
    fig, axs = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=130)
    # Panel 1: Per-Clip Mac 23-DoF RMSE Bar Chart colored by Source
    names_b = [r["clip_name"] for r in mac_per_clip]
    rmses_b = [r["q23_rmse_deg"] for r in mac_per_clip]
    colors_b = [
        "#2563eb" if "Kimodo" in r["source"] else ("#16a34a" if "ai4anim" in r["source"].lower() else "#ea580c")
        for r in mac_per_clip
    ]
    axs[0, 0].barh(names_b, rmses_b, color=colors_b, alpha=0.88)
    axs[0, 0].set_xlabel("23-DoF Joint Tracking RMSE (deg)")
    axs[0, 0].set_title("Per-Clip 23-DoF RMSE (Blue=Kimodo, Green=AI4Anim, Orange=HybrIK)", fontsize=10)
    axs[0, 0].invert_yaxis()
    axs[0, 0].grid(axis="x", alpha=0.3)

    # Panel 2: Multi-Skill Chaining Linear Velocity Tracking
    axs[0, 1].plot(ts, ref_vxs, "--", color="#64748b", lw=1.6, label="Ref vx")
    axs[0, 1].plot(ts, vxs, color="#2563eb", lw=1.4, label="Actual vx (Mac MuJoCo 4.1)")
    for p0, p1, _, _ in pushes:
        axs[0, 1].axvspan(p0, p1, color="#ef4444", alpha=0.25)
    axs[0, 1].set_title("Multi-Skill Chaining: Forward Velocity & ±40 N Push Recovery")
    axs[0, 1].set_xlabel("Time (s)"); axs[0, 1].set_ylabel("vx (m/s)")
    axs[0, 1].legend(fontsize=8); axs[0, 1].grid(alpha=0.3)

    # Panel 3: Pelvis Height Tracking (Squat / Jog / Tai Chi)
    axs[1, 0].plot(ts, ref_pzs, "--", color="#64748b", lw=1.6, label="Ref pelvis z")
    axs[1, 0].plot(ts, pzs, color="#0d9488", lw=1.4, label="Actual pelvis z")
    axs[1, 0].set_title("Whole-Body Pelvis Height Tracking Across Squat, Jog & Tai Chi")
    axs[1, 0].set_xlabel("Time (s)"); axs[1, 0].set_ylabel("Pelvis Z (m)")
    axs[1, 0].legend(fontsize=8); axs[1, 0].grid(alpha=0.3)

    # Panel 4: Live 23-DoF RMSE & Stance Foot Slip Across Skill Transitions
    axs[1, 1].plot(ts, q_rmses, color="#7c3aed", lw=1.3, label="23-DoF RMSE (deg)")
    ax2 = axs[1, 1].twinx()
    ax2.plot(ts, slips, color="#f59e0b", lw=1.1, alpha=0.75, label="Stance Slip (m/s)")
    for t_end, _ in seg_ends[:-1]:
        axs[1, 1].axvline(t_end, color="#94a3b8", ls=":", lw=1.0)
    axs[1, 1].set_title("Live Tracking RMSE & Foot Slip Across Skill Transitions (Dotted = Switch)")
    axs[1, 1].set_xlabel("Time (s)"); axs[1, 1].set_ylabel("RMSE (deg)", color="#7c3aed")
    ax2.set_ylabel("Stance Slip (m/s)", color="#d97706")
    axs[1, 1].grid(alpha=0.3)

    fig.suptitle(
        f"Week 7 Universal G1 23-DoF Tracker Telemetry — Survived={survived} | "
        f"Chaining Mean RMSE={np.mean(q_rmses):.2f} deg | Mean Slip={np.mean(slips):.3f} m/s",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    tel_path = out_dir / "g1_23dof_universal_tracker_telemetry.png"
    fig.savefig(str(tel_path), dpi=130, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "showcase_chain": [n for n, _ in chain],
        "showcase_duration_s": round(total_s, 1),
        "showcase_survived_with_2x40N_pushes": survived,
        "showcase_mean_q23_rmse_deg": round(float(np.mean(q_rmses)), 2),
        "showcase_mean_stance_slip_mps": round(float(np.mean(slips)), 3),
        "mac_per_clip_mean_survival": round(float(np.mean([1.0 if r["survived"] else 0.0 for r in mac_per_clip])), 4),
        "mac_per_clip_mean_q23_rmse_deg": round(float(np.mean([r["q23_rmse_deg"] for r in mac_per_clip])), 2),
        "mac_per_clip_mean_hf_gt6hz_pct": round(float(np.mean([r["hf_gt6hz_pct"] for r in mac_per_clip])), 2),
        "mac_per_clip": mac_per_clip,
    }
    return summary


def run_interactive_viewer(
    model: mujoco.MjModel,
    sess: ort.InferenceSession,
    player: MotionLibraryPlayer,
) -> None:
    import mujoco.viewer as mj_viewer

    data = mujoco.MjData(model)
    pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    in_name = sess.get_inputs()[0].name

    hotkeys = [
        (ord("1"), 0), (ord("2"), 1), (ord("3"), 2), (ord("4"), 3), (ord("5"), 4),
        (ord("6"), 5), (ord("7"), 6), (ord("8"), 7), (ord("9"), 8), (ord("0"), 9),
        (ord("-"), 10), (ord("="), 11), (ord("["), 12),
    ]
    key_to_cid = {}
    print("\n================ Week 7 Universal G1 23-DoF Interactive Viewer ================")
    for keycode, idx in hotkeys:
        if idx < len(player.base_indices):
            cid = player.base_indices[idx]
            key_to_cid[keycode] = cid
            print(f"  [{chr(keycode)}] {player.names[cid]:18s} ({player.sources[cid]})")
    print("  [C] Toggle auto-chaining demo  |  [P/O/K/I] ±45 N push  |  [R] Reset  |  Ctrl+Drag mouse")
    print("===============================================================================\n", flush=True)

    state = {
        "auto_chain": False,
        "auto_idx": 0,
        "reset_req": False,
        "push_vec": np.zeros(3, dtype=np.float64),
        "push_steps": 0,
    }

    def _reset_robot():
        ref0 = player.get_current()
        data.qpos[:] = 0.0
        data.qpos[2] = float(np.clip(ref0["pz"] + 0.015, 0.52, 0.92))
        data.qpos[3:7] = ref0["rq"]
        data.qpos[7:30] = ref0["q"]
        data.qvel[:] = 0.0
        data.qvel[0:3] = ref0["lv"]
        data.qvel[3:6] = ref0["av"]
        data.xfrc_applied[:] = 0.0
        data.ctrl[:] = ref0["q"]
        mujoco.mj_forward(model, data)

    def _key_cb(keycode: int):
        if keycode in key_to_cid:
            state["auto_chain"] = False
            cid = key_to_cid[keycode]
            player.set_clip(cid, smooth=True)
            print(f"  -> Switched skill: {player.names[cid]} [{player.sources[cid]}]", flush=True)
        elif keycode in (ord("C"), ord("c")):
            state["auto_chain"] = not state["auto_chain"]
            print(f"  -> Auto-chain mode: {state['auto_chain']}", flush=True)
        elif keycode in (ord("P"), ord("p")):
            state["push_vec"] = np.array([0.0, 45.0, 0.0]); state["push_steps"] = 10
            print("  -> Push +45 N Left!", flush=True)
        elif keycode in (ord("O"), ord("o")):
            state["push_vec"] = np.array([0.0, -45.0, 0.0]); state["push_steps"] = 10
            print("  -> Push -45 N Right!", flush=True)
        elif keycode in (ord("K"), ord("k")):
            state["push_vec"] = np.array([45.0, 0.0, 0.0]); state["push_steps"] = 10
            print("  -> Push +45 N Forward!", flush=True)
        elif keycode in (ord("I"), ord("i")):
            state["push_vec"] = np.array([-45.0, 0.0, 0.0]); state["push_steps"] = 10
            print("  -> Push -45 N Backward!", flush=True)
        elif keycode in (ord("R"), ord("r")):
            state["reset_req"] = True

    player.set_clip(player.base_indices[0], smooth=False)
    _reset_robot()
    filt = np.zeros(23, dtype=np.float32)
    last_filt = np.zeros(23, dtype=np.float32)

    with mj_viewer.launch_passive(model, data, key_callback=_key_cb) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = pelvis_bid
        viewer.cam.distance = 2.7
        viewer.cam.elevation = -14.0
        viewer.cam.azimuth = 135.0

        while viewer.is_running():
            t0 = time.perf_counter()
            if state["reset_req"]:
                state["reset_req"] = False
                _reset_robot()
                filt[:] = 0.0
                last_filt[:] = 0.0

            obs, ref = build_obs_113(data, player, filt)
            act = np.clip(sess.run(None, {in_name: obs[None, :]})[0][0], -100.0, 100.0).astype(np.float32)
            filt = ACTION_EMA_ALPHA_W7 * act + (1.0 - ACTION_EMA_ALPHA_W7) * last_filt
            data.ctrl[:] = ref["q"] + last_filt * G1_UNIVERSAL_ACTION_SCALE
            last_filt = filt.copy()

            data.xfrc_applied[pelvis_bid, 0:3] = state["push_vec"] if state["push_steps"] > 0 else 0.0
            if state["push_steps"] > 0:
                state["push_steps"] -= 1

            for _ in range(4):
                mujoco.mj_step(model, data)

            ended = player.advance()
            if ended:
                if state["auto_chain"]:
                    state["auto_idx"] = (state["auto_idx"] + 1) % len(player.base_indices)
                    player.set_clip(player.base_indices[state["auto_idx"]], smooth=True)
                    print(f"  -> [Auto-Chain] {player.names[player.clip_id]}", flush=True)
                else:
                    player.frame_id = 0  # Loop current skill smoothly

            viewer.sync()
            dt = time.perf_counter() - t0
            if dt < 0.02:
                time.sleep(0.02 - dt)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--motion_lib", required=True)
    parser.add_argument("--mjcf", required=True)
    parser.add_argument("--out_dir", default="assets")
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()

    model, _ = build_g1_universal_mjcf_model(args.mjcf)
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    player = MotionLibraryPlayer(args.motion_lib)

    if args.viewer:
        run_interactive_viewer(model, sess, player)
        return

    print(f"[Mac Eval] Benchmarking {len(player.base_indices)} multi-source clips in MuJoCo 4.1.0...", flush=True)
    mac_per_clip = run_per_clip_mac_benchmark(model, sess, player)
    for r in mac_per_clip:
        print(
            f"  {r['clip_name']:18s} [{r['source']:22s}] surv={r['survived']} "
            f"q23={r['q23_rmse_deg']:5.2f}deg vel={r['vel_xy_mae_mps']:.3f} "
            f"slip={r['stance_slip_mps']:.3f} hf>6Hz={r['hf_gt6hz_pct']:.1f}%",
            flush=True,
        )

    out_dir = Path(args.out_dir)
    summary = run_showcase_chaining(model, sess, player, out_dir, mac_per_clip)
    json_path = out_dir / "g1_23dof_universal_tracker_mac_eval.json"
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[Mac Showcase DONE] Summary -> {json_path}\n{json.dumps({k: v for k, v in summary.items() if k != 'mac_per_clip'}, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
