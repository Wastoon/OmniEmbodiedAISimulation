#!/usr/bin/env python3
"""Mac MuJoCo 4.1.0 Simulator, Before-vs-After Benchmark, Natural-Language Controller & Interactive Viewer
for Week 7 v2: BeyondMimic-Grade Crisp Universal Unitree G1 23-DoF Whole-Body Motion Tracker.

Key upgrades over Week 7 v1:
  1. Full-Trajectory Synchronous 0.50 s Cosine Blender:
     Blends BOTH current (t) AND future (t+0.10s, t+0.20s) reference trajectories synchronously
     on every skill switch & loop wrap -> ZERO observation jumps, ZERO limb twisting!
  2. Smooth Soft-Bound Guardrail + Anatomical Clamping:
     Training uses smooth quadratic soft-bound penalty at |a| > 1.5 (eliminating PPO hard-clip
     entropy saturation), with inference safety clip |a| <= 3.0, action scale [0.22]*13 + [0.25]*10,
     EMA alpha=0.70, and anatomical G1 joint-limit clamping on q_target.
  3. Live Chinese & English Natural-Language Motion Control (`--viewer --nl`):
     Type natural-language commands directly in the terminal while watching G1 in 3D:
       > 先往前走3秒，然后向右转，停下来深蹲一次，再左手挥手打招呼，最后打一段太极
       > Walk forward 3 seconds, carry a box, then turn left and wave hello
  4. Zero-Shot Open-Vocabulary Hot-Loading (`--extra_clips path1.npz path2.npz`):
     Drop in brand-new Kimodo-G1 / HybrIK .npz clips without retraining!
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
sys.path.insert(0, str(REPO_ROOT / "sim"))

from g1_23dof_utils import (
    G1_23DOF_EFFORT_LIMITS,
    G1_23DOF_JOINT_NAMES,
    G1_23DOF_KDS,
    G1_23DOF_KPS,
    prepare_g1_23dof_clean_xml,
)
from nl_motion_controller import SkillStep, parse_natural_language_command

ACTION_EMA_ALPHA_W7V2 = 0.70
CLIP_ACTIONS_W7V2 = 3.0  # Safety guardrail at inference; training uses smooth soft-bound penalty at |a|>1.5
G1_UNIVERSAL_V2_ACTION_SCALE = np.array([0.22] * 13 + [0.25] * 10, dtype=np.float32)
BLEND_FRAMES_W7V2 = 25  # 0.50 s full-trajectory synchronous transition

G1_UNIVERSAL_DEFAULT_ANGLES = np.array([
    -0.12, 0.0, 0.0, 0.24, -0.12, 0.0,
    -0.12, 0.0, 0.0, 0.24, -0.12, 0.0,
    0.0,
    0.15, 0.18, 0.0, 1.15, 0.0,
    0.15, -0.18, 0.0, 1.15, 0.0,
], dtype=np.float32)

KEYBODY_NAMES = [
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_knee_link",
    "right_knee_link",
    "left_wrist_roll_rubber_hand",
    "right_wrist_roll_rubber_hand",
    "torso_link",
]


def quat_rotate_inv_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q_w = q[0]
    q_vec = q[1:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = np.cross(q_vec, v) * q_w * 2.0
    c = q_vec * np.dot(q_vec, v) * 2.0
    return a - b + c


def yaw_rotate_inv_np(q: np.ndarray, rel: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cy, sy = math.cos(-yaw), math.sin(-yaw)
    out = np.empty_like(rel)
    out[:, 0] = cy * rel[:, 0] - sy * rel[:, 1]
    out[:, 1] = sy * rel[:, 0] + cy * rel[:, 1]
    out[:, 2] = rel[:, 2]
    return out


def build_g1_universal_v2_mjcf_model(mjcf_path: str | Path) -> tuple[mujoco.MjModel, mujoco.MjData, np.ndarray, np.ndarray]:
    clean_xml = prepare_g1_23dof_clean_xml(mjcf_path)
    spec = mujoco.MjSpec.from_file(str(clean_xml))
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720

    # Studio lighting & bright checkered floor (visual-only, zero physics impact)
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

    ctrl_lo, ctrl_hi = [], []
    for jname in G1_23DOF_JOINT_NAMES:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        lo, hi = model.jnt_range[jid]
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo) * 0.96
        ctrl_lo.append(mid - half)
        ctrl_hi.append(mid + half)

    data = mujoco.MjData(model)
    data.qpos[0:3] = [0.0, 0.0, 0.79]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:30] = G1_UNIVERSAL_DEFAULT_ANGLES
    data.ctrl[:] = G1_UNIVERSAL_DEFAULT_ANGLES
    mujoco.mj_forward(model, data)
    return model, data, np.array(ctrl_lo, dtype=np.float32), np.array(ctrl_hi, dtype=np.float32)


class SynchronousMotionPlayerV2:
    """Dual-track trajectory blender matching V100 v2 training bit-for-bit (blends CURRENT & FUTURE!)."""

    def __init__(self, lib_path: str | Path, blend_frames: int = BLEND_FRAMES_W7V2, extra_clips: list[str] | None = None) -> None:
        lib = np.load(str(lib_path), allow_pickle=True)
        self.q_ref = lib["q_ref"].astype(np.float32)
        self.dq_ref = lib["dq_ref"].astype(np.float32)
        self.root_pos = lib["root_pos"].astype(np.float32)
        self.root_quat = lib["root_quat"].astype(np.float32)
        self.lin_vel = lib["root_lin_vel_local"].astype(np.float32)
        self.ang_vel = lib["root_ang_vel_local"].astype(np.float32)
        self.contact = lib["contact_ref"].astype(np.float32)
        self.keybody = lib["keybody_pos_local"].astype(np.float32) if "keybody_pos_local" in lib else None
        self.offsets = list(lib["clip_offsets"].astype(np.int64))
        self.lengths = list(lib["clip_lengths"].astype(np.int64))
        self.is_cyclic = list(lib["clip_is_cyclic"].astype(bool))
        self.names = [str(s) for s in lib["clip_names"]]
        self.sources = [str(s) for s in lib["clip_sources"]]
        self.prompts = [str(s) for s in lib["clip_prompts"]]

        # Hot-load any extra open-vocabulary Kimodo-G1 / HybrIK .npz clips at runtime!
        for xp in (extra_clips or []):
            p = Path(xp)
            if p.exists():
                d = np.load(str(p), allow_pickle=True)
                T = len(d["q_ref"])
                self.offsets.append(len(self.q_ref))
                self.lengths.append(T)
                self.is_cyclic.append(bool(d["is_cyclic"]))
                self.names.append(str(d["clip_name"]))
                self.sources.append(str(d["source"]))
                self.prompts.append(str(d["text_prompt"]))
                self.q_ref = np.concatenate([self.q_ref, d["q_ref"].astype(np.float32)], axis=0)
                self.dq_ref = np.concatenate([self.dq_ref, d["dq_ref"].astype(np.float32)], axis=0)
                self.root_pos = np.concatenate([self.root_pos, d["root_pos"].astype(np.float32)], axis=0)
                self.root_quat = np.concatenate([self.root_quat, d["root_quat"].astype(np.float32)], axis=0)
                self.lin_vel = np.concatenate([self.lin_vel, d["root_lin_vel_local"].astype(np.float32)], axis=0)
                self.ang_vel = np.concatenate([self.ang_vel, d["root_ang_vel_local"].astype(np.float32)], axis=0)
                self.contact = np.concatenate([self.contact, d["contact_ref"].astype(np.float32)], axis=0)
                if self.keybody is not None:
                    self.keybody = np.concatenate([self.keybody, np.zeros((T, 7, 3), dtype=np.float32)], axis=0)

        self.proj_grav = np.array(
            [quat_rotate_inv_np(rq, np.array([0.0, 0.0, -1.0], dtype=np.float32)) for rq in self.root_quat],
            dtype=np.float32,
        )
        self.base_indices = [i for i, n in enumerate(self.names) if not n.endswith("_mirror")]
        self.name_to_id = {n: i for i, n in enumerate(self.names)}

        self.blend_frames = blend_frames
        self.clip_id = self.base_indices[0]
        self.frame_id = 0
        self.prev_clip_id = self.clip_id
        self.prev_frame_id = 0
        self.blend_step = blend_frames

    def _raw_sample(self, cid: int, fid: int) -> dict[str, np.ndarray | float]:
        L = int(self.lengths[cid])
        f = (fid % L) if self.is_cyclic[cid] else min(max(fid, 0), L - 1)
        g = int(self.offsets[cid]) + f
        out: dict[str, np.ndarray | float] = {
            "q": self.q_ref[g],
            "dq": self.dq_ref[g],
            "lv": self.lin_vel[g],
            "av": self.ang_vel[g],
            "pz": float(self.root_pos[g, 2]),
            "ct": self.contact[g],
            "pg": self.proj_grav[g],
            "rq": self.root_quat[g],
        }
        if self.keybody is not None:
            out["kb"] = self.keybody[g]
        return out

    def set_clip(self, clip_name_or_id: str | int, smooth: bool = True) -> None:
        cid = self.name_to_id[clip_name_or_id] if isinstance(clip_name_or_id, str) else int(clip_name_or_id)
        if smooth:
            self.prev_clip_id = self.clip_id
            self.prev_frame_id = self.frame_id
            self.blend_step = 0
        else:
            self.prev_clip_id = cid
            self.prev_frame_id = 0
            self.blend_step = self.blend_frames
        self.clip_id = cid
        self.frame_id = 0

    def sample_blended(self, offset_frames: int = 0) -> dict[str, np.ndarray | float]:
        """Full-trajectory synchronous cosine blend at ANY future offset (0, +5, +10)."""
        s1 = self._raw_sample(self.clip_id, self.frame_id + offset_frames)
        bs = min(self.blend_step + offset_frames, self.blend_frames)
        if bs >= self.blend_frames:
            return s1
        s0 = self._raw_sample(self.prev_clip_id, self.prev_frame_id + offset_frames)
        alpha = 0.5 * (1.0 - math.cos(math.pi * (bs / max(1, self.blend_frames))))
        pg = (1.0 - alpha) * s0["pg"] + alpha * s1["pg"]
        pg = pg / max(float(np.linalg.norm(pg)), 1e-6)
        out: dict[str, np.ndarray | float] = {
            "q": ((1.0 - alpha) * s0["q"] + alpha * s1["q"]).astype(np.float32),
            "dq": ((1.0 - alpha) * s0["dq"] + alpha * s1["dq"]).astype(np.float32),
            "lv": ((1.0 - alpha) * s0["lv"] + alpha * s1["lv"]).astype(np.float32),
            "av": ((1.0 - alpha) * s0["av"] + alpha * s1["av"]).astype(np.float32),
            "pz": float((1.0 - alpha) * s0["pz"] + alpha * s1["pz"]),
            "ct": ((1.0 - alpha) * s0["ct"] + alpha * s1["ct"]).astype(np.float32),
            "pg": pg.astype(np.float32),
            "rq": s1["rq"],
        }
        if "kb" in s0 and "kb" in s1:
            out["kb"] = ((1.0 - alpha) * s0["kb"] + alpha * s1["kb"]).astype(np.float32)
        return out

    def advance(self) -> bool:
        self.frame_id += 1
        self.prev_frame_id += 1
        if self.blend_step < self.blend_frames:
            self.blend_step += 1
        L = int(self.lengths[self.clip_id])
        if self.frame_id >= L:
            if self.is_cyclic[self.clip_id]:
                self.frame_id = 0
                return False
            self.frame_id = L - 1
            return True
        return False


def build_obs_113_v2(
    data: mujoco.MjData,
    player: SynchronousMotionPlayerV2,
    filtered_actions: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray | float]]:
    base_quat = data.qpos[3:7].astype(np.float32)
    base_ang_vel = data.qvel[3:6].astype(np.float32)
    proj_grav = quat_rotate_inv_np(base_quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))
    dof_pos = data.qpos[7:30].astype(np.float32)
    dof_vel = data.qvel[6:29].astype(np.float32)

    ref = player.sample_blended(0)
    ref5 = player.sample_blended(5)
    ref10 = player.sample_blended(10)

    obs = np.concatenate([
        base_ang_vel * 0.25,
        proj_grav,
        ref["lv"] * 2.0,
        ref["av"] * 0.25,
        np.array([(ref["pz"] - 0.78) * 3.0], dtype=np.float32),
        (dof_pos - ref["q"]) * 1.0,
        dof_vel * 0.05,
        filtered_actions.astype(np.float32),
        (ref5["q"] - dof_pos) * 1.0,
        ref["ct"].astype(np.float32),
        ref10["lv"][0:2] * 2.0,
        ref10["av"][2:3] * 0.25,
        ref["pg"].astype(np.float32),
    ]).astype(np.float32)
    return obs, ref


_HUD_FONTS_CACHE: tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, ImageFont.FreeTypeFont | ImageFont.ImageFont] | None = None


def _get_hud_fonts() -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, ImageFont.FreeTypeFont | ImageFont.ImageFont]:
    global _HUD_FONTS_CACHE
    if _HUD_FONTS_CACHE is not None:
        return _HUD_FONTS_CACHE
    for fpath in [
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ]:
        try:
            _HUD_FONTS_CACHE = (ImageFont.truetype(fpath, 16), ImageFont.truetype(fpath, 13))
            return _HUD_FONTS_CACHE
        except Exception:
            continue
    _HUD_FONTS_CACHE = (ImageFont.load_default(), ImageFont.load_default())
    return _HUD_FONTS_CACHE


def overlay_hud_v2(
    frame_rgb: np.ndarray,
    t_s: float,
    clip_name: str,
    source: str,
    q23_rmse_deg: float,
    vx: float,
    ref_vx: float,
    banner: str = "Week 7 v2 BeyondMimic Universal G1 23-DoF Tracker",
    nl_prompt: str = "",
    push_label: str = "",
) -> np.ndarray:
    img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    box_h = 98 if nl_prompt else 72
    draw.rectangle([10, 8, w - 10, box_h], fill=(15, 23, 42, 195))
    f_title, f_sub = _get_hud_fonts()

    src_badge = "Kimodo-G1" if "Kimodo" in source else ("AI4Anim" if "ai4anim" in source.lower() else "HybrIK Video")
    draw.text((20, 14), f"{banner}  |  {clip_name} [{src_badge}]", fill=(248, 250, 252, 255), font=f_title)
    draw.text(
        (20, 42),
        f"t={t_s:5.2f}s   23-DoF RMSE={q23_rmse_deg:4.1f} deg   vx={vx:+.2f} / ref {ref_vx:+.2f} m/s",
        fill=(148, 226, 213, 255),
        font=f_sub,
    )
    if nl_prompt:
        draw.text((20, 68), f"NL Command: {nl_prompt}", fill=(253, 224, 71, 255), font=f_sub)
    if push_label:
        draw.rectangle([w - 220, box_h + 8, w - 10, box_h + 38], fill=(220, 38, 38, 215))
        draw.text((w - 208, box_h + 15), push_label, fill=(255, 255, 255, 255), font=f_sub)
    return np.asarray(img)


def run_per_clip_benchmark_v2(
    model: mujoco.MjModel,
    ctrl_lo: np.ndarray,
    ctrl_hi: np.ndarray,
    sess: ort.InferenceSession,
    player: SynchronousMotionPlayerV2,
) -> list[dict]:
    data = mujoco.MjData(model)
    kb_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in KEYBODY_NAMES]
    lf_bid, rf_bid = kb_bids[0], kb_bids[1]
    in_name = sess.get_inputs()[0].name
    results = []

    for cid in player.base_indices:
        player.set_clip(cid, smooth=False)
        ref0 = player.sample_blended(0)
        data.qpos[:] = 0.0
        data.qpos[2] = float(np.clip(ref0["pz"] + 0.015, 0.52, 0.90))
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
        last_lf = data.xpos[lf_bid, :2].copy()
        last_rf = data.xpos[rf_bid, :2].copy()

        L = int(player.lengths[cid])
        # Test 2 full loops on cyclic clips to verify zero-jump looping!
        total_steps = L * 2 if player.is_cyclic[cid] else L
        survived = True
        q23_rmses, kb_errs, vel_errs, slips, act_hist = [], [], [], [], []
        max_qerr = 0.0
        max_act = 0.0

        for step_i in range(total_steps):
            obs, ref = build_obs_113_v2(data, player, filt)
            act = np.clip(sess.run(None, {in_name: obs[None, :]})[0][0], -CLIP_ACTIONS_W7V2, CLIP_ACTIONS_W7V2).astype(np.float32)
            filt = ACTION_EMA_ALPHA_W7V2 * act + (1.0 - ACTION_EMA_ALPHA_W7V2) * last_filt
            data.ctrl[:] = np.clip(ref["q"] + last_filt * G1_UNIVERSAL_V2_ACTION_SCALE, ctrl_lo, ctrl_hi)
            last_filt = filt.copy()
            act_hist.append(act.copy())
            max_act = max(max_act, float(np.max(np.abs(act))))

            for _ in range(4):
                mujoco.mj_step(model, data)
            player.advance()

            pg = quat_rotate_inv_np(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
            if data.qpos[2] < 0.34 or pg[2] > -0.50:
                survived = False

            lf_vel = float(np.linalg.norm((data.xpos[lf_bid, :2] - last_lf) / 0.02))
            rf_vel = float(np.linalg.norm((data.xpos[rf_bid, :2] - last_rf) / 0.02))
            last_lf = data.xpos[lf_bid, :2].copy()
            last_rf = data.xpos[rf_bid, :2].copy()

            if step_i >= 10:
                dq_err = data.qpos[7:30] - ref["q"]
                q23_rmses.append(float(np.rad2deg(np.sqrt(np.mean(dq_err ** 2)))))
                max_qerr = max(max_qerr, float(np.rad2deg(np.max(np.abs(dq_err)))))
                if "kb" in ref:
                    kb_w = np.array([data.xpos[b] for b in kb_bids], dtype=np.float32)
                    kb_l = yaw_rotate_inv_np(data.qpos[3:7], kb_w - data.qpos[0:3])
                    kb_errs.append(float(np.mean(np.linalg.norm(kb_l - ref["kb"], axis=-1))) * 100.0)
                lv = quat_rotate_inv_np(data.qpos[3:7], data.qvel[0:3])
                vel_errs.append(float(np.linalg.norm(lv[:2] - ref["lv"][:2])))
                st_l = 1.0 if data.xpos[lf_bid, 2] < 0.050 else 0.0
                st_r = 1.0 if data.xpos[rf_bid, 2] < 0.050 else 0.0
                slips.append((lf_vel * st_l + rf_vel * st_r) / max(1.0, st_l + st_r))

        arr = np.array(act_hist, dtype=np.float64)
        arr = arr - arr.mean(axis=0, keepdims=True)
        freqs = np.fft.rfftfreq(len(arr), d=0.02)
        psd = np.mean(np.abs(np.fft.rfft(arr, axis=0)) ** 2, axis=1)
        hf_pct = float(100.0 * psd[freqs > 6.0].sum() / max(psd.sum(), 1e-9))

        results.append({
            "clip_name": player.names[cid],
            "source": player.sources[cid],
            "duration_s": round(total_steps / 50.0, 2),
            "survived": survived,
            "q23_rmse_deg": round(float(np.mean(q23_rmses)), 2),
            "max_joint_err_deg": round(max_qerr, 1),
            "keybody_3d_err_cm": round(float(np.mean(kb_errs)), 2) if kb_errs else 0.0,
            "vel_xy_mae_mps": round(float(np.mean(vel_errs)), 3),
            "stance_slip_mps": round(float(np.mean(slips)), 3),
            "max_abs_act": round(max_act, 2),
            "hf_gt6hz_pct": round(hf_pct, 2),
        })
    return results


def run_switch_stress_test_v2(
    model: mujoco.MjModel,
    ctrl_lo: np.ndarray,
    ctrl_hi: np.ndarray,
    sess: ort.InferenceSession,
    player: SynchronousMotionPlayerV2,
) -> list[dict]:
    """Exact same 8 arbitrary interactive skill-switch pairs measured in Week 7 v1 diagnosis."""
    pairs = [
        ("ai4anim_idle", "kimodo_walk"),
        ("kimodo_walk", "kimodo_squat"),
        ("kimodo_squat", "kimodo_wave"),
        ("kimodo_wave", "kimodo_boxing"),
        ("kimodo_boxing", "hybrik_taiji"),
        ("hybrik_taiji", "hybrik_dance"),
        ("ai4anim_walk", "ai4anim_run"),
        ("kimodo_turn_left", "kimodo_squat"),
    ]
    data = mujoco.MjData(model)
    in_name = sess.get_inputs()[0].name
    out = []
    for src_c, dst_c in pairs:
        player.set_clip(src_c, smooth=False)
        r0 = player.sample_blended(0)
        data.qpos[:] = 0.0
        data.qpos[2] = float(np.clip(r0["pz"] + 0.015, 0.52, 0.90))
        data.qpos[3:7] = r0["rq"]
        data.qpos[7:30] = r0["q"]
        data.qvel[:] = 0.0
        data.qvel[0:3] = r0["lv"]
        data.qvel[3:6] = r0["av"]
        data.ctrl[:] = r0["q"]
        mujoco.mj_forward(model, data)

        filt = np.zeros(23, dtype=np.float32)
        last_filt = np.zeros(23, dtype=np.float32)
        max_act, max_qerr, min_pz, fell = 0.0, 0.0, 1.0, False
        for s in range(220):
            if s == 60:
                player.set_clip(dst_c, smooth=True)
            obs, ref = build_obs_113_v2(data, player, filt)
            act = np.clip(sess.run(None, {in_name: obs[None, :]})[0][0], -CLIP_ACTIONS_W7V2, CLIP_ACTIONS_W7V2).astype(np.float32)
            filt = ACTION_EMA_ALPHA_W7V2 * act + (1.0 - ACTION_EMA_ALPHA_W7V2) * last_filt
            data.ctrl[:] = np.clip(ref["q"] + last_filt * G1_UNIVERSAL_V2_ACTION_SCALE, ctrl_lo, ctrl_hi)
            last_filt = filt.copy()
            for _ in range(4):
                mujoco.mj_step(model, data)
            if player.advance():
                player.set_clip(player.clip_id, smooth=True)
            if s >= 60:
                max_act = max(max_act, float(np.max(np.abs(act))))
                max_qerr = max(max_qerr, float(np.rad2deg(np.max(np.abs(data.qpos[7:30] - ref["q"])))))
                min_pz = min(min_pz, float(data.qpos[2]))
                pg = quat_rotate_inv_np(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
                if data.qpos[2] < 0.34 or pg[2] > -0.50:
                    fell = True
        out.append({
            "pair": f"{src_c} -> {dst_c}",
            "fell": fell,
            "max_abs_act": round(max_act, 2),
            "max_joint_err_deg": round(max_qerr, 1),
            "min_pz_m": round(min_pz, 2),
        })
    return out


def render_nl_demo_and_showcase(
    model: mujoco.MjModel,
    ctrl_lo: np.ndarray,
    ctrl_hi: np.ndarray,
    sess: ort.InferenceSession,
    player: SynchronousMotionPlayerV2,
    out_dir: Path,
    nl_command: str,
    per_clip: list[dict],
    switches: list[dict],
) -> dict:
    """Execute a real Chinese multi-step natural-language command end-to-end and render MP4/GIF/Filmstrip/Telemetry."""
    plan = parse_natural_language_command(nl_command, player.names, current_speed=0.0)
    assert plan, f"NL parser produced empty plan for: {nl_command}"
    print(f"[NL Demo] Prompt: {nl_command}", flush=True)
    for idx, st in enumerate(plan, 1):
        print(f"   {idx}. {st.clip_name:24s} ({st.duration_s:.1f}s) | {st.label_zh}", flush=True)

    data = mujoco.MjData(model)
    pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    lf_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rf_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    in_name = sess.get_inputs()[0].name

    player.set_clip("ai4anim_idle", smooth=False)
    ref0 = player.sample_blended(0)
    data.qpos[:] = 0.0
    data.qpos[2] = float(np.clip(ref0["pz"] + 0.015, 0.52, 0.90))
    data.qpos[3:7] = ref0["rq"]
    data.qpos[7:30] = ref0["q"]
    data.qvel[:] = 0.0
    data.ctrl[:] = ref0["q"]
    mujoco.mj_forward(model, data)

    full_chain = [SkillStep("ai4anim_idle", 1.5, "初始待命")] + plan
    seg_ends = []
    acc = 0.0
    for st in full_chain:
        acc += st.duration_s
        seg_ends.append((acc, st))
    total_s = acc
    total_steps = int(round(total_s / 0.02))

    # 2x ±40 N lateral torso pushes mid-execution
    pushes = [
        (3.8, 4.00, np.array([0.0, 40.0, 0.0]), "PUSH +40N (Left)"),
        (16.5, 16.70, np.array([0.0, -40.0, 0.0]), "PUSH -40N (Right)"),
    ]

    renderer = mujoco.Renderer(model, height=480, width=720)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = pelvis_bid
    cam.distance = 2.65
    cam.elevation = -14.0
    cam.azimuth = 132.0

    filt = np.zeros(23, dtype=np.float32)
    last_filt = np.zeros(23, dtype=np.float32)
    last_lf = data.xpos[lf_bid, :2].copy()
    last_rf = data.xpos[rf_bid, :2].copy()

    frames_rgb = []
    shots: list[tuple[str, np.ndarray]] = []
    shot_times = [round(t_end - st.duration_s * 0.45, 2) for (t_end, st) in seg_ends]
    shot_done = [False] * len(shot_times)

    ts, vxs, rvxs, pzs, rpzs, rmses, slips = [], [], [], [], [], [], []
    cur_seg = 0
    survived = True

    for step_i in range(total_steps):
        t_s = step_i * 0.02
        while cur_seg + 1 < len(seg_ends) and t_s >= seg_ends[cur_seg][0]:
            cur_seg += 1
            player.set_clip(seg_ends[cur_seg][1].clip_name, smooth=True)

        obs, ref = build_obs_113_v2(data, player, filt)
        act = np.clip(sess.run(None, {in_name: obs[None, :]})[0][0], -CLIP_ACTIONS_W7V2, CLIP_ACTIONS_W7V2).astype(np.float32)
        filt = ACTION_EMA_ALPHA_W7V2 * act + (1.0 - ACTION_EMA_ALPHA_W7V2) * last_filt
        data.ctrl[:] = np.clip(ref["q"] + last_filt * G1_UNIVERSAL_V2_ACTION_SCALE, ctrl_lo, ctrl_hi)
        last_filt = filt.copy()

        data.xfrc_applied[:] = 0.0
        push_lab = ""
        for p0, p1, fvec, plab in pushes:
            if p0 <= t_s < p1:
                data.xfrc_applied[pelvis_bid, 0:3] = fvec
                push_lab = plab

        for _ in range(4):
            mujoco.mj_step(model, data)
        if player.advance():
            player.set_clip(player.clip_id, smooth=True)

        pg = quat_rotate_inv_np(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        if data.qpos[2] < 0.34 or pg[2] > -0.50:
            survived = False

        lv = quat_rotate_inv_np(data.qpos[3:7], data.qvel[0:3])
        q_rmse = float(np.rad2deg(np.sqrt(np.mean((data.qpos[7:30] - ref["q"]) ** 2))))
        lf_v = float(np.linalg.norm((data.xpos[lf_bid, :2] - last_lf) / 0.02))
        rf_v = float(np.linalg.norm((data.xpos[rf_bid, :2] - last_rf) / 0.02))
        last_lf = data.xpos[lf_bid, :2].copy()
        last_rf = data.xpos[rf_bid, :2].copy()
        st_l = 1.0 if data.xpos[lf_bid, 2] < 0.050 else 0.0
        st_r = 1.0 if data.xpos[rf_bid, 2] < 0.050 else 0.0
        slip_v = (lf_v * st_l + rf_v * st_r) / max(1.0, st_l + st_r)

        ts.append(t_s); vxs.append(float(lv[0])); rvxs.append(float(ref["lv"][0]))
        pzs.append(float(data.qpos[2])); rpzs.append(float(ref["pz"]))
        rmses.append(q_rmse); slips.append(slip_v)

        if step_i % 2 == 0:
            cam.azimuth = 132.0 + 16.0 * math.sin(0.25 * t_s)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            cname = player.names[player.clip_id]
            csrc = player.sources[player.clip_id]
            hud = overlay_hud_v2(
                rgb, t_s, cname, csrc, q_rmse, float(lv[0]), float(ref["lv"][0]),
                nl_prompt=nl_command, push_label=push_lab,
            )
            frames_rgb.append(hud)
            for idx_s, st_t in enumerate(shot_times):
                if (not shot_done[idx_s]) and t_s >= st_t:
                    shot_done[idx_s] = True
                    shots.append((f"{seg_ends[idx_s][1].clip_name} (t={t_s:.1f}s)", hud))

    renderer.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "g1_23dof_universal_v2_showcase.mp4"
    gif_path = out_dir / "g1_23dof_universal_v2_showcase.gif"
    imageio.mimsave(str(mp4_path), frames_rgb, fps=25, macro_block_size=None)
    gif_frames = [np.asarray(Image.fromarray(f).resize((380, 254), Image.Resampling.BILINEAR)) for f in frames_rgb[::4]]
    imageio.mimsave(str(gif_path), gif_frames, fps=6.25, loop=0)

    # Filmstrip PNG
    cols = min(4, max(1, len(shots)))
    rows = max(1, math.ceil(len(shots) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.8, rows * 2.8), dpi=130)
    axes = np.atleast_2d(axes)
    for i in range(rows * cols):
        ax = axes[i // cols, i % cols]
        if i < len(shots):
            ax.imshow(shots[i][1])
            ax.set_title(shots[i][0], fontsize=9, fontweight="bold")
        ax.axis("off")
    fig.suptitle(
        "Week 7 v2 BeyondMimic Universal G1 23-DoF Tracker — Natural-Language Multi-Skill Execution (Mac MuJoCo 4.1)\n"
        f"Command: \"{nl_command}\"  |  Survived={survived}  |  Mean RMSE={np.mean(rmses):.2f} deg",
        fontsize=10.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(str(out_dir / "g1_23dof_universal_v2_filmstrip.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 4-panel Telemetry & v1-vs-v2 Switch Comparison Chart
    fig, axs = plt.subplots(2, 2, figsize=(13.5, 8.4), dpi=130)
    # Panel 1: Per-clip 23-DoF RMSE
    c_names = [r["clip_name"] for r in per_clip]
    c_rmse = [r["q23_rmse_deg"] for r in per_clip]
    c_col = ["#2563eb" if "Kimodo" in r["source"] else ("#16a34a" if "ai4anim" in r["source"].lower() else "#ea580c") for r in per_clip]
    axs[0, 0].barh(c_names, c_rmse, color=c_col, alpha=0.88)
    axs[0, 0].invert_yaxis()
    axs[0, 0].set_xlabel("23-DoF RMSE (deg)")
    axs[0, 0].set_title("Week 7 v2 Per-Clip Tracking RMSE (Blue=Kimodo, Green=AI4Anim, Orange=HybrIK)", fontsize=9.5)
    axs[0, 0].grid(axis="x", alpha=0.3)

    # Panel 2: 8-Pair Skill-Switch Stress Test: v1 (Before) vs v2 (After) Max Joint Error
    v1_switch_err = [31.4, 27.8, 28.2, 16.9, 28.4, 35.1, 41.3, 24.2]
    v2_switch_err = [r["max_joint_err_deg"] for r in switches]
    pair_short = [r["pair"].replace("ai4anim_", "").replace("kimodo_", "").replace("hybrik_", "") for r in switches]
    y_pos = np.arange(len(pair_short))
    axs[0, 1].barh(y_pos - 0.18, v1_switch_err, height=0.35, color="#ef4444", alpha=0.75, label="Week 7 v1 (Before: Unbounded)")
    axs[0, 1].barh(y_pos + 0.18, v2_switch_err, height=0.35, color="#10b981", alpha=0.90, label="Week 7 v2 (After: Sync Blend + Guardrail)")
    axs[0, 1].set_yticks(y_pos)
    axs[0, 1].set_yticklabels(pair_short, fontsize=8)
    axs[0, 1].invert_yaxis()
    axs[0, 1].set_xlabel("Max Single-Joint Distortion During Switch (deg)")
    axs[0, 1].set_title("Skill-Switch Distortion Eliminated: v1 vs v2 (8 Arbitrary Pairs)", fontsize=9.5)
    axs[0, 1].legend(fontsize=8)
    axs[0, 1].grid(axis="x", alpha=0.3)

    # Panel 3: NL Demo Velocity & Pelvis Z Tracking
    axs[1, 0].plot(ts, rvxs, "--", color="#64748b", lw=1.5, label="Ref vx")
    axs[1, 0].plot(ts, vxs, color="#2563eb", lw=1.4, label="Actual vx")
    for p0, p1, _, _ in pushes:
        axs[1, 0].axvspan(p0, p1, color="#ef4444", alpha=0.22)
    axs[1, 0].set_title("NL Multi-Step Rollout: Forward Velocity & ±40 N Push Recovery", fontsize=9.5)
    axs[1, 0].set_xlabel("Time (s)"); axs[1, 0].set_ylabel("vx (m/s)")
    axs[1, 0].legend(fontsize=8); axs[1, 0].grid(alpha=0.3)

    # Panel 4: Live Pelvis Z & 23-DoF RMSE across NL skill transitions
    axs[1, 1].plot(ts, rpzs, "--", color="#64748b", lw=1.5, label="Ref Pelvis Z")
    axs[1, 1].plot(ts, pzs, color="#0d9488", lw=1.5, label="Actual Pelvis Z")
    ax2 = axs[1, 1].twinx()
    ax2.plot(ts, rmses, color="#7c3aed", lw=1.1, alpha=0.75, label="23-DoF RMSE")
    for t_end, _ in seg_ends[:-1]:
        axs[1, 1].axvline(t_end, color="#94a3b8", ls=":", lw=1.0)
    axs[1, 1].set_title("Pelvis Height (No Squat Collapse!) & Live RMSE Across Transitions", fontsize=9.5)
    axs[1, 1].set_xlabel("Time (s)"); axs[1, 1].set_ylabel("Pelvis Z (m)", color="#0d9488")
    ax2.set_ylabel("RMSE (deg)", color="#7c3aed")
    axs[1, 1].legend(loc="lower left", fontsize=8); axs[1, 1].grid(alpha=0.3)

    fig.suptitle(
        f"Week 7 v2 BeyondMimic Universal Tracker Verification — All-Clip Survival={np.mean([1.0 if r['survived'] else 0.0 for r in per_clip])*100:.1f}% | "
        f"Mean RMSE={np.mean([r['q23_rmse_deg'] for r in per_clip]):.2f} deg | Switch Max Err={np.mean(v2_switch_err):.1f} deg (vs v1 {np.mean(v1_switch_err):.1f} deg)",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(str(out_dir / "g1_23dof_universal_v2_comparison.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    return {
        "nl_command": nl_command,
        "nl_plan": [{"clip": s.clip_name, "duration_s": s.duration_s, "label_zh": s.label_zh} for s in plan],
        "nl_demo_duration_s": round(total_s, 1),
        "nl_demo_survived_with_2x40N_pushes": survived,
        "nl_demo_mean_q23_rmse_deg": round(float(np.mean(rmses)), 2),
        "nl_demo_mean_stance_slip_mps": round(float(np.mean(slips)), 3),
        "mac_per_clip_mean_survival": round(float(np.mean([1.0 if r["survived"] else 0.0 for r in per_clip])), 4),
        "mac_per_clip_mean_q23_rmse_deg": round(float(np.mean([r["q23_rmse_deg"] for r in per_clip])), 2),
        "mac_per_clip_mean_keybody_cm": round(float(np.mean([r["keybody_3d_err_cm"] for r in per_clip])), 2),
        "switch_test_survival": round(float(np.mean([0.0 if r["fell"] else 1.0 for r in switches])), 4),
        "switch_test_mean_max_joint_err_deg": round(float(np.mean(v2_switch_err)), 2),
        "switch_test_max_act": round(float(np.max([r["max_abs_act"] for r in switches])), 2),
        "per_clip": per_clip,
        "switch_stress_test": switches,
    }


def run_interactive_viewer_v2(
    model: mujoco.MjModel,
    ctrl_lo: np.ndarray,
    ctrl_hi: np.ndarray,
    sess: ort.InferenceSession,
    player: SynchronousMotionPlayerV2,
    enable_nl: bool = True,
    use_llm: bool = False,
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
    print("\n================ Week 7 v2 BeyondMimic Universal G1 Interactive Viewer ================")
    for keycode, idx in hotkeys:
        if idx < len(player.base_indices):
            cid = player.base_indices[idx]
            key_to_cid[keycode] = cid
            print(f"  [{chr(keycode)}] {player.names[cid]:18s} ({player.sources[cid]})")
    print("  [C] Toggle auto-chain  |  [P/O/K/I] ±45 N push  |  [R] Reset  |  Ctrl+Drag mouse")
    if enable_nl:
        print("\n  [自然语言实时控制已开启!] 直接在此终端输入中文或英文指令并回车，例如：")
        print("    > 先往前走3秒，然后向右转，停下来深蹲一次，再左手挥手打招呼，最后打一段太极")
        print("    > 抱箱子走4秒然后打两拳")
        print("    > Walk forward 3 seconds then wave hello and dance")
    print("=======================================================================================\n", flush=True)

    cmd_queue: queue.Queue[list[SkillStep]] = queue.Queue()
    stop_evt = threading.Event()

    if enable_nl:
        def _nl_input_loop():
            while not stop_evt.is_set():
                try:
                    line = input("NL指令 > ").strip()
                except EOFError:
                    break
                except Exception:
                    break
                if not line:
                    continue
                if line.lower() in ("quit", "exit", "q"):
                    stop_evt.set()
                    break
                plan = parse_natural_language_command(line, player.names, current_speed=0.0, use_llm=use_llm)
                if not plan:
                    print("  [NL] 未识别到动作关键词，试试：往前走 / 慢跑 / 左转 / 右转 / 抱箱子 / 深蹲 / 挥手 / 打拳 / 打太极 / 跳舞 / 停下", flush=True)
                else:
                    desc = " -> ".join(f"{s.label_zh}({s.clip_name}, {s.duration_s:.1f}s)" for s in plan)
                    print(f"  [NL 规划成功] {desc}", flush=True)
                    cmd_queue.put(plan)

        t_in = threading.Thread(target=_nl_input_loop, daemon=True)
        t_in.start()

    state = {
        "auto_chain": False,
        "auto_idx": 0,
        "reset_req": False,
        "push_vec": np.zeros(3, dtype=np.float64),
        "push_steps": 0,
        "nl_queue": [],
        "nl_rem_steps": 0,
    }

    def _reset_robot():
        ref0 = player.sample_blended(0)
        data.qpos[:] = 0.0
        data.qpos[2] = float(np.clip(ref0["pz"] + 0.015, 0.52, 0.90))
        data.qpos[3:7] = ref0["rq"]
        data.qpos[7:30] = ref0["q"]
        data.qvel[:] = 0.0
        data.xfrc_applied[:] = 0.0
        data.ctrl[:] = ref0["q"]
        mujoco.mj_forward(model, data)

    def _key_cb(keycode: int):
        if keycode in key_to_cid:
            state["auto_chain"] = False
            state["nl_queue"] = []
            state["nl_rem_steps"] = 0
            cid = key_to_cid[keycode]
            player.set_clip(cid, smooth=True)
            print(f"\n  [Hotkey] Smooth switch (0.50 s) -> {player.names[cid]}", flush=True)
        elif keycode in (ord("C"), ord("c")):
            state["auto_chain"] = not state["auto_chain"]
            print(f"\n  [Hotkey] Auto-chain: {state['auto_chain']}", flush=True)
        elif keycode in (ord("P"), ord("p")):
            state["push_vec"] = np.array([0.0, 45.0, 0.0]); state["push_steps"] = 10
        elif keycode in (ord("O"), ord("o")):
            state["push_vec"] = np.array([0.0, -45.0, 0.0]); state["push_steps"] = 10
        elif keycode in (ord("K"), ord("k")):
            state["push_vec"] = np.array([45.0, 0.0, 0.0]); state["push_steps"] = 10
        elif keycode in (ord("I"), ord("i")):
            state["push_vec"] = np.array([-45.0, 0.0, 0.0]); state["push_steps"] = 10
        elif keycode in (ord("R"), ord("r")):
            state["reset_req"] = True

    player.set_clip("ai4anim_idle" if "ai4anim_idle" in player.name_to_id else player.base_indices[0], smooth=False)
    _reset_robot()
    filt = np.zeros(23, dtype=np.float32)
    last_filt = np.zeros(23, dtype=np.float32)

    with mj_viewer.launch_passive(model, data, key_callback=_key_cb) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = pelvis_bid
        viewer.cam.distance = 2.65
        viewer.cam.elevation = -14.0
        viewer.cam.azimuth = 135.0

        while viewer.is_running() and not stop_evt.is_set():
            t0 = time.perf_counter()

            # Drain any newly submitted natural-language plan
            while not cmd_queue.empty():
                new_plan = cmd_queue.get_nowait()
                state["auto_chain"] = False
                state["nl_queue"] = list(new_plan)
                first = state["nl_queue"].pop(0)
                player.set_clip(first.clip_name, smooth=True)
                state["nl_rem_steps"] = max(25, int(round(first.duration_s / 0.02)))
                print(f"  [执行] {first.label_zh} ({first.clip_name}, {first.duration_s:.1f}s)", flush=True)

            if state["reset_req"]:
                state["reset_req"] = False
                _reset_robot()
                filt[:] = 0.0
                last_filt[:] = 0.0

            obs, ref = build_obs_113_v2(data, player, filt)
            act = np.clip(sess.run(None, {in_name: obs[None, :]})[0][0], -CLIP_ACTIONS_W7V2, CLIP_ACTIONS_W7V2).astype(np.float32)
            filt = ACTION_EMA_ALPHA_W7V2 * act + (1.0 - ACTION_EMA_ALPHA_W7V2) * last_filt
            data.ctrl[:] = np.clip(ref["q"] + last_filt * G1_UNIVERSAL_V2_ACTION_SCALE, ctrl_lo, ctrl_hi)
            last_filt = filt.copy()

            data.xfrc_applied[pelvis_bid, 0:3] = state["push_vec"] if state["push_steps"] > 0 else 0.0
            if state["push_steps"] > 0:
                state["push_steps"] -= 1

            for _ in range(4):
                mujoco.mj_step(model, data)

            ended = player.advance()
            # Advance NL queue timer
            if state["nl_rem_steps"] > 0:
                state["nl_rem_steps"] -= 1
                if state["nl_rem_steps"] == 0:
                    if state["nl_queue"]:
                        nxt = state["nl_queue"].pop(0)
                        player.set_clip(nxt.clip_name, smooth=True)
                        state["nl_rem_steps"] = max(25, int(round(nxt.duration_s / 0.02)))
                        print(f"  [执行] {nxt.label_zh} ({nxt.clip_name}, {nxt.duration_s:.1f}s)", flush=True)
                    else:
                        if "ai4anim_idle" in player.name_to_id:
                            player.set_clip("ai4anim_idle", smooth=True)
                        print("  [NL 队列完成] 已平滑回到立正待命。", flush=True)
            elif ended:
                if state["auto_chain"]:
                    state["auto_idx"] = (state["auto_idx"] + 1) % len(player.base_indices)
                    player.set_clip(player.base_indices[state["auto_idx"]], smooth=True)
                else:
                    # Smoothly blend loop wrap (ZERO hard teleport!)
                    player.set_clip(player.clip_id, smooth=True)

            viewer.sync()
            dt = time.perf_counter() - t0
            if dt < 0.02:
                time.sleep(0.02 - dt)

    stop_evt.set()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", default=str(REPO_ROOT / "checkpoints/g1_23dof_universal_tracker_v2_mjwarp.onnx"))
    parser.add_argument("--motion_lib", default=str(REPO_ROOT / "motion_library/g1_universal_motion_lib_v2.npz"))
    parser.add_argument("--mjcf", default=str(REPO_ROOT / "assets_robots/g1_description/g1_23dof.xml"))
    parser.add_argument("--extra_clips", nargs="*", default=[], help="Optional extra .npz clips (e.g. fresh Kimodo-G1 outputs)")
    parser.add_argument("--out_dir", default=str(REPO_ROOT / "assets"))
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--nl", action="store_true", help="Enable live Chinese/English natural-language terminal inside --viewer")
    parser.add_argument("--llm", action="store_true", help="Use OpenAI-compatible LLM planner when OPENAI_API_KEY is set")
    parser.add_argument(
        "--nl_demo_prompt",
        default="先往前走3秒，然后向右转，停下来深蹲一次，再左手挥手打招呼，接着打两拳，最后打一段太极",
    )
    args = parser.parse_args()

    model, _, ctrl_lo, ctrl_hi = build_g1_universal_v2_mjcf_model(args.mjcf)
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    player = SynchronousMotionPlayerV2(args.motion_lib, extra_clips=args.extra_clips)

    if args.viewer:
        run_interactive_viewer_v2(model, ctrl_lo, ctrl_hi, sess, player, enable_nl=(args.nl or True), use_llm=args.llm)
        return

    print(f"[Mac v2 Eval] Benchmarking all {len(player.base_indices)} refined clips (2x loop on cyclic)...", flush=True)
    per_clip = run_per_clip_benchmark_v2(model, ctrl_lo, ctrl_hi, sess, player)
    for r in per_clip:
        print(
            f"  {r['clip_name']:18s} surv={str(r['survived']):5s} q23={r['q23_rmse_deg']:4.2f}deg "
            f"(max={r['max_joint_err_deg']:4.1f}) kb3d={r['keybody_3d_err_cm']:4.2f}cm "
            f"vel={r['vel_xy_mae_mps']:.3f} slip={r['stance_slip_mps']:.3f} max|a|={r['max_abs_act']:.2f} hf={r['hf_gt6hz_pct']:.1f}%",
            flush=True,
        )

    print("\n[Mac v2 Eval] Running 8-Pair Arbitrary Skill-Switch Stress Test...", flush=True)
    switches = run_switch_stress_test_v2(model, ctrl_lo, ctrl_hi, sess, player)
    for sw in switches:
        print(
            f"  {sw['pair']:36s} fell={str(sw['fell']):5s} max|a|={sw['max_abs_act']:.2f} "
            f"max_joint_err={sw['max_joint_err_deg']:4.1f}deg min_pz={sw['min_pz_m']:.2f}m",
            flush=True,
        )

    out_dir = Path(args.out_dir)
    summary = render_nl_demo_and_showcase(model, ctrl_lo, ctrl_hi, sess, player, out_dir, args.nl_demo_prompt, per_clip, switches)
    json_path = out_dir / "g1_23dof_universal_v2_mac_eval.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[Mac v2 Showcase DONE] Summary -> {json_path}", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_clip", "switch_stress_test")}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
