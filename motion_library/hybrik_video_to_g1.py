#!/usr/bin/env python3
"""
HybrIK Monocular RGB Video -> Unified Unitree G1 23-DoF Motion Retargeter.

Runs `jeffffffli/HybrIK` (HRNet-W48 + FasterRCNN person detector, headless, ZERO pytorch3d
dependency) on any monocular RGB human video (.mp4), extracts 3D SMPL 24-joint trajectories
(`pred_xyz_24_struct`), converts them into viewpoint-invariant pelvis-local MuJoCo coordinates,
analytically retargets all 23 Unitree G1 DoFs (12 legs + 1 waist + 10 arms), aligns ground
contact via MuJoCo 4.1 FK, and saves a GPU-ready 50 Hz Unified G1 Motion Clip (.npz).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from easydict import EasyDict as edict
from scipy.ndimage import gaussian_filter1d
from torchvision import transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from g1_motion_schema import (
    normalize_heading_and_build_clip,
    resample_clip_to_50hz,
    retarget_human_pose_to_g1_23dof,
    save_clip,
)

# SMPL 24-joint indices in HybrIK `pred_xyz_24_struct`
SMPL_IDX = {
    "pelvis": 0,
    "l_hip": 1, "r_hip": 2,
    "l_knee": 4, "r_knee": 5,
    "l_ankle": 7, "r_ankle": 8,
    "l_toe": 10, "r_toe": 11,
    "l_shoulder": 16, "r_shoulder": 17,
    "l_elbow": 18, "r_elbow": 19,
    "l_wrist": 20, "r_wrist": 21,
}


def _xyxy2xywh(bbox: np.ndarray) -> list[float]:
    x1, y1, x2, y2 = bbox
    return [float(0.5 * (x1 + x2)), float(0.5 * (y1 + y2)), float(x2 - x1), float(y2 - y1)]


def _pick_person_box(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, prev_box: np.ndarray | None) -> np.ndarray | None:
    keep = (labels == 1) & (scores > 0.5)
    if not np.any(keep):
        return prev_box
    cand = boxes[keep]
    if prev_box is None:
        areas = (cand[:, 2] - cand[:, 0]) * (cand[:, 3] - cand[:, 1])
        return cand[int(np.argmax(areas))]
    # Track highest IoU person across frames
    best_iou, best_b = -1.0, cand[0]
    for b in cand:
        ix1 = max(b[0], prev_box[0]); iy1 = max(b[1], prev_box[1])
        ix2 = min(b[2], prev_box[2]); iy2 = min(b[3], prev_box[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        a1 = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
        a2 = max(1e-6, (prev_box[2] - prev_box[0]) * (prev_box[3] - prev_box[1]))
        iou = inter / max(a1 + a2 - inter, 1e-6)
        if iou > best_iou:
            best_iou = iou
            best_b = b
    return best_b


def extract_hybrik_smpl_joints(
    hybrik_repo: str | Path,
    video_path: str | Path,
    ckpt_path: str | Path,
    cfg_rel: str = "configs/256x192_adam_lr1e-3-hrw48_cam_2x_w_pw3d_3dhp.yaml",
    max_seconds: float = 6.0,
    start_seconds: float = 0.0,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run headless HybrIK HRNet-W48 on a video and return (joints_24 [T, 24, 3], transl [T, 3], fps)."""
    hybrik_repo = Path(hybrik_repo).resolve()
    video_path = Path(video_path).resolve()
    ckpt_path = Path(ckpt_path).resolve()
    orig_cwd = os.getcwd()
    if str(hybrik_repo) not in sys.path:
        sys.path.insert(0, str(hybrik_repo))
    os.chdir(str(hybrik_repo))

    # Compatibility shim for NumPy >= 1.24 + legacy chumpy/smpl pickle
    for attr, val in [("bool", bool), ("int", int), ("float", float), ("complex", complex), ("object", object), ("str", str), ("unicode", str)]:
        if not hasattr(np, attr):
            setattr(np, attr, val)

    import types

    # Pure-NumPy chumpy shim for legacy SMPL .pkl unpickling on Python 3.11+ / NumPy 2.x
    if "chumpy" not in sys.modules:
        class _ChShim:
            def __setstate__(self, state):
                self.__dict__.update(state)
                if "x" in state:
                    self._arr = np.asarray(state["x"])
                elif "_x" in state:
                    self._arr = np.asarray(state["_x"])
                elif "a" in state:
                    self._arr = np.asarray(state["a"])
                else:
                    self._arr = next((np.asarray(v) for v in state.values() if isinstance(v, np.ndarray)), np.array(0.0))

            @property
            def r(self):
                return self._arr

            def __array__(self, dtype=None, copy=None):
                return np.asarray(self._arr, dtype=dtype)

            def __getattr__(self, name):
                return getattr(self._arr, name)

        _ch_pkg = types.ModuleType("chumpy")
        _ch_sub = types.ModuleType("chumpy.ch")
        _ch_re = types.ModuleType("chumpy.reordering")
        _ch_sub.Ch = _ChShim
        _ch_re.Select = _ChShim
        _ch_pkg.Ch = _ChShim
        _ch_pkg.ch = _ch_sub
        _ch_pkg.reordering = _ch_re
        sys.modules["chumpy"] = _ch_pkg
        sys.modules["chumpy.ch"] = _ch_sub
        sys.modules["chumpy.reordering"] = _ch_re

    # Pure-PyTorch shim for pytorch3d.transforms.rotation_conversions (imported eagerly by HybrIK SMPLX modules)
    if "pytorch3d" not in sys.modules:
        p3d = types.ModuleType("pytorch3d")
        p3d_tf = types.ModuleType("pytorch3d.transforms")
        p3d_rc = types.ModuleType("pytorch3d.transforms.rotation_conversions")

        def _aa_to_mat(aa: torch.Tensor) -> torch.Tensor:
            theta = torch.norm(aa, dim=-1, keepdim=True).clamp(min=1e-8)
            k = aa / theta
            kx, ky, kz = k.unbind(-1)
            z = torch.zeros_like(kx)
            K = torch.stack([z, -kz, ky, kz, z, -kx, -ky, kx, z], dim=-1).reshape(*aa.shape[:-1], 3, 3)
            I = torch.eye(3, device=aa.device, dtype=aa.dtype).expand_as(K)
            s = torch.sin(theta).unsqueeze(-1)
            c = torch.cos(theta).unsqueeze(-1)
            return I + s * K + (1.0 - c) * (K @ K)

        def _mat_to_aa(R: torch.Tensor) -> torch.Tensor:
            tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
            cos_t = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            theta = torch.acos(cos_t)
            rx = R[..., 2, 1] - R[..., 1, 2]
            ry = R[..., 0, 2] - R[..., 2, 0]
            rz = R[..., 1, 0] - R[..., 0, 1]
            v = torch.stack([rx, ry, rz], dim=-1)
            denom = (2.0 * torch.sin(theta)).unsqueeze(-1).clamp(min=1e-6)
            return v * (theta.unsqueeze(-1) / denom)

        def _r6d_to_mat(d6: torch.Tensor) -> torch.Tensor:
            a1, a2 = d6[..., :3], d6[..., 3:6]
            b1 = torch.nn.functional.normalize(a1, dim=-1)
            b2 = torch.nn.functional.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
            b3 = torch.cross(b1, b2, dim=-1)
            return torch.stack((b1, b2, b3), dim=-2)

        p3d_rc.axis_angle_to_matrix = _aa_to_mat
        p3d_rc.matrix_to_axis_angle = _mat_to_aa
        p3d_rc.rotation_6d_to_matrix = _r6d_to_mat
        p3d_rc.matrix_to_rotation_6d = lambda m: m[..., :2, :].reshape(*m.shape[:-2], 6)
        p3d_rc.matrix_to_quaternion = lambda m: torch.zeros((*m.shape[:-2], 4), device=m.device, dtype=m.dtype)
        p3d_rc.quaternion_to_matrix = lambda q: torch.eye(3, device=q.device, dtype=q.dtype).expand(*q.shape[:-1], 3, 3)
        p3d_rc.euler_angles_to_matrix = lambda e, c: _aa_to_mat(e)
        p3d_rc.matrix_to_euler_angles = lambda m, c: _mat_to_aa(m)
        p3d_tf.rotation_conversions = p3d_rc
        for k, v in p3d_rc.__dict__.items():
            if not k.startswith("_"):
                setattr(p3d_tf, k, v)
        p3d.transforms = p3d_tf
        sys.modules["pytorch3d"] = p3d
        sys.modules["pytorch3d.transforms"] = p3d_tf
        sys.modules["pytorch3d.transforms.rotation_conversions"] = p3d_rc

    from hybrik.models import builder
    from hybrik.utils.config import update_config
    # Pre-register empty hybrik.utils.presets package so relative imports work without triggering presets/__init__.py's SMPLX file load
    import hybrik.utils  # noqa: F401
    if "hybrik.utils.presets" not in sys.modules:
        _presets_pkg = types.ModuleType("hybrik.utils.presets")
        _presets_pkg.__path__ = [str(hybrik_repo / "hybrik/utils/presets")]
        _presets_pkg.__package__ = "hybrik.utils.presets"
        sys.modules["hybrik.utils.presets"] = _presets_pkg
    from hybrik.utils.presets.simple_transform_3d_smpl_cam import SimpleTransform3DSMPLCam

    cfg = update_config(cfg_rel)
    bbox_3d_shape = [item * 1e-3 for item in getattr(cfg.MODEL, "BBOX_3D_SHAPE", (2000, 2000, 2000))]
    dummy_set = edict({"joint_pairs_17": None, "joint_pairs_24": None, "joint_pairs_29": None, "bbox_3d_shape": bbox_3d_shape})
    transformation = SimpleTransform3DSMPLCam(
        dummy_set, scale_factor=cfg.DATASET.SCALE_FACTOR, color_factor=cfg.DATASET.COLOR_FACTOR,
        occlusion=cfg.DATASET.OCCLUSION, input_size=cfg.MODEL.IMAGE_SIZE, output_size=cfg.MODEL.HEATMAP_SIZE,
        depth_dim=cfg.MODEL.EXTRA.DEPTH_DIM, bbox_3d_shape=bbox_3d_shape, rot=cfg.DATASET.ROT_FACTOR,
        sigma=cfg.MODEL.EXTRA.SIGMA, train=False, add_dpg=False, loss_type=cfg.LOSS["TYPE"],
    )

    det_model = fasterrcnn_resnet50_fpn(weights="DEFAULT").to(device).eval()
    hybrik_model = builder.build_sppe(cfg.MODEL)
    state_dict = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if "model" in state_dict:
        state_dict = state_dict["model"]
    hybrik_model.load_state_dict(state_dict, strict=False)
    hybrik_model.to(device).eval()

    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Failed to open video: {video_path}"
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_f = int(round(start_seconds * fps))
    max_f = min(total_frames, start_f + int(round(max_seconds * fps)))
    if start_f > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    det_tf = T.Compose([T.ToTensor()])
    prev_box = None
    joints_list, transl_list = [], []

    print(f"[HybrIK] Processing {Path(video_path).name}: frames [{start_f}..{max_f}) @ {fps:.1f} FPS on {device}...", flush=True)
    with torch.inference_mode():
        for fi in range(start_f, max_f):
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            det_out = det_model([det_tf(rgb).to(device)])[0]
            box = _pick_person_box(
                det_out["boxes"].cpu().numpy(),
                det_out["scores"].cpu().numpy(),
                det_out["labels"].cpu().numpy(),
                prev_box,
            )
            if box is None:
                continue
            prev_box = box
            pose_input, bbox, img_center = transformation.test_transform(rgb, box)
            pose_input = pose_input.to(device)[None, :, :, :]
            pose_out = hybrik_model(
                pose_input, flip_test=True,
                bboxes=torch.from_numpy(np.array(bbox)).to(device).unsqueeze(0).float(),
                img_center=torch.from_numpy(img_center).to(device).unsqueeze(0).float(),
            )
            xyz24 = pose_out.pred_xyz_jts_24_struct.reshape(24, 3).cpu().numpy() * 2.2
            transl = pose_out.transl.reshape(3).cpu().numpy()
            joints_list.append(xyz24)
            transl_list.append(transl)

    cap.release()
    os.chdir(orig_cwd)
    assert len(joints_list) >= 15, f"Too few detected person frames ({len(joints_list)}) in {video_path}"
    return np.stack(joints_list, axis=0).astype(np.float64), np.stack(transl_list, axis=0).astype(np.float64), fps


def retarget_hybrik_smpl_to_g1(
    joints_24: np.ndarray,
    transl: np.ndarray,
    src_fps: float,
    mjcf_path: str | Path,
    clip_name: str,
    text_prompt: str,
    in_place: bool = True,
) -> dict[str, Any]:
    """Convert HybrIK camera-frame SMPL 24-joints into a Unified Unitree G1 23-DoF 50 Hz clip."""
    T_src = len(joints_24)
    # Smooth raw monocular 3D predictions slightly to eliminate single-frame detector jitter
    j_smooth = gaussian_filter1d(joints_24, sigma=1.4, axis=0, mode="nearest")
    tr_smooth = gaussian_filter1d(transl, sigma=2.0, axis=0, mode="nearest")

    # HybrIK camera frame: +X right, +Y down, +Z depth away. World up = [0, -1, 0].
    e_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    q_raw = np.zeros((T_src, 23), dtype=np.float32)
    rp_raw = np.zeros((T_src, 3), dtype=np.float32)
    rq_raw = np.zeros((T_src, 4), dtype=np.float32)

    yaws = np.zeros(T_src, dtype=np.float64)
    for t in range(T_src):
        j = j_smooth[t]
        v_left_h = 0.5 * ((j[SMPL_IDX["l_hip"]] - j[SMPL_IDX["r_hip"]]) +
                          (j[SMPL_IDX["l_shoulder"]] - j[SMPL_IDX["r_shoulder"]]))
        v_left_h = v_left_h - np.dot(v_left_h, e_up) * e_up
        n_l = float(np.linalg.norm(v_left_h))
        e_left = v_left_h / n_l if n_l > 1e-5 else np.array([1.0, 0.0, 0.0])
        # Right-handed MuJoCo frame: e_fwd = e_left x e_up
        e_fwd = np.cross(e_left, e_up)
        e_fwd /= max(float(np.linalg.norm(e_fwd)), 1e-6)
        # Re-orthogonalize e_left
        e_left = np.cross(e_up, e_fwd)
        yaws[t] = math.atan2(e_fwd[0], -e_fwd[2])

        # Project all joints relative to pelvis into (e_fwd, e_left, e_up)
        rel = j - j[SMPL_IDX["pelvis"]]
        R_cam_to_loc = np.stack([e_fwd, e_left, e_up], axis=0)  # (3, 3)
        pts_loc = {k: (R_cam_to_loc @ rel[v]) for k, v in SMPL_IDX.items()}
        q_raw[t] = retarget_human_pose_to_g1_23dof(pts_loc)

        # Estimate pelvis height from ankle-to-pelvis vertical span scaled to G1 (~0.75 m standing)
        ankle_z = min(pts_loc["l_ankle"][2], pts_loc["r_ankle"][2])
        pelvis_h = float(np.clip(-ankle_z * 0.85 + 0.04, 0.58, 0.80))
        if in_place:
            rp_raw[t] = [0.0, 0.0, pelvis_h]
        else:
            # Map camera horizontal translation (x, -z) gently scaled to G1
            rp_raw[t] = [-tr_smooth[t, 2] * 0.65, -tr_smooth[t, 0] * 0.65, pelvis_h]

    # Smooth heading yaw
    yaws_u = gaussian_filter1d(np.unwrap(yaws), sigma=2.5, mode="nearest")
    yaws_rel = yaws_u - yaws_u[0]
    if in_place:
        # Keep mild natural body turn (clamped +/-35 deg) without camera-projection drift
        yaws_rel = np.clip(0.5 * yaws_rel, -0.60, 0.60)
    for t in range(T_src):
        rq_raw[t] = [math.cos(0.5 * yaws_rel[t]), 0.0, 0.0, math.sin(0.5 * yaws_rel[t])]

    # Zero-center hip_roll & ankle_roll gently so feet stay safely spaced
    for jr in (1, 5, 7, 11):
        q_raw[:, jr] -= float(np.mean(q_raw[:, jr])) * 0.5

    q50, rp50, rq50 = resample_clip_to_50hz(q_raw, rp_raw, rq_raw, src_fps=src_fps, dst_fps=50.0, smooth_sigma=1.5)
    return normalize_heading_and_build_clip(
        q_ref=q50,
        root_pos=rp50,
        root_quat_wxyz=rq50,
        mjcf_path=mjcf_path,
        clip_name=clip_name,
        source="jeffffffli/HybrIK (HRNet-W48 video->3D SMPL->G1)",
        text_prompt=text_prompt,
        is_cyclic=False,
        fps=50.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert monocular RGB human video to Unitree G1 23-DoF via HybrIK.")
    parser.add_argument("--hybrik-repo", required=True, help="Path to cloned jeffffffli/HybrIK repo (with model_files/).")
    parser.add_argument("--video", required=True, help="Input human video (.mp4).")
    parser.add_argument("--ckpt", required=True, help="Path to hybrik_hrnet.pth checkpoint.")
    parser.add_argument("--mjcf", required=True, help="Path to g1_23dof.xml.")
    parser.add_argument("--out-npz", required=True, help="Output 50 Hz Unified G1 23-DoF .npz clip path.")
    parser.add_argument("--name", default="hybrik_video", help="Clip name.")
    parser.add_argument("--prompt", default="A person performs a motion learned from video.", help="Text description.")
    parser.add_argument("--start-s", type=float, default=0.0)
    parser.add_argument("--max-s", type=float, default=5.0)
    parser.add_argument("--in-place", action="store_true", default=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    j24, transl, fps = extract_hybrik_smpl_joints(
        args.hybrik_repo, args.video, args.ckpt,
        max_seconds=args.max_s, start_seconds=args.start_s, device=args.device,
    )
    clip = retarget_hybrik_smpl_to_g1(
        j24, transl, fps, args.mjcf, args.name, args.prompt, in_place=args.in_place
    )
    save_clip(clip, args.out_npz)
    print(
        f"[HybrIK->G1 OK] {args.out_npz} | T={len(clip['q_ref'])} ({len(clip['q_ref'])/50:.1f}s) | "
        f"pelvis_z={clip['fk_pelvis_z_mean_m']:.3f}m | foot_z_max={clip['fk_foot_z_max_cm']:.1f}cm | "
        f"L_arm_range=[{np.rad2deg(clip['q_ref'][:,13].min()):+.0f},{np.rad2deg(clip['q_ref'][:,13].max()):+.0f}]°",
        flush=True,
    )


if __name__ == "__main__":
    main()
