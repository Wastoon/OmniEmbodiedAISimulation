#!/usr/bin/env python3
"""
NVIDIA Kimodo-G1 -> Unitree G1 23-DoF Text-to-Motion Generator Tool.

Wraps `nv-tlabs/kimodo` (`nvidia/Kimodo-G1-RP-v1`, 700-hour mocap diffusion model
natively trained on the Unitree G1 skeleton) as a headless CLI/library tool that
generates arbitrary natural-language Unitree G1 whole-body motions, maps Kimodo's
29-DoF MuJoCo qpos cleanly into our Unified G1 23-DoF 50 Hz Motion Schema (.npz),
and performs MuJoCo 4.1 FK ground alignment & contact extraction.
"""

from __future__ import annotations

import argparse
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from g1_motion_schema import (
    G1_23DOF_NAMES,
    normalize_heading_and_build_clip,
    resample_clip_to_50hz,
    save_clip,
)

DEFAULT_PROMPTS: list[tuple[str, str, float, bool]] = [
    ("kimodo_walk", "A person walks forward at a steady natural pace.", 4.5, False),
    ("kimodo_jog", "A person jogs forward smoothly at a moderate running pace.", 4.0, False),
    ("kimodo_turn_left", "A person walks forward and smoothly turns to the left.", 4.5, False),
    ("kimodo_squat", "A person stands, bends down into a squat, and stands back up.", 4.5, False),
    ("kimodo_wave", "A person stands in place and waves hello happily with their right hand.", 4.0, False),
    ("kimodo_carry_box", "A person walks forward carrying a medium box in front of their chest with both hands.", 4.5, False),
    ("kimodo_boxing", "A person stands in an athletic stance and throws two light punches forward.", 4.0, False),
]


def _extract_kimodo_29dof_to_23dof_indices(xml_path: str) -> list[int]:
    """Map Kimodo's g1.xml 29 hinge joints -> our exact 23-DoF G1 MJCF joint order by name."""
    tree = ET.parse(xml_path)
    hinge_joints = tree.getroot().find("worldbody").findall(".//joint")
    names_29 = [j.get("name") for j in hinge_joints]
    indices = []
    for target_name in G1_23DOF_NAMES:
        if target_name not in names_29:
            raise ValueError(f"Joint '{target_name}' missing from Kimodo G1 xml ({names_29})")
        indices.append(names_29.index(target_name))
    return indices


def generate_kimodo_g1_clips(
    kimodo_repo: str | Path,
    mjcf_path: str | Path,
    out_dir: str | Path,
    prompts: list[tuple[str, str, float, bool]] | None = None,
    model_name: str = "Kimodo-G1-RP-v1",
    diffusion_steps: int = 50,
    seed: int = 42,
    device: str = "cuda",
) -> list[dict[str, Any]]:
    kimodo_repo = Path(kimodo_repo)
    if str(kimodo_repo) not in sys.path:
        sys.path.insert(0, str(kimodo_repo))

    from peft import PeftModel
    from transformers import AutoTokenizer
    from kimodo.exports.mujoco import MujocoQposConverter
    from kimodo.model import load_model
    from kimodo.model.llm2vec.llm2vec import LLM2Vec
    from kimodo.model.llm2vec.models.bidirectional_llama import LlamaBiModel

    prompts = prompts or DEFAULT_PROMPTS
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("TEXT_ENCODER_MODE", "local")
    # V100 sm_70 lacks native bf16 hardware acceleration; fp16 uses ~16 GB VRAM and runs natively on Tensor Cores.
    te_dtype = torch.float16 if (device.startswith("cuda") and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8) else torch.bfloat16
    base_repo = os.environ.get("LLAMA3_UNGATED_BASE", "NousResearch/Meta-Llama-3-8B-Instruct")
    mntp_repo = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp"
    sup_repo = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised"
    cache_dir = os.environ.get("HUGGINGFACE_CACHE_DIR")

    print(f"[Kimodo-G1] Loading LLM2Vec text encoder ({base_repo} + McGill-NLP MNTP+Supervised LoRAs, dtype={te_dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(mntp_repo, cache_dir=cache_dir)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    te_model = LlamaBiModel.from_pretrained(base_repo, torch_dtype=te_dtype, cache_dir=cache_dir)
    te_model = PeftModel.from_pretrained(te_model, mntp_repo, cache_dir=cache_dir)
    te_model = te_model.merge_and_unload()
    te_model = PeftModel.from_pretrained(te_model, sup_repo, cache_dir=cache_dir)
    te_model = te_model.merge_and_unload()
    # Preserve exact Meta-Llama-3 chat template detection inside LLM2Vec.prepare_for_tokenization()
    te_model.config._name_or_path = "meta-llama/Meta-Llama-3-8B-Instruct"
    te_device = os.environ.get("TEXT_ENCODER_DEVICE", device)
    te_model = te_model.to(te_device).eval()
    for p in te_model.parameters():
        p.requires_grad = False

    l2v = LLM2Vec(model=te_model, tokenizer=tokenizer, pooling_mode="mean", max_length=512)

    class _KimodoLLM2VecAdapter:
        def __init__(self, inner_l2v, dev):
            self.model = inner_l2v
            self._device = dev
            self.llm_dim = 4096

        def to(self, dev):
            self.model = self.model.to(dev)
            self._device = str(dev)
            return self

        def eval(self):
            self.model.eval()
            return self

        def __call__(self, text):
            is_str = isinstance(text, str)
            texts = [text] if is_str else list(text)
            with torch.no_grad():
                enc = self.model.encode(texts, batch_size=1, show_progress_bar=False, device=self._device)
            enc = enc[:, None]
            lengths = np.ones(len(enc), dtype=int).tolist()
            if is_str:
                enc = enc[0]
                lengths = lengths[0]
            return torch.as_tensor(enc, dtype=torch.float32, device=self._device), lengths

    text_encoder = _KimodoLLM2VecAdapter(l2v, te_device)
    print(f"[Kimodo-G1] Loading diffusion model {model_name} on {device}...", flush=True)
    model = load_model(modelname=model_name, device=device, text_encoder=text_encoder)

    converter = MujocoQposConverter(model.skeleton)
    idx_29_to_23 = _extract_kimodo_29dof_to_23dof_indices(converter.xml_path)
    src_fps = float(model.fps)
    print(f"[Kimodo-G1] Loaded! src_fps={src_fps}, mapped 29->23 joints cleanly.", flush=True)

    clips: list[dict[str, Any]] = []

    for idx_p, (clip_name, prompt, duration_s, is_cyclic) in enumerate(prompts):
        num_frames = max(30, int(round(duration_s * src_fps)))
        print(f"  -> Generating '{clip_name}' ({duration_s:.1f}s, {num_frames}f @ {src_fps:.0f}Hz): \"{prompt}\"", flush=True)
        torch.manual_seed(seed + idx_p)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + idx_p)
        with torch.inference_mode():
            out = model(
                prompts=[prompt],
                num_frames=[num_frames],
                num_samples=1,
                num_denoising_steps=diffusion_steps,
                post_processing=False,
                return_numpy=True,
            )
        # Convert Kimodo G1 output -> MuJoCo qpos (1, T, 36): [root_xyz(3), root_wxyz(4), q_29(29)]
        qpos_36 = converter.dict_to_qpos(out, root_quat_w_first=True, numpy=True, mujoco_rest_zero=False)
        if qpos_36.ndim == 3:
            qpos_36 = qpos_36[0]

        root_pos_src = qpos_36[:, 0:3]
        root_quat_src = qpos_36[:, 3:7]
        q23_src = qpos_36[:, 7:][:, idx_29_to_23]

        q50, rp50, rq50 = resample_clip_to_50hz(
            q23_src, root_pos_src, root_quat_src, src_fps=src_fps, dst_fps=50.0, smooth_sigma=0.8
        )
        clip = normalize_heading_and_build_clip(
            q_ref=q50,
            root_pos=rp50,
            root_quat_wxyz=rq50,
            mjcf_path=mjcf_path,
            clip_name=clip_name,
            source=f"nvidia/{model_name}",
            text_prompt=prompt,
            is_cyclic=is_cyclic,
            fps=50.0,
        )
        save_clip(clip, out_dir / f"{clip_name}.npz")
        vx_mean = float(np.mean(clip["root_lin_vel_local"][:, 0]))
        wz_abs = float(np.max(np.abs(clip["root_ang_vel_local"][:, 2])))
        print(
            f"     [OK] {clip_name}.npz | T={len(q50)} ({len(q50)/50:.1f}s) | "
            f"vx_mean={vx_mean:+.2f} m/s | wz_max={wz_abs:.2f} rad/s | "
            f"pelvis_z={clip['fk_pelvis_z_mean_m']:.3f}m | foot_z_max={clip['fk_foot_z_max_cm']:.1f}cm",
            flush=True,
        )
        clips.append(clip)

    return clips


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Unitree G1 23-DoF motions using NVIDIA Kimodo-G1-RP-v1.")
    parser.add_argument("--kimodo-repo", required=True, help="Path to cloned nv-tlabs/kimodo repo.")
    parser.add_argument("--mjcf", required=True, help="Path to g1_23dof.xml for MuJoCo FK alignment.")
    parser.add_argument("--out-dir", required=True, help="Directory to save generated 50 Hz .npz clips.")
    parser.add_argument("--model", default="Kimodo-G1-RP-v1", help="Kimodo model name (default: Kimodo-G1-RP-v1).")
    parser.add_argument("--steps", type=int, default=50, help="Denoising steps (default: 50).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prompt", default=None, help="Optional single custom prompt (overrides default batch).")
    parser.add_argument("--name", default="kimodo_custom", help="Clip name for --prompt.")
    parser.add_argument("--duration", type=float, default=4.5, help="Duration (s) for --prompt.")
    args = parser.parse_args()

    prompts = [(args.name, args.prompt, args.duration, False)] if args.prompt else None
    generate_kimodo_g1_clips(
        kimodo_repo=args.kimodo_repo,
        mjcf_path=args.mjcf,
        out_dir=args.out_dir,
        prompts=prompts,
        model_name=args.model,
        diffusion_steps=args.steps,
        seed=args.seed,
        device=args.device,
    )


if __name__ == "__main__":
    main()
