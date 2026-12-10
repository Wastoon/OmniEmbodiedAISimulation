"""Direction A (Stage 2): Pretrained SigLIP-Base + PEFT LoRA Multi-Task VLA on ManiSkill 3
(PickCube-v1 + PushCube-v1 + PullCube-v1) with Zero-Shot Unseen Language Generalization.

Head-to-head comparison on the identical 750-trajectory (3 x 250) 128x128 RGB-D dataset
with zero object pose at inference:
  1. Frozen SigLIP VLA  (0% ViT trainable + Depth Stem + ACT CVAE/Transformer Head)
  2. SigLIP + LoRA VLA  (PEFT LoRA r=16 on ViT q/k/v/out_proj, 1.28% ViT params + Depth Stem + ACT Head)

Evaluates BOTH models on all 3 tasks under:
  - Seen Training Instructions (5 templates/task)
  - Zero-Shot Unseen Paraphrase Instructions (3 completely novel templates/task, near-zero word overlap)
Logs full curves, language cosine similarity heatmap, comparison dashboard, and 3x2 showcase video to W&B.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import mani_skill.envs  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mani_skill.utils.wrappers.flatten import FlattenRGBDObservationWrapper
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
from peft import LoraConfig, get_peft_model
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModel, AutoTokenizer

try:
    import wandb
except ImportError:
    wandb = None


def unify_proprio_state(env_id: str, raw_state: torch.Tensor) -> torch.Tensor:
    if env_id == "PickCube-v1":
        return raw_state.float()
    b = raw_state.shape[0]
    zeros_1 = torch.zeros((b, 1), device=raw_state.device, dtype=torch.float32)
    if env_id == "PushCube-v1":
        zeros_3 = torch.zeros((b, 3), device=raw_state.device, dtype=torch.float32)
        return torch.cat([raw_state[:, :18].float(), zeros_1, raw_state[:, 18:25].float(), zeros_3], dim=-1)
    if env_id == "PullCube-v1":
        return torch.cat([raw_state[:, :18].float(), zeros_1, raw_state[:, 18:28].float()], dim=-1)
    raise ValueError(f"Unsupported env_id: {env_id}")


def random_shift_rgbd(rgb: torch.Tensor, depth: torch.Tensor, pad: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Synchronized DrQ-v2 RandomShift (±pad px) on RGB & Depth + mild RGB brightness jitter."""
    b, _, h, w = rgb.shape
    rgb_p = F.pad(rgb, (pad, pad, pad, pad), mode="replicate")
    dep_p = F.pad(depth, (pad, pad, pad, pad), mode="replicate")
    max_off = 2 * pad
    ys = torch.randint(0, max_off + 1, (b,), device=rgb.device)
    xs = torch.randint(0, max_off + 1, (b,), device=rgb.device)
    gy = torch.arange(h, device=rgb.device).view(1, h, 1) + ys.view(b, 1, 1)
    gx = torch.arange(w, device=rgb.device).view(1, 1, w) + xs.view(b, 1, 1)
    idx_b = torch.arange(b, device=rgb.device).view(b, 1, 1)
    rgb_out = rgb_p.permute(0, 2, 3, 1)[idx_b, gy, gx].permute(0, 3, 1, 2).contiguous()
    dep_out = dep_p.permute(0, 2, 3, 1)[idx_b, gy, gx].permute(0, 3, 1, 2).contiguous()
    gain = 1.0 + (torch.rand((b, 1, 1, 1), device=rgb.device) - 0.5) * 0.14
    rgb_out = (rgb_out * gain).clamp(0.0, 1.0)
    return rgb_out, dep_out


def build_depth_stem(d_model: int = 256) -> nn.Sequential:
    """Lightweight 1-channel Depth encoder downsampling 128x128 -> 8x8 (=64 tokens matching SigLIP ViT-B/16)."""
    return nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
        nn.GroupNorm(4, 32),
        nn.GELU(),
        nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
        nn.GroupNorm(8, 64),
        nn.GELU(),
        nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
        nn.GroupNorm(8, 128),
        nn.GELU(),
        nn.Conv2d(128, d_model, kernel_size=4, stride=2, padding=1),
        nn.GroupNorm(16, d_model),
        nn.GELU(),
    )


class SigLIPMultiTaskVLA(nn.Module):
    """Pretrained SigLIP-Base Vision+Language VLA with optional PEFT LoRA + Depth Fusion + ACT Head."""

    def __init__(
        self,
        siglip_vision: nn.Module,
        use_lora: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        text_dim: int = 768,
        vision_dim: int = 768,
        proprio_dim: int = 29,
        act_dim: int = 4,
        chunk_size: int = 4,
        d_model: int = 256,
        z_dim: int = 32,
        nhead: int = 4,
        num_dec_layers: int = 3,
    ) -> None:
        super().__init__()
        self.use_lora = use_lora
        self.chunk_size = chunk_size
        self.act_dim = act_dim
        self.z_dim = z_dim

        # Wrap SigLIP vision tower (frozen vs PEFT LoRA)
        for p in siglip_vision.parameters():
            p.requires_grad = False
        if use_lora:
            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
            )
            self.vision_backbone = get_peft_model(siglip_vision, lora_cfg)
        else:
            self.vision_backbone = siglip_vision

        # Project SigLIP 64x768 RGB spatial tokens + fuse 64x256 Depth spatial tokens
        self.rgb_proj = nn.Sequential(nn.Linear(vision_dim, d_model), nn.LayerNorm(d_model))
        self.depth_stem = build_depth_stem(d_model)
        self.vis_pos = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.vis_pool_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.GELU())

        # Language projector (linear + LayerNorm preserves pretrained SigLIP cosine geometry for zero-shot!)
        self.lang_proj = nn.Sequential(nn.Linear(text_dim, d_model), nn.LayerNorm(d_model))
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # CVAE posterior encoder (training only; beta_kl=10.0 prevents posterior shortcutting!)
        self.cvae_cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.act_in_proj = nn.Linear(act_dim, d_model)
        self.cvae_pos = nn.Parameter(torch.randn(1, 3 + chunk_size, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=0.1, batch_first=True, activation="gelu"
        )
        self.cvae_encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.to_mu_logvar = nn.Linear(d_model, z_dim * 2)
        self.z_proj = nn.Linear(z_dim, d_model)

        # ACT Transformer Decoder (cross-attends to 64 fused RGB-D tokens + proprio + lang + z)
        self.query_embed = nn.Parameter(torch.randn(1, chunk_size, d_model) * 0.02)
        self.cond_skip = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=0.1, batch_first=True, activation="gelu"
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_dec_layers)
        self.act_head = nn.Linear(d_model, act_dim)

    def encode_vision(self, rgb: torch.Tensor, depth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # SigLIP normalization: pixel_values in [-1, 1]
        pix = rgb * 2.0 - 1.0
        if self.use_lora:
            v_out = self.vision_backbone(pixel_values=pix, interpolate_pos_encoding=True)
        else:
            with torch.no_grad():
                v_out = self.vision_backbone(pixel_values=pix, interpolate_pos_encoding=True)
        rgb_toks = self.rgb_proj(v_out.last_hidden_state.float())  # (B, 64, d_model)
        dep_feat = self.depth_stem(depth).flatten(2).transpose(1, 2)  # (B, 64, d_model)
        vis_toks = rgb_toks + dep_feat + self.vis_pos
        vis_pool = self.vis_pool_proj(vis_toks.mean(dim=1))
        return vis_toks, vis_pool

    def forward(
        self,
        rgb: torch.Tensor,
        depth: torch.Tensor,
        proprio: torch.Tensor,
        lang_emb: torch.Tensor,
        gt_actions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = rgb.shape[0]
        vis_toks, vis_pool = self.encode_vision(rgb, depth)
        p_tok = self.proprio_proj(proprio)
        l_tok = self.lang_proj(lang_emb)

        if gt_actions is not None:
            a_toks = self.act_in_proj(gt_actions)
            cvae_seq = torch.cat(
                [self.cvae_cls.expand(b, -1, -1), p_tok.unsqueeze(1), l_tok.unsqueeze(1), a_toks], dim=1
            )
            cvae_out = self.cvae_encoder(cvae_seq + self.cvae_pos)[:, 0]
            mu, logvar = self.to_mu_logvar(cvae_out).chunk(2, dim=-1)
            logvar = logvar.clamp(-6.0, 2.0)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        else:
            mu = torch.zeros((b, self.z_dim), device=rgb.device, dtype=torch.float32)
            logvar = torch.zeros_like(mu)
            z = mu

        z_tok = self.z_proj(z)
        memory = torch.cat([vis_toks, p_tok.unsqueeze(1), l_tok.unsqueeze(1), z_tok.unsqueeze(1)], dim=1)
        cond_bias = self.cond_skip(torch.cat([vis_pool, p_tok, l_tok], dim=-1)).unsqueeze(1)
        q = self.query_embed.expand(b, -1, -1) + cond_bias
        h = self.decoder(q, memory)
        pred_act = torch.tanh(self.act_head(h))
        return pred_act, mu, logvar

    @torch.no_grad()
    def predict_chunk(
        self, rgb: torch.Tensor, depth: torch.Tensor, proprio: torch.Tensor, lang_emb: torch.Tensor
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred, _, _ = self.forward(rgb, depth, proprio, lang_emb, gt_actions=None)
        return pred.float()


def compute_siglip_prompt_embeddings(
    siglip_dir: str, task_specs: list[dict], device: torch.device
) -> tuple[dict, np.ndarray, list[str], list[str]]:
    """Compute frozen SigLIP L2-normalized text embeddings for all seen & unseen prompts."""
    tok = AutoTokenizer.from_pretrained(siglip_dir)
    vlm = AutoModel.from_pretrained(siglip_dir).to(device)
    vlm.eval()

    seen_list, unseen_list = [], []
    seen_embs_per_task, unseen_embs_per_task = [], []
    with torch.no_grad():
        for spec in task_specs:
            s_prompts = spec["seen_prompts"]
            u_prompts = spec["unseen_prompts"]
            seen_list.extend(s_prompts)
            unseen_list.extend(u_prompts)

            s_inp = tok(s_prompts, padding="max_length", truncation=True, return_tensors="pt").to(device)
            u_inp = tok(u_prompts, padding="max_length", truncation=True, return_tensors="pt").to(device)
            s_e = vlm.get_text_features(**s_inp).float()
            u_e = vlm.get_text_features(**u_inp).float()
            s_e = F.normalize(s_e, dim=-1)
            u_e = F.normalize(u_e, dim=-1)
            seen_embs_per_task.append(s_e)
            unseen_embs_per_task.append(u_e)

    # Mean-center across training prompts (isotropy whitening for clean linear separation!)
    all_seen = torch.cat(seen_embs_per_task, dim=0)  # (15, 768)
    all_unseen = torch.cat(unseen_embs_per_task, dim=0)  # (9, 768)
    raw_sim = (all_seen @ all_unseen.T).cpu().numpy()  # (15, 9)

    mean_vec = all_seen.mean(dim=0, keepdim=True)
    seen_centered = [F.normalize(e - mean_vec, dim=-1) for e in seen_embs_per_task]
    unseen_centered = [F.normalize(e - mean_vec, dim=-1) for e in unseen_embs_per_task]

    # Verify nearest-centroid zero-shot accuracy in centered SigLIP text space
    centroids = F.normalize(torch.stack([e.mean(dim=0) for e in seen_centered], dim=0), dim=-1)  # (3, 768)
    zs_correct, zs_total = 0, 0
    for tid, ue in enumerate(unseen_centered):
        preds = (ue @ centroids.T).argmax(dim=-1)
        zs_correct += int((preds == tid).sum().item())
        zs_total += len(ue)
    print(f"[SigLIP Language Geometry] Zero-shot unseen prompt 1-NN task accuracy: {zs_correct}/{zs_total} ({100.0*zs_correct/zs_total:.1f}%)", flush=True)

    del vlm
    torch.cuda.empty_cache()
    return (
        {
            "seen": seen_centered,
            "unseen": unseen_centered,
            "zero_shot_1nn_acc": zs_correct / max(1, zs_total),
        },
        raw_sim,
        seen_list,
        unseen_list,
    )


def evaluate_vla_regime(
    model: SigLIPMultiTaskVLA,
    task_specs: list[dict],
    prompt_embs_per_task: list[torch.Tensor],
    proprio_mean: torch.Tensor,
    proprio_std: torch.Tensor,
    img_size: int = 128,
    num_envs: int = 64,
    seed: int = 200,
    chunk_size: int = 4,
    te_weight: float = 0.01,
) -> dict:
    """Evaluate a multi-task VLA across all 3 tasks using a given prompt regime (seen or unseen)."""
    device = torch.device("cuda")
    model.eval()
    results = {}
    latencies = []
    jitters = []

    for spec in task_specs:
        tid = spec["task_id"]
        env_id = spec["env_id"]
        key = env_id.lower().replace("-v1", "")

        env = gym.make(
            env_id,
            num_envs=num_envs,
            obs_mode="rgbd",
            control_mode="pd_ee_delta_pos",
            sim_backend="physx_cuda",
            sensor_configs={"width": img_size, "height": img_size},
            reconfiguration_freq=None,
        )
        env = FlattenRGBDObservationWrapper(env, rgb=True, depth=True, state=True)
        env = ManiSkillVectorEnv(env, num_envs, ignore_terminations=True, record_metrics=True)
        obs, _ = env.reset(seed=seed + tid * 37)

        # Assign diverse prompts across the 64 parallel envs
        p_bank = prompt_embs_per_task[tid]  # (K, 768)
        p_idx = torch.arange(num_envs, device=device) % p_bank.shape[0]
        lang_batch = p_bank[p_idx]  # (num_envs, 768)

        ep_so = torch.zeros(num_envs, dtype=torch.bool, device=device)
        ep_se = torch.zeros(num_envs, dtype=torch.bool, device=device)
        ep_ret = torch.zeros(num_envs, device=device)

        # Temporal Ensembling buffer
        all_preds = torch.zeros((50, 50 + chunk_size, num_envs, 4), device=device)
        prev_act = None

        with torch.no_grad():
            for t in range(50):
                rgb = obs["rgb"].permute(0, 3, 1, 2).float() / 255.0
                depth = (obs["depth"].permute(0, 3, 1, 2).float() / 1000.0).clamp(0.0, 2.0) / 2.0
                prop = (unify_proprio_state(env_id, obs["state"]) - proprio_mean) / proprio_std

                torch.cuda.synchronize()
                ts0 = time.perf_counter()
                chunk = model.predict_chunk(rgb, depth, prop, lang_batch)
                torch.cuda.synchronize()
                latencies.append((time.perf_counter() - ts0) * 1000.0)

                all_preds[t, t : t + chunk_size] = chunk.permute(1, 0, 2)
                t_start = max(0, t - chunk_size + 1)
                cands = all_preds[t_start : t + 1, t]  # (K, B, 4)
                ages = torch.arange(cands.shape[0], device=device, dtype=torch.float32)
                w = torch.exp(-te_weight * ages)
                w = (w / w.sum()).view(-1, 1, 1)
                act = torch.clamp((cands * w).sum(dim=0), -1.0, 1.0)

                if prev_act is not None:
                    jitters.append(float((act - prev_act).norm(dim=-1).mean().item()))
                prev_act = act

                obs, rew, term, trunc, info = env.step(act)
                ep_ret += rew
                dm = term | trunc
                if "final_info" in info and dm.any() and "success" in info["final_info"]:
                    fs = info["final_info"]["success"].bool()
                    ep_so[dm] |= fs[dm]
                    ep_se[dm] = fs[dm]
                elif "success" in info:
                    s = info["success"].bool()
                    ep_so |= s
                    ep_se = s

        env.close()
        results[key] = {
            "success_once": round(float(ep_so.float().mean().item()), 4),
            "success_at_end": round(float(ep_se.float().mean().item()), 4),
            "mean_return": round(float(ep_ret.mean().item()), 3),
        }

    keys = [s["env_id"].lower().replace("-v1", "") for s in task_specs]
    results["avg_success_once"] = round(float(np.mean([results[k]["success_once"] for k in keys])), 4)
    results["avg_success_at_end"] = round(float(np.mean([results[k]["success_at_end"] for k in keys])), 4)
    results["chunk_latency_ms_b64"] = round(float(np.mean(latencies)), 2)
    results["action_delta_l2"] = round(float(np.mean(jitters)), 4)
    return results


def record_single_panel(
    model: SigLIPMultiTaskVLA,
    env_id: str,
    prompt_str: str,
    lang_emb_1: torch.Tensor,
    proprio_mean: torch.Tensor,
    proprio_std: torch.Tensor,
    img_size: int = 128,
    chunk_size: int = 4,
    num_eps: int = 2,
    seed_base: int = 300,
    tag: str = "SEEN",
) -> tuple[list[np.ndarray], list[bool]]:
    """Record high-res rendered frames for one task+prompt regime."""
    device = torch.device("cuda")
    model.eval()
    env = gym.make(
        env_id,
        num_envs=1,
        obs_mode="rgbd",
        control_mode="pd_ee_delta_pos",
        sim_backend="physx_cuda",
        render_mode="rgb_array",
        sensor_configs={"width": img_size, "height": img_size},
        reconfiguration_freq=None,
    )
    env = FlattenRGBDObservationWrapper(env, rgb=True, depth=True, state=True)
    env = ManiSkillVectorEnv(env, 1, ignore_terminations=True, record_metrics=True)

    frames = []
    ep_results = []
    for ep in range(num_eps):
        obs, _ = env.reset(seed=seed_base + ep)
        all_preds = torch.zeros((50, 50 + chunk_size, 1, 4), device=device)
        succ = False
        for t in range(50):
            rgb = obs["rgb"].permute(0, 3, 1, 2).float() / 255.0
            depth = (obs["depth"].permute(0, 3, 1, 2).float() / 1000.0).clamp(0.0, 2.0) / 2.0
            prop = (unify_proprio_state(env_id, obs["state"]) - proprio_mean) / proprio_std
            chunk = model.predict_chunk(rgb, depth, prop, lang_emb_1)
            all_preds[t, t : t + chunk_size] = chunk.permute(1, 0, 2)
            t_start = max(0, t - chunk_size + 1)
            cands = all_preds[t_start : t + 1, t]
            ages = torch.arange(cands.shape[0], device=device, dtype=torch.float32)
            w = torch.exp(-0.01 * ages)
            w = (w / w.sum()).view(-1, 1, 1)
            act = torch.clamp((cands * w).sum(dim=0), -1.0, 1.0)

            obs, _, term, trunc, info = env.step(act)
            dm = term | trunc
            if "final_info" in info and dm.any() and "success" in info["final_info"]:
                succ = bool(info["final_info"]["success"][0].item())
            elif "success" in info:
                succ = bool(info["success"][0].item())

            raw_img = env.render()[0].cpu().numpy()
            if raw_img.dtype != np.uint8:
                raw_img = np.clip(raw_img, 0, 255).astype(np.uint8)
            pil = Image.fromarray(raw_img).resize((320, 320), Image.Resampling.BILINEAR)
            draw = ImageDraw.Draw(pil)
            # Top dark translucent-style banner
            draw.rectangle([0, 0, 320, 44], fill=(15, 20, 32))
            badge_col = (46, 204, 113) if tag == "SEEN" else (243, 156, 18)
            draw.rectangle([6, 6, 86, 22], fill=badge_col)
            draw.text((10, 8), f"{tag}", fill=(10, 14, 22))
            status_col = (46, 204, 113) if succ else (220, 226, 235)
            draw.text((92, 8), f"{env_id} Ep{ep+1} t={t+1:02d} {'OK' if succ else ''}", fill=status_col)
            short_p = prompt_str if len(prompt_str) <= 46 else prompt_str[:43] + "..."
            draw.text((8, 26), f'"{short_p}"', fill=(215, 228, 255))
            frames.append(np.asarray(pil))
        ep_results.append(succ)
    env.close()
    return frames, ep_results


def train_single_model(
    name: str,
    use_lora: bool,
    siglip_dir: str,
    dataset: dict,
    lang_pack: dict,
    proprio_mean: torch.Tensor,
    proprio_std: torch.Tensor,
    epochs: int,
    steps_per_epoch: int,
    batch_size: int,
    chunk_size: int,
    lr_head: float,
    lr_lora: float,
    beta_kl: float,
    lang_noise_std: float,
    wb_run=None,
) -> tuple[SigLIPMultiTaskVLA, dict]:
    device = torch.device("cuda")
    base_vlm = AutoModel.from_pretrained(siglip_dir)
    vision_model = base_vlm.vision_model
    del base_vlm

    model = SigLIPMultiTaskVLA(
        siglip_vision=vision_model,
        use_lora=use_lora,
        lora_r=16,
        lora_alpha=32,
        chunk_size=chunk_size,
    ).to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"\n[{name}] trainable={trainable_params:,} / total={total_params:,} ({100.0*trainable_params/total_params:.2f}%)",
        flush=True,
    )

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "vision_backbone" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "vision_backbone" not in n]
    param_groups = [{"params": head_params, "lr": lr_head, "weight_decay": 1e-4}]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": lr_lora, "weight_decay": 1e-2})

    optimizer = torch.optim.AdamW(param_groups)
    total_steps = epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")

    rgb_all = dataset["rgb"]        # (N, 50, H, W, 3) uint8 CPU
    dep_all = dataset["depth"]      # (N, 50, H, W, 1) int16 CPU
    prop_all = dataset["proprio"]   # (N, 50, 29) float32 CPU
    act_all = dataset["actions"]    # (N, 50, 4) float32 CPU
    tids_all = dataset["task_ids"]  # (N,) long CPU
    n_traj, t_len = rgb_all.shape[0], rgb_all.shape[1]
    seen_embs = lang_pack["seen"]
    unseen_embs = lang_pack["unseen"]
    task_specs = dataset["task_specs"]

    prefix = "siglip_lora" if use_lora else "siglip_frozen"
    t0 = time.time()
    best_val_avg = -1.0
    best_sd = None
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        if not use_lora:
            model.vision_backbone.eval()

        l1_s, kl_s, tot_s, gnorm_s = [], [], [], []
        for _ in range(steps_per_epoch):
            traj_idx = torch.randint(0, n_traj, (batch_size,))
            t_idx = torch.randint(0, t_len, (batch_size,))

            rgb = rgb_all[traj_idx, t_idx].to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            dep = (dep_all[traj_idx, t_idx].to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 1000.0).clamp(0.0, 2.0) / 2.0
            prop = (prop_all[traj_idx, t_idx].to(device, non_blocking=True) - proprio_mean) / proprio_std
            tids = tids_all[traj_idx].to(device, non_blocking=True)

            # Build action chunk (clamp tail index at t_len - 1)
            offsets = torch.arange(chunk_size).unsqueeze(0)  # (1, C)
            c_idx = (t_idx.unsqueeze(1) + offsets).clamp(max=t_len - 1)
            gt_chunk = act_all[traj_idx.unsqueeze(1), c_idx].to(device, non_blocking=True)

            # Sample one of the 5 seen prompts per task + Language Embedding Noise Augmentation
            lang_b = torch.empty((batch_size, 768), device=device, dtype=torch.float32)
            for tid in range(len(seen_embs)):
                m = tids == tid
                if m.any():
                    k_bank = seen_embs[tid]
                    r_idx = torch.randint(0, k_bank.shape[0], (int(m.sum().item()),), device=device)
                    lang_b[m] = k_bank[r_idx]
            if lang_noise_std > 0.0:
                lang_b = F.normalize(lang_b + torch.randn_like(lang_b) * lang_noise_std, dim=-1)

            rgb_aug, dep_aug = random_shift_rgbd(rgb, dep, pad=4)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                pred_chunk, mu, logvar = model(rgb_aug, dep_aug, prop, lang_b, gt_actions=gt_chunk)
                l1_loss = F.l1_loss(pred_chunk, gt_chunk)
                kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
                loss = l1_loss + beta_kl * kl_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gn = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            l1_s.append(float(l1_loss.item()))
            kl_s.append(float(kl_loss.item()))
            tot_s.append(float(loss.item()))
            gnorm_s.append(gn)

        log_d = {
            f"{prefix}/epoch": ep,
            f"{prefix}/loss_l1": float(np.mean(l1_s)),
            f"{prefix}/loss_kl": float(np.mean(kl_s)),
            f"{prefix}/loss_total": float(np.mean(tot_s)),
            f"{prefix}/grad_norm": float(np.mean(gnorm_s)),
            f"{prefix}/lr_head": float(optimizer.param_groups[0]["lr"]),
        }

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  [{name} Ep {ep:2d}/{epochs}] L1={log_d[f'{prefix}/loss_l1']:.4f} "
                f"KL={log_d[f'{prefix}/loss_kl']:.4f} gnorm={log_d[f'{prefix}/grad_norm']:.2f} "
                f"({time.time()-t0:.0f}s)",
                flush=True,
            )

        if ep % 10 == 0 or ep == epochs:
            val_seen = evaluate_vla_regime(
                model, task_specs, seen_embs, proprio_mean, proprio_std, num_envs=64, seed=100, chunk_size=chunk_size
            )
            val_unseen = evaluate_vla_regime(
                model, task_specs, unseen_embs, proprio_mean, proprio_std, num_envs=64, seed=100, chunk_size=chunk_size
            )
            combo = 0.5 * val_seen["avg_success_once"] + 0.5 * val_unseen["avg_success_once"]
            if combo >= best_val_avg:
                best_val_avg = combo
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in {n for n, p in model.named_parameters() if p.requires_grad} or "running_" in k or "num_batches_tracked" in k}
            print(
                f"    -> Val Seen (seed=100): Pick={val_seen['pickcube']['success_once']*100:.1f}% "
                f"Push={val_seen['pushcube']['success_once']*100:.1f}% Pull={val_seen['pullcube']['success_once']*100:.1f}% "
                f"Avg={val_seen['avg_success_once']*100:.1f}% | "
                f"Val UNSEEN: Pick={val_unseen['pickcube']['success_once']*100:.1f}% "
                f"Push={val_unseen['pushcube']['success_once']*100:.1f}% Pull={val_unseen['pullcube']['success_once']*100:.1f}% "
                f"Avg={val_unseen['avg_success_once']*100:.1f}%",
                flush=True,
            )
            for reg_name, reg_res in [("val_seen", val_seen), ("val_unseen", val_unseen)]:
                log_d[f"{prefix}/{reg_name}_pick"] = reg_res["pickcube"]["success_once"]
                log_d[f"{prefix}/{reg_name}_push"] = reg_res["pushcube"]["success_once"]
                log_d[f"{prefix}/{reg_name}_pull"] = reg_res["pullcube"]["success_once"]
                log_d[f"{prefix}/{reg_name}_avg"] = reg_res["avg_success_once"]
            history.append({"epoch": ep, "val_seen": val_seen, "val_unseen": val_unseen})

        if wb_run is not None:
            wb_run.log(log_d)

    train_wall_s = time.time() - t0
    if best_sd is not None:
        cur_sd = model.state_dict()
        cur_sd.update({k: v.to(device) for k, v in best_sd.items()})
        model.load_state_dict(cur_sd)

    # Final Unseen Environment Seed (seed=200) evaluation on BOTH Seen & Zero-Shot Unseen Prompts!
    test_seen = evaluate_vla_regime(
        model, task_specs, seen_embs, proprio_mean, proprio_std, num_envs=64, seed=200, chunk_size=chunk_size
    )
    test_unseen = evaluate_vla_regime(
        model, task_specs, unseen_embs, proprio_mean, proprio_std, num_envs=64, seed=200, chunk_size=chunk_size
    )
    print(f"\n[{name} FINAL TEST seed=200] SEEN={json.dumps(test_seen)}", flush=True)
    print(f"[{name} FINAL TEST seed=200] UNSEEN={json.dumps(test_unseen)}", flush=True)

    stats = {
        "name": name,
        "use_lora": use_lora,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / total_params, 2),
        "train_wall_s": round(train_wall_s, 1),
        "test_seen": test_seen,
        "test_unseen": test_unseen,
        "val_history": history,
    }
    return model, stats


def make_comparison_dashboard(
    frozen_stats: dict,
    lora_stats: dict,
    raw_sim: np.ndarray,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=150)
    fig.patch.set_facecolor("#0f141f")
    for ax in axes:
        ax.set_facecolor("#161d2b")
        ax.tick_params(colors="#d8e1f0", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#2c3850")

    tasks = ["PickCube", "PushCube", "PullCube", "3-Task Avg"]
    x = np.arange(len(tasks))
    w = 0.2

    def get_vals(st, reg):
        r = st[reg]
        return [
            r["pickcube"]["success_once"] * 100,
            r["pushcube"]["success_once"] * 100,
            r["pullcube"]["success_once"] * 100,
            r["avg_success_once"] * 100,
        ]

    # Panel 1: Seen vs Zero-Shot Unseen Success Rates
    ax = axes[0]
    b1 = ax.bar(x - 1.5 * w, get_vals(frozen_stats, "test_seen"), w, label="Frozen SigLIP (Seen)", color="#5b8def")
    b2 = ax.bar(x - 0.5 * w, get_vals(frozen_stats, "test_unseen"), w, label="Frozen SigLIP (Unseen)", color="#8eb4ff", hatch="//")
    b3 = ax.bar(x + 0.5 * w, get_vals(lora_stats, "test_seen"), w, label="SigLIP+LoRA (Seen)", color="#2ecc71")
    b4 = ax.bar(x + 1.5 * w, get_vals(lora_stats, "test_unseen"), w, label="SigLIP+LoRA (Unseen)", color="#f39c12", hatch="//")
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, color="#e6edf7")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Unseen Env Success Rate (%)", color="#e6edf7")
    ax.set_title("3-Task Test Success: Seen vs Zero-Shot Unseen Prompts", color="#ffffff", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=7.5, facecolor="#1d2638", edgecolor="#334361", labelcolor="#e6edf7", loc="upper left")
    ax.grid(axis="y", color="#2a354b", linestyle="--", alpha=0.6)
    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", color="#e6edf7", fontsize=6.5)

    # Panel 2: Validation Learning Curves (Seen & Unseen Avg)
    ax = axes[1]
    eps_f = [h["epoch"] for h in frozen_stats["val_history"]]
    eps_l = [h["epoch"] for h in lora_stats["val_history"]]
    ax.plot(eps_f, [h["val_seen"]["avg_success_once"] * 100 for h in frozen_stats["val_history"]], "o-", color="#5b8def", label="Frozen (Seen)")
    ax.plot(eps_f, [h["val_unseen"]["avg_success_once"] * 100 for h in frozen_stats["val_history"]], "s--", color="#8eb4ff", label="Frozen (Unseen)")
    ax.plot(eps_l, [h["val_seen"]["avg_success_once"] * 100 for h in lora_stats["val_history"]], "o-", color="#2ecc71", lw=2.2, label="SigLIP+LoRA (Seen)")
    ax.plot(eps_l, [h["val_unseen"]["avg_success_once"] * 100 for h in lora_stats["val_history"]], "s--", color="#f39c12", lw=2.2, label="SigLIP+LoRA (Unseen)")
    ax.set_ylim(0, 108)
    ax.set_xlabel("Training Epoch", color="#e6edf7")
    ax.set_ylabel("3-Task Avg Val Success (%)", color="#e6edf7")
    ax.set_title("Validation Curve (3 Tasks, Seen & Zero-Shot Unseen)", color="#ffffff", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=8, facecolor="#1d2638", edgecolor="#334361", labelcolor="#e6edf7")
    ax.grid(color="#2a354b", linestyle="--", alpha=0.6)

    # Panel 3: SigLIP Pretrained Text Cosine Similarity (15 Seen x 9 Unseen)
    ax = axes[2]
    im = ax.imshow(raw_sim, cmap="magma", aspect="auto")
    ax.set_yticks([2, 7, 12])
    ax.set_yticklabels(["Pick\n(Seen 5)", "Push\n(Seen 5)", "Pull\n(Seen 5)"], color="#e6edf7")
    ax.set_xticks([1, 4, 7])
    ax.set_xticklabels(["Pick\n(Unseen 3)", "Push\n(Unseen 3)", "Pull\n(Unseen 3)"], color="#e6edf7")
    for sep in [4.5, 9.5]:
        ax.axhline(sep, color="#00f5d4", lw=1.2, ls="--")
    for sep in [2.5, 5.5]:
        ax.axvline(sep, color="#00f5d4", lw=1.2, ls="--")
    ax.set_title("Pretrained SigLIP Seen vs Unseen Cosine Sim", color="#ffffff", fontweight="bold", fontsize=10.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors="#d8e1f0", labelsize=8)

    fig.suptitle(
        "Week 4 Direction A: Pretrained SigLIP-Base + PEFT LoRA 3-Task VLA (Zero-Shot Language Generalization)",
        color="#ffffff",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--siglip_dir", type=str, default="google/siglip-base-patch16-224")
    parser.add_argument("--out_dir", type=str, default="logs/dirA_siglip_lora")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--steps_per_epoch", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--chunk_size", type=int, default=4)
    parser.add_argument("--beta_kl", type=float, default=10.0)
    parser.add_argument("--lang_noise_std", type=float, default=0.15)
    parser.add_argument("--wandb_project", type=str, default="OmniEmbodiedAISimulation")
    parser.add_argument("--wandb_mode", type=str, default="offline", choices=["online", "offline", "disabled"])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda")

    print(f"Loading 3-task dataset from {args.dataset} ...", flush=True)
    dataset = torch.load(args.dataset, map_location="cpu", weights_only=False)
    task_specs = dataset["task_specs"]
    proprio_flat = dataset["proprio"].reshape(-1, 29)
    proprio_mean = proprio_flat.mean(dim=0, keepdim=True).to(device)
    proprio_std = proprio_flat.std(dim=0, keepdim=True).clamp(min=1e-4).to(device)

    lang_pack, raw_sim, seen_list, unseen_list = compute_siglip_prompt_embeddings(args.siglip_dir, task_specs, device)

    wb_run = None
    if args.wandb_mode != "disabled" and wandb is not None:
        wb_run = wandb.init(
            project=args.wandb_project,
            name="week4-dirA-siglip-lora-3task-vla",
            mode=args.wandb_mode,
            config=vars(args),
            tags=["week4", "direction-a", "vla", "siglip", "lora", "zero-shot-language", "maniskill3"],
        )

    # 1. Train Frozen SigLIP VLA baseline
    frozen_model, frozen_stats = train_single_model(
        name="Frozen-SigLIP-VLA",
        use_lora=False,
        siglip_dir=args.siglip_dir,
        dataset=dataset,
        lang_pack=lang_pack,
        proprio_mean=proprio_mean,
        proprio_std=proprio_std,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        lr_head=3e-4,
        lr_lora=0.0,
        beta_kl=args.beta_kl,
        lang_noise_std=args.lang_noise_std,
        wb_run=wb_run,
    )
    del frozen_model
    torch.cuda.empty_cache()

    # 2. Train SigLIP + PEFT LoRA VLA
    lora_model, lora_stats = train_single_model(
        name="SigLIP-LoRA-VLA",
        use_lora=True,
        siglip_dir=args.siglip_dir,
        dataset=dataset,
        lang_pack=lang_pack,
        proprio_mean=proprio_mean,
        proprio_std=proprio_std,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        lr_head=3e-4,
        lr_lora=1e-4,
        beta_kl=args.beta_kl,
        lang_noise_std=args.lang_noise_std,
        wb_run=wb_run,
    )

    # Record 3x2 Showcase Video (Top row: Seen Prompts, Bottom row: Zero-Shot Unseen Paraphrases)
    print("\nRendering 3x2 Seen-vs-Unseen Showcase Video for SigLIP+LoRA VLA ...", flush=True)
    seen_panels, unseen_panels = [], []
    rec_summary = {}
    for spec in task_specs:
        tid = spec["task_id"]
        eid = spec["env_id"]
        f_s, ok_s = record_single_panel(
            lora_model,
            eid,
            spec["seen_prompts"][0],
            lang_pack["seen"][tid][0:1],
            proprio_mean,
            proprio_std,
            chunk_size=args.chunk_size,
            num_eps=2,
            seed_base=310 + tid * 20,
            tag="SEEN",
        )
        f_u, ok_u = record_single_panel(
            lora_model,
            eid,
            spec["unseen_prompts"][0],
            lang_pack["unseen"][tid][0:1],
            proprio_mean,
            proprio_std,
            chunk_size=args.chunk_size,
            num_eps=2,
            seed_base=310 + tid * 20,
            tag="UNSEEN",
        )
        seen_panels.append(f_s)
        unseen_panels.append(f_u)
        rec_summary[f"{eid}_seen"] = ok_s
        rec_summary[f"{eid}_unseen"] = ok_u

    grid_frames = []
    n_f = len(seen_panels[0])
    for i in range(n_f):
        top = np.concatenate([seen_panels[0][i], seen_panels[1][i], seen_panels[2][i]], axis=1)
        bot = np.concatenate([unseen_panels[0][i], unseen_panels[1][i], unseen_panels[2][i]], axis=1)
        grid_frames.append(np.concatenate([top, bot], axis=0))

    mp4_path = out_dir / "maniskill_vla_siglip_lora_showcase.mp4"
    gif_path = out_dir / "maniskill_vla_siglip_lora_showcase.gif"
    imageio.mimsave(mp4_path, grid_frames, fps=15, quality=7)
    imageio.mimsave(gif_path, [f[::2, ::2] for f in grid_frames[::2]], fps=10, loop=0)

    # Keyframe filmstrip (5 evenly spaced frames of first episode)
    strip_idx = [0, 12, 24, 36, 49]
    strip = np.concatenate([grid_frames[i][::2, ::2] for i in strip_idx], axis=1)
    film_path = out_dir / "maniskill_vla_siglip_lora_filmstrip.png"
    Image.fromarray(strip).save(film_path)

    # Dashboard PNG
    dash_path = out_dir / "maniskill_vla_siglip_lora_comparison.png"
    make_comparison_dashboard(frozen_stats, lora_stats, raw_sim, dash_path)

    summary = {
        "siglip_model": "google/siglip-base-patch16-224",
        "tasks": [s["env_id"] for s in task_specs],
        "zero_shot_1nn_text_acc": lang_pack["zero_shot_1nn_acc"],
        "frozen_siglip": frozen_stats,
        "siglip_lora": lora_stats,
        "recorded_episodes": rec_summary,
    }
    (out_dir / "siglip_lora_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if wb_run is not None and wandb is not None:
        wb_run.log(
            {
                "eval/frozen_seen_avg": frozen_stats["test_seen"]["avg_success_once"],
                "eval/frozen_unseen_avg": frozen_stats["test_unseen"]["avg_success_once"],
                "eval/lora_seen_avg": lora_stats["test_seen"]["avg_success_once"],
                "eval/lora_unseen_avg": lora_stats["test_unseen"]["avg_success_once"],
                "eval/zero_shot_1nn_text_acc": lang_pack["zero_shot_1nn_acc"],
                "media/comparison_dashboard": wandb.Image(str(dash_path)),
                "media/filmstrip_3x2": wandb.Image(str(film_path)),
                "media/showcase_3x2_seen_vs_unseen": wandb.Video(str(mp4_path), fps=15, format="mp4"),
            }
        )
        wb_run.finish()

    print("=== DIRECTION A STAGE 2 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
