"""Stage 2: Multi-Task Visuomotor VLA Benchmark on ManiSkill 3 (PickCube-v1 + PushCube-v1).

Head-to-head apples-to-apples comparison on the exact same 600-trajectory 128x128 RGB-D dataset
(zero object pose at inference, unified 29D proprioception + natural language instruction conditioning):
  - Model A: Multi-Task ACT (Action Chunking with Transformers + CVAE beta=10.0 + Temporal Ensembling)
  - Model B: Multi-Task Diffusion Policy (FiLM 1D-UNet + Cosine x0-DDPM + EMA + 8-Step DDIM)

Includes GPU RandomShift (+-4px) visual augmentation to prevent overfitting to 300 demos/task,
full W&B logging of train/eval losses, closed-loop multi-task success curves, DDIM denoising trace,
latency/smoothness metrics, 3-panel comparison chart, and 2x2 synchronized showcase MP4.
"""

from __future__ import annotations

import argparse
import copy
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
import torch.optim as optim
from mani_skill.utils.wrappers.flatten import FlattenRGBDObservationWrapper
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
from PIL import Image, ImageDraw, ImageFont

try:
    import wandb
except ImportError:
    wandb = None


TASK_PROMPTS = {
    0: ("PickCube-v1", "pick up the red cube and lift it to the green goal"),
    1: ("PushCube-v1", "push the red cube across the table to the target region"),
}

VOCAB = [
    "<pad>", "pick", "up", "the", "red", "cube", "and", "lift", "it", "to",
    "green", "goal", "push", "across", "table", "target", "region",
]
WORD2ID = {w: i for i, w in enumerate(VOCAB)}


def encode_prompt_tokens(prompt: str, max_len: int = 12) -> torch.Tensor:
    toks = [WORD2ID.get(w, 0) for w in prompt.lower().split()[:max_len]]
    toks += [0] * (max_len - len(toks))
    return torch.tensor(toks, dtype=torch.long)


PROMPT_TOKENS = torch.stack([encode_prompt_tokens(TASK_PROMPTS[0][1]), encode_prompt_tokens(TASK_PROMPTS[1][1])], dim=0)


def unify_proprio_state(env_id: str, raw_state: torch.Tensor) -> torch.Tensor:
    if env_id == "PickCube-v1":
        return raw_state.float()
    if env_id == "PushCube-v1":
        b = raw_state.shape[0]
        zeros_1 = torch.zeros((b, 1), device=raw_state.device, dtype=torch.float32)
        zeros_3 = torch.zeros((b, 3), device=raw_state.device, dtype=torch.float32)
        return torch.cat([raw_state[:, :18].float(), zeros_1, raw_state[:, 18:25].float(), zeros_3], dim=-1)
    raise ValueError(env_id)


def random_shift_rgbd(x: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """Fast GPU DrQ-v2 RandomShift augmentation on (B, 4, H, W) RGB-D tensors."""
    b, c, h, w = x.shape
    x_pad = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    # Vectorized per-sample crop via affine grid
    max_shift = pad / float(h + 2 * pad) * 2.0
    shifts = torch.empty((b, 2), device=x.device, dtype=x.dtype).uniform_(-max_shift, max_shift)
    scale = float(h) / float(h + 2 * pad)
    theta = torch.zeros((b, 2, 3), device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = scale
    theta[:, 1, 1] = scale
    theta[:, :, 2] = shifts
    grid = F.affine_grid(theta, (b, c, h, w), align_corners=False)
    out = F.grid_sample(x_pad, grid, mode="bilinear", padding_mode="border", align_corners=False)
    # Mild RGB brightness jitter (channels 0..2 only, leave depth channel 3 exact)
    jitter = torch.empty((b, 1, 1, 1), device=x.device, dtype=x.dtype).uniform_(0.92, 1.08)
    out[:, :3] = (out[:, :3] * jitter).clamp(0.0, 1.0)
    return out


# ---------------------------------------------------------------------------
# Shared Multi-Modal Backbone: SpatialSoftmax 128x128 RGB-D + Language Prompt
# ---------------------------------------------------------------------------
class SpatialSoftmax(nn.Module):
    def __init__(self, height: int, width: int, channel: int) -> None:
        super().__init__()
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, width), np.linspace(-1.0, 1.0, height))
        self.register_buffer("pos_x", torch.from_numpy(pos_x.reshape(-1)).float())
        self.register_buffer("pos_y", torch.from_numpy(pos_y.reshape(-1)).float())

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        attn = F.softmax(feat.reshape(b, c, h * w), dim=-1)
        return torch.cat([torch.sum(attn * self.pos_x, dim=-1), torch.sum(attn * self.pos_y, dim=-1)], dim=-1)


class LanguagePromptEncoder(nn.Module):
    def __init__(self, vocab_size: int = len(VOCAB), d_model: int = 256) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(1, 12, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=512, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=1)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        mask = token_ids == 0
        x = self.embed(token_ids) + self.pos[:, : token_ids.shape[1], :]
        h = self.enc(x, src_key_padding_mask=mask)
        valid = (~mask).float().unsqueeze(-1)
        pooled = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return self.norm(pooled)


class SharedRGBDEncoder(nn.Module):
    """Shared 128x128 RGB-D SpatialSoftmax encoder used identically by ACT & Diffusion Policy."""

    def __init__(self, img_size: int = 128, d_model: int = 256) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
        )
        with torch.no_grad():
            dummy = self.conv(torch.zeros((1, 4, img_size, img_size)))
            _, c, fh, fw = dummy.shape
        self.spatial_softmax = SpatialSoftmax(fh, fw, c)
        self.visual_proj = nn.Sequential(
            nn.Linear(2 * c + c, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
        )
        self.grid_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.grid_proj = nn.Linear(c, d_model)

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor, augment: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        r = rgb.float() / 255.0
        d = torch.clamp(depth.float() / 2000.0, 0.0, 1.0)
        x = torch.cat([r, d], dim=-1).permute(0, 3, 1, 2).contiguous()
        if augment:
            x = random_shift_rgbd(x, pad=4)
        fmap = self.conv(x)
        kp = self.spatial_softmax(fmap)
        gpool = fmap.mean(dim=(-2, -1))
        global_vis = self.visual_proj(torch.cat([kp, gpool], dim=-1))
        grid = self.grid_pool(fmap).flatten(2).transpose(1, 2)
        vis_tokens = self.grid_proj(grid)
        return global_vis, vis_tokens


# ---------------------------------------------------------------------------
# Model A: Multi-Task ACT (CVAE beta=10.0 + Transformer Decoder + Temporal Ensembling)
# ---------------------------------------------------------------------------
class MultiTaskACT(nn.Module):
    def __init__(
        self,
        proprio_dim: int = 29,
        act_dim: int = 4,
        chunk_size: int = 4,
        d_model: int = 256,
        z_dim: int = 16,
        img_size: int = 128,
    ) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.act_dim = act_dim
        self.z_dim = z_dim

        self.vis_enc = SharedRGBDEncoder(img_size=img_size, d_model=d_model)
        self.lang_enc = LanguagePromptEncoder(d_model=d_model)
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
        )

        # CVAE Encoder (training only, paper-standard KL weight beta=10 prevents posterior shortcutting)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.act_in_proj = nn.Linear(act_dim, d_model)
        self.cvae_pos = nn.Parameter(torch.randn(1, 3 + chunk_size, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=512, dropout=0.0, batch_first=True)
        self.cvae_encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.z_mu = nn.Linear(d_model, z_dim)
        self.z_logvar = nn.Linear(d_model, z_dim)
        self.z_out_proj = nn.Linear(z_dim, d_model)

        # Action Chunk Decoder: K learned queries cross-attending to [global_vis, 16 vis_tokens, proprio, lang, z]
        self.mem_pos = nn.Parameter(torch.randn(1, 20, d_model) * 0.02)
        self.action_queries = nn.Parameter(torch.randn(1, chunk_size, d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=4, dim_feedforward=512, dropout=0.0, batch_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=3)
        self.action_head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, act_dim),
            nn.Tanh(),
        )
        self.cond_skip = nn.Sequential(nn.Linear(d_model * 3, d_model), nn.LayerNorm(d_model), nn.ReLU(inplace=True))

    def forward(
        self,
        rgb: torch.Tensor,
        depth: torch.Tensor,
        proprio: torch.Tensor,
        prompt_ids: torch.Tensor,
        actions_gt: torch.Tensor | None = None,
        augment: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        b = rgb.shape[0]
        global_vis, vis_tokens = self.vis_enc(rgb, depth, augment=augment)
        p_tok = self.proprio_proj(proprio)
        l_tok = self.lang_enc(prompt_ids)

        if actions_gt is not None:
            cls = self.cls_token.expand(b, -1, -1)
            a_toks = self.act_in_proj(actions_gt)
            cvae_in = torch.cat([cls, p_tok.unsqueeze(1), l_tok.unsqueeze(1), a_toks], dim=1) + self.cvae_pos
            cvae_out = self.cvae_encoder(cvae_in)[:, 0]
            mu = self.z_mu(cvae_out)
            logvar = self.z_logvar(cvae_out).clamp(-8.0, 2.0)
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
        else:
            mu, logvar = None, None
            z = torch.zeros((b, self.z_dim), device=rgb.device, dtype=p_tok.dtype)

        z_tok = self.z_out_proj(z)
        memory = torch.cat(
            [global_vis.unsqueeze(1), vis_tokens, p_tok.unsqueeze(1), l_tok.unsqueeze(1), z_tok.unsqueeze(1)], dim=1
        ) + self.mem_pos
        tgt = self.action_queries.expand(b, -1, -1)
        dec_out = self.decoder(tgt, memory)  # (B, K, d_model)
        # High-SNR fused visual+proprio+lang skip connection alongside Transformer decoder features
        skip = self.cond_skip(torch.cat([global_vis, p_tok, l_tok], dim=-1)).unsqueeze(1).expand(-1, self.chunk_size, -1)
        pred_chunk = self.action_head(torch.cat([dec_out, skip], dim=-1))
        return pred_chunk, mu, logvar


# ---------------------------------------------------------------------------
# Model B: Multi-Task Diffusion Policy (FiLM 1D-UNet + Cosine x0-DDPM + DDIM)
# ---------------------------------------------------------------------------
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        emb = math.log(10000.0) / max(1, half - 1)
        emb = torch.exp(torch.arange(half, device=x.device, dtype=torch.float32) * -emb)
        emb = x.float().unsqueeze(-1) * emb.unsqueeze(0)
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class FiLMResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1), nn.GroupNorm(8, out_ch), nn.Mish())
        self.conv2 = nn.Sequential(nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1), nn.GroupNorm(8, out_ch), nn.Mish())
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, out_ch * 2))
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        h = self.conv2(h)
        return h + self.skip(x)


class ConditionalUnet1D(nn.Module):
    def __init__(self, act_dim: int = 4, cond_dim: int = 256) -> None:
        super().__init__()
        t_dim = 128
        full_cond = cond_dim + t_dim
        self.time_mlp = nn.Sequential(SinusoidalPosEmb(64), nn.Linear(64, t_dim), nn.Mish(), nn.Linear(t_dim, t_dim))

        self.enc1 = FiLMResBlock1D(act_dim, 128, full_cond)
        self.down1 = nn.Conv1d(128, 128, kernel_size=3, stride=2, padding=1)  # 4 -> 2
        self.enc2 = FiLMResBlock1D(128, 256, full_cond)
        self.mid1 = FiLMResBlock1D(256, 256, full_cond)
        self.mid2 = FiLMResBlock1D(256, 256, full_cond)
        self.up1 = nn.ConvTranspose1d(256, 128, kernel_size=4, stride=2, padding=1)  # 2 -> 4
        self.dec1 = FiLMResBlock1D(256, 128, full_cond)
        self.final = nn.Sequential(nn.Conv1d(128, act_dim, kernel_size=1), nn.Tanh())

    def forward(self, noisy_act: torch.Tensor, timestep: torch.Tensor, obs_cond: torch.Tensor) -> torch.Tensor:
        x = noisy_act.transpose(1, 2)
        cond = torch.cat([obs_cond, self.time_mlp(timestep)], dim=-1)
        h1 = self.enc1(x, cond)
        h2 = self.enc2(self.down1(h1), cond)
        hm = self.mid2(self.mid1(h2, cond), cond)
        hu = self.up1(hm)
        hd = self.dec1(torch.cat([hu, h1], dim=1), cond)
        return self.final(hd).transpose(1, 2)


class MultiTaskDiffusionPolicy(nn.Module):
    """FiLM 1D-UNet Diffusion Policy with x0-prediction (clean bounded action denoising) + fast DDIM."""

    def __init__(
        self,
        proprio_dim: int = 29,
        act_dim: int = 4,
        horizon: int = 4,
        d_model: int = 256,
        img_size: int = 128,
        num_train_steps: int = 40,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.act_dim = act_dim
        self.num_train_steps = num_train_steps

        self.vis_enc = SharedRGBDEncoder(img_size=img_size, d_model=d_model)
        self.lang_enc = LanguagePromptEncoder(d_model=d_model)
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
        )
        self.cond_fuse = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.Mish(),
            nn.Linear(d_model, d_model),
        )
        self.unet = ConditionalUnet1D(act_dim=act_dim, cond_dim=d_model)

        steps = num_train_steps + 1
        t = torch.linspace(0, num_train_steps, steps, dtype=torch.float64) / num_train_steps
        alphas_cumprod = torch.cos(((t + 0.008) / 1.008) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = (1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])).clamp(1e-4, 0.999)
        ac = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer("alphas_cumprod", ac.float())
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(ac).float())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - ac).float())

    def encode_cond(
        self, rgb: torch.Tensor, depth: torch.Tensor, proprio: torch.Tensor, prompt_ids: torch.Tensor, augment: bool = False
    ) -> torch.Tensor:
        g_vis, _ = self.vis_enc(rgb, depth, augment=augment)
        p_feat = self.proprio_proj(proprio)
        l_feat = self.lang_enc(prompt_ids)
        return self.cond_fuse(torch.cat([g_vis, p_feat, l_feat], dim=-1))

    def compute_loss(
        self,
        rgb: torch.Tensor,
        depth: torch.Tensor,
        proprio: torch.Tensor,
        prompt_ids: torch.Tensor,
        actions_gt: torch.Tensor,
        augment: bool = True,
    ) -> torch.Tensor:
        b = rgb.shape[0]
        cond = self.encode_cond(rgb, depth, proprio, prompt_ids, augment=augment)
        t = torch.randint(0, self.num_train_steps, (b,), device=rgb.device)
        noise = torch.randn_like(actions_gt)
        s_ac = self.sqrt_alphas_cumprod[t].view(b, 1, 1)
        s_om = self.sqrt_one_minus_alphas_cumprod[t].view(b, 1, 1)
        noisy = s_ac * actions_gt + s_om * noise
        # x0-prediction directly outputs clean bounded [-1, 1] action chunks!
        pred_x0 = self.unet(noisy, t, cond)
        return F.mse_loss(pred_x0, actions_gt) + 0.25 * F.l1_loss(pred_x0, actions_gt)

    @torch.no_grad()
    def sample_ddim(
        self,
        rgb: torch.Tensor,
        depth: torch.Tensor,
        proprio: torch.Tensor,
        prompt_ids: torch.Tensor,
        ddim_steps: int = 8,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[float]]:
        b = rgb.shape[0]
        cond = self.encode_cond(rgb, depth, proprio, prompt_ids, augment=False)
        x = torch.randn((b, self.horizon, self.act_dim), device=rgb.device)
        ts = np.linspace(self.num_train_steps - 1, 0, ddim_steps, dtype=int)
        trace_deltas: list[float] = []
        for idx, t_cur in enumerate(ts):
            t_tensor = torch.full((b,), int(t_cur), device=rgb.device, dtype=torch.long)
            x0_pred = self.unet(x, t_tensor, cond).clamp(-1.0, 1.0)
            ac_t = self.alphas_cumprod[t_cur]
            eps_pred = (x - torch.sqrt(ac_t) * x0_pred) / torch.sqrt(1.0 - ac_t).clamp(min=1e-4)
            if idx == len(ts) - 1:
                x_next = x0_pred
            else:
                ac_prev = self.alphas_cumprod[ts[idx + 1]]
                x_next = torch.sqrt(ac_prev) * x0_pred + torch.sqrt(1.0 - ac_prev) * eps_pred
            if return_trace:
                trace_deltas.append(float((x_next - x).abs().mean().item()))
            x = x_next
        out = x.clamp(-1.0, 1.0)
        return (out, trace_deltas) if return_trace else out


# ---------------------------------------------------------------------------
# Unified Zero-Privilege Multi-Task Closed-Loop Evaluation
# ---------------------------------------------------------------------------
def make_eval_env(env_id: str, num_envs: int, img_size: int = 128, control_mode: str = "pd_ee_delta_pos") -> ManiSkillVectorEnv:
    env = gym.make(
        env_id,
        num_envs=num_envs,
        obs_mode="rgbd",
        control_mode=control_mode,
        sim_backend="physx_cuda",
        render_mode="rgb_array",
        sensor_configs={"width": img_size, "height": img_size},
        reconfiguration_freq=None,
    )
    env = FlattenRGBDObservationWrapper(env, rgb=True, depth=True, state=True)
    env = ManiSkillVectorEnv(env, num_envs, ignore_terminations=True, record_metrics=True)
    return env


@torch.no_grad()
def eval_multitask_policy(
    model: nn.Module,
    model_type: str,
    img_size: int = 128,
    eval_envs: int = 64,
    chunk_size: int = 4,
    ddim_steps: int = 8,
    seed: int = 100,
) -> dict:
    device = torch.device("cuda")
    model.eval()
    results = {}
    latencies_ms = []
    smoothness_vals = []

    for task_id, (env_id, _) in TASK_PROMPTS.items():
        env = make_eval_env(env_id, num_envs=eval_envs, img_size=img_size)
        obs, _ = env.reset(seed=seed + task_id * 10)
        prompt_ids = PROMPT_TOKENS[task_id].unsqueeze(0).expand(eval_envs, -1).to(device)

        so = torch.zeros(eval_envs, dtype=torch.bool, device=device)
        se = torch.zeros(eval_envs, dtype=torch.bool, device=device)
        rets = torch.zeros(eval_envs, device=device)
        prev_act = None

        if model_type == "act":
            act_sum = torch.zeros((eval_envs, 50 + chunk_size, 4), device=device)
            w_sum = torch.zeros((eval_envs, 50 + chunk_size, 1), device=device)
            exp_w = torch.exp(-0.1 * torch.arange(chunk_size, device=device, dtype=torch.float32)).view(1, chunk_size, 1)

            for step in range(50):
                proprio = unify_proprio_state(env_id, obs["state"])
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                chunk, _, _ = model(obs["rgb"], obs["depth"], proprio, prompt_ids, actions_gt=None, augment=False)
                torch.cuda.synchronize()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                act_sum[:, step : step + chunk_size] += chunk * exp_w
                w_sum[:, step : step + chunk_size] += exp_w
                act = torch.clamp(act_sum[:, step] / w_sum[:, step], -1.0, 1.0)
                if prev_act is not None:
                    smoothness_vals.append(float(torch.linalg.norm(act - prev_act, dim=-1).mean().item()))
                prev_act = act

                obs, rew, term, trunc, info = env.step(act)
                rets += rew
                dm = term | trunc
                if "final_info" in info and dm.any() and "success" in info["final_info"]:
                    fs = info["final_info"]["success"].bool()
                    so[dm] |= fs[dm]
                    se[dm] = fs[dm]
                elif "success" in info:
                    s = info["success"].bool()
                    so |= s
                    se = s
        else:
            # Closed-loop receding horizon: execute 1 step (or 2 steps) per DDIM-8 chunk for crisp visual servoing!
            exec_steps = 2
            cached_chunk = None
            for step in range(50):
                sub = step % exec_steps
                if sub == 0:
                    proprio = unify_proprio_state(env_id, obs["state"])
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    cached_chunk = model.sample_ddim(obs["rgb"], obs["depth"], proprio, prompt_ids, ddim_steps=ddim_steps)
                    torch.cuda.synchronize()
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                act = torch.clamp(cached_chunk[:, sub], -1.0, 1.0)
                if prev_act is not None:
                    smoothness_vals.append(float(torch.linalg.norm(act - prev_act, dim=-1).mean().item()))
                prev_act = act

                obs, rew, term, trunc, info = env.step(act)
                rets += rew
                dm = term | trunc
                if "final_info" in info and dm.any() and "success" in info["final_info"]:
                    fs = info["final_info"]["success"].bool()
                    so[dm] |= fs[dm]
                    se[dm] = fs[dm]
                elif "success" in info:
                    s = info["success"].bool()
                    so |= s
                    se = s

        env.close()
        key = env_id.lower().replace("-v1", "")
        results[key] = {
            "success_once": round(float(so.float().mean().item()), 4),
            "success_at_end": round(float(se.float().mean().item()), 4),
            "mean_return": round(float(rets.mean().item()), 3),
        }

    results["avg_success_once"] = round(0.5 * (results["pickcube"]["success_once"] + results["pushcube"]["success_once"]), 4)
    results["avg_success_at_end"] = round(0.5 * (results["pickcube"]["success_at_end"] + results["pushcube"]["success_at_end"]), 4)
    results["chunk_latency_ms_b64"] = round(float(np.mean(latencies_ms)), 2)
    results["action_delta_l2"] = round(float(np.mean(smoothness_vals)), 4)
    return results


# ---------------------------------------------------------------------------
# Synchronized 2x2 Split-Screen Video & Storyboard Renderer
# ---------------------------------------------------------------------------
def annotate_vla_cell(
    rgb_3p: np.ndarray,
    cam_rgb: np.ndarray,
    title: str,
    prompt: str,
    step: int,
    ep_idx: int,
    success: bool,
) -> np.ndarray:
    im = Image.fromarray(rgb_3p).resize((440, 360), Image.Resampling.LANCZOS)
    inset = Image.fromarray(cam_rgb).resize((112, 112), Image.Resampling.BILINEAR)
    im.paste(inset, (440 - 120, 360 - 120))

    draw = ImageDraw.Draw(im, "RGBA")
    try:
        font_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 12)
        font_s = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
    except Exception:
        font_b = ImageFont.load_default()
        font_s = font_b

    bg = (22, 163, 74, 225) if success else (15, 23, 42, 210)
    draw.rectangle([6, 6, 434, 52], fill=bg, outline=(147, 197, 253, 210), width=1)
    status = "SUCCESS!" if success else f"Step {step:02d}/50"
    draw.text((12, 10), f"{title} | Ep {ep_idx} | {status}", fill=(255, 255, 255, 255), font=font_b)
    draw.text((12, 30), f"Prompt: \"{prompt[:48]}\"", fill=(224, 242, 254, 255), font=font_s)

    draw.rectangle([440 - 120, 360 - 138, 440 - 8, 360 - 120], fill=(15, 23, 42, 210))
    draw.text((440 - 116, 360 - 135), "RGB-D Cam", fill=(255, 255, 255, 255), font=font_s)
    return np.asarray(im)


@torch.no_grad()
def record_cell_episodes(
    model: nn.Module,
    model_type: str,
    task_id: int,
    img_size: int = 128,
    n_eps: int = 3,
    chunk_size: int = 4,
    ddim_steps: int = 8,
) -> tuple[list[np.ndarray], list[bool]]:
    device = torch.device("cuda")
    model.eval()
    env_id, prompt = TASK_PROMPTS[task_id]
    title = f"{'ACT (CVAE)' if model_type == 'act' else 'Diffusion (DDIM-8)'} | {env_id}"
    env = make_eval_env(env_id, num_envs=1, img_size=img_size)
    prompt_ids = PROMPT_TOKENS[task_id].unsqueeze(0).to(device)
    frames, succs = [], []

    for ep in range(n_eps):
        obs, _ = env.reset(seed=300 + ep)
        ep_succ = False
        if model_type == "act":
            act_sum = torch.zeros((1, 50 + chunk_size, 4), device=device)
            w_sum = torch.zeros((1, 50 + chunk_size, 1), device=device)
            exp_w = torch.exp(-0.1 * torch.arange(chunk_size, device=device, dtype=torch.float32)).view(1, chunk_size, 1)
            for step in range(50):
                proprio = unify_proprio_state(env_id, obs["state"])
                chunk, _, _ = model(obs["rgb"], obs["depth"], proprio, prompt_ids, actions_gt=None, augment=False)
                act_sum[:, step : step + chunk_size] += chunk * exp_w
                w_sum[:, step : step + chunk_size] += exp_w
                act = torch.clamp(act_sum[:, step] / w_sum[:, step], -1.0, 1.0)
                obs, _, term, trunc, info = env.step(act)
                if "final_info" in info and bool((term | trunc)[0].item()) and "success" in info["final_info"]:
                    ep_succ = ep_succ or bool(info["final_info"]["success"][0].item())
                elif "success" in info and bool(info["success"][0].item()):
                    ep_succ = True
                rgb_3p = env.render()[0].cpu().numpy()
                cam_rgb = obs["rgb"][0].cpu().numpy()
                frames.append(annotate_vla_cell(rgb_3p, cam_rgb, title, prompt, step + 1, ep + 1, ep_succ))
        else:
            exec_steps = 2
            cached_chunk = None
            for step in range(50):
                sub = step % exec_steps
                if sub == 0:
                    proprio = unify_proprio_state(env_id, obs["state"])
                    cached_chunk = model.sample_ddim(obs["rgb"], obs["depth"], proprio, prompt_ids, ddim_steps=ddim_steps)
                act = torch.clamp(cached_chunk[:, sub], -1.0, 1.0)
                obs, _, term, trunc, info = env.step(act)
                if "final_info" in info and bool((term | trunc)[0].item()) and "success" in info["final_info"]:
                    ep_succ = ep_succ or bool(info["final_info"]["success"][0].item())
                elif "success" in info and bool(info["success"][0].item()):
                    ep_succ = True
                rgb_3p = env.render()[0].cpu().numpy()
                cam_rgb = obs["rgb"][0].cpu().numpy()
                frames.append(annotate_vla_cell(rgb_3p, cam_rgb, title, prompt, step + 1, ep + 1, ep_succ))
        succs.append(ep_succ)
    env.close()
    return frames, succs


def render_vla_split_showcase(
    act_model: MultiTaskACT, dp_model: MultiTaskDiffusionPolicy, out_dir: Path, img_size: int = 128, chunk_size: int = 4, ddim_steps: int = 8
) -> dict:
    f_act_pick, s_act_pick = record_cell_episodes(act_model, "act", 0, img_size=img_size, n_eps=3, chunk_size=chunk_size)
    f_act_push, s_act_push = record_cell_episodes(act_model, "act", 1, img_size=img_size, n_eps=3, chunk_size=chunk_size)
    f_dp_pick, s_dp_pick = record_cell_episodes(dp_model, "dp", 0, img_size=img_size, n_eps=3, chunk_size=chunk_size, ddim_steps=ddim_steps)
    f_dp_push, s_dp_push = record_cell_episodes(dp_model, "dp", 1, img_size=img_size, n_eps=3, chunk_size=chunk_size, ddim_steps=ddim_steps)

    grid_frames = []
    for i in range(len(f_act_pick)):
        canvas = Image.new("RGB", (880, 720), (15, 23, 42))
        canvas.paste(Image.fromarray(f_act_pick[i]), (0, 0))
        canvas.paste(Image.fromarray(f_act_push[i]), (440, 0))
        canvas.paste(Image.fromarray(f_dp_pick[i]), (0, 360))
        canvas.paste(Image.fromarray(f_dp_push[i]), (440, 360))
        grid_frames.append(np.asarray(canvas))

    mp4_path = out_dir / "maniskill_vla_multitask_showcase.mp4"
    gif_path = out_dir / "maniskill_vla_multitask_showcase.gif"
    imageio.mimsave(str(mp4_path), grid_frames, fps=20, codec="libx264", quality=8)
    gif_small = [np.asarray(Image.fromarray(f).resize((560, 458), Image.Resampling.LANCZOS)) for f in grid_frames[::3]]
    imageio.mimsave(str(gif_path), gif_small, duration=150, loop=0)

    # Pick an episode where all 4 cells succeed (or Ep 1) for the 2x2 filmstrip
    best_ep = 0
    for ep in range(3):
        if s_act_pick[ep] and s_act_push[ep] and s_dp_pick[ep] and s_dp_push[ep]:
            best_ep = ep
            break
    Image.fromarray(grid_frames[best_ep * 50 + 44]).save(str(out_dir / "maniskill_vla_filmstrip.png"), optimize=True)
    return {
        "act_pickcube_rec": s_act_pick,
        "act_pushcube_rec": s_act_push,
        "dp_pickcube_rec": s_dp_pick,
        "dp_pushcube_rec": s_dp_push,
    }


def sample_chunk_batch(
    rgb: torch.Tensor,
    depth: torch.Tensor,
    proprio: torch.Tensor,
    actions: torch.Tensor,
    task_ids: torch.Tensor,
    prompt_table: torch.Tensor,
    batch_size: int,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_ep, ep_len = rgb.shape[0], rgb.shape[1]
    dev = rgb.device
    ep_idx = torch.randint(0, n_ep, (batch_size,), device=dev)
    t_idx = torch.randint(0, ep_len, (batch_size,), device=dev)
    offsets = torch.arange(chunk_size, device=dev).unsqueeze(0)
    t_chunk = torch.clamp(t_idx.unsqueeze(1) + offsets, max=ep_len - 1)
    ep_exp = ep_idx.unsqueeze(1).expand(-1, chunk_size)

    return (
        rgb[ep_idx, t_idx],
        depth[ep_idx, t_idx],
        proprio[ep_idx, t_idx],
        prompt_table[task_ids[ep_idx]],
        actions[ep_exp, t_chunk],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--steps_per_epoch", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--chunk_size", type=int, default=4)
    parser.add_argument("--ddim_steps", type=int, default=8)
    parser.add_argument("--out_dir", type=str, default="logs/vla_act_vs_diffusion")
    parser.add_argument("--wandb_project", type=str, default="OmniEmbodiedAISimulation")
    parser.add_argument("--wandb_mode", type=str, default="offline", choices=["online", "offline", "disabled"])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(42)

    print(f"[VLA Benchmark] Loading multi-task RGB-D dataset: {args.dataset}", flush=True)
    ds = torch.load(args.dataset, map_location="cpu", weights_only=False)
    img_size = int(ds["img_size"])
    rgb_gpu = ds["rgb"].to(device)
    depth_gpu = ds["depth"].to(device)
    proprio_gpu = ds["proprio"].to(device)
    actions_gpu = ds["actions"].to(device)
    task_ids_gpu = ds["task_ids"].to(device)
    prompt_table = PROMPT_TOKENS.to(device)
    del ds
    print(f"  Loaded on V100 GPU: rgb={tuple(rgb_gpu.shape)} ({rgb_gpu.nbytes/1e9:.2f} GB) tasks={torch.bincount(task_ids_gpu).tolist()}", flush=True)

    wb_run = None
    if args.wandb_mode != "disabled" and wandb is not None:
        wb_run = wandb.init(
            project=args.wandb_project,
            name="maniskill3-vla-multitask-act-vs-diffusion",
            mode=args.wandb_mode,
            config=vars(args),
            tags=["maniskill3", "vla", "act", "diffusion-policy", "multitask", "rgbd"],
        )

    # ================= 1. Train Multi-Task ACT (beta_kl=10.0, RandomShift aug) =================
    print("\n=== Training Model A: Multi-Task ACT (CVAE beta=10.0 + Transformer + RandomShift + Temporal Ensembling) ===", flush=True)
    act_model = MultiTaskACT(chunk_size=args.chunk_size, img_size=img_size).to(device)
    act_opt = optim.AdamW(act_model.parameters(), lr=5e-4, weight_decay=1e-4)
    act_sched = optim.lr_scheduler.CosineAnnealingLR(act_opt, T_max=args.epochs, eta_min=5e-5)
    scaler = torch.amp.GradScaler("cuda")

    act_hist_ep, act_hist_loss, act_eval_ep, act_eval_pick, act_eval_push = [], [], [], [], []
    best_act_score, best_act_sd = -1.0, None
    t0_act = time.time()

    for ep in range(1, args.epochs + 1):
        act_model.train()
        l1_vals, kl_vals, tot_vals = [], [], []
        beta_kl = 10.0  # Official ACT paper weight: eliminates CVAE posterior shortcutting
        for _ in range(args.steps_per_epoch):
            b_rgb, b_dep, b_prop, b_pr, b_act = sample_chunk_batch(
                rgb_gpu, depth_gpu, proprio_gpu, actions_gpu, task_ids_gpu, prompt_table, args.batch_size, args.chunk_size
            )
            with torch.amp.autocast("cuda", dtype=torch.float16):
                pred, mu, logvar = act_model(b_rgb, b_dep, b_prop, b_pr, actions_gt=b_act, augment=True)
                l1 = F.l1_loss(pred, b_act) + 0.5 * F.mse_loss(pred, b_act)
                kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
                loss = l1 + beta_kl * kl
            act_opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(act_opt)
            nn.utils.clip_grad_norm_(act_model.parameters(), 1.0)
            scaler.step(act_opt)
            scaler.update()
            l1_vals.append(float(l1.item()))
            kl_vals.append(float(kl.item()))
            tot_vals.append(float(loss.item()))
        act_sched.step()

        act_hist_ep.append(ep)
        act_hist_loss.append(float(np.mean(l1_vals)))
        log_d = {
            "act/epoch": ep,
            "act/loss_chunk": float(np.mean(l1_vals)),
            "act/loss_kl": float(np.mean(kl_vals)),
            "act/loss_total": float(np.mean(tot_vals)),
            "act/lr": float(act_opt.param_groups[0]["lr"]),
        }
        if ep % 10 == 0 or ep == args.epochs:
            ev = eval_multitask_policy(act_model, "act", img_size=img_size, eval_envs=64, chunk_size=args.chunk_size)
            act_eval_ep.append(ep)
            act_eval_pick.append(ev["pickcube"]["success_once"])
            act_eval_push.append(ev["pushcube"]["success_once"])
            score = 0.5 * ev["avg_success_once"] + 0.5 * ev["avg_success_at_end"]
            if score >= best_act_score:
                best_act_score = score
                best_act_sd = {k: v.detach().cpu().clone() for k, v in act_model.state_dict().items()}
            log_d.update(
                {
                    "act_eval/pickcube_success_once": ev["pickcube"]["success_once"],
                    "act_eval/pickcube_success_end": ev["pickcube"]["success_at_end"],
                    "act_eval/pushcube_success_once": ev["pushcube"]["success_once"],
                    "act_eval/pushcube_success_end": ev["pushcube"]["success_at_end"],
                    "act_eval/avg_success_once": ev["avg_success_once"],
                    "act_eval/avg_success_end": ev["avg_success_at_end"],
                }
            )
            print(
                f"  [ACT Ep {ep:2d}/{args.epochs}] chunk_l={log_d['act/loss_chunk']:.4f} kl={log_d['act/loss_kl']:.4f} | "
                f"Pick={ev['pickcube']['success_once']*100:.1f}%/{ev['pickcube']['success_at_end']*100:.1f}% | "
                f"Push={ev['pushcube']['success_once']*100:.1f}%/{ev['pushcube']['success_at_end']*100:.1f}% | "
                f"Avg={ev['avg_success_once']*100:.1f}%",
                flush=True,
            )
        if wb_run is not None:
            wb_run.log(log_d)

    act_wall_s = time.time() - t0_act
    if best_act_sd is not None:
        act_model.load_state_dict({k: v.to(device) for k, v in best_act_sd.items()})
    act_ckpt = out_dir / "vla_act_multitask.pt"
    torch.save({"model_state_dict": act_model.state_dict(), "chunk_size": args.chunk_size, "img_size": img_size}, act_ckpt)

    # ================= 2. Train Multi-Task Diffusion Policy (x0-DDPM + EMA + DDIM-8) =================
    print("\n=== Training Model B: Multi-Task Diffusion Policy (FiLM 1D-UNet + x0-DDPM + EMA + DDIM-8) ===", flush=True)
    dp_model = MultiTaskDiffusionPolicy(horizon=args.chunk_size, img_size=img_size, num_train_steps=40).to(device)
    dp_ema = copy.deepcopy(dp_model).eval()
    dp_opt = optim.AdamW(dp_model.parameters(), lr=5e-4, weight_decay=1e-4)
    dp_sched = optim.lr_scheduler.CosineAnnealingLR(dp_opt, T_max=args.epochs, eta_min=5e-5)

    dp_hist_ep, dp_hist_loss, dp_eval_ep, dp_eval_pick, dp_eval_push = [], [], [], [], []
    best_dp_score, best_dp_sd = -1.0, None
    t0_dp = time.time()

    for ep in range(1, args.epochs + 1):
        dp_model.train()
        loss_vals = []
        for _ in range(args.steps_per_epoch):
            b_rgb, b_dep, b_prop, b_pr, b_act = sample_chunk_batch(
                rgb_gpu, depth_gpu, proprio_gpu, actions_gpu, task_ids_gpu, prompt_table, args.batch_size, args.chunk_size
            )
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = dp_model.compute_loss(b_rgb, b_dep, b_prop, b_pr, b_act, augment=True)
            dp_opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(dp_opt)
            nn.utils.clip_grad_norm_(dp_model.parameters(), 1.0)
            scaler.step(dp_opt)
            scaler.update()

            with torch.no_grad():
                for p_ema, p in zip(dp_ema.parameters(), dp_model.parameters()):
                    p_ema.mul_(0.995).add_(p, alpha=0.005)
            loss_vals.append(float(loss.item()))
        dp_sched.step()

        dp_hist_ep.append(ep)
        dp_hist_loss.append(float(np.mean(loss_vals)))
        log_d = {
            "dp/epoch": ep,
            "dp/loss_x0": float(np.mean(loss_vals)),
            "dp/lr": float(dp_opt.param_groups[0]["lr"]),
        }
        if ep % 10 == 0 or ep == args.epochs:
            ev = eval_multitask_policy(dp_ema, "dp", img_size=img_size, eval_envs=64, chunk_size=args.chunk_size, ddim_steps=args.ddim_steps)
            dp_eval_ep.append(ep)
            dp_eval_pick.append(ev["pickcube"]["success_once"])
            dp_eval_push.append(ev["pushcube"]["success_once"])
            score = 0.5 * ev["avg_success_once"] + 0.5 * ev["avg_success_at_end"]
            if score >= best_dp_score:
                best_dp_score = score
                best_dp_sd = {k: v.detach().cpu().clone() for k, v in dp_ema.state_dict().items()}
            log_d.update(
                {
                    "dp_eval/pickcube_success_once": ev["pickcube"]["success_once"],
                    "dp_eval/pickcube_success_end": ev["pickcube"]["success_at_end"],
                    "dp_eval/pushcube_success_once": ev["pushcube"]["success_once"],
                    "dp_eval/pushcube_success_end": ev["pushcube"]["success_at_end"],
                    "dp_eval/avg_success_once": ev["avg_success_once"],
                    "dp_eval/avg_success_end": ev["avg_success_at_end"],
                }
            )
            print(
                f"  [DP  Ep {ep:2d}/{args.epochs}] x0_l={log_d['dp/loss_x0']:.4f} | "
                f"Pick={ev['pickcube']['success_once']*100:.1f}%/{ev['pickcube']['success_at_end']*100:.1f}% | "
                f"Push={ev['pushcube']['success_once']*100:.1f}%/{ev['pushcube']['success_at_end']*100:.1f}% | "
                f"Avg={ev['avg_success_once']*100:.1f}%",
                flush=True,
            )
        if wb_run is not None:
            wb_run.log(log_d)

    dp_wall_s = time.time() - t0_dp
    if best_dp_sd is not None:
        dp_ema.load_state_dict({k: v.to(device) for k, v in best_dp_sd.items()})
    dp_ckpt = out_dir / "vla_diffusion_multitask.pt"
    torch.save({"model_state_dict": dp_ema.state_dict(), "horizon": args.chunk_size, "img_size": img_size, "ddim_steps": args.ddim_steps}, dp_ckpt)

    # Record DDIM denoising step convergence trace on a sample batch for W&B observability
    _, ddim_trace = dp_ema.sample_ddim(
        rgb_gpu[:32, 10], depth_gpu[:32, 10], proprio_gpu[:32, 10], prompt_table[task_ids_gpu[:32]], ddim_steps=args.ddim_steps, return_trace=True
    )

    del rgb_gpu, depth_gpu, proprio_gpu, actions_gpu, task_ids_gpu
    torch.cuda.empty_cache()

    final_act = eval_multitask_policy(act_model, "act", img_size=img_size, eval_envs=64, chunk_size=args.chunk_size, seed=200)
    final_dp = eval_multitask_policy(dp_ema, "dp", img_size=img_size, eval_envs=64, chunk_size=args.chunk_size, ddim_steps=args.ddim_steps, seed=200)
    rec_summary = render_vla_split_showcase(act_model, dp_ema, out_dir, img_size=img_size, chunk_size=args.chunk_size, ddim_steps=args.ddim_steps)

    # 3-Panel Publication Comparison Chart
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 4.6), dpi=160)

    ax1.plot(act_hist_ep, act_hist_loss, lw=2.2, color="#2563eb", label="ACT (L1+MSE Chunk Loss)")
    ax1.plot(dp_hist_ep, dp_hist_loss, lw=2.2, color="#7c3aed", ls="--", label="Diffusion Policy (x0 Loss)")
    ax1.set_title("A. Multi-Task Training Loss (RandomShift Aug)", fontsize=10.8, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training Loss")
    ax1.legend(loc="upper right", fontsize=8.5)

    ax2.plot(act_eval_ep, [50.0 * (a + b) for a, b in zip(act_eval_pick, act_eval_push)], marker="o", lw=2.2, color="#2563eb", label="Multi-Task ACT Avg")
    ax2.plot(dp_eval_ep, [50.0 * (a + b) for a, b in zip(dp_eval_pick, dp_eval_push)], marker="s", lw=2.2, color="#7c3aed", label="Multi-Task Diffusion Avg")
    ax2.set_title("B. Closed-Loop Multi-Task Success (64 Envs/Task)", fontsize=10.8, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Average Success Once (%)")
    ax2.set_ylim(-5, 108)
    ax2.legend(loc="lower right", fontsize=8.8)

    labels = ["PickCube\n(Once)", "PickCube\n(At End)", "PushCube\n(Once)", "PushCube\n(At End)", "Multi-Task\nAvg (Once)"]
    act_vals = [
        final_act["pickcube"]["success_once"] * 100.0,
        final_act["pickcube"]["success_at_end"] * 100.0,
        final_act["pushcube"]["success_once"] * 100.0,
        final_act["pushcube"]["success_at_end"] * 100.0,
        final_act["avg_success_once"] * 100.0,
    ]
    dp_vals = [
        final_dp["pickcube"]["success_once"] * 100.0,
        final_dp["pickcube"]["success_at_end"] * 100.0,
        final_dp["pushcube"]["success_once"] * 100.0,
        final_dp["pushcube"]["success_at_end"] * 100.0,
        final_dp["avg_success_once"] * 100.0,
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax3.bar(x - w / 2, act_vals, w, color="#2563eb", label=f"ACT ({final_act['chunk_latency_ms_b64']:.1f}ms/b64)")
    b2 = ax3.bar(x + w / 2, dp_vals, w, color="#7c3aed", label=f"Diffusion DDIM-{args.ddim_steps} ({final_dp['chunk_latency_ms_b64']:.1f}ms/b64)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8.5)
    ax3.set_ylim(0, 114)
    ax3.set_ylabel("Zero-Privilege Eval Success (%)")
    ax3.set_title("C. Head-to-Head Multi-Task VLA Benchmark", fontsize=10.8, fontweight="bold")
    ax3.legend(loc="lower right", fontsize=8.3)

    fig.tight_layout()
    comp_path = out_dir / "maniskill_vla_comparison.png"
    fig.savefig(str(comp_path), dpi=160)
    plt.close(fig)

    summary = {
        "tasks": ["PickCube-v1", "PushCube-v1"],
        "img_size": img_size,
        "chunk_size": args.chunk_size,
        "epochs": args.epochs,
        "act": {
            "train_wall_s": round(act_wall_s, 2),
            "params": int(sum(p.numel() for p in act_model.parameters())),
            "ckpt_bytes": act_ckpt.stat().st_size,
            "eval": final_act,
        },
        "diffusion_policy": {
            "train_wall_s": round(dp_wall_s, 2),
            "params": int(sum(p.numel() for p in dp_ema.parameters())),
            "ddim_steps": args.ddim_steps,
            "ddim_denoise_step_deltas": [round(v, 4) for v in ddim_trace],
            "ckpt_bytes": dp_ckpt.stat().st_size,
            "eval": final_dp,
        },
        "recorded_episodes": rec_summary,
    }
    (out_dir / "vla_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if wb_run is not None and wandb is not None:
        for i, d_val in enumerate(ddim_trace, 1):
            wb_run.log({"dp_ddim/step_idx": i, "dp_ddim/denoise_delta_l1": d_val})
        comp_table = wandb.Table(
            columns=[
                "VLA Model", "Params", "Train Time (s)", "PickCube Once (%)", "PickCube End (%)",
                "PushCube Once (%)", "PushCube End (%)", "Multi-Task Avg (%)", "Chunk Latency (ms/b64)", "Action Smoothness L2"
            ],
            data=[
                [
                    "Multi-Task ACT (CVAE beta=10 + Transformer)",
                    summary["act"]["params"],
                    summary["act"]["train_wall_s"],
                    round(final_act["pickcube"]["success_once"] * 100.0, 1),
                    round(final_act["pickcube"]["success_at_end"] * 100.0, 1),
                    round(final_act["pushcube"]["success_once"] * 100.0, 1),
                    round(final_act["pushcube"]["success_at_end"] * 100.0, 1),
                    round(final_act["avg_success_once"] * 100.0, 1),
                    final_act["chunk_latency_ms_b64"],
                    final_act["action_delta_l2"],
                ],
                [
                    f"Multi-Task Diffusion Policy (1D-UNet x0 DDIM-{args.ddim_steps})",
                    summary["diffusion_policy"]["params"],
                    summary["diffusion_policy"]["train_wall_s"],
                    round(final_dp["pickcube"]["success_once"] * 100.0, 1),
                    round(final_dp["pickcube"]["success_at_end"] * 100.0, 1),
                    round(final_dp["pushcube"]["success_once"] * 100.0, 1),
                    round(final_dp["pushcube"]["success_at_end"] * 100.0, 1),
                    round(final_dp["avg_success_once"] * 100.0, 1),
                    final_dp["chunk_latency_ms_b64"],
                    final_dp["action_delta_l2"],
                ],
            ],
        )
        wb_run.log(
            {
                "final_eval/comparison_table": comp_table,
                "final_eval/act_avg_success_once": final_act["avg_success_once"],
                "final_eval/dp_avg_success_once": final_dp["avg_success_once"],
                "media/vla_2x2_showcase_video": wandb.Video(
                    str(out_dir / "maniskill_vla_multitask_showcase.mp4"), fps=20, format="mp4"
                ),
                "media/vla_filmstrip": wandb.Image(str(out_dir / "maniskill_vla_filmstrip.png")),
                "media/vla_comparison_curves": wandb.Image(str(comp_path)),
            }
        )
        wb_run.finish()

    print("\n=== MULTI-TASK VLA (ACT vs DIFFUSION POLICY) SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
