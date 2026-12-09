"""ManiSkill 3 PickCube-v1 Two-Stage Teacher-Student Visuomotor RL with Full Weights & Biases (W&B) Observability.

Stage 1: Privileged State PPO Teacher (512 GPU envs, pd_ee_delta_pos)
Stage 2: Pure 128x128 RGB-D SpatialSoftmax Student via Online DAgger (zero cube pose at inference)
Logs all train/eval losses, rewards, RL observables, live RGB-D sensor snapshots, filmstrip & eval MP4 to W&B.
"""

from __future__ import annotations

import argparse
import json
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
from torch.distributions.normal import Normal

try:
    import wandb
except ImportError:
    wandb = None


def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Module:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def wb_log(wb_run, data: dict, step: int | None = None) -> None:
    if wb_run is not None:
        if step is not None:
            wb_run.log(data, step=step)
        else:
            wb_run.log(data)


# ---------------------------------------------------------------------------
# Stage 1: Privileged State PPO Teacher
# ---------------------------------------------------------------------------
class StateTeacherPPO(nn.Module):
    def __init__(self, state_dim: int, act_dim: int) -> None:
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(state_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(state_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, act_dim), std=0.01 * np.sqrt(2)),
        )
        self.actor_logstd = nn.Parameter(torch.ones(1, act_dim) * -0.5)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def get_action_and_value(
        self, x: torch.Tensor, action: torch.Tensor | None = None, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(x)
        std = torch.exp(self.actor_logstd.expand_as(mean).clamp(-5.0, 1.0))
        probs = Normal(mean, std)
        if action is None:
            action = mean if deterministic else probs.sample()
        return action, probs.log_prob(action).sum(-1), probs.entropy().sum(-1), self.critic(x)


def train_state_teacher(
    env_id: str,
    control_mode: str,
    num_envs: int = 512,
    num_steps: int = 50,
    total_timesteps: int = 3_000_000,
    lr: float = 3e-4,
    wb_run=None,
) -> tuple[StateTeacherPPO, dict]:
    device = torch.device("cuda")
    env = gym.make(
        env_id,
        num_envs=num_envs,
        obs_mode="state",
        control_mode=control_mode,
        sim_backend="physx_cuda",
        reconfiguration_freq=None,
    )
    env = ManiSkillVectorEnv(env, num_envs, ignore_terminations=True, record_metrics=True)
    obs, _ = env.reset(seed=42)

    state_dim = obs.shape[-1]
    act_dim = env.single_action_space.shape[0]
    print(f"[Stage 1 Teacher PPO] env={env_id} ctrl={control_mode} num_envs={num_envs} state={state_dim} act={act_dim}", flush=True)

    teacher = StateTeacherPPO(state_dim, act_dim).to(device)
    optimizer = optim.Adam(teacher.parameters(), lr=lr, eps=1e-5)

    batch_size = num_envs * num_steps
    num_minibatches = 32
    minibatch_size = batch_size // num_minibatches
    num_iterations = max(1, total_timesteps // batch_size)

    obs_buf = torch.zeros((num_steps, num_envs, state_dim), device=device)
    act_buf = torch.zeros((num_steps, num_envs, act_dim), device=device)
    logp_buf = torch.zeros((num_steps, num_envs), device=device)
    rew_buf = torch.zeros((num_steps, num_envs), device=device)
    done_buf = torch.zeros((num_steps, num_envs), device=device)
    val_buf = torch.zeros((num_steps, num_envs), device=device)
    fin_val_buf = torch.zeros((num_steps, num_envs), device=device)

    next_obs = obs
    next_done = torch.zeros(num_envs, device=device)
    global_step = 0
    t0 = time.time()
    hist_steps, hist_succ = [], []
    gamma, gae_lambda = 0.8, 0.9
    best_succ = -1.0
    best_teacher_sd = None
    high_succ_streak = 0

    for it in range(1, num_iterations + 1):
        # Cosine LR decay prevents late-stage PPO collapse after convergence
        lr_now = 5e-5 + 0.5 * (lr - 5e-5) * (1.0 + np.cos(np.pi * (it - 1) / max(1, num_iterations - 1)))
        for pg in optimizer.param_groups:
            pg["lr"] = float(lr_now)

        teacher.eval()
        fin_val_buf.zero_()
        ep_succ_once = torch.zeros(num_envs, dtype=torch.bool, device=device)
        ep_succ_end = torch.zeros(num_envs, dtype=torch.bool, device=device)
        grasped_steps = 0.0

        for step in range(num_steps):
            global_step += num_envs
            obs_buf[step] = next_obs
            done_buf[step] = next_done
            with torch.no_grad():
                act, logp, _, val = teacher.get_action_and_value(next_obs)
                val_buf[step] = val.flatten()
            act_buf[step] = act
            logp_buf[step] = logp

            next_obs, rew, term, trunc, info = env.step(torch.clamp(act, -1.0, 1.0))
            rew_buf[step] = rew.view(-1)
            done_mask = term | trunc
            next_done = done_mask.float()
            # Index 18 in PickCube-v1 state is `is_grasped`
            grasped_steps += float((next_obs[:, 18] > 0.5).float().mean().item())
            if "final_info" in info and done_mask.any():
                fi = info["final_info"]
                if "success" in fi:
                    fs = fi["success"].bool()
                    ep_succ_once[done_mask] |= fs[done_mask]
                    ep_succ_end[done_mask] = fs[done_mask]
            elif "success" in info:
                s = info["success"].bool()
                ep_succ_once |= s
                ep_succ_end = s
            if "final_observation" in info and done_mask.any():
                with torch.no_grad():
                    fv = teacher.get_value(info["final_observation"]).view(-1)
                fin_val_buf[step, done_mask] = fv[done_mask]

        with torch.no_grad():
            next_val = teacher.get_value(next_obs).reshape(1, -1)
            adv = torch.zeros_like(rew_buf)
            lastgaelam = 0.0
            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    nextnonterm = 1.0 - next_done
                    nextvals = next_val
                else:
                    nextnonterm = 1.0 - done_buf[t + 1]
                    nextvals = val_buf[t + 1]
                real_nv = nextnonterm * nextvals + (1.0 - nextnonterm) * fin_val_buf[t]
                delta = rew_buf[t] + gamma * real_nv - val_buf[t]
                adv[t] = lastgaelam = delta + gamma * gae_lambda * nextnonterm * lastgaelam
            ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, state_dim)
        b_act = act_buf.reshape(-1, act_dim)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret.reshape(-1)
        b_val = val_buf.reshape(-1)

        teacher.train()
        b_inds = np.arange(batch_size)
        pg_losses, v_losses, ent_vals, kl_vals, clip_fracs = [], [], [], [], []
        for _ in range(8):
            np.random.shuffle(b_inds)
            approx_kl = 0.0
            for start in range(0, batch_size, minibatch_size):
                mb = b_inds[start : start + minibatch_size]
                _, newlogp, entropy, newval = teacher.get_action_and_value(b_obs[mb], b_act[mb])
                logratio = newlogp - b_logp[mb]
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - logratio).mean().item())
                    clip_frac = float(((ratio - 1.0).abs() > 0.2).float().mean().item())
                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 0.8, 1.2)).mean()
                nv = newval.view(-1)
                vl_u = (nv - b_ret[mb]) ** 2
                vl_c = (b_val[mb] + torch.clamp(nv - b_val[mb], -0.2, 0.2) - b_ret[mb]) ** 2
                v_loss = 0.5 * torch.max(vl_u, vl_c).mean()
                loss = pg + 0.5 * v_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(teacher.parameters(), 0.5)
                optimizer.step()

                pg_losses.append(float(pg.item()))
                v_losses.append(float(v_loss.item()))
                ent_vals.append(float(entropy.mean().item()))
                kl_vals.append(approx_kl)
                clip_fracs.append(clip_frac)
            if approx_kl > 0.2:
                break

        s_once = float(ep_succ_once.float().mean().item())
        s_end = float(ep_succ_end.float().mean().item())
        ep_rets = rew_buf.sum(dim=0)
        mean_r = float(ep_rets.mean().item())
        max_r = float(ep_rets.max().item())
        sps = global_step / max(1e-6, time.time() - t0)
        # PickCube-v1 state indices: [-6:-3]=tcp_to_obj_pos, [-3:]=obj_to_goal_pos
        tcp_to_obj_dist = float(torch.linalg.norm(b_obs[:, -6:-3], dim=-1).mean().item())
        obj_to_goal_dist = float(torch.linalg.norm(b_obs[:, -3:], dim=-1).mean().item())
        act_std_mean = float(torch.exp(teacher.actor_logstd).mean().item())

        hist_steps.append(global_step)
        hist_succ.append(s_once)
        if s_once >= best_succ:
            best_succ = s_once
            best_teacher_sd = {k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()}
        if s_once >= 0.96 and s_end >= 0.85:
            high_succ_streak += 1
        else:
            high_succ_streak = 0
        wb_log(
            wb_run,
            {
                "stage1_teacher/step": global_step,
                "stage1_teacher/lr": float(lr_now),
                "stage1_teacher/loss_policy": float(np.mean(pg_losses)),
                "stage1_teacher/loss_value": float(np.mean(v_losses)),
                "stage1_teacher/loss_total": float(np.mean(pg_losses) + 0.5 * np.mean(v_losses)),
                "stage1_teacher/entropy": float(np.mean(ent_vals)),
                "stage1_teacher/approx_kl": float(np.mean(kl_vals)),
                "stage1_teacher/clip_frac": float(np.mean(clip_fracs)),
                "stage1_teacher/reward_ep_mean": mean_r,
                "stage1_teacher/reward_ep_max": max_r,
                "stage1_teacher/success_once": s_once,
                "stage1_teacher/success_at_end": s_end,
                "stage1_teacher/sps": sps,
                "stage1_obs/is_grasped_rate": grasped_steps / num_steps,
                "stage1_obs/tcp_to_obj_dist_m": tcp_to_obj_dist,
                "stage1_obs/obj_to_goal_dist_m": obj_to_goal_dist,
                "stage1_obs/value_pred_mean": float(b_val.mean().item()),
                "stage1_obs/action_abs_mean": float(b_act.abs().mean().item()),
                "stage1_obs/action_std_mean": act_std_mean,
            },
        )
        if it == 1 or it % 10 == 0 or it == num_iterations or high_succ_streak >= 3:
            print(
                f"  [Teacher {it:3d}/{num_iterations}] steps={global_step:,} | sps={int(sps):,} | "
                f"ret={mean_r:.2f} | succ_once={s_once*100:.1f}% | succ_end={s_end*100:.1f}%",
                flush=True,
            )
        if high_succ_streak >= 3:
            print(f"  [Teacher Early Stop] Reached >=96% succ_once & >=85% succ_end for 3 consecutive iters!", flush=True)
            break

    wall_s = time.time() - t0
    env.close()

    if best_teacher_sd is not None:
        teacher.load_state_dict({k: v.to(device) for k, v in best_teacher_sd.items()})

    # Deterministic eval of best teacher (read final_info on auto-reset step!)
    eval_env = gym.make(env_id, num_envs=64, obs_mode="state", control_mode=control_mode, sim_backend="physx_cuda")
    eval_env = ManiSkillVectorEnv(eval_env, 64, ignore_terminations=True, record_metrics=True)
    e_obs, _ = eval_env.reset(seed=100)
    t_so = torch.zeros(64, dtype=torch.bool, device=device)
    t_se = torch.zeros(64, dtype=torch.bool, device=device)
    t_rets = torch.zeros(64, device=device)
    teacher.eval()
    with torch.no_grad():
        for _ in range(50):
            a, _, _, _ = teacher.get_action_and_value(e_obs, deterministic=True)
            e_obs, rew, term, trunc, info = eval_env.step(torch.clamp(a, -1.0, 1.0))
            t_rets += rew
            dm = term | trunc
            if "final_info" in info and dm.any() and "success" in info["final_info"]:
                fs = info["final_info"]["success"].bool()
                t_so[dm] |= fs[dm]
                t_se[dm] = fs[dm]
            elif "success" in info:
                s = info["success"].bool()
                t_so |= s
                t_se = s
    eval_env.close()

    stats = {
        "total_steps": global_step,
        "wall_s": round(wall_s, 2),
        "avg_sps": round(global_step / max(1e-6, wall_s), 1),
        "eval_success_once": round(float(t_so.float().mean().item()), 4),
        "eval_success_end": round(float(t_se.float().mean().item()), 4),
        "eval_mean_return": round(float(t_rets.mean().item()), 3),
        "hist_steps": hist_steps,
        "hist_succ": hist_succ,
    }
    wb_log(
        wb_run,
        {
            "stage1_teacher_eval/success_once": stats["eval_success_once"],
            "stage1_teacher_eval/success_at_end": stats["eval_success_end"],
            "stage1_teacher_eval/mean_return": stats["eval_mean_return"],
        },
    )
    print(
        f"[Stage 1 Done] wall={stats['wall_s']}s | Teacher Eval succ_once={stats['eval_success_once']*100:.1f}% "
        f"| succ_end={stats['eval_success_end']*100:.1f}% | ret={stats['eval_mean_return']:.2f}",
        flush=True,
    )
    return teacher, stats


# ---------------------------------------------------------------------------
# Stage 2: 128x128 RGB-D SpatialSoftmax Student (Zero Privileged Info!)
# ---------------------------------------------------------------------------
class SpatialSoftmax(nn.Module):
    """Differentiable 2D keypoint extractor preserving exact pixel coordinates of objects."""

    def __init__(self, height: int, width: int, channel: int) -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.channel = channel
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, width), np.linspace(-1.0, 1.0, height))
        self.register_buffer("pos_x", torch.from_numpy(pos_x.reshape(-1)).float())
        self.register_buffer("pos_y", torch.from_numpy(pos_y.reshape(-1)).float())

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        attn = F.softmax(feat.reshape(b, c, h * w), dim=-1)
        exp_x = torch.sum(attn * self.pos_x, dim=-1)
        exp_y = torch.sum(attn * self.pos_y, dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)


class VisualStudentNet(nn.Module):
    """Pure 128x128 RGB-D + robot proprioception visuomotor policy (zero cube position)."""

    def __init__(self, img_channels: int, img_h: int, img_w: int, state_dim: int, act_dim: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            layer_init(nn.Conv2d(img_channels, 32, kernel_size=3, stride=2, padding=1)),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
            layer_init(nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            layer_init(nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1)),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            layer_init(nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
        )
        with torch.no_grad():
            dummy = self.conv(torch.zeros((1, img_channels, img_h, img_w)))
            _, c, fh, fw = dummy.shape
        self.spatial_softmax = SpatialSoftmax(fh, fw, c)
        self.state_mlp = nn.Sequential(
            layer_init(nn.Linear(state_dim, 256)),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            layer_init(nn.Linear(256, 128)),
            nn.ReLU(inplace=True),
        )
        fused_dim = 2 * c + c + 128
        self.head = nn.Sequential(
            layer_init(nn.Linear(fused_dim, 256)),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            layer_init(nn.Linear(256, 256)),
            nn.ReLU(inplace=True),
            layer_init(nn.Linear(256, act_dim), std=0.05),
            nn.Tanh(),
        )

    def _preprocess(self, rgb: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        r = rgb.float() / 255.0
        d = torch.clamp(depth.float() / 2000.0, 0.0, 1.0)
        return torch.cat([r, d], dim=-1).permute(0, 3, 1, 2).contiguous()

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        x = self._preprocess(rgb, depth)
        fmap = self.conv(x)
        kp = self.spatial_softmax(fmap)
        gpool = fmap.mean(dim=(-2, -1))
        s = self.state_mlp(state.float())
        return self.head(torch.cat([kp, gpool, s], dim=-1))


def make_rgbd_env(
    env_id: str,
    num_envs: int,
    img_size: int = 128,
    control_mode: str = "pd_ee_delta_pos",
    render_mode: str = "rgb_array",
) -> ManiSkillVectorEnv:
    env = gym.make(
        env_id,
        num_envs=num_envs,
        obs_mode="rgbd",
        control_mode=control_mode,
        sim_backend="physx_cuda",
        render_mode=render_mode,
        sensor_configs={"width": img_size, "height": img_size},
        reconfiguration_freq=None,
    )
    env = FlattenRGBDObservationWrapper(env, rgb=True, depth=True, state=True)
    env = ManiSkillVectorEnv(env, num_envs, ignore_terminations=True, record_metrics=True)
    return env


def build_privileged_teacher_state(env: ManiSkillVectorEnv, student_state: torch.Tensor) -> torch.Tensor:
    u = env.unwrapped
    obj_pose = u.cube.pose.raw_pose
    obj_pos = u.cube.pose.p
    tcp_pos = u.agent.tcp.pose.p
    goal_pos = u.goal_site.pose.p
    return torch.cat([student_state.float(), obj_pose, obj_pos - tcp_pos, goal_pos - obj_pos], dim=-1)


def eval_visual_student(
    student: VisualStudentNet,
    env_id: str,
    img_size: int,
    control_mode: str,
    eval_envs: int = 64,
    seed: int = 100,
) -> dict:
    student.eval()
    env = make_rgbd_env(env_id, num_envs=eval_envs, img_size=img_size, control_mode=control_mode)
    obs, _ = env.reset(seed=seed)
    so = torch.zeros(eval_envs, dtype=torch.bool, device="cuda")
    se = torch.zeros(eval_envs, dtype=torch.bool, device="cuda")
    rets = torch.zeros(eval_envs, device="cuda")
    grasped = 0.0
    act_norms = []
    with torch.no_grad():
        for _ in range(50):
            act = student(obs["rgb"], obs["depth"], obs["state"])
            act_norms.append(float(act.abs().mean().item()))
            obs, rew, term, trunc, info = env.step(torch.clamp(act, -1.0, 1.0))
            rets += rew
            grasped += float((obs["state"][:, 18] > 0.5).float().mean().item())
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
    return {
        "eval_envs": eval_envs,
        "success_once_rate": round(float(so.float().mean().item()), 4),
        "success_at_end_rate": round(float(se.float().mean().item()), 4),
        "mean_return": round(float(rets.mean().item()), 3),
        "is_grasped_rate": round(grasped / 50.0, 4),
        "action_abs_mean": round(float(np.mean(act_norms)), 4),
    }


def make_sensor_panel(cam_rgb: np.ndarray, cam_depth: np.ndarray) -> np.ndarray:
    """Create crisp side-by-side Agent RGB + Viridis Depth image for W&B logging."""
    rgb_im = Image.fromarray(cam_rgb).resize((256, 256), Image.Resampling.BILINEAR)
    d_norm = np.clip(cam_depth.squeeze(-1).astype(np.float32) / 1500.0, 0.0, 1.0)
    d_cmap = (plt.cm.viridis(1.0 - d_norm)[:, :, :3] * 255).astype(np.uint8)
    dep_im = Image.fromarray(d_cmap).resize((256, 256), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (512, 256), (15, 23, 42))
    canvas.paste(rgb_im, (0, 0))
    canvas.paste(dep_im, (256, 0))
    return np.asarray(canvas)


def annotate_pickcube_frame(
    rgb_3p: np.ndarray,
    cam_rgb: np.ndarray,
    cam_depth: np.ndarray,
    step: int,
    ep_idx: int,
    rew: float,
    success: bool,
    img_size: int,
) -> np.ndarray:
    h = 480
    main_im = Image.fromarray(rgb_3p).resize((h, h), Image.Resampling.LANCZOS)
    a_rgb = Image.fromarray(cam_rgb).resize((240, 240), Image.Resampling.BILINEAR)
    d_norm = np.clip(cam_depth.squeeze(-1).astype(np.float32) / 1500.0, 0.0, 1.0)
    d_cmap = (plt.cm.viridis(1.0 - d_norm)[:, :, :3] * 255).astype(np.uint8)
    a_dep = Image.fromarray(d_cmap).resize((240, 240), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (h + 240, h), (15, 23, 42))
    canvas.paste(main_im, (0, 0))
    canvas.paste(a_rgb, (h, 0))
    canvas.paste(a_dep, (h, 240))

    draw = ImageDraw.Draw(canvas, "RGBA")
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    badge_bg = (22, 163, 74, 225) if success else (15, 23, 42, 210)
    draw.rectangle([10, 10, 445, 62], fill=badge_bg, outline=(147, 197, 253, 220), width=2)
    status = "SUCCESS (GOAL REACHED!)" if success else "VISUAL SERVOING..."
    draw.text((20, 16), f"ManiSkill3 PickCube-v1 Pure RGB-D | Ep {ep_idx}", fill=(255, 255, 255, 255), font=font)
    draw.text((20, 38), f"Step {step:02d}/50 | r={rew:.2f} | {status}", fill=(224, 242, 254, 255), font=font)

    draw.rectangle([h + 6, 6, h + 200, 30], fill=(15, 23, 42, 200))
    draw.text((h + 12, 10), f"Agent RGB ({img_size}x{img_size})", fill=(255, 255, 255, 255), font=font)
    draw.rectangle([h + 6, 246, h + 216, 270], fill=(15, 23, 42, 200))
    draw.text((h + 12, 250), f"Agent Depth ({img_size}x{img_size})", fill=(255, 255, 255, 255), font=font)
    return np.asarray(canvas)


def record_student_showcase(
    student: VisualStudentNet,
    env_id: str,
    img_size: int,
    control_mode: str,
    out_dir: Path,
    n_record_eps: int = 4,
) -> list[bool]:
    student.eval()
    rec_env = make_rgbd_env(env_id, num_envs=1, img_size=img_size, control_mode=control_mode)
    frames: list[np.ndarray] = []
    ep_results: list[tuple[bool, list[np.ndarray]]] = []

    with torch.no_grad():
        for ep in range(n_record_eps):
            obs, _ = rec_env.reset(seed=200 + ep)
            ep_succ = False
            cur_frames: list[np.ndarray] = []
            for step in range(50):
                act = student(obs["rgb"], obs["depth"], obs["state"])
                obs, rew, term, trunc, info = rec_env.step(torch.clamp(act, -1.0, 1.0))
                if "final_info" in info and bool((term | trunc)[0].item()) and "success" in info["final_info"]:
                    if bool(info["final_info"]["success"][0].item()):
                        ep_succ = True
                elif "success" in info and bool(info["success"][0].item()):
                    ep_succ = True
                rgb_3p = rec_env.render()[0].cpu().numpy()
                cam_rgb = obs["rgb"][0].cpu().numpy()
                cam_depth = obs["depth"][0].cpu().numpy()
                fr = annotate_pickcube_frame(
                    rgb_3p, cam_rgb, cam_depth, step + 1, ep + 1, float(rew[0].item()), ep_succ, img_size
                )
                frames.append(fr)
                cur_frames.append(fr)
            ep_results.append((ep_succ, cur_frames))
    rec_env.close()

    imageio.mimsave(str(out_dir / "maniskill_pickcube_rgbd.mp4"), frames, fps=20, codec="libx264", quality=8)
    gif_frames = [np.asarray(Image.fromarray(f).resize((480, 320), Image.Resampling.LANCZOS)) for f in frames[::3]]
    imageio.mimsave(str(out_dir / "maniskill_pickcube_rgbd.gif"), gif_frames, duration=150, loop=0)

    chosen = ep_results[0][1]
    for ok, flist in ep_results:
        if ok:
            chosen = flist
            break
    key_indices = [0, 10, 22, 44]
    grid = Image.new("RGB", (720 * 2, 480 * 2), (15, 23, 42))
    for i, ki in enumerate(key_indices):
        grid.paste(Image.fromarray(chosen[ki]), ((i % 2) * 720, (i // 2) * 480))
    grid.save(str(out_dir / "maniskill_pickcube_filmstrip.png"), optimize=True)
    return [ok for ok, _ in ep_results]


def train_dagger_student(
    teacher: StateTeacherPPO,
    env_id: str,
    control_mode: str,
    img_size: int = 128,
    num_envs: int = 128,
    n_rounds: int = 12,
    epochs_per_round: int = 12,
    batch_size: int = 256,
    out_dir: Path = Path("logs/maniskill_pickcube_rgbd"),
    wb_run=None,
) -> tuple[VisualStudentNet, dict]:
    device = torch.device("cuda")
    teacher.eval()
    env = make_rgbd_env(env_id, num_envs=num_envs, img_size=img_size, control_mode=control_mode)
    obs, _ = env.reset(seed=777)

    state_dim = obs["state"].shape[-1]
    act_dim = env.single_action_space.shape[0]
    student = VisualStudentNet(4, img_size, img_size, state_dim, act_dim).to(device)
    optimizer = optim.AdamW(student.parameters(), lr=1e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")

    max_samples = n_rounds * num_envs * 50
    buf_rgb = torch.empty((max_samples, img_size, img_size, 3), dtype=torch.uint8, device=device)
    buf_depth = torch.empty((max_samples, img_size, img_size, 1), dtype=torch.int16, device=device)
    buf_state = torch.empty((max_samples, state_dim), dtype=torch.float32, device=device)
    buf_act = torch.empty((max_samples, act_dim), dtype=torch.float32, device=device)
    buf_count = 0

    betas = [1.0, 0.7, 0.45, 0.25, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    hist_round, hist_eval_so, hist_eval_se, hist_loss = [], [], [], []
    best_so = -1.0
    best_state_dict = None
    t0 = time.time()

    print(
        f"[Stage 2 Online DAgger] img={img_size}x{img_size} RGB-D | num_envs={num_envs} | "
        f"rounds={n_rounds} | max_frames={max_samples:,}",
        flush=True,
    )

    for r in range(1, n_rounds + 1):
        beta = betas[min(r - 1, len(betas) - 1)]
        student.eval()
        obs, _ = env.reset(seed=1000 + r)
        snap_rgb, snap_depth = None, None
        rollout_rew = torch.zeros(num_envs, device=device)
        rollout_grasped = 0.0

        for step in range(50):
            priv_state = build_privileged_teacher_state(env, obs["state"])
            with torch.no_grad():
                t_act, _, _, _ = teacher.get_action_and_value(priv_state, deterministic=True)
                t_act = torch.clamp(t_act, -1.0, 1.0)
                s_act = student(obs["rgb"], obs["depth"], obs["state"])

            end = buf_count + num_envs
            buf_rgb[buf_count:end] = obs["rgb"]
            buf_depth[buf_count:end] = obs["depth"]
            buf_state[buf_count:end] = obs["state"]
            buf_act[buf_count:end] = t_act
            buf_count = end

            if step == 20:
                snap_rgb = obs["rgb"][0].detach().cpu().numpy()
                snap_depth = obs["depth"][0].detach().cpu().numpy()

            if beta >= 1.0:
                exec_act = t_act
            elif beta <= 0.0:
                exec_act = s_act
            else:
                use_t = (torch.rand((num_envs, 1), device=device) < beta).float()
                exec_act = use_t * t_act + (1.0 - use_t) * s_act

            obs, rew, _, _, _ = env.step(torch.clamp(exec_act, -1.0, 1.0))
            rollout_rew += rew.view(-1)
            rollout_grasped += float((obs["state"][:, 18] > 0.5).float().mean().item())

        lr_now = 2e-4 + 0.5 * (1e-3 - 2e-4) * (1.0 + np.cos(np.pi * (r - 1) / max(1, n_rounds - 1)))
        for pg in optimizer.param_groups:
            pg["lr"] = float(lr_now)

        student.train()
        mse_hist, l1_hist, tot_hist = [], [], []
        for _ in range(epochs_per_round):
            perm = torch.randperm(buf_count, device=device)
            n_use = min(buf_count, 32768)
            for start in range(0, n_use, batch_size):
                idx = perm[start : start + batch_size]
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    pred = student(buf_rgb[idx], buf_depth[idx], buf_state[idx])
                    target = buf_act[idx]
                    mse_l = F.mse_loss(pred, target)
                    l1_l = F.l1_loss(pred, target)
                    loss = mse_l + 0.25 * l1_l
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                mse_hist.append(float(mse_l.item()))
                l1_hist.append(float(l1_l.item()))
                tot_hist.append(float(loss.item()))

        mean_loss = float(np.mean(tot_hist))
        ev = eval_visual_student(student, env_id, img_size, control_mode, eval_envs=64, seed=100)
        hist_round.append(r)
        hist_eval_so.append(ev["success_once_rate"])
        hist_eval_se.append(ev["success_at_end_rate"])
        hist_loss.append(round(mean_loss, 5))

        if ev["success_once_rate"] >= best_so:
            best_so = ev["success_once_rate"]
            best_state_dict = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

        log_payload = {
            "stage2_dagger/round": r,
            "stage2_dagger/beta": beta,
            "stage2_dagger/dataset_frames": buf_count,
            "stage2_dagger/lr": float(lr_now),
            "stage2_dagger/loss_total": mean_loss,
            "stage2_dagger/loss_mse": float(np.mean(mse_hist)),
            "stage2_dagger/loss_l1": float(np.mean(l1_hist)),
            "stage2_dagger/rollout_return_mean": float(rollout_rew.mean().item()),
            "stage2_obs/rollout_is_grasped_rate": rollout_grasped / 50.0,
            "stage2_obs/eval_is_grasped_rate": ev["is_grasped_rate"],
            "stage2_obs/eval_action_abs_mean": ev["action_abs_mean"],
            "stage2_eval/success_once": ev["success_once_rate"],
            "stage2_eval/success_at_end": ev["success_at_end_rate"],
            "stage2_eval/mean_return": ev["mean_return"],
        }
        if wb_run is not None and wandb is not None and snap_rgb is not None and (r == 1 or r % 2 == 0):
            panel = make_sensor_panel(snap_rgb, snap_depth)
            log_payload["media/dagger_rgbd_sensor_snapshot"] = wandb.Image(
                panel, caption=f"Round {r} (beta={beta:.2f}) | Left: Agent RGB | Right: Agent Depth (Viridis)"
            )
        wb_log(wb_run, log_payload)

        print(
            f"  [DAgger Round {r:2d}/{n_rounds}] beta={beta:.2f} frames={buf_count:,} | "
            f"loss={mean_loss:.4f} | Pure-RGBD Eval succ_once={ev['success_once_rate']*100:.1f}% "
            f"| succ_end={ev['success_at_end_rate']*100:.1f}% | ret={ev['mean_return']:.2f}",
            flush=True,
        )

    wall_s = time.time() - t0
    env.close()

    if best_state_dict is not None:
        student.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})

    ckpt_path = out_dir / "pickcube_rgbd_student.pt"
    torch.save(
        {
            "model_state_dict": student.state_dict(),
            "img_size": img_size,
            "state_dim": state_dim,
            "act_dim": act_dim,
            "control_mode": control_mode,
        },
        ckpt_path,
    )

    stats = {
        "img_size": img_size,
        "rounds": n_rounds,
        "total_dagger_frames": buf_count,
        "wall_s": round(wall_s, 2),
        "hist_round": hist_round,
        "hist_eval_succ_once": hist_eval_so,
        "hist_eval_succ_end": hist_eval_se,
        "hist_loss": hist_loss,
        "ckpt_bytes": ckpt_path.stat().st_size,
    }
    return student, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_id", type=str, default="PickCube-v1")
    parser.add_argument("--control_mode", type=str, default="pd_ee_delta_pos")
    parser.add_argument("--teacher_envs", type=int, default=512)
    parser.add_argument("--teacher_steps", type=int, default=3_000_000)
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--dagger_envs", type=int, default=128)
    parser.add_argument("--dagger_rounds", type=int, default=12)
    parser.add_argument("--out_dir", type=str, default="logs/maniskill_pickcube_rgbd")
    parser.add_argument("--wandb_project", type=str, default="OmniEmbodiedAISimulation")
    parser.add_argument("--wandb_run_name", type=str, default="maniskill3-pickcube-rgbd-dagger")
    parser.add_argument("--wandb_mode", type=str, default="online", choices=["online", "offline", "disabled"])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    wb_run = None
    if args.wandb_mode != "disabled" and wandb is not None:
        wb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            mode=args.wandb_mode,
            config=vars(args),
            tags=["maniskill3", "pickcube-v1", "rgbd", "teacher-student", "dagger"],
        )
        print(f"[W&B] Run initialized: {wb_run.url}", flush=True)

    teacher, t_stats = train_state_teacher(
        args.env_id,
        args.control_mode,
        num_envs=args.teacher_envs,
        total_timesteps=args.teacher_steps,
        wb_run=wb_run,
    )
    student, s_stats = train_dagger_student(
        teacher,
        args.env_id,
        args.control_mode,
        img_size=args.img_size,
        num_envs=args.dagger_envs,
        n_rounds=args.dagger_rounds,
        out_dir=out_dir,
        wb_run=wb_run,
    )

    del teacher
    torch.cuda.empty_cache()

    final_eval = eval_visual_student(student, args.env_id, args.img_size, args.control_mode, eval_envs=64, seed=100)
    rec_succ = record_student_showcase(student, args.env_id, args.img_size, args.control_mode, out_dir, n_record_eps=4)
    final_eval["recorded_ep_success"] = rec_succ

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4), dpi=160)
    t_steps_m = [s / 1e6 for s in t_stats["hist_steps"]]
    ax1.plot(t_steps_m, [x * 100.0 for x in t_stats["hist_succ"]], lw=2.3, color="#2563eb", label="Stage 1 Teacher (State PPO)")
    ax1.set_title("A. Stage 1 Privileged State Teacher PPO (512 Envs)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Environment Steps (Millions)")
    ax1.set_ylabel("Success Once (%)")
    ax1.set_ylim(-5, 105)
    ax1.legend(loc="lower right", fontsize=9.5)

    ax2.plot(
        s_stats["hist_round"],
        [x * 100.0 for x in s_stats["hist_eval_succ_once"]],
        marker="o",
        lw=2.3,
        color="#16a34a",
        label="Pure RGB-D Student (Success Once)",
    )
    ax2.plot(
        s_stats["hist_round"],
        [x * 100.0 for x in s_stats["hist_eval_succ_end"]],
        marker="s",
        ls="--",
        lw=1.9,
        color="#ea580c",
        label="Pure RGB-D Student (Success At End)",
    )
    ax2.axhline(14.06, color="#64748b", ls=":", lw=1.6, label="Direct RGB-D PPO Baseline (1.6M steps: 14.1%)")
    ax2.set_title("B. Stage 2 Online DAgger Pure 128x128 RGB-D Student", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Online DAgger Round (6,400 frames/round)")
    ax2.set_ylabel("Zero-Privilege Eval Success Rate (%)")
    ax2.set_ylim(-5, 105)
    ax2.legend(loc="lower right", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(str(out_dir / "maniskill_pickcube_curve.png"), dpi=160)
    plt.close(fig)

    wandb_url = wb_run.url if wb_run is not None else None
    if wb_run is not None and wandb is not None:
        ablation_table = wandb.Table(
            columns=["Method", "Observation", "Eval Success Once (%)", "Eval Success At End (%)", "Eval Mean Return"],
            data=[
                ["Direct RGB-D PPO (1.6M steps)", "64x64 RGB-D + Proprio (29D)", 14.06, 0.0, 20.26],
                [
                    "Stage 1 Privileged Teacher PPO (3.0M steps)",
                    "Privileged State (42D)",
                    round(t_stats["eval_success_once"] * 100.0, 2),
                    round(t_stats["eval_success_end"] * 100.0, 2),
                    t_stats["eval_mean_return"],
                ],
                [
                    "Stage 2 Online DAgger Student (12 rounds)",
                    f"{args.img_size}x{args.img_size} RGB-D + Proprio (29D, Zero Cube Pose)",
                    round(final_eval["success_once_rate"] * 100.0, 2),
                    round(final_eval["success_at_end_rate"] * 100.0, 2),
                    final_eval["mean_return"],
                ],
            ],
        )
        wb_run.log(
            {
                "final_eval/success_once": final_eval["success_once_rate"],
                "final_eval/success_at_end": final_eval["success_at_end_rate"],
                "final_eval/mean_return": final_eval["mean_return"],
                "final_eval/ablation_table": ablation_table,
                "media/pure_rgbd_eval_video": wandb.Video(
                    str(out_dir / "maniskill_pickcube_rgbd.mp4"), fps=20, format="mp4"
                ),
                "media/pure_rgbd_filmstrip": wandb.Image(str(out_dir / "maniskill_pickcube_filmstrip.png")),
                "media/training_and_dagger_curves": wandb.Image(str(out_dir / "maniskill_pickcube_curve.png")),
            }
        )
        wb_run.finish()

    summary = {
        "env_id": args.env_id,
        "control_mode": args.control_mode,
        "method": "Two-Stage State-PPO Teacher -> 128x128 RGB-D SpatialSoftmax Online DAgger Student",
        "wandb_url": wandb_url,
        "stage1_teacher": {k: v for k, v in t_stats.items() if not k.startswith("hist_")},
        "stage2_dagger_student": {k: v for k, v in s_stats.items() if not k.startswith("hist_")},
        "pure_rgbd_eval": final_eval,
        "direct_rgbd_ppo_baseline_eval_success_once": 0.1406,
    }
    (out_dir / "maniskill_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== MANISKILL3 RGB-D TEACHER-STUDENT SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
