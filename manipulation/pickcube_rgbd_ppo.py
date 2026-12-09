"""ManiSkill 3 PickCube-v1 GPU-parallel RGB-D Visual Grasping PPO (official pd_ee_delta_pos benchmark recipe)."""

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
import torch.optim as optim
from mani_skill.utils.wrappers.flatten import FlattenRGBDObservationWrapper
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
from PIL import Image, ImageDraw, ImageFont
from torch.distributions.normal import Normal


def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Module:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class NatureCNN(nn.Module):
    """Official ManiSkill 3 NatureCNN visual encoder for RGB-D + robot proprioception fusion."""

    def __init__(self, img_channels: int, img_h: int, img_w: int, state_dim: int, out_features: int = 256) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            layer_init(nn.Conv2d(img_channels, 32, kernel_size=8, stride=4)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, kernel_size=4, stride=2)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, kernel_size=3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flatten = self.cnn(torch.zeros((1, img_channels, img_h, img_w))).shape[1]

        self.visual_fc = nn.Sequential(layer_init(nn.Linear(n_flatten, out_features)), nn.ReLU())
        self.state_fc = (
            nn.Sequential(layer_init(nn.Linear(state_dim, 256)), nn.ReLU()) if state_dim > 0 else None
        )
        self.out_dim = out_features + (256 if state_dim > 0 else 0)

    def forward(self, img: torch.Tensor, state: torch.Tensor | None) -> torch.Tensor:
        v = self.visual_fc(self.cnn(img))
        if self.state_fc is not None and state is not None:
            return torch.cat([v, self.state_fc(state)], dim=-1)
        return v


class VisualPPOAgent(nn.Module):
    def __init__(self, img_channels: int, img_h: int, img_w: int, state_dim: int, act_dim: int) -> None:
        super().__init__()
        self.encoder = NatureCNN(img_channels, img_h, img_w, state_dim, out_features=256)
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(self.encoder.out_dim, 512)),
            nn.ReLU(),
            layer_init(nn.Linear(512, act_dim), std=0.01 * np.sqrt(2)),
        )
        self.actor_logstd = nn.Parameter(torch.ones(1, act_dim) * -0.5)
        self.critic = nn.Sequential(
            layer_init(nn.Linear(self.encoder.out_dim, 512)),
            nn.ReLU(),
            layer_init(nn.Linear(512, 1), std=1.0),
        )

    def _preprocess(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
        # obs["rgb"]: (B, H, W, 3) uint8; obs["depth"]: (B, H, W, 1) int16 (mm)
        rgb = obs["rgb"].float() / 255.0
        parts = [rgb]
        if "depth" in obs:
            depth = torch.clamp(obs["depth"].float() / 2000.0, 0.0, 1.0)
            parts.append(depth)
        img = torch.cat(parts, dim=-1).permute(0, 3, 1, 2).contiguous()
        state = obs["state"].float() if "state" in obs else None
        return img, state

    def get_value(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        img, state = self._preprocess(obs)
        return self.critic(self.encoder(img, state))

    def get_action_and_value(
        self, obs: dict[str, torch.Tensor], action: torch.Tensor | None = None, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        img, state = self._preprocess(obs)
        feat = self.encoder(img, state)
        mean = self.actor_mean(feat)
        std = torch.exp(self.actor_logstd.expand_as(mean).clamp(-5.0, 1.0))
        probs = Normal(mean, std)
        if action is None:
            action = mean if deterministic else probs.sample()
        return action, probs.log_prob(action).sum(-1), probs.entropy().sum(-1), self.critic(feat)


def make_env(
    env_id: str,
    num_envs: int,
    img_size: int = 64,
    control_mode: str = "pd_ee_delta_pos",
    render_mode: str = "rgb_array",
    include_state: bool = True,
    ignore_terminations: bool = True,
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
    env = FlattenRGBDObservationWrapper(env, rgb=True, depth=True, state=include_state)
    env = ManiSkillVectorEnv(env, num_envs, ignore_terminations=ignore_terminations, record_metrics=True)
    return env


def annotate_pickcube_frame(
    rgb_3p: np.ndarray,
    cam_rgb: np.ndarray,
    cam_depth: np.ndarray,
    step: int,
    ep_idx: int,
    rew: float,
    success: bool,
) -> np.ndarray:
    """Compose side-by-side 3rd-person view + agent RGB + depth colormap with crisp HUD."""
    h = 480
    main_im = Image.fromarray(rgb_3p).resize((h, h), Image.Resampling.LANCZOS)
    a_rgb = Image.fromarray(cam_rgb).resize((240, 240), Image.Resampling.NEAREST)
    d_norm = np.clip(cam_depth.squeeze(-1).astype(np.float32) / 1500.0, 0.0, 1.0)
    d_cmap = (plt.cm.viridis(1.0 - d_norm)[:, :, :3] * 255).astype(np.uint8)
    a_dep = Image.fromarray(d_cmap).resize((240, 240), Image.Resampling.NEAREST)

    canvas = Image.new("RGB", (h + 240, h), (15, 23, 42))
    canvas.paste(main_im, (0, 0))
    canvas.paste(a_rgb, (h, 0))
    canvas.paste(a_dep, (h, 240))

    draw = ImageDraw.Draw(canvas, "RGBA")
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    badge_bg = (22, 163, 74, 220) if success else (15, 23, 42, 205)
    draw.rectangle([10, 10, 410, 62], fill=badge_bg, outline=(147, 197, 253, 220), width=2)
    status = "SUCCESS (GOAL REACHED!)" if success else "REACHING & GRASPING..."
    draw.text((20, 16), f"ManiSkill3 PickCube-v1 RGB-D | Ep {ep_idx}", fill=(255, 255, 255, 255), font=font)
    draw.text((20, 38), f"Step {step:02d}/50 | r={rew:.2f} | {status}", fill=(224, 242, 254, 255), font=font)

    draw.rectangle([h + 6, 6, h + 178, 30], fill=(15, 23, 42, 200))
    draw.text((h + 12, 10), "Agent RGB (64x64)", fill=(255, 255, 255, 255), font=font)
    draw.rectangle([h + 6, 246, h + 194, 270], fill=(15, 23, 42, 200))
    draw.text((h + 12, 250), "Agent Depth (64x64)", fill=(255, 255, 255, 255), font=font)
    return np.asarray(canvas)


def evaluate_and_record(
    agent: VisualPPOAgent,
    env_id: str,
    img_size: int,
    control_mode: str,
    out_dir: Path,
    eval_envs: int = 64,
    n_record_eps: int = 4,
) -> dict:
    agent.eval()
    eval_env = make_env(
        env_id,
        num_envs=eval_envs,
        img_size=img_size,
        control_mode=control_mode,
        render_mode="rgb_array",
        ignore_terminations=True,
    )
    obs, _ = eval_env.reset(seed=100)
    success_once = torch.zeros(eval_envs, dtype=torch.bool, device="cuda")
    success_end = torch.zeros(eval_envs, dtype=torch.bool, device="cuda")
    ep_returns = torch.zeros(eval_envs, device="cuda")

    with torch.no_grad():
        for _ in range(50):
            act, _, _, _ = agent.get_action_and_value(obs, deterministic=True)
            obs, rew, term, trunc, info = eval_env.step(torch.clamp(act, -1.0, 1.0))
            ep_returns += rew
            if "success" in info:
                s = info["success"].bool()
                success_once |= s
                success_end = s
    eval_env.close()

    # Single-env visual video recording (4 consecutive episodes)
    rec_env = make_env(
        env_id,
        num_envs=1,
        img_size=img_size,
        control_mode=control_mode,
        render_mode="rgb_array",
        ignore_terminations=True,
    )
    frames: list[np.ndarray] = []
    ep_frames_all: list[tuple[bool, list[np.ndarray]]] = []
    with torch.no_grad():
        for ep in range(n_record_eps):
            obs, _ = rec_env.reset(seed=200 + ep)
            ep_succ = False
            cur_ep_frames: list[np.ndarray] = []
            for step in range(50):
                act, _, _, _ = agent.get_action_and_value(obs, deterministic=True)
                obs, rew, term, trunc, info = rec_env.step(torch.clamp(act, -1.0, 1.0))
                if "success" in info and bool(info["success"][0].item()):
                    ep_succ = True
                rgb_3p = rec_env.render()[0].cpu().numpy()
                cam_rgb = obs["rgb"][0].cpu().numpy()
                cam_depth = obs["depth"][0].cpu().numpy()
                frame = annotate_pickcube_frame(rgb_3p, cam_rgb, cam_depth, step + 1, ep + 1, float(rew[0].item()), ep_succ)
                frames.append(frame)
                cur_ep_frames.append(frame)
            ep_frames_all.append((ep_succ, cur_ep_frames))
    rec_env.close()

    imageio.mimsave(str(out_dir / "maniskill_pickcube_rgbd.mp4"), frames, fps=20, codec="libx264", quality=8)
    gif_frames = [np.asarray(Image.fromarray(f).resize((480, 320), Image.Resampling.LANCZOS)) for f in frames[::2]]
    imageio.mimsave(str(out_dir / "maniskill_pickcube_rgbd.gif"), gif_frames, duration=100, loop=0)

    # Pick first successful episode for 2x2 filmstrip (fallback to ep 0)
    chosen_frames = ep_frames_all[0][1]
    for ok, f_list in ep_frames_all:
        if ok:
            chosen_frames = f_list
            break
    key_indices = [0, 10, 22, 44]
    grid = Image.new("RGB", (720 * 2, 480 * 2), (15, 23, 42))
    for i, ki in enumerate(key_indices):
        grid.paste(Image.fromarray(chosen_frames[ki]), ((i % 2) * 720, (i // 2) * 480))
    grid.save(str(out_dir / "maniskill_pickcube_filmstrip.png"), optimize=True)

    return {
        "eval_envs": eval_envs,
        "success_once_rate": round(float(success_once.float().mean().item()), 4),
        "success_at_end_rate": round(float(success_end.float().mean().item()), 4),
        "mean_return": round(float(ep_returns.mean().item()), 3),
        "recorded_ep_success": [ok for ok, _ in ep_frames_all],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_id", type=str, default="PickCube-v1")
    parser.add_argument("--control_mode", type=str, default="pd_ee_delta_pos")
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--num_steps", type=int, default=50)
    parser.add_argument("--total_timesteps", type=int, default=1_600_000)
    parser.add_argument("--img_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out_dir", type=str, default="logs/maniskill_pickcube_rgbd")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(42)

    env = make_env(
        args.env_id,
        num_envs=args.num_envs,
        img_size=args.img_size,
        control_mode=args.control_mode,
        ignore_terminations=True,
    )
    obs, _ = env.reset(seed=42)

    img_h, img_w = obs["rgb"].shape[1], obs["rgb"].shape[2]
    img_c = 4 if "depth" in obs else 3
    state_dim = obs["state"].shape[-1] if "state" in obs else 0
    act_dim = env.single_action_space.shape[0]
    print(
        f"[ManiSkill3-RGBD] env={args.env_id} ctrl={args.control_mode} num_envs={args.num_envs} "
        f"img=({img_h},{img_w},{img_c}) state={state_dim} act={act_dim}",
        flush=True,
    )

    agent = VisualPPOAgent(img_c, img_h, img_w, state_dim, act_dim).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    batch_size = args.num_envs * args.num_steps
    num_minibatches = 32
    minibatch_size = batch_size // num_minibatches
    num_iterations = max(1, args.total_timesteps // batch_size)

    rgb_buf = torch.zeros((args.num_steps, args.num_envs, img_h, img_w, 3), dtype=torch.uint8, device=device)
    depth_buf = torch.zeros((args.num_steps, args.num_envs, img_h, img_w, 1), dtype=torch.int16, device=device)
    state_buf = torch.zeros((args.num_steps, args.num_envs, state_dim), dtype=torch.float32, device=device)
    actions_buf = torch.zeros((args.num_steps, args.num_envs, act_dim), dtype=torch.float32, device=device)
    logprobs_buf = torch.zeros((args.num_steps, args.num_envs), dtype=torch.float32, device=device)
    rewards_buf = torch.zeros((args.num_steps, args.num_envs), dtype=torch.float32, device=device)
    dones_buf = torch.zeros((args.num_steps, args.num_envs), dtype=torch.float32, device=device)
    values_buf = torch.zeros((args.num_steps, args.num_envs), dtype=torch.float32, device=device)
    final_values_buf = torch.zeros((args.num_steps, args.num_envs), dtype=torch.float32, device=device)

    next_obs = obs
    next_done = torch.zeros(args.num_envs, device=device)
    global_step = 0
    t0 = time.time()

    hist_steps, hist_ret, hist_succ, hist_succ_end = [], [], [], []
    gamma, gae_lambda = 0.8, 0.9
    target_kl = 0.2

    for it in range(1, num_iterations + 1):
        agent.eval()
        final_values_buf.zero_()
        ep_succ_once = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
        ep_succ_end = torch.zeros(args.num_envs, dtype=torch.bool, device=device)

        for step in range(args.num_steps):
            global_step += args.num_envs
            rgb_buf[step] = next_obs["rgb"]
            depth_buf[step] = next_obs["depth"]
            state_buf[step] = next_obs["state"]
            dones_buf[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values_buf[step] = value.flatten()
            actions_buf[step] = action
            logprobs_buf[step] = logprob

            next_obs, reward, term, trunc, info = env.step(torch.clamp(action, -1.0, 1.0))
            rewards_buf[step] = reward.view(-1)
            done_mask = term | trunc
            next_done = done_mask.float()

            if "success" in info:
                s = info["success"].bool()
                ep_succ_once |= s
                ep_succ_end = s

            if "final_observation" in info and done_mask.any():
                with torch.no_grad():
                    fin_val = agent.get_value(info["final_observation"]).view(-1)
                final_values_buf[step, done_mask] = fin_val[done_mask]

        # GAE with truncation value bootstrapping
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards_buf)
            lastgaelam = 0.0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones_buf[t + 1]
                    nextvalues = values_buf[t + 1]
                real_next_val = nextnonterminal * nextvalues + (1.0 - nextnonterminal) * final_values_buf[t]
                delta = rewards_buf[t] + gamma * real_next_val - values_buf[t]
                advantages[t] = lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values_buf

        b_rgb = rgb_buf.reshape(-1, img_h, img_w, 3)
        b_depth = depth_buf.reshape(-1, img_h, img_w, 1)
        b_state = state_buf.reshape(-1, state_dim)
        b_logprobs = logprobs_buf.reshape(-1)
        b_actions = actions_buf.reshape(-1, act_dim)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values_buf.reshape(-1)

        agent.train()
        b_inds = np.arange(batch_size)
        for _ in range(8):
            np.random.shuffle(b_inds)
            approx_kl_val = 0.0
            for start in range(0, batch_size, minibatch_size):
                mb_inds = b_inds[start : start + minibatch_size]
                mb_obs = {"rgb": b_rgb[mb_inds], "depth": b_depth[mb_inds], "state": b_state[mb_inds]}
                _, newlogprob, entropy, newvalue = agent.get_action_and_value(mb_obs, b_actions[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl_val = float(((ratio - 1.0) - logratio).mean().item())

                mb_adv = b_advantages[mb_inds]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 0.8, 1.2)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                newvalue = newvalue.view(-1)
                v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                v_clipped = b_values[mb_inds] + torch.clamp(newvalue - b_values[mb_inds], -0.2, 0.2)
                v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                loss = pg_loss + 0.5 * v_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()

            if approx_kl_val > target_kl:
                break

        mean_ret = float(rewards_buf.sum(dim=0).mean().item())
        succ_once = float(ep_succ_once.float().mean().item())
        succ_end = float(ep_succ_end.float().mean().item())
        hist_steps.append(global_step)
        hist_ret.append(mean_ret)
        hist_succ.append(succ_once)
        hist_succ_end.append(succ_end)

        if it == 1 or it % 5 == 0 or it == num_iterations:
            sps = int(global_step / max(1e-6, time.time() - t0))
            print(
                f"[Iter {it:3d}/{num_iterations}] steps={global_step:,} | sps={sps:,} | "
                f"ep_ret={mean_ret:.2f} | succ_once={succ_once*100:.1f}% | succ_end={succ_end*100:.1f}%",
                flush=True,
            )

    train_wall_s = time.time() - t0
    env.close()

    ckpt_path = out_dir / "pickcube_rgbd_ppo.pt"
    torch.save(
        {
            "model_state_dict": agent.state_dict(),
            "img_size": args.img_size,
            "state_dim": state_dim,
            "act_dim": act_dim,
            "control_mode": args.control_mode,
        },
        ckpt_path,
    )

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=160)
    steps_m = [s / 1e6 for s in hist_steps]
    ax1.plot(steps_m, hist_ret, lw=2.2, color="#2563eb")
    ax1.set_title("A. ManiSkill 3 PickCube-v1 RGB-D Return", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Environment Steps (Millions)")
    ax1.set_ylabel("Mean Episode Return (50-step)")

    ax2.plot(steps_m, [s * 100.0 for s in hist_succ], lw=2.2, color="#16a34a", label="Success Once (%)")
    ax2.plot(steps_m, [s * 100.0 for s in hist_succ_end], lw=1.8, color="#ea580c", ls="--", label="Success At End (%)")
    ax2.set_title("B. Visual Grasping Success Rate (%)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Environment Steps (Millions)")
    ax2.set_ylabel("Success Rate (%)")
    ax2.set_ylim(-5, 105)
    ax2.legend(loc="lower right", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(str(out_dir / "maniskill_pickcube_curve.png"), dpi=160)
    plt.close(fig)

    eval_metrics = evaluate_and_record(agent, args.env_id, args.img_size, args.control_mode, out_dir)
    summary = {
        "env_id": args.env_id,
        "control_mode": args.control_mode,
        "num_envs": args.num_envs,
        "img_size": args.img_size,
        "total_timesteps": global_step,
        "train_wall_s": round(train_wall_s, 2),
        "avg_sps": round(global_step / max(1e-6, train_wall_s), 1),
        "final_train_return": round(hist_ret[-1], 3),
        "final_train_success_once": round(hist_succ[-1], 4),
        "final_train_success_end": round(hist_succ_end[-1], 4),
        "eval": eval_metrics,
        "ckpt_bytes": ckpt_path.stat().st_size,
    }
    (out_dir / "maniskill_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== MANISKILL3 RGB-D SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
