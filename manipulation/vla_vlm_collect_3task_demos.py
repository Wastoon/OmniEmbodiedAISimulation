"""Direction A (Stage 1): Train 3 Privileged State PPO Experts on ManiSkill 3
(PickCube-v1, PushCube-v1, PullCube-v1) and collect a unified 750-trajectory (37,500-frame)
128x128 RGB-D 3-Task VLA dataset with diverse seen/unseen language templates and
zero-object-pose 29-dim proprioception.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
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
from PIL import Image
from torch.distributions.normal import Normal

try:
    import wandb
except ImportError:
    wandb = None


TASK_SPECS = [
    {
        "task_id": 0,
        "env_id": "PickCube-v1",
        "teacher_steps": 2_600_000,
        "seen_prompts": [
            "pick up the red cube and lift it to the green goal",
            "grasp the red cube and raise it to the green target",
            "grab the red block and lift it up to the green sphere",
            "pick the red cube off the table and move it to the green dot",
            "lift the red block into the air toward the green goal",
        ],
        "unseen_prompts": [
            "hoist the crimson square upward onto the emerald beacon",
            "seize the scarlet box and elevate it toward the verdant marker",
            "clutch the ruby die from the surface and carry it to the lime point",
        ],
    },
    {
        "task_id": 1,
        "env_id": "PushCube-v1",
        "teacher_steps": 1_800_000,
        "seen_prompts": [
            "push the red cube across the table to the target region",
            "slide the red cube forward into the circular goal zone",
            "push the red block along the desk onto the red and white target",
            "nudge the red cube away from the robot to the goal circle",
            "move the red block forward across the surface into the goal area",
        ],
        "unseen_prompts": [
            "shove the crimson box outward into the striped landing pad",
            "propel the scarlet square ahead toward the bullseye spot",
            "thrust the ruby object forward across the tabletop to the ring",
        ],
    },
    {
        "task_id": 2,
        "env_id": "PullCube-v1",
        "teacher_steps": 1_800_000,
        "seen_prompts": [
            "pull the red cube backward onto the goal target",
            "drag the red cube closer toward the robot onto the target region",
            "pull the red block back across the table into the goal circle",
            "draw the red cube inward onto the circular marker",
            "bring the red block back toward the arm base to the goal zone",
        ],
        "unseen_prompts": [
            "tug the crimson square back toward yourself onto the mat",
            "reel the scarlet box inward onto the destination disc",
            "haul the ruby piece rearward across the desk to the ring",
        ],
    },
]


def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Module:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class StateExpertPPO(nn.Module):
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


def unify_proprio_state(env_id: str, raw_state: torch.Tensor) -> torch.Tensor:
    """Map task-specific non-privileged state to unified 29-dim proprioception vector (ZERO object pose!).

    Layout (29D): [qpos(9), qvel(9), is_grasped(1), tcp_pose(7), goal_pos(3)]
      - PickCube-v1 raw_state (29D): already matches exact layout
      - PushCube-v1 raw_state (25D): [qpos(9), qvel(9), tcp_pose(7)] -> pad is_grasped=0, goal_pos=0
      - PullCube-v1 raw_state (28D): [qpos(9), qvel(9), tcp_pose(7), goal_pos(3)] -> insert is_grasped=0
    """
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


def reconstruct_privileged_state(env_id: str, env: ManiSkillVectorEnv, raw_rgbd_state: torch.Tensor) -> torch.Tensor:
    """Reconstruct exact privileged state vector for Expert action querying inside an RGB-D environment."""
    u = env.unwrapped
    if env_id == "PickCube-v1":
        obj_pose = u.cube.pose.raw_pose
        obj_pos = u.cube.pose.p
        tcp_pos = u.agent.tcp.pose.p
        goal_pos = u.goal_site.pose.p
        return torch.cat([raw_rgbd_state.float(), obj_pose, obj_pos - tcp_pos, goal_pos - obj_pos], dim=-1)
    if env_id == "PushCube-v1":
        goal_pos = u.goal_region.pose.p
        obj_pose = u.obj.pose.raw_pose
        return torch.cat([raw_rgbd_state.float(), goal_pos, obj_pose], dim=-1)
    if env_id == "PullCube-v1":
        obj_pose = u.obj.pose.raw_pose
        return torch.cat([raw_rgbd_state.float(), obj_pose], dim=-1)
    raise ValueError(f"Unsupported env_id: {env_id}")


def train_expert(
    env_id: str,
    control_mode: str,
    num_envs: int,
    total_timesteps: int,
    wb_run=None,
) -> tuple[StateExpertPPO, dict]:
    device = torch.device("cuda")
    prefix = env_id.lower().replace("-v1", "")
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
    num_steps = 50
    batch_size = num_envs * num_steps
    num_minibatches = 32
    minibatch_size = batch_size // num_minibatches
    num_iterations = max(1, total_timesteps // batch_size)
    lr = 3e-4

    print(f"[Expert PPO: {env_id}] num_envs={num_envs} state={state_dim} act={act_dim} iters={num_iterations}", flush=True)
    expert = StateExpertPPO(state_dim, act_dim).to(device)
    optimizer = optim.Adam(expert.parameters(), lr=lr, eps=1e-5)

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
    best_score = -1.0
    best_sd = None
    streak = 0
    gamma, gae_lambda = 0.8, 0.9

    for it in range(1, num_iterations + 1):
        lr_now = 5e-5 + 0.5 * (lr - 5e-5) * (1.0 + np.cos(np.pi * (it - 1) / max(1, num_iterations - 1)))
        for pg in optimizer.param_groups:
            pg["lr"] = float(lr_now)

        expert.eval()
        fin_val_buf.zero_()
        ep_so = torch.zeros(num_envs, dtype=torch.bool, device=device)
        ep_se = torch.zeros(num_envs, dtype=torch.bool, device=device)

        for step in range(num_steps):
            global_step += num_envs
            obs_buf[step] = next_obs
            done_buf[step] = next_done
            with torch.no_grad():
                act, logp, _, val = expert.get_action_and_value(next_obs)
                val_buf[step] = val.flatten()
            act_buf[step] = act
            logp_buf[step] = logp

            next_obs, rew, term, trunc, info = env.step(torch.clamp(act, -1.0, 1.0))
            rew_buf[step] = rew.view(-1)
            dm = term | trunc
            next_done = dm.float()
            if "final_info" in info and dm.any() and "success" in info["final_info"]:
                fs = info["final_info"]["success"].bool()
                ep_so[dm] |= fs[dm]
                ep_se[dm] = fs[dm]
            elif "success" in info:
                s = info["success"].bool()
                ep_so |= s
                ep_se = s
            if "final_observation" in info and dm.any():
                with torch.no_grad():
                    fv = expert.get_value(info["final_observation"]).view(-1)
                fin_val_buf[step, dm] = fv[dm]

        with torch.no_grad():
            next_val = expert.get_value(next_obs).reshape(1, -1)
            adv = torch.zeros_like(rew_buf)
            lastgaelam = 0.0
            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    nnt = 1.0 - next_done
                    nv = next_val
                else:
                    nnt = 1.0 - done_buf[t + 1]
                    nv = val_buf[t + 1]
                rnv = nnt * nv + (1.0 - nnt) * fin_val_buf[t]
                delta = rew_buf[t] + gamma * rnv - val_buf[t]
                adv[t] = lastgaelam = delta + gamma * gae_lambda * nnt * lastgaelam
            ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, state_dim)
        b_act = act_buf.reshape(-1, act_dim)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret.reshape(-1)
        b_val = val_buf.reshape(-1)

        expert.train()
        b_inds = np.arange(batch_size)
        pg_ls, v_ls, kls = [], [], []
        for _ in range(8):
            np.random.shuffle(b_inds)
            approx_kl = 0.0
            for start in range(0, batch_size, minibatch_size):
                mb = b_inds[start : start + minibatch_size]
                _, newlogp, _, newval = expert.get_action_and_value(b_obs[mb], b_act[mb])
                logratio = newlogp - b_logp[mb]
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - logratio).mean().item())
                mb_adv = (b_adv[mb] - b_adv[mb].mean()) / (b_adv[mb].std() + 1e-8)
                pg = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 0.8, 1.2)).mean()
                nv = newval.view(-1)
                vl_u = (nv - b_ret[mb]) ** 2
                vl_c = (b_val[mb] + torch.clamp(nv - b_val[mb], -0.2, 0.2) - b_ret[mb]) ** 2
                v_loss = 0.5 * torch.max(vl_u, vl_c).mean()
                loss = pg + 0.5 * v_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(expert.parameters(), 0.5)
                optimizer.step()
                pg_ls.append(float(pg.item()))
                v_ls.append(float(v_loss.item()))
                kls.append(approx_kl)
            if approx_kl > 0.2:
                break

        so = float(ep_so.float().mean().item())
        se = float(ep_se.float().mean().item())
        mean_r = float(rew_buf.sum(dim=0).mean().item())
        score = 0.5 * so + 0.5 * se
        if score >= best_score:
            best_score = score
            best_sd = {k: v.detach().cpu().clone() for k, v in expert.state_dict().items()}
        if so >= 0.98 and se >= 0.88:
            streak += 1
        else:
            streak = 0

        if wb_run is not None:
            wb_run.log(
                {
                    f"expert_{prefix}/step": global_step,
                    f"expert_{prefix}/loss_policy": float(np.mean(pg_ls)),
                    f"expert_{prefix}/loss_value": float(np.mean(v_ls)),
                    f"expert_{prefix}/approx_kl": float(np.mean(kls)),
                    f"expert_{prefix}/reward_ep_mean": mean_r,
                    f"expert_{prefix}/success_once": so,
                    f"expert_{prefix}/success_at_end": se,
                    f"expert_{prefix}/action_std": float(torch.exp(expert.actor_logstd).mean().item()),
                }
            )
        if it == 1 or it % 10 == 0 or it == num_iterations or streak >= 3:
            sps = int(global_step / max(1e-6, time.time() - t0))
            print(
                f"  [{env_id} {it:3d}/{num_iterations}] steps={global_step:,} | sps={sps:,} | "
                f"ret={mean_r:.2f} | succ_once={so*100:.1f}% | succ_end={se*100:.1f}%",
                flush=True,
            )
        if streak >= 3:
            print(f"  [{env_id} Early Stop] Hit >=98% succ_once & >=88% succ_end for 3 consecutive iters!", flush=True)
            break

    wall_s = time.time() - t0
    env.close()

    if best_sd is not None:
        expert.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    expert.eval()

    ev_env = gym.make(env_id, num_envs=64, obs_mode="state", control_mode=control_mode, sim_backend="physx_cuda")
    ev_env = ManiSkillVectorEnv(ev_env, 64, ignore_terminations=True, record_metrics=True)
    e_obs, _ = ev_env.reset(seed=100)
    t_so = torch.zeros(64, dtype=torch.bool, device=device)
    t_se = torch.zeros(64, dtype=torch.bool, device=device)
    t_ret = torch.zeros(64, device=device)
    with torch.no_grad():
        for _ in range(50):
            a, _, _, _ = expert.get_action_and_value(e_obs, deterministic=True)
            e_obs, rew, term, trunc, info = ev_env.step(torch.clamp(a, -1.0, 1.0))
            t_ret += rew
            dm = term | trunc
            if "final_info" in info and dm.any() and "success" in info["final_info"]:
                fs = info["final_info"]["success"].bool()
                t_so[dm] |= fs[dm]
                t_se[dm] = fs[dm]
            elif "success" in info:
                s = info["success"].bool()
                t_so |= s
                t_se = s
    ev_env.close()

    stats = {
        "env_id": env_id,
        "steps": global_step,
        "wall_s": round(wall_s, 2),
        "eval_success_once": round(float(t_so.float().mean().item()), 4),
        "eval_success_end": round(float(t_se.float().mean().item()), 4),
        "eval_mean_return": round(float(t_ret.mean().item()), 3),
    }
    print(f"[Expert Done: {env_id}] {json.dumps(stats)}", flush=True)
    return expert, stats


def collect_task_demos(
    expert: StateExpertPPO,
    env_id: str,
    task_id: int,
    control_mode: str,
    img_size: int = 128,
    target_demos: int = 250,
    num_envs: int = 64,
) -> dict[str, torch.Tensor]:
    device = torch.device("cuda")
    expert.eval()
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

    kept_rgb, kept_depth, kept_proprio, kept_act = [], [], [], []
    n_collected = 0
    batch_idx = 0
    sample_rgb, sample_depth = None, None

    while n_collected < target_demos:
        obs, _ = env.reset(seed=6000 + task_id * 1000 + batch_idx)
        batch_idx += 1
        noisy_mask = (torch.rand((num_envs, 1), device=device) < 0.20).float()

        ep_rgb = torch.empty((num_envs, 50, img_size, img_size, 3), dtype=torch.uint8)
        ep_depth = torch.empty((num_envs, 50, img_size, img_size, 1), dtype=torch.int16)
        ep_proprio = torch.empty((num_envs, 50, 29), dtype=torch.float32)
        ep_act = torch.empty((num_envs, 50, 4), dtype=torch.float32)
        ep_succ_end = torch.zeros(num_envs, dtype=torch.bool, device=device)

        with torch.no_grad():
            for t in range(50):
                priv_s = reconstruct_privileged_state(env_id, env, obs["state"])
                t_act, _, _, _ = expert.get_action_and_value(priv_s, deterministic=True)
                t_act = torch.clamp(t_act, -1.0, 1.0)

                ep_rgb[:, t] = obs["rgb"].cpu()
                ep_depth[:, t] = obs["depth"].cpu()
                ep_proprio[:, t] = unify_proprio_state(env_id, obs["state"]).cpu()
                ep_act[:, t] = t_act.cpu()

                if sample_rgb is None and t == 20:
                    sample_rgb = obs["rgb"][0].cpu().numpy()
                    sample_depth = obs["depth"][0].cpu().numpy()

                exec_act = torch.clamp(t_act + noisy_mask * torch.randn_like(t_act) * 0.04, -1.0, 1.0)
                obs, _, term, trunc, info = env.step(exec_act)
                dm = term | trunc
                if "final_info" in info and dm.any() and "success" in info["final_info"]:
                    ep_succ_end[dm] = info["final_info"]["success"].bool()[dm]
                elif "success" in info:
                    ep_succ_end = info["success"].bool()

        ok_idx = ep_succ_end.nonzero(as_tuple=False).flatten().cpu()
        if len(ok_idx) == 0:
            continue
        take = ok_idx[: max(0, target_demos - n_collected)]
        kept_rgb.append(ep_rgb[take])
        kept_depth.append(ep_depth[take])
        kept_proprio.append(ep_proprio[take])
        kept_act.append(ep_act[take])
        n_collected += len(take)
        print(f"  [Collect {env_id}] batch {batch_idx}: {len(ok_idx)}/{num_envs} succeeded | total={n_collected}/{target_demos}", flush=True)

    env.close()
    return {
        "rgb": torch.cat(kept_rgb, dim=0),
        "depth": torch.cat(kept_depth, dim=0),
        "proprio": torch.cat(kept_proprio, dim=0),
        "actions": torch.cat(kept_act, dim=0),
        "task_ids": torch.full((n_collected,), task_id, dtype=torch.long),
        "sample_rgb": sample_rgb,
        "sample_depth": sample_depth,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control_mode", type=str, default="pd_ee_delta_pos")
    parser.add_argument("--expert_envs", type=int, default=512)
    parser.add_argument("--demos_per_task", type=int, default=250)
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--out_dir", type=str, default="logs/vla_3task_demos")
    parser.add_argument("--wandb_project", type=str, default="OmniEmbodiedAISimulation")
    parser.add_argument("--wandb_mode", type=str, default="offline", choices=["online", "offline", "disabled"])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    wb_run = None
    if args.wandb_mode != "disabled" and wandb is not None:
        wb_run = wandb.init(
            project=args.wandb_project,
            name="week4-dirA-stage1-3task-experts-demos",
            mode=args.wandb_mode,
            config=vars(args),
            tags=["week4", "direction-a", "maniskill3", "vla", "3task", "siglip-lora", "experts"],
        )

    expert_stats = []
    all_rgb, all_depth, all_proprio, all_act, all_tids = [], [], [], [], []
    sample_panels = []

    for spec in TASK_SPECS:
        ckpt_path = out_dir / f"expert_{spec['env_id'].lower().replace('-v1', '')}.pt"
        if ckpt_path.exists():
            print(f"[Expert Reuse: {spec['env_id']}] Loading existing {ckpt_path}", flush=True)
            saved = torch.load(ckpt_path, map_location="cuda", weights_only=False)
            st = saved["stats"]
            # Infer state_dim from first layer weight
            sd = saved["state_dict"]
            state_dim = sd["actor_mean.0.weight"].shape[1]
            act_dim = sd["actor_mean.6.weight"].shape[0]
            expert = StateExpertPPO(state_dim, act_dim).cuda()
            expert.load_state_dict(sd)
            expert.eval()
            if wb_run is not None:
                prefix = spec["env_id"].lower().replace("-v1", "")
                wb_run.log(
                    {
                        f"expert_{prefix}/eval_success_once": st["eval_success_once"],
                        f"expert_{prefix}/eval_success_end": st["eval_success_end"],
                        f"expert_{prefix}/eval_mean_return": st["eval_mean_return"],
                    }
                )
        else:
            expert, st = train_expert(
                spec["env_id"],
                args.control_mode,
                num_envs=args.expert_envs,
                total_timesteps=spec["teacher_steps"],
                wb_run=wb_run,
            )
            torch.save({"state_dict": expert.state_dict(), "stats": st}, ckpt_path)
        expert_stats.append(st)

        demos = collect_task_demos(
            expert,
            spec["env_id"],
            spec["task_id"],
            args.control_mode,
            img_size=args.img_size,
            target_demos=args.demos_per_task,
        )
        all_rgb.append(demos["rgb"])
        all_depth.append(demos["depth"])
        all_proprio.append(demos["proprio"])
        all_act.append(demos["actions"])
        all_tids.append(demos["task_ids"])

        s_rgb = Image.fromarray(demos["sample_rgb"]).resize((256, 256), Image.Resampling.BILINEAR)
        d_norm = np.clip(demos["sample_depth"].squeeze(-1).astype(np.float32) / 1500.0, 0.0, 1.0)
        d_cmap = (plt.cm.viridis(1.0 - d_norm)[:, :, :3] * 255).astype(np.uint8)
        s_dep = Image.fromarray(d_cmap).resize((256, 256), Image.Resampling.BILINEAR)
        panel = Image.new("RGB", (512, 256))
        panel.paste(s_rgb, (0, 0))
        panel.paste(s_dep, (256, 0))
        sample_panels.append((spec["env_id"], spec["seen_prompts"][0], np.asarray(panel)))

        del expert
        torch.cuda.empty_cache()

    dataset = {
        "rgb": torch.cat(all_rgb, dim=0),
        "depth": torch.cat(all_depth, dim=0),
        "proprio": torch.cat(all_proprio, dim=0),
        "actions": torch.cat(all_act, dim=0),
        "task_ids": torch.cat(all_tids, dim=0),
        "task_specs": TASK_SPECS,
        "img_size": args.img_size,
        "control_mode": args.control_mode,
    }
    ds_path = out_dir / "multitask_3task_rgbd_demos.pt"
    torch.save(dataset, ds_path)

    summary = {
        "dataset_path": str(ds_path),
        "dataset_bytes": ds_path.stat().st_size,
        "num_trajectories": int(dataset["rgb"].shape[0]),
        "total_frames": int(dataset["rgb"].shape[0] * dataset["rgb"].shape[1]),
        "img_size": args.img_size,
        "experts": expert_stats,
    }
    (out_dir / "demo_collection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if wb_run is not None and wandb is not None:
        wb_run.log(
            {
                "dataset/num_trajectories": summary["num_trajectories"],
                "dataset/total_frames": summary["total_frames"],
                "dataset/sample_rgbd_3tasks": [
                    wandb.Image(img, caption=f"{eid}: \"{prompt}\"") for eid, prompt, img in sample_panels
                ],
            }
        )
        wb_run.finish()

    print("=== DIRECTION A STAGE 1 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
