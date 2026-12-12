"""Week 14 (Milestone 19): V100 32GB `mujoco_warp` 2,048-Env Generalist Multi-Primitive GPU PPO Trainer.

Trains ONE unified 122D -> 256 -> 256 -> 128 -> 23D Generalist Multi-Shape / Multi-Primitive Cerebellum
directly on NVIDIA Tesla V100 in `mujoco_warp 4.1.0` (zero-copy `wp.to_torch`), logs all PPO losses,
per-primitive success rates (Tall 33.6cm Bag / Narrow 10cm Cup / 3.8kg Stool Push / ESDF Carry),
penetration mm, and GPU throughput (`sim-steps/s`) live to Weights & Biases, and exports `.pt` + `.onnx`!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))

from w14_mjwarp_generalist_env import G1W14GeneralistMjWarpEnv, W14_ACT_DIM, W14_OBS_DIM  # noqa: E402


class GeneralistMultiPrimitiveAC(nn.Module):
    def __init__(self, obs_dim: int = W14_OBS_DIM, act_dim: int = W14_ACT_DIM) -> None:
        super().__init__()
        self.obs_mean = nn.Parameter(torch.zeros(obs_dim), requires_grad=False)
        self.obs_std = nn.Parameter(torch.ones(obs_dim), requires_grad=False)
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, act_dim),
        )
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.05)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.65))
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )

    def norm_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp((obs - self.obs_mean) / (self.obs_std + 1e-5), -8.0, 8.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(self.norm_obs(obs))

    def get_dist_val(self, obs: torch.Tensor) -> tuple[torch.distributions.Normal, torch.Tensor]:
        nobs = self.norm_obs(obs)
        mean = self.actor(nobs)
        std = torch.exp(torch.clamp(self.log_std, -2.0, -0.15))
        val = self.critic(nobs).squeeze(-1)
        return torch.distributions.Normal(mean, std), val


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mjcf", type=str, required=True)
    p.add_argument("--gait_bank", type=str, required=True)
    p.add_argument("--omni_onnx", type=str, required=True)
    p.add_argument("--num_envs", type=int, default=2048)
    p.add_argument("--iterations", type=int, default=180)
    p.add_argument("--steps_per_iter", type=int, default=24)
    p.add_argument("--out_dir", type=str, default="checkpoints/w14_generalist")
    p.add_argument("--wandb_mode", type=str, default="online", choices=["online", "offline", "disabled"])
    args = p.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    env = G1W14GeneralistMjWarpEnv(args.mjcf, args.gait_bank, args.omni_onnx, num_envs=args.num_envs, device=str(device))
    ac = GeneralistMultiPrimitiveAC().to(device)
    opt = torch.optim.Adam(ac.parameters(), lr=6.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iterations, eta_min=1.2e-4)

    wb_run = None
    if args.wandb_mode != "disabled":
        try:
            import wandb

            wb_run = wandb.init(
                project="omni-embodied-g1-hoi",
                name=f"w14-mjwarp-generalist-4prim-{args.num_envs}env",
                mode=args.wandb_mode,
                config=vars(args),
            )
            print(f"[W&B] Live run: {wb_run.url if wb_run else 'offline'}", flush=True)
        except Exception as e:
            print(f"[W&B] Fallback ({e})", flush=True)

    N, T = args.num_envs, args.steps_per_iter
    obs_buf = torch.zeros((T, N, W14_OBS_DIM), device=device)
    act_buf = torch.zeros((T, N, W14_ACT_DIM), device=device)
    lp_buf = torch.zeros((T, N), device=device)
    rew_buf = torch.zeros((T, N), device=device)
    done_buf = torch.zeros((T, N), device=device)
    val_buf = torch.zeros((T, N), device=device)

    obs, _ = env.compute_obs()
    obs_count = 1e-4
    obs_m = torch.zeros(W14_OBS_DIM, device=device)
    obs_v = torch.ones(W14_OBS_DIM, device=device)

    t0 = time.perf_counter()
    total_sim_steps = 0
    best_succ_mean = -1.0
    history = []

    for it in range(1, args.iterations + 1):
        it_t0 = time.perf_counter()
        info_acc = {"pen_mm": [], "p0": [], "p1": [], "p2": [], "p3": [], "fell": []}

        with torch.no_grad():
            for t in range(T):
                # Running obs normalization update
                bm = obs.mean(dim=0); bv = obs.var(dim=0, unbiased=False)
                obs_m = 0.99 * obs_m + 0.01 * bm
                obs_v = 0.99 * obs_v + 0.01 * bv
                ac.obs_mean.data.copy_(obs_m)
                ac.obs_std.data.copy_(torch.sqrt(torch.clamp(obs_v, min=1e-4)))

                dist, val = ac.get_dist_val(obs)
                act = dist.sample()
                lp = dist.log_prob(act).sum(dim=-1)

                obs_buf[t] = obs; act_buf[t] = act; lp_buf[t] = lp; val_buf[t] = val
                obs, rew, done, info = env.step(act)
                rew_buf[t] = rew; done_buf[t] = done.float()
                total_sim_steps += N * 4  # 4 physics substeps per control step

                info_acc["pen_mm"].append(info["pen_mm"])
                info_acc["p0"].append(info["succ_p0_tall_bag"])
                info_acc["p1"].append(info["succ_p1_narrow_cup"])
                info_acc["p2"].append(info["succ_p2_furn_push"])
                info_acc["p3"].append(info["succ_p3_esdf_carry"])
                info_acc["fell"].append(info["fell_rate"])

            _, last_val = ac.get_dist_val(obs)
            adv_buf = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nxt_v = last_val if t == T - 1 else val_buf[t + 1]
                nt = 1.0 - done_buf[t]
                delta = rew_buf[t] + 0.99 * nxt_v * nt - val_buf[t]
                last_gae = delta + 0.99 * 0.95 * nt * last_gae
                adv_buf[t] = last_gae
            ret_buf = adv_buf + val_buf

        # Flatten & run 4-epoch clipped GPU PPO mini-batch updates
        b_obs = obs_buf.reshape(-1, W14_OBS_DIM)
        b_act = act_buf.reshape(-1, W14_ACT_DIM)
        b_lp = lp_buf.reshape(-1)
        b_adv = adv_buf.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-6)
        b_ret = ret_buf.reshape(-1)

        batch_sz = b_obs.shape[0]
        mb_sz = batch_sz // 4
        pi_ls, vf_ls, ents, kls = [], [], [], []
        for _ in range(4):
            perm = torch.randperm(batch_sz, device=device)
            for s in range(0, batch_sz, mb_sz):
                idx = perm[s : s + mb_sz]
                dist, val = ac.get_dist_val(b_obs[idx])
                new_lp = dist.log_prob(b_act[idx]).sum(dim=-1)
                lr_t = torch.clamp(new_lp - b_lp[idx], -5.0, 5.0)
                ratio = torch.exp(lr_t)
                s1 = ratio * b_adv[idx]
                s2 = torch.clamp(ratio, 0.8, 1.2) * b_adv[idx]
                pi_loss = -torch.min(s1, s2).mean()
                vf_loss = 0.5 * ((val - b_ret[idx]) ** 2).mean()
                ent = dist.entropy().sum(dim=-1).mean()
                loss = pi_loss + 0.5 * vf_loss - 0.005 * ent
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()
                pi_ls.append(pi_loss.item()); vf_ls.append(vf_loss.item()); ents.append(ent.item())
                kls.append(((ratio - 1.0) - lr_t).mean().item())
        sched.step()

        it_dt = time.perf_counter() - it_t0
        sps = (N * T * 4) / max(it_dt, 1e-4)
        mean_rew = rew_buf.mean().item()
        p0, p1, p2, p3 = [float(np.mean(info_acc[k])) for k in ("p0", "p1", "p2", "p3")]
        succ_mean = 0.25 * (p0 + p1 + p2 + p3)
        pen_mm = float(np.mean(info_acc["pen_mm"]))
        fell_r = float(np.mean(info_acc["fell"]))

        if succ_mean >= best_succ_mean:
            best_succ_mean = succ_mean
            torch.save({"state_dict": ac.state_dict(), "iter": it, "succ_mean": succ_mean}, out_dir / "w14_generalist_best.pt")

        if it % 10 == 0 or it == 1 or it == args.iterations:
            print(
                f"Iter {it:3d}/{args.iterations} | {sps:7.0f} sim-steps/s | rew={mean_rew:6.2f} | "
                f"P0_TallBag={p0*100:4.1f}% P1_Cup={p1*100:4.1f}% P2_Push={p2*100:4.1f}% P3_Carry={p3*100:4.1f}% | "
                f"pen={pen_mm:4.2f}mm fell={fell_r*100:4.1f}%",
                flush=True,
            )
            history.append({"iter": it, "sps": round(sps, 1), "rew": round(mean_rew, 3), "p0": round(p0, 4), "p1": round(p1, 4), "p2": round(p2, 4), "p3": round(p3, 4), "pen_mm": round(pen_mm, 3)})

        if wb_run is not None:
            import wandb

            wandb.log({
                "train/mean_step_reward": mean_rew,
                "train/sim_steps_per_sec": sps,
                "train/penetration_mm": pen_mm,
                "train/fell_rate": fell_r,
                "prim/p0_tall_bag_succ": p0,
                "prim/p1_narrow_cup_succ": p1,
                "prim/p2_furniture_push_succ": p2,
                "prim/p3_esdf_carry_succ": p3,
                "prim/mean_4prim_succ": succ_mean,
                "ppo/pi_loss": float(np.mean(pi_ls)),
                "ppo/vf_loss": float(np.mean(vf_ls)),
                "ppo/entropy": float(np.mean(ents)),
                "ppo/approx_kl": float(np.mean(kls)),
            }, step=it)

    # Export best checkpoint to ONNX for zero-shot Mac MuJoCo 4.1 deployment!
    ck = torch.load(out_dir / "w14_generalist_best.pt", map_location="cpu", weights_only=True)
    ac_cpu = GeneralistMultiPrimitiveAC().cpu()
    ac_cpu.load_state_dict(ck["state_dict"])
    ac_cpu.eval()
    dummy = torch.zeros(1, W14_OBS_DIM)
    onnx_path = out_dir / "g1_23dof_w14_generalist_mjwarp.onnx"
    torch.onnx.export(
        ac_cpu, dummy, str(onnx_path),
        input_names=["obs"], output_names=["actions"],
        opset_version=14, do_constant_folding=True,
    )
    elapsed = time.perf_counter() - t0
    summary = {
        "num_envs": args.num_envs,
        "iterations": args.iterations,
        "total_sim_steps": total_sim_steps,
        "elapsed_s": round(elapsed, 1),
        "avg_sim_steps_per_sec": round(total_sim_steps / max(elapsed, 1.0), 1),
        "best_4prim_succ_mean": round(best_succ_mean, 4),
        "wandb_url": wb_run.url if wb_run is not None else None,
        "history": history,
    }
    (out_dir / "w14_v100_train_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"=== W14 V100 TRAINING DONE in {elapsed:.1f}s ({total_sim_steps/elapsed:.0f} sim-steps/s) -> {onnx_path} ===", flush=True)
    if wb_run is not None:
        wb_run.finish()


if __name__ == "__main__":
    main()
