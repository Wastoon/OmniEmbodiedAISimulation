"""Week 8 v4 Training Pipeline: SIGGRAPH Asia 2019 Neural State Machine (NSM-HOI)
on Unitree G1 23-DoF in Native MuJoCo Warp 4.1.0 (V100 32GB).

Two-Phase Physics-Grounded NSM Training:
  - Phase 1: Interactive Online Multi-Mode Physics DAgger + Exact Z2 Mirror Symmetry Augmentation
             Distills all 5 continuous modes (Idle, Empty Walk, Pick & Lift, Loaded 0.65 kg Carry
             + Symmetric L/R Turns + ±35 N Pushes, Place & Release -> Bolt-Upright Stand) into
             ONE unified K=8 Weight-Blended Mixture-of-Experts NSM Actor (`NSMHOIActor`).
  - Phase 2: End-to-End Online MuJoCo Warp 4.1 PPO Fine-Tuning (KL-anchored to Phase 1) directly
             optimizing real-physics upright carry, box stability, table clearance & 3.0s post-place hold.

Exports a single unified ONNX checkpoint: `checkpoints/g1_23dof_hoi_nsm_v4_mjwarp.onnx`
with dual outputs: `(actions [B, 23], gate_weights [B, 8])`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from g1_23dof_mjwarp_hoi_nsm_v4_env import G1MjWarpHOINSMv4Env
from nsm_hoi_network import (
    NSM_ACTION_DIM,
    NSM_NUM_EXPERTS,
    NSM_OBS_DIM,
    NSMHOIActor,
    NSMHOICritic,
    export_nsm_onnx,
    mirror_dof_torch,
    mirror_nsm_obs_torch,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Week 8 v4 SIGGRAPH Asia 2019 NSM-HOI on V100 MuJoCo Warp 4.1")
    p.add_argument("--mjcf", type=str, required=True)
    p.add_argument("--gait_bank", type=str, required=True)
    p.add_argument("--motion_lib", type=str, required=True)
    p.add_argument("--carry_teacher", type=str, required=True)
    p.add_argument("--manip_teacher", type=str, required=True)
    p.add_argument("--w7_teacher", type=str, required=True)
    p.add_argument("--num_envs", type=int, default=2048)
    p.add_argument("--rollout_steps", type=int, default=24)
    p.add_argument("--dagger_iters", type=int, default=220)
    p.add_argument("--ppo_iters", type=int, default=180)
    p.add_argument("--out_dir", type=str, default="runs/g1_hoi_nsm_v4")
    p.add_argument("--onnx_out", type=str, default="checkpoints/g1_23dof_hoi_nsm_v4_mjwarp.onnx")
    p.add_argument("--wandb_project", type=str, default="omni-embodied-g1-hoi")
    p.add_argument("--wandb_run_name", type=str, default="g1_hoi_nsm_v4_siggraph19_moe")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Initialize offline W&B run (synced to cloud from Mac after V100 completes!)
    wandb_run = None
    try:
        os.environ.setdefault("WANDB_MODE", "offline")
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            dir=str(out_dir),
            config=vars(args),
        )
    except Exception as e:
        print(f"[WARN] W&B init skipped: {e}", flush=True)

    print(f"[Week 8 v4 NSM-HOI] Initializing {args.num_envs}-world MuJoCo Warp 4.1 environment...", flush=True)
    env = G1MjWarpHOINSMv4Env(
        num_envs=args.num_envs,
        mjcf_path=args.mjcf,
        gait_bank_path=args.gait_bank,
        motion_lib_path=args.motion_lib,
        carry_teacher_onnx=args.carry_teacher,
        manip_teacher_onnx=args.manip_teacher,
        w7_teacher_onnx=args.w7_teacher,
        device=str(device),
        max_episode_s=12.0,
    )

    actor = NSMHOIActor(obs_dim=NSM_OBS_DIM, action_dim=NSM_ACTION_DIM, num_experts=NSM_NUM_EXPERTS).to(device)
    critic = NSMHOICritic(obs_dim=NSM_OBS_DIM).to(device)
    n_params = sum(p.numel() for p in actor.parameters())
    print(f"[Week 8 v4 NSM-HOI] NSMHOIActor ready: {n_params/1e3:.1f}K params, K={NSM_NUM_EXPERTS} Weight-Blended Experts, 48-Voxel EnvEncoder", flush=True)

    # =========================================================================
    # PHASE 1: Interactive Online Multi-Mode Physics DAgger + Exact Z2 Mirror
    # =========================================================================
    opt_d = torch.optim.AdamW(actor.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.dagger_iters, eta_min=1.5e-4)
    dof_weights = torch.tensor([1.6] * 13 + [1.1] * 10, device=device, dtype=torch.float32)

    obs = env.reset()
    t_start = time.time()
    best_dagger_loss = 1e9
    total_steps = 0

    print(f"\n=== PHASE 1: Interactive Multi-Mode NSM DAgger ({args.dagger_iters} iters x {args.num_envs} worlds x {args.rollout_steps} steps) ===", flush=True)
    for it in range(1, args.dagger_iters + 1):
        # Smoothly anneal student rollout ratio beta: 0.0 -> 0.90 over first 70% of DAgger
        beta = min(0.90, max(0.0, (it - 15) / float(max(1, int(args.dagger_iters * 0.65)))))

        buf_obs = torch.empty((args.rollout_steps, args.num_envs, NSM_OBS_DIM), device=device)
        buf_tgt = torch.empty((args.rollout_steps, args.num_envs, NSM_ACTION_DIM), device=device)
        buf_modes = torch.empty((args.rollout_steps, args.num_envs), device=device, dtype=torch.long)

        ep_metrics = {}
        actor.eval()
        with torch.no_grad():
            for t in range(args.rollout_steps):
                _, act_teacher = env.compute_teacher_q_target()
                act_student, _ = actor(obs)
                buf_obs[t] = obs
                buf_tgt[t] = act_teacher
                buf_modes[t] = env.mode

                if beta <= 1e-6:
                    act_exec = act_teacher
                else:
                    use_stu = (torch.rand((args.num_envs, 1), device=device) < beta)
                    act_exec = torch.where(use_stu, act_student, act_teacher)
                obs, _, _, ep_metrics = env.step(act_exec)
                total_steps += args.num_envs

        # Flatten & train with EXACT Z2 L/R Mirror Augmentation on every minibatch!
        flat_obs = buf_obs.reshape(-1, NSM_OBS_DIM)
        flat_tgt = buf_tgt.reshape(-1, NSM_ACTION_DIM)
        flat_modes = buf_modes.reshape(-1)
        B_tot = flat_obs.shape[0]
        mb_size = 4096

        actor.train()
        loss_acc, leg_rmse_acc, arm_rmse_acc, sym_acc, ent_acc, n_upd = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        omega_mean = torch.zeros(NSM_NUM_EXPERTS, device=device)
        for _epoch in range(3):
            perm = torch.randperm(B_tot, device=device)
            for s in range(0, B_tot, mb_size):
                idx = perm[s:s + mb_size]
                x_b = flat_obs[idx]
                y_b = flat_tgt[idx]

                # Mirror-augment batch (exact Z2 L/R symmetry!)
                x_m = mirror_nsm_obs_torch(x_b)
                y_m = mirror_dof_torch(y_b)

                pred, om = actor(x_b)
                pred_m, om_m = actor(x_m)

                # Weighted smooth-L1 + MSE imitation loss
                err_orig = ((pred - y_b) ** 2) * dof_weights
                err_mirr = ((pred_m - y_m) ** 2) * dof_weights
                loss_im = 0.5 * (err_orig.mean() + err_mirr.mean())

                # Explicit Z2 equivariance consistency
                loss_sym = F.mse_loss(pred_m, mirror_dof_torch(pred))

                # MoE load-balancing regularizer (keeps all K=8 experts active & cleanly specialized!)
                om_all = torch.cat([om, om_m], dim=0)
                om_avg = om_all.mean(dim=0)
                loss_bal = ((om_avg - (1.0 / NSM_NUM_EXPERTS)) ** 2).sum() * NSM_NUM_EXPERTS
                gate_ent = -(om_all * torch.log(om_all.clamp(min=1e-6))).sum(dim=-1).mean()

                loss = loss_im + 0.15 * loss_sym + 0.015 * loss_bal
                opt_d.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                opt_d.step()

                with torch.no_grad():
                    loss_acc += float(loss.item())
                    leg_rmse_acc += float(torch.sqrt(F.mse_loss(pred[:, :13], y_b[:, :13])).item())
                    arm_rmse_acc += float(torch.sqrt(F.mse_loss(pred[:, 13:23], y_b[:, 13:23])).item())
                    sym_acc += float(loss_sym.item())
                    ent_acc += float(gate_ent.item())
                    omega_mean += om_avg
                    n_upd += 1

        sched_d.step()
        loss_acc /= max(1, n_upd)
        leg_rmse_acc /= max(1, n_upd)
        arm_rmse_acc /= max(1, n_upd)
        sym_acc /= max(1, n_upd)
        ent_acc /= max(1, n_upd)
        omega_mean /= max(1, n_upd)

        if (beta >= 0.70 or it == args.dagger_iters) and loss_acc < best_dagger_loss:
            best_dagger_loss = loss_acc
            torch.save(actor.state_dict(), out_dir / "nsm_v4_phase1_best.pt")

        if it % 20 == 0 or it == 1 or it == args.dagger_iters:
            sps = total_steps / max(1e-3, time.time() - t_start)
            om_str = ",".join(f"{v:.2f}" for v in omega_mean.cpu().tolist())
            print(
                f"  [P1 DAgger {it:3d}/{args.dagger_iters}] beta={beta:.2f} loss={loss_acc:.4f} "
                f"legRMSE={leg_rmse_acc:.3f} armRMSE={arm_rmse_acc:.3f} sym={sym_acc:.4f} "
                f"ent={ent_acc:.2f} fall={ep_metrics.get('fall_rate', 0)*100:.2f}% "
                f"cPitch={ep_metrics.get('carry_pitch_rms_deg', 0):.1f}deg "
                f"iPitch={ep_metrics.get('idle_pitch_rms_deg', 0):.1f}deg "
                f"E=[{om_str}] ({sps/1e3:.1f}k sps)",
                flush=True,
            )

        if wandb_run is not None:
            log_d = {
                "step": total_steps,
                "Phase1/loss": loss_acc,
                "Phase1/leg_rmse": leg_rmse_acc,
                "Phase1/arm_rmse": arm_rmse_acc,
                "Phase1/mirror_sym_loss": sym_acc,
                "Phase1/gate_entropy": ent_acc,
                "Phase1/beta_student": beta,
                "Metrics/fall_rate": ep_metrics.get("fall_rate", 0.0),
                "Metrics/box_drop_rate": ep_metrics.get("box_drop_rate", 0.0),
                "Metrics/carry_pitch_rms_deg": ep_metrics.get("carry_pitch_rms_deg", 0.0),
                "Metrics/idle_pitch_rms_deg": ep_metrics.get("idle_pitch_rms_deg", 0.0),
                "Metrics/carry_box_z_m": ep_metrics.get("carry_box_z_m", 0.0),
                "Metrics/ep_len_mean": ep_metrics.get("ep_len_mean", 0.0),
            }
            for ek in range(NSM_NUM_EXPERTS):
                log_d[f"NSM/expert_{ek}_usage"] = float(omega_mean[ek].item())
            wandb_run.log(log_d)

    # Save Phase-1 anchor copy for KL-regularized Phase-2 Online PPO fine-tuning
    actor.load_state_dict(torch.load(out_dir / "nsm_v4_phase1_best.pt", map_location=device))
    anchor_actor = copy.deepcopy(actor).eval()
    for p in anchor_actor.parameters():
        p.requires_grad_(False)
    export_nsm_onnx(copy.deepcopy(actor), out_dir / "g1_23dof_hoi_nsm_v4_phase1.onnx")

    # =========================================================================
    # PHASE 2: End-to-End Online MuJoCo Warp 4.1 PPO Fine-Tuning (KL-Anchored!)
    # =========================================================================
    print(f"\n=== PHASE 2: Online MuJoCo Warp 4.1 PPO Fine-Tuning ({args.ppo_iters} iters, KL-anchored to Phase 1) ===", flush=True)
    with torch.no_grad():
        actor.log_std.fill_(-2.1)  # focused exploration std ~ 0.12 around Phase-1 manifold!
    opt_a = torch.optim.Adam(actor.parameters(), lr=1.2e-4)
    opt_c = torch.optim.Adam(critic.parameters(), lr=5.0e-4)

    gamma, gae_lam, clip_eps = 0.99, 0.95, 0.20
    critic_warmup = 10 if args.ppo_iters >= 20 else 0
    best_p2_rew = -1e9
    torch.save(actor.state_dict(), out_dir / "nsm_v4_phase2_best.pt")
    obs = env.reset()

    for it in range(1, args.ppo_iters + 1):
        T, N = args.rollout_steps, args.num_envs
        b_obs = torch.empty((T, N, NSM_OBS_DIM), device=device)
        b_act = torch.empty((T, N, NSM_ACTION_DIM), device=device)
        b_logp = torch.empty((T, N), device=device)
        b_rew = torch.empty((T, N), device=device)
        b_done = torch.empty((T, N), device=device)
        b_val = torch.empty((T, N), device=device)
        b_om = torch.empty((T, N, NSM_NUM_EXPERTS), device=device)

        actor.eval(); critic.eval()
        ep_metrics = {}
        with torch.no_grad():
            std = torch.exp(actor.log_std.clamp(-3.2, -1.2))
            for t in range(T):
                mean, om = actor(obs)
                dist = torch.distributions.Normal(mean, std)
                act = dist.sample()
                logp = dist.log_prob(act).sum(dim=-1)
                val = critic(obs)

                b_obs[t] = obs
                b_act[t] = act
                b_logp[t] = logp
                b_val[t] = val
                b_om[t] = om

                obs, rew, dones, ep_metrics = env.step(act)
                b_rew[t] = rew
                b_done[t] = dones.float()
                total_steps += N

            last_val = critic(obs)
            adv = torch.zeros((T, N), device=device)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                next_val = last_val if t == T - 1 else b_val[t + 1]
                non_term = 1.0 - b_done[t]
                delta = b_rew[t] + gamma * next_val * non_term - b_val[t]
                last_gae = delta + gamma * gae_lam * non_term * last_gae
                adv[t] = last_gae
            ret = adv + b_val
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        f_obs = b_obs.reshape(-1, NSM_OBS_DIM)
        f_act = b_act.reshape(-1, NSM_ACTION_DIM)
        f_logp = b_logp.reshape(-1)
        f_adv = adv.reshape(-1)
        f_ret = ret.reshape(-1)
        B_tot = f_obs.shape[0]
        mb_size = 4096

        actor.train(); critic.train()
        p_loss_acc, v_loss_acc, kl_acc, n_upd = 0.0, 0.0, 0.0, 0
        for _ep in range(4):
            perm = torch.randperm(B_tot, device=device)
            for s in range(0, B_tot, mb_size):
                idx = perm[s:s + mb_size]
                x_b = f_obs[idx]
                a_b = f_act[idx]
                old_lp = f_logp[idx]
                adv_b = f_adv[idx]
                ret_b = f_ret[idx]

                mean, om = actor(x_b)
                std = torch.exp(actor.log_std.clamp(-3.2, -1.2))
                dist = torch.distributions.Normal(mean, std)
                new_lp = dist.log_prob(a_b).sum(dim=-1)
                ratio = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))

                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_b
                pg_loss = -torch.min(surr1, surr2).mean()

                # Soft KL anchor to Phase-1 NSM manifold + exact Z2 mirror symmetry!
                with torch.no_grad():
                    anc_mean, _ = anchor_actor(x_b)
                kl_anc = F.mse_loss(mean, anc_mean)
                mean_m, _ = actor(mirror_nsm_obs_torch(x_b))
                sym_loss = F.mse_loss(mean_m, mirror_dof_torch(mean))
                ent_bonus = dist.entropy().sum(dim=-1).mean()

                actor_loss = pg_loss + 0.25 * kl_anc + 0.20 * sym_loss - 0.0005 * ent_bonus
                if it > critic_warmup:
                    opt_a.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), 0.8)
                    opt_a.step()

                v_pred = critic(x_b)
                v_loss = F.mse_loss(v_pred, ret_b)
                opt_c.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt_c.step()

                p_loss_acc += float(pg_loss.item())
                v_loss_acc += float(v_loss.item())
                kl_acc += float(kl_anc.item())
                n_upd += 1

        mean_rew = float(b_rew.mean().item())
        om_avg = b_om.reshape(-1, NSM_NUM_EXPERTS).mean(dim=0)
        if it > critic_warmup and mean_rew > best_p2_rew:
            best_p2_rew = mean_rew
            torch.save(actor.state_dict(), out_dir / "nsm_v4_phase2_best.pt")

        if it % 20 == 0 or it == 1 or it == args.ppo_iters:
            sps = total_steps / max(1e-3, time.time() - t_start)
            om_str = ",".join(f"{v:.2f}" for v in om_avg.cpu().tolist())
            print(
                f"  [P2 PPO {it:3d}/{args.ppo_iters}] rew={mean_rew:+.3f} epLen={ep_metrics.get('ep_len_mean',0):5.1f} "
                f"fall={ep_metrics.get('fall_rate',0)*100:.2f}% drop={ep_metrics.get('box_drop_rate',0)*100:.2f}% "
                f"cPitch={ep_metrics.get('carry_pitch_rms_deg',0):.1f}deg iPitch={ep_metrics.get('idle_pitch_rms_deg',0):.1f}deg "
                f"cBZ={ep_metrics.get('carry_box_z_m',0):.3f}m klAnc={kl_acc/max(1,n_upd):.4f} E=[{om_str}] ({sps/1e3:.1f}k sps)",
                flush=True,
            )

        if wandb_run is not None:
            log_p2 = {
                "step": total_steps,
                "Phase2/reward_mean": mean_rew,
                "Phase2/pg_loss": p_loss_acc / max(1, n_upd),
                "Phase2/value_loss": v_loss_acc / max(1, n_upd),
                "Phase2/kl_anchor": kl_acc / max(1, n_upd),
                "Metrics/ep_len_mean": ep_metrics.get("ep_len_mean", 0.0),
                "Metrics/fall_rate": ep_metrics.get("fall_rate", 0.0),
                "Metrics/box_drop_rate": ep_metrics.get("box_drop_rate", 0.0),
                "Metrics/carry_pitch_rms_deg": ep_metrics.get("carry_pitch_rms_deg", 0.0),
                "Metrics/idle_pitch_rms_deg": ep_metrics.get("idle_pitch_rms_deg", 0.0),
                "Metrics/carry_box_z_m": ep_metrics.get("carry_box_z_m", 0.0),
                "Metrics/task_succ_rate": ep_metrics.get("task_succ_rate", 0.0),
            }
            for ek in range(NSM_NUM_EXPERTS):
                log_p2[f"NSM/expert_{ek}_usage"] = float(om_avg[ek].item())
            wandb_run.log(log_p2)

    # Export best final unified NSM ONNX!
    actor.load_state_dict(torch.load(out_dir / "nsm_v4_phase2_best.pt", map_location=device))
    export_nsm_onnx(copy.deepcopy(actor), args.onnx_out)
    elapsed_min = (time.time() - t_start) / 60.0

    # Measure per-mode expert specialization matrix on 1 batch for the report!
    actor.eval()
    mode_expert_mat = {}
    with torch.no_grad():
        _, om_final = actor(obs)
        for m_id, m_name in enumerate(["Idle", "EmptyWalk", "PickLift", "LoadedCarry", "PlaceRelease"]):
            mask = env.mode == m_id
            if mask.any():
                mode_expert_mat[m_name] = [round(float(v), 4) for v in om_final[mask].mean(dim=0).cpu().tolist()]

    summary = {
        "version": "week8_v4_nsm_siggraph19",
        "num_experts": NSM_NUM_EXPERTS,
        "obs_dim": NSM_OBS_DIM,
        "voxel_dim": 48,
        "params": int(n_params),
        "elapsed_min": round(elapsed_min, 2),
        "total_sim_steps": int(total_steps),
        "best_phase1_dagger_loss": round(float(best_dagger_loss), 5),
        "best_phase2_ppo_reward": round(float(best_p2_rew), 4),
        "final_metrics": {k: round(float(v), 4) for k, v in ep_metrics.items()},
        "mode_expert_specialization": mode_expert_mat,
        "onnx_path": str(args.onnx_out),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, default=lambda x: float(x) if hasattr(x, "item") else str(x)))
    print(f"\n[Week 8 v4 NSM-HOI DONE in {elapsed_min:.1f} min] Exported unified ONNX -> {args.onnx_out}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
