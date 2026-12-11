"""Week 8 v5 Training Pipeline: Unified Omni-NSM (K=12 Weight-Blended MoE Whole-Body Cerebellum)
on Unitree G1 23-DoF in Native MuJoCo Warp 4.1.0 (V100 32GB).

Distills ALL 6 continuous modes — Modes 0..4 Real-Physics Dual-Table Pick-Carry-Place HOI
(48-voxel scene sensor + Bi-Directional control + symmetric L/R turns + ±35 N pushes) AND
Mode 5 General Whole-Body Motion Tracking across ALL 26 Universal Motion Library v2 clips
(Meta AI4AnimationPy + NVIDIA Kimodo-G1 + HybrIK + L/R mirrors + live cross-skill & HOI<->Skill
transitions) — into ONE SINGLE unified ONNX policy (`checkpoints/g1_23dof_omni_nsm_v5_mjwarp.onnx`).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from g1_23dof_mjwarp_omni_nsm_v5_env import G1MjWarpOmniNSMv5Env
from nsm_hoi_network import mirror_dof_torch
from omni_nsm_network import (
    OMNI_ACTION_DIM,
    OMNI_MODE_NAMES,
    OMNI_NUM_EXPERTS,
    OMNI_OBS_DIM,
    OmniNSMActor,
    OmniNSMUpcycledActor,
    export_omni_nsm_onnx,
    mirror_omni_nsm_obs_torch,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Week 8 v5 Unified Omni-NSM (K=12 MoE) on V100 MuJoCo Warp 4.1")
    p.add_argument("--mjcf", type=str, required=True)
    p.add_argument("--gait_bank", type=str, required=True)
    p.add_argument("--motion_lib", type=str, required=True)
    p.add_argument("--nsm_v4_teacher", type=str, required=True)
    p.add_argument("--w7_teacher", type=str, required=True)
    p.add_argument("--num_envs", type=int, default=2048)
    p.add_argument("--rollout_steps", type=int, default=24)
    p.add_argument("--dagger_iters", type=int, default=180)
    p.add_argument("--out_dir", type=str, default="runs/g1_omni_nsm_v5")
    p.add_argument("--onnx_out", type=str, default="checkpoints/g1_23dof_omni_nsm_v5_mjwarp.onnx")
    p.add_argument("--wandb_project", type=str, default="omni-embodied-g1-hoi")
    p.add_argument("--wandb_run_name", type=str, default="g1_omni_nsm_v5_k12_moe")
    p.add_argument("--resume_ckpt", type=str, default="")
    p.add_argument("--upcycle", action="store_true", help="Use MoE-Upcycled K=12 OmniNSMUpcycledActor (E0..E7 HOI + E8..E11 Mimic + transition adapter)")
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--beta_start", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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

    print(f"[Week 8 v5 Omni-NSM] Initializing {args.num_envs}-world MuJoCo Warp 4.1 environment...", flush=True)
    env = G1MjWarpOmniNSMv5Env(
        num_envs=args.num_envs,
        mjcf_path=args.mjcf,
        gait_bank_path=args.gait_bank,
        motion_lib_path=args.motion_lib,
        nsm_v4_teacher_onnx=args.nsm_v4_teacher,
        w7_teacher_onnx=args.w7_teacher,
        device=str(device),
        max_episode_s=12.0,
    )

    if args.upcycle:
        actor = OmniNSMUpcycledActor(args.nsm_v4_teacher, args.w7_teacher).to(device)
        train_params = [p for p in actor.parameters() if p.requires_grad]
    else:
        actor = OmniNSMActor(obs_dim=OMNI_OBS_DIM, action_dim=OMNI_ACTION_DIM, num_experts=OMNI_NUM_EXPERTS).to(device)
        train_params = list(actor.parameters())
    if args.resume_ckpt:
        actor.load_state_dict(torch.load(args.resume_ckpt, map_location=device))
        print(f"[Week 8 v5 Omni-NSM] Warm-started weights from {args.resume_ckpt}!", flush=True)
    n_params = sum(p.numel() for p in actor.parameters())
    n_train = sum(p.numel() for p in train_params)
    print(f"[Week 8 v5 Omni-NSM] Ready: {n_params/1e6:.2f}M total params ({n_train/1e3:.1f}k trainable), K={OMNI_NUM_EXPERTS} Experts, {OMNI_OBS_DIM}D obs", flush=True)

    opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.dagger_iters, eta_min=max(3.0e-5, args.lr * 0.08))
    dof_weights = torch.tensor([1.6] * 13 + [1.25] * 10, device=device, dtype=torch.float32)

    obs = env.reset()
    t_start = time.time()
    best_loss = 1e9
    total_steps = 0

    print(f"\n=== Unified Omni-NSM Multi-Mode Physics DAgger ({args.dagger_iters} iters x {args.num_envs} worlds x {args.rollout_steps} steps) ===", flush=True)
    for it in range(1, args.dagger_iters + 1):
        # Smoothly anneal student closed-loop execution ratio beta: beta_start -> 0.94
        if args.beta_start > 0.0:
            beta = min(0.94, args.beta_start + (0.94 - args.beta_start) * (it / float(max(1, int(args.dagger_iters * 0.60)))))
        else:
            beta = min(0.92, max(0.0, (it - 18) / float(max(1, int(args.dagger_iters * 0.62)))))

        buf_obs = torch.empty((args.rollout_steps, args.num_envs, OMNI_OBS_DIM), device=device)
        buf_tgt = torch.empty((args.rollout_steps, args.num_envs, OMNI_ACTION_DIM), device=device)
        buf_modes = torch.empty((args.rollout_steps, args.num_envs), device=device, dtype=torch.long)

        ep_metrics: dict[str, float] = {}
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
                    use_stu = torch.rand((args.num_envs, 1), device=device) < beta
                    act_exec = torch.where(use_stu, act_student, act_teacher)
                obs, ep_metrics = env.step(act_exec)
                total_steps += args.num_envs

        flat_obs = buf_obs.reshape(-1, OMNI_OBS_DIM)
        flat_tgt = buf_tgt.reshape(-1, OMNI_ACTION_DIM)
        flat_modes = buf_modes.reshape(-1)
        B_tot = flat_obs.shape[0]
        mb_size = 4096

        actor.train()
        loss_acc, hoi_rmse_acc, mimic_rmse_acc, sym_acc, ent_acc, n_upd = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        omega_mean = torch.zeros(OMNI_NUM_EXPERTS, device=device)

        for _epoch in range(3):
            perm = torch.randperm(B_tot, device=device)
            for s in range(0, B_tot, mb_size):
                idx = perm[s:s + mb_size]
                x_b = flat_obs[idx]
                y_b = flat_tgt[idx]
                m_b = flat_modes[idx]

                # Exact Z2 L/R Mirror Augmentation across ALL 6 modes (HOI + 26 Universal Clips)!
                x_m = mirror_omni_nsm_obs_torch(x_b)
                y_m = mirror_dof_torch(y_b)

                pred, om = actor(x_b)
                pred_m, om_m = actor(x_m)

                err_orig = ((pred - y_b) ** 2) * dof_weights
                err_mirr = ((pred_m - y_m) ** 2) * dof_weights
                # Upweight critical Mode 2 (PickLift Mode 1->2 clamp!) and Mode 5 (26 Universal Clips)
                mode_w = torch.ones_like(m_b, dtype=torch.float32)
                mode_w[m_b == 2] = 2.4
                mode_w[m_b == 5] = 1.35
                loss_im = 0.5 * ((err_orig.mean(dim=-1) * mode_w).mean() + (err_mirr.mean(dim=-1) * mode_w).mean())
                loss_sym = F.mse_loss(pred_m, mirror_dof_torch(pred))

                # K=12 MoE load-balancing regularizer (for upcycle mode, balance E8..E11 mimic experts across skills!)
                om_all = torch.cat([om, om_m], dim=0)
                om_avg = om_all.mean(dim=0)
                if args.upcycle:
                    m5_mask = torch.cat([m_b == 5, m_b == 5], dim=0)
                    if m5_mask.any():
                        om_m5 = om_all[m5_mask, 8:12]
                        om_m5_avg = om_m5.mean(dim=0)
                        loss_bal = ((om_m5_avg - 0.25) ** 2).sum() * 4.0 + 0.05 * (-(om_m5 * torch.log(om_m5.clamp(min=1e-6))).sum(dim=-1).mean())
                    else:
                        loss_bal = torch.tensor(0.0, device=device)
                else:
                    loss_bal = ((om_avg - (1.0 / OMNI_NUM_EXPERTS)) ** 2).sum() * OMNI_NUM_EXPERTS
                gate_ent = -(om_all * torch.log(om_all.clamp(min=1e-6))).sum(dim=-1).mean()

                loss = loss_im + 0.18 * loss_sym + 0.025 * loss_bal
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(train_params, 1.0)
                opt.step()

                with torch.no_grad():
                    loss_acc += float(loss.item())
                    m_hoi = m_b < 5
                    m_mim = m_b == 5
                    if m_hoi.any():
                        hoi_rmse_acc += float(torch.sqrt(F.mse_loss(pred[m_hoi], y_b[m_hoi])).item())
                    if m_mim.any():
                        mimic_rmse_acc += float(torch.sqrt(F.mse_loss(pred[m_mim], y_b[m_mim])).item())
                    sym_acc += float(loss_sym.item())
                    ent_acc += float(gate_ent.item())
                    omega_mean += om_avg
                    n_upd += 1

        sched.step()
        loss_acc /= max(1, n_upd)
        hoi_rmse_acc /= max(1, n_upd)
        mimic_rmse_acc /= max(1, n_upd)
        sym_acc /= max(1, n_upd)
        ent_acc /= max(1, n_upd)
        omega_mean /= max(1, n_upd)

        if (beta >= 0.80 or it == args.dagger_iters) and loss_acc < best_loss:
            best_loss = loss_acc
            torch.save(actor.state_dict(), out_dir / "omni_nsm_v5_best.pt")

        if it % 20 == 0 or it == 1 or it == args.dagger_iters:
            sps = total_steps / max(1e-3, time.time() - t_start)
            om_str = ",".join(f"{v:.2f}" for v in omega_mean.cpu().tolist())
            print(
                f"  [Omni-NSM {it:3d}/{args.dagger_iters}] beta={beta:.2f} loss={loss_acc:.4f} "
                f"hoiRMSE={hoi_rmse_acc:.3f} mimRMSE={mimic_rmse_acc:.3f} sym={sym_acc:.4f} "
                f"ent={ent_acc:.2f} fall={ep_metrics.get('fall_rate', 0)*100:.2f}% "
                f"cPitch={ep_metrics.get('carry_pitch_rms_deg', 0):.1f}deg "
                f"mimQ={ep_metrics.get('mimic_q_rmse_deg', 0):.1f}deg "
                f"E12=[{om_str}] ({sps/1e3:.1f}k sps)",
                flush=True,
            )

        if wandb_run is not None:
            log_d = {
                "step": total_steps,
                "OmniNSM/loss": loss_acc,
                "OmniNSM/hoi_action_rmse": hoi_rmse_acc,
                "OmniNSM/mimic_action_rmse": mimic_rmse_acc,
                "OmniNSM/mirror_sym_loss": sym_acc,
                "OmniNSM/gate_entropy": ent_acc,
                "OmniNSM/beta_student": beta,
                "Metrics/fall_rate": ep_metrics.get("fall_rate", 0.0),
                "Metrics/box_drop_rate": ep_metrics.get("box_drop_rate", 0.0),
                "Metrics/carry_pitch_rms_deg": ep_metrics.get("carry_pitch_rms_deg", 0.0),
                "Metrics/idle_pitch_rms_deg": ep_metrics.get("idle_pitch_rms_deg", 0.0),
                "Metrics/mimic_q_rmse_deg": ep_metrics.get("mimic_q_rmse_deg", 0.0),
            }
            for ek in range(OMNI_NUM_EXPERTS):
                log_d[f"NSM_K12/expert_{ek}_usage"] = float(omega_mean[ek].item())
            wandb_run.log(log_d)

    # Export best closed-loop unified Omni-NSM ONNX!
    actor.load_state_dict(torch.load(out_dir / "omni_nsm_v5_best.pt", map_location=device))
    export_omni_nsm_onnx(copy.deepcopy(actor), args.onnx_out)
    elapsed_min = (time.time() - t_start) / 60.0

    # Measure per-mode K=12 expert specialization matrix
    actor.eval()
    mode_expert_mat = {}
    with torch.no_grad():
        _, om_final = actor(obs)
        for m_id, m_name in enumerate(OMNI_MODE_NAMES):
            mask = env.mode == m_id
            if mask.any():
                mode_expert_mat[m_name] = [round(float(v), 4) for v in om_final[mask].mean(dim=0).cpu().tolist()]

    summary = {
        "version": "week8_v5_omni_nsm_k12",
        "num_experts": OMNI_NUM_EXPERTS,
        "num_modes": len(OMNI_MODE_NAMES),
        "obs_dim": OMNI_OBS_DIM,
        "voxel_dim": 48,
        "mimic_window_dim": 38,
        "params": int(n_params),
        "elapsed_min": round(elapsed_min, 2),
        "total_sim_steps": int(total_steps),
        "best_closed_loop_loss": round(float(best_loss), 5),
        "final_metrics": {k: round(float(v), 4) for k, v in ep_metrics.items()},
        "mode_expert_specialization": mode_expert_mat,
        "onnx_path": str(args.onnx_out),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[Week 8 v5 Omni-NSM DONE in {elapsed_min:.1f} min] Exported unified ONNX -> {args.onnx_out}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
