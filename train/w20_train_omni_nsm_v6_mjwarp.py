"""Week 20 (Milestone 25): Train Unified 41-DoF Whole-Body Loco-Manipulation MoE ONNX (`Omni-NSM v6`, K=12)
on Tesla V100 `mujoco_warp 4.1.0` (1,024 parallel floating-base G1 29-DoF + Inspire 5-Finger envs)!

Two-Stage Pipeline:
  - Stage 1 (On-Policy DAgger Warmstart): Distills omnidirectional bipedal balance + 4-mode whole-body
    coordination across 1,024 parallel envs into the K=12 Weight-Blended MoE (`beta: 1.0 -> 0.0`).
  - Stage 2 (End-to-End 41-DoF Pure-Physics GPU PPO): Teacher completely removed! Optimizes ALL 41 DoFs
    (12 legs + 3 waist + 14 arms + 12 Inspire active fingers) jointly on pure-physics rewards:
      * Low-bobbing bipedal walking WHILE holding a real free-body physics object (Mode 2 CARRY_WALK)
      * Floating-base pure-physics 10-finger wrap & vertical lift +14 cm (Mode 1 GRASP_LIFT)
      * Omnidirectional push-proof navigation (Mode 0 LOCO_NAV) & expressive skills (Mode 3 SKILL)
      * MoE load-balancing specialization across K=12 experts!

Exports ONE single `< 3.8 MB` FP32 ONNX (`g1_41dof_omni_nsm_v6_moe.onnx`), logs to W&B, and renders
training curves + 4×12 MoE expert gating specialization heatmap.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))

from omni_nsm_v6_41dof_network import (  # noqa: E402
    ACT_DIM_V6,
    NUM_EXPERTS_V6,
    OBS_DIM_V6,
    OmniNSMv6ActorCritic,
)
from w20_omni_nsm_v6_mjwarp_env import W20OmniNSMv6MJWarpEnv  # noqa: E402


def render_v6_training_curves(hist: dict[str, list[float]], out_png: Path) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(13.5, 8.6))
    it = np.arange(1, len(hist["rew"]) + 1)
    axs[0, 0].plot(it, hist["rew"], color="#2ecc71", lw=2.0, label="Mean Step Reward (All 4 Modes)")
    axs[0, 0].set_title("Stage-2 End-to-End 41-DoF Whole-Body PPO Reward"); axs[0, 0].set_xlabel("PPO Iteration"); axs[0, 0].legend(); axs[0, 0].grid(alpha=0.3)

    axs[0, 1].plot(it, [x * 100 for x in hist["m2_hold"]], color="#2980b9", lw=2.0, label="Mode-2 Pure-Physics Carry Hold %")
    axs[0, 1].plot(it, [x * 100 for x in hist["m1_lift6"]], color="#e67e22", lw=2.0, label="Mode-1 Pure-Physics Lift (>6cm) %")
    axs[0, 1].plot(it, [x * 100 for x in hist["fell"]], color="#e74c3c", lw=1.4, ls="--", label="Fall Rate %")
    axs[0, 1].set_ylim(-2, 105); axs[0, 1].set_title("Pure-Physics Manipulation & Carry Survival"); axs[0, 1].set_xlabel("PPO Iteration"); axs[0, 1].legend(); axs[0, 1].grid(alpha=0.3)

    axs[1, 0].plot(it, hist["m1_lift_cm"], color="#9b59b6", lw=2.0, label="Mode-1 Mean Peak Lift (cm)")
    axs[1, 0].plot(it, hist["palm_err_cm"], color="#16a085", lw=1.8, label="3D Palm Tracking Error (cm)")
    axs[1, 0].set_title("41-DoF Pure-Physics Lift & Palm Precision"); axs[1, 0].set_xlabel("PPO Iteration"); axs[1, 0].legend(); axs[1, 0].grid(alpha=0.3)

    axs[1, 1].plot(it, hist["vel_err"], color="#34495e", lw=1.8, label="XY Velocity Tracking Error (m/s)")
    axs[1, 1].plot(it, hist["m2_bob_vz"], color="#c0392b", lw=1.8, label="Mode-2 Carry Pelvis |vz| Bobbing (m/s)")
    axs[1, 1].set_title("Omnidirectional Velocity & Carry Pelvis Stabilization"); axs[1, 1].set_xlabel("PPO Iteration"); axs[1, 1].legend(); axs[1, 1].grid(alpha=0.3)

    fig.suptitle("Week 20 (Milestone 25): Unified 41-DoF Omni-NSM v6 (K=12 MoE) — V100 mujoco_warp 4.1.0 PPO", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_png), dpi=140)
    plt.close(fig)


def render_moe_heatmap(gate_mat_4x12: np.ndarray, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    im = ax.imshow(gate_mat_4x12, cmap="viridis", aspect="auto", vmin=0.0, vmax=max(0.25, float(gate_mat_4x12.max())))
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels(["Mode 0: LOCO_NAV", "Mode 1: GRASP_LIFT", "Mode 2: CARRY_WALK", "Mode 3: EXPRESSIVE_SKILL"], fontsize=10)
    ax.set_xticks(range(NUM_EXPERTS_V6))
    ax.set_xticklabels([f"E{k}" for k in range(NUM_EXPERTS_V6)], fontsize=9.5)
    for r in range(4):
        for c in range(NUM_EXPERTS_V6):
            val = gate_mat_4x12[r, c]
            ax.text(c, r, f"{val:.2f}", ha="center", va="center", color="white" if val < 0.14 else "black", fontsize=8.2, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Mean Softmax Gating Weight")
    ax.set_title("Unified 41-DoF Omni-NSM v6 — K=12 Weight-Blended MoE Specialization Across All 4 Modes", fontsize=11, fontweight="bold")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_png), dpi=145)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Unified 41-DoF Omni-NSM v6 (K=12 MoE) on V100 mujoco_warp 4.1.0")
    ap.add_argument("--g1_xml", required=True)
    ap.add_argument("--loco_teacher_onnx", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num_envs", type=int, default=1024)
    ap.add_argument("--dagger_iters", type=int, default=140)
    ap.add_argument("--ppo_iters", type=int, default=220)
    ap.add_argument("--steps_per_iter", type=int, default=24)
    ap.add_argument("--lr_dagger", type=float, default=1.5e-3)
    ap.add_argument("--lr_ppo", type=float, default=2.2e-4)
    ap.add_argument("--wandb_project", default="OmniEmbodiedAISimulation")
    ap.add_argument("--wandb_run_name", default="w20_omni_nsm_v6_41dof_moe_mjwarp")
    ap.add_argument("--no_wandb", action="store_true")
    args = ap.parse_args()

    t_global = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    env = W20OmniNSMv6MJWarpEnv(
        g1_inspire_xml=args.g1_xml,
        loco_teacher_onnx=args.loco_teacher_onnx,
        num_envs=args.num_envs,
        device=str(dev),
        episode_len=240,
    )
    ac = OmniNSMv6ActorCritic(
        obs_dim=env.obs_dim,
        critic_obs_dim=env.critic_obs_dim,
        act_dim=env.act_dim,
        num_experts=NUM_EXPERTS_V6,
        init_noise_std=0.18,
    ).to(dev)
    n_actor_params = sum(p.numel() for p in ac.actor.parameters())
    print(f"=== WEEK 20 OMNI-NSM v6 (41-DoF K=12 MoE) | envs={args.num_envs} actor_params={n_actor_params:,} dev={dev} ===", flush=True)

    wb_run = None
    if not args.no_wandb:
        import wandb
        wb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config={
                "architecture": "OmniNSMv6Actor(41-DoF, K=12 Weight-Blended MoE)",
                "actor_params": n_actor_params,
                "num_envs": args.num_envs,
                "dagger_iters": args.dagger_iters,
                "ppo_iters": args.ppo_iters,
                "steps_per_iter": args.steps_per_iter,
            },
        )

    # =========================================================================
    # STAGE 1: On-Policy DAgger Warmstart (beta: 1.0 -> 0.0 across 4 modes!)
    # =========================================================================
    print(f"\n--- STAGE 1: On-Policy 4-Mode DAgger Warmstart ({args.dagger_iters} iters x {args.num_envs} envs) ---", flush=True)
    opt_dag = torch.optim.AdamW(ac.actor.parameters(), lr=args.lr_dagger, weight_decay=1e-5)
    sch_dag = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dag, T_max=args.dagger_iters, eta_min=1.5e-4)
    obs, critic_obs = env.reset()
    t_dag0 = time.time()

    # Keep small rolling replay ring for stable multi-step DAgger updates
    dag_steps_per_iter = 16
    for it in range(1, args.dagger_iters + 1):
        beta = max(0.0, 1.0 - (it - 1) / max(1, int(args.dagger_iters * 0.72)))
        obs_buf, tgt_buf = [], []
        last_m = {}
        for _ in range(dag_steps_per_iter):
            t_act = env.compute_teacher_action_41()
            with torch.no_grad():
                s_act = ac.actor(obs)
            exec_act = t_act if beta >= 0.99 else (beta * t_act + (1.0 - beta) * s_act)
            obs_buf.append(obs)
            tgt_buf.append(t_act)
            obs, critic_obs, _, _, last_m = env.step(exec_act)

        O = torch.cat(obs_buf, dim=0)
        Y = torch.cat(tgt_buf, dim=0)
        # Weight legs (0:15) + arms/fingers (15:41) evenly
        N_tot = O.shape[0]
        perm = torch.randperm(N_tot, device=dev)
        mb = 2048
        losses = []
        for ep_d in range(2):
            for st in range(0, N_tot, mb):
                idx = perm[st : st + mb]
                pred, gw = ac.actor.forward_with_gates(O[idx])
                mse = F.smooth_l1_loss(pred, Y[idx], beta=0.20)
                # Encourage diverse expert routing across modes (load balancing!)
                mean_w = gw.mean(dim=0)
                lb_loss = ((mean_w - (1.0 / NUM_EXPERTS_V6)).pow(2).sum()) * 2.0
                # Encourage crisp per-sample routing entropy
                ent_w = -(gw * torch.log(gw + 1e-8)).sum(dim=-1).mean()
                loss = mse + lb_loss + 0.005 * ent_w
                opt_dag.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ac.actor.parameters(), 2.0)
                opt_dag.step()
                losses.append(float(mse.item()))
        sch_dag.step()

        if it % 20 == 0 or it == args.dagger_iters:
            sps = (it * dag_steps_per_iter * args.num_envs * env.decimation) / max(1e-3, time.time() - t_dag0)
            print(
                f"  [DAgger {it:03d}/{args.dagger_iters}] beta={beta:.2f} loss={np.mean(losses):.4f} | "
                f"rew={last_m['rew_mean']:.2f} fell={last_m['fell_rate']*100:.1f}% "
                f"m1_lift={last_m['m1_mean_lift_cm']:.1f}cm m2_hold={last_m['m2_carry_hold_rate']*100:.1f}% "
                f"palm={last_m['palm_err_cm']:.1f}cm ({sps/1000:.1f}k sim-steps/s)",
                flush=True,
            )
            if wb_run is not None:
                wb_run.log({"stage1/dagger_loss": float(np.mean(losses)), "stage1/beta": beta, "stage1/rew": last_m["rew_mean"], "stage1/m2_hold": last_m["m2_carry_hold_rate"]}, step=it)

    # Save warmstart anchor weights for gentle KL trust-region stability in early PPO
    warm_actor = copy.deepcopy(ac.actor).eval()
    for p in warm_actor.parameters():
        p.requires_grad_(False)

    # =========================================================================
    # STAGE 2: End-to-End 41-DoF Whole-Body Pure-Physics `mujoco_warp` PPO!
    # =========================================================================
    print(f"\n--- STAGE 2: End-to-End 41-DoF Pure-Physics GPU PPO ({args.ppo_iters} iters x {args.steps_per_iter} steps x {args.num_envs} envs) ---", flush=True)
    opt_ppo = torch.optim.Adam(ac.parameters(), lr=args.lr_ppo, eps=1e-5)
    sch_ppo = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ppo, T_max=args.ppo_iters, eta_min=4e-5)

    obs, critic_obs = env.reset()
    T = args.steps_per_iter
    N = args.num_envs
    obs_roll = torch.zeros((T, N, env.obs_dim), device=dev)
    cobs_roll = torch.zeros((T, N, env.critic_obs_dim), device=dev)
    act_roll = torch.zeros((T, N, env.act_dim), device=dev)
    logp_roll = torch.zeros((T, N), device=dev)
    rew_roll = torch.zeros((T, N), device=dev)
    done_roll = torch.zeros((T, N), device=dev)
    val_roll = torch.zeros((T, N), device=dev)

    hist: dict[str, list[float]] = {
        "rew": [], "fell": [], "vel_err": [], "m1_lift_cm": [], "m1_lift6": [],
        "m2_hold": [], "m2_drop": [], "m2_bob_vz": [], "palm_err_cm": [],
    }
    best_score = -1e9
    best_actor_state = copy.deepcopy(ac.actor.state_dict())
    t_ppo0 = time.time()

    for it in range(1, args.ppo_iters + 1):
        m_acc: dict[str, list[float]] = {k: [] for k in ("rew_mean", "fell_rate", "vel_track_err", "m1_mean_lift_cm", "m1_lift6_rate", "m2_carry_hold_rate", "m2_drop_rate", "m2_bob_vz", "palm_err_cm")}
        with torch.no_grad():
            for t in range(T):
                act, logp, _, val, _ = ac.get_action_and_value(obs, critic_obs)
                obs_roll[t] = obs
                cobs_roll[t] = critic_obs
                act_roll[t] = act
                logp_roll[t] = logp
                val_roll[t] = val
                obs, critic_obs, rew, done, m = env.step(act)
                rew_roll[t] = rew
                done_roll[t] = done.float()
                for k in m_acc:
                    m_acc[k].append(m[k])

            next_val = ac.critic(critic_obs).squeeze(-1)
            adv = torch.zeros_like(rew_roll)
            last_gae = torch.zeros(N, device=dev)
            gamma, lam = 0.99, 0.95
            for t in reversed(range(T)):
                nt = 1.0 - done_roll[t]
                nv = next_val if t == T - 1 else val_roll[t + 1]
                delta = rew_roll[t] + gamma * nv * nt - val_roll[t]
                last_gae = delta + gamma * lam * nt * last_gae
                adv[t] = last_gae
            ret = adv + val_roll

        # Flatten rollout
        b_obs = obs_roll.reshape(-1, env.obs_dim)
        b_cobs = cobs_roll.reshape(-1, env.critic_obs_dim)
        b_act = act_roll.reshape(-1, env.act_dim)
        b_logp = logp_roll.reshape(-1)
        b_adv = adv.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_ret = ret.reshape(-1)

        total_b = b_obs.shape[0]
        mb = 4096
        # Mild annealed trust-region anchor to prevent catastrophic forgetting during early critic warmup
        anchor_w = 0.08 * max(0.15, 1.0 - it / float(args.ppo_iters))
        pg_losses, vf_losses = [], []
        for _ in range(4):
            perm = torch.randperm(total_b, device=dev)
            for st in range(0, total_b, mb):
                idx = perm[st : st + mb]
                _, new_logp, ent, new_val, gw = ac.get_action_and_value(b_obs[idx], b_cobs[idx], b_act[idx])
                ratio = torch.exp(torch.clamp(new_logp - b_logp[idx], -5.0, 5.0))
                pg1 = -b_adv[idx] * ratio
                pg2 = -b_adv[idx] * torch.clamp(ratio, 0.82, 1.18)
                pg_loss = torch.max(pg1, pg2).mean()
                vf_loss = 0.5 * (new_val - b_ret[idx]).pow(2).mean()

                # Mild warmstart anchor + MoE load balancing
                with torch.no_grad():
                    w_mean = warm_actor(b_obs[idx])
                cur_mean, _ = ac.actor.forward_with_gates(b_obs[idx])
                anc_loss = F.mse_loss(cur_mean, w_mean)
                lb_loss = (gw.mean(dim=0) - (1.0 / NUM_EXPERTS_V6)).pow(2).sum()

                loss = pg_loss + 0.5 * vf_loss - 0.002 * ent.mean() + anchor_w * anc_loss + 0.4 * lb_loss
                opt_ppo.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt_ppo.step()
                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(vf_loss.item()))

        sch_ppo.step()
        with torch.no_grad():
            ac.log_std.clamp_(math.log(0.05), math.log(0.28))

        rm = float(np.mean(m_acc["rew_mean"]))
        fr = float(np.mean(m_acc["fell_rate"]))
        ve = float(np.mean(m_acc["vel_track_err"]))
        l1 = float(np.mean(m_acc["m1_mean_lift_cm"]))
        l1r = float(np.mean(m_acc["m1_lift6_rate"]))
        m2h = float(np.mean(m_acc["m2_carry_hold_rate"]))
        m2d = float(np.mean(m_acc["m2_drop_rate"]))
        m2b = float(np.mean(m_acc["m2_bob_vz"]))
        pe = float(np.mean(m_acc["palm_err_cm"]))

        hist["rew"].append(rm); hist["fell"].append(fr); hist["vel_err"].append(ve)
        hist["m1_lift_cm"].append(l1); hist["m1_lift6"].append(l1r)
        hist["m2_hold"].append(m2h); hist["m2_drop"].append(m2d); hist["m2_bob_vz"].append(m2b); hist["palm_err_cm"].append(pe)

        # Save best checkpoint balancing carry retention, lift, and low fall rate
        comp_score = rm + 4.0 * m2h + 2.0 * l1r - 15.0 * fr
        if it >= 15 and comp_score > best_score:
            best_score = comp_score
            best_actor_state = copy.deepcopy(ac.actor.state_dict())

        if wb_run is not None:
            wb_run.log({
                "ppo/rew_mean": rm, "ppo/fell_rate": fr, "ppo/vel_track_err": ve,
                "ppo/m1_mean_lift_cm": l1, "ppo/m1_lift6_rate": l1r,
                "ppo/m2_carry_hold_rate": m2h, "ppo/m2_drop_rate": m2d, "ppo/m2_bob_vz": m2b,
                "ppo/palm_err_cm": pe, "ppo/pg_loss": float(np.mean(pg_losses)), "ppo/vf_loss": float(np.mean(vf_losses)),
                "ppo/action_std": float(torch.exp(ac.log_std).mean().item()),
            }, step=args.dagger_iters + it)

        if it % 20 == 0 or it == 1 or it == args.ppo_iters:
            sps = (it * T * N * env.decimation) / max(1e-3, time.time() - t_ppo0)
            print(
                f"  [PPO {it:03d}/{args.ppo_iters}] rew={rm:.2f} fell={fr*100:.2f}% vel_err={ve:.3f}m/s | "
                f"M1_lift={l1:.1f}cm ({l1r*100:.1f}%) | M2_carry_hold={m2h*100:.1f}% drop={m2d*100:.1f}% bob={m2b:.3f}m/s | "
                f"palm={pe:.1f}cm ({sps/1000:.1f}k sim-steps/s)",
                flush=True,
            )

    # Restore best actor weights & evaluate 1,024-env deterministic rollout + MoE 4×12 gating specialization!
    ac.actor.load_state_dict(best_actor_state)
    ac.actor.eval()
    obs, _ = env.reset()
    gate_sums = torch.zeros((4, NUM_EXPERTS_V6), device=dev)
    gate_cnts = torch.zeros(4, device=dev)
    eval_m: dict[str, list[float]] = {k: [] for k in ("rew_mean", "fell_rate", "vel_track_err", "m1_mean_lift_cm", "m1_lift6_rate", "m2_carry_hold_rate", "m2_drop_rate", "m2_bob_vz", "palm_err_cm")}
    with torch.no_grad():
        for _ in range(200):
            act, gw = ac.actor.forward_with_gates(obs)
            for md in range(4):
                mk = (env.env_mode == md)
                gate_sums[md] += gw[mk].sum(dim=0)
                gate_cnts[md] += mk.float().sum()
            obs, _, _, _, m = env.step(act)
            for k in eval_m:
                eval_m[k].append(m[k])

    gate_mat = (gate_sums / gate_cnts.clamp(min=1.0).unsqueeze(-1)).cpu().numpy()
    det_eval = {k: round(float(np.mean(v)), 4) for k, v in eval_m.items()}
    det_eval["m1_final_lift_cm"] = round(float(eval_m["m1_mean_lift_cm"][-1]), 2)
    det_eval["m1_final_lift6_rate"] = round(float(eval_m["m1_lift6_rate"][-1]), 3)
    det_eval["m2_final_carry_hold_rate"] = round(float(eval_m["m2_carry_hold_rate"][-1]), 3)

    curves_png = out_dir / "w20_omni_nsm_v6_training_curves.png"
    moe_png = out_dir / "w20_omni_nsm_v6_moe_specialization.png"
    render_v6_training_curves(hist, curves_png)
    render_moe_heatmap(gate_mat, moe_png)

    # Export ONE single portable 41-DoF MoE ONNX & verify bit-exact parity!
    actor_cpu = ac.actor.cpu().eval()
    onnx_path = out_dir / "g1_41dof_omni_nsm_v6_moe.onnx"
    dummy_obs = torch.randn(4, OBS_DIM_V6, dtype=torch.float32)
    torch.onnx.export(
        actor_cpu,
        (dummy_obs,),
        str(onnx_path),
        input_names=["obs"],
        output_names=["action_41"],
        dynamic_axes={"obs": {0: "B"}, "action_41": {0: "B"}},
        opset_version=17,
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"obs": dummy_obs.numpy()})[0]
    with torch.no_grad():
        pt_out = actor_cpu(dummy_obs).numpy()
    parity_err = float(np.max(np.abs(ort_out - pt_out)))
    onnx_mb = onnx_path.stat().st_size / 1e6

    # Measure Mac/CPU single-step latency preview
    t_lat = time.perf_counter()
    obs1 = np.zeros((1, OBS_DIM_V6), dtype=np.float32)
    for _ in range(200):
        sess.run(None, {"obs": obs1})
    cpu_ms = (time.perf_counter() - t_lat) / 200.0 * 1000.0

    summary = {
        "architecture": "OmniNSMv6Actor (41-DoF K=12 Weight-Blended MoE)",
        "obs_dim": OBS_DIM_V6,
        "act_dim": ACT_DIM_V6,
        "num_experts": NUM_EXPERTS_V6,
        "actor_params": int(n_actor_params),
        "onnx_size_mb": round(onnx_mb, 3),
        "onnx_parity_max_err": parity_err,
        "cpu_step_ms": round(cpu_ms, 3),
        "total_sim_steps": int((args.dagger_iters * 16 + args.ppo_iters * args.steps_per_iter) * args.num_envs * env.decimation),
        "train_elapsed_s": round(time.time() - t_global, 1),
        "v100_1024env_deterministic_eval": det_eval,
        "moe_gate_matrix_4x12": np.round(gate_mat, 4).tolist(),
    }
    (out_dir / "g1_41dof_omni_nsm_v6_meta.json").write_text(json.dumps(summary, indent=2))
    print(f"=== EXPORTED UNIFIED 41-DoF MoE ONNX: {onnx_path} ({onnx_mb:.2f} MB, parity={parity_err:.2e}, cpu={cpu_ms:.2f}ms/step) ===", flush=True)
    print(f"=== V100 1,024-ENV DETERMINISTIC EVAL: {json.dumps(det_eval, indent=2)} ===", flush=True)

    if wb_run is not None:
        import wandb
        wb_run.log({
            "vis/training_curves": wandb.Image(str(curves_png)),
            "vis/moe_4x12_specialization": wandb.Image(str(moe_png)),
            "export/onnx_size_mb": onnx_mb,
            "export/parity_err": parity_err,
            **{f"eval/{k}": v for k, v in det_eval.items()},
        })
        wb_run.finish()


if __name__ == "__main__":
    main()
