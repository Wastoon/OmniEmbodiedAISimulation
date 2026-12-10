"""Native MuJoCo Warp 4.1.0 GPU PPO Trainer for Week 7:
Single Universal Unitree G1 23-DoF Whole-Body Motion Tracker.

Trains ONE clip-ID-free 23-DoF neural policy (113-dim future-window obs -> 23-dim residual)
across our multi-source Unified Motion Library (NVIDIA Kimodo-G1 + Meta AI4AnimationPy +
HybrIK Monocular Video), with:
  - rsl_rl Mirror Symmetry Data Augmentation + Mirror Loss (ICRA 2024)
  - Full W&B offline logging (losses, per-term rewards, RL observables, per-clip eval table)
  - Clean ONNX export + Per-Clip GPU Benchmark + Cross-Engine Matched Multi-Skill Chaining Eval
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from rsl_rl.runners import OnPolicyRunner

from g1_23dof_mjwarp_universal_tracker_env import (
    ACTION_EMA_ALPHA_W7,
    G1UniversalTrackerEnv,
    g1_universal_symmetry_fn,
    get_default_universal_tracker_cfg,
)


def get_universal_train_cfg(exp_name: str, max_iterations: int) -> dict:
    return {
        "algorithm": {
            "class_name": "PPO",
            "clip_param": 0.2,
            "desired_kl": 0.02,
            "entropy_coef": 0.006,
            "gamma": 0.99,
            "lam": 0.95,
            "learning_rate": 8.0e-4,
            "max_grad_norm": 1.0,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "schedule": "adaptive",
            "use_clipped_value_loss": True,
            "value_loss_coef": 1.0,
            "symmetry_cfg": {
                "use_data_augmentation": True,
                "use_mirror_loss": True,
                "data_augmentation_func": g1_universal_symmetry_fn,
                "mirror_loss_coeff": 0.5,
            },
        },
        "actor": {
            "class_name": "MLPModel",
            "activation": "elu",
            "hidden_dims": [512, 256, 128],
            "obs_normalization": False,
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": 0.60,
                "std_type": "scalar",
            },
        },
        "critic": {
            "class_name": "MLPModel",
            "activation": "elu",
            "hidden_dims": [512, 256, 128],
            "obs_normalization": False,
        },
        "obs_groups": {
            "actor": ["policy"],
            "critic": ["critic"],
        },
        "num_steps_per_env": 24,
        "save_interval": 200,
        "experiment_name": exp_name,
        "run_name": "",
        "logger": "wandb",
        "wandb_project": "omni-embodied-g1-universal",
        "max_iterations": max_iterations,
        "seed": 42,
    }


def export_policy_to_onnx(runner: OnPolicyRunner, out_path: Path, num_obs: int = 113) -> None:
    """Export normalized deterministic Actor (113 -> 23) to ONNX (opset 17) via rsl_rl 5.0 API."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.device("cpu"):
        onnx_model = copy.deepcopy(runner.alg.get_policy().as_onnx()).to("cpu").eval()
        dummy = torch.zeros((1, num_obs), dtype=torch.float32, device="cpu")
        torch.onnx.export(
            onnx_model,
            (dummy,),
            str(out_path),
            export_params=True,
            opset_version=17,
            input_names=["obs"],
            output_names=["actions"],
        )
    print(f"[ONNX] Exported Universal 23-DoF Tracker -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)", flush=True)


def run_universal_per_clip_eval(
    mjcf_path: str | Path,
    motion_lib_path: str | Path,
    policy,
    worlds_per_clip: int = 32,
    device: str = "cuda",
) -> dict:
    """Evaluate EVERY base clip (all 3 sources: Kimodo-G1, AI4AnimationPy, HybrIK) cleanly on V100."""
    lib = np.load(str(motion_lib_path), allow_pickle=True)
    all_names = [str(s) for s in lib["clip_names"]]
    all_sources = [str(s) for s in lib["clip_sources"]]
    base_indices = [i for i, n in enumerate(all_names) if not n.endswith("_mirror")]

    n_base = len(base_indices)
    num_worlds = n_base * worlds_per_clip
    cfg = get_default_universal_tracker_cfg(motion_lib_path)
    cfg["add_obs_noise"] = False
    cfg["max_push_vel_xy"] = 0.0
    cfg["rsi_prob"] = 0.0
    cfg["episode_length_s"] = 30.0
    env = G1UniversalTrackerEnv(
        mjcf_path=mjcf_path,
        motion_lib_path=motion_lib_path,
        num_envs=num_worlds,
        cfg=cfg,
        device=device,
    )

    # Assign worlds_per_clip deterministic worlds to each base clip starting at frame 0
    clip_id_list = []
    for cid in base_indices:
        clip_id_list.extend([cid] * worlds_per_clip)
    env.clip_ids = torch.tensor(clip_id_list, device=env.device, dtype=torch.long)
    env.frame_ids.zero_()
    env.blend_rem.zero_()

    g0 = env.clip_offsets[env.clip_ids]
    env.qpos_t[:, 0] = 0.0
    env.qpos_t[:, 1] = torch.linspace(-8.0, 8.0, num_worlds, device=env.device)
    env.qpos_t[:, 2] = torch.clamp(env.lib_rp[g0, 2] + 0.015, min=0.52, max=0.92)
    env.qpos_t[:, 3:7] = env.lib_rq[g0]
    env.qpos_t[:, 7:30] = env.lib_q[g0]
    env.qvel_t[:, :] = 0.0
    env.xfrc_t[:, :, :] = 0.0
    env.ctrl_t[:, :] = env.lib_q[g0]
    env.actions.zero_()
    env.filtered_actions.zero_()
    env.last_filtered_actions.zero_()
    env.last_actions.zero_()
    env.last_last_actions.zero_()

    mjw.kinematics(env.m_gpu, env.d_gpu)
    env._update_state_buffers(update_foot_vel=False)
    env.last_feet_pos.copy_(env.feet_pos)
    env._compute_observations()

    max_len = int(env.clip_lengths[torch.tensor(base_indices, device=env.device)].max().item())
    clip_lens_w = env.clip_lengths[env.clip_ids]

    survived = torch.ones(num_worlds, dtype=torch.bool, device=env.device)
    q23_rmse_sum = torch.zeros(num_worlds, device=env.device)
    leg_rmse_sum = torch.zeros(num_worlds, device=env.device)
    arm_rmse_sum = torch.zeros(num_worlds, device=env.device)
    vel_err_sum = torch.zeros(num_worlds, device=env.device)
    wz_err_sum = torch.zeros(num_worlds, device=env.device)
    slip_sum = torch.zeros(num_worlds, device=env.device)
    jerk_sum = torch.zeros(num_worlds, device=env.device)
    valid_steps = torch.zeros(num_worlds, device=env.device)

    t0 = time.time()
    with torch.inference_mode():
        for step_i in range(max_len):
            active = step_i < clip_lens_w
            obs = env.get_observations()
            act = torch.clamp(policy(obs), -100.0, 100.0)
            filt = ACTION_EMA_ALPHA_W7 * act + (1.0 - ACTION_EMA_ALPHA_W7) * env.last_filtered_actions
            target_pos = env.ref_q + env.last_filtered_actions * env.action_scale

            jerk = torch.sqrt(torch.mean(torch.square(act - 2.0 * env.last_actions + env.last_last_actions), dim=-1))
            env.last_last_actions.copy_(env.last_actions)
            env.last_actions.copy_(act)
            env.last_filtered_actions.copy_(filt)
            env.filtered_actions.copy_(filt)
            env.actions.copy_(act)
            env.ctrl_t.copy_(target_pos)
            env.last_feet_pos.copy_(env.feet_pos)

            for _ in range(env.substeps):
                mjw.step(env.m_gpu, env.d_gpu)
            # Clamp frame inside each clip without jumping to random clip during per-clip eval
            env.frame_ids = torch.minimum(env.frame_ids + 1, clip_lens_w - 1)
            env._update_state_buffers(update_foot_vel=True)
            env._compute_observations()

            ok = (env.base_pos[:, 2] >= 0.38) & (env.projected_gravity[:, 2] <= -0.45)
            survived &= torch.where(active, ok, torch.ones_like(ok))

            meas = active & (step_i >= 10)
            if meas.any():
                mf = meas.float()
                q23_rmse_sum += mf * torch.rad2deg(torch.sqrt(torch.mean(torch.square(env.dof_pos - env.ref_q), dim=-1)))
                leg_rmse_sum += mf * torch.rad2deg(torch.sqrt(torch.mean(torch.square(env.dof_pos[:, :13] - env.ref_q[:, :13]), dim=-1)))
                arm_rmse_sum += mf * torch.rad2deg(torch.sqrt(torch.mean(torch.square(env.dof_pos[:, 13:23] - env.ref_q[:, 13:23]), dim=-1)))
                vel_err_sum += mf * torch.norm(env.base_lin_vel[:, 0:2] - env.ref_lv[:, 0:2], dim=-1)
                wz_err_sum += mf * torch.abs(env.base_ang_vel[:, 2] - env.ref_av[:, 2])
                st_mask = (env.feet_pos[:, :, 2] < 0.050).float()
                f_spd = torch.norm(env.feet_vel_xy, dim=-1)
                slip_step = torch.sum(f_spd * st_mask, dim=-1) / torch.clamp(torch.sum(st_mask, dim=-1), min=1.0)
                slip_sum += mf * slip_step
                jerk_sum += mf * jerk
                valid_steps += mf

    wp.synchronize()
    wall_s = time.time() - t0

    per_clip = []
    for idx_b, cid in enumerate(base_indices):
        s0 = idx_b * worlds_per_clip
        s1 = s0 + worlds_per_clip
        sv = survived[s0:s1]
        vs = torch.clamp(valid_steps[s0:s1], min=1.0)
        rate = float(sv.float().mean().item())
        sel = sv if sv.any() else torch.ones_like(sv)
        row = {
            "clip_name": all_names[cid],
            "source": all_sources[cid],
            "frames": int(env.clip_lengths[cid].item()),
            "duration_s": round(float(env.clip_lengths[cid].item()) / 50.0, 2),
            "survival_rate": round(rate, 4),
            "q23_rmse_deg": round(float((q23_rmse_sum[s0:s1][sel] / vs[sel]).mean().item()), 2),
            "leg_rmse_deg": round(float((leg_rmse_sum[s0:s1][sel] / vs[sel]).mean().item()), 2),
            "arm_rmse_deg": round(float((arm_rmse_sum[s0:s1][sel] / vs[sel]).mean().item()), 2),
            "vel_xy_mae_mps": round(float((vel_err_sum[s0:s1][sel] / vs[sel]).mean().item()), 3),
            "wz_mae_rps": round(float((wz_err_sum[s0:s1][sel] / vs[sel]).mean().item()), 3),
            "stance_slip_mps": round(float((slip_sum[s0:s1][sel] / vs[sel]).mean().item()), 3),
            "action_jerk_rms": round(float((jerk_sum[s0:s1][sel] / vs[sel]).mean().item()), 4),
        }
        per_clip.append(row)

    summary = {
        "num_base_clips": n_base,
        "worlds_per_clip": worlds_per_clip,
        "total_eval_worlds": num_worlds,
        "eval_wall_s": round(wall_s, 2),
        "mean_survival_rate": round(float(np.mean([r["survival_rate"] for r in per_clip])), 4),
        "mean_q23_rmse_deg": round(float(np.mean([r["q23_rmse_deg"] for r in per_clip])), 2),
        "mean_leg_rmse_deg": round(float(np.mean([r["leg_rmse_deg"] for r in per_clip])), 2),
        "mean_arm_rmse_deg": round(float(np.mean([r["arm_rmse_deg"] for r in per_clip])), 2),
        "mean_vel_xy_mae_mps": round(float(np.mean([r["vel_xy_mae_mps"] for r in per_clip])), 3),
        "mean_stance_slip_mps": round(float(np.mean([r["stance_slip_mps"] for r in per_clip])), 3),
        "per_clip": per_clip,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mjcf", type=str, required=True)
    parser.add_argument("--motion_lib", type=str, required=True)
    parser.add_argument("--num_envs", type=int, default=2048)
    parser.add_argument("--max_iterations", type=int, default=900)
    parser.add_argument("--log_dir", type=str, required=True)
    parser.add_argument("--onnx_out", type=str, required=True)
    parser.add_argument("--eval_json", type=str, required=True)
    parser.add_argument("--exp_name", type=str, default="g1_23dof_universal_tracker_w7")
    parser.add_argument("--wandb_mode", type=str, default="offline")
    args = parser.parse_args()

    os.environ["WANDB_MODE"] = args.wandb_mode
    os.environ.setdefault("WANDB_DIR", args.log_dir)

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = get_default_universal_tracker_cfg(args.motion_lib)
    train_cfg = get_universal_train_cfg(args.exp_name, args.max_iterations)

    print(
        f"[W7 Train] Initializing G1UniversalTrackerEnv (num_envs={args.num_envs}, "
        f"iters={args.max_iterations}, motion_lib={args.motion_lib})...",
        flush=True,
    )
    env = G1UniversalTrackerEnv(
        mjcf_path=args.mjcf,
        motion_lib_path=args.motion_lib,
        num_envs=args.num_envs,
        cfg=env_cfg,
        device="cuda",
    )
    print(f"[W7 Train] Loaded {env.num_clips} clips (including L/R mirrors) on GPU.", flush=True)

    runner = OnPolicyRunner(env, train_cfg, log_dir=str(log_dir), device="cuda")
    t_start = time.time()
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
    train_wall_s = time.time() - t_start

    export_policy_to_onnx(runner, Path(args.onnx_out), num_obs=env_cfg["num_obs"])

    print("[W7 Eval] Running per-clip V100 evaluation across all multi-source base clips...", flush=True)
    policy = runner.get_inference_policy(device="cuda")
    eval_summary = run_universal_per_clip_eval(
        mjcf_path=args.mjcf,
        motion_lib_path=args.motion_lib,
        policy=policy,
        worlds_per_clip=32,
        device="cuda",
    )
    eval_summary["train_wall_s"] = round(train_wall_s, 1)
    eval_summary["train_num_envs"] = args.num_envs
    eval_summary["train_iterations"] = args.max_iterations
    eval_summary["train_total_env_steps"] = args.num_envs * 24 * args.max_iterations

    eval_path = Path(args.eval_json)
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps(eval_summary, indent=2))

    # Log final per-clip eval table to W&B if active
    try:
        import wandb
        if wandb.run is not None:
            wandb.log({
                "eval/mean_survival_rate": eval_summary["mean_survival_rate"],
                "eval/mean_q23_rmse_deg": eval_summary["mean_q23_rmse_deg"],
                "eval/mean_leg_rmse_deg": eval_summary["mean_leg_rmse_deg"],
                "eval/mean_arm_rmse_deg": eval_summary["mean_arm_rmse_deg"],
                "eval/mean_vel_xy_mae_mps": eval_summary["mean_vel_xy_mae_mps"],
                "eval/mean_stance_slip_mps": eval_summary["mean_stance_slip_mps"],
                "eval/train_wall_s": eval_summary["train_wall_s"],
            })
            cols = ["clip_name", "source", "duration_s", "survival_rate", "q23_rmse_deg", "leg_rmse_deg", "arm_rmse_deg", "vel_xy_mae_mps", "stance_slip_mps"]
            tbl = wandb.Table(columns=cols, data=[[r[c] for c in cols] for r in eval_summary["per_clip"]])
            wandb.log({"eval/per_clip_benchmark": tbl})
            wandb.finish()
    except Exception as e:
        print(f"[W7 Eval] W&B final log note: {e}", flush=True)

    print(
        f"\n[W7 DONE] Train={train_wall_s:.1f}s | Mean Survival={eval_summary['mean_survival_rate']*100:.1f}% | "
        f"Mean 23-DoF RMSE={eval_summary['mean_q23_rmse_deg']:.2f} deg "
        f"(Leg={eval_summary['mean_leg_rmse_deg']:.2f}, Arm={eval_summary['mean_arm_rmse_deg']:.2f}) | "
        f"Vel MAE={eval_summary['mean_vel_xy_mae_mps']:.3f} m/s | Slip={eval_summary['mean_stance_slip_mps']:.3f} m/s",
        flush=True,
    )
    for r in eval_summary["per_clip"]:
        print(
            f"  {r['clip_name']:18s} [{r['source']:22s}] surv={r['survival_rate']*100:5.1f}% "
            f"q23={r['q23_rmse_deg']:5.2f}deg (L={r['leg_rmse_deg']:4.1f}, A={r['arm_rmse_deg']:4.1f}) "
            f"vel={r['vel_xy_mae_mps']:.3f} slip={r['stance_slip_mps']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
