"""Direction B: Native MuJoCo Warp 4.1.0 GPU PPO Trainer for Unitree G1 23-DoF on 6-Step Staircase.

Trains 2,048 parallel worlds directly inside mujoco_warp 4.1.0 (zero Genesis, zero cross-engine gap),
logs full PPO losses / rewards / stair climbing observables natively via rsl_rl -> W&B, exports ONNX policy,
and runs a 2,048-world full-staircase (6-up -> plateau -> 6-down) closed-loop verification benchmark.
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

from g1_23dof_mjwarp_stairs_env import (
    G1StairsMuJoCoWarpEnv,
    STAIR_DESC_END_X,
    STAIR_PEAK_H,
    get_default_mjwarp_stairs_cfg,
)


def get_train_cfg(exp_name: str, max_iterations: int, use_wandb: bool = True, wandb_project: str = "OmniEmbodiedAISimulation") -> dict:
    return {
        "seed": 42,
        "num_steps_per_env": 24,
        "max_iterations": max_iterations,
        "save_interval": max(200, max_iterations // 3),
        "experiment_name": exp_name,
        "run_name": "",
        "logger": "wandb" if use_wandb else "tensorboard",
        "wandb_project": wandb_project,
        "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
        "actor": {
            "class_name": "rsl_rl.models.MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "obs_normalization": False,
            "distribution_cfg": {
                "class_name": "rsl_rl.modules.GaussianDistribution",
                "init_std": 0.8,
            },
        },
        "critic": {
            "class_name": "rsl_rl.models.MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "obs_normalization": False,
            "distribution_cfg": None,
        },
        "algorithm": {
            "class_name": "rsl_rl.algorithms.PPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": 0.01,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 1.0e-3,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
            "use_mixed_precision": False,
        },
    }


def run_mjwarp_staircase_eval(
    env: G1StairsMuJoCoWarpEnv, policy, eval_steps: int = 700, cmd_vx: float = 0.70
) -> dict:
    """Closed-loop full-course evaluation starting at x=0.0m across all N worlds."""
    device = env.device
    nw = env.num_envs

    env.cfg["add_obs_noise"] = False
    env.qpos_t[:, 0] = 0.0
    env.qpos_t[:, 1] = torch.linspace(-10.0, 10.0, nw, device=device)
    env.qpos_t[:, 2] = float(env.cfg["base_init_height"])
    env.qpos_t[:, 3] = 1.0
    env.qpos_t[:, 4:7] = 0.0
    env.qpos_t[:, 7:30] = env.default_dof_pos.unsqueeze(0) + torch.empty((nw, 23), device=device).uniform_(-0.02, 0.02)
    env.qvel_t[:, :] = 0.0
    env.ctrl_t[:, :] = env.qpos_t[:, 7:30]
    env.actions = torch.zeros_like(env.actions)
    env.last_actions = torch.zeros_like(env.last_actions)
    env.episode_length_buf = torch.zeros_like(env.episode_length_buf)
    env.commands[:, 0] = cmd_vx
    env.commands[:, 1] = 0.0
    env.commands[:, 2] = 0.0
    mjw.kinematics(env.m_gpu, env.d_gpu)
    env._update_state_buffers()
    env._compute_observations()

    survived = torch.ones(nw, dtype=torch.bool, device=device)
    peak_h = torch.zeros(nw, device=device)
    max_x = torch.zeros(nw, device=device)
    vx_sum = torch.zeros(nw, device=device)
    n_steady = 0

    t0 = time.time()
    with torch.inference_mode():
        for step_i in range(eval_steps):
            obs = env.get_observations()
            act = torch.clamp(policy(obs), -100.0, 100.0)
            target_pos = env.last_actions * float(env.cfg["action_scale"]) + env.default_dof_pos
            env.last_actions.copy_(act)
            env.actions.copy_(act)
            env.ctrl_t.copy_(target_pos)
            for _ in range(env.substeps):
                mjw.step(env.m_gpu, env.d_gpu)
            env.episode_length_buf += 1
            env._update_state_buffers()
            env._compute_observations()

            rel_z = env.base_pos[:, 2] - env.base_terrain_h
            survived &= (rel_z >= 0.42) & (env.projected_gravity[:, 2] <= -0.5)
            peak_h = torch.where(survived, torch.maximum(peak_h, env.base_terrain_h), peak_h)
            max_x = torch.where(survived, torch.maximum(max_x, env.base_pos[:, 0]), max_x)
            if step_i >= 50:
                vx_sum += env.base_lin_vel[:, 0]
                n_steady += 1

    wp.synchronize()
    dt = time.time() - t0
    surv_np = survived.cpu().numpy()
    peak_np = peak_h.cpu().numpy()
    maxx_np = max_x.cpu().numpy()
    vx_np = (vx_sum / max(1, n_steady)).cpu().numpy()

    summit_rate = float(np.mean(peak_np >= STAIR_PEAK_H - 1e-3))
    full_traverse_rate = float(np.mean(surv_np & (maxx_np >= STAIR_DESC_END_X)))
    mean_vx = float(np.mean(vx_np[surv_np])) if surv_np.any() else 0.0
    vx_mae = float(np.mean(np.abs(vx_np[surv_np] - cmd_vx))) if surv_np.any() else 99.0

    return {
        "nworld": nw,
        "eval_steps": eval_steps,
        "duration_s": round(eval_steps * 0.02, 1),
        "cmd_vx": cmd_vx,
        "eval_wall_s": round(dt, 2),
        "eval_sim_sps": round(nw * eval_steps * env.substeps / dt, 1),
        "survival_rate": round(float(np.mean(surv_np)), 4),
        "summit_reached_rate": round(summit_rate, 4),
        "full_traverse_rate": round(full_traverse_rate, 4),
        "mean_peak_stair_h_m": round(float(np.mean(peak_np)), 4),
        "mean_max_x_m": round(float(np.mean(maxx_np)), 3),
        "mean_steady_vx_mps": round(mean_vx, 4),
        "vx_mae_mps": round(vx_mae, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mjcf", type=str, required=True)
    parser.add_argument("--num_envs", type=int, default=2048)
    parser.add_argument("--max_iterations", type=int, default=650)
    parser.add_argument("--out_dir", type=str, default="logs/dirB_mjwarp_stairs")
    parser.add_argument("--wandb_project", type=str, default="OmniEmbodiedAISimulation")
    parser.add_argument("--wandb_mode", type=str, default="offline", choices=["online", "offline", "disabled"])
    args = parser.parse_args()

    use_wandb = args.wandb_mode != "disabled"
    if use_wandb:
        os.environ["WANDB_MODE"] = args.wandb_mode

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)

    cfg = get_default_mjwarp_stairs_cfg()
    env = G1StairsMuJoCoWarpEnv(mjcf_path=args.mjcf, num_envs=args.num_envs, cfg=cfg, device="cuda")

    train_cfg = get_train_cfg(
        "week4-dirB-g1-23dof-mjwarp-stairs",
        args.max_iterations,
        use_wandb=use_wandb,
        wandb_project=args.wandb_project,
    )
    runner = OnPolicyRunner(env, train_cfg, log_dir=str(out_dir / "rsl_logs"), device="cuda")

    t0 = time.time()
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
    train_wall_s = time.time() - t0

    total_ctrl_steps = args.num_envs * 24 * args.max_iterations
    total_sim_steps = total_ctrl_steps * 4
    onnx_path = out_dir / "g1_23dof_stairs_mjwarp.onnx"
    with torch.device("cpu"):
        onnx_model = copy.deepcopy(runner.alg.get_policy().as_onnx()).to("cpu").eval()
        dummy_obs = torch.zeros((1, env.num_obs), dtype=torch.float32, device="cpu")
        torch.onnx.export(
            onnx_model,
            (dummy_obs,),
            str(onnx_path),
            export_params=True,
            opset_version=17,
            input_names=["obs"],
            output_names=["actions"],
        )
    print(f"[ONNX] Exported {onnx_path} ({onnx_path.stat().st_size:,} bytes)", flush=True)

    policy = runner.get_inference_policy(device="cuda")
    eval_stats = run_mjwarp_staircase_eval(env, policy, eval_steps=700, cmd_vx=0.70)
    summary = {
        "engine": "mujoco-warp-4.1.0 native GPU PPO (V100 sm_70)",
        "num_envs": args.num_envs,
        "max_iterations": args.max_iterations,
        "total_ctrl_steps": total_ctrl_steps,
        "total_sim_steps": total_sim_steps,
        "train_wall_s": round(train_wall_s, 1),
        "avg_train_ctrl_sps": round(total_ctrl_steps / train_wall_s, 1),
        "avg_train_sim_sps": round(total_sim_steps / train_wall_s, 1),
        "staircase_eval_mjwarp": eval_stats,
        "onnx_path": str(onnx_path),
    }
    (out_dir / "mjwarp_stairs_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    try:
        import wandb
        if wandb.run is not None:
            wandb.log(
                {
                    "eval_mjwarp/survival_rate": eval_stats["survival_rate"],
                    "eval_mjwarp/summit_reached_rate": eval_stats["summit_reached_rate"],
                    "eval_mjwarp/full_traverse_rate": eval_stats["full_traverse_rate"],
                    "eval_mjwarp/mean_peak_stair_h_m": eval_stats["mean_peak_stair_h_m"],
                    "eval_mjwarp/vx_mae_mps": eval_stats["vx_mae_mps"],
                    "perf/avg_train_sim_sps": summary["avg_train_sim_sps"],
                    "perf/avg_train_ctrl_sps": summary["avg_train_ctrl_sps"],
                }
            )
            wandb.finish()
    except Exception:
        pass

    print("=== DIRECTION B MUJOCO WARP NATIVE PPO SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
