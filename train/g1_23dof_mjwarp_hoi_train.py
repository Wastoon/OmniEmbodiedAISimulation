#!/usr/bin/env python3
"""V100 Native MuJoCo Warp 4.1.0 PPO Trainer for Week 8:
Real Physical Box + Dual Tables Autonomous Pick-Carry-Place HOI on Unitree G1 23-DoF.

Fuses Adobe Research HUMOTO 4D Mocap HOI priors + Week 7 v2 smooth symmetric walking prior
with rsl_rl 5.0 GPU PPO + Mirror Symmetry + W&B telemetry + End-to-End S0->S3 evaluation + ONNX export.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))

from g1_23dof_mjwarp_hoi_env import (
    G1MjWarpHOIPickCarryPlaceEnv,
    g1_hoi_symmetry_fn,
)


def export_policy_to_onnx(runner, onnx_path: Path, obs_dim: int = 116) -> None:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.device("cpu"):
        onnx_model = copy.deepcopy(runner.alg.get_policy().as_onnx()).to("cpu").eval()
        dummy = torch.zeros((1, obs_dim), dtype=torch.float32, device="cpu")
        torch.onnx.export(
            onnx_model,
            (dummy,),
            str(onnx_path),
            export_params=True,
            opset_version=17,
            input_names=["obs"],
            output_names=["actions"],
        )
    print(f"[ONNX] Exported HOI Pick-Carry-Place Policy -> {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KB)", flush=True)


@torch.no_grad()
def evaluate_end_to_end_v100(
    actor_fn,
    mjcf_path: Path,
    motion_lib_path: Path,
    humoto_prior_path: Path,
    num_envs: int = 128,
    max_steps: int = 900,
) -> dict:
    """Strict End-to-End evaluation: ALL envs start at Stage 0 (1.25 m from Table A) -> full Pick-Carry-Place!"""
    env = G1MjWarpHOIPickCarryPlaceEnv(
        num_envs=num_envs,
        mjcf_path=mjcf_path,
        motion_lib_path=motion_lib_path,
        humoto_prior_path=humoto_prior_path,
        device="cuda:0",
        max_episode_s=max_steps * 0.02 + 1.0,
        eval_mode=True,
    )
    obs_td, _ = env.reset()
    reached_s1 = torch.zeros(num_envs, device="cuda:0", dtype=torch.bool)
    reached_s2 = torch.zeros(num_envs, device="cuda:0", dtype=torch.bool)
    reached_s3 = torch.zeros(num_envs, device="cuda:0", dtype=torch.bool)
    succeeded = torch.zeros(num_envs, device="cuda:0", dtype=torch.bool)
    failed = torch.zeros(num_envs, device="cuda:0", dtype=torch.bool)
    done_ever = torch.zeros(num_envs, device="cuda:0", dtype=torch.bool)
    max_box_z = torch.zeros(num_envs, device="cuda:0")
    min_goal_err = torch.full((num_envs,), 9.9, device="cuda:0")
    completion_step = torch.full((num_envs,), max_steps, device="cuda:0", dtype=torch.long)

    for step_i in range(max_steps):
        act = actor_fn(obs_td)
        # Snapshot pre-step stage & place_hold to detect exact completion/failure on reset
        prev_stage = env.stage.clone()
        prev_place_hold = env.place_hold_steps.clone()
        obs_td, rew, dones, _ = env.step(act)
        active = ~done_ever

        newly_done = active & (dones > 0.5)
        # Success gives +180 bonus so rew > 100 on completion step!
        just_succ = newly_done & (rew > 100.0) & (prev_stage == 3) & (prev_place_hold >= 14)
        just_fail = newly_done & (~just_succ)

        succeeded |= just_succ
        failed |= just_fail
        completion_step = torch.where(just_succ, torch.full_like(completion_step, step_i), completion_step)
        reached_s1 |= active & ((env.stage >= 1) | just_succ)
        reached_s2 |= active & ((env.stage >= 2) | just_succ)
        reached_s3 |= active & ((env.stage >= 3) | just_succ)
        max_box_z = torch.where(active & (~newly_done), torch.maximum(max_box_z, env.qpos_t[:, 32]), max_box_z)
        g_err = torch.norm(env.qpos_t[:, 30:32] - env.goal_b_pos[:, :2], dim=-1)
        min_goal_err = torch.where(active & (~newly_done), torch.minimum(min_goal_err, g_err), min_goal_err)
        done_ever |= newly_done

    succ_times = completion_step[succeeded].float() * 0.02
    return {
        "eval_envs_start_stage0": int(num_envs),
        "s0_approach_rate": round(float(reached_s1.float().mean().item()), 4),
        "s1_pick_lift_rate": round(float(reached_s2.float().mean().item()), 4),
        "s2_carry_arrive_rate": round(float(reached_s3.float().mean().item()), 4),
        "s3_full_pick_carry_place_success_rate": round(float(succeeded.float().mean().item()), 4),
        "mean_max_box_lift_z_m": round(float(max_box_z.mean().item()), 3),
        "mean_min_goal_xy_err_m": round(float(min_goal_err.mean().item()), 3),
        "mean_completion_time_s": round(float(succ_times.mean().item()), 2) if len(succ_times) > 0 else -1.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mjcf", required=True)
    parser.add_argument("--motion_lib", required=True)
    parser.add_argument("--humoto_priors", required=True)
    parser.add_argument("--num_envs", type=int, default=2048)
    parser.add_argument("--max_iterations", type=int, default=900)
    parser.add_argument("--task_mode", choices=["all", "pick_place", "loco_carry"], default="all")
    parser.add_argument("--run_name", default="w8_humoto_physical_pcp")
    parser.add_argument("--log_dir", default="/tmp/ephemeral-ctx/w8-hoi-20261210/runs/g1_hoi_pcp")
    parser.add_argument("--onnx_out", required=True)
    parser.add_argument("--eval_json", required=True)
    parser.add_argument("--wandb_project", default="omni-embodied-g1-hoi")
    parser.add_argument("--wandb_mode", default="offline")
    parser.add_argument("--warmstart_actor", default=None, help="Optional checkpoint to warm-start actor weights only (fresh critic/opt)")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()

    os.environ["WANDB_MODE"] = args.wandb_mode

    t0 = time.perf_counter()
    env = G1MjWarpHOIPickCarryPlaceEnv(
        num_envs=args.num_envs,
        mjcf_path=args.mjcf,
        motion_lib_path=args.motion_lib,
        humoto_prior_path=args.humoto_priors,
        device="cuda:0",
        task_mode=args.task_mode,
    )
    print(f"[Env Ready] {args.num_envs} worlds in {time.perf_counter() - t0:.2f}s (obs={env.num_obs}, priv={env.num_privileged_obs})", flush=True)

    if args.smoke_test:
        # Measure raw mujoco_warp throughput with physical box + 2 tables + rubber palms
        act = torch.zeros((args.num_envs, 23), device="cuda:0")
        for _ in range(5):
            env.step(act)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        n_steps = 50
        for _ in range(n_steps):
            env.step(act)
        torch.cuda.synchronize()
        el = time.perf_counter() - ts
        ctrl_sps = args.num_envs * n_steps / el
        sim_sps = ctrl_sps * env.decimation
        print(f"[Smoke Benchmark] {args.num_envs} worlds: {ctrl_sps:,.0f} ctrl-sps | {sim_sps:,.0f} sim-sps", flush=True)
        return

    from rsl_rl.runners import OnPolicyRunner

    train_cfg = {
        "seed": 42,
        "num_steps_per_env": 24,
        "max_iterations": args.max_iterations,
        "save_interval": 150,
        "experiment_name": f"g1_23dof_hoi_{args.task_mode}",
        "run_name": args.run_name,
        "logger": "wandb" if args.wandb_mode != "disabled" else "tensorboard",
        "wandb_project": args.wandb_project,
        "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "obs_normalization": False,
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": 0.45,
                "std_type": "scalar",
            },
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "obs_normalization": False,
        },
        "algorithm": {
            "class_name": "PPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": 0.0005,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 5.0e-4,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": 0.02,
            "max_grad_norm": 1.0,
            "symmetry_cfg": {
                "use_data_augmentation": True,
                "use_mirror_loss": True,
                "mirror_loss_coeff": 0.4,
                "data_augmentation_func": g1_hoi_symmetry_fn,
            },
        },
    }

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    runner = OnPolicyRunner(env, train_cfg, log_dir=str(log_dir), device="cuda:0")
    if args.warmstart_actor and Path(args.warmstart_actor).exists():
        ck = torch.load(args.warmstart_actor, map_location="cuda:0")
        runner.alg.get_policy().load_state_dict(ck["actor_state_dict"], strict=False)
        print(f"[Warmstart] Loaded actor weights from {args.warmstart_actor} (fresh critic & optimizer)", flush=True)

    t_start = time.perf_counter()
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
    train_s = time.perf_counter() - t_start
    total_sim_steps = args.num_envs * 24 * args.max_iterations * env.decimation
    print(f"[Train DONE] {args.max_iterations} iters in {train_s/60:.2f} min ({total_sim_steps/train_s:,.0f} sim-sps)", flush=True)

    # Export ONNX
    export_policy_to_onnx(runner, Path(args.onnx_out), env.num_obs)

    if args.task_mode == "all":
        eval_policy = runner.get_inference_policy(device="cuda:0")
        eval_stats = evaluate_end_to_end_v100(
            eval_policy,
            Path(args.mjcf),
            Path(args.motion_lib),
            Path(args.humoto_priors),
            num_envs=128,
            max_steps=900,
        )
    else:
        eval_stats = {"task_mode": args.task_mode}
    eval_stats["train_minutes"] = round(train_s / 60.0, 2)
    eval_stats["train_sim_sps"] = round(total_sim_steps / train_s, 0)
    eval_stats["max_iterations"] = args.max_iterations
    eval_stats["num_envs"] = args.num_envs
    Path(args.eval_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.eval_json).write_text(json.dumps(eval_stats, indent=2))
    print(f"[V100 Train Summary] {json.dumps(eval_stats, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
