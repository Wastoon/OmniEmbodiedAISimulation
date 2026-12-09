"""Train Unitree Go2 locomotion policy with Genesis + rsl-rl 6.1 PPO and export ONNX."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

# Import rsl_rl BEFORE genesis to avoid setuptools/distutils import-order conflict.
import torch
from rsl_rl.runners import OnPolicyRunner

import genesis as gs
from go2_env import Go2Env, get_default_env_cfg


def get_train_cfg(exp_name: str, max_iterations: int, use_wandb: bool = True, wandb_project: str = "OmniEmbodiedAISimulation") -> dict:
    return {
        "seed": 1,
        "num_steps_per_env": 24,
        "max_iterations": max_iterations,
        "save_interval": max(50, max_iterations // 2),
        "experiment_name": exp_name,
        "run_name": "",
        "logger": "wandb" if use_wandb else "tensorboard",
        "wandb_project": wandb_project,
        "obs_groups": {
            "actor": ["policy"],
            "critic": ["policy"],
        },
        "actor": {
            "class_name": "rsl_rl.models.MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "obs_normalization": False,
            "distribution_cfg": {
                "class_name": "rsl_rl.modules.GaussianDistribution",
                "init_std": 1.0,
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


def evaluate_in_genesis(env: Go2Env, policy, steps: int = 250, cmd_vx: float = 0.8) -> dict:
    """Deterministic rollout inside Genesis to verify forward walking before Sim2Sim."""
    with torch.inference_mode():
        env.reset()
        env.commands[:, 0] = cmd_vx
        env.commands[:, 1] = 0.0
        env.commands[:, 2] = 0.0
        obs = env.get_observations()

        vx_samples = []
        z_samples = []
        survived = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

        for _ in range(steps):
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            # Re-pin target command for clean evaluation
            env.commands[:, 0] = cmd_vx
            env.commands[:, 1] = 0.0
            env.commands[:, 2] = 0.0
            survived &= dones == 0
            vx_samples.append(env.base_lin_vel[survived, 0].mean().item() if survived.any() else 0.0)
            z_samples.append(env.base_pos[survived, 2].mean().item() if survived.any() else 0.0)

    return {
        "eval_cmd_vx": cmd_vx,
        "eval_steps": steps,
        "eval_duration_s": steps * env.dt,
        "survival_rate": float(survived.float().mean().item()),
        "mean_vx_mps": float(sum(vx_samples[-100:]) / max(1, len(vx_samples[-100:]))),
        "mean_base_z_m": float(sum(z_samples[-100:]) / max(1, len(z_samples[-100:]))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_envs", type=int, default=4096)
    parser.add_argument("--max_iterations", type=int, default=200)
    parser.add_argument("--log_dir", type=str, default="logs/go2_walk_4096")
    parser.add_argument("--exp_name", type=str, default="go2-walking-v100")
    parser.add_argument("--wandb_project", type=str, default="OmniEmbodiedAISimulation")
    parser.add_argument("--wandb_mode", type=str, default="online", choices=["online", "offline", "disabled"])
    args = parser.parse_args()

    use_wandb = args.wandb_mode != "disabled"
    if use_wandb:
        os.environ["WANDB_MODE"] = args.wandb_mode

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    gs.init(backend=gs.cuda, logging_level="warning")
    env_cfg = get_default_env_cfg()
    train_cfg = get_train_cfg(args.exp_name, args.max_iterations, use_wandb=use_wandb, wandb_project=args.wandb_project)

    env = Go2Env(num_envs=args.num_envs, env_cfg=env_cfg, show_viewer=False, device="cuda")
    runner = OnPolicyRunner(env, train_cfg, log_dir=str(log_dir), device="cuda")

    t0 = time.time()
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
    train_wall_s = time.time() - t0

    # Export ONNX policy safely on CPU (Genesis sets global default device to cuda)
    onnx_path = log_dir / "go2_policy.onnx"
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

    # Deterministic Genesis evaluation
    policy = runner.get_inference_policy(device="cuda")
    eval_metrics = evaluate_in_genesis(env, policy, steps=250, cmd_vx=0.8)

    summary = {
        "exp_name": args.exp_name,
        "num_envs": args.num_envs,
        "max_iterations": args.max_iterations,
        "total_env_steps": args.num_envs * train_cfg["num_steps_per_env"] * args.max_iterations,
        "train_wall_s": round(train_wall_s, 2),
        "avg_fps": round(
            (args.num_envs * train_cfg["num_steps_per_env"] * args.max_iterations) / max(1e-6, train_wall_s), 1
        ),
        "onnx_path": str(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size,
        "genesis_eval": eval_metrics,
        "env_cfg": env_cfg,
    }
    (log_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if use_wandb:
        try:
            import wandb

            if wandb.run is not None:
                wandb.log({f"eval/{k}": v for k, v in eval_metrics.items()})
                wandb.summary.update({"avg_fps": summary["avg_fps"], "train_wall_s": summary["train_wall_s"]})
                wandb.finish()
        except Exception:
            pass
    print("=== TRAIN SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
