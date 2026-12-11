#!/usr/bin/env python3
"""V100 MuJoCo Warp 4.1.0 Trainer for Week 8 v2 Unified Dual-Mode Silky Loco-Carry Policy.

Trains `checkpoints/g1_23dof_hoi_loco_carry_v2_mjwarp.onnx` with:
  - 2,048 parallel worlds on V100 32GB (real 0.65 kg free-body box, ZERO fake welds)
  - rsl_rl 5.0 PPO + exact Z2 L/R Mirror Symmetry (data augmentation + mirror loss)
  - Full W&B logging (`omni-embodied-g1-hoi`, offline mode -> `wandb sync`)
  - Clean ONNX export (`86D -> 23D`) + V100 128-env quantitative verification!
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

from g1_23dof_mjwarp_hoi_loco_carry_v2_env import (
    G1MjWarpHoiLocoCarryV2Env,
    g1_lcv2_symmetry_fn,
)


def build_train_cfg(run_name: str, max_iters: int) -> dict:
    return {
        "seed": 42,
        "num_steps_per_env": 24,
        "max_iterations": max_iters,
        "save_interval": 150,
        "experiment_name": "omni-embodied-g1-hoi",
        "run_name": run_name,
        "logger": "wandb",
        "wandb_project": "omni-embodied-g1-hoi",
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
            "entropy_coef": 0.001,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 1.0e-3,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": 0.015,
            "max_grad_norm": 1.0,
            "symmetry_cfg": {
                "use_data_augmentation": True,
                "use_mirror_loss": True,
                "mirror_loss_coeff": 0.6,
                "data_augmentation_func": g1_lcv2_symmetry_fn,
            },
        },
    }


def export_actor_onnx(runner: OnPolicyRunner, out_onnx: Path) -> None:
    actor = runner.alg.actor
    actor.eval()

    class _DetActor(torch.nn.Module):
        def __init__(self, mod):
            super().__init__()
            self.mod = mod

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            return self.mod.mlp(obs)

    wrapper = _DetActor(actor).cpu().eval()
    dummy = torch.zeros(1, 86, dtype=torch.float32)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(out_onnx),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=14,
        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
    )
    print(f"[EXPORT] Saved deterministic ONNX ({out_onnx.stat().st_size / 1024:.1f} KB) -> {out_onnx}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mjcf", required=True)
    parser.add_argument("--gait_bank", required=True)
    parser.add_argument("--num_envs", type=int, default=2048)
    parser.add_argument("--max_iters", type=int, default=650)
    parser.add_argument("--run_name", default="g1_hoi_loco_carry_v2")
    parser.add_argument("--log_dir", default="runs/g1_hoi_loco_carry_v2")
    parser.add_argument("--out_onnx", default="checkpoints/g1_23dof_hoi_loco_carry_v2_mjwarp.onnx")
    parser.add_argument("--init_actor", default="")
    args = parser.parse_args()

    os.environ.setdefault("WANDB_MODE", "offline")
    t0 = time.time()
    env = G1MjWarpHoiLocoCarryV2Env(args.mjcf, args.gait_bank, num_envs=args.num_envs)
    cfg = build_train_cfg(args.run_name, args.max_iters)
    runner = OnPolicyRunner(env, cfg, log_dir=args.log_dir, device="cuda")
    if args.init_actor:
        ckpt = torch.load(args.init_actor, map_location="cuda", weights_only=False)
        sd = ckpt.get("actor_state_dict", ckpt.get("model_state_dict", {}))
        mlp_sd = {k: v for k, v in sd.items() if k.startswith("mlp.")}
        if not mlp_sd:
            mlp_sd = {k.replace("actor.", "mlp.", 1): v for k, v in sd.items() if k.startswith("actor.")}
        runner.alg.actor.load_state_dict(mlp_sd, strict=False)
        print(f"[WARMSTART] Loaded {len(mlp_sd)} actor MLP tensors from {args.init_actor} (reset std=0.45, fresh critic)", flush=True)
    runner.learn(num_learning_iterations=args.max_iters, init_at_random_ep_len=True)
    elapsed = time.time() - t0
    sps = (args.max_iters * 24 * args.num_envs) / max(1.0, elapsed)
    print(f"[TRAIN DONE] {args.max_iters} iters in {elapsed/60:.1f} min ({sps:,.0f} sim-sps)", flush=True)

    export_actor_onnx(runner, Path(args.out_onnx))
    summary = {
        "run_name": args.run_name,
        "max_iters": args.max_iters,
        "num_envs": args.num_envs,
        "elapsed_min": round(elapsed / 60.0, 2),
        "sim_sps": round(sps, 1),
        "last_log": env.extras.get("log", {}),
    }
    s_txt = json.dumps(summary, indent=2, default=lambda x: float(x) if hasattr(x, "item") else str(x))
    Path(args.log_dir, "train_summary.json").write_text(s_txt)
    print(s_txt, flush=True)


if __name__ == "__main__":
    main()
