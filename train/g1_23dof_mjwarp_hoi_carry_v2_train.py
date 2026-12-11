#!/usr/bin/env python3
"""V100 MuJoCo Warp 4.1.0 Trainer for Week 8 v2 Upright Bidirectional 0.65 kg Carry Policy.

Specializes the proven Week 6 v2 architecture (AI4AnimationPy gait bank v2 Reference Feedforward +
Residual, rsl_rl Z2 L/R Mirror Symmetry, Online GPU AMP, Anti-Drag Foot Kinematics Trio) to:
  - Exact 0.65 kg physical box payload (`0.325 kg/hand` ± 1.5 N DR -> 0.35–0.95 kg)
  - Native crisp bidirectional turning (`ang_vel_z in [-0.85, +0.85]` rad/s, `tracking_ang_vel=5.5`)
  - Bolt-upright carrying posture (`orientation=-6.5`, eliminating Week 8 v1's 10.15 deg torso lean)
  - Smooth carrying speed range (`lin_vel_x in [0.22, 0.72]` m/s) + ±35 N push robustness.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from g1_23dof_mjwarp_humanlike_v2_env import (
    G1HumanLikeV2LocoManipEnv,
    g1_locomanip_symmetry_fn,
    get_default_humanlike_v2_cfg,
)
from g1_23dof_mjwarp_locomanip_train import get_train_cfg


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
    dummy = torch.zeros(1, 88, dtype=torch.float32)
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
    parser.add_argument("--max_iters", type=int, default=750)
    parser.add_argument("--run_name", default="g1_hoi_carry_v2_upright_turn")
    parser.add_argument("--log_dir", default="runs/g1_hoi_carry_v2_upright_turn")
    parser.add_argument("--out_onnx", default="checkpoints/g1_23dof_hoi_carry_v2_mjwarp.onnx")
    args = parser.parse_args()

    os.environ.setdefault("WANDB_MODE", "offline")
    cfg = get_default_humanlike_v2_cfg(args.gait_bank)
    cfg["payload_mass_per_hand"] = 0.325      # exact 0.65 kg physical box total!
    cfg["payload_dr_extra_n_per_hand"] = 1.5  # 0.35–0.95 kg DR!
    cfg["command_ranges"]["lin_vel_x"] = [0.22, 0.72]
    cfg["command_ranges"]["lin_vel_y"] = [-0.15, 0.15]
    cfg["command_ranges"]["ang_vel_z"] = [-0.85, 0.85]
    cfg["reward_scales"]["tracking_ang_vel"] = 5.5
    cfg["reward_scales"]["orientation"] = -6.5
    cfg["reward_scales"]["arm_vel"] = -4.0e-3

    t0 = time.time()
    env = G1HumanLikeV2LocoManipEnv(
        mjcf_path=args.mjcf,
        gait_bank_path=args.gait_bank,
        num_envs=args.num_envs,
        cfg=cfg,
        device="cuda",
    )
    train_cfg = get_train_cfg(
        exp_name="omni-embodied-g1-hoi",
        max_iterations=args.max_iters,
        use_wandb=True,
        wandb_project="omni-embodied-g1-hoi",
    )
    train_cfg["run_name"] = args.run_name
    train_cfg["save_interval"] = 250
    train_cfg["algorithm"]["symmetry_cfg"] = {
        "use_data_augmentation": True,
        "use_mirror_loss": True,
        "mirror_loss_coeff": 0.5,
        "data_augmentation_func": g1_locomanip_symmetry_fn,
    }

    runner = OnPolicyRunner(env, train_cfg, log_dir=args.log_dir, device="cuda")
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
