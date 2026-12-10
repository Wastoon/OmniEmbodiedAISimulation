"""Native MuJoCo Warp 4.1.0 GPU PPO Trainer for Unitree G1 23-DoF Whole-Body Loco-Manipulation.

Trains 2,048 parallel worlds directly inside mujoco_warp 4.1.0 (zero cross-engine gap),
logs PPO losses / rewards / dual-arm 3D tracking metrics via rsl_rl -> W&B (offline),
exports g1_23dof_locomanip_mjwarp.onnx, and runs:
  1) 1,024-world randomized multi-command evaluation (survival, vx MAE, dual-hand 3D error, sim-steps/s)
  2) Deterministic 14-second choreography verification (matched apples-to-apples against Mac MuJoCo 4.1.0!)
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

from g1_23dof_mjwarp_locomanip_env import (
    EE_TARGET_Y_HALF,
    G1LocoManipMuJoCoWarpEnv,
    get_default_mjwarp_locomanip_cfg,
)


def get_train_cfg(
    exp_name: str,
    max_iterations: int,
    use_wandb: bool = True,
    wandb_project: str = "OmniEmbodiedAISimulation",
) -> dict:
    return {
        "seed": 42,
        "num_steps_per_env": 24,
        "max_iterations": max_iterations,
        "save_interval": max(200, max_iterations // 2),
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


def choreography_command_at(t: float) -> tuple[float, float, float, float, float]:
    """Deterministic 4-phase 14-second loco-manipulation choreography (identical on V100 & Mac).

    Returns (cmd_vx, cmd_vy, cmd_wz, cmd_ee_x, cmd_ee_z) with smooth 0.4s ramps between phases.
    """
    phases = [
        # (t_start, vx, vy, wz, ee_x, ee_z)
        (0.0, 0.60, 0.0, 0.0, 0.25, -0.05),   # Phase 1: Walk + Low Carry
        (3.5, 0.65, 0.0, 0.0, 0.32, 0.18),    # Phase 2: Mid-Walk Lift -> High Chest Carry
        (7.5, 0.55, 0.0, 0.0, 0.39, 0.14),    # Phase 3: Walk + Extended Forward Delivery
        (11.0, 0.75, 0.0, 0.0, 0.29, 0.06),   # Phase 4: Brisk Cruise Carry
    ]
    ramp = 0.40
    idx = 0
    for i, p in enumerate(phases):
        if t >= p[0]:
            idx = i
    cur = phases[idx]
    if idx > 0 and (t - cur[0]) < ramp:
        prev = phases[idx - 1]
        alpha = (t - cur[0]) / ramp
        return tuple(prev[j] + alpha * (cur[j] - prev[j]) for j in range(1, 6))  # type: ignore[return-value]
    return cur[1], cur[2], cur[3], cur[4], cur[5]


def run_mjwarp_1024_eval(
    mjcf_path: str | Path,
    policy,
    num_worlds: int = 1024,
    eval_steps: int = 500,
    device: str = "cuda",
) -> tuple[dict, dict]:
    """Evaluate 1,024 parallel worlds across randomized commands + matched 14s choreography in mujoco_warp."""
    cfg = get_default_mjwarp_locomanip_cfg()
    cfg["add_obs_noise"] = False
    cfg["payload_dr_extra_n_per_hand"] = 0.0
    env = G1LocoManipMuJoCoWarpEnv(mjcf_path=mjcf_path, num_envs=num_worlds, cfg=cfg, device=device)

    # ---- Benchmark A: 1,024-world randomized (cmd_vx, cmd_vy, cmd_wz, cmd_ee_x, cmd_ee_z) with mid-episode switch ----
    torch.manual_seed(123)
    env.qpos_t[:, 0] = 0.0
    env.qpos_t[:, 1] = torch.linspace(-10.0, 10.0, num_worlds, device=env.device)
    env.qpos_t[:, 2] = float(env.cfg["base_init_height"])
    env.qpos_t[:, 3] = 1.0
    env.qpos_t[:, 4:7] = 0.0
    env.qpos_t[:, 7:30] = env.default_dof_pos.unsqueeze(0)
    env.qvel_t[:, :] = 0.0
    env.xfrc_t[:, :, :] = 0.0
    env.ctrl_t[:, :] = env.default_dof_pos.unsqueeze(0)
    env.actions = torch.zeros_like(env.actions)
    env.last_actions = torch.zeros_like(env.last_actions)
    env.episode_length_buf = torch.zeros_like(env.episode_length_buf)
    all_ids = torch.arange(num_worlds, device=env.device)
    env._resample_loco_commands(all_ids)
    env._resample_ee_commands(all_ids)
    mjw.kinematics(env.m_gpu, env.d_gpu)
    env._update_state_buffers()
    env._compute_observations()

    survived = torch.ones(num_worlds, dtype=torch.bool, device=env.device)
    vx_abs_err_sum = torch.zeros(num_worlds, device=env.device)
    wz_abs_err_sum = torch.zeros(num_worlds, device=env.device)
    ee_err_sum = torch.zeros(num_worlds, device=env.device)
    spacing_err_sum = torch.zeros(num_worlds, device=env.device)
    tilt_sum = torch.zeros(num_worlds, device=env.device)
    n_steady = 0

    t0 = time.time()
    with torch.inference_mode():
        for step_i in range(eval_steps):
            if step_i == eval_steps // 2:
                env._resample_ee_commands(all_ids)
            obs = env.get_observations()
            act = torch.clamp(policy(obs), -100.0, 100.0)
            target_pos = env.last_actions * env.action_scale + env.default_dof_pos
            env.last_actions.copy_(act)
            env.actions.copy_(act)
            env.ctrl_t.copy_(target_pos)
            for _ in range(env.substeps):
                mjw.step(env.m_gpu, env.d_gpu)
            env.episode_length_buf += 1
            env._update_state_buffers()
            env._compute_observations()

            survived &= (env.base_pos[:, 2] >= 0.45) & (env.projected_gravity[:, 2] <= -0.5)
            # Exclude 0.5s initial transient & 0.5s post-switch transient from steady-state tracking error
            in_steady = (step_i >= 25) and not (eval_steps // 2 <= step_i < eval_steps // 2 + 25)
            if in_steady:
                vx_abs_err_sum += torch.abs(env.base_lin_vel[:, 0] - env.commands[:, 0])
                wz_abs_err_sum += torch.abs(env.base_ang_vel[:, 2] - env.commands[:, 2])
                ee_err_sum += env.ee_err_norm
                spacing = env.left_palm_torso[:, 1] - env.right_palm_torso[:, 1]
                spacing_err_sum += torch.abs(spacing - 2.0 * EE_TARGET_Y_HALF)
                tilt_sum += env.parcel_tilt_deg
                n_steady += 1

    wp.synchronize()
    dt_rand = time.time() - t0
    surv_np = survived.cpu().numpy()
    vx_mae = float((vx_abs_err_sum[survived] / max(1, n_steady)).mean().item()) if survived.any() else 99.0
    wz_mae = float((wz_abs_err_sum[survived] / max(1, n_steady)).mean().item()) if survived.any() else 99.0
    ee_cm = float((ee_err_sum[survived] / max(1, n_steady)).mean().item() * 100.0) if survived.any() else 99.0
    spacing_cm = float((spacing_err_sum[survived] / max(1, n_steady)).mean().item() * 100.0) if survived.any() else 99.0
    tilt_deg = float((tilt_sum[survived] / max(1, n_steady)).mean().item()) if survived.any() else 99.0

    rand_stats = {
        "nworld": num_worlds,
        "eval_steps": eval_steps,
        "duration_s": round(eval_steps * 0.02, 1),
        "eval_wall_s": round(dt_rand, 2),
        "eval_sim_sps": round(num_worlds * eval_steps * env.substeps / dt_rand, 1),
        "survival_rate": round(float(np.mean(surv_np)), 4),
        "vx_mae_mps": round(vx_mae, 4),
        "wz_mae_rps": round(wz_mae, 4),
        "ee_3d_err_cm": round(ee_cm, 2),
        "parcel_spacing_err_cm": round(spacing_cm, 2),
        "parcel_tilt_deg": round(tilt_deg, 2),
    }

    # ---- Benchmark B: Matched 14s Choreography (Zero-Push) for exact V100 vs Mac Sim2Sim Delta ----
    choreo_steps = 700
    env.qpos_t[:, 0] = 0.0
    env.qpos_t[:, 1] = 0.0
    env.qpos_t[:, 2] = float(env.cfg["base_init_height"])
    env.qpos_t[:, 3] = 1.0
    env.qpos_t[:, 4:7] = 0.0
    env.qpos_t[:, 7:30] = env.default_dof_pos.unsqueeze(0)
    env.qvel_t[:, :] = 0.0
    env.xfrc_t[:, :, :] = 0.0
    env.ctrl_t[:, :] = env.default_dof_pos.unsqueeze(0)
    env.actions = torch.zeros_like(env.actions)
    env.last_actions = torch.zeros_like(env.last_actions)
    env.episode_length_buf = torch.zeros_like(env.episode_length_buf)
    c0 = choreography_command_at(0.0)
    for k in range(5):
        env.commands[:, k] = c0[k]
    mjw.kinematics(env.m_gpu, env.d_gpu)
    env._update_state_buffers()
    env._compute_observations()

    w0_surv = True
    vx_errs, ee_errs, tilts, pelvis_zs = [], [], [], []
    with torch.inference_mode():
        for step_i in range(choreo_steps):
            t = step_i * 0.02
            c = choreography_command_at(t)
            for k in range(5):
                env.commands[:, k] = c[k]
            env._update_state_buffers()
            env._compute_observations()

            obs = env.get_observations()
            act = torch.clamp(policy(obs), -100.0, 100.0)
            target_pos = env.last_actions * env.action_scale + env.default_dof_pos
            env.last_actions.copy_(act)
            env.actions.copy_(act)
            env.ctrl_t.copy_(target_pos)
            for _ in range(env.substeps):
                mjw.step(env.m_gpu, env.d_gpu)
            env.episode_length_buf += 1
            env._update_state_buffers()

            ok = bool((env.base_pos[0, 2].item() >= 0.45) and (env.projected_gravity[0, 2].item() <= -0.5))
            w0_surv = w0_surv and ok
            if step_i >= 25:
                vx_errs.append(abs(float(env.base_lin_vel[0, 0].item()) - c[0]))
                ee_errs.append(float(env.ee_err_norm[0].item()) * 100.0)
                tilts.append(float(env.parcel_tilt_deg[0].item()))
                pelvis_zs.append(float(env.base_pos[0, 2].item()))

    choreo_stats = {
        "duration_s": 14.0,
        "survived": w0_surv,
        "final_x_m": round(float(env.base_pos[0, 0].item()), 3),
        "vx_mae_mps": round(float(np.mean(vx_errs)), 4),
        "ee_3d_err_cm": round(float(np.mean(ee_errs)), 2),
        "parcel_tilt_deg": round(float(np.mean(tilts)), 2),
        "mean_pelvis_z_m": round(float(np.mean(pelvis_zs)), 4),
    }
    return rand_stats, choreo_stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mjcf", type=str, required=True)
    parser.add_argument("--num_envs", type=int, default=2048)
    parser.add_argument("--max_iterations", type=int, default=500)
    parser.add_argument("--out_dir", type=str, default="logs/mjwarp_locomanip")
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

    cfg = get_default_mjwarp_locomanip_cfg()
    env = G1LocoManipMuJoCoWarpEnv(mjcf_path=args.mjcf, num_envs=args.num_envs, cfg=cfg, device="cuda")

    train_cfg = get_train_cfg(
        "week5-g1-23dof-mjwarp-locomanip",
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
    onnx_path = out_dir / "g1_23dof_locomanip_mjwarp.onnx"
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

    # Free training env GPU memory before launching clean 1,024-world evaluation
    policy = runner.get_inference_policy(device="cuda")
    env.actions = torch.zeros_like(env.actions)
    env.last_actions = torch.zeros_like(env.last_actions)
    del env
    torch.cuda.empty_cache()

    eval_1024, eval_choreo = run_mjwarp_1024_eval(
        mjcf_path=args.mjcf, policy=policy, num_worlds=1024, eval_steps=500, device="cuda"
    )
    summary = {
        "engine": "mujoco-warp-4.1.0 native GPU PPO (V100 sm_70)",
        "num_envs": args.num_envs,
        "max_iterations": args.max_iterations,
        "total_ctrl_steps": total_ctrl_steps,
        "total_sim_steps": total_sim_steps,
        "train_wall_s": round(train_wall_s, 1),
        "avg_train_ctrl_sps": round(total_ctrl_steps / train_wall_s, 1),
        "avg_train_sim_sps": round(total_sim_steps / train_wall_s, 1),
        "eval_1024_mjwarp": eval_1024,
        "eval_choreo_nopush_mjwarp": eval_choreo,
        "onnx_path": str(onnx_path),
    }
    (out_dir / "v100_locomanip_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    try:
        import wandb

        if wandb.run is not None:
            wandb.log(
                {
                    "eval_mjwarp_1024/survival_rate": eval_1024["survival_rate"],
                    "eval_mjwarp_1024/vx_mae_mps": eval_1024["vx_mae_mps"],
                    "eval_mjwarp_1024/ee_3d_err_cm": eval_1024["ee_3d_err_cm"],
                    "eval_mjwarp_1024/parcel_spacing_err_cm": eval_1024["parcel_spacing_err_cm"],
                    "eval_mjwarp_1024/parcel_tilt_deg": eval_1024["parcel_tilt_deg"],
                    "eval_mjwarp_1024/eval_sim_sps": eval_1024["eval_sim_sps"],
                    "perf/avg_train_sim_sps": summary["avg_train_sim_sps"],
                    "perf/avg_train_ctrl_sps": summary["avg_train_ctrl_sps"],
                }
            )
            wandb.finish()
    except Exception:
        pass

    print("=== MUJOCO WARP 4.1 NATIVE LOCO-MANIPULATION PPO SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
