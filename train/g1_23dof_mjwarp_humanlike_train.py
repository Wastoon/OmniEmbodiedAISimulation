"""Native MuJoCo Warp 4.1.0 GPU PPO + AI4AnimationPy + AMP Trainer for Human-Like
Unitree G1 23-DoF Whole-Body Loco-Manipulation.

Trains 2,048 parallel worlds directly inside mujoco_warp 4.1.0 with:
  - AI4AnimationPy velocity-indexed human motion prior (DeepMimic + 50% RSI)
  - Online GPU AMP style discriminator (LSGAN + R1 GP)
  - EMA low-pass action filter (alpha=0.65) + 2nd-order action-jerk suppression
Logs all PPO, AMP, human gait fidelity, smoothness, and dual-arm metrics via rsl_rl -> W&B,
exports g1_23dof_humanlike_locomanip_mjwarp.onnx, and runs 1,024-world + 14s choreography eval.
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

from g1_23dof_mjwarp_humanlike_env import (
    ACTION_EMA_ALPHA,
    G1HumanLikeLocoManipEnv,
    get_default_humanlike_locomanip_cfg,
)
from g1_23dof_mjwarp_locomanip_env import EE_TARGET_Y_HALF
from g1_23dof_mjwarp_locomanip_train import choreography_command_at, get_train_cfg


def run_humanlike_1024_eval(
    mjcf_path: str | Path,
    gait_bank_path: str | Path,
    policy,
    num_worlds: int = 1024,
    eval_steps: int = 500,
    device: str = "cuda",
) -> tuple[dict, dict]:
    """Evaluate 1,024 randomized worlds + matched 14s choreography with jerk & human-gait fidelity metrics."""
    cfg = get_default_humanlike_locomanip_cfg(gait_bank_path)
    cfg["add_obs_noise"] = False
    cfg["payload_dr_extra_n_per_hand"] = 0.0
    cfg["enable_amp_training"] = False
    cfg["rsi_prob"] = 0.0
    env = G1HumanLikeLocoManipEnv(
        mjcf_path=mjcf_path, gait_bank_path=gait_bank_path, num_envs=num_worlds, cfg=cfg, device=device
    )

    def _reset_clean(spread_y: bool):
        env.qpos_t[:, 0] = 0.0
        env.qpos_t[:, 1] = torch.linspace(-10.0, 10.0, num_worlds, device=env.device) if spread_y else 0.0
        env.qpos_t[:, 2] = float(env.cfg["base_init_height"])
        env.qpos_t[:, 3] = 1.0
        env.qpos_t[:, 4:7] = 0.0
        env.qpos_t[:, 7:30] = env.default_dof_pos.unsqueeze(0)
        env.qvel_t[:, :] = 0.0
        env.xfrc_t[:, :, :] = 0.0
        env.ctrl_t[:, :] = env.default_dof_pos.unsqueeze(0)
        env.actions.zero_()
        env.filtered_actions.zero_()
        env.last_filtered_actions.zero_()
        env.last_actions.zero_()
        env.last_last_actions.zero_()
        env.phase.zero_()
        env.episode_length_buf.zero_()

    # ---- Benchmark A: 1,024-world randomized 5D commands ----
    torch.manual_seed(123)
    _reset_clean(spread_y=True)
    all_ids = torch.arange(num_worlds, device=env.device)
    env._resample_loco_commands(all_ids)
    env._resample_ee_commands(all_ids)
    mjw.kinematics(env.m_gpu, env.d_gpu)
    env._update_state_buffers(advance_phase=False)
    env._compute_observations()

    survived = torch.ones(num_worlds, dtype=torch.bool, device=env.device)
    vx_err_sum = torch.zeros(num_worlds, device=env.device)
    wz_err_sum = torch.zeros(num_worlds, device=env.device)
    ee_err_sum = torch.zeros(num_worlds, device=env.device)
    spacing_err_sum = torch.zeros(num_worlds, device=env.device)
    tilt_sum = torch.zeros(num_worlds, device=env.device)
    leg_rmse_sum = torch.zeros(num_worlds, device=env.device)
    act_jerk_sum = torch.zeros(num_worlds, device=env.device)
    n_steady = 0

    t0 = time.time()
    with torch.inference_mode():
        for step_i in range(eval_steps):
            if step_i == eval_steps // 2:
                env._resample_ee_commands(all_ids)
            obs = env.get_observations()
            act = torch.clamp(policy(obs), -100.0, 100.0)
            filt = ACTION_EMA_ALPHA * act + (1.0 - ACTION_EMA_ALPHA) * env.last_filtered_actions
            target_pos = env.last_filtered_actions * env.action_scale + env.default_dof_pos

            jerk = torch.sqrt(torch.mean(torch.square(act - 2.0 * env.last_actions + env.last_last_actions), dim=-1))
            env.last_last_actions.copy_(env.last_actions)
            env.last_actions.copy_(act)
            env.last_filtered_actions.copy_(filt)
            env.filtered_actions.copy_(filt)
            env.actions.copy_(act)
            env.ctrl_t.copy_(target_pos)

            for _ in range(env.substeps):
                mjw.step(env.m_gpu, env.d_gpu)
            env.episode_length_buf += 1
            env._update_state_buffers(advance_phase=True)
            env._compute_observations()

            survived &= (env.base_pos[:, 2] >= 0.45) & (env.projected_gravity[:, 2] <= -0.5)
            in_steady = (step_i >= 25) and not (eval_steps // 2 <= step_i < eval_steps // 2 + 25)
            if in_steady:
                vx_err_sum += torch.abs(env.base_lin_vel[:, 0] - env.commands[:, 0])
                wz_err_sum += torch.abs(env.base_ang_vel[:, 2] - env.commands[:, 2])
                ee_err_sum += env.ee_err_norm
                spacing = env.left_palm_torso[:, 1] - env.right_palm_torso[:, 1]
                spacing_err_sum += torch.abs(spacing - 2.0 * EE_TARGET_Y_HALF)
                tilt_sum += env.parcel_tilt_deg
                leg_rmse_sum += torch.rad2deg(
                    torch.sqrt(torch.mean(torch.square(env.dof_pos[:, :13] - env.ref_q), dim=-1))
                )
                act_jerk_sum += jerk
                n_steady += 1

    wp.synchronize()
    dt_rand = time.time() - t0
    surv_np = survived.cpu().numpy()

    def _mean_surv(buf: torch.Tensor, scale: float = 1.0) -> float:
        return float((buf[survived] / max(1, n_steady)).mean().item() * scale) if survived.any() else 99.0

    rand_stats = {
        "nworld": num_worlds,
        "eval_steps": eval_steps,
        "duration_s": round(eval_steps * 0.02, 1),
        "eval_wall_s": round(dt_rand, 2),
        "eval_sim_sps": round(num_worlds * eval_steps * env.substeps / dt_rand, 1),
        "survival_rate": round(float(np.mean(surv_np)), 4),
        "vx_mae_mps": round(_mean_surv(vx_err_sum), 4),
        "wz_mae_rps": round(_mean_surv(wz_err_sum), 4),
        "ee_3d_err_cm": round(_mean_surv(ee_err_sum, 100.0), 2),
        "parcel_spacing_err_cm": round(_mean_surv(spacing_err_sum, 100.0), 2),
        "parcel_tilt_deg": round(_mean_surv(tilt_sum), 2),
        "human_leg_q_rmse_deg": round(_mean_surv(leg_rmse_sum), 2),
        "action_jerk_rms": round(_mean_surv(act_jerk_sum), 4),
    }

    # ---- Benchmark B: Matched 14s Choreography (Zero-Push) for V100 vs Mac Cross-Engine Delta ----
    choreo_steps = 700
    _reset_clean(spread_y=False)
    c0 = choreography_command_at(0.0)
    for k in range(5):
        env.commands[:, k] = c0[k]
    mjw.kinematics(env.m_gpu, env.d_gpu)
    env._update_state_buffers(advance_phase=False)
    env._compute_observations()

    w0_surv = True
    vx_errs, ee_errs, tilts, pelvis_zs, leg_rmses = [], [], [], [], []
    with torch.inference_mode():
        for step_i in range(choreo_steps):
            t = step_i * 0.02
            c = choreography_command_at(t)
            for k in range(5):
                env.commands[:, k] = c[k]
            env._update_state_buffers(advance_phase=False)
            env._compute_observations()

            obs = env.get_observations()
            act = torch.clamp(policy(obs), -100.0, 100.0)
            filt = ACTION_EMA_ALPHA * act + (1.0 - ACTION_EMA_ALPHA) * env.last_filtered_actions
            target_pos = env.last_filtered_actions * env.action_scale + env.default_dof_pos
            env.last_last_actions.copy_(env.last_actions)
            env.last_actions.copy_(act)
            env.last_filtered_actions.copy_(filt)
            env.filtered_actions.copy_(filt)
            env.actions.copy_(act)
            env.ctrl_t.copy_(target_pos)

            for _ in range(env.substeps):
                mjw.step(env.m_gpu, env.d_gpu)
            env.episode_length_buf += 1
            env._update_state_buffers(advance_phase=True)

            ok = bool((env.base_pos[0, 2].item() >= 0.45) and (env.projected_gravity[0, 2].item() <= -0.5))
            w0_surv = w0_surv and ok
            if step_i >= 25:
                vx_errs.append(abs(float(env.base_lin_vel[0, 0].item()) - c[0]))
                ee_errs.append(float(env.ee_err_norm[0].item()) * 100.0)
                tilts.append(float(env.parcel_tilt_deg[0].item()))
                pelvis_zs.append(float(env.base_pos[0, 2].item()))
                leg_rmses.append(
                    float(torch.rad2deg(torch.sqrt(torch.mean(torch.square(env.dof_pos[0, :13] - env.ref_q[0])))).item())
                )

    choreo_stats = {
        "duration_s": 14.0,
        "survived": w0_surv,
        "final_x_m": round(float(env.base_pos[0, 0].item()), 3),
        "vx_mae_mps": round(float(np.mean(vx_errs)), 4),
        "ee_3d_err_cm": round(float(np.mean(ee_errs)), 2),
        "parcel_tilt_deg": round(float(np.mean(tilts)), 2),
        "mean_pelvis_z_m": round(float(np.mean(pelvis_zs)), 4),
        "human_leg_q_rmse_deg": round(float(np.mean(leg_rmses)), 2),
    }
    return rand_stats, choreo_stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mjcf", type=str, required=True)
    parser.add_argument("--gait_bank", type=str, required=True)
    parser.add_argument("--num_envs", type=int, default=2048)
    parser.add_argument("--max_iterations", type=int, default=600)
    parser.add_argument("--out_dir", type=str, default="logs/mjwarp_humanlike_locomanip")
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

    cfg = get_default_humanlike_locomanip_cfg(args.gait_bank)
    env = G1HumanLikeLocoManipEnv(
        mjcf_path=args.mjcf, gait_bank_path=args.gait_bank, num_envs=args.num_envs, cfg=cfg, device="cuda"
    )

    train_cfg = get_train_cfg(
        "week6-g1-23dof-ai4anim-humanlike-locomanip",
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
    onnx_path = out_dir / "g1_23dof_humanlike_locomanip_mjwarp.onnx"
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
    del env
    torch.cuda.empty_cache()

    eval_1024, eval_choreo = run_humanlike_1024_eval(
        mjcf_path=args.mjcf,
        gait_bank_path=args.gait_bank,
        policy=policy,
        num_worlds=1024,
        eval_steps=500,
        device="cuda",
    )
    summary = {
        "engine": "mujoco-warp-4.1.0 native GPU PPO + AI4AnimationPy Motion Prior + AMP (V100 sm_70)",
        "motion_prior": "facebookresearch/ai4animationpy (Neutral style, 5-speed Froude gait bank + 1074 AMP transitions)",
        "action_ema_alpha": ACTION_EMA_ALPHA,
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
    (out_dir / "v100_humanlike_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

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
                    "eval_mjwarp_1024/human_leg_q_rmse_deg": eval_1024["human_leg_q_rmse_deg"],
                    "eval_mjwarp_1024/action_jerk_rms": eval_1024["action_jerk_rms"],
                    "perf/avg_train_sim_sps": summary["avg_train_sim_sps"],
                }
            )
            wandb.finish()
    except Exception:
        pass

    print("=== MUJOCO WARP 4.1 AI4ANIMATIONPY HUMAN-LIKE LOCO-MANIP SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
