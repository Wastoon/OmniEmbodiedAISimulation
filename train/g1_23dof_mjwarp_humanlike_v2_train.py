"""Native MuJoCo Warp 4.1.0 GPU PPO Trainer for Week 6 v2:
Fluid Symmetric Human-Like Unitree G1 23-DoF Whole-Body Loco-Manipulation.

Combines:
  - AI4AnimationPy Reference Feedforward + Residual Lower-Body Control
  - rsl_rl Mirror Symmetry Data Augmentation + Mirror Loss (ICRA 2024)
  - Anti-Drag Foot Kinematics Trio (feet_slip + swing_clearance + air_time)
  - Online GPU AMP Style Discriminator + EMA low-pass action filter (alpha=0.70)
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

from g1_23dof_mjwarp_humanlike_v2_env import (
    ACTION_EMA_ALPHA_V2,
    G1HumanLikeV2LocoManipEnv,
    g1_locomanip_symmetry_fn,
    get_default_humanlike_v2_cfg,
)
from g1_23dof_mjwarp_locomanip_env import EE_TARGET_Y_HALF
from g1_23dof_mjwarp_locomanip_train import choreography_command_at, get_train_cfg


def run_humanlike_v2_1024_eval(
    mjcf_path: str | Path,
    gait_bank_path: str | Path,
    policy,
    num_worlds: int = 1024,
    eval_steps: int = 500,
    device: str = "cuda",
) -> tuple[dict, dict]:
    """Evaluate 1,024 randomized worlds + matched 14s choreography with full anti-drag & symmetry metrics."""
    cfg = get_default_humanlike_v2_cfg(gait_bank_path)
    cfg["add_obs_noise"] = False
    cfg["payload_dr_extra_n_per_hand"] = 0.0
    cfg["enable_amp_training"] = False
    cfg["rsi_prob"] = 0.0
    env = G1HumanLikeV2LocoManipEnv(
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
        env.actions = torch.zeros_like(env.actions)
        env.filtered_actions = torch.zeros_like(env.filtered_actions)
        env.last_filtered_actions = torch.zeros_like(env.last_filtered_actions)
        env.last_actions = torch.zeros_like(env.last_actions)
        env.last_last_actions = torch.zeros_like(env.last_last_actions)
        env.phase = torch.zeros_like(env.phase)
        env.episode_length_buf = torch.zeros_like(env.episode_length_buf)
        env.feet_air_time = torch.zeros_like(env.feet_air_time)
        env.last_contacts = torch.ones_like(env.last_contacts)

    # ---- Benchmark A: 1,024-world randomized 5D commands ----
    torch.manual_seed(123)
    _reset_clean(spread_y=True)
    all_ids = torch.arange(num_worlds, device=env.device)
    env._resample_loco_commands(all_ids)
    env._resample_ee_commands(all_ids)
    mjw.kinematics(env.m_gpu, env.d_gpu)
    env._update_state_buffers(advance_phase=False, update_foot_vel=False)
    env.last_feet_pos.copy_(env.feet_pos)
    env._compute_observations()

    survived = torch.ones(num_worlds, dtype=torch.bool, device=env.device)
    vx_err_sum = torch.zeros(num_worlds, device=env.device)
    wz_err_sum = torch.zeros(num_worlds, device=env.device)
    ee_err_sum = torch.zeros(num_worlds, device=env.device)
    spacing_err_sum = torch.zeros(num_worlds, device=env.device)
    tilt_sum = torch.zeros(num_worlds, device=env.device)
    leg_rmse_sum = torch.zeros(num_worlds, device=env.device)
    act_jerk_sum = torch.zeros(num_worlds, device=env.device)
    ds_sum = torch.zeros(num_worlds, device=env.device)
    slip_sum = torch.zeros(num_worlds, device=env.device)
    peak_z = torch.zeros(num_worlds, device=env.device)
    n_steady = 0

    t0 = time.time()
    with torch.inference_mode():
        for step_i in range(eval_steps):
            if step_i == eval_steps // 2:
                env._resample_ee_commands(all_ids)
            obs = env.get_observations()
            act = torch.clamp(policy(obs), -100.0, 100.0)
            filt = ACTION_EMA_ALPHA_V2 * act + (1.0 - ACTION_EMA_ALPHA_V2) * env.last_filtered_actions

            base_target = torch.cat(
                [env.ref_q, env.default_dof_pos[13:23].unsqueeze(0).expand(num_worlds, -1)], dim=-1
            )
            target_pos = base_target + env.last_filtered_actions * env.action_scale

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
            env.episode_length_buf += 1
            env._update_state_buffers(advance_phase=True, update_foot_vel=True)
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
                ds_sum += ((env.feet_pos[:, 0, 2] < 0.055) & (env.feet_pos[:, 1, 2] < 0.055)).float()
                st_mask = (env.feet_pos[:, :, 2] < 0.050).float()
                f_spd = torch.norm(env.feet_vel_xy, dim=-1)
                slip_sum += torch.sum(f_spd * st_mask, dim=-1) / torch.clamp(torch.sum(st_mask, dim=-1), min=1.0)
                peak_z = torch.maximum(peak_z, torch.max(env.feet_pos[:, :, 2], dim=-1).values)
                n_steady += 1

    wp.synchronize()
    dt_rand = time.time() - t0
    surv_np = survived.cpu().numpy()

    def _mean_surv(buf: torch.Tensor, scale: float = 1.0, div: bool = True) -> float:
        denom = max(1, n_steady) if div else 1.0
        return float((buf[survived] / denom).mean().item() * scale) if survived.any() else 99.0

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
        "double_support_pct": round(_mean_surv(ds_sum, 100.0), 1),
        "stance_slip_mps": round(_mean_surv(slip_sum), 3),
        "swing_foot_peak_cm": round(_mean_surv(peak_z, 100.0, div=False), 2),
    }

    # ---- Benchmark B: Matched 14s Choreography (Zero-Push) ----
    choreo_steps = 700
    _reset_clean(spread_y=False)
    c0 = choreography_command_at(0.0)
    for k in range(5):
        env.commands[:, k] = c0[k]
    mjw.kinematics(env.m_gpu, env.d_gpu)
    env._update_state_buffers(advance_phase=False, update_foot_vel=False)
    env.last_feet_pos.copy_(env.feet_pos)
    env._compute_observations()

    w0_surv = True
    vx_errs, wz_errs, ee_errs, tilts, pelvis_zs, leg_rmses, ds_list = [], [], [], [], [], [], []
    with torch.inference_mode():
        for step_i in range(choreo_steps):
            t = step_i * 0.02
            c = choreography_command_at(t)
            for k in range(5):
                env.commands[:, k] = c[k]
            env._update_state_buffers(advance_phase=False, update_foot_vel=False)
            env._compute_observations()

            obs = env.get_observations()
            act = torch.clamp(policy(obs), -100.0, 100.0)
            filt = ACTION_EMA_ALPHA_V2 * act + (1.0 - ACTION_EMA_ALPHA_V2) * env.last_filtered_actions
            base_target = torch.cat(
                [env.ref_q, env.default_dof_pos[13:23].unsqueeze(0).expand(num_worlds, -1)], dim=-1
            )
            target_pos = base_target + env.last_filtered_actions * env.action_scale
            env.last_last_actions.copy_(env.last_actions)
            env.last_actions.copy_(act)
            env.last_filtered_actions.copy_(filt)
            env.filtered_actions.copy_(filt)
            env.actions.copy_(act)
            env.ctrl_t.copy_(target_pos)
            env.last_feet_pos.copy_(env.feet_pos)

            for _ in range(env.substeps):
                mjw.step(env.m_gpu, env.d_gpu)
            env.episode_length_buf += 1
            env._update_state_buffers(advance_phase=True, update_foot_vel=True)

            ok = bool((env.base_pos[0, 2].item() >= 0.45) and (env.projected_gravity[0, 2].item() <= -0.5))
            w0_surv = w0_surv and ok
            if step_i >= 25:
                vx_errs.append(abs(float(env.base_lin_vel[0, 0].item()) - c[0]))
                wz_errs.append(abs(float(env.base_ang_vel[0, 2].item()) - c[2]))
                ee_errs.append(float(env.ee_err_norm[0].item()) * 100.0)
                tilts.append(float(env.parcel_tilt_deg[0].item()))
                pelvis_zs.append(float(env.base_pos[0, 2].item()))
                leg_rmses.append(
                    float(torch.rad2deg(torch.sqrt(torch.mean(torch.square(env.dof_pos[0, :13] - env.ref_q[0])))).item())
                )
                ds_list.append(float((env.feet_pos[0, 0, 2].item() < 0.055) and (env.feet_pos[0, 1, 2].item() < 0.055)))

    choreo_stats = {
        "duration_s": 14.0,
        "survived": w0_surv,
        "final_x_m": round(float(env.base_pos[0, 0].item()), 3),
        "final_y_m": round(float(env.base_pos[0, 1].item()), 3),
        "vx_mae_mps": round(float(np.mean(vx_errs)), 4),
        "wz_mae_rps": round(float(np.mean(wz_errs)), 4),
        "ee_3d_err_cm": round(float(np.mean(ee_errs)), 2),
        "parcel_tilt_deg": round(float(np.mean(tilts)), 2),
        "mean_pelvis_z_m": round(float(np.mean(pelvis_zs)), 4),
        "human_leg_q_rmse_deg": round(float(np.mean(leg_rmses)), 2),
        "double_support_pct": round(float(np.mean(ds_list)) * 100.0, 1),
    }
    return rand_stats, choreo_stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mjcf", type=str, required=True)
    parser.add_argument("--gait_bank", type=str, required=True)
    parser.add_argument("--num_envs", type=int, default=2048)
    parser.add_argument("--max_iterations", type=int, default=800)
    parser.add_argument("--out_dir", type=str, default="logs/mjwarp_humanlike_v2")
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

    cfg = get_default_humanlike_v2_cfg(args.gait_bank)
    env = G1HumanLikeV2LocoManipEnv(
        mjcf_path=args.mjcf, gait_bank_path=args.gait_bank, num_envs=args.num_envs, cfg=cfg, device="cuda"
    )

    train_cfg = get_train_cfg(
        "week6-v2-g1-23dof-ai4anim-symmetric-residual",
        args.max_iterations,
        use_wandb=use_wandb,
        wandb_project=args.wandb_project,
    )
    # Enable native rsl_rl Mirror Symmetry Data Augmentation + Mirror Loss (ICRA 2024)
    train_cfg["algorithm"]["learning_rate"] = 8.0e-4
    train_cfg["algorithm"]["desired_kl"] = 0.02
    train_cfg["algorithm"]["symmetry_cfg"] = {
        "use_data_augmentation": True,
        "use_mirror_loss": True,
        "mirror_loss_coeff": 0.5,
        "data_augmentation_func": g1_locomanip_symmetry_fn,
    }
    # Slightly smaller init_std=0.60 since Reference Feedforward already starts on the human gait manifold!
    train_cfg["actor"]["distribution_cfg"]["init_std"] = 0.60

    runner = OnPolicyRunner(env, train_cfg, log_dir=str(out_dir / "rsl_logs"), device="cuda")

    t0 = time.time()
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
    train_wall_s = time.time() - t0

    total_ctrl_steps = args.num_envs * 24 * args.max_iterations
    total_sim_steps = total_ctrl_steps * 4
    onnx_path = out_dir / "g1_23dof_humanlike_v2_locomanip_mjwarp.onnx"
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

    eval_1024, eval_choreo = run_humanlike_v2_1024_eval(
        mjcf_path=args.mjcf,
        gait_bank_path=args.gait_bank,
        policy=policy,
        num_worlds=1024,
        eval_steps=500,
        device="cuda",
    )
    summary = {
        "engine": "mujoco-warp-4.1.0 native GPU PPO + AI4AnimationPy Feedforward Residual + Mirror Symmetry + AMP (V100 sm_70)",
        "motion_prior": "facebookresearch/ai4animationpy (v2 G1 dynamic flat-sole cadence 0.88-1.18s + AMP)",
        "action_ema_alpha": ACTION_EMA_ALPHA_V2,
        "mirror_symmetry": {"use_data_augmentation": True, "use_mirror_loss": True, "mirror_loss_coeff": 1.0},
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
    (out_dir / "v100_humanlike_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    try:
        import wandb

        if wandb.run is not None:
            wandb.log(
                {
                    "eval_mjwarp_1024/survival_rate": eval_1024["survival_rate"],
                    "eval_mjwarp_1024/vx_mae_mps": eval_1024["vx_mae_mps"],
                    "eval_mjwarp_1024/wz_mae_rps": eval_1024["wz_mae_rps"],
                    "eval_mjwarp_1024/ee_3d_err_cm": eval_1024["ee_3d_err_cm"],
                    "eval_mjwarp_1024/parcel_tilt_deg": eval_1024["parcel_tilt_deg"],
                    "eval_mjwarp_1024/human_leg_q_rmse_deg": eval_1024["human_leg_q_rmse_deg"],
                    "eval_mjwarp_1024/double_support_pct": eval_1024["double_support_pct"],
                    "eval_mjwarp_1024/stance_slip_mps": eval_1024["stance_slip_mps"],
                    "eval_mjwarp_1024/swing_foot_peak_cm": eval_1024["swing_foot_peak_cm"],
                    "perf/avg_train_sim_sps": summary["avg_train_sim_sps"],
                }
            )
            wandb.finish()
    except Exception:
        pass

    print("=== MUJOCO WARP 4.1 WEEK 6 V2 FLUID SYMMETRIC LOCO-MANIP SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
