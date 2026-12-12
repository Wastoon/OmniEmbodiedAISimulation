"""Week 17: V100 `mujoco_warp 4.1.0` Pure-Physics G1 29-DoF + Inspire 5-Finger Dexterous Grasp PPO Trainer + W&B!

Trains a 26-DoF dual-arm + 3-DoF wrist + 12-DoF Inspire 5-finger pure-physics manipulation policy
(Approach -> 5-Finger Wrap & Lift -> Mid-Air Hold/Transfer -> Compliant Table Placement & Open-Finger Release)
with ZERO kinematic object teleport, logs ALL loss/reward/lift/release curves + close-up CPU MuJoCo
evaluation video to W&B, and exports `checkpoints/g1_29dof_inspire_dex_grasp.onnx`!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
from w17_g1_inspire_dex_grasp_mjwarp_env import G1InspireDexGraspMJWarpEnv, build_dex_grasp_training_model  # noqa: E402


class ActorCriticMLP(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.45))

    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor(obs)
        std = torch.exp(torch.clamp(self.log_std, -2.5, 0.5))
        dist = torch.distributions.Normal(mean, std)
        a = dist.sample()
        lp = dist.log_prob(a).sum(dim=-1)
        v = self.critic(obs).squeeze(-1)
        return a, lp, v

    def eval_actions(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor(obs)
        std = torch.exp(torch.clamp(self.log_std, -2.5, 0.5))
        dist = torch.distributions.Normal(mean, std)
        lp = dist.log_prob(act).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        v = self.critic(obs).squeeze(-1)
        return lp, ent, v


class ActorExportWrapper(nn.Module):
    def __init__(self, ac: ActorCriticMLP) -> None:
        super().__init__()
        self.actor = ac.actor

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.actor(obs), -1.0, 1.0)


def cpu_sim2sim_eval(
    g1_xml: Path,
    ac: ActorCriticMLP,
    out_mp4: Path | None = None,
    device: torch.device = torch.device("cpu"),
    n_trials: int = 8,
) -> dict[str, float]:
    """Verify converged Inspire 5-finger policy deterministically in pure CPU MuJoCo 4.1.0 (ZERO kinematic snap!)."""
    model, meta = build_dex_grasp_training_model(g1_xml)
    data = mujoco.MjData(model)

    import g1_29dof_inspire_utils as gu
    default_q = np.zeros(model.nq, dtype=np.float32)
    for jn, val in zip(gu.G1_29DOF_BODY_JOINTS, gu.G1_29DOF_DEFAULT_ANGLES):
        default_q[meta["jname_to_qpos"][jn]] = float(val)
    ready_arms = {
        "left_shoulder_pitch_joint": -0.15, "left_shoulder_roll_joint": 0.22, "left_shoulder_yaw_joint": -0.18,
        "left_elbow_joint": 0.28, "left_wrist_roll_joint": 0.0, "left_wrist_pitch_joint": 0.0, "left_wrist_yaw_joint": 0.0,
        "right_shoulder_pitch_joint": -0.15, "right_shoulder_roll_joint": -0.22, "right_shoulder_yaw_joint": 0.18,
        "right_elbow_joint": 0.28, "right_wrist_roll_joint": 0.0, "right_wrist_pitch_joint": 0.0, "right_wrist_yaw_joint": 0.0,
    }
    for jn, val in ready_arms.items():
        default_q[meta["jname_to_qpos"][jn]] = val
    for jn, val in zip(gu.INSPIRE_12_ACT_JOINTS, gu.INSPIRE_12_OPEN_ANGLES):
        default_q[meta["jname_to_qpos"][jn]] = float(val)
    for m_j, (drv_j, mult) in gu.INSPIRE_12_MIMIC_MAP.items():
        default_q[meta["jname_to_qpos"][m_j]] = default_q[meta["jname_to_qpos"][drv_j]] * mult

    dex_q_idx = np.array(meta["dex26_qpos_idx"], dtype=np.int32)
    dex_v_idx = np.array(meta["dex26_qvel_idx"], dtype=np.int32)
    dex_a_idx = np.array(meta["dex26_act_idx"], dtype=np.int32)
    default_dex26 = default_q[dex_q_idx].copy()
    f_grasp = np.array([1.05, 0.48, 1.32, 1.35, 1.35, 1.28] * 2, dtype=np.float32)
    base_squeeze = np.array([-0.12, 0.05, -0.26, 0.22, 0.0, 0.0, 0.0, -0.12, -0.05, 0.26, 0.22, 0.0, 0.0, 0.0] + f_grasp.tolist(), dtype=np.float32)
    base_lift = np.array([-0.56, 0.04, -0.26, -0.08, 0.0, 0.06, 0.0, -0.56, -0.04, 0.26, -0.08, 0.0, 0.06, 0.0] + f_grasp.tolist(), dtype=np.float32)

    default_ctrl = np.zeros(model.nu, dtype=np.float32)
    for jn, ai in meta["jname_to_act"].items():
        default_ctrl[ai] = default_q[meta["jname_to_qpos"][jn]]
    act_scale = np.array([0.35, 0.28, 0.32, 0.35, 0.35, 0.28, 0.28] * 2 + [0.25, 0.20, 0.40, 0.40, 0.40, 0.40] * 2, dtype=np.float32)

    oq, ov = meta["obj_qpos_adr"], meta["obj_qvel_adr"]
    rest_z = meta["table_top_z"] + meta["obj_half_h"] + 0.002

    ac.eval()
    rng = np.random.default_rng(42)
    lifted_cnt, placed_cnt = 0, 0
    max_lifts = []
    frames = []

    renderer = None
    if out_mp4 is not None:
        try:
            renderer = mujoco.Renderer(model, height=480, width=640)
        except Exception:
            renderer = None

    for tr_i in range(n_trials):
        mujoco.mj_resetData(model, data)
        data.qpos[:] = default_q
        ox = float(0.325 + rng.uniform(0.0, 0.045))
        oy = float(rng.uniform(-0.045, 0.045))
        data.qpos[oq : oq + 3] = [ox, oy, rest_z]
        data.qpos[oq + 3 : oq + 7] = [1.0, 0.0, 0.0, 0.0]
        obj_init = np.array([ox, oy, rest_z], dtype=np.float32)
        gy = float(np.clip(oy + (-1.0 if oy >= 0 else 1.0) * rng.uniform(0.06, 0.10), -0.10, 0.10))
        place_goal = np.array([float(0.335 + rng.uniform(0.0, 0.035)), gy, rest_z], dtype=np.float32)
        mujoco.mj_forward(model, data)

        last_a = np.zeros(26, dtype=np.float32)
        mlift = 0.0
        for st in range(250):
            phase = 0 if st < 60 else (1 if st < 130 else (2 if st < 185 else 3))
            rel_f = 1.0 if st >= 220 else 0.0
            lift_p = obj_init + np.array([0, 0, 0.17], np.float32)
            xfer_p = place_goal + np.array([0, 0, 0.17], np.float32)
            if phase == 0:
                des_p = obj_init
            elif phase == 1:
                a1 = min(1.0, (st - 60) / 55.0)
                des_p = (1 - a1) * obj_init + a1 * lift_p
            elif phase == 2:
                a2 = min(1.0, (st - 130) / 45.0)
                des_p = (1 - a2) * lift_p + a2 * xfer_p
            else:
                a3 = min(1.0, (st - 185) / 35.0)
                des_p = (1 - a3) * xfer_p + a3 * place_goal

            torso_p = data.xpos[meta["torso_bid"]].astype(np.float32)
            obj_p = data.xpos[meta["obj_bid"]].astype(np.float32)
            obj_v = np.clip(data.qvel[ov : ov + 3].astype(np.float32), -3.0, 3.0)
            l_err = obj_p - data.site_xpos[meta["l_palm_sid"]].astype(np.float32)
            r_err = obj_p - data.site_xpos[meta["r_palm_sid"]].astype(np.float32)
            obs = np.concatenate([
                data.qpos[dex_q_idx].astype(np.float32) - default_dex26,
                np.clip(data.qvel[dex_v_idx].astype(np.float32) * 0.1, -3.0, 3.0),
                last_a,
                obj_p - torso_p, obj_v, des_p - obj_p, l_err, r_err,
                np.array([float(phase == 0), float(phase == 1), float(phase == 2), rel_f], np.float32),
            ])
            obs = np.clip(obs, -10.0, 10.0)
            with torch.no_grad():
                a = torch.clamp(ac.actor(torch.from_numpy(obs).unsqueeze(0).to(device)), -1.0, 1.0)[0].cpu().numpy()
            last_a = a
            if st < 45:
                a0 = st / 45.0; b26 = (1 - a0) * default_dex26 + a0 * base_squeeze
            elif st < 185:
                a1 = min(1.0, (st - 45) / 55.0); b26 = (1 - a1) * base_squeeze + a1 * base_lift
            elif st < 220:
                a3 = min(1.0, (st - 185) / 35.0); b26 = (1 - a3) * base_lift + a3 * base_squeeze
            else:
                a4 = min(1.0, (st - 220) / 25.0); b26 = (1 - a4) * base_squeeze + a4 * default_dex26
            t26 = np.clip(b26 + a * act_scale, meta["dex26_lo"], meta["dex26_hi"])
            data.ctrl[:] = default_ctrl
            data.ctrl[dex_a_idx] = t26
            for ma, d26, mult in meta["mimic_pairs"]:
                data.ctrl[ma] = t26[d26] * mult
            for _ in range(4):
                mujoco.mj_step(model, data)
            mlift = max(mlift, float(data.xpos[meta["obj_bid"], 2] - rest_z))
            if renderer is not None and tr_i == 0 and st % 2 == 0:
                cam = mujoco.MjvCamera()
                cam.lookat[:] = [0.38, 0.0, 0.90]; cam.distance = 1.15; cam.elevation = -18.0; cam.azimuth = 135.0
                renderer.update_scene(data, camera=cam)
                frames.append(renderer.render().copy())

        final_p = data.xpos[meta["obj_bid"]].astype(np.float32)
        if mlift >= 0.08:
            lifted_cnt += 1
        if mlift >= 0.08 and abs(float(final_p[2]) - rest_z) < 0.04 and float(np.linalg.norm(final_p[:2] - place_goal[:2])) < 0.16:
            placed_cnt += 1
        max_lifts.append(mlift * 100.0)

    if frames and out_mp4 is not None:
        import imageio
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(out_mp4), frames, fps=25)

    return {
        "cpu_lift_rate": lifted_cnt / n_trials,
        "cpu_place_release_rate": placed_cnt / n_trials,
        "cpu_mean_max_lift_cm": float(np.mean(max_lifts)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Pure-Physics G1 29-DoF + Inspire 5-Finger Grasp RL on V100 + W&B")
    ap.add_argument("--g1_xml", required=True)
    ap.add_argument("--humoto_bank", default=None)
    ap.add_argument("--num_envs", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=260)
    ap.add_argument("--rollout_steps", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--wandb_project", default="OmniEmbodiedAISimulation")
    ap.add_argument("--wandb_name", default="w17_g1_29dof_inspire_dex_grasp_v100")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    wb_run = None
    try:
        import wandb
        wb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_name,
            config=vars(args),
            mode=os.environ.get("WANDB_MODE", "online"),
        )
    except Exception as e:
        print(f"  [W&B] init warning: {e}", flush=True)

    env = G1InspireDexGraspMJWarpEnv(args.g1_xml, args.humoto_bank, num_envs=args.num_envs, device=str(device))
    ac = ActorCriticMLP(env.obs_dim, env.act_dim).to(device)
    opt = optim.Adam(ac.parameters(), lr=args.lr)

    obs = env.reset()
    t0 = time.time()
    best_lift_rate = -1.0
    best_state = None
    hist = []

    print(
        f"=== V100 MUJOCO_WARP PURE-PHYSICS INSPIRE 5-FINGER RL ===\n"
        f"  Envs={args.num_envs} | Obs={env.obs_dim} | Act={env.act_dim} (14 arm/wrist + 12 Inspire fingers)\n"
        f"  Iters={args.iters} x {args.rollout_steps} steps = {args.iters * args.rollout_steps * args.num_envs / 1e6:.2f}M steps",
        flush=True,
    )

    for it in range(1, args.iters + 1):
        obs_b = torch.zeros((args.rollout_steps, args.num_envs, env.obs_dim), device=device)
        act_b = torch.zeros((args.rollout_steps, args.num_envs, env.act_dim), device=device)
        lp_b = torch.zeros((args.rollout_steps, args.num_envs), device=device)
        rew_b = torch.zeros((args.rollout_steps, args.num_envs), device=device)
        done_b = torch.zeros((args.rollout_steps, args.num_envs), device=device)
        val_b = torch.zeros((args.rollout_steps, args.num_envs), device=device)

        agg = {"r_approach": 0.0, "r_humoto_finger": 0.0, "r_lift": 0.0, "r_force_closure": 0.0, "r_place": 0.0, "lift_cm": 0.0, "max_lift_cm": 0.0, "ever_lifted_rate": 0.0, "drop_rate": 0.0}
        rel_rates = []
        with torch.no_grad():
            for st in range(args.rollout_steps):
                obs_b[st] = obs
                a, lp, v = ac.act(obs)
                obs, r, d, info = env.step(a)
                act_b[st] = a; lp_b[st] = lp; rew_b[st] = r; done_b[st] = d.float(); val_b[st] = v
                for k in agg:
                    agg[k] += info[k] / args.rollout_steps
                if info["num_timeouts"] > 0:
                    rel_rates.append(info["clean_release_rate"])
            next_v = ac.critic(obs).squeeze(-1)

        # GAE(0.99, 0.95)
        adv = torch.zeros_like(rew_b)
        last_gae = torch.zeros(args.num_envs, device=device)
        for st in reversed(range(args.rollout_steps)):
            nv = next_v if st == args.rollout_steps - 1 else val_b[st + 1]
            nt = 1.0 - done_b[st]
            delta = rew_b[st] + 0.99 * nv * nt - val_b[st]
            last_gae = delta + 0.99 * 0.95 * nt * last_gae
            adv[st] = last_gae
        ret = adv + val_b

        b_obs = obs_b.reshape(-1, env.obs_dim)
        b_act = act_b.reshape(-1, env.act_dim)
        b_lp = lp_b.reshape(-1)
        b_adv = adv.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_ret = ret.reshape(-1)

        N = b_obs.shape[0]
        mb = 4096
        p_loss_m, v_loss_m, ent_m = 0.0, 0.0, 0.0
        n_upd = 0
        for _ in range(4):
            perm = torch.randperm(N, device=device)
            for s0 in range(0, N, mb):
                idx = perm[s0 : s0 + mb]
                nlp, ent, nv = ac.eval_actions(b_obs[idx], b_act[idx])
                ratio = torch.exp(torch.clamp(nlp - b_lp[idx], -5.0, 5.0))
                s1 = ratio * b_adv[idx]
                s2 = torch.clamp(ratio, 0.8, 1.2) * b_adv[idx]
                pl = -torch.min(s1, s2).mean()
                vl = 0.5 * ((nv - b_ret[idx]) ** 2).mean()
                en = ent.mean()
                loss = pl + 0.5 * vl - 0.004 * en
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()
                p_loss_m += float(pl); v_loss_m += float(vl); ent_m += float(en); n_upd += 1

        mean_rew = float(rew_b.mean())
        fps = (it * args.rollout_steps * args.num_envs) / max(1e-3, time.time() - t0)
        clean_rel = float(np.mean(rel_rates)) if rel_rates else 0.0

        if agg["ever_lifted_rate"] >= best_lift_rate and it >= 30:
            best_lift_rate = agg["ever_lifted_rate"]
            best_state = {k: v.detach().cpu().clone() for k, v in ac.state_dict().items()}

        row = {
            "iter": it,
            "reward/total": mean_rew,
            "reward/approach": agg["r_approach"],
            "reward/humoto_finger": agg["r_humoto_finger"],
            "reward/lift": agg["r_lift"],
            "reward/force_closure": agg["r_force_closure"],
            "reward/place": agg["r_place"],
            "metrics/lift_cm": agg["lift_cm"],
            "metrics/max_lift_cm": agg["max_lift_cm"],
            "metrics/ever_lifted_rate": agg["ever_lifted_rate"],
            "metrics/clean_release_rate": clean_rel,
            "metrics/drop_rate": agg["drop_rate"],
            "loss/policy": p_loss_m / max(1, n_upd),
            "loss/value": v_loss_m / max(1, n_upd),
            "loss/entropy": ent_m / max(1, n_upd),
            "perf/fps": fps,
        }
        hist.append(row)
        if wb_run is not None:
            wb_run.log(row, step=it)
        if it in (1, 10, 25, 50, 80, 120, 160, 200, 240, args.iters) or it % 40 == 0:
            print(
                f"  [Iter {it:3d}/{args.iters}] rew={mean_rew:+6.2f} | lift={agg['max_lift_cm']:5.1f}cm "
                f"lift_rate={agg['ever_lifted_rate']*100:5.1f}% rel_rate={clean_rel*100:5.1f}% drop={agg['drop_rate']*100:4.1f}% | "
                f"pl={row['loss/policy']:+.3f} vl={row['loss/value']:.2f} | {fps:,.0f} steps/s",
                flush=True,
            )

    if best_state is not None:
        ac.load_state_dict(best_state)
    torch.save(ac.state_dict(), out_dir / "g1_29dof_inspire_dex_grasp.pt")

    # Export ONNX for seamless V100 & Mac MuJoCo 4.1.0 deployment!
    ac_cpu = ac.cpu().eval()
    wrap = ActorExportWrapper(ac_cpu).eval()
    dummy = torch.zeros((1, env.obs_dim), dtype=torch.float32)
    onnx_p = out_dir / "g1_29dof_inspire_dex_grasp.onnx"
    torch.onnx.export(wrap, dummy, str(onnx_p), input_names=["obs"], output_names=["action"], opset_version=14)

    # Deterministic CPU MuJoCo 4.1.0 verification + eval video!
    eval_mp4 = out_dir / "g1_29dof_inspire_dex_grasp_eval.mp4"
    cpu_stats = cpu_sim2sim_eval(Path(args.g1_xml), ac_cpu, out_mp4=eval_mp4, device=torch.device("cpu"), n_trials=8)
    print(f"=== CPU MUJOCO 4.1.0 PURE-PHYSICS EVAL: {cpu_stats} ===", flush=True)

    summary = {
        "final_iter": args.iters,
        "best_gpu_lift_rate": round(best_lift_rate, 4),
        "cpu_eval": cpu_stats,
        "elapsed_s": round(time.time() - t0, 1),
        "onnx_path": str(onnx_p),
        "wandb_url": wb_run.url if (wb_run is not None and hasattr(wb_run, "url")) else None,
        "history_tail": hist[-5:],
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))

    if wb_run is not None:
        wb_run.log({f"eval/{k}": v for k, v in cpu_stats.items()}, step=args.iters)
        if eval_mp4.exists():
            try:
                import wandb
                wb_run.log({"eval/pure_physics_inspire_grasp_video": wandb.Video(str(eval_mp4), fps=25, format="mp4")}, step=args.iters)
            except Exception:
                pass
        wb_run.finish()

    print(f"=== DONE! Saved ONNX -> {onnx_p} | W&B -> {summary['wandb_url']} ===", flush=True)


if __name__ == "__main__":
    main()
