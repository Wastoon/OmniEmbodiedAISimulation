"""V100 MuJoCo Warp 4.1.0 GPU Throughput Benchmark & 1,024-World Parallel Closed-Loop Sim2Sim Verification for 23-DoF G1."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import mujoco_warp as mjw
import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn
import warp as wp

import sys
from pathlib import Path
if str(Path(__file__).resolve().parent.parent / 'train') not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'train'))

from g1_23dof_utils import (
    G1_23DOF_DEFAULT_ANGLES,
    G1_23DOF_EFFORT_LIMITS,
    G1_23DOF_JOINT_NAMES,
    G1_23DOF_KDS,
    G1_23DOF_KPS,
    prepare_g1_23dof_clean_xml,
)


def load_onnx_mlp_to_torch(onnx_path: str, device: torch.device) -> nn.Sequential:
    """Load exported rsl-rl MLP ONNX weights directly into a zero-copy GPU PyTorch module."""
    model = onnx.load(onnx_path)
    inits = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    layers: list[nn.Module] = []
    for node in model.graph.node:
        if node.op_type == "Gemm":
            w = torch.from_numpy(inits[node.input[1]].copy()).to(device)
            b = torch.from_numpy(inits[node.input[2]].copy()).to(device)
            trans_b = 1
            for attr in node.attribute:
                if attr.name == "transB":
                    trans_b = int(attr.i)
            if trans_b == 0:
                w = w.t().contiguous()
            lin = nn.Linear(w.shape[1], w.shape[0], device=device)
            with torch.no_grad():
                lin.weight.copy_(w)
                lin.bias.copy_(b)
            layers.append(lin)
        elif node.op_type == "Elu":
            layers.append(nn.ELU())
        elif node.op_type == "Relu":
            layers.append(nn.ReLU())
        elif node.op_type == "Tanh":
            layers.append(nn.Tanh())
    seq = nn.Sequential(*layers).to(device).eval()
    return seq


def quat_rotate_inv_torch(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qw = q[:, 0:1]
    qv = -q[:, 1:4]
    return v * (2.0 * qw * qw - 1.0) + torch.cross(qv, v, dim=-1) * qw * 2.0 + qv * torch.sum(qv * v, dim=-1, keepdim=True) * 2.0


def build_mjwarp_model(mjcf_path: str) -> tuple[mujoco.MjModel, mujoco.MjData]:
    clean_xml = prepare_g1_23dof_clean_xml(mjcf_path)
    spec = mujoco.MjSpec.from_file(str(clean_xml))
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [50.0, 50.0, 0.1]
    floor.contype = 1
    floor.conaffinity = 2
    floor.friction = [1.0, 0.005, 0.0001]

    kp_map = dict(zip(G1_23DOF_JOINT_NAMES, G1_23DOF_KPS))
    kd_map = dict(zip(G1_23DOF_JOINT_NAMES, G1_23DOF_KDS))
    eff_map = dict(zip(G1_23DOF_JOINT_NAMES, G1_23DOF_EFFORT_LIMITS))
    for act in spec.actuators:
        jname = act.target
        if jname in kp_map:
            kp, kd, eff = float(kp_map[jname]), float(kd_map[jname]), float(eff_map[jname])
            act.dyntype = mujoco.mjtDyn.mjDYN_NONE
            act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0] = kp
            act.biasprm[0] = 0.0
            act.biasprm[1] = -kp
            act.biasprm[2] = -kd
            act.forcelimited = True
            act.forcerange = [-eff, eff]

    model = spec.compile()
    model.dof_damping[:6] = 0.0
    model.dof_armature[:6] = 0.0
    model.dof_frictionloss[:6] = 0.0

    data = mujoco.MjData(model)
    qpos_idx = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in G1_23DOF_JOINT_NAMES]
    data.qpos[0:3] = [0.0, 0.0, 0.80]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for i, a in enumerate(qpos_idx):
        data.qpos[a] = float(G1_23DOF_DEFAULT_ANGLES[i])
    data.ctrl[:] = G1_23DOF_DEFAULT_ANGLES
    mujoco.mj_forward(model, data)
    return model, data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mjcf", type=str, required=True)
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--eval_worlds", type=int, default=1024)
    parser.add_argument("--eval_steps", type=int, default=400)
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    wp.init()

    model, data = build_mjwarp_model(args.mjcf)
    policy = load_onnx_mlp_to_torch(args.onnx, device)
    m_gpu = mjw.put_model(model)

    # 1. GPU Scaling Throughput Benchmark across world counts (nconmax/njmax are per-world in mjwarp!)
    import gc
    world_counts = [64, 256, 512, 1024, 2048, 4096]
    scaling_results = []
    for nw in world_counts:
        d_gpu = mjw.put_data(model, data, nworld=nw, nconmax=24, njmax=64)
        for _ in range(5):
            mjw.step(m_gpu, d_gpu)
        wp.synchronize()
        t0 = time.time()
        for _ in range(80):
            mjw.step(m_gpu, d_gpu)
        wp.synchronize()
        dt = time.time() - t0
        sim_sps = nw * 80 / dt
        ctrl_sps = sim_sps / 4.0
        scaling_results.append(
            {"nworld": nw, "sim_steps_per_s": round(sim_sps, 1), "control_steps_per_s": round(ctrl_sps, 1)}
        )
        print(f"[MuJoCo Warp Scaling] nworld={nw:4d} -> {sim_sps:10,.0f} sim-steps/s ({ctrl_sps:9,.0f} ctrl-steps/s)", flush=True)
        del d_gpu
        gc.collect()
        torch.cuda.empty_cache()

    # 2. 1,024-World Mass-Parallel Zero-Shot Closed-Loop Sim2Sim Verification on V100 GPU
    nw = args.eval_worlds
    d_gpu = mjw.put_data(model, data, nworld=nw, nconmax=24, njmax=64)
    qpos_t = wp.to_torch(d_gpu.qpos)
    qvel_t = wp.to_torch(d_gpu.qvel)
    ctrl_t = wp.to_torch(d_gpu.ctrl)

    # Randomize initial joint perturbations & velocity commands across 1,024 worlds!
    torch.manual_seed(42)
    default_ang = torch.tensor(G1_23DOF_DEFAULT_ANGLES, device=device, dtype=torch.float32)
    qpos_t[:, 7:30] = default_ang.unsqueeze(0) + torch.empty((nw, 23), device=device).uniform_(-0.04, 0.04)
    commands = torch.zeros((nw, 3), device=device, dtype=torch.float32)
    commands[:, 0] = torch.linspace(0.4, 0.9, nw, device=device)  # Sweep cmd_vx across all 1,024 worlds!
    cmd_scale = torch.tensor([2.0, 2.0, 0.25], device=device, dtype=torch.float32)
    grav_world = torch.tensor([0.0, 0.0, -1.0], device=device, dtype=torch.float32).repeat(nw, 1)
    last_actions = torch.zeros((nw, 23), device=device, dtype=torch.float32)

    survived = torch.ones(nw, dtype=torch.bool, device=device)
    vx_accum = torch.zeros(nw, device=device)
    z_accum = torch.zeros(nw, device=device)
    count_steady = 0

    t0 = time.time()
    with torch.no_grad():
        for step_i in range(args.eval_steps):
            t = step_i * 0.02
            phase = (t % 0.8) / 0.8
            base_quat = qpos_t[:, 3:7]
            base_lin_vel = quat_rotate_inv_torch(base_quat, qvel_t[:, 0:3])
            base_ang_vel = qvel_t[:, 3:6]
            proj_grav = quat_rotate_inv_torch(base_quat, grav_world)
            dof_pos = qpos_t[:, 7:30]
            dof_vel = qvel_t[:, 6:29]

            sin_p = torch.full((nw, 1), math.sin(2.0 * math.pi * phase), device=device)
            cos_p = torch.full((nw, 1), math.cos(2.0 * math.pi * phase), device=device)
            obs = torch.cat(
                [
                    base_ang_vel * 0.25,
                    proj_grav,
                    commands * cmd_scale,
                    dof_pos - default_ang,
                    dof_vel * 0.05,
                    last_actions,
                    sin_p,
                    cos_p,
                ],
                dim=-1,
            )
            actions = torch.clamp(policy(obs), -100.0, 100.0)
            target_pos = last_actions * 0.25 + default_ang
            last_actions = actions
            ctrl_t.copy_(target_pos)

            for _ in range(4):
                mjw.step(m_gpu, d_gpu)

            z = qpos_t[:, 2]
            survived &= (z >= 0.45) & (proj_grav[:, 2] <= -0.5)
            if step_i >= 50:
                vx_accum += base_lin_vel[:, 0]
                z_accum += z
                count_steady += 1

    wp.synchronize()
    eval_wall_s = time.time() - t0
    mean_vx_per_world = (vx_accum / max(1, count_steady)).cpu().numpy()
    cmd_vx_np = commands[:, 0].cpu().numpy()
    surv_np = survived.cpu().numpy()
    mean_err = float(np.mean(np.abs(mean_vx_per_world[surv_np] - cmd_vx_np[surv_np]))) if surv_np.any() else 99.0

    # Save 2-panel MuJoCo Warp Scaling & 1,024-World Parallel Verification Chart
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=160)
    nws = [r["nworld"] for r in scaling_results]
    sps_k = [r["sim_steps_per_s"] / 1000.0 for r in scaling_results]
    ax1.plot(nws, sps_k, marker="o", lw=2.4, color="#2563eb", label="Clean Primitive-Contact G1 23-DoF")
    ax1.axhline(0.439, color="#dc2626", ls=":", lw=1.8, label="Raw STL Mesh-Collider Baseline (0.44k steps/s)")
    for x, y in zip(nws, sps_k):
        ax1.annotate(f"{y:.1f}k", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_title("A. V100 MuJoCo Warp 4.1 Throughput Scaling (23-DoF G1)", fontsize=10.8, fontweight="bold")
    ax1.set_xlabel("Parallel GPU Worlds (nworld)")
    ax1.set_ylabel("Physics Throughput (k sim-steps/s)")
    ax1.set_ylim(0, max(sps_k) * 1.2)
    ax1.legend(loc="lower right", fontsize=8.5)

    ax2.scatter(cmd_vx_np[surv_np], mean_vx_per_world[surv_np], s=10, alpha=0.55, color="#16a34a", label=f"Survived ({int(surv_np.sum())}/{nw})")
    if (~surv_np).any():
        ax2.scatter(cmd_vx_np[~surv_np], mean_vx_per_world[~surv_np], s=16, alpha=0.8, color="#dc2626", label=f"Fell ({int((~surv_np).sum())}/{nw})")
    ax2.plot([0.38, 0.92], [0.38, 0.92], ls="--", lw=1.6, color="#0f172a", label="Ideal y = x Tracking")
    ax2.set_title(f"B. {nw}-World Parallel Zero-Shot Sim2Sim in MuJoCo Warp ({eval_wall_s:.1f}s)", fontsize=10.8, fontweight="bold")
    ax2.set_xlabel("Command Forward Velocity cmd_vx (m/s)")
    ax2.set_ylabel("Steady Actual Velocity vx (m/s)")
    ax2.legend(loc="upper left", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(str(out / "g1_23dof_mjwarp_scaling.png"), dpi=160)
    plt.close(fig)

    summary = {
        "engine": "mujoco-warp-4.1.0 + warp-lang-1.15.0 (V100 sm_70)",
        "robot": "Unitree-G1-23DoF",
        "raw_mesh_collider_baseline_sps": 439.0,
        "scaling": scaling_results,
        "parallel_sim2sim_eval": {
            "nworld": nw,
            "control_steps": args.eval_steps,
            "duration_s": round(args.eval_steps * 0.02, 1),
            "wall_s": round(eval_wall_s, 2),
            "closed_loop_ctrl_sps": round(nw * args.eval_steps / eval_wall_s, 1),
            "survival_rate": round(float(surv_np.mean()), 4),
            "survived_count": int(surv_np.sum()),
            "mean_abs_vx_error_mps": round(mean_err, 4),
            "mean_base_z_m": round(float((z_accum[survived] / max(1, count_steady)).mean().item()), 4) if surv_np.any() else 0.0,
        },
    }
    (out / "mjwarp_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== MUJOCO WARP 23-DOF G1 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
