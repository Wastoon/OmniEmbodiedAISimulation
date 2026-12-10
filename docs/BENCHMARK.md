# OmniEmbodiedAISimulation — Benchmark & Reproducibility Hub

> **Hardware Budget**: Single Cloud **NVIDIA Tesla V100-SXM2-32GB** (Volta `sm_70`, CUDA 12.4, FP16 AMP — no RT Cores, no BF16) + Local **macOS Apple Silicon (`arm64`)**
> **Repository**: [`Wastoon/OmniEmbodiedAISimulation`](https://github.com/Wastoon/OmniEmbodiedAISimulation)
> **Scope**: 8 Verified Milestones · 15 Architecture Decision Records (ADR-001 ~ ADR-015) · 10 W&B Experiment Runs (Weeks 1–4)

![Executive Benchmark Overview](../assets/omni_benchmark_overview.png)

---

## 1. Evidence & Protocol Standards

To prevent cross-protocol distortion, every metric in this hub explicitly records its evaluation denominator, seed, simulator backend, and observability constraint:

| Evidence Tag | Definition |
| :--- | :--- |
| **`[Sim2Sim-Verified]`** | Zero-shot closed-loop policy rollout exported as ONNX (`opset 17`) from cloud GPU training and executed blindly on an independent physics engine (`MuJoCo 4.1.0` CPU on Apple Silicon or `mujoco_warp 4.1.0` GPU on V100). |
| **`[Controlled-Ablation]`** | Head-to-head comparison trained on the exact same demonstration dataset and evaluated on the exact same unseen environment seed (`seed=200`, `64` parallel envs) with **zero object 3D pose** in inference observations. |
| **`[Native-Benchmark]`** | Throughput, training convergence, or single-engine rollout telemetry logged directly on the training GPU (`Genesis 1.2.3`, `mujoco_warp 4.1.0`, or `ManiSkill 3.0.1`). |

---

## 2. Executive 8-Milestone Summary Matrix (Weeks 1–4)

| # | Week | Milestone & Domain | Engine & Algorithm Stack | Scale / Wall Time (V100) | Headline Verified Metric | Artifact / Commit |
| :-: | :-: | :--- | :--- | :--- | :--- | :--- |
| **M1** | W1 | **Unitree Go2 12-DoF** Quadruped Locomotion | `Genesis 1.2.3` + `rsl-rl 6.1.0` PPO (45D proprio → 12D) | `4,096` envs · `29.49M` steps · **`3m 10s`** (`167.9k` sps) | **`98.0%–98.9%`** Sim2Sim tracking (`4/4` cmds `500/500`); 3× ±45 N push **0 falls** `[Sim2Sim-Verified]` | `go2_policy.onnx` (`741 KB`) · `ade506c` |
| **M2** | W2 | **Unitree G1 12-DoF** Humanoid Bipedal Walk | `Genesis 1.2.3` Asymmetric AC (47D blind Actor / 50D Critic + 0.8s phase) | `4,096` envs · `58.98M` steps · **`11m 06s`** (`88.5k` sps) | **`1.7%`** cross-engine `vx` delta (`0.6 mm` `z` delta); 3× push (`+42/-42/45.3 N`) **`600/600`** `[Sim2Sim-Verified]` | `g1_policy.onnx` (`745 KB`) · `ade506c` |
| **M3** | W2 | **ManiSkill 3 `PickCube-v1`** Pure RGB-D Grasping | `ManiSkill 3` State-PPO Teacher → `128×128` RGB-D `SpatialSoftmax` Online DAgger | Teacher `8.6m` (`2.59M`) + DAgger `5.4m` (`76.8k` frames) | **`100.0% / 100.0%`** (`once/end`, 64 envs, zero cube pose; vs `14.1%` direct RGB-D PPO) `[Controlled-Ablation]` | `pickcube_rgbd_student.pt` (`1.1 MB`) · `ade506c` |
| **M4** | W3-P1 | **Unitree G1 23-DoF** Rough Terrain + **MuJoCo Warp** | `Genesis` Asymmetric AC (80D Actor / 108D `5×5` height Critic) + `mujoco_warp 4.1` | `4,096` envs · `68.81M` steps · **`19m 58s`** (`57.5k` sps) | **`465,723 sim-sps` (`1,060×` Warp speedup)**; `1,024/1,024` MJW Sim2Sim (`MAE 6.4 mm/s`); Mac rough **`0.9%`** gap, `r=-0.974` `[Sim2Sim-Verified]` | `g1_23dof_policy.onnx` (`816 KB`) · `7dd66d8` |
| **M5** | W3-P2 | **Multi-Task VLA** (`PickCube` + `PushCube`): **ACT vs DP** | `128×128` RGB-D + 29D proprio + Language; CVAE ACT (`β=10` + TE) vs FiLM `x0-DDIM-8` | `600` demos (`300`/task) · ACT `550.1 s` / DP `482.3 s` | **ACT `83.6%`** test avg (val **`89.1%`**, `7.27 ms/b64`, `4.9×` faster, `2.4×` smoother) vs DP `53.9%` (`Push 100%` / `Pick 7.8%`) `[Controlled-Ablation]` | `vla_train_act_vs_diffusion.py` · `0f0fd72` |
| **M6** | W4-A | **Pretrained VLM (`SigLIP-Base`) + PEFT LoRA** 3-Task VLA | `google/siglip-base-patch16-224` + **LoRA (`r=16`, `1.28%` ViT)** + Depth Stem + `σ=0.15` lang noise | `750` demos (`250`/task: Pick/Push/Pull) · `40` epochs | **`81.2%`** Seen (`+31.8 pp` vs Frozen `49.5%`) & **`80.2%`** Zero-Shot Unseen (`+32.3 pp`, **`98.7%` retention**) `[Controlled-Ablation]` | `vla_vlm_train_siglip_lora.py` · `5c7fa3b` |
| **M7** | W4-C | **`PickCube-v1` Precision Breakthrough** (`7.8% → 96.9%`) | Dual-Cam (`Base+Wrist`) `SpatialSoftmax` + 4-Step **Rectified Flow** + **Zero-Init Residual PPO** | Offline Flow `284 s` + Residual PPO **`372 s` (`6.2m`, `176k` steps)** | **`96.9% / 96.9%`** (`62/64`, **`12.4×`** vs W3 `7.8%`); jitter `0.498 → 0.136` (**`3.66×`** smoother), `‖Δa‖=0.057` `[Controlled-Ablation]` | `pickcube_dualcam_flow_residual.py` · `618f465` |
| **M8** | W4-B | **MuJoCo Warp 4.1 Native GPU PPO** 7-Step Staircase | Zero-copy `wp.to_torch` inside `mujoco_warp 4.1` (`89D` Actor / `117D` Critic, anti-yaw) | `2,048` envs · `88.47M` phys steps · **`20m 56s`** (`70.4k` sim-sps) | V100 **`88.3%`** summit (`1,809/2,048`); Mac **`8/10`** full 7-up/7-down (`10.1–11.7 m`); **`0.5%` (`3 mm/s`)** cross-engine gap `[Sim2Sim-Verified]` | `g1_23dof_stairs_mjwarp.onnx` (`834 KB`) · `bdcfdcd` |

---

## 3. Cross-Engine Locomotion Sim2Sim Fidelity Matrix

All cross-engine evaluations run the **exact same exported ONNX checkpoint** (`opset 17`, `float32`, zero retraining or fine-tuning).

### 3.1 Three-Engine & Same-Engine Fidelity Summary (`[Sim2Sim-Verified]`)

| Robot & Scenario | Train Engine (V100) | Eval Engine | Test Command / Perturbation | Survival / Completion | Steady `vx` (m/s) | Height `z` / `z-h` (m) | Cross-Engine Delta / Coordination |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Go2 12-DoF** Flat | Genesis 1.2.3 | Mac MuJoCo 4.1 | `(0.5, 0.0)` · `10 s` | `500 / 500` | `0.4899` | `0.3068` | **`98.0%`** cmd tracking (`4.79 m`) |
| **Go2 12-DoF** Flat | Genesis 1.2.3 | Mac MuJoCo 4.1 | `(0.8, 0.0)` · `10 s` | `500 / 500` | `0.7848` | `0.3042` | **`98.1%`** cmd tracking (`7.65 m`) |
| **Go2 12-DoF** Flat | Genesis 1.2.3 | Mac MuJoCo 4.1 | `(1.0, 0.0)` · `10 s` | `500 / 500` | `0.9886` | `0.2987` | **`98.9%`** cmd tracking (`9.58 m`) |
| **Go2 12-DoF** Turn | Genesis 1.2.3 | Mac MuJoCo 4.1 | `(0.6, 0.4 rad/s)` · `10 s` | `500 / 500` | `0.5842` | `0.3042` | **`97.4%`** tracking, smooth circle |
| **Go2 12-DoF** Push | Genesis 1.2.3 | Mac MuJoCo 4.1 | `(0.8, 0.0)` + 3× push (`+45/-45/(-35,+25) N`) | `12 s` (0 falls) | — | — | `9.07 m` walked, 100% recovery |
| **G1 12-DoF** Flat (Ref) | Genesis 1.2.3 | Genesis 1.2.3 | `(0.7, 0.0)` · `6 s` | `300 / 300` | `0.7093` | `0.7825` | Same-engine baseline |
| **G1 12-DoF** Flat | Genesis 1.2.3 | Mac MuJoCo 4.1 | `(0.4, 0.0)` · `10 s` | `500 / 500` | `0.4506` | `0.7884` | `4.32 m` walked |
| **G1 12-DoF** Flat | Genesis 1.2.3 | Mac MuJoCo 4.1 | `(0.7, 0.0)` · `10 s` | `500 / 500` | **`0.7217`** | **`0.7819`** | **`1.7%`** `vx` delta · **`0.6 mm`** `z` delta (`6.81 m`) |
| **G1 12-DoF** Flat | Genesis 1.2.3 | Mac MuJoCo 4.1 | `(0.9, 0.0)` · `10 s` | `500 / 500` | `0.9321` | `0.7765` | `8.64 m` walked |
| **G1 12-DoF** Turn | Genesis 1.2.3 | Mac MuJoCo 4.1 | `(0.6, 0.4 rad/s)` · `10 s` | `500 / 500` | `0.6261` | `0.7834` | Smooth curved turn |
| **G1 12-DoF** Push | Genesis 1.2.3 | Mac MuJoCo 4.1 | `(0.7, 0.0)` + 3× push (`+42/-42/45.3 N`, `0.25 s`) | **`600 / 600`** | **`0.6912`** | `0.7803` (min `0.7484`) | **`98.7%`** tracking (`6.31 m`) |
| **G1 23-DoF** Rough (Ref) | Genesis 1.2.3 | Genesis 1.2.3 | `(0.7, 0.0)` · `4,096` envs | `100.0%` | `0.6840` | `0.7604` | Arm swing amp `0.1584 rad` (`96.7%` coord) |
| **G1 23-DoF** Parallel | Genesis 1.2.3 | **V100 MuJoCo Warp 4.1** | Sweep `0.40→0.90 m/s` · `1,024` worlds (`8 s` in `17.99 s`) | **`1,024 / 1,024`** | **MAE `0.0064`** | `0.7623` | **`6.4 mm/s`** MAE across 1,024 worlds |
| **G1 23-DoF** Rough | Genesis 1.2.3 | Mac MuJoCo 4.1 (`hfield`) | `(0.7, 0.0)` · `10 s` | `500 / 500` | **`0.6777`** | `0.7590` | **`0.9%`** `vx` delta vs Genesis · `r = -0.9886` |
| **G1 23-DoF** Rough | Genesis 1.2.3 | Mac MuJoCo 4.1 (`hfield`) | `(0.9, 0.0)` · `10 s` | `500 / 500` | **`0.8898`** | `0.7529` | **`98.9%`** cmd tracking · `r = -0.9926` |
| **G1 23-DoF** Rough Turn | Genesis 1.2.3 | Mac MuJoCo 4.1 (`hfield`) | `(0.6, 0.4 rad/s)` · `10 s` | `500 / 500` | `0.5746` | `0.7626` | `r = -0.9890` |
| **G1 23-DoF** Flat | Genesis 1.2.3 | Mac MuJoCo 4.1 | `(0.7, 0.0)` · `10 s` | `500 / 500` | **`0.6933`** | `0.7607` | **`99.0%`** cmd tracking · `r = -0.9907` |
| **G1 23-DoF** Rough+Push | Genesis 1.2.3 | Mac MuJoCo 4.1 (`hfield`) | `(0.75, 0.0)` + 3× push (`+45/-45/48 N`) · `12 s` | **`600 / 600`** | `0.6473` | `0.7552` | `8.02 cm` hill span, `6.99 m`, **`r = -0.9743`** |
| **G1 23-DoF** 7-Stairs | **MuJoCo Warp 4.1** | **V100 MuJoCo Warp 4.1** | `(0.7, 0.0)` · `2,048` worlds · `14 s` | `86.5%` surv / **`88.3%` summit** (`1,809/2,048`) | `0.5579` | Peak `+29.1 cm` avg (cap `+31.5 cm`) | `83.2k sim-sps` eval (`70.4k` train) |
| **G1 23-DoF** 7-Stairs | **MuJoCo Warp 4.1** | **Mac MuJoCo 4.1** | `10` starts `x0 ∈ [-0.20, +0.52]` · `19 s` | **`8/10`** surv, **`8/10`** summit, **`8/10` full traverse (`>9.1 m`)** | **`0.561`** | Rep peak `1.1115 m` (`max_x=10.37 m`) | **`0.5%` (`3 mm/s`)** delta vs V100 · **`r = -0.9735`** |

### 3.2 V100 Physics Engine Throughput Comparison (`[Native-Benchmark]`)

| Engine & Configuration (Single Tesla V100-SXM2-32GB) | Parallel Worlds | Control Throughput | Physics Throughput | Key Engineering Enabler |
| :--- | :---: | :---: | :---: | :--- |
| Genesis 1.2.3 — Unitree Go2 12-DoF (PPO train) | `4,096` | `167,914 env-steps/s` (peak) | — | Flat plane, 12-DoF URDF |
| Genesis 1.2.3 — Unitree G1 12-DoF (PPO train) | `4,096` | `88,498 env-steps/s` (avg) | — | 12-DoF bipedal MJCF |
| Genesis 1.2.3 — Unitree G1 23-DoF Rough (PPO train) | `4,096` | `57,465 env-steps/s` (avg) | — | 23-DoF + `241×241` analytical terrain |
| MuJoCo Warp 4.1 — Raw Official `g1_23dof.xml` (unoptimized) | `4,096` | `110 ctrl-steps/s` | **`439 sim-steps/s`** | Bottlenecked by duplicate STL mesh CCD |
| **MuJoCo Warp 4.1 — Cleaned `g1_23dof.xml`** (bench) | `4,096` | **`116,431 ctrl-steps/s`** | **`465,723 sim-steps/s`** | **1,060× speedup** via STL stripping + per-world `nconmax=24, njmax=64` |
| MuJoCo Warp 4.1 — Native GPU PPO on 12-Box 7-Step Stairs | `2,048` | `17,602 ctrl-steps/s` (train) | `70,408` train / `83,162` eval | Zero-copy `wp.to_torch` + `njmax=64` Cholesky sweet spot |

---

## 4. Visual Manipulation & VLA Progression Benchmarks (`[Controlled-Ablation]`)

All visual policies below operate under **strict zero-object-pose observability** at inference (only RGB-D images, 29D robot proprioception, and—for multi-task VLA—language instructions; no ground-truth cube 3D position or orientation). All unseen evaluations run on `64` parallel environments (`control_mode=pd_ee_delta_pos`, `seed=200`).

### 4.1 `PickCube-v1` Single-Task Precision Evolution (Online RL / DAgger vs Offline / Hybrid)

| Track & Stage | Observation & Policy Paradigm | V100 Wall Time | Eval `success_once` | Eval `success_at_end` | Eval Return | Action Jitter `L2` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **W2 Baseline**: Direct RGB-D PPO (`1.6M` steps) | Single `64×64` Base RGB-D + 29D proprio | `750.8 s` (`12.5m`) | `14.06%` | `0.0%` | `20.26` | — |
| **W2 Stage 1**: Privileged State Teacher PPO (Oracle Ref) | `42D` privileged state (includes cube pose) | `516.0 s` (`8.6m`) | `100.0%` | `100.0%` | `43.02` | — |
| **W2 Stage 2**: Online DAgger `SpatialSoftmax` Student (`12` rounds / `76.8k` frames) | Single `128×128` Base RGB-D + 29D proprio (Teacher discarded) | `322.2 s` (`5.4m`) | **`100.0%`** | **`100.0%`** | **`42.91`** | — |
| **W3 Offline**: Multi-Task Diffusion Policy (`300` demos/task) | Single `128×128` Base RGB-D + 29D + Lang (`DDIM-8`) | `482.3 s` (`8.0m`) | `7.8%` (val `14.1%`) | `7.8%` | `8.34` | `0.4975` |
| **W3 Offline**: Multi-Task ACT (`300` demos/task) | Single `128×128` Base RGB-D + 29D + Lang (`β=10` + TE) | `550.1 s` (`9.2m`) | `67.2%` (val `79.7%`) | `67.2%` | `31.00` | `0.2045` |
| **W4 Stage C2-A**: Dual-Cam Diffusion Policy | **Base + Wrist `128×128` RGB-D** + `SpatialSoftmax` + `x0-DDIM-8` | `284 s` (`4.7m`) | **`75.0%`** (val `84.4%`, **`9.6×`**) | `73.4%` | `33.43` | `0.4050` |
| **W4 Stage C2-B**: Dual-Cam Rectified Flow Matching | **Base + Wrist `128×128` RGB-D** + `ODE-4 (z0=0)` + TE | `284 s` (`4.7m`) | **`73.4%`** | **`73.4%`** | `32.54` | **`0.1654`** (`2.45×` smoother) |
| **W4 Stage C3**: Frozen Flow + **Online Residual PPO** (`176k` steps) | Frozen Dual-Cam Flow Prior + Zero-Init Asymmetric Residual PPO | **`372 s` (`6.2m`)** | **`96.9%`** (`62/64`, **`12.4×`**) | **`96.9%`** | **`41.59`** | **`0.1360`** (`‖Δa‖=0.057`) |

> **Protocol Boundary Note**: Online DAgger (`100.0%`) queries a privileged state oracle interactively during training (online distillation), whereas Stages W3–W4 C2-B learn purely from offline demonstration datasets, and Stage C3 (`96.9%`) achieves near-oracle precision using only `176k` steps (`6.2 min`) of standard online RL fine-tuning without any online oracle teacher!

### 4.2 Week 3 Multi-Task VLA Head-to-Head (`PickCube-v1` + `PushCube-v1`, `600` Demos)

| Model (`128×128` RGB-D + 29D Proprio + Language, `80` epochs / `12k` steps) | Params | V100 Time | `PickCube` Val / Test | `PushCube` Val / Test | 2-Task Avg Val / Test | 2×2 Video (`seed=300..302`) | Batch-64 Latency | Action Jitter `L2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multi-Task ACT** (`CVAE β=10` + Transformer + TE) | `4.61M` | `550.1 s` | **`79.7%` / `67.2%`** | `98.4%` / **`100.0%`** | **`89.1%` / `83.6%`** | **`6/6` (Pick 3/3, Push 3/3)** | **`7.27 ms`** (`4.9×` faster) | **`0.2045`** (`2.4×` smoother) |
| Multi-Task Diffusion Policy (`FiLM 1D-UNet` + `x0-DDIM-8` + EMA) | `3.45M` | `482.3 s` | `14.1%` / `7.8%` | **`100.0%`** / **`100.0%`** (`98.4%` end) | `56.2%` / `53.9%` | `3/6` (Pick 0/3, Push 3/3) | `35.66 ms` | `0.4975` |

### 4.3 Week 4 Pretrained VLM (`SigLIP-Base`) + PEFT LoRA 3-Task VLA (`750` Demos)

Trained on `5` Seen templates/task and evaluated on `seed=200` (`64` envs/task) under both **Seen** and **Zero-Shot Unseen** (zero lexical overlap paraphrase) instructions:

| Model (`google/siglip-base-patch16-224` + Depth Stem + `σ=0.15` Lang Noise) | Prompt Regime | `PickCube-v1` | `PushCube-v1` | `PullCube-v1` | **3-Task Avg** | Delta vs Frozen | Action Jitter `L2` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen SigLIP VLA (`0%` ViT tuned, `4.90M` head) | Seen | `6.2%` | `45.3%` | `96.9%` | `49.5%` | — | `0.1028` |
| Frozen SigLIP VLA | Zero-Shot Unseen | `6.2%` | `37.5%` | `100.0%` | `47.9%` | — | `0.1241` |
| **SigLIP + PEFT LoRA** (`r=16, α=32`, `1.20M` = `1.28%` ViT) | **Seen** | **`45.3%`** (`7.3×`) | **`100.0%`** | **`98.4%`** | **`81.2%`** | **`+31.8 pp`** | **`0.0996`** |
| **SigLIP + PEFT LoRA** (`r=16, α=32`, `1.20M` = `1.28%` ViT) | **Zero-Shot Unseen** | **`43.8%`** (`7.0×`) | **`98.4%`** | **`98.4%`** | **`80.2%`** | **`+32.3 pp`** (**`98.7%` retention**) | **`0.1002`** |

---

## 5. Complete Weights & Biases Experiment Ledger (All 10 Runs, Weeks 2–4)

Project: **`OmniEmbodiedAISimulation`** (per ADR-010, cloud V100 training nodes record losslessly via `--wandb_mode offline` and relay to W&B via `wandb sync` from a connected host).

| # | Week | Milestone | W&B Run ID / Name | Primary Script | Key Logged Artifacts & Telemetry | Archive / Sync Status |
| :-: | :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | W2 | M2: G1 12-DoF Walk | `unitree-g1-12dof-genesis-sim2sim` | `train/g1_train.py` | 600-iter PPO losses, gait rewards, `g1_policy.onnx` Sim2Sim metrics | `artifacts/week2_wandb_offline_runs.tar.gz` |
| **2** | W2 | M3: PickCube RGB-D DAgger | `maniskill3-pickcube-rgbd-dagger` | `manipulation/pickcube_rgbd_dagger.py` | Teacher PPO + 12-round DAgger curves, 128×128 RGB-D snapshots, eval MP4 | `artifacts/week2_wandb_offline_runs.tar.gz` |
| **3** | W3-P1 | M4: G1 23-DoF Rough Train | `e3f8dqm6` | `train/g1_23dof_train.py` | 700-iter Asymmetric AC (`57.68` reward, `96.7%` arm swing coord) | `artifacts/week3_g1_23dof_wandb_runs.tar.gz` |
| **4** | W3-P1 | M4: G1 23-DoF MJWarp & Sim2Sim | `zk5ihqpw` | `sim/g1_23dof_mujoco_warp_eval.py` | 64–4,096 scaling (`465.7k` sps), 1,024-world Sim2Sim, Mac push media | `artifacts/week3_g1_23dof_wandb_runs.tar.gz` |
| **5** | W3-P2 | M5: Stage 1 Dual-Task Experts | `nwb1hgok` (`maniskill3-vla-stage1-multitask-experts`) | `manipulation/vla_collect_multitask_demos.py` | Pick (`96.9%`) & Push (`100%`) PPO experts + 600 RGB-D demos | Synced online (`wastoon/OmniEmbodiedAISimulation`) |
| **6** | W3-P2 | M5: Stage 2 ACT vs Diffusion | `mkxnj63j` (`maniskill3-vla-multitask-act-vs-diffusion`) | `manipulation/vla_train_act_vs_diffusion.py` | ACT (`83.6%`) vs DP (`53.9%`) curves, DDIM trajectories, 2×2 MP4 | Synced online (`wastoon/OmniEmbodiedAISimulation`) |
| **7** | W4-A | M6: Stage 1 3-Task Experts | `2v9s4i3c` *(W4 offline set)* | `manipulation/vla_vlm_collect_3task_demos.py` | Pick/Push/Pull PPO experts + 750 RGB-D demos (`week4-dirA-stage1-3task-experts-demos`) | `artifacts/week4_wandb_offline_runs.tar.gz` |
| **8** | W4-A | M6: Stage 2 SigLIP + LoRA VLA | `oxlmtbpl` *(W4 offline set)* | `manipulation/vla_vlm_train_siglip_lora.py` | Frozen vs LoRA 3-task Seen/Unseen dashboards, 3×2 MP4 (`week4-dirA-siglip-lora-3task-vla`) | `artifacts/week4_wandb_offline_runs.tar.gz` |
| **9** | W4-C | M7: Dual-Cam Flow + Residual RL | `6hjtsb7b` *(W4 offline set)* | `manipulation/pickcube_dualcam_flow_residual.py` | Dual-Cam DP (`75.0%`) → Flow (`73.4%`) → Residual PPO (`96.9%`), 3-panel MP4 | `artifacts/week4_wandb_offline_runs.tar.gz` |
| **10** | W4-B | M8: MJWarp Native GPU PPO Stairs | `l8gr9ya4` *(W4 offline set)* | `train/g1_23dof_mjwarp_stairs_train.py` | 2,048-world native GPU PPO (`88.3%` summit, `70.4k` sim-sps, `week4-dirB-g1-23dof-mjwarp-stairs`) | `artifacts/week4_wandb_offline_runs.tar.gz` |

> **Note on Week 4 Run IDs**: All 4 Week 4 offline runs (`2v9s4i3c`, `oxlmtbpl`, `6hjtsb7b`, `l8gr9ya4`) are bundled in `artifacts/week4_wandb_offline_runs.tar.gz` (`2.1 MB`); run `tar -xzf artifacts/week4_wandb_offline_runs.tar.gz && wandb sync wandb/offline-run-*` from any connected machine to publish directly to W&B.

---

## 6. Reproducible CLI Quickstart Recipes

Every script path and CLI flag below has been verified directly against the repository source code (`train/`, `sim/`, `manipulation/`, `configs/`).

### 6.1 Environment Setup & Robot Assets

```bash
# 1. Cloud GPU Training Environment (Linux x86_64, Tesla V100 CUDA 12.4 / Ampere+)
conda create -n embodied-v100 python=3.11 -y
conda activate embodied-v100
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124
pip install -r configs/requirements-v100.txt

# Required for headless ManiSkill 3 / SAPIEN Vulkan + EGL rendering:
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export PYOPENGL_PLATFORM=egl

# 2. Local macOS Apple Silicon Verification Environment (native arm64, avoids Rosetta)
CONDA_SUBDIR=osx-arm64 conda create -n embodied-mac python=3.11 -y
conda activate embodied-mac
conda config --env --set subdir osx-arm64
pip install -r configs/requirements-mac-arm64.txt

# 3. Fetch Official Unitree G1 12-DoF & 23-DoF MJCF + STL Meshes
bash scripts/download_g1_assets.sh assets_robots/g1_description
```

### 6.2 Locomotion & Cross-Engine Sim2Sim Recipes (M1, M2, M4, M8)

```bash
# [M1] Unitree Go2 12-DoF: Train on V100 -> Interactive 3D Push Test on Mac
python train/go2_train.py \
    --num_envs 4096 --max_iterations 300 --log_dir logs/go2_walk_4096 --wandb_mode offline
mjpython sim/go2_sim2sim_mujoco.py \
    --onnx checkpoints/go2_policy.onnx --cmd_vx 0.8 --duration_s 20.0 --viewer

# [M2] Unitree G1 12-DoF: Train on V100 -> Mac Sim2Sim & Push Showcase
python train/g1_train.py \
    --mjcf assets_robots/g1_description/g1_12dof.xml \
    --num_envs 4096 --max_iterations 600 --log_dir logs/g1_walk_4096 --wandb_mode offline
mjpython sim/g1_sim2sim_mujoco.py \
    --mjcf assets_robots/g1_description/g1_12dof.xml \
    --onnx checkpoints/g1_policy.onnx --cmd_vx 0.7 --duration_s 20.0 --viewer
python sim/render_g1_showcase.py \
    --mjcf assets_robots/g1_description/g1_12dof.xml \
    --onnx checkpoints/g1_policy.onnx --out_dir assets --cmd_vx 0.7 --duration_s 12.0

# [M4] Unitree G1 23-DoF Rough Terrain + MuJoCo Warp 4.1 1,060x Benchmark + Mac Eval
python train/g1_23dof_train.py \
    --mjcf assets_robots/g1_description/g1_23dof.xml \
    --num_envs 4096 --max_iterations 700 --rough_scale 1.0 \
    --log_dir logs/g1_23dof_rough_4096 --wandb_mode offline
python sim/g1_23dof_mujoco_warp_eval.py \
    --mjcf assets_robots/g1_description/g1_23dof.xml \
    --onnx checkpoints/g1_23dof_policy.onnx --eval_worlds 1024 --eval_steps 400 --out_dir assets
mjpython sim/g1_23dof_sim2sim_mujoco.py \
    --mjcf assets_robots/g1_description/g1_23dof.xml \
    --onnx checkpoints/g1_23dof_policy.onnx --terrain rough --cmd_vx 0.75 --duration_s 20.0 --viewer

# [M8] Native MuJoCo Warp 4.1 GPU PPO 7-Step Staircase -> Zero-Gap Mac Eval
python train/g1_23dof_mjwarp_stairs_train.py \
    --mjcf assets_robots/g1_description/g1_23dof.xml \
    --num_envs 2048 --max_iterations 450 \
    --out_dir logs/dirB_mjwarp_stairs --wandb_mode offline
python sim/g1_23dof_mjwarp_stairs_sim.py \
    --mjcf assets_robots/g1_description/g1_23dof.xml \
    --onnx checkpoints/g1_23dof_stairs_mjwarp.onnx \
    --cmd_vx 0.70 --start_x -0.20 --duration_s 19.0 --out_dir assets
```

### 6.3 Visual Manipulation & VLA Recipes (M3, M5, M6, M7)

```bash
# [M3] ManiSkill 3 PickCube-v1: Direct RGB-D PPO Baseline vs Teacher-Student Online DAgger (100%)
python manipulation/pickcube_rgbd_ppo.py \
    --env_id PickCube-v1 --control_mode pd_ee_delta_pos \
    --num_envs 256 --total_timesteps 1600000 --img_size 64 --out_dir logs/pickcube_rgbd_ppo
python manipulation/pickcube_rgbd_dagger.py \
    --env_id PickCube-v1 --control_mode pd_ee_delta_pos \
    --teacher_envs 512 --teacher_steps 2600000 \
    --img_size 128 --dagger_envs 128 --dagger_rounds 12 \
    --out_dir logs/maniskill_pickcube_rgbd --wandb_mode offline

# [M5] Multi-Task VLA (PickCube + PushCube): 600 Demos -> ACT vs Diffusion Policy
python manipulation/vla_collect_multitask_demos.py \
    --demos_per_task 300 --img_size 128 --out_dir logs/vla_multitask_demos --wandb_mode offline
python manipulation/vla_train_act_vs_diffusion.py \
    --dataset logs/vla_multitask_demos/multitask_rgbd_demos.pt \
    --epochs 80 --steps_per_epoch 150 --batch_size 128 \
    --chunk_size 4 --ddim_steps 8 --out_dir logs/vla_act_vs_diffusion --wandb_mode offline

# [M6] Pretrained SigLIP-Base + PEFT LoRA 3-Task VLA (Pick/Push/Pull, Zero-Shot Unseen Prompts)
python manipulation/vla_vlm_collect_3task_demos.py \
    --demos_per_task 250 --img_size 128 --out_dir logs/vla_3task_demos --wandb_mode offline
python manipulation/vla_vlm_train_siglip_lora.py \
    --dataset logs/vla_3task_demos/multitask_3task_rgbd_demos.pt \
    --siglip_dir google/siglip-base-patch16-224 \
    --epochs 40 --steps_per_epoch 150 --batch_size 64 \
    --chunk_size 4 --beta_kl 10.0 --lang_noise_std 0.15 \
    --out_dir logs/dirA_siglip_lora --wandb_mode offline

# [M7] Dual-Camera (Base + Wrist) Diffusion / Rectified Flow + Zero-Init Online Residual PPO (96.9%)
python manipulation/pickcube_dualcam_flow_residual.py \
    --expert_ckpt logs/vla_3task_demos/expert_pickcube.pt \
    --target_demos 350 --offline_epochs 60 --steps_per_epoch 120 \
    --residual_iters 55 --out_dir logs/dirC_dualcam_flow_residual --wandb_mode offline
```

---

## 7. Quantified Pitfalls Overview

![6 Critical Engineering Pitfalls & Impact](../assets/omni_pitfalls_impact.png)

For deep-dive root-cause physics/ML analysis, Mermaid architecture blueprints, and the full Claim-to-Commit Evidence Traceability Ledger, see [`EMBODIED_AI_FULLSTACK_TECH_SHARING.md`](EMBODIED_AI_FULLSTACK_TECH_SHARING.md).
