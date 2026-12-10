# 单卡 V100 + Mac 四周打通具身智能全栈仿真与 VLA：8 大里程碑实证复盘与 6 大致命排坑实录

> **项目仓库**：[`OmniEmbodiedAISimulation`](https://github.com/Wastoon/OmniEmbodiedAISimulation)
> **硬件配置**：云端单卡 **NVIDIA Tesla V100-SXM2-32GB**（Volta `sm_70`，CUDA 12.4，无 RT Cores / 无原生 BF16） + 本地 **macOS Apple Silicon (`arm64`)**
> **交付周期**：Weeks 1–4（8 大里程碑全闭环 · 15 项架构决策 ADR-001 ~ ADR-015 · 10 组 W&B 完整实验追踪）
> **配套基准文档**：[`BENCHMARK.md`](BENCHMARK.md)

---

## 0. 证据分级与实证口径声明

为避免技术分享中出现“跨验证集乱比”“口头报喜不报忧”或“脱离分母谈指标”，本文所有数据与结论严格执行三级实证标注，全部数值均逐字溯源至代码仓提交记录与实验日志，**零虚构、零凑整**：

| 证据标签 | 口径说明 |
| :--- | :--- |
| **`[跨引擎实证]`** | 云端 GPU 训出策略并导出 `ONNX (opset 17)`，**零微调、零重训**，直接迁入独立物理引擎（本地 Apple Silicon 原生 `MuJoCo 4.1.0` 或云端 `mujoco_warp 4.1.0`）执行闭环盲测。 |
| **`[受控离线消融]`** | 同源演示数据集、同一未见测试种子（`seed=200`，`64` 并发环境）、推理期**严格零物体 3D 位姿特权**条件下的受控对比实验。 |
| **`[原生压测实测]`** | 在单卡 Tesla V100-SXM2-32GB 上直接实测的物理吞吐（`sim-steps/s` / `env-steps/s`）、训练收敛曲线与端到端耗时。 |

---

## 1. 为什么是“单卡 V100 + Mac”？硬件约束倒逼出的最优全栈工具链

在具身智能圈子里，新手第一反应往往是“先装一套 Isaac Sim / Isaac Lab 再说”。但如果我们手里只有一张服役多年的 **Tesla V100 32GB（Volta 架构，`sm_70`）** 和一台 **Apple Silicon Mac**，硬上重型光追栈只会寸步难行——**硬件的刚性约束反而逼出了更轻、更快、跨平台保真度更高的混合架构（ADR-001 ~ ADR-006）**：

1. **为什么否决 Isaac Sim / Isaac Lab 与 `mujoco-warp[optix]`（ADR-001）**：Omniverse / Isaac Sim 以及 OptiX 光线追踪后端强依赖硬件 RT Cores（`sm ≥ 7.5`），Volta `sm_70` 无 RT Cores 会直接初始化失败。我们果断在单一隔离环境 `embodied-v100` 中收敛为 **`Genesis 1.2.3 + MuJoCo Warp 4.1.0 + ManiSkill 3.0.1 + RSL-RL 6.1.0`** 主栈，全部原生运行于 `sm_70`！
2. **为什么否决 macOS `jax-metal` 跑 MJX（ADR-002 / ADR-005）**：`jax-metal` 缺失 MJX 所需关键 XLA 算子，极易报 `XlaRuntimeError`。本地 Mac 通过 `CONDA_SUBDIR=osx-arm64` 锁死原生 `arm64` 环境（避开 Rosetta `x86_64`），专注承担代码开发、Genesis Metal 调试与 **原生 `MuJoCo 4.1.0` + `ONNXRuntime` 零样本 Sim2Sim 3D 交互盲测**（支持 `Ctrl + 右键拖动` 实时推搡机器人）。
3. **Volta `sm_70` 精密锁版铁律（ADR-003 / ADR-006 / ADR-010）**：
   - 混合精度强制 **`torch.float16`（AMP）**，严禁 `bf16`；
   - 锁定 **`torch==2.6.0+cu124`** 保留 `sm_70` 支持，锁定 **`warp-lang==1.15.0`** 匹配 CUDA 12.4 驱动（`warp-lang==1.20.0` 强依赖 Driver ≥ 13.0）；
   - 固化 `VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json` 与 `PYOPENGL_PLATFORM=egl` 支撑 ManiSkill 3 无头 GPU 渲染；
   - 针对云端出网受限环境，全脚本统一支持 `--wandb_mode offline` 无损落盘，拉回本地终端一键 `wandb sync` 同步实验面板。

### 图 1：云端 V100 ↔ 本地 Mac 混合工具链与双引擎 Sim2Sim 闭环架构

```mermaid
flowchart LR
    subgraph Cloud["Cloud Tesla V100-SXM2-32GB (CUDA 12.4 / FP16)"]
        direction TB
        G["Genesis 1.2.3\n4,096 Parallel Envs\n(Go2 / G1 12-DoF / G1 23-DoF Rough)"]
        MW["MuJoCo Warp 4.1.0\nZero-Copy wp.to_torch\n(465.7k sim-sps / 7-Step Stairs PPO)"]
        MS["ManiSkill 3.0.1 + SAPIEN\nHeadless Vulkan/EGL RGB-D\n(DAgger / ACT / SigLIP+LoRA / Flow+RL)"]
        WB_OFF["W&B Offline Archive\n(10 Runs Lossless Telemetry)"]
        G --> ONNX["ONNX Export (opset 17)\nwith torch.device('cpu')"]
        MW --> ONNX
        G --> WB_OFF
        MW --> WB_OFF
        MS --> WB_OFF
    end

    subgraph Bridge["Zero-Fine-Tuning Transfer"]
        SCP["Lightweight Checkpoint Relay\n(741 KB - 834 KB ONNX / .pt)"]
    end

    subgraph Local["Local macOS Apple Silicon (arm64 Native)"]
        direction TB
        MJ["Native MuJoCo 4.1.0 + ONNXRuntime\nZero-Shot Cross-Engine Sim2Sim\n(0.5% - 1.7% Velocity Gap)"]
        PUSH["Interactive 3D Viewer (mjpython)\n3x Pelvis Push + Terrain & Stairs Eval"]
        WB_SYNC["W&B Online Sync\n(Metrics / RGB-D / MP4)"]
        MJ --> PUSH
    end

    ONNX --> SCP --> MJ
    WB_OFF -. "tar.gz -> wandb sync" .-> WB_SYNC
```

---

## 2. 四周 8 大里程碑全景总览

我们在 4 周内沿着 **运动控制（Locomotion）** 与 **视觉操作 / VLA（Visual Manipulation）** 两条主线齐头并进，每一周都要求“跑通训练 → 严格消融 / 跨引擎盲测 → 产出高清视频与量化遥测”：

![OmniEmbodiedAISimulation Weeks 1-4 Executive Benchmark Overview](../assets/omni_benchmark_overview.png)

| 里程碑 | 周期 | 核心任务与技术突破 | 关键实证指标 | 证据级别 |
| :---: | :---: | :--- | :--- | :---: |
| **M1** | W1 | **Unitree Go2 12-DoF** 四足行走与跨引擎 Sim2Sim | V100 `3m 10s`（`167.9k env-sps`）；Mac MuJoCo 4/4 指令 `500/500` 存活、**`98.0%–98.9%`** 跟踪、3× ±45 N 推搡 **0 摔倒** | `[跨引擎实证]` |
| **M2** | W2 | **Unitree G1 12-DoF** 人形双足非对称 AC 行走 | `47D` 盲态 Actor / `50D` Critic + `0.8 s` 相位时钟；Mac 一次零样本迁移 `vx` 差 **`1.7%`**、`z` 差 **`0.6 mm`**，3× 推搡 **`600/600`** | `[跨引擎实证]` |
| **M3** | W2 | **ManiSkill 3 `PickCube-v1`** 纯 RGB-D 视觉抓取 | State Teacher → `128×128` RGB-D `SpatialSoftmax` Online DAgger；零方块位姿 64 并发 **`100.0% / 100.0%`**（vs 直训 PPO `14.1%`） | `[受控离线消融]` |
| **M4** | W3-P1 | **全身 23-DoF G1** 复杂起伏地形 + **MuJoCo Warp 1,060×** | `80D` 盲态 Actor / `108D` 含 `5×5` 地形扫描 Critic；剥离重复 STL 后 Warp 达 **`465,723 sim-sps`（`1,060×`）**；1,024 并发全存活（MAE `6.4 mm/s`）；Mac 起伏地形差 **`0.9%`**、摆臂 **`r=-0.974`** | `[跨引擎实证]` |
| **M5** | W3-P2 | **多任务 VLA（ACT vs Diffusion Policy）** 同场对比 | 600 条 RGB-D 演示（`PickCube+PushCube`）；**ACT 未见均值 `83.6%`**（验证 **`89.1%`**，`7.27 ms/b64` 快 `4.9×`、平滑 `2.4×`）vs DP `53.9%`（`Push 100%` / `Pick 7.8%`） | `[受控离线消融]` |
| **M6** | W4-A | **预训练 VLM（`SigLIP-Base`）+ PEFT LoRA** 3 任务 VLA | `750` 条演示（Pick/Push/Pull），仅微调 **`1.28%` ViT（LoRA `r=16`）**；均值由 Frozen `49.5%` 跃升至 **`81.2%`（Seen）** 与 **`80.2%`（Zero-Shot Unseen，保持率 `98.7%`）** | `[受控离线消融]` |
| **M7** | W4-C | **`PickCube-v1` 精密抓取攻坚（`7.8% → 96.9%`）** | 双相机（Base+Wrist）`SpatialSoftmax`（`75.0%`）→ 4 步 ODE Flow Matching（抖动降 `2.45×`）→ 零初始化在线 Residual PPO（`176k` 步 / `6.2 min`）飙升至 **`96.9% / 96.9%`（`12.4×`）** | `[受控离线消融]` |
| **M8** | W4-B | **MuJoCo Warp 4.1 原生 GPU PPO** 7 级上/下楼梯 | 摆脱 Genesis，直接 `wp.to_torch` 原生训 `2,048` 并发（`70.4k sim-sps`，`20m 56s`）；V100 **`88.3%`** 登顶 `+31.5 cm`；Mac **`8/10`** 全程通关 `10.1–11.7 m`，两引擎速度差仅 **`0.5%`（`3 mm/s`）** | `[跨引擎实证]` |

### 图 2：视觉操作与 VLA 策略五代演进路径（全部推理期零物体 3D 位姿）

```mermaid
flowchart TD
    S0["Gen 0: Direct RGB-D PPO (W2)\n64x64 Base Cam, 1.6M steps\nPickCube: 14.1% once / 0.0% end"]
    S1["Gen 1: Privileged Teacher -> Online DAgger (W2)\n128x128 Base RGB-D + SpatialSoftmax (12 rounds)\nPickCube: 100.0% / 100.0% (Online Oracle Ceiling)"]
    S2A["Gen 2A: Multi-Task ACT (W3-P2)\nCVAE (beta_kl=10) + Transformer + TE + RandomShift\nPick 67.2% | Push 100.0% | Avg 83.6% (Val 89.1%)"]
    S2B["Gen 2B: Multi-Task Diffusion Policy (W3-P2)\nSingle Base Cam + FiLM 1D-UNet + x0-DDIM-8\nPick 7.8% (Bottleneck!) | Push 100.0% | Jitter 0.498"]
    S3["Gen 3: Pretrained SigLIP-Base + PEFT LoRA (W4-A)\n1.28% ViT LoRA (r=16) + Depth Stem + Lang Noise (sigma=0.15)\n3-Task Avg: 49.5% -> 81.2% Seen / 80.2% Zero-Shot Unseen (98.7% Ret)"]
    S4A["Gen 4A: Dual-Cam Diffusion (W4-C)\nBase + Wrist RGB-D + SpatialSoftmax\nPickCube: 7.8% -> 75.0% (9.6x Jump, Jitter 0.405)"]
    S4B["Gen 4B: Dual-Cam Rectified Flow (W4-C)\n4-Step Euler ODE (z0=0) + Temporal Ensembling\nPickCube: 73.4% / 73.4% | Jitter 0.165 (2.45x Smoother)"]
    S5["Gen 5: Frozen Flow + Zero-Init Residual PPO (W4-C)\n176k Online Steps (6.2 min), ||dA|| = 0.057\nPickCube: 96.9% / 96.9% (12.4x!) | Jitter 0.136"]

    S0 -->|"Solve exploration\nvia online teacher"| S1
    S1 -->|"Remove online oracle\n-> 600 offline demos"| S2A
    S1 -->|"Compare generative\ndenoising baseline"| S2B
    S2A -->|"Scale to 3 tasks +\nPretrained VLM + Zero-Shot Lang"| S3
    S2B -->|"Fix wrist occlusion\nvia panda_wristcam"| S4A
    S4A -->|"Eliminate DDIM\nsampling jitter"| S4B
    S4B -->|"Fix offline covariate shift\nwithout forgetting prior"| S5
```

---

## 3. 六大硬核排坑实录：从“离奇翻车”到第一性原理根治

论文里很少写自己怎么翻车，但真正拉开工程差距的，恰恰是那些藏在物理引擎默认参数、XML 碰撞体、概率潜变量与奖励函数缝隙里的致命暗坑。下面这张总览图用**各维度原生真实物理/任务指标**（杜绝跨口径失真）呈现了四周最具代表性的 6 大突破：

![6 Critical Engineering Pitfalls & Quantified Before-vs-After Impact](../assets/omni_pitfalls_impact.png)

---

### 坑 #1：`armature=0.10` 静默缺失引发 Go2 跨引擎 Sim2Sim 0.24 秒空中崩塌（Week 1 · ADR-007）

- **翻车现场**：在云端 Genesis 里训出 Go2 四足策略（4,096 并发仅 `3m 10s`，平均存活 `1000/1000` 满 20 秒），兴冲冲导出 `go2_policy.onnx` 丢进本地 Mac 原生 MuJoCo 4.1.0 盲测——结果机器狗刚落到 **第 12 步（`0.24 秒`）** 就四脚抽搐、凌空翻车！
- **费曼式根因诊断**：把同一组动作喂给两个引擎逐帧比对，发现短短 `0.02 秒` 内 MuJoCo 的小腿关节角位移竟然是 Genesis 的 **6 倍**！顺藤摸瓜查底层物理属性，挖出两个被静默隐藏的引擎默认差异：
  1. **隐式转子惯量（`armature`）差异**：真实电机的转子经过减速箱折算到关节侧的等效惯量为 $I_{\text{eff}} = I_{\text{link}} + N^2 I_{\text{rotor}}$。Genesis 加载 URDF 时会**静默给每个关节注入默认 `armature = 0.10 kg·m²`**，而 MuJoCo 默认 `armature = 0.0`——对于质量轻盈的 Go2 小腿连杆，等效惯量相差高达 **20 倍**！
  2. **PD 积分器稳定性差异**：Genesis `control_dofs_position` 底层是隐式 PD，而 MuJoCo 若在零 `armature` 小惯量连杆上使用显式欧拉 PD，同样刚度 `Kp=20` 会瞬间激发出高频数值震荡。
- **量化修复与衍生铁律**：
  - 在 MuJoCo 端对齐 `armature=0.10` 并切换为 `mjINT_IMPLICITFAST` 隐式积分器后，Go2 立即从 **12 步坠毁** 逆转为 **4/4 组速度与转向指令 `500/500` 全部存活、跟踪精度 `97.4%–98.9%`**（`1.0 m/s` 实测 `0.9886 m/s`），叠加 3 次 ±45 N 外力推搡 `12 秒` 零摔倒、`9.07 m` 稳定行走（`[跨引擎实证]`）。
  - **更深一层工程启示（直通 Week 2 G1）**：真实准直驱电机的 `armature` 约为 `0.01` 而非 `0.10`。从 Week 2 的 G1 开始，我们在双引擎中显式统一 `armature=0.01`，并同步将 **6-DoF 浮动基座的 `damping/armature/frictionloss` 全部清零**（消除空气虚拟阻尼），最终实现 G1 12-DoF **一次零样本跨引擎迁移**：稳态速度误差仅 **`1.7%`**，质心高度误差仅 **`0.6 mm`**！

---

### 坑 #2：`g1_23dof.xml` 重复 STL 碰撞网格把 MuJoCo Warp 4.1 拖垮至 `439 sim-steps/s`（Week 3 · ADR-011）

- **翻车现场**：Week 3 把官方 Unitree `g1_23dof.xml` 直接加载进 V100 `mujoco_warp 4.1.0` 做大规模 GPU 仿真压测，本以为能跑出几十万步/秒，结果吞吐惨跌至 **`439 sim-steps/s`**——比 CPU 单核还要慢！不仅如此，一开到 `nworld=2048` 还直接触发 CUDA OOM！
- **费曼式根因诊断**：剖析官方 XML 与 Warp 内核内存布局后，锁定两处硬伤：
  1. **高面数 STL 重复碰撞体**：官方 `g1_23dof.xml` 在同一组连杆上同时保留了视觉渲染用的高面数 STL 三角网格与碰撞属性（且末尾重复嵌套了场景 `floor`），导致 GPU 在 `4,096` 个并发世界里疯狂执行昂贵的 Mesh-Plane / Mesh-Mesh 连续碰撞检测（CCD），把流处理器彻底卡死在窄相碰撞核函数里。
  2. **`nconmax` / `njmax` 语义陷阱**：`mjw.put_data(..., nconmax=24, njmax=64)` 中的参数是**单世界（per-world）上限**而非全并发总和！按 `nworld × 24` 传入总和会在 `nworld ≥ 2048` 时瞬间撑爆 V100 32 GB 显存。
- **量化修复（`train/g1_23dof_utils.py`）**：
  - 编写确定性 MJCF 清洗器 `prepare_g1_23dof_clean_xml()`：保留全部视觉 STL 供渲染（设 `contype=0` 禁碰撞），**剥离全部重复 STL 碰撞体**，仅保留 **8 个官方足底接触球 + 躯干原始球体碰撞**，统一 `armature=0.01 / damping=0.001`，并按单世界配置 `nconmax=24, njmax=64`。
  - **Before vs After（`[原生压测实测]` & `[跨引擎实证]`）**：
    - V100 `mujoco_warp 4.1.0` (`nworld=4096`) 吞吐从 **`439 sim-steps/s`** 狂飙至 **`465,723 sim-steps/s`（`116,431 ctrl-steps/s`）**——实现 **`1,060×` 加速**（64 → 4,096 并发近线性扩展 `62×`）！
    - 仅用 `17.99 秒` 完成 **1,024 并发世界 × 8 秒** 扫频（`0.40 → 0.90 m/s`）零样本 Sim2Sim 闭环验证：**`1,024 / 1,024`（`100.0%`）全存活**，全并发速度误差 MAE 仅 **`0.0064 m/s`（`6.4 mm/s`）**！

---

### 坑 #3：ACT CVAE `beta_kl=5e-4` 引发后验捷径坍缩（Week 3 · ADR-012）

- **翻车现场**：在 ManiSkill 3 双任务离线模仿学习（`PickCube-v1` + `PushCube-v1`，600 条 RGB-D 轨迹）中，首轮训练 Multi-Task ACT 时看到训练曲线美如画——`L1 Loss` 迅速压低至 `0.018`、`KL = 1.507`。可一到仿真环境里评测，机械臂就像“失明”了一样在桌面乱晃，两任务成功率直接崩塌至 **`0% – 1.6%`**！
- **费曼式根因诊断（Posterior Shortcutting）**：ACT 使用条件变分自编码器（CVAE）来建模多模态动作块分布：
  $$\mathcal{L}_{\text{ACT}} = \mathbb{E}_{z \sim q_\phi(z \mid a_{t:t+k}, s_t)}\big[\|a_{t:t+k} - \hat{a}_\theta(o_t, s_t, l, z)\|_1\big] + \beta_{\text{KL}} \, D_{\text{KL}}\big(q_\phi(z \mid a_{t:t+k}, s_t) \,\|\, \mathcal{N}(0, I)\big)$$
  注意看训练期与测试期的不对称性：**训练期编码器 $q_\phi$ 能偷看到标准答案动作块 $a_{t:t+k}$，而测试期没有标准答案，只能强行置先验 $z = 0$！** 当 $\beta_{\text{KL}} = 5\times 10^{-4}$ 过小时，模型付出几乎为零的 KL 代价，就把未来动作块的信息直接“走私”进潜变量 $z$ 里；解码器 $\hat{a}_\theta$ 发现抄 $z$ 比费劲看懂 `128×128` RGB-D 图像省事一万倍，于是彻底放弃学习视觉特征。一旦测试时把 $z$ 归零，策略瞬间瘫痪。
- **量化修复（`manipulation/vla_train_act_vs_diffusion.py`）**：
  - 将 $\beta_{\text{KL}}$ 严格恢复至论文标准的 **`10.0`**（堵死信息走私通道，迫使视觉编码器干活），叠加状态-指令融合残差连接、GPU DrQ-v2 **`RandomShift (±4 px)`** 空间数据增强（防止 300 条轨迹背诵背景像素）以及推理期 **Temporal Ensembling（时间集成平滑）**。
  - **Before vs After（`[受控离线消融]`，`seed=200`，64 envs/task）**：
    - 双任务均值从 **`0%–1.6%`** 暴涨 **`52×+`** 至未见测试 **`83.6%`**（`PushCube 100.0%`、`PickCube 67.2%`），验证峰值达 **`89.1%`**，2×2 盲测录屏 **`6/6` 全胜**；
    - Batch-64 推理延迟仅 **`7.27 ms`**（比 8 步 DDIM Diffusion Policy 的 `35.66 ms` 快 **`4.9×`**），动作抖动 `0.2045`（比 DP 的 `0.4975` 平滑 **`2.4×`**）。

---

### 坑 #4：MuJoCo Warp 4.1 宽 `Y` 轴楼梯触发 90° 偏航 Reward-Hacking 与 `njmax` 甜点（Week 4 · ADR-014）

- **翻车现场**：Week 4 Direction B 决定彻底摆脱 Genesis，直接在 V100 `mujoco_warp 4.1.0` 内以零拷贝 `wp.to_torch` 跑原生 GPU PPO 训练 23-DoF G1 爬/下 7 级台阶（`4.5 cm` 级高 × `45 cm` 踏面，爬升 `+31.5 cm` 平台再下 7 级）。但 v1 训完 450 轮后，Reward 曲线涨得飞起，一评测却傻眼了——机器人 **`max_x` 只有 `0.51 m`**，连 `x = 1.20 m` 的第一级台阶边都没碰到！
- **费曼式根因诊断**：
  1. **经典 RL 偏航作弊（Yaw Reward-Hacking）**：为了容纳 2,048 个并发世界排开，楼梯沿 $Y$ 轴建了 `±25 m` 宽，而速度跟踪奖励照搬了平地任务的**机体局部坐标系前向速度** `base_lin_vel[:, 0]`。PPO 极快地发现了“最优解”：**只要原地旋转 90°，沿着平地 $Y$ 轴大步狂奔，既能拿满 100% 速度分，又完全不用承担踩台阶绊倒扣分的风险！**
  2. **密集分块 Cholesky 吞吐悬崖**：12 块楼梯碰撞箱加入后，若把 `njmax` 从 `64` 提高到 `128`，MuJoCo Warp 内部约束求解器的密集分块 Cholesky 分解耗时暴增 **30%+**；同时 `rsl_rl` 在 `runner.learn()` 结束后开启了 `inference_mode`，直接原地 `env.actions.zero_()` 会触发 PyTorch inference tensor 写保护崩溃。
- **量化修复（`train/g1_23dof_mjwarp_stairs_{env,train}.py`）**：
  - 引入三重抗偏航铁闸：**`|yaw| > 40°` 立即终止** + **世界坐标系 `+x` 轴速度跟踪** + **`heading_align` 朝向奖励**，并为 89D Actor 提供前向 9 点高程轮廓（`-0.20 m ~ +1.05 m`）；
  - 锁定 `nconmax=24, njmax=64` 吞吐甜点并设 `m_gpu.opt.warn_overflow=0`，后评估阶段以 `torch.zeros_like(...)` 重分配动作张量。
  - **Before vs After（`[跨引擎实证]`）**：
    - 原生 GPU PPO 2,048 并发仅用 **`20m 56s`** 跑完 `8,847 万` 物理步（训练 **`70,408 sim-sps`** / 评测 **`83,162 sim-sps`**）；
    - V100 2,048 并发登顶 `+31.5 cm` 平台成功率由 `0%`（`max_x=0.51 m`）跃升至 **`88.3%`（`1,809 / 2,048`）**；
    - 迁入本地 Mac 原生 MuJoCo 4.1.0 做 10 组随机起点（`x0 ∈ [-0.20, +0.52] m`）19 秒盲测：**`8/10` 全程通关 7 级上梯 → 顶层平台 → 7 级下梯（`10.1–11.7 m`）**，代表回合 `950/950` 步全存活、`max_x = 10.37 m`、峰值骨盆高度 `1.1115 m`、左右臂反相 **`r = -0.9735`**；最惊艳的是同源物理核把两引擎稳态速度误差压至 **`0.5%`（`3 mm/s`：`0.5579` vs `0.561 m/s`）**！

---

### 坑 #5：`panda_wristcam` 腕部 `qpos[6]` 90° 偏置导致直接复用专家暴跌至 `6.2%`（Week 4 · ADR-015）

- **翻车现场**：Week 4 Direction C 准备给 `PickCube-v1` 加上腕部手眼相机（`robot_uids="panda_wristcam"`）来采集双相机演示集。为了省时间，我们直接加载了 Week 3 在标准 `panda` 上训好的 `96.9%` 状态 PPO 专家去跑 `panda_wristcam`——结果一跑评测，专家成功率断崖式暴跌至 **`6.2%`**！
- **费曼式根因诊断**：逐维打印初始 `qpos` 后真相大白：ManiSkill 3 中 `panda_wristcam` 为了给腕部相机留出朝前视野，初始腕部旋转关节设为 **`qpos[6] = -0.766 rad`**，而标准 `panda` 为 **`qpos[6] = +0.804 rad`**——二者相差 **`1.57 rad`（整整 90°）**！由于我们使用 4-DoF `pd_ee_delta_pos` 控制模式（锁死末端姿态，只控 $(dx, dy, dz, g)$），这 90° 初始偏置既改变了双指夹爪在水平面的闭合朝向，又让输入给 MLP 专家的关节角分布偏移出训练流形，导致专家几乎把把抓空。
- **量化修复**：放弃零样本跨构型硬套，直接针对 `panda_wristcam` 独立微调状态 PPO 专家至 **`≥98%`** 成功率（`15.8×` 恢复），再以此采集高质量 `350` 条 `Base + Wrist` 双相机 RGB-D 演示集，彻底打通后续精度跃迁的源头数据质量。

---

### 坑 #6：单相机 Diffusion Policy 卡死 `7.8%` → 双相机 + 4 步 Flow ODE + 在线 Residual RL 飙升 `96.9%`（Week 4 · ADR-015）

- **翻车现场**：Week 3 Part 2 中，单第三人称相机的 Multi-Task Diffusion Policy 在 `PushCube` 拿到 `100.0%`，却在 2 cm 立方体精密抓取 `PickCube-v1` 上惨死在 **`7.8%`**（`jitter = 0.4975`）。这绝非“多训几个 epoch”就能解决，而是 **感知盲区、采样噪声、离线协变量偏移** 三座大山叠加的结果！
- **费曼式三阶精准手术（`manipulation/pickcube_dualcam_flow_residual.py`，全部在未见 `seed=200`、64 envs、零物体位姿下评估 `[受控离线消融]`）**：

| 演进阶段 | 攻克的本质瓶颈 | 核心改动 | V100 耗时 | `success_once` | `success_at_end` | 动作抖动 `L2` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **W3 基线** | 三重瓶颈叠加 | Single Base Cam + `DDIM-8` | `482 s` | `7.8%` | `7.8%` | `0.4975` |
| **Stage C2-A** | **① 视觉自遮挡** | 加入 **Wrist 手眼相机** + 可微 **`SpatialSoftmax`** 亚像素关键点 | `284 s` | **`75.0%`**（**`9.6×`**，验证 `84.4%`） | `73.4%` | `0.4050` |
| **Stage C2-B** | **② 去噪高频抖动** | 换确定性起点 $z_0=0$ 的 **4 步欧拉 Rectified Flow Matching + TE** | `284 s` | **`73.4%`** | **`73.4%`** | **`0.1654`**（降 **`2.45×`**） |
| **Stage C3** | **③ 离线协变量偏移** | **冻结 Flow 先验** + 零初始化在线 **Asymmetric Residual PPO**（`176k` 步） | **`372 s` (`6.2m`)** | **`96.9%`**（`62/64`，**`12.4×`**） | **`96.9%`** | **`0.1360`**（`‖Δa‖=0.057`） |

- **为什么这套三阶组合拳威力如此惊人？**
  1. **手眼双视角 + `SpatialSoftmax` 解锁毫米级对中**：当夹爪靠近 2 cm 立方体时，全局相机视角被夹爪遮得严严实实，而腕部相机正以近距离俯视角死死锁定夹爪中线与方块边缘；`SpatialSoftmax` 将特征图显式映射为可微 $(u, v)$ 空间期望坐标，比全局平均池化（GAP）保留了精确几何位置，直接带来 **`7.8% → 75.0%`（`9.6×`）** 的质变！
  2. **Rectified Flow ODE 抹平采样抖动**：DDIM-8 每执行 2 步就从独立高斯噪声重新采样，微小随机扰动在 2 cm 夹爪闭合瞬间极易蹭偏方块；Rectified Flow 沿着直线速度场 $v_\theta(a_t, t \mid o)$ 从确定性零点 $z_0 = 0$ 仅走 **4 步欧拉积分**再叠加 Temporal Ensembling，直接把动作抖动从 `0.4050` 砍到 **`0.1654`（平滑 `2.45×`）**。
  3. **零初始化在线 Residual PPO 零遗忘封顶**：离线模仿永远存在最后 `20%+` 的接触边界分布外（OOD）失误。我们将 Flow 先验完全冻结，仅在其输出上叠加一个**末层零初始化**的轻量残差策略 $a = a_{\text{flow}}(o) + \Delta a_\psi(o)$（配特权状态 Critic），训练第 0 步即无损继承 `73.4%` 行为分布，仅用 **`176k` 步（`6.2 分钟`）**、平均仅修正 **`‖Δa‖ = 0.057`** 的极微幅动作，就将未见测试成功率一举拉升至 **`96.9% / 96.9%`（`62/64`）**，且动作更平滑（`0.1360`），三联视频录屏 `3/3` 全胜！

---

## 4. 预训练 VLM（SigLIP-Base）+ PEFT LoRA：仅调 `1.28%` 参数实现 `98.7%` 零样本语言泛化（Milestone 6 · ADR-013）

在 Week 4 Direction A，我们回答了一个面向真实开放世界 VLA 的核心问题：**接入互联网预训练视觉-语言模型后，冻结骨干够不够？面对训练集从未出现过的全新同义改写指令，如何防止模型退化为“死记硬背的 One-Hot 分类器”？**

我们在 3 任务（`PickCube-v1` + `PushCube-v1` + `PullCube-v1`，共 `750` 条零物体位姿 RGB-D 演示，每任务 5 条训练模板 + 3 条**零词面重叠**的未见同义改写模板，如 `"hoist the crimson square upward onto the emerald beacon"`）上进行了严格受控消融（`[受控离线消融]`，`seed=200`，64 envs/task）：

| 模型架构（`google/siglip-base-patch16-224` + Depth Spatial Stem） | 指令模式 | `PickCube` | `PushCube` | `PullCube` | **3 任务均值** | 动作抖动 `L2` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Frozen SigLIP VLA（`0%` ViT 微调，`4.90M` Head） | Seen 已见 | `6.2%` | `45.3%` | `96.9%` | `49.5%` | `0.1028` |
| Frozen SigLIP VLA | Zero-Shot Unseen | `6.2%` | `37.5%` | `100.0%` | `47.9%` | `0.1241` |
| **SigLIP + PEFT LoRA (`r=16, α=32`, `1.20M` = `1.28%` ViT)** | **Seen 已见** | **`45.3%`**（**`7.3×`**） | **`100.0%`** | **`98.4%`** | **`81.2%`**（**`+31.8 pp`**） | **`0.0996`** |
| **SigLIP + PEFT LoRA (`r=16, α=32`, `1.20M` = `1.28%` ViT)** | **Zero-Shot Unseen** | **`43.8%`**（**`7.0×`**） | **`98.4%`** | **`98.4%`** | **`80.2%`**（**`+32.3 pp`**） | **`0.1002`** |

**两条关键机制洞察**：
1. **互联网语义 ≠ 毫米级操控几何**：冻结 SigLIP ViT 虽然能粗略区分“拉回来”（`PullCube 96.9%`），但在需要精确空间坐标对齐的 `PickCube` 上仅有 `6.2%`。开启 `interpolate_pos_encoding=True` 原生适配 `128×128`（64 patch tokens），仅对 ViT 注意力投影层（`q/k/v/out_proj`）施加 **`1.28%` 参数的 LoRA（`1.20M`）**，并与轻量化 Depth Stem 融合，即可在不破坏预训练表征的前提下将 3 任务均值拉升 **`+31.8 pp` / `+32.3 pp`**（`PickCube` 飙升 **`7.3×`**）！
2. **如何守住 `98.7%` 零样本语言泛化保持率（仅掉 `1.0 pp`）？** 如果放开文本塔微调或用深层非线性 MLP 过拟合 15 条训练指令，模型会迅速塌缩成“3 分类 ID 记忆器”。我们**严格冻结 SigLIP Text Tower**，对指令嵌入做**均值中心化**，并在训练期施加 **`σ = 0.15` 的高斯嵌入噪声正则化** + **单层线性投影**，强制策略把同义语义球体映射到一致的操控流形上，从而在零词面重叠的全新改写指令上几乎无损迁移（`81.2% → 80.2%`）。

---

## 5. 架构选型决策树与当前局限性闭环（Limitations & Roadmap）

### 5.1 实战选型建议（单卡 GPU 团队可直接复用）

| 业务场景 | 推荐技术方案 | 避坑红线 |
| :--- | :--- | :--- |
| **需要极速平地/起伏地形 RL 原型** | `Genesis 1.2.3`（`57k–168k env-sps`）+ `MuJoCo 4.1.0` 盲测 | 必须双引擎显式对齐 `armature` 与浮动基座零阻尼；导入顺序先 `rsl_rl` 后 `genesis` |
| **需要零跨引擎域差 & 复杂刚体接触（如楼梯）** | **`MuJoCo Warp 4.1.0` 原生 GPU PPO**（`0.5%` 跨引擎误差） | 必须清洗重复 STL 碰撞体；`nconmax/njmax` 按单世界配置且慎调 `njmax=64` 甜点；防偏航作弊 |
| **有仿真特权状态 + 追求单任务极限视觉精度** | **State-PPO Teacher → `128×128` RGB-D `SpatialSoftmax` Online DAgger**（`100.0%`） | 优先用 4-DoF `pd_ee_delta_pos`；用 `info["final_info"]["success"]` 避开自动重置清零 |
| **仅有少量离线示范（~300 条）+ 多任务部署** | **ACT（`β_KL=10` + `RandomShift` + TE）** 或 **SigLIP + LoRA** | 严禁小 `β_KL`；语言条件必须冻结文本塔 + 嵌入高斯噪声正则化防死记模板 |
| **离线生成式策略（Diffusion/Flow）冲刺 95%+ 精密抓取** | **Dual-Cam（Base+Wrist）+ Rectified Flow (`ODE-4`) + 零初始化在线 Residual PPO**（`96.9%`） | 先检查腕部相机构型的 `qpos` 初始偏置；冻结先验 + 零初始化残差是防遗忘核心 |

### 5.2 坦诚的局限性与 Week 5 演进闭环（不粉饰短板）

1. **VLM 单视角精密抓取天花板**：Milestone 6 的 `SigLIP+LoRA` 使用单全局相机，在 `PushCube`（`100%`）和 `PullCube`（`98.4%`）已近饱和，但 `PickCube` 为 `45.3%`（Unseen `43.8%`）。**闭环路径**：将 Milestone 6（`SigLIP+LoRA` 语言泛化）与 Milestone 7（双相机 + Flow + 在线 Residual PPO）合流，构建 **双相机 SigLIP+LoRA + Residual RL 通用多任务 VLA**。
2. **Sim2Real 真实硬件差距**：目前全部闭环均在三套物理引擎（Genesis / MuJoCo Warp / Native MuJoCo）与 SAPIEN/ManiSkill 视觉渲染中实证，尚未上真机实测传感器噪声、通信抖动与真实桌面材质反光。**闭环路径**：下一阶段引入执行器延迟/摩擦/视觉材质随机化与实机遥操数据混合微调。
3. **V100 32 GB 对大参数 VLA 的显存上限**：受限于单卡 32 GB FP16，当前仅验证了 `SigLIP-Base`（~93M ViT + LoRA `1.20M`），尚未扩展至 3B–7B 级多模态自回归 VLA（如 PaliGemma / Qwen-VL 底座）。

---

## 6. 实证溯源账本（Evidence Traceability Ledger）

下表将本文每一项核心数字与技术结论逐一绑定至 GitHub 提交哈希、源码脚本、W&B 实验 Run ID 与 ADR 决策记录，支持一线算法与系统专家逐行复核：

| 核心实证结论 | 量化指标（逐字溯源） | 证据级别 | GitHub Commit | 核心代码脚本 | W&B Run ID / 归档 | ADR 索引 |
| :--- | :--- | :---: | :---: | :--- | :--- | :---: |
| Go2 4,096 并发训练 & `armature` 对齐 Sim2Sim | `3m 10s` (`167,914 env-sps`); 4/4 指令 `500/500`, **`97.4%–98.9%`**; 3×45 N 推搡 0 摔倒 | `[跨引擎实证]` | `ade506c` | `train/go2_train.py`, `sim/go2_sim2sim_mujoco.py` | — *(W1 pre-W&B)* | ADR-004, ADR-007 |
| G1 12-DoF 非对称 AC 一次零样本 Sim2Sim | `11m 06s` (`88.5k env-sps`); `vx` 差 **`1.7%`**, `z` 差 **`0.6 mm`**; 3× 推搡 **`600/600`** | `[跨引擎实证]` | `ade506c` | `train/g1_train.py`, `sim/g1_sim2sim_mujoco.py` | `unitree-g1-12dof-genesis-sim2sim` (`week2_wandb_offline_runs.tar.gz`) | ADR-008 |
| `PickCube-v1` 纯 128×128 RGB-D Online DAgger | Direct PPO `14.06%` → Teacher `100%` → Student **`100.0% / 100.0%`** (`5.4m`, 零物体位姿) | `[受控离线消融]` | `ade506c` | `manipulation/pickcube_rgbd_ppo.py`, `manipulation/pickcube_rgbd_dagger.py` | `maniskill3-pickcube-rgbd-dagger` (`week2_wandb_offline_runs.tar.gz`) | ADR-009 |
| G1 23-DoF STL 清洗 **`1,060×`** Warp 加速 & 三引擎 Sim2Sim | `439` → **`465,723 sim-sps`**; 1,024 并发 `100%` (MAE `6.4 mm/s`); Mac 起伏差 **`0.9%`**, `r=-0.974` | `[跨引擎实证]` | `7dd66d8` | `train/g1_23dof_utils.py`, `train/g1_23dof_train.py`, `sim/g1_23dof_mujoco_warp_eval.py` | `e3f8dqm6`, `zk5ihqpw` (`week3_g1_23dof_wandb_runs.tar.gz`) | ADR-011 |
| Multi-Task ACT (`β=10`) vs Diffusion Policy 同场对比 | `β=5e-4` (`0%–1.6%`) → **ACT `83.6%`** (val **`89.1%`**, `7.27 ms`, `0.2045`) vs DP `53.9%` (`Pick 7.8%`) | `[受控离线消融]` | `0f0fd72` | `manipulation/vla_collect_multitask_demos.py`, `manipulation/vla_train_act_vs_diffusion.py` | `nwb1hgok`, `mkxnj63j` *(Synced Online)* | ADR-012 |
| `SigLIP-Base` + `1.28%` PEFT LoRA 3 任务零样本语言 VLA | Frozen `49.5% / 47.9%` → **LoRA `81.2%` Seen (`+31.8 pp`) / `80.2%` Unseen (`+32.3 pp`, `98.7%` 保持)** | `[受控离线消融]` | `5c7fa3b` | `manipulation/vla_vlm_collect_3task_demos.py`, `manipulation/vla_vlm_train_siglip_lora.py` | `2v9s4i3c`, `oxlmtbpl` (`week4_wandb_offline_runs.tar.gz`) | ADR-013 |
| 双相机 Flow Matching + 零初始化在线 Residual PPO | `qpos[6]` 修复 (`6.2% → ≥98%`); `7.8%` → `75.0%` → `73.4%` (`jitter 2.45×↓`) → **`96.9% / 96.9%`** (`6.2m`, `‖Δa‖=0.057`) | `[受控离线消融]` | `618f465` | `manipulation/pickcube_dualcam_flow_residual.py` | `6hjtsb7b` (`week4_wandb_offline_runs.tar.gz`) | ADR-015 |
| MuJoCo Warp 4.1 原生 GPU PPO 7 级楼梯（零跨引擎域差） | v1 偏航 `max_x=0.51 m` → v2 V100 **`88.3%`** 登顶 (`70.4k` sps) & Mac **`8/10`** 全程通关, 误差 **`0.5%` (`3 mm/s`)** | `[跨引擎实证]` | `bdcfdcd` | `train/g1_23dof_mjwarp_stairs_{env,train}.py`, `sim/g1_23dof_mjwarp_stairs_sim.py` | `l8gr9ya4` (`week4_wandb_offline_runs.tar.gz`) | ADR-014 |

---

> **复现与体验**：所有脚本均支持在 `embodied-v100`（云端训练）与 `embodied-mac`（本地原生 MuJoCo 3D 交互推搡）一键复现，完整命令清单见 [`BENCHMARK.md`](BENCHMARK.md)。
