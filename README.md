# OmniEmbodiedAISimulation

端到端具身智能（Embodied AI）强化学习双端仿真与 Sim2Sim 实战工程：**云端 NVIDIA V100 32GB（Genesis GPU 4,096 并发训练）→ 导出 ONNX 策略 → 本地 macOS Apple Silicon（原生 MuJoCo 4.1.0 零样本跨引擎 Sim2Sim 盲测与外力推搡恢复验证）**。

---

## 🎬 仿真效果与外力推搡恢复展示

### 1. 外力推搡抗扰动恢复演示（MuJoCo 4.1.0 零样本跨引擎迁移）

在未针对推搡做任何微调的情况下，将在 **Genesis (CUDA)** 中训出的 `go2_policy.onnx` 零样本迁入 **macOS 原生 MuJoCo 4.1.0**，于 `cmd_vx = 0.8 m/s` 行走过程中依次施加 **3 次强外力冲击**：
- **Push #1（`t = 3.00–3.25 s`）**：侧向 `+45 N`（`+Y`，冲量 `11.25 N·s`）
- **Push #2（`t = 6.50–6.75 s`）**：反向侧向 `-45 N`（`-Y`，冲量 `11.25 N·s`）
- **Push #3（`t = 9.50–9.75 s`）**：斜向 `(-35 N, +25 N)` 复合冲击

Go2 在 3 次冲击下均迅速跨步吸收侧向动量，**12 秒全程 0 摔倒、稳走 9.07 米**（稳态速度 `0.772 m/s`，躯干高度稳守 `0.304 m`）：

![Unitree Go2 Push Disturbance Recovery in MuJoCo](assets/go2_push_recovery.gif)

> 📹 **高清 H.264 视频下载/播放**：[`assets/go2_push_recovery.mp4`](assets/go2_push_recovery.mp4)（960×544 @ 25 FPS，含 3D 红色外力箭头与实时遥测 HUD）

---

### 2. 3D 步态与外力冲击恢复 6 帧分镜图

![Unitree Go2 Sim2Sim 6-Frame Storyboard](assets/sim2sim_gait_filmstrip.png)

---

### 3. 量化遥测与物理对齐消融曲线

![Sim2Sim Telemetry and Armature Ablation](assets/sim2sim_telemetry.png)

- **Panel A（多指令零样本速度跟踪）**：`0.5 / 0.8 / 1.0 m/s` 三组速度指令在 MuJoCo 中跟踪精度全部达到 **98.0%–98.9%**；
- **Panel B（3 次外力推搡恢复）**：红色阴影窗口内侧向速度 `vy` 瞬间冲至 `±0.45 m/s`，策略在 0.5 秒内将其拉回 `0`，躯干高度 `z` 始终钉死在 `0.30 m`；
- **Panel C（跨引擎 `armature` 惯量对齐消融）**：直观展示未对齐 MuJoCo 默认 `armature=0.0` 时第 12 步（0.24 s）即失稳，对齐 Genesis 隐式 `armature=0.10` + `IMPLICITFAST` 后 100% 稳健存活。

---

## 📊 实测性能与验收指标

### 云端 V100 训练表现（`Genesis 1.2.3 + rsl-rl 6.1.0`）
- **并发与步数**：`4,096 envs × 24 steps × 300 iters = 29,491,200` 环境步
- **训练耗时**：**3 分 10 秒**（峰值吞吐 **`167,914 env-steps/s`**，单轮仅 `0.59 s`）
- **最终收敛指标**：平均回合回报 `-0.33 → +18.72`，平均存活步长 `1000 / 1000`（满 20 秒零摔倒），线速度跟踪奖励 `0.967 / 1.000`

### 本地 Mac 原生 MuJoCo 4.1.0 零样本 Sim2Sim 盲测（10 秒 / 500 控制步）
| 指令 `(cmd_vx, cmd_wz)` | 10 秒存活 | 稳态前向速度 | 跟踪精度 | 稳态躯干高度 | 10 秒位移 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `(0.5 m/s, 0.0)` | ✅ `500 / 500` | `0.4899 m/s` | **98.0%** | `0.3068 m` | `4.79 m` |
| `(0.8 m/s, 0.0)` | ✅ `500 / 500` | `0.7848 m/s` | **98.1%** | `0.3042 m` | `7.65 m` |
| `(1.0 m/s, 0.0)` | ✅ `500 / 500` | `0.9886 m/s` | **98.9%** | `0.2987 m` | `9.58 m` |
| `(0.6 m/s, 0.4 rad/s 转向)` | ✅ `500 / 500` | `0.5842 m/s` | **97.4%** | `0.3042 m` | 完整绕圆转向 |

---

## 📁 仓库目录结构

```text
OmniEmbodiedAISimulation/
├── README.md
├── configs/
│   ├── requirements-v100.txt          # 云端 Linux + V100 32GB (CUDA 12.4) 训练依赖清单
│   └── requirements-mac-arm64.txt     # 本地 macOS Apple Silicon (arm64) 仿真与渲染依赖清单
├── train/
│   ├── go2_env.py                     # Unitree Go2 GPU 向量化环境（Genesis + rsl-rl 6.1 VecEnv）
│   └── go2_train.py                   # 4,096 并发 PPO 训练、Genesis 评估与 CPU-safe ONNX 导出
├── sim/
│   ├── go2_sim2sim_mujoco.py          # 原生 MuJoCo 4.1.0 跨引擎 Sim2Sim 验证与 3D 交互查看器
│   └── render_push_showcase.py        # 外力推搡恢复视频（MP4/GIF）、分镜图与遥测图复现脚本
├── checkpoints/
│   └── go2_policy.onnx                # 已验证的 Go2 行走策略 ONNX 权重（741 KB, opset 17）
└── assets/
    ├── go2_push_recovery.gif
    ├── go2_push_recovery.mp4
    ├── sim2sim_gait_filmstrip.png
    └── sim2sim_telemetry.png
```

---

## ⚙️ 运行环境要求（训练端 vs 仿真端）

> **核心架构原则**：训练端负责单卡 4,096 并发 GPU-Native 高吞吐 PPO 强化学习；本地仿真端负责交互式 3D 渲染、跨引擎 Sim2Sim 盲测与外力扰动验收，两端通过轻量 `ONNX`（opset 17）权重无缝解耦。

### 1. 策略训练环境要求（Cloud Linux + NVIDIA GPU）

本工程针对 **NVIDIA Tesla V100-SXM2-32GB（Volta 架构，CUDA `sm_70`）** 深度实测与锁版验证（同样兼容 Ampere/Ada/Hopper 显卡）：

| 项目 | 最低/实测要求 | 关键注意事项（避坑必看） |
| :--- | :--- | :--- |
| **操作系统** | Linux x86_64（Debian/Ubuntu） | 建议空闲磁盘 ≥ 20 GB |
| **GPU / 驱动** | NVIDIA V100 32GB（Driver ≥ 550.54，CUDA 12.4） | V100 **无 RT Cores**，不支持 Isaac Sim/Lab 与 `mujoco-warp[optix]`；V100 **无原生 BF16**，混合精度请使用 `fp16` |
| **Python** | `3.11`（Conda 独立隔离环境） | 推荐 `conda create -n embodied-v100 python=3.11 -y` |
| **PyTorch** | **`torch==2.6.0+cu124`**、`torchvision==0.21.0+cu124` | **V100 必须锁定 `2.6.0+cu124`** 以保留 `sm_70` 支持（更高版本轮子可能弃用 Volta） |
| **核心仿真与 RL** | `genesis-world==1.2.3`、`rsl-rl-lib==6.1.0`、`mujoco==4.1.0`、`mujoco-warp==4.1.0`、`warp-lang==1.15.0`、`mani_skill==3.0.1`、`onnx==1.23.2` | **CUDA 12.4 驱动必须锁定 `warp-lang==1.15.0`**（`1.20+` 编译自 CUDA 13.4，会报驱动版本不足） |
| **无头渲染变量** | `VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json`<br>`PYOPENGL_PLATFORM=egl` | 跑 ManiSkill 3 / EGL 离屏视觉渲染时需导出 |

#### 训练端一键安装
```bash
conda create -n embodied-v100 python=3.11 -y
conda activate embodied-v100

# 1. 先安装支持 Volta sm_70 的 PyTorch 2.6 + CUDA 12.4
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124

# 2. 锁定 torch 版本安装全栈仿真与 RL 依赖
pip install -r configs/requirements-v100.txt
```

---

### 2. 本地仿真与 Sim2Sim 环境要求（macOS Apple Silicon / Linux Desktop）

| 项目 | 最低/实测要求 | 关键注意事项（避坑必看） |
| :--- | :--- | :--- |
| **硬件与系统** | macOS（Apple Silicon M1/M2/M3/M4，原生 **`arm64`**） | 若本机 `miniconda` 为 Rosetta `osx-64`，**必须显式指定 `CONDA_SUBDIR=osx-arm64`** 建环境，否则无法启用 Apple MPS 与 Genesis Metal |
| **Python** | `3.11`（原生 `arm64`） | 用 `file $(which python)` 确认输出含 `arm64` |
| **核心仿真与推理** | `mujoco==4.1.0`、`onnxruntime>=1.20.0`、`genesis-world>=1.2.3`（提供 Go2 URDF 资产与本地 Metal 调试）、`imageio-ffmpeg`、`matplotlib`、`pillow` | `go2_sim2sim_mujoco.py` 通过 `importlib.util.find_spec("genesis")` 定位 URDF，不导入 `genesis`，彻底避免 macOS `pygel3d` 与 `libglfw` 双重符号冲突 |
| **macOS 3D 弹窗要求** | 使用 **`mjpython`** 而非 `python` | macOS Cocoa 要求 GUI 窗口在主线程运行，`launch_passive` 必须通过 `mjpython` 启动 |

#### 本地 macOS 一键安装
```bash
CONDA_SUBDIR=osx-arm64 conda create -n embodied-mac python=3.11 -y
conda activate embodied-mac
conda config --env --set subdir osx-arm64

pip install -r configs/requirements-mac-arm64.txt
```

---

## 🚀 快速开始

### Step 1：在云端 V100 启动 4,096 并发 PPO 训练并导出 ONNX
```bash
conda activate embodied-v100
python train/go2_train.py \
    --num_envs 4096 \
    --max_iterations 300 \
    --log_dir logs/go2_walk_4096
```
训练约 3 分钟完成，自动生成 `logs/go2_walk_4096/go2_policy.onnx` 与 `train_summary.json`。

### Step 2：在本地 Mac 启动 MuJoCo 4.1.0 实时 3D 交互仿真（可鼠标推搡）
可直接用仓库自带的已训练权重 `checkpoints/go2_policy.onnx` 立即体验：
```bash
conda activate embodied-mac

# macOS 启动交互式 3D 窗口（务必使用 mjpython）
mjpython sim/go2_sim2sim_mujoco.py \
    --onnx checkpoints/go2_policy.onnx \
    --cmd_vx 0.8 \
    --duration_s 20.0 \
    --viewer
```
- **交互推搡技巧**：在 MuJoCo 3D 窗口中双击选中机器人躯干，按住 **`Ctrl + 右键拖动`** 即可向 Go2 施加任意方向外力，观察其瞬时跨步恢复！
- **无头快速量化验收**：去掉 `--viewer` 即可用普通 `python` 跑 10 秒量化基准。

### Step 3：一键复现外力推搡视频与遥测曲线图
```bash
conda activate embodied-mac
python sim/render_push_showcase.py \
    --onnx checkpoints/go2_policy.onnx \
    --out_dir assets
```

---

## 🧠 关键工程避坑复盘（Sim2Sim 必读）

1. **跨引擎关节转子惯量（`armature`）对齐**：Genesis 加载 URDF 时默认对所有关节注入 `armature = 0.10 kg·m²`，而 MuJoCo 默认为 `0.0`，直接盲测会导致小腿惯量差 20 倍、空中失稳；在 MuJoCo `MjSpec` 中对齐 `armature=0.10` 并启用 `mjINT_IMPLICITFAST` 隐式 PD 后，零样本迁移精度立刻拉升至 98%+（后续面向真实 Unitree Go2 硬件部署时，建议在训练端显式覆写为真实电机等效惯量 `armature ≈ 0.01` 并做域随机化）。
2. **`rsl-rl 6.1.0` + `Genesis` 集成要点**：
   - 脚本顶部须先 `import rsl_rl` 再 `import genesis`，避免 `distutils` / `setuptools._distutils_hack` 导入顺序断言冲突；
   - `gs.init(backend=gs.cuda)` 会修改 PyTorch 全局默认设备为 `cuda`，导出 CPU ONNX 时须包裹在 `with torch.device("cpu"):` 中；
   - `rsl-rl 6.1.0` 的 `VecEnv` 要求观测返回 `TensorDict` 且不得原地修改上一步返回的张量。
