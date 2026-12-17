<div align="center">

# OmniEmbodiedAISimulation

**端到端具身智能全栈仿真、灵巧移动操作、零特权 3D 场景理解与光线追踪多模态数据生产平台**

[![MuJoCo](https://img.shields.io/badge/MuJoCo-4.1.0-0078D4?style=flat-square)](https://mujoco.org/)
[![MuJoCo Warp](https://img.shields.io/badge/MuJoCo_Warp-465k_steps%2Fs-76B900?style=flat-square)](https://github.com/google-deepmind/mujoco_warp)
[![Blender Cycles](https://img.shields.io/badge/Blender_Cycles-4.2_CUDA_Path_Tracing-E87D0D?style=flat-square)](https://www.blender.org/)
[![ManiSkill 3](https://img.shields.io/badge/ManiSkill-3.0-6B4FBB?style=flat-square)](https://github.com/haosulab/ManiSkill)
[![LeRobot v2](https://img.shields.io/badge/Dataset-LeRobot_v2_Parquet-FF9D00?style=flat-square)](docs/EMBODIED_MULTIMODAL_DATASET_SCHEMA.md)
[![Rerun](https://img.shields.io/badge/Visualizer-Rerun_.rrd-111827?style=flat-square)](https://rerun.io/)

[🎬 光线追踪效果展示](#-光线追踪多模态展示blender-cycles) · [🏗️ 系统架构](#️-系统架构) · [🧩 核心能力](#-核心能力与模块) · [📊 核心评测指标](#-核心评测指标) · [📦 多模态数据集与-rerun](#-多模态数据集与-rerun-回放) · [🚀 快速开始](#-快速开始)

</div>

---

**OmniEmbodiedAISimulation** 面向真实复杂室内 3D 资产（`.blend` / OpenUSD `.usda`），构建了从 **GPU 大规模强化学习与灵巧抓握控制**、**高层自然语言长程规划**、**纯传感器零特权逐帧 3D 场景理解** 到 **Blender Cycles 光线追踪多视角渲染与 LeRobot v2 / Rerun 规模化数据生产** 的完整闭环系统。

系统支持 **Unitree G1 29-DoF + Inspire 五指灵巧手**（41 主动自由度 / 53 电机 / 64 连杆）在任意真实建筑场景中理解中英文自然语言指令，自主完成全场景无碰撞导航、物理真接触抓握/搬运/推滑/交互，并同步产出包含 12 路对齐传感器模态、逐帧 3D OBB 场景图与零空间幻觉双语标注的标准数据集。

> 🖼️ **[在线浏览完整 12 通道 Cycles 多模态画廊与原始 JSONL 标注 (`docs/MULTIMODAL_GALLERY.md`)](docs/MULTIMODAL_GALLERY.md)** ｜ 📐 **[多模态数据集 Schema 规范 (`docs/EMBODIED_MULTIMODAL_DATASET_SCHEMA.md`)](docs/EMBODIED_MULTIMODAL_DATASET_SCHEMA.md)** ｜ 📊 **[详细量化基准 (`docs/BENCHMARK.md`)](docs/BENCHMARK.md)**

---

## 🎬 光线追踪多模态展示（Blender Cycles）

全部真实室内交互轨迹均基于开源 **Blender 4.2 LTS Cycles CUDA**（路径追踪全局光照 GI + OpenImageDenoise + `AgX` 色彩空间）渲染三路同步相机视角（第三视角跟随镜头 + 原生光追 `160°` 等距鱼眼头部/胸部镜头）及单 Pass 无损 32-bit 深度、世界系表面法向与物体分割通道，并实时叠加纯传感器重构 3D 点云/OBB 俯视图与双语 3D 场景理解字幕。

| 真实 3D 建筑场景 | 自然语言交互任务 | Cycles 10 通道高清视频 | Cycles 12 通道全景图板 | Rerun 交互式 `.rrd` |
|---|---|---|---|---|
| **Wine Lounge** (`AI55_002`, `.blend`) | 多物体连续切换：推吧台摆件 → 推 28 号雕塑庆祝 → 摸 29 号雕塑挥手 → 搬运摆件 4.5 m 至咖啡桌放稳 | [🎬 1440×860 MP4](assets/w27_cycles_ai55_10ch_multimodal.mp4) | [🖼️ 1600×1080 PNG](assets/w27_cycles_multimodal_board_ai55.png) | [`3D 理解 .rrd`](docs/lerobot_v2_w24_3d_understanding/w24_3d_understanding_w23_ep00_ai55_multi_obj_chain.rrd) |
| **Nordic Kitchen** (`AI043_001`, `.blend`) | 原位物理交互：大理石台面牛皮纸袋纯物理推滑 + 退步挥手（绕行 8 把餐椅） | [🎬 1440×860 MP4](assets/w27_cycles_ai043_10ch_multimodal.mp4) | [🖼️ 1600×1080 PNG](assets/w27_cycles_multimodal_board_ai043.png) | [`3D 理解 .rrd`](docs/lerobot_v2_w24_3d_understanding/w24_3d_understanding_w23_ep02_ai043_paperbag_push.rrd) |
| **OpenUSD Studio** (`3FO4K5IX34GN`, `.usda`) | 跨区复合任务：推 32 号收纳箱 → 穿越拱门寻玩具触摸并挥手（完整还原 786 个 OpenUSD 真实材质） | [🎬 1440×860 MP4](assets/w27_cycles_studio_10ch_multimodal.mp4) | [🖼️ 1600×1080 PNG](assets/w27_cycles_multimodal_board_studio.png) | [`3D 理解 .rrd`](docs/lerobot_v2_w24_3d_understanding/w24_3d_understanding_w23_ep04_studio_box32_toy_chain.rrd) |

### 1. Wine Lounge（多物体连续切换 · 跨室物理搬运）
![Blender Cycles Wine Lounge 10-Channel Multimodal Showcase](assets/w27_cycles_ai55_10ch_multimodal.gif)

### 2. Nordic Kitchen（真实窗光厨房 · 台面物理推滑与绕障）
![Blender Cycles Nordic Kitchen 10-Channel Multimodal Showcase](assets/w27_cycles_ai043_10ch_multimodal.gif)

### 3. OpenUSD Studio（儿童活动室 · 全材质还原与跨室交互）
![Blender Cycles OpenUSD Studio 10-Channel Multimodal Showcase](assets/w27_cycles_studio_10ch_multimodal.gif)

<details>
<summary><b>🖼️ 展开查看全部 3 套场景 12 通道全分辨率全景图板（含左右去畸变 94° 针孔视图、原生光追世界法向、3D OBB 俯视图与 25 Hz 41-DoF Parquet 运动学曲线）</b></summary>

#### Wine Lounge (`1600×1080`)
![Wine Lounge Cycles 12-Panel Full-Modality Board](assets/w27_cycles_multimodal_board_ai55.png)

#### Nordic Kitchen (`1600×1080`)
![Nordic Kitchen Cycles 12-Panel Full-Modality Board](assets/w27_cycles_multimodal_board_ai043.png)

#### OpenUSD Studio (`1600×1080`)
![OpenUSD Studio Cycles 12-Panel Full-Modality Board](assets/w27_cycles_multimodal_board_studio.png)

</details>

---

## 🏗️ 系统架构

```mermaid
flowchart TD
    NL["自然语言指令 (中文 / 英文复合多步任务)"] --> PLAN["高层 LLM 任务图规划器<br/>Affordance 物理可达性预审计 · JSON 行为图 · 闭环重规划"]
    ASSET["任意真实 3D 室内资产 (.blend / OpenUSD .usda)"] --> COMP["通用场景编译器<br/>全场景三角面体素刚体碰撞 · 0.05 m 2D ESDF · 桌面与原生静物提取"]

    PLAN --> CTRL["50 Hz 全身与灵巧操作控制层"]
    COMP --> CTRL

    subgraph CTRL_BOX["控制与物理交互引擎 (MuJoCo 4.1.0 / MuJoCo Warp)"]
        CTRL --> NSM["Omni-NSM 门控 MoE 下肢/腰部小脑<br/>HUMOTO-70 先验 · 镜像对称 · 0-2 kg 力矩域随机化"]
        CTRL --> DEX["DexGraspAnything-Inspire 条件扩散抓握<br/>可微 5 指 FK · SPF/ERF/SRF/力闭合 · 50 Hz 触觉力伺服"]
        CTRL --> NAV["2D ESDF 实时无碰撞导航与安全盾"]
    end

    CTRL_BOX --> RENDER["多引擎光线追踪与实时 PBR 渲染层<br/>Blender 4.2 Cycles CUDA (路径追踪 GI + 原生 160° 鱼眼) / SAPIEN 3 Vulkan"]

    RENDER --> PERC["零特权纯传感器 3D 场景理解流水线"]
    subgraph PERC_BOX["4 阶段逐帧 3D 理解核心库"]
        PERC --> S1["Stage 1: 双视角去畸变 94° 针孔检测 + N-Way SigLIP + 像素反投影 3D 点云 / PCA OBB / 法向平面"]
        S1 --> S2["Stage 2: MultiFrame3DTracker 跨帧世界系追踪 · 多视角体素融合 · 动静分离"]
        S2 --> S3["Stage 3: 视野可见 3D Scene Graph 与 Spatial QA 自动派生"]
        S3 --> S4["Stage 4: 可插拔 VLM 稠密标注 (qwen25vl | gemini | geometry_only) + 几何一致性硬校验"]
    end

    PERC_BOX --> DATA["标准化多模态数据交付<br/>LeRobot v2 Parquet (25 Hz 41-DoF) · 12 同步通道 · 交互式 Rerun .rrd"]
```

---

## 🧩 核心能力与模块

### 1. 真实场景人形灵巧移动操作（Unitree G1 29-DoF + Inspire 五指灵巧手）
- **通用 3D 场景编译**：直接解析真实 `.blend` 与 OpenUSD `.usda` 建筑资产，自动探测地面高程、生成 `0.05 m` 分辨率 2D ESDF 距离场与水密无遮挡 MuJoCo 刚体碰撞体，无需手工搭建辅助道具。
- **全能神经状态机小脑（`Omni-NSM` MoE）**：基于全量公开 Adobe `HUMOTO-70`（140 条真实人-物交互序列 @ 50 Hz）与多高度 `0–2 kg` 力矩域随机化在 GPU `mujoco_warp 4.1.0` 上完成镜像对称 PPO 训练；门控网络自发解耦**动态行走专家**与**静立扎根操作专家**，实现长时前伸操作 `0.0%` 原地踏步与亚毫米级足底稳定。
- **物理引导五指扩散抓握（`DexGraspAnything-Inspire`）**：基于与 MuJoCo 比特级对齐的可微 Inspire 五指运动学，训练物理感知条件扩散模型（`4.56 MB` ONNX，单次 8 路采样 `~70 ms`），结合 50 Hz 真实接触力触觉伺服实现跨室纯物理零瞬移抓起、搬运、轻放与桌面推滑。
- **双向 Affordance-Aware LLM 任务图大脑**：上层 LLM 结合底层实时物理可达性审计生成结构化多步任务图，支持同一仿真窗口内多物体连续切换、动态点名交互与执行异常闭环重规划。

### 2. 纯传感器零特权逐帧 3D 场景理解
- **完全去特权设计**：推理阶段不读取仿真器真值物体位姿（零 `data.xpos` / 零场景物体真值清单），仅凭机载 `160°` 鱼眼 RGB、米制深度、表面法向、实例分割与机器人本体位姿完成全链路 3D 理解。
- **高精度 2D/3D 语义对齐**：采用双视角 `94°` 去畸变针孔切片检测、机器人自遮罩前置抑制、含显式负类拒识的 N-Way `SigLIP` 重分类、3D OBB 物理尺寸门控与跨帧 `track_id` 多数投票，显著抑制广角畸变与误检噪声。
- **可插拔 VLM 后端与零幻觉校验**：Stage 1–3 确定性几何核心库与 Stage 4 语义标注完全解耦，支持命令行一键切换 `--vlm_backend qwen25vl | gemini | geometry_only`，并通过确定性几何一致性校验器拦截数值、持握状态与方位幻觉。

![Frame-Wise Sensor-Driven 3D Scene Understanding Across All 3 Scenes](assets/w24_framewise_3d_understanding_showcase.png)

### 3. 多任务视觉-语言-动作策略（ManiSkill 3 VLA）
- 融合预训练视觉-语言骨干 **`SigLIP + PEFT LoRA`**、全局+腕部双相机 RGB-D 几何编码、4 步 ODE **Rectified Flow Matching** 与语言锚定在线 **Residual PPO**，在零物体位姿与零 Task ID 条件下实现 `PickCube` / `PushCube` / `PullCube` 单模型多任务控制与未见自然语言改写零样本泛化。

![Unified SigLIP+LoRA Dual-Camera Flow-Residual VLA Showcase](assets/w5_vla_siglip_dualcam_showcase.gif)

### 4. 全身运动控制、多动作连续切换与 MuJoCo 物体搬运
- **平地通用动作库与连续无缝切换**：融合多源基础动作先验（`Kimodo-G1`、`AI4AnimationPy` 与 `HybrIK` 单目视频重定向），单策略覆盖平地行走、小跑、转向、深蹲、挥手、拳击、太极等全身动作，支持实时中英文自然语言连续编排与任意跨动作零跌倒平滑过渡（全身 23-DoF 跟踪误差均值 `4.78°`）。
- **MuJoCo 纯物理物体搬运与抗推搡协调**：支持 `1.0 kg` 真实物理负载下的多高度双臂抱持行走（低位抱持 → 高胸举升 → 前伸递送 → 巡航搬运，双掌 3D 误差 `0.73–1.11 cm`，抗 3× `±40 N` 侧推全存活），并由单一 `Omni-NSM` 门控 MoE 模型打通“桌台物理拾取 → 抗 `+30 N` 侧推跨桌搬运 → 精准放置 → 原地深蹲/挥手/拳击/太极”全链路无缝串接。
- **复杂地形攀爬与跨引擎 Sim2Sim**：支持 **Unitree Go2**（12-DoF 四足）与 **Unitree G1**（12/23/29-DoF 人形）在 **Genesis** 与原生 **MuJoCo Warp 4.1.0**（最高 `465,723 sim-steps/s`）下的大规模 GPU RL 训练，零样本迁移至原生 MuJoCo 4.1.0，覆盖 7 级上下台阶攀爬、起伏地形及 `±45 N` 实时外力推搡恢复。

#### 4.1 平地自然语言多动作连续切换（行走 → 转向 → 深蹲 → 挥手 → 拳击 → 太极）· [🎬 HD MP4](assets/g1_23dof_universal_v2_showcase.mp4)
![Unitree G1 23-DoF Flat-Ground Multi-Skill Continuous Switching](assets/g1_23dof_universal_v2_showcase.gif)

#### 4.2 MuJoCo 纯物理物体搬运与抗推搡全身协调（`1.0 kg` 负载多高度搬运 + 3× `±40 N` 侧推）· [🎬 HD MP4](assets/g1_23dof_mjwarp_locomanip_showcase.mp4)
![Unitree G1 23-DoF MuJoCo Loaded Box Carry Under ±40N Push](assets/g1_23dof_mjwarp_locomanip_showcase.gif)

#### 4.3 单模型桌台拾取-搬运-放置与多技能无缝衔接（`Omni-NSM` MoE）· [🎬 HD MP4](assets/g1_23dof_omni_nsm_v5_showcase.mp4)
![Unitree G1 Omni-NSM Single-Model Pick-Carry-Place and Multi-Skill Chaining](assets/g1_23dof_omni_nsm_v5_showcase.gif)

#### 4.4 复杂 7 级上下台阶地形与跨引擎零样本 Sim2Sim · [🎬 HD MP4](assets/g1_23dof_mjwarp_stairs_showcase.mp4)
![Unitree G1 23-DoF MuJoCo Warp Stair Climbing Sim2Sim](assets/g1_23dof_mjwarp_stairs_showcase.gif)

---

## 📊 核心评测指标

| 能力维度 | 平台 / 机器人构型 | 核心实测指标 |
|---|---|---|
| **真实 3D 场景多指令交互** | Unitree G1 29-DoF + Inspire 5F（3 套真实 `.blend` / `.usda` 房间） | `6/6 (100%)` 跨场景零瞬移全通；静立操作 `0.0%` 抬脚（`0.13 mm` 稳态）；未见酒瓶 4.5 m 跨室直立送达落点误差 `2.87 cm` |
| **五指灵巧扩散抓握** | `DexGraspAnything-Inspire` ONNX（`4.56 MB`） | 8 路 DDIM 采样 `~70 ms`（含物理精修 `272 ms`）；未见真实物体零样本纯物理起吊 `+14.98 cm`（`FC = 0.989`） |
| **零特权 3D 场景理解** | 3 场景 × 6 条轨迹（`216` 关键帧，纯传感器输入） | `SigLIP` 语义均值 **`0.872–0.973`**；支撑平面高度误差 **`0.4 mm`**；输出 `800` 3D OBB / `3,359` 空间关系 / `750` 3D QA；几何一致性校验 **`216/216 (100%)`** |
| **Cycles 光线追踪渲染** | 开源 Blender 4.2.23 LTS Cycles CUDA（Tesla V100 32GB） | `324/324` 帧（3 场景 × 36 KF × 3 同步视角）；`786/804` 个 OpenUSD `OmniPBR.mdl` 材质全自动还原 |
| **多任务 RGB-D VLA** | ManiSkill 3（`PickCube` / `PushCube` / `PullCube`，零特权） | 三任务均值 **`96.4%`**（已见指令）/ **`94.3%`**（零样本未见改写指令，保持率 `97.8%`） |
| **平地多动作切换与搬运** | Unitree G1 23-DoF（MuJoCo 4.1.0，多源先验 + `Omni-NSM`） | 全动作库 `13/13 (100%)` 存活，自然语言长指令多动作切换均值 RMSE **`4.78°`**；`1.0 kg` 搬运双掌 3D 误差 **`0.73–1.11 cm`**、抗 `±40 N` 侧推 100% 存活 |
| **GPU RL 与跨引擎 Sim2Sim** | `mujoco_warp 4.1.0` → MuJoCo 4.1.0（G1 23-DoF / Go2） | GPU 吞吐最高 **`465k sim-steps/s`**；7 级台阶零样本跨引擎速度误差仅 **`0.5%`**；`±45 N` 连续推搡 100% 恢复 |

---

## 📦 多模态数据集与 Rerun 回放

每条交互轨迹均严格按照 **LeRobot v2 / Apache Parquet** 规范组织，同步封存 12 个对齐传感器与 3D 标注通道，可直接用于下游 3D-VLA / Spatial-VLM 微调或在 **Rerun** 中交互式回放：

```text
docs/lerobot_v2_w23_multiscene/
├── meta/
│   ├── info.json                                  # 数据集元信息、相机内参、关节定义与帧率 (25 Hz)
│   ├── episodes.jsonl                             # 各 Episode 自然语言指令、物理审计与元数据
│   └── tasks.jsonl                                # 任务索引清单
├── data/chunk-000/
│   └── episode_000000.parquet ... 000005.parquet  # 25 Hz 41-DoF 关节状态/速度/动作、骨盆与物体 6-DoF 位姿 (8,485 帧)
├── annotations/episode_000000/ ... 000005/
│   ├── bboxes_2d.jsonl                            # 零特权去畸变 2D 检测与 SigLIP 置信度
│   ├── bboxes_3d.jsonl                            # 像素反投影拟合 3D OBB、表面法向属性与外观色
│   ├── scene_graph.jsonl                          # 帧级可见 3D 拓扑场景图 (supported_by / next_to / left_of / ...)
│   ├── captions.jsonl                             # 几何校验双语逐帧描述
│   └── understanding_3d.jsonl                     # 完整 4 阶段 3D 理解结构化输出 + ScanQA 风格 3D Spatial QA
└── *.rrd                                          # 开箱即用的 Rerun 交互式时空回放文件
```

**12 路同步通道一览**：① 第三视角 Cycles PBR RGB · ② 头部 `160°` 原生鱼眼 RGB + Set-of-Mark 2D 框 · ③ 左前 `94°` 去畸变针孔视图 · ④ 右前 `94°` 去畸变针孔视图 · ⑤ 胸部 `160°` 鱼眼（五指操作特写）· ⑥ 头部米制深度 · ⑦ 头部世界系表面法向 · ⑧ 头部稠密光流（DIS）· ⑨ 物体实例分割 · ⑩ 胸部深度与分割 · ⑪ 纯传感器反投影 3D 点云 + PCA 3D OBB + 法向支撑面 + 3D Scene Graph · ⑫ 25 Hz 41-DoF 关节与五指开度 Parquet 序列及双语 3D Caption / Spatial QA。

---

## 🚀 快速开始

### 环境准备

| 使用场景 | 推荐硬件与环境 | 安装方式 |
|---|---|---|
| **本地实时 3D 交互仿真 & Rerun 回放** | macOS Apple Silicon (`arm64`) 或 Linux（MuJoCo 4.1.0 + ONNX Runtime + Rerun） | `conda create -n embodied-mac python=3.11 && pip install -r configs/requirements-mac-arm64.txt` |
| **云端 GPU RL 训练 / VLA / Cycles 渲染** | Linux + NVIDIA GPU（CUDA 12.4，PyTorch 2.6 + `mujoco_warp 4.1.0` + ManiSkill 3 + Blender 4.2 LTS） | `conda create -n embodied-v100 python=3.11 && pip install -r configs/requirements-v100.txt` |

### 1. 一键在 Rerun 中交互式回放 3D 点云、OBB 与多模态流
```bash
conda activate embodied-mac

# 回放三套真实场景的逐帧 3D 场景理解（彩色反投影 3D 点云 + 拟合 3D OBB + 法向支撑面 + 双语 3D Caption & QA）
rerun docs/lerobot_v2_w24_3d_understanding/w24_3d_understanding_w23_ep00_ai55_multi_obj_chain.rrd
rerun docs/lerobot_v2_w24_3d_understanding/w24_3d_understanding_w23_ep02_ai043_paperbag_push.rrd
rerun docs/lerobot_v2_w24_3d_understanding/w24_3d_understanding_w23_ep04_studio_box32_toy_chain.rrd
```

### 2. 本地 MuJoCo 3D 窗口实时自然语言交互（支持单窗口多物体自由切换）
```bash
conda activate embodied-mac

# macOS 请使用 mjpython 启动被动 3D 窗口（Linux 可直接使用 python）
mjpython sim/w21_humoto_nsm_v7_scene_agent.py --viewer --interactive --compiled_scene assets_compiled/ai55_002_lounge_v2
mjpython sim/w21_humoto_nsm_v7_scene_agent.py --viewer --interactive --compiled_scene assets_compiled/ai043_kitchen_v2
mjpython sim/w21_humoto_nsm_v7_scene_agent.py --viewer --interactive --compiled_scene assets_compiled/usd_3fo4_studio_v2
```

### 3. 运行纯传感器逐帧 3D 场景理解流水线（三后端一键切换）
```bash
# 纯几何确定性高速模式（无需 GPU / 无需外网 API）
python sim/w24_run_3d_understanding_pipeline.py \
  --manifest_json <render_manifest.json> \
  --dataset_root docs/lerobot_v2_w23_multiscene \
  --out_rrd_dir docs/lerobot_v2_w24_3d_understanding \
  --vlm_backend geometry_only

# 切换本地多模态 VLM（Qwen2.5-VL-3B/7B-Instruct）：--vlm_backend qwen25vl --qwen_model Qwen/Qwen2.5-VL-3B-Instruct
# 切换 Gemini Interactions API（需设置 GEMINI_API_KEY）：--vlm_backend gemini --gemini_model gemini-4-hydrogen
```

### 4. 云端 Linux GPU 开源 Blender 4.2 Cycles CUDA 全视角光线追踪渲染
```bash
# Step 1: 从 LeRobot v2 Parquet 精确重建 64 连杆 G1-Inspire 与多物体关键帧位姿
python sim/w27_reconstruct_fk_from_parquet.py \
  --parquet docs/lerobot_v2_w23_multiscene/data/chunk-000/episode_000002.parquet \
  --u3d_jsonl docs/lerobot_v2_w23_multiscene/annotations/episode_000002/understanding_3d.jsonl \
  --sg_jsonl docs/lerobot_v2_w23_multiscene/annotations/episode_000002/scene_graph.jsonl \
  --compiled_scene_json assets_compiled/ai043_kitchen_v2/compiled_scene.json \
  --g1_xml assets_robots/g1_description/g1_29dof_inspire.xml \
  --primary_obj_id am134_38_paper_bag_001 --out_npz /tmp/ep02_kf.npz

# Step 2: 在无头 Linux GPU 服务器使用开源 Blender 4.2 Cycles CUDA 渲染全部 3 视角 + Depth / World Normals / Seg
blender -b --python sim/w27_blender_cycles_multimodal_renderer.py -- \
  --source_asset /path/to/AI043_001_Blender.blend \
  --compiled_scene assets_compiled/ai043_kitchen_v2 \
  --kf_npz /tmp/ep02_kf.npz \
  --g1_mjcf assets_robots/g1_description/g1_29dof_inspire.xml \
  --out_dir /tmp/cycles_renders/ep02_ai043 \
  --backend CUDA --tp_samples 32 --fe_samples 24 --max_bounces 4
```

### 5. 全身运动控制与 VLA 策略训练（内置 W&B 监控）
```bash
# G1 23-DoF 复杂地形 Sim2Sim 实时推搡交互（Ctrl + 右键拖拽施加实时外力）
mjpython sim/g1_23dof_sim2sim_mujoco.py \
  --mjcf assets_robots/g1_description/g1_23dof.xml \
  --onnx checkpoints/g1_23dof_policy.onnx --terrain rough --cmd_vx 0.75 --viewer

# 云端 GPU 训练（所有训练脚本均支持 --wandb_mode online|offline|disabled）
python train/w21_train_humoto_cg_nsm_mjwarp.py --num_envs 2048 --wandb_mode online
```

---

## 📁 仓库结构

```text
OmniEmbodiedAISimulation/
├── train/                   # GPU RL (Genesis / MuJoCo Warp) 、Omni-NSM MoE 与 DexGraspAnything 扩散抓握训练
├── sim/                     # 通用场景编译、实时自然语言交互、零特权 3D 场景理解与 Blender Cycles 渲染流水线
├── manipulation/            # ManiSkill 3 多任务 RGB-D VLA (ACT / Diffusion / SigLIP+LoRA Flow-Residual RL)
├── motion_prior/            # Adobe HUMOTO-70、AI4AnimationPy、Kimodo-G1 与 HybrIK 动作重定向先验库
├── assets_robots/           # Unitree Go2 / G1 (12/23/29-DoF) + Inspire 五指灵巧手 MJCF 与网格
├── assets_compiled/         # 编译后的真实 3D 场景碰撞、ESDF 与水密可视化网格
├── checkpoints/             # 导出的便携式 ONNX 运动控制与五指扩散抓握权重
├── configs/                 # 云端 Linux GPU 与 macOS Apple Silicon 锁版依赖清单
├── docs/                    # 多模态画廊 (MULTIMODAL_GALLERY.md)、数据集 Schema、基准表与 LeRobot v2 / Rerun 样本
└── assets/                  # Cycles 10 通道动态 GIF/MP4、12 通道全分辨率图板与各模块评测可视化
```
