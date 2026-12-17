# OmniEmbodiedAISimulation

端到端具身智能（Embodied AI）强化学习全栈仿真、Sim2Sim 与视觉操作工程实战：**云端 NVIDIA V100 32GB（Genesis 4,096 并发 + ManiSkill 3 GPU 视觉仿真 + Weights & Biases 全链路观测）→ 本地 macOS Apple Silicon（原生 MuJoCo 4.1.0 零样本跨引擎盲测与交互式 3D 推搡验收）**。

本项目已完成**三十二大核心里程碑（Week 1 ~ Week 27 全栈闭环：从四足步态 → 统一全能神经状态机小脑 `Omni-NSM` → 真实 LLM 任务图大脑 + `160°` 鱼眼视觉 → G1 29-DoF + Inspire 五指灵巧手 → Week 18–22 零瞬移纯物理真接触 & 扩散抓握 & 路线 1/2/3 → Week 23 三套静态房间 MuJoCo 水密网格破面修复 + 3 场景 × 6 条自然语言 Rerun `.rrd` & 4 宫格 PBR 视频 → Week 24 纯传感器零特权逐帧 3D 场景理解 4 阶段核心库 + 可插拔 `qwen25vl | gemini | geometry_only` → Week 25 v2 语义提准流水线 → Week 26 GitHub 网页原生多视角 × 多模态画廊 → Week 27 远程 Tesla V100 Linux 开源 Blender 4.2.23 LTS Cycles CUDA 光线追踪全视角 PBR 重渲染 + 786 材质 `OmniPBR.mdl` 自动还原 + Cycles vs SAPIEN 3 同帧画质实证对比！）**，并配套完整量化基准表与技术复盘长文：
> 🖼️ **[多视角 × 多模态全通道数据集 GitHub 可视化画廊 (`docs/MULTIMODAL_GALLERY.md`)](docs/MULTIMODAL_GALLERY.md)** ｜ 📊 **[完整量化基准与复现手册 (`docs/BENCHMARK.md`)](docs/BENCHMARK.md)** ｜ 📖 **[标杆级对外技术分享长文与 6 大致命排坑实录 (`docs/EMBODIED_AI_FULLSTACK_TECH_SHARING.md`)](docs/EMBODIED_AI_FULLSTACK_TECH_SHARING.md)**

1. **Milestone 1 — Unitree Go2 四足运动控制（Week 1）**：Genesis GPU 4,096 并发 PPO（3 分 10 秒）→ MuJoCo 4.1.0 零样本跨引擎 Sim2Sim（98.0%–98.9% 跟踪精度，3 次 ±45 N 推搡 100% 恢复）。
2. **Milestone 2 — Unitree G1 12-DoF 人形双足行走（Week 2）**：非对称 Actor-Critic（47D 盲态 Actor / 50D 特权 Critic）+ 0.8s 交替步态相位时钟 → MuJoCo 4.1.0 一次零样本跨引擎迁移（`cmd_vx=0.7` 误差仅 1.7%，质心误差仅 0.6 mm，3 次 +42 N / -42 N / 45 N 推搡 600/600 步全存活）。
3. **Milestone 3 — ManiSkill 3 `PickCube-v1` 纯 RGB-D 视觉抓取（Week 2）**：两阶段 **State-PPO Teacher → 128×128 RGB-D SpatialSoftmax Online DAgger Student**，测试阶段完全丢弃 Teacher 与方块位姿，64 并发零特权闭环评估达到 **`100.0%` `success_once` 与 `100.0%` `success_at_end`**（对比纯直训 RGB-D PPO 基线 `14.1%`）。
4. **Milestone 4 — 全身 23-DoF Unitree G1 复杂起伏地形 + MuJoCo Warp GPU 加速（Week 3 Part 1）**：全 23 自由度非对称 AC（80D 盲态 Actor / 108D 含 5×5 地形高程扫描 Critic）+ 手臂反相自然摆动；V100 `mujoco_warp 4.1.0` 清洗 STL 碰撞后达 **`465,723 sim-steps/s`（1,060× 加速）**、**1,024 并发零样本 Sim2Sim 100% 全存活（MAE `0.0064 m/s`）**；Mac 原生 MuJoCo 3D 起伏地形叠加 3 次强推搡 **600/600 步全存活**、左右臂反相 **`r = -0.974`**。
5. **Milestone 5 — ManiSkill 3 多任务视觉操作 VLA：ACT vs Diffusion Policy 同场对比（Week 3 Part 2）**：在 `PickCube-v1` + `PushCube-v1` 上构建 600 条统一自然语言指令条件 `128×128` RGB-D 演示集（测试期零物体位姿），同场对比 **Multi-Task ACT（CVAE `beta=10` + Transformer + Temporal Ensembling）** 与 **Multi-Task Diffusion Policy（FiLM 1D-UNet + `x0-DDPM` + EMA + `DDIM-8`）**：**ACT 验证峰值均值 `89.1%`、全新测试种子均值 `83.6%`（`PushCube 100%` / `PickCube 67.2%`），录屏 6/6 全成功、延迟仅 `7.27 ms/b64`（快 4.9×）**；Diffusion Policy `PushCube 100%`、精密 2 cm `PickCube 14.1%`（测试 `7.8%`）。
6. **Milestone 6 — 预训练 VLM（SigLIP-Base）+ PEFT LoRA 三任务 VLA 与零样本未见语言指令泛化（Week 4 Direction A）**：在 V100 32GB 上接入真实预训练视觉-语言骨干 `google/siglip-base-patch16-224` + **PEFT LoRA (`r=16`, 仅微调 1.28% ViT 参数)** + 深度几何融合，扩展至 **3 任务**（`PickCube-v1` + `PushCube-v1` + `PullCube-v1`，750 条零物体位姿 RGB-D 演示集），并在完全未见同义改写指令（零词面重叠）上评测：**SigLIP+LoRA 将三任务均值从 Frozen SigLIP 的 `49.5%` 跃升至 `81.2%`（Seen，+31.8 pp）与 `80.2%`（Zero-Shot Unseen，+32.3 pp，零样本保持率 `98.7%`）**！
7. **Milestone 7 — `PickCube-v1` 精度攻坚：双相机（Base + Wrist）Diffusion / Flow Matching + 在线 Residual RL（Week 4 Direction C）**：系统攻克 Week 3 单相机 Diffusion Policy 仅 `7.8%` 的抓取瓶颈——先通过 `panda_wristcam` 双相机（全局 Base + 腕部手眼 Wrist RGB-D）+ `SpatialSoftmax` 将离线 Diffusion Policy 拉升 **9.6×** 至 **`75.0%`**、将 4 步 ODE Rectified Flow Matching 拉升至 **`73.4%`**（动作抖动骤降 2.45×），再在冻结 Flow 先验上叠加零初始化在线 **Residual PPO（仅 176k 步 / 6.2 分钟）**，一举将全新测试种子成功率推至 **`96.9% / 96.9%`（`62/64`）**，录屏 3/3 全胜！
8. **Milestone 8 — MuJoCo Warp 4.1 原生 GPU PPO 爬/下 7 级台阶（零跨引擎 Sim2Sim 域差，Week 4 Direction B）**：彻底摆脱 Genesis 跨引擎链路，直接在 V100 **`mujoco_warp 4.1.0`** 内以零拷贝 `wp.to_torch` 运行 2,048 并发原生 `rsl-rl` GPU PPO（`450` 轮 / `8,847 万` 物理步 / `70.4k sim-steps/s`，`20m56s`），23-DoF G1 结合 9 点前向高程轮廓与抗偏航 Reward-Hacking 约束（`|yaw| < 40°` + 世界 `+x` 速度跟踪）：V100 2,048 并发 **`88.3%`（`1,809/2,048`）登顶 `+31.5 cm` 平台**；零样本迁入 Mac 原生 MuJoCo 4.1.0 同款 7 级上行→平台→7 级下行楼梯，10 轮测试 **`8/10` 全程通关（`10.1–11.7 m`）**，跨引擎稳态速度仅差 **`0.5%`（`3 mm/s`）**，左右臂反相 **`r = -0.9735`**！
9. **Milestone 9 — 统一融合 VLA：`SigLIP+LoRA` 双相机 Flow Matching + 语言锚定在线 Residual RL（Week 5 Route 1）**：将预训练 VLM 语言泛化与双相机 Flow-Residual RL 合体为**单一统一权重**（推理期零物体位姿、零 Task ID），借助 `Push/Pull` 零残差语言锚定与语言不变性正则化实现零遗忘——`PickCube-v1` 从 `45.3%` 跃升至 **`92.2%`（Seen，验证 `96.9%`） / `87.5%`（Unseen，验证 `93.8%`）**，三任务均值达 **`96.4%`（Seen） / `94.3%`（零样本未见改写，保持率 `97.83%`）**，`6/6` 双视角录屏全胜！
10. **Milestone 10 — MuJoCo Warp 4.1 原生 GPU PPO 全身 23-DoF G1 移动操作（Loco-Manipulation，Week 5 Route 2）**：给双掌挂载真实 **`1.0 kg` 物理负载（训练期 `0.6–1.4 kg` DR）**，下肢行走抗推搡同时上肢动态跟踪低位抱持 → 高胸举升 → 前伸递送三维指令；V100 `mujoco_warp` 训练达 **`117,393 sim-steps/s`**，1,024 并发 **`100.0%` 全存活（双掌 3D 误差 `1.81 cm`）**；零样本迁入 Mac MuJoCo 4.1.0，10 组盲测 **`10/10` 全存活（`1.11 cm`）**，14 秒 4 阶段编排叠加 3 次 `±40 N` 侧推 **`700/700` 全存活（包裹倾角 `0.68°`）**，V100 ↔ Mac 匹配同引擎误差 **`Δ_hand = 0.00 cm`、`Δ_vx = 1.4 mm/s`、`Δ_z = 0.20 mm`**！
11. **Milestone 11 — AI4AnimationPy 人类动作先验工具 + 在线 AMP + 镜像对称残差类人全身移动操作（Week 6 v1 → v2）**：将 Meta FAIR [`facebookresearch/ai4animationpy`](https://github.com/facebookresearch/ai4animationpy) 封装为无头可复用动作先验工具（`motion_prior/ai4anim_g1_retargeter.py`）；在 v1 根除 `8.5 Hz` 高频哆嗦后，v2 进一步诊断并根治“双支撑偏高（75%）+ 脚掌擦地打滑 + 左右脚微瘸”四大痛点——引入 **Reference Feedforward + Residual 下肢控制 + `rsl_rl` 原生 Mirror Symmetry（镜像增强 + 对称损失）+ 足端防滑/净离地/腾空三件套 + G1 平底脚动态步频重标定（`0.88–1.18 s`）**：将 `>6 Hz` 高频抖动从 W5 基线的 `92.7%` 一举压至 **`6.8%`**、下肢 Jerk 平滑 **`5.04×`**、双支撑占比 **`74.7% → 20.7%`**、支撑脚打滑 **`0.388 → 0.061 m/s`**、左右膝对称误差降至 **`0.07°`（`63.1°/63.2°`）**、人类步态 13-DoF RMSE 降至 **`3.25°–3.81°`**、1.0 kg 双掌 3D 误差达亚厘米 **`0.73–0.82 cm`**、包裹倾角 **`0.30°–0.32°`**，V100 `1,024/1,024` 与 Mac `10/10` + 3× `±40 N` 侧推 100% 全存活且 V100 ↔ Mac 跨引擎误差 **`Δ_vx = 0.0005 m/s / Δ_tilt = 0.00° / Δ_DS = 0.0%`**！
12. **Milestone 12 — 三源基础动作库（NVIDIA `Kimodo-G1` + Meta `AI4AnimationPy` + `HybrIK` 单目视频）+ BeyondMimic 级通用 G1 23-DoF 全身小脑 + 实时中英文自然语言控制（Week 7 v1 → v2）**：将三大前沿动作基础模型统一物理精修收口至 50 Hz 23-DoF MuJoCo Schema（`motion_library/g1_universal_motion_lib_v2.npz`，13 条基准 / 26 条含左右镜像 / `111.9 s`，全部动作首尾循环跳变 **`0.0°`** 并预计算 7 点 3D KeyBody 局部坐标）。针对 v1 动作欠准与切招扭曲五大根因，v2 引入 **7 点 3D KeyBody 监督 + 当前/未来全轨迹同步 `0.50 s` 余弦混合器 + 回合内主动高频随机切招 + 平滑软限幅正则（彻底消除 PPO `clip_actions` 熵饱和振荡）**，并在端侧集成**实时中英文自然语言解析器（`sim/nl_motion_controller.py`）与零样本新动作热加载（`--extra_clips`）**：Mac 原生 `MuJoCo 4.1.0` 全库 **13/13 条动作 `100.0%` 存活（含循环动作 2× 完整循环，较 v1 `84.6%` 补齐 `kimodo_jog` / `ai4anim_bigsteps` / `kimodo_carry_box`）**，平均 23-DoF RMSE 降至 **`5.51°`**（3D 关键部位误差 **`4.68 cm`**、`>6 Hz` 抖动仅 **`5.3%`**），**8/8 任意跨源硬切压测 `100%` 零跌倒零扭曲**（深蹲骨盆高度稳在 `0.49 m` 不再塌腰），31.5 秒**真实中文多步自然语言长指令**（`"先往前走3秒，然后向右转，停下来深蹲一次，再左手挥手打招呼，接着打两拳，最后打一段太极"` + 2× `±40 N` 侧推）**`100%` 全存活、均值 RMSE `4.78°`、支撑脚打滑 `0.068 m/s`**！
13. **Milestone 13 — SIGGRAPH Asia 2019 神经状态机 `NSM-HOI` → 统一全能神经状态机 `Omni-NSM`（Week 8 v1 → v2 → v4 → v5 完整演进留档）**：在完整保留 v1/v2/v4 全部源码与评测账本的基础上，**Week 8 v5（`Omni-NSM`，`train/omni_nsm_network.py` / `checkpoints/g1_23dof_omni_nsm_v5_mjwarp.onnx` / [W&B `omninsmv5k12upcycle`](https://forge.coreweave.com/wandb/wastoon/omni-embodied-g1-hoi/runs/omninsmv5k12upcycle)）** 通过 **MoE Upcycling** 将物理 HOI 专家组（`E0..E7`）与全动作库专家组（`E8..E11`）统一收口至**单一 $K=12$ 权重混合专家网络（`1.15M` 参数，206D 观测，零策略硬切）**：在 Mac 原生 `MuJoCo 4.1.0` 上实现 **Suite A 全库 `13/13 (100%)` 存活（均值 RMSE `5.11°`）+ `8/8 (100%)` 跨源硬切**、**Suite B `8/10 (80.0%)` 真实物理拾取-搬运-放置-3.0 s 站稳 + `2/2 (100%)` `±30 N` 侧推**（膝不对称 `0.47°`、落点误差 `8.89 cm`）、以及 **Suite C `29.30 s` 单一 ONNX 跨域连续编排 `100%` 存活**（拾箱 → 扛 `+30 N` 搬运 → 放稳站立 → 深蹲 → 挥手 → 拳击 → HybrIK 太极，全程零策略切换）！
14. **Milestone 14 — 自然语言交互大脑（无视觉版：多步中英文指令解析 + 2D A* 避障 + 相位匹配平滑衔接 + 实时中途打断重规划，Week 9）**：在三桌台（A 源桌红箱 / B 左侧绿色平台 / C 右侧蓝色平台）真实物理房间中，基于单一 `Omni-NSM v5` 小脑搭建语言到行为树规划器（`sim/w9_nl_brain_planner.py`）、2D 占据栅格 A* 避障与 `sync_gait_phase_to_pose` 32-bin 步态库相位匹配过渡器（`sim/w9_nl_brain_sim.py`）：12 项涵盖快跑减速、视频 HybrIK 动作串接、未见英文改写、途中 `+30 N` 侧推及 **2 项实时中途改指令重规划** 的多步复合自然语言实测达到 **`11/12 (91.7%)`** 端到端自动完成率（含 `2/2` 中途打断重规划落点误差仅 `6.6 cm` / `9.9 cm`），支持 Mac `mjpython --viewer` 终端实时对话联动 3D 窗口！
15. **Milestone 15 — 零真值第一视角 RGB-D 视觉 + 预训练 `SigLIP` 开放词表 3D 视觉定位端到端闭环（Week 10）**：彻底移除推理期物体与目标桌台真值坐标（**Zero-Oracle**），在 `g1_23dof.xml` 头部挂载主动云台 `head_rgbd_cam`（`320×240`, `fovy=68°`, `-26°` 俯角），结合多干扰物随机房间（目标红箱 + D 桌黄色干扰箱 + 随机互换颜色的绿/蓝平台）与深度反投影 + 多帧中值/EMA 滤波 + 手部运动学本体感知（`sim/w10_egocentric_vision_env.py` / `sim/w10_vlm_grounding.py` / `sim/w10_visual_hoi_sim.py`）：V100 上预训练 **`google/siglip-base-patch16-224`** 开放词表 3D 定位 8 组随机多干扰中英文指代达 **`8/8 (100.0%)`**（均值 3D 误差 **`9.51 cm`**、稳态 GPU 延迟 `23–42 ms`）；Mac 上 10 组随机零真值闭环视觉 HOI 实测达 **`8/10 (80.0%)`**（**10/10 视觉锁定红箱 `0.28 cm` 误差、10/10 锁定目标平台 `5.61 cm` 误差、最终放置均值误差 `9.89 cm`**，完全追平有真值坐标的 Week 8 v5 基线！），同步输出第一视角 RGB+BBox+Depth 与第三视角双屏高清视频！
16. **Milestone 16 — 真实 LLM 长程任务图大脑 + `160°` 等距鱼眼第一视角视觉 + 真实 Blender 厨房资产双向物理交互（Week 11）**：
    - **高层真实 LLM 任务图规划 + 全域平衡修复（`sim/llm_task_planner.py`）**：接入本地 Apple Silicon MPS 实跑的预训练 **`Qwen/Qwen2.5-0.5B-Instruct`**（同时兼容零本地磁盘占用的 `GEMINI_API_KEY` / `OPENAI_API_KEY` / `ARK_API_KEY` 云端 API），将任意中/英文指令规划为带平滑过渡时长 `settle_after_s` 的结构化 JSON **Task Graph**，底层由 50 Hz `Omni-NSM` 门控 MoE 执行；彻底定位并根治 Week 9 启动 1.2 s 跌倒及动作收尾倾倒根因——将空旷态待命与动作结束态统一收口至全域不变的 **Mode 5 (`ai4anim_idle`) 平衡器** + 节点间动量阻尼过渡，同时修复 `OmniNSMController` 桌台避让航点的旋转不变性（`left_a`）；
    - **`160°` 广角等距鱼眼相机 + 去畸变 `SigLIP` 3D 定位（`sim/fisheye_camera.py`）**：基于头部 5 面 `94°` 立方体贴图 LUT 合成数学精确的 **`160°` 等距鱼眼（$r = f\theta$）RGB + 真实径向欧氏深度**，单帧同时覆盖**机器人双手、脚前近距障碍物与左右 ±80° 桌台**（`both_hands_visible = True`，单帧零转头红箱 3D 误差 `0.28 cm`），并实时输出无畸变 `224×224` 切平面裁剪图供 `SigLIP` 开放词表语义匹配；
    - **真实 Blender 北欧厨房场景（`AI043_001_Blender.blend`）1:1 物理仿真与无损链接烘焙（`sim/blender_kitchen_exporter.py` / `sim/w11_blender_kitchen_sim.py` / `sim/blender_kitchen_bake.py`）**：1:1 公制导出真实北欧厨房架构与橡木餐桌（桌面实测高度 `0.719 m`），G1 在厨房内按 `Qwen2.5` 任务图自主完成 **抓起储物箱 → 穿越厨房搬运 → 精准放置于真实橡木餐桌（误差 `5.18 cm`！）→ 挥手 → 稳态直立（`pz = 0.786 m`）**，并将全套 24 连杆 + 互动箱体 25 FPS 物理轨迹无损链接烘焙为 **`10.79 MB` 动画工程 `AI043_001_G1_Interactive.blend`**（原 `586 MB` 工程零改动）并由 Blender 4.5 EEVEE Next 渲染实景画面！
17. **Milestone 17 — 物理硬约束 + 外环 VLM 语义 Critic 驱动轻量在线 Residual PPO（内外双环 2 轮零穿模收敛）+ 真实 Blender 原生静态物品通用抓握（Week 12）**：
    - **全场景刚体碰撞激活 + 毫秒级物理硬约束回调（`sim/w12_kitchen_physics_env.py`）**：为 `AI043_001_Blender.blend` 内全部 7 件真实周边餐椅/边柜与过道阻挡凳开启真实刚体碰撞壳（`contype=32`），并在 50 Hz 控制步实时回调精确穿模深度（mm）、家具碰撞步数与冲量（N）、周边餐椅 SDF 净空（m）与 23-DoF 力矩 RMS；同时提供 V100 `mujoco_warp` 2,048 并发 GPU 内环脚本（`train/w12_scene_residual_ppo_mjwarp.py`）；
    - **内外双环轻量 Residual PPO-SIL（`sim/w12_bilevel_residual_ppo.py` + `sim/vlm_semantic_critic.py`，[W&B 实时记录 `0b2xsch6`](https://forge.coreweave.com/wandb/wastoon/omni-embodied-g1-hoi/runs/0b2xsch6)）**：在冻结的 50 Hz `Omni-NSM v5` 小脑上叠加严格零初始化的 6.4K 参数残差网络 `SceneResidualActorCritic`（`gSDE` 平滑探索 + PPO-SIL 精英自模仿蒸馏 + 外环 `google/siglip-base-patch16-224` + `Qwen/Qwen2.5-0.5B-Instruct` MPS / `Qwen2.5-VL` API 关键帧语义打分、防 Reward Hacking 检测与动态调权），**仅 2 轮外环迭代**即将真实白色陶瓷碗搬运的穿模深度从 **`7.03 mm → 0.00 mm（-100%）`**、家具碰撞步数从 **`23 → 0（-100%）`**、餐椅最小净空从 **`+2.7 cm → +9.9 cm`**、落点误差压至 **`5.9 cm`**、VLM 综合分从 **`6.18 → 8.75 / 10`（语义 `10.0` + 物理 `10.0`）**；
    - **直接抓握 `AI043_001_Blender.blend` 原生静态物品（摆脱合成箱子假设）**：从原 Blender 工程 1:1 提取 3 件真实原生厨房物品——**白色陶瓷料理碗（`AM134_14_bowl_01.001`，`24.8×24.8×17.5 cm`）**、**牛皮纸袋（`AM134_38_paper_bag.001`，`20.3×22.7×33.6 cm`）**与**窄口陶瓷收纳罐（`AM134_14_container.001`，`17.4×17.4×20.8 cm`）**，同一套零穿模残差权重跨 3 件真实原生静物测试全部实现 **`0.00 mm` 穿模与 `0` 次碰撞**（`white_ceramic_bowl` `5.9 cm` + `ceramic_canister` 成功率 `0% → 100%` / `21.1 cm`），并无损烘焙为 **`10.3 MB` Blender 4.5 工程 `AI043_001_G1_Adapted_NativeObj.blend`**！
18. **Milestone 18 — Zero-Handcode 通用场景编译器 + 出生点 160° 鱼眼主动视觉发现 + 2D ESDF 无碰撞导航 + 40D 场景无关局部 ESDF 双环自迭代（Week 13）**：
    - **零硬编码场景编译流水线（`sim/universal_scene_compiler.py`）**：统一解析任意静态 Blender `.blend` 或 OpenUSD `.usda`/`.usd` 房间资产，全自动探测真实地板高度 `floor_z`、生成 `0.05 m` 分辨率精确 2D ESDF 距离场（Dijkstra EDT）、提取可站立出生点候选、水平桌面与原生可抓握静物 STL（彻底删除所有房间硬编码坐标）；
    - **零真值出生点 360° 全景 160° 鱼眼 + SigLIP 主动视觉发现（`sim/esdf_navigator.py`）**：G1 在厨房任意随机出生点（初始朝向偏离目标 95°–165°）主动旋转扫描、在桌面高度带聚类候选物体并生成无畸变 `224×224` 切平面裁剪图送入 `SigLIP` 对比打分，**零真值定位真实白色陶瓷碗误差仅 `7.8 cm`（置信度 `0.9954`）**；
    - **40D 纯局部 ESDF 残差策略（`sim/w13_zero_handcode_scene_agent.py`）**：将残差观测全面重构为 **16 射线 360° 机体系局部 ESDF + 24D 本体/物体几何特征**（零全局房间坐标记忆！），在 `AI043_001` 厨房经 2 轮双环迭代将穿模深度从 **`6.01 mm → 0.00 mm（-100%）`**、碰撞步数 **`15 → 0（-100%）`**、VLM 综合分 **`2.26 → 8.71 / 10`**（3 随机出生点 `2/3` 全流程通关），并由通用烘焙器（`sim/universal_blender_bake.py`）无损烘焙至 Blender 4.5 渲染 EEVEE Next 完整视频！
19. **Milestone 19 — V100 32GB `mujoco_warp 4.1.0` 2,048 并发分层通才多形状/多原语小脑（Week 14）**：
    - **架构与防 Reward Hacking 实证演进（`train/w14_mjwarp_generalist_env.py` / `train/w14_train_generalist_mjwarp.py`）**：首先通过视觉抽帧实证暴露“纯从零训 23-DoF 多原语 PPO”的两极陷阱（低跌倒罚分诱发“前扑飞掷”作弊，高跌倒罚分诱发“原地僵直”），随即重构为**分层通才架构——冻结 50 Hz `Omni-NSM v5` CUDA 双足直立主干 + V100 2,048 并发可训练 `110D → 13D` 局部 ESDF 导航与多形态双臂适配器**；
    - **4 类真实非箱体原语联合训练与 Mac 零样本严格直立 Sim2Sim 实测（`sim/w14_generalist_multi_primitive_eval.py`）**：在 Tesla V100 上以 **`50,641 sim-steps/s`** 训练 `2,880 万` 物理步（`9.5 min`），严格直立约束下 `P1`（`10 cm` 窄杯夹提）达 **`93.0%`（峰值 `95.3%`）**、`P3`（`24 cm` 陶瓷碗 ESDF 搬运）达 **`28.0%`**、`P0`（`33.6 cm` 高牛皮纸袋搬运）达 **`25.7%`**、`fell = 0.8%`；零样本迁入 Mac MuJoCo 4.1.0 严格直立盲测：`P1` 10 cm 窄杯夹提 **`100.0%` 成功（平均举升 `26.5 cm`）**、`P3` 24 cm 碗绕障搬运 **`62.5%` 直立成功 / `62.5%` 存活**、`P2` 3.8 kg 餐椅推动 **`75.0%` 直立存活（推距 `18–37 cm`）**、`P0` 33.6 cm 牛皮纸袋全程直立零穿模托举（`0.00 mm`），同步诚实记录静态 PD 站姿后程微倾与餐椅倾覆裕度作为后续改进基线。
20. **Milestone 20 — 真正零改代码跨资产盲测：全新未见 312-Actor OpenUSD 资产（`3FO4K5IX34GN/world.usda`）全自动编译 → 跨场景零样本零穿模迁移 → Blender 4.5 视频（Week 15）**：
    - **零改代码跨格式泛化**：直接输入一套此前从未见过的 312-Actor OpenUSD 儿童游乐厅资产（`3FO4K5IX34GN/world.usda`，另实测通过第 3 套 177-Actor 卧室 `841675/start.usda` 自动解析），无需改动一行代码即自动编译出 `33.17 m²` 可行走 ESDF、9 张桌面、60 件原生障碍物与 12 件原生 USD 静物（并自适应去除 Omniverse RTX 物理灯光过曝 + 16 方位射线检测无遮挡室内机位）；
    - **跨场景零样本直出 `0.00 mm` 零穿模 + 2 轮精修至 `3.2 cm` 精度**：G1 在随机出生点通过 `160°` 鱼眼 + SigLIP 零真值发现原生纸箱 `Box_Actor_0032.001`（误差 **`18.4 cm`**），**直接加载 Week 13 厨房学得的 40D Local-ESDF 残差策略（零微调 Round 0）即一次实现 `succ=True`、`pen=0.00 mm`、`cols=0`、`err=7.5 cm`、`VLM=8.71/10`**！再经 2 轮双环自迭代将放置误差进一步压至 **`3.2 cm`（`pen=0.00 mm` / `cols=0` / 物理合理性 `10/10`）**，跨 3 个随机出生点达成 **`3/3 (100%)` 全程零穿模零碰撞**、`2/3` 精准送达（`7.5 cm` / `8.1 cm`），并完整烘焙回 312-Actor OpenUSD 场景由 Blender 4.5 EEVEE Next 渲染出 96 帧实景交互视频！
21. **Milestone 21 — 零自造 + 全场景 100% 三角面体素刚体碰撞 + 多跳视觉主动探索 + 开放自然语言原位交互（Week 16 彻底泛化重构）**：
    - **彻底删除所有自造道具（Zero-Synthetic）与全场景三角面体素编译器 v2（`sim/universal_scene_compiler.py`）**：完全移除 `Universal_Prep_Table` 和 `Corridor_Obstacle_Stool`，对场景中每一个进入人形高度带（`z ∈ [0.05, 1.68] m`）的真实三角面（包括墙体、木栅栏、落地弧形柱体、大树、摇木马、全部 8 把餐椅/兔耳椅、橱柜与餐桌，采用纯几何高度切片且不按 `Ceiling` 等名称漏编）在 `0.05 m` 栅格精确体素化并合并为紧致 MuJoCo `contype=32` 刚体碰撞盒（`ai043_kitchen_v2` **`115` 刚体盒**，`usd_3fo4_studio_v2` **`459` 刚体盒**），同时保留全部原生静物与地标的真实原位 3D 坐标；
    - **全向 360° 零漂移平衡控制 + 上肢观测解耦 + 实时全场景 ESDF 碰撞盾（`sim/w16_generalist_scene_controller.py` / `sim/esdf_navigator.py`）**：结合全向 50 Hz RL 主干（`g1_23dof_policy.onnx`，原地转向 100° 漂移仅 `0.09 m`）、上肢操作观测解耦（`dp_rel[13:23] = 0`）、闭环锚点稳姿、自然 90° 屈肘双手怀抱、严格 A* 无穿桌回退与全周宽裕边选点，实现任意多弯道走廊穿梭与原位拾取-搬运-放置-触摸-挥手；
    - **开放词表中英文自然语言解析 + 多跳前沿视觉探索 + 实时 `--interactive --viewer` 对话测试模式（`sim/w16_open_scene_agent.py`）**：支持用户直接输入任意中/英文开放指令（含空间锚点如 `"大树旁边的摇木马"` 与避障从句如 `"避开所有兔耳椅和桌子"`），目标遮挡/超距时自主规划前沿视点并结合 `160°` 鱼眼 + `SigLIP` 锁定目标；跨两套真实静态房间 3 项完全不同指令盲测达成 **`3/3 (100%)` 直立存活、`3/3 (100%)` 任务成功、`3/3 (100%)` 全场景 `0.00 mm` 穿模 / `0` 次碰撞**（USD 摇木马原位触摸+挥手 `min_esdf=+0.271 m`、USD 9 米跨室原位搬箱 `err=5.47 cm / SigLIP=0.971 / min_esdf=+0.421 m`、AI043 厨房多跳探索原位搬碗绕 8 把餐椅+挥手 `err=0.11 cm / min_esdf=+0.321 m`），并全量输出零自造 Blender 4.5 EEVEE Next 实景视频！
22. **Milestone 22 — Unitree G1 29-DoF + Inspire 五指灵巧手 + 真实 Adobe `HUMOTO` 重定向 + V100 纯物理灵巧抓握 RL + 全新未见 `AI55_002.blend` 零残影多模态 PBR / LeRobot v2 / Rerun 闭环（Week 17）**：
    - **官方 G1 29-DoF + Inspire 五指灵巧手升级与真实 Adobe `HUMOTO` 4D 动作库重定向（`train/g1_29dof_inspire_utils.py` / `motion_prior/humoto_inspire_retargeter.py`）**：集成 `unitreerobotics/unitree_ros` 官方 `53` 自由度模型（`29` 机身 + `12` 独立驱动手指 + `12` 耦合连杆，`64` 连杆，精确贴合掌面与 10 指尖碰撞垫，拇指-食指对捏开度 `9.2 cm → 3.2 cm`），解析 8 条真实 [adobe-research/humoto](https://github.com/adobe-research/humoto) `.glb` 69 骨骼五指交互序列生成 `50 Hz` G1-Inspire 原子技能库（`motion_prior/g1_29dof_inspire_humoto_bank.npz`，`2,800` 帧 FK 实测通过）；
    - **V100 `mujoco_warp 4.1.0` 1,024 并发纯物理五指抓握-举升-放手 RL 收敛（零瞬移吸附，`train/w17_g1_inspire_dex_grasp_mjwarp_env.py` / `train/w17_train_g1_inspire_dex_grasp.py` / [W&B 实时曲线 `sexdrb2t`](https://forge.coreweave.com/wandb/wastoon/OmniEmbodiedAISimulation/runs/sexdrb2t)）**：在 Tesla V100 上以 `8,162 steps/s` 训练 `426 万` 物理步，彻底告别“瞬间吸手上/瞬间脱手”——CPU MuJoCo 4.1.0 确定性盲测达成 **`100% (8/8)` 纯物理五指抓取举升（平均举升 `+23.34 cm`）与 `100% (8/8)` 平滑张指释放**（掉落率 `0.1%`，导出 `checkpoints/g1_29dof_inspire_dex_grasp.onnx` + 评估视频 [`assets/g1_29dof_inspire_dex_grasp_eval.mp4`](assets/g1_29dof_inspire_dex_grasp_eval.mp4)）；
    - **零残影原位运动 + 复杂长指令完整规划修复 + 真实 LLM 任务图大脑（`sim/llm_task_graph_planner.py` / `sim/w17_g1_29dof_inspire_scene_agent.py`）**：自动识别全新未见 `AI55_002.blend`（`unit_scale=0.01` cm→m，`667 万` 三角面采样 → `563` 全场景刚体碰撞盒、`143.88 m²` 可行走 ESDF、`18` 原生交互物体，在 MuJoCo / SAPIEN 3 / Blender 三端全面实现**移动原物、原地零残影**）；彻底修复复合长指令丢子句 Bug（用户原报错指令 5/5 动作完整解析）并接入 `Qwen/Qwen2.5-1.5B-Instruct` 任务图规划器 + 确定性防幻觉回退；在 `AI55_002` 中 3 组不同指令（跨桌搬花瓶+摸中岛吧台+挥手、吧台搬酒瓶、跨室大盆栽巡检+摸高脚凳+挥手）达成 **`3/3 (100%)` 直立存活、`3/3 (100%)` 任务成功、`3/3 (100%)` 全场景 `0.00 mm` 穿模 / `0` 次碰撞**（落点误差 `0.49 cm`）；
    - **V100 SAPIEN 3 Vulkan PBR 多视角 `160°` 鱼眼 + 100% 零特权 `GroundingDINO+SigLIP` 3D 定位（`sim/export_scene_pbr_glb.py` / `sim/v100_sapien_pbr_multimodal.py` / `sim/w17_zero_privilege_grounding_and_llm_captions.py`）**：将 `AI55_002.blend` 468 张原始 PBR 材质导出零残影公制 `.glb` 部署至 V100 SAPIEN 3 Vulkan PBR，仅 **`101.2 s`** 渲染完成 `60` 关键帧 × 3 视角（`third_person` + `head_fisheye 160°` + `chest_fisheye 160°` 全 10 指抓花束特写）及 RGB / Depth / Normal / Optical Flow / Instance Seg 全通道；纯基于 PBR 鱼眼像素跑 **`GroundingDINO-tiny + SigLIP + 深度反投影`**（零仿真特权信息！）共检出 **`341` 个开放词表 2D/3D 目标**，**PBR 语义置信度从灰模 MuJoCo 的 `0.007` 飙升 ~100× 至均值 `0.687` / 峰值 `1.000`**！同时保留离线零残影 Blender 4.5 高画质烘焙（`assets/w17_ai55_002_blender_hero.png`）；
    - **规模化 LeRobot v2 / Parquet 多模态数据集 + 几何约束 LLM 防幻觉标注 + Rerun `.rrd` 一键交互展示（`sim/w17_export_lerobot_dataset.py` / [`docs/EMBODIED_MULTIMODAL_DATASET_SCHEMA.md`](docs/EMBODIED_MULTIMODAL_DATASET_SCHEMA.md)）**：完整交付符合 **LeRobot v2 / Apache Parquet** 标准的 `25 Hz` 41-DoF + 64 连杆 SE(3) 轨迹、多视角 H.264 视频、全通道传感器帧、`bboxes_2d` / `bboxes_3d` / 3D Scene Graph 与 **Geometry-Guided → `Qwen2.5-1.5B` 润色 → 确定性几何一致性校验器（`60/60` 100% 零空间幻觉！）**双语逐帧 Caption（样本见 [`docs/lerobot_sample_ai55_002/`](docs/lerobot_sample_ai55_002/)），一键在 **Rerun** 中交互式回放！
23. **Milestone 23 — 彻底根除“隔空吸物”！`DexGraspAnything` 物理引导 Inspire 五指抓姿求解 + 双半径桌前 Docking + 100% 零瞬移纯物理触碰抓起-跨室搬运-轻放 + Grasp-Aware LLM 双向接口（Week 18 Plan A）**：
    - **借鉴 [DexGraspAnything](https://dexgraspanything.github.io/)（CVPR 2025 Highlight）的可微 Inspire 五指 6-DoF 抓姿求解器（`sim/dexgrasp_inspire_solver.py`）**：构建与 `MuJoCo 4.1.0` **双掌及 10 指尖 `0.000 mm` 比特级一致** 的 PyTorch 可微前向运动学 `DifferentiableInspireHandFK`，直接在真实物体 `.stl` 表面点云与法向上并行优化 **SPF（表面吸引力）+ ERF（外部穿模排斥，`0.0 mm`）+ SRF（手指自碰排斥，`≥17.9 mm`）+ 桌面避碰（`+6.9 cm`）+ 对偶力闭合（`FC=0.915`）**，支持单手捏取（`single_hand_pinch`）与双手对偶包络（`bimanual_power_wrap`）；
    - **100% 零 `obj.qpos` 瞬移纯物理全链路（`sim/w18_true_contact_dex_agent.py`）**：将跨室行走净空与桌前精细对接解耦（先高位举手越过 `1.06 m` 吧台面再 Docking 至 `pelvis_to_obj = 0.487 m`），结合全身阻尼最小二乘 Jacobian IK（`mujoco.mj_jacSite`）执行 `Pre-Grasp 张指（9.1 cm）→ 法向贴近接触（0→6 真实触点，28 N）→ 闭环柔顺合指（2.9 cm）→ 纯物理垂直起吊（+11.98 cm，零瞬移，table_con=0）→ 4.5 米纯物理跨室搬运（全程持续 3–8 真实触点、18–25 N 稳定夹紧力、max_jump=2.11 cm）→ 咖啡桌外 `23 cm` 干净停驻（零腿穿桌）→ 纯物理下放张指释放（落点误差 3.6 cm，Z 精度 1.4 cm，4 桌台触点）**！另验证第 2 件原生小物 `ai55_002_prop_sculpture_28`（`10×11×10 cm`）桌前 `0.394 m` 纯物理起吊 **`+12.44 cm`**（`peak_con=10`）；
    - **双向 Grasp-Aware LLM 任务图规划与失败重规划（`sim/llm_task_graph_planner.py`）**：底层 `audit_scene_grasp_affordances()` 自动向 LLM 目录注入每个物体的物理臂展可达性（如自动识别桌心被扶手椅围挡的 `ai55_002_prop_123` `1.07 m > 0.52 m` 不可真接触抓握，而吧台边缘 `prop_170 / sculpture_28` 可真接触抓握）与推荐抓握原语；执行中若触发 `GRASP_UNREACHABLE_FOR_TRUE_CONTACT` 或 `PURE_PHYSICS_LIFT_SLIPPED`，通过 `replan_on_grasp_failure()` 自动改派边沿可达物体或由单手捏取升级为双手包络！
24. **Milestone 24 — 原生 Inspire 五指物理引导条件扩散模型 `DexGraspAnything-Inspire`（V100 训练 + 零样本未见 3D 物体泛化 + ONNX 毫秒级推理，Week 19 Plan B）**：
    - **批向量化 GPU 灵巧抓姿数据集构建（`train/w19_gen_dexgrasp_inspire_dataset.py`）**：在接近对齐规范坐标系（Approach-Aligned Object Frame，空间位置与朝向完全不变）下以 `768` 路并行 CUDA 物理求解，仅 **`100.8 s`** 覆盖 **108 种 3D 物体几何**（`AI55_002` 真实 `.stl` 物体 + 10 大类程序化几何，严格留出 18 种盲测未见物体含 `glasses_113` / `bottle_395` / `prop_sculpture_29` / `bottle_443`），生成 **1,398 条** 全物理验证单手/双手 Inspire 5 指抓姿（`mean SPF=19.6 mm, ERF=1.5 mm, SRF=18.8 mm, FC=0.846`）；
    - **物理感知 $x_0$ 扩散训练 + 比特级 ONNX 导出（`train/w19_train_dexgrasp_diffusion.py` / `sim/dexgrasp_inspire_diffusion.py`）**：`DexGraspAnythingInspireNet`（`1.13M` 参数，`PointGeoEncoder` + 5 层 `FiLMResBlock`）在训练期直接将预测的 30D 抓姿送入 `0.000 mm` 精度 `DifferentiableInspireHandFK` 反向传播 `SPF + ERF + SRF + Table-Clearance + Force-Closure` 物理梯度（240 轮训练期间 ERF 穿模损失骤降 **96%**），导出便携式 [`checkpoints/dexgrasp_anything_inspire_diff.onnx`](checkpoints/dexgrasp_anything_inspire_diff.onnx)（`4.56 MB`，PyTorch↔ONNX 最大误差仅 **`9.24e-07`**）；
    - **Plan A vs Plan B 同场纯物理 MuJoCo 4.1.0 盲测（`sim/w19_benchmark_dexgrasp_diffusion.py`）**：Mac CPU 上单次 8 路多样化 DDIM 采样仅 **`~70 ms`**（叠加 18 步参数缩放物理引导总计 **`272 ms`**，较 Plan A 在线优化均值 **`2,413 ms`** 提速 **`8.9×`**、较冷启动 **`4,909 ms`** 提速 **`17.7×`**，且每物体输出多样化抓取簇 `div=0.8–1.9 cm`）；5 件真实 `AI55_002` 物体（含 3 件严格未见盲测）实测：**未见真实酒瓶 `ai55_002_bottle_395` 零样本达成 `ERF=0.0 mm / FC=0.989` 并纯物理起吊 `+14.98 cm`（`peak_con=6`）**、`prop_170` 全链路零瞬移跨室送达成功（`lift=+8.0 cm, peak_con=9, max_jump=2.71 cm`）、`sculpture_28` 纯物理起吊 `+11.57 cm`，同时无缝接入 `sim/w18_true_contact_dex_agent.py`（默认 `--grasp_backend auto` 自动启用扩散 ONNX，`mjpython ... --viewer --interactive` 开箱即用）！
25. **Milestone 25 — 全身统一 41-DoF 移动操作门控 MoE 小脑 `Omni-NSM v6 → v6.1`（静态双足扎根零踏步 + Critic Warmup + Mode-Aware KL + 单一 `3.53 MB` ONNX，Week 20 v1 → v2）**：
    - **v6.0 架构与基线留档（`train/omni_nsm_v6_41dof_network.py` / `checkpoints/g1_41dof_omni_nsm_v6_moe.onnx`）**：将 SIGGRAPH Asia 2019 神经状态机升级至 **41 主动自由度（12 腿 + 3 腰 + 14 双臂 + 12 Inspire 主动手指 → 53 电机，`180D → 41D`，`880,632` 参数，`K=12` 权重混合专家）**，单模型覆盖 Mode 0/1/2/3（V100 `99.91%` 存活、Mac `0.07 ms/step`）；同时通过实测定位到 v6.0 抓取时原地踏步的四大根因（静态阶段蒸馏了原地踏步教师、1.25 Hz 步态时钟未冻结、PPO 缺少双足扎根约束、`vel_track_err=0.306 m/s`），Mac 5 秒静立基线实测抬脚率达 **`86.4%`（`108.6 mm` / 滑移 `0.1870 m/s` 且跌倒）**；
    - **v6.1 核心突破：冻结零相位时钟 + 静态双支撑 ZMP 教师 + 15 轮 Critic Warmup + Mode-Aware Masked-KL PPO（`train/w20_v61_omni_nsm_mjwarp_env.py` / `train/w20_v61_train_omni_nsm_mjwarp.py` / [`checkpoints/g1_41dof_omni_nsm_v6_1_moe.onnx`](checkpoints/g1_41dof_omni_nsm_v6_1_moe.onnx)）**：① 静立/抓取/技能态将 `[sin(2πφ), cos(2πφ)]` 冻结为 `[0, 0]`，不改 `180D` 接口即让 34D 门控路由在 5×12 热力图中实现**静态扎根专家（`E1/E9/E6` 静立、`E0/E10/E6/E9` Mode-1 抓举、`E8/E5/E11` Mode-3 技能）与动态步态专家（`E2/E3/E4/E7`）零重叠自然解耦**；② Stage-1 混合 DAgger 在静立态改用经 MuJoCo 实证的双支撑 ZMP 静态教师（`0.47 mm` 抬脚）；③ Stage-1.5 加入 **15 轮冻结 Actor 的 Critic Value Warmup** 彻底消除 PPO 早期噪声退化，叠加 `r_planted` 硬扎根惩罚与 Mode-Aware Masked-KL。V100 1,024 并发确定性评估：**静态抬脚率从 `86.4%` 精准归零至 `0.00%`、足底滑移从 `0.1870` 骤降 78× 至 `0.0024 m/s`、静立骨盆漂移 `2.79 cm`、全 4 模式 180 步完整 Episode 跌倒率仅 `3.71%`（单步存活 `99.97%`）、速度跟踪误差从 `0.306` 压至 `0.149 m/s`（2.05×）、Mode-1 纯物理抬升 `>6 cm` 从 `0.9%` 飙升至 `99.09%`（`14.44 cm`）、Mode-2 抱持达 `72.7%`（`DET-EVAL 79.7%`）且垂直起伏压半至 `0.0495 m/s`**（ONNX `3.53 MB`，误差 `1.19e-06`）；
    - **Mac 原生 MuJoCo 4.1.0 真实房间三层自然语言实测（`sim/w20_unified_nl_scene_agent.py` / `sim/w20_benchmark_unified_agent.py`）**：默认加载 `g1_41dof_omni_nsm_v6_1_moe.onnx` 并结合闭环航向 PI 微调、越台面先抬手贴边与 OOD 手臂观测解耦——纯单 ONNX Suite A 通过 Mode-0 `2× ±30 N` 侧推与 Mode-2 后退 `0.602 m` + 原地转向，Mode-1 静立举手前 `4.0 s` 保持 **`0.0%` 抬脚（最大 `5.8 mm`）**；真实 `AI55_002`（563 刚体盒）Suite B 达成 `NL: Sculpt Touch+Cheer` **`FULL PASS`**、`Prop170` 贴边 `0.424 m` 纯物理起吊 **`+6.63 cm`（抓取滑移 `0.0161 m/s`）**、未见酒瓶 `UNSEEN Bottle395` 贴边 `0.437 m` 纯物理起吊 **`+14.03 cm`（`7` 触点 `27.8 N`、抓取足底滑移仅 `0.0121 m/s` 降 15×！）** 并全程直立跨房 `4.0 m` 走到咖啡桌（`survived=True, bob_vz=0.075 m/s`），同时如实记录长距跨房瓶身滑脱与 `>4.4 s` 极限前伸脚踝慢共振作为后续优化项。
26. **Milestone 26 — 全量公开 Adobe `HUMOTO-70` 真实人-物交互数据 + 多高度 CG 桌台 0–2 kg 力矩域随机化 + 镜像对称深度收敛 `Omni-NSM v7` + 50 Hz 真实触觉伺服（Week 21）**：
    - **全量公开 Adobe `HUMOTO-70` 批处理重定向（`motion_prior/humoto_full70_retargeter.py`）**：拉取并解析 [adobe-research/humoto](https://github.com/adobe-research/humoto) 全部 **`70/70`** 条公开 4D `.glb` 真实人-物交互序列（`0` 跳过），经左右镜像扩展生成 **`140` 条 / `74,302` 帧 @ 50 Hz（`24.77 分钟`）** 41-DoF G1-Inspire + 6-DoF 根速度 + 手部接触先验库（`21` 条移动交互 + `49` 条静立多高度交互，掌高覆盖 `[-0.306, +0.778] m` 躯干相对高度）；
    - **解耦式 100% 零物体特权 `Omni-NSM v7`（`train/w21_humoto_cg_nsm_network.py` / `train/w21_humoto_cg_mjwarp_env.py` / `train/w21_train_humoto_cg_nsm_mjwarp.py` / [`checkpoints/g1_15dof_humoto_nsm_v7_moe.onnx`](checkpoints/g1_15dof_humoto_nsm_v7_moe.onnx)）**：将 `15-DoF` 下肢与腰部平衡小脑（`80D → 15D`, `K=8` 权重混合 MoE, `980,000` 参数，观测 100% 纯板载本体与 14-DoF 实测臂角/双掌 3D 质心杠杆臂，**完全移除仿真物体真值坐标 `obj.xpos` 特权**）与 `26-DoF` Plan B 扩散/IK/触觉操作解耦，使 V100 `mujoco_warp 4.1.0` `2,048` 并发吞吐飙升 **4×（`108.9k sps` 烟测 / `48k sps` PPO）**；在 **`1.189 亿` 物理步**（60 轮镜像 DAgger + 15 轮 Critic Warmup + 550 轮镜像对称 PPO，`8.0 s` 长回合 + `0–2.0 kg` 真实双掌 3D 负载外力 `xfrc_applied` + `Walk ↔ Plant ↔ Bwd ↔ Pivot` 平滑切换 + 脚踝速度阻尼）下彻底收敛：V100 2,048 并发 7 s 确定性评估单步存活率 **`99.97%`（`fell=0.0003`）**、行走起伏 **`0.0598 m/s`**、静立漂移 **`4.50 cm`**，5×8 专家热力图清晰分化为**动态行走专家组（`E0/E1/E4/E5/E7`）**与**静立扎根操作专家组（`E2/E3/E6`）**（零塌缩，ONNX `3.74 MB`，误差 `2.38e-06`）；
    - **Mac 原生 MuJoCo 4.1.0 完整零样本验收（`sim/w21_humoto_nsm_v7_scene_agent.py` / `sim/w21_benchmark_humoto_v7.py`）**：
      - **Suite A 单一 ONNX 全部硬指标 `11/11 (100.0%)` 全通（Apple Silicon CPU `0.193 ms/step`）**：`8.0 s`（400 步！）高吧台 → 低咖啡桌连续前伸静立达到 **`0.0%` 抬脚 / 最大抬脚 `0.13 mm`（彻底根除 v6.1 `>4.4 s` 脚踝慢共振！）/ 足底滑移 `0.0019 m/s`（较 v6.0 降 98×）/ 骨盆漂移 `3.88 cm`**；6 向镜像对称测试 `6/6 (100%)` 存活（原地左右转 `-0.88 / +0.89 rad` 达 **`98.9%`** 对称、直行偏航从 `-0.84` 压至 `-0.09 rad`）；`10.0 s` 五阶段平滑切态叠加 `2× ±35 N` 侧推 **`PASS`**；3.2 s 全时长技能 `3/3 (100%)` **`PASS`**；
      - **Suite B 真实 563 刚体盒 `AI55_002` 全链路三层闭环（100% 零瞬移 + 50 Hz 真实接触力伺服）**：全部 **`4/4 (100.0%)` 跨室直立零跌倒**（`3/3` 目标全部达成 **`0.0%` 抬脚 / `0.32–0.48 mm` 最大抬脚 / `0.0022–0.0024 m/s` 滑移**的纯物理起吊 `+8.30 ~ +10.95 cm`）；复合自然语言 **`NL: Prop170 Carry+Wave`** 实现 **`FULL PASS`**（纯物理起吊 **`+10.95 cm`** → 4.5 m 跨室搬运起伏 **`0.053 m/s`**、到桌保有 **`3` 触点 `18.59 N`** → 咖啡桌精准轻放 **XY 误差 `7.68 cm` / Z 误差 `0.49 cm` / 4 桌台触点 / `max_jump=3.26 cm < 5 cm` 零瞬移验证** → 挥手收尾！），**`NL: Sculpt Touch+Cheer`** 同步 **`FULL PASS`**；未见酒瓶 `UNSEEN Bottle395`（起吊 `+8.64 cm`）与 `Sculpt28`（起吊 `+8.30 cm`）全程直立走完 4.5 m 到咖啡桌（`bob_vz=0.055 m/s`），同时如实记录细窄光滑圆柱体在 20+ s 竖直平面摩擦搬运末段的缓慢重力滑移作为后续主动掌内微操/柔顺指垫优化项。
27. **Milestone 27 — Week 22 全栈闭环：路线 1（未见酒瓶全通 + 纯物理桌面推滑原语 + 跨三场景零改代码）→ 路线 2（100% 零特权 PBR 160° 鱼眼视觉 3D 闭环）→ 路线 3（规模化多 Episode LeRobot v2 / Parquet + 一键 Rerun `.rrd`）**：
    - **路线 1 — 确定性扩散抓姿 + 侧向直立释瓶 + `push_object` 新原语 + 跨三场景验证（`sim/dexgrasp_inspire_solver.py` / `sim/w21_humoto_nsm_v7_scene_agent.py` / `sim/w22_record_episodes_and_cross_scene.py`）**：
      - 修复 `trimesh.sample.sample_surface(..., seed=42)` 使 `DexGraspAnything-Inspire` 扩散抓姿 **100% 确定性可复现**；针对长圆柱体（酒瓶）加入五指主动包络（`+0.20` 指卷）、`0.24 m/s` 低摆动搬运与**侧向垂直张手退爪（`±u_lat`）**，在统一标准硅胶摩擦 `[3.0, 0.12, 0.012]` 与 100% 零瞬移下将真实房间 Suite B 从 `2/4` 跃升至 **`3/4 (75.0%) FULL PASS`（`4/4` 零跌倒）**：**严格盲测未见酒瓶 `UNSEEN Bottle395`** 实现完整 4.5 m 跨室纯物理搬运 + **咖啡桌直立精准轻放（起吊 `+8.59 cm` / `0.0%` 抬脚 / 到桌 `25.43 N` / XY 误差 `2.87 cm` / Z 误差 `0.51 cm` / 4 桌台触点 / `max_jump=3.13 cm < 5 cm`）**！`Prop170 Carry+Wave`（`+10.41 cm` / `21.68 N` / `11.54 cm XY`）与 `Sculpt Touch+Cheer`（修复 `celebrate` 解析为完整 3/3 步）同步 `FULL PASS`；
      - 新增纯物理非抓握桌面推滑原语 **`push_object`**（含 `w16_open_scene_agent.py` & `llm_task_graph_planner.py` 自然语言解析），指令 `"把吧台上的摆件推一下，然后挥挥手"` 实测纯物理桌面推滑 **`19.09 cm`**（留台零掉落、`max_jump=1.80 cm`、退步挥手全通）；零改代码跨场景实测 **`ai043_kitchen_v2`（115 刚体盒，Blender 厨房）** 与 **`usd_3fo4_studio_v2`（459 刚体盒，OpenUSD 游乐厅）** 均达成 **`100%` 直立存活与自然语言任务全通**；
    - **路线 2 — 100% 零特权第一视角 SAPIEN 3 Vulkan PBR 160° 鱼眼视觉 3D 定位闭环（`sim/w22_v100_pbr_fisheye_perceiver.py` / `sim/w22_pbr_vision_zero_oracle_agent.py`）**：
      - 在 V100 SAPIEN 3 Vulkan PBR 实时渲染 8 视角真实纹理 `160°` 等距鱼眼 RGB + 真实米制深度，纯基于像素运行 `IDEA-Research/grounding-dino-tiny` + `google/siglip-base-patch16-224` + Z-band 抗前景遮挡深度反投影（**零仿真特权坐标！**），达成 **4/4 目标零特权 3D 锁定**：`Sculpt28`（**`err=4.9 cm`**, `SigLIP=1.00`）、`UNSEEN Bottle395`（**`err=12.2 cm`**, `SigLIP=0.99`）、`Prop170`（`err=27.6 cm`, `SigLIP=0.90`）与 `Dest Coffee Table`（桌面实测高度 `top_z=0.6682 m` vs 真值 `0.6696 m`，**高度误差仅 `0.14 cm`**, `SigLIP=1.00`），并将视觉感知桌面高度直接接入 `Omni-NSM v7` 完成 `Prop170`（`err_z=0.37 cm`）与 `UNSEEN Bottle395`（`err_xy=2.88 cm / err_z=0.37 cm`）零瞬移闭环送达！
    - **路线 3 — 规模化多 Episode LeRobot v2 / Parquet + 高吞吐 V100 批渲染 + 一键 Rerun `.rrd`（`sim/w22_v100_batch_pbr_renderer.py` / `sim/w22_build_scaled_lerobot_rerun_dataset.py` / [`docs/lerobot_v2_w22_omninsmv7/`](docs/lerobot_v2_w22_omninsmv7/)）**：
      - 在 `HumotoNSMv7SceneExecutor` 中集成原生 **25 Hz 41-DoF + 64 连杆轨迹录制器（`--save_traj_npz`）**，录制 3 条多样化 100% 全通真接触轨迹（`ep000000_prop170` 搬运+挥手 `1,571` 帧、`ep000001_bottle395` 未见酒瓶搬运 `1,518` 帧、`ep000002_prop170_push` 推滑+挥手 `542` 帧 = 共 **`3,631` 帧 @ 25 Hz**）；
      - V100 `w22_v100_batch_pbr_renderer.py` 仅载入一次 480 MB PBR 场景（`0.8 s` 构建 + `80 s` 首次着色器编译），即以 **`10.5 s / Episode`（提速 8.6×）** 批量渲染全部 **`90` 个 3 视角（`third_person` + `head_fisheye 160°` + `chest_fisheye 160°`）多模态关键帧（RGB / Depth / Normal / Optical Flow / Instance Seg）**，并产出 **`516` 个零特权 2D/3D PBR 检测（`SigLIP mean=0.688 / max=1.000`）** 与 **`90/90` 零空间幻觉双语几何校验 Caption**，完整落盘至 [`docs/lerobot_v2_w22_omninsmv7/`](docs/lerobot_v2_w22_omninsmv7/)（含 3 条 Parquet + 全部 JSONL 标注 + **3 个开箱即用交互式 Rerun `.rrd`**）！
28. **Milestone 28 — 三套静态房间 MuJoCo 网格破面彻底修复（拓扑保真 `DECIMATE COLLAPSE` + 负行列式镜像法线翻转修正）+ 全三场景 × 多条自然语言 LeRobot v2 / 6 个交互 Rerun `.rrd` & 4 宫格 PBR 高清视频（Week 23）**：
    - **根治 MuJoCo 静态房间严重破面（`sim/universal_scene_compiler.py` `--rebuild_visual_stls_only`）**：定位并根除旧导出器按等间隔步长抽删三角面（`np.linspace` 直接丢面致墙体/吧台碎成蜂窝）及负行列式镜像物体（`det < 0`）背面剔除两大根因；全面重构为 **Blender 拓扑保真 `DECIMATE (COLLAPSE)` + 表面积加权按物体整件分配面数（严格满足 MuJoCo 单 STL `≤ 200,000` 面硬限，绝不跨面跳删）+ 镜像法线绕序修正（修正 `AI043` 18 件与 `Studio` 2 件镜像家具）+ 高空吊灯剔除 + 建筑棚拍布光**，一次性重建并入库全部三套水密无破面静态房间 STL（`ai55_002_lounge_v2` `250k` 面、`ai043_kitchen_v2` `159k` 面、`usd_3fo4_studio_v2` `214k` 面，同机位前后对比见 [`assets/w23_mujoco_mesh_fix_before_after.png`](assets/w23_mujoco_mesh_fix_before_after.png)）！
    - **全三场景 × 6 条多自然语言零瞬移多模态数据集 + 6 个 Rerun `.rrd` + 3 套 Week-17 同款 4 宫格 PBR 视频（`sim/w23_record_multiscene_episodes.py` / `sim/w23_v100_batch_vlm_grounding.py` / `sim/w23_build_multiscene_lerobot_rerun.py`）**：将 `AI55_002`（酒廊）、`AI043_001`（北欧厨房）、`3FO4K5IX34GN`（OpenUSD 游乐厅）全部三套真实资产导出零残影公制 PBR `.glb` 部署至 V100 SAPIEN 3 Vulkan PBR，对每套场景录制 **2 条不同多自然语言指令（共 `6/6 = 100%` 全通 / `8,485` 帧 @ 25 Hz / `339.4 s` / `216` 个 3 视角 PBR 多模态关键帧 / `1,291` 个零特权 `GroundingDINO+SigLIP` 开放词表 2D/3D 检测，厨房 `SigLIP` 均值高达 `0.807`！）**，完整交付至 [`docs/lerobot_v2_w23_multiscene/`](docs/lerobot_v2_w23_multiscene/)（含 6 条 Parquet + 全部 JSONL + **6 个支持全房多物体同步运动的 Rerun `.rrd`**），并合成 **3 套 1280×820 4 宫格多模态 PBR 高清展示视频（`.mp4` + `.gif`）**！
29. **Milestone 29 — 纯传感器零特权逐帧 3D 场景理解核心库（Stage 1–3）+ 可插拔 `--vlm_backend qwen25vl | gemini | geometry_only` 稠密标注与硬校验器（Stage 4，Week 24）**：
    - **Stage 1–3 独立确定性几何理解核心库（`sim/w24_sensor_3d_understanding.py`，100% 零 `data.xpos` / 零 `compiled_scene.json` 场景物体特权！）**：纯基于 160° 鱼眼解析内参/外参、米制深度、深度反求世界系法向（实测水平地面法向 `[-0.002, -0.022, +0.899]`）、语义分割掩码、光流残差、零特权 2D BBox 与机器人本体位姿，逐帧完成 **① 像素级 3D 实例点云反投影 + XY PCA 定向 3D OBB 拟合 + 世界系法向表面分类与水平支撑台面提取（咖啡桌高度误差仅 `0.4 mm`！）+ RGB 主色/亮度外观提取 → ② `MultiFrame3DTracker` 跨帧世界系 3D 追踪、2.5 cm 体素点云多视角融合与动态交互/静态背景自动分离 → ③ 严格仅限当前视野可见物体的 3D Scene Graph（`supported_by` / `on_top_of` / `in_front_of` / `to_the_left_of` / `next_to` / `manipulating_or_grasping`）与 ScanQA/SpatialRGPT 风格 3D Spatial QA 派生**！
    - **Stage 4 可插拔多模态 VLM 稠密标注与硬一致性校验器（`sim/w24_vlm_3d_captioner.py` / `sim/w24_run_3d_understanding_pipeline.py` / `sim/test_w24_3d_understanding.py`）**：命令行一键切换 `--vlm_backend qwen25vl`（`Qwen2.5-VL-3B/7B-Instruct` 离线本地多模态）｜`gemini`（新版官方 Google Gemini Interactions API `v1/interactions` `gemini-4-hydrogen` / `gemini-3.5-flash-lite` 严格 JSON Schema）｜`geometry_only`（纯几何零 LLM 高速引擎），采用 Set-of-Mark `[0]..[k]` 图像标注 + 结构化 3D 事实联合输入，并经 `verify_caption_against_geometry()` 强制拦截数值幻觉、持握矛盾与左右方位翻转（单元测试全通）；横跨全部 3 套场景 × 6 条轨迹（`216` 帧，总耗时仅 **`24.9 s`**）产出 **`1,219` 个像素重构 3D OBB、`754` 个法向水平支撑面、`5,289` 条可见 3D 空间关系与 `861` 组双语 3D Spatial QA（`216/216 = 100%` 一致性校验通过！）**，写入 `docs/lerobot_v2_w23_multiscene/annotations/episode_*/understanding_3d.jsonl` 并导出 **3 套含反投影彩色 3D 点云 + 拟合 3D OBB + 法向支撑面的 Rerun `.rrd`**（[`docs/lerobot_v2_w24_3d_understanding/`](docs/lerobot_v2_w24_3d_understanding/)）！
30. **Milestone 30 — v2 高精度零特权 2D/3D 语义提准流水线（去畸变针孔切片 + 机器人自遮罩 + `SigLIP` N 选 1 负类拒识 + 3D OBB 物理先验 + 跨帧 `track_id` 投票，Week 25）**：
    - **系统根治 v1 2D 语义 4 大错标根因（`sim/w25_v2_semantic_grounding.py`）**：① 先将 `160°` 强畸变鱼眼精确反投影展开为 **2 张无畸变 `94°` 针孔视图（`yaw = ±34°`，覆盖 `164°` 水平视野且无黑边）** 批处理送入 `GroundingDINO-tiny` 再精确映射回鱼眼坐标；② 利用机器人自身 URDF/运动学自遮罩剔除重叠 `> 30%` 的机械臂/手掌误检；③ 从无畸变针孔视图裁图，基于**全标准原子词表 + 6 个显式硬负类**（机械臂、白墙/拱门、空门框、空地板、百叶窗、黑边）做 `SigLIP` 多类 N 选 1 竞争重分类与正负边际过滤（彻底消灭 `"kitchen counter dining table dining"` 粘连词组）；④ 引入 3D OBB 物理尺寸/高度先验门控（`CLASS_3D_PRIORS`）与跨帧 `track_id` 加权多数投票；
    - **全三场景 × 6 条轨迹（`216` 帧）同帧前后实证对比（[`docs/lerobot_v2_w24_3d_understanding/w25_v2_vs_v1_semantic_audit.json`](docs/lerobot_v2_w24_3d_understanding/w25_v2_vs_v1_semantic_audit.json)）**：平均 `SigLIP` 置信度从 **`0.491–0.807` 飙升至 `0.872–0.973`**，低分噪声（`<0.45`）从 **`16.7%–49.1%` 归零至 `0.0%`**，粘连串词从 **`4.5%–19.9%` 归零至 `0.0%`**，机械臂误检从 **`6.8%–22.2%` 压至 `0.0%–0.7%`**，3D 尺寸违背从 **`30.8%–41.1%` 压至 `0.0%–1.0%`**！并同步用干净 v2 检测结果重建全部 6 条 `understanding_3d.jsonl`（`800` 个纯净 3D OBB、`3,359` 条 3D 关系、`750` 组 3D QA、`216/216 = 100%` 校验通过）与 3 套 Rerun `.rrd`！
31. **Milestone 31 — GitHub 网页原生多视角 × 多模态全通道数据展示画廊（无需安装 Rerun，直接在线浏览 3 套场景 × 12 同步模态，Week 26）**：
    - **10 通道动态同步仪表盘（`.gif` + 1440×860 高清 `.mp4`，`sim/w26_build_github_multimodal_gallery.py`）**：一次性把 **3 同步 PBR 相机视角**（`third_person` + `head_fisheye 160°` 叠加 v2 Set-of-Mark 框 + `chest_fisheye 160°` Inspire 五指特写）、**4 路头部稠密传感器通道**（米制深度 `Depth` + 世界系表面法向 `World Normals` + 稠密光流 `Optical Flow` + 实例分割 `Instance Seg`）、**纯传感器反投影 3D 点云 + PCA 3D OBB + 法向支撑面动态俯视图（BEV）**、41-DoF 状态遥测 HUD 与双语 3D Caption/QA 同步合成至单画面；
    - **12 通道全分辨率单帧全景图板（`1600×1080` PNG）+ 独立数据浏览页（[`docs/MULTIMODAL_GALLERY.md`](docs/MULTIMODAL_GALLERY.md)）**：进一步补充展示去畸变左右 `94°` 针孔视图、胸部 Depth/Seg 分屏、**真实 25 Hz 41-DoF Parquet 关节/手指开度与真接触持握区间波形图**，以及可折叠展开的 `understanding_3d.jsonl` / `spatial_qa_pairs` 原始标注 JSON，彻底实现 GitHub 网页零门槛全模态审阅！
32. **Milestone 32 — 远程 Linux Tesla V100 开源 Blender 4.2.23 LTS Cycles CUDA 全视角光线追踪 PBR 重渲染 + `OmniPBR.mdl` 自动材质还原（Week 27）**：
    - **零本地算力占用、全远程 Tesla V100-SXM2-32GB CUDA 开源 Blender Cycles 光追流水线（`sim/w27_reconstruct_fk_from_parquet.py` / `sim/w27_blender_cycles_multimodal_renderer.py`）**：直接从 LeRobot v2 Parquet 重建 64 连杆 G1-Inspire 与全部多物体运动轨迹（误差 `1.06–1.46 mm`），在远程 Linux V100 上免 root 部署官方开源 **Blender 4.2.23 LTS（`CUDA: Tesla V100-SXM2-32GB` + OpenImageDenoise + `AgX` 电影色调映射）**，将全部 3 套真实场景 × 36 关键帧 × 3 同步视角（共 **`324/324` 帧**：第三视角 `854×480@32spp` + 原生光追 `160°` 等距鱼眼头部 `384×384@24spp` 与胸部 `256×256@24spp` + 单 Pass 无损 32-bit EXR 米制深度 / 世界系表面法向 / Object Pass-Index 分割）全面升级为物理级光线追踪 PBR！
    - **突破性解决 OpenUSD `OmniPBR.mdl` 白模痛点（`_hydrate_omnipbr_usda_materials`）**：针对 `3FO4K5IX34GN/world.usda` 在 SAPIEN 光栅与标准 USD 导入中丢失 Omniverse MDL 纹理沦为白模的问题，自动解析全部 `238` 份 `.usda` MDL 材质文件并将 **`786/804`** 个真实 `BaseColor` / `Roughness` / `Normal` 贴图还原至 Cycles `Principled BSDF`，彻底释放暖桦木书架、浅绿展柜、2 号复古玩具赛车、彩色绘本与蓝白棋盘格地毯的真实光追质感；
    - **全套 Cycles 视觉资产与同帧画质对比交付（`sim/w27_build_cycles_gallery_and_comparison.py`）**：在 V100 端直接合成 3 套 **Cycles 10 通道动态 GIF/MP4**、3 套 **Cycles 12 通道全景图板（`1600×1080`）** 以及 **SAPIEN 3 Vulkan 光栅 vs Blender 4.2.23 LTS Cycles CUDA 光追同帧画质对比图（`assets/w27_cycles_vs_sapien_pbr_comparison.png`）**！

---

## 🎬 效果展示

### Week 27：远程 V100 开源 Blender 4.2.23 LTS Cycles CUDA 全视角光线追踪 PBR 重渲染（Milestone 32）

> ✨ **全程在远程 Linux Tesla V100-SXM2-32GB 上使用开源 Blender 4.2.23 LTS Cycles CUDA + OpenImageDenoise 渲染（零本地 Mac 负担）**：多反弹全局照明（GI）、真实金属/大理石/釉面反射、原生光追 `160°` 等距鱼眼（零 5 面立方体接缝）以及 786 个自动还原的 OpenUSD `OmniPBR.mdl` 彩色真实材质！完整 12 通道画廊与原始 JSONL 标注见 👉 **[`docs/MULTIMODAL_GALLERY.md`](docs/MULTIMODAL_GALLERY.md)**

#### 1. 同帧画质实证对比：SAPIEN 3 Vulkan 光栅 PBR vs Blender 4.2.23 LTS Cycles CUDA 光追 PBR（全部 3 套场景）
![Week 27 SAPIEN 3 Vulkan PBR vs Blender 4.2.23 LTS Cycles CUDA Path-Traced Comparison](assets/w27_cycles_vs_sapien_pbr_comparison.png)

#### 2. 全部 3 套场景 Cycles 光追 10 通道同步动态展示（3 视角 Cycles PBR + Depth / World Normals / Flow / Seg + 实时 3D OBB BEV + 双语 3D Caption & QA）

| 场景资产 | 渲染资产来源 & Cycles 特性 | Cycles 10 通道 HD MP4 | Cycles 12 通道全分辨率图板 |
|---|---|---|---|
| **AI55_002 Wine Lounge** (`ep00`) | 414 张 PBR 贴图 · 3 动态物体零残影 · 铁丝网酒柜 GI 漫反射与柔和瓶底阴影 | [🎬 Cycles HD MP4 (`3.7 MB`)](assets/w27_cycles_ai55_10ch_multimodal.mp4) | [🖼️ 12-Panel Cycles Board (`1.0 MB`)](assets/w27_cycles_multimodal_board_ai55.png) |
| **AI043_001 Nordic Kitchen** (`ep02`) | 原版 `AI043_001_Blender.blend` + 189 贴图 · 窗光大理石反射、镜面球形吊灯与藤椅 | [🎬 Cycles HD MP4 (`2.5 MB`)](assets/w27_cycles_ai043_10ch_multimodal.mp4) | [🖼️ 12-Panel Cycles Board (`870 KB`)](assets/w27_cycles_multimodal_board_ai043.png) |
| **3FO4K5IX34GN OpenUSD Studio** (`ep04`) | 原生 `world.usda` + **786 个自动还原 `OmniPBR.mdl` 彩色材质** + 4K HDRI | [🎬 Cycles HD MP4 (`2.7 MB`)](assets/w27_cycles_studio_10ch_multimodal.mp4) | [🖼️ 12-Panel Cycles Board (`943 KB`)](assets/w27_cycles_multimodal_board_studio.png) |

- **Scene 1 — `AI55_002` Wine Lounge（Blender Cycles CUDA 10 通道同步动态预览）** · [🎬 HD MP4](assets/w27_cycles_ai55_10ch_multimodal.mp4) · [🖼️ 12 通道图板](assets/w27_cycles_multimodal_board_ai55.png)

![Week 27 Blender Cycles AI55_002 Wine Lounge 10-Channel Multimodal Showcase](assets/w27_cycles_ai55_10ch_multimodal.gif)

- **Scene 2 — `AI043_001` Nordic Kitchen（Blender Cycles CUDA 10 通道同步动态预览）** · [🎬 HD MP4](assets/w27_cycles_ai043_10ch_multimodal.mp4) · [🖼️ 12 通道图板](assets/w27_cycles_multimodal_board_ai043.png)

![Week 27 Blender Cycles AI043_001 Nordic Kitchen 10-Channel Multimodal Showcase](assets/w27_cycles_ai043_10ch_multimodal.gif)

- **Scene 3 — `3FO4K5IX34GN` OpenUSD Studio（Blender Cycles CUDA + 786 还原材质 10 通道同步动态预览）** · [🎬 HD MP4](assets/w27_cycles_studio_10ch_multimodal.mp4) · [🖼️ 12 通道图板](assets/w27_cycles_multimodal_board_studio.png)

![Week 27 Blender Cycles 3FO4K5IX34GN OpenUSD Studio 10-Channel Multimodal Showcase](assets/w27_cycles_studio_10ch_multimodal.gif)

<details>
<summary><b>🖼️ 展开查看全部 3 张 Blender Cycles 12 通道全分辨率全景图板（含原生光追世界法向、去畸变左右 94° 针孔与 25 Hz 41-DoF Parquet 波形）</b></summary>

#### AI55_002 Wine Lounge — Cycles CUDA (`1600×1080`)
![AI55_002 Cycles 12-Panel Full-Modality Board](assets/w27_cycles_multimodal_board_ai55.png)

#### AI043_001 Nordic Kitchen — Cycles CUDA (`1600×1080`)
![AI043_001 Cycles 12-Panel Full-Modality Board](assets/w27_cycles_multimodal_board_ai043.png)

#### 3FO4K5IX34GN OpenUSD Studio — Cycles CUDA (`1600×1080`)
![3FO4K5IX34GN Cycles 12-Panel Full-Modality Board](assets/w27_cycles_multimodal_board_studio.png)

</details>

---

### Week 26：GitHub 网页原生多视角 × 多模态全通道数据展示（SAPIEN 3 Vulkan PBR 基线版，Milestone 31）

> 🖼️ **完整 12 通道全分辨率大图板 + 去畸变左右针孔视图 + 25 Hz 41-DoF Parquet 关节波形 + 原始 JSONL 标注展开查看，请直达独立画廊页 👉 [`docs/MULTIMODAL_GALLERY.md`](docs/MULTIMODAL_GALLERY.md)**

| 场景资产 | 10 通道同步内容（3 视角 PBR + Depth/Normal/Flow/Seg + 动态 3D OBB BEV + 3D Caption/QA） | 12 通道全分辨率单帧全景图板（含左右去畸变 94° 针孔 & 41-DoF Parquet 波形） | Rerun 交互 `.rrd` |
|---|---|---|---|
| **AI55_002 Wine Lounge** (`ep00`) | [🎬 1440×860 HD MP4 (`4.04 MB`)](assets/w26_ai55_10ch_multimodal_v2.mp4) | [🖼️ 12-Panel Board (`0.97 MB`)](assets/w26_multimodal_board_ai55.png) | [`w24_3d`](docs/lerobot_v2_w24_3d_understanding/w24_3d_understanding_w23_ep00_ai55_multi_obj_chain.rrd) · [`w23_full`](docs/lerobot_v2_w23_multiscene/w23_ep00_ai55_multi_obj_chain.rrd) |
| **AI043_001 Nordic Kitchen** (`ep02`) | [🎬 1440×860 HD MP4 (`3.09 MB`)](assets/w26_ai043_10ch_multimodal_v2.mp4) | [🖼️ 12-Panel Board (`0.80 MB`)](assets/w26_multimodal_board_ai043.png) | [`w24_3d`](docs/lerobot_v2_w24_3d_understanding/w24_3d_understanding_w23_ep02_ai043_paperbag_push.rrd) · [`w23_full`](docs/lerobot_v2_w23_multiscene/w23_ep02_ai043_paperbag_push.rrd) |
| **3FO4K5IX34GN OpenUSD Studio** (`ep04`) | [🎬 1440×860 HD MP4 (`3.00 MB`)](assets/w26_studio_10ch_multimodal_v2.mp4) | [🖼️ 12-Panel Board (`0.87 MB`)](assets/w26_multimodal_board_studio.png) | [`w24_3d`](docs/lerobot_v2_w24_3d_understanding/w24_3d_understanding_w23_ep04_studio_box32_toy_chain.rrd) · [`w23_full`](docs/lerobot_v2_w23_multiscene/w23_ep04_studio_box32_toy_chain.rrd) |

- **Scene 1 — `AI55_002` Wine Lounge（10 通道实时同步预览）** · [🎬 HD MP4](assets/w26_ai55_10ch_multimodal_v2.mp4) · [🖼️ 12 通道全分辨率图板](assets/w26_multimodal_board_ai55.png)

![Week 26 AI55_002 Lounge 10-Channel Multi-View Multi-Modal Showcase](assets/w26_ai55_10ch_multimodal_v2.gif)

- **Scene 2 — `AI043_001` Nordic Kitchen（10 通道实时同步预览）** · [🎬 HD MP4](assets/w26_ai043_10ch_multimodal_v2.mp4) · [🖼️ 12 通道全分辨率图板](assets/w26_multimodal_board_ai043.png)

![Week 26 AI043_001 Kitchen 10-Channel Multi-View Multi-Modal Showcase](assets/w26_ai043_10ch_multimodal_v2.gif)

- **Scene 3 — `3FO4K5IX34GN` OpenUSD Studio（10 通道实时同步预览）** · [🎬 HD MP4](assets/w26_studio_10ch_multimodal_v2.mp4) · [🖼️ 12 通道全分辨率图板](assets/w26_multimodal_board_studio.png)

![Week 26 3FO4K5IX34GN Studio 10-Channel Multi-View Multi-Modal Showcase](assets/w26_studio_10ch_multimodal_v2.gif)

<details>
<summary><b>🖼️ 展开直接在首页查看 3 张 12 通道全分辨率全景图板（含左右去畸变 94° 针孔视图 + 胸部 Depth/Seg + 25 Hz 41-DoF Parquet 运动学曲线）</b></summary>

#### AI55_002 Wine Lounge (`1600×1080`)
![AI55_002 12-Panel Full-Modality Board](assets/w26_multimodal_board_ai55.png)

#### AI043_001 Nordic Kitchen (`1600×1080`)
![AI043_001 12-Panel Full-Modality Board](assets/w26_multimodal_board_ai043.png)

#### 3FO4K5IX34GN OpenUSD Studio (`1600×1080`)
![3FO4K5IX34GN 12-Panel Full-Modality Board](assets/w26_multimodal_board_studio.png)

</details>

---

### Week 25：v2 零特权 2D/3D 语义提准实测对比（修复前 v1 vs 修复后 v2，Milestone 30）

| 场景 & Episode（全部 36 关键帧统计） | Mean `SigLIP` (`v1 → v2`) | 低分噪声 `<0.45` | 粘连串词 Bug | 机械臂误检 FP | 3D 物理先验违背 | 跨帧投票纠偏 |
|---|---:|---:|---:|---:|---:|---:|
| **`AI55_002` 酒廊 `ep00`** | `0.544` → **`0.913`** | `47.3%` → **`0.0%`** | `15.4%` → **`0.0%`** | `15.4%` → **`0.0%`** | `37.3%` → **`0.0%`** | `0` |
| **`AI55_002` 酒廊 `ep01`** | `0.589` → **`0.933`** | `39.6%` → **`0.0%`** | `13.5%` → **`0.0%`** | `22.2%` → **`0.7%`** | `41.1%` → **`0.0%`** | `1` |
| **`AI043_001` 厨房 `ep02`** | `0.716` → **`0.953`** | `25.2%` → **`0.0%`** | `11.7%` → **`0.0%`** | `0.9%` → **`0.0%`** | `32.4%` → **`1.0%`** | `9` |
| **`AI043_001` 厨房 `ep03`** | `0.807` → **`0.973`** | `16.7%` → **`0.0%`** | `19.9%` → **`0.0%`** | `0.0%` → **`0.0%`** | `30.8%` → **`0.8%`** | `13` |
| **`3FO4` 游乐厅 `ep04`** | `0.491` → **`0.896`** | `47.2%` → **`0.0%`** | `8.3%` → **`0.0%`** | `9.6%` → **`0.0%`** | `37.6%` → **`0.0%`** | `0` |
| **`3FO4` 游乐厅 `ep05`** | `0.505` → **`0.872`** | `49.1%` → **`0.0%`** | `4.5%` → **`0.0%`** | `6.8%` → **`0.0%`** | `34.7%` → **`0.0%`** | `0` |

![Week 25 v2 vs v1 Zero-Privilege 2D/3D Semantic Grounding Before vs After Across All 3 Scenes](assets/w25_v2_vs_v1_semantic_grounding_comparison.png)

---

### Week 24：纯传感器零特权逐帧 3D 场景理解（Stage 1–3 确定性几何核心库 + Stage 4 可插拔 `qwen25vl | gemini | geometry_only` 稠密标注 & Rerun 3D 点云/OBB 回放，Milestone 29）

> 🚀 **一键运行 & 在 Rerun 中查看纯传感器反投影的 3D 点云、PCA 3D OBB、法向支撑面与 3D Spatial QA**：
> ```bash
> conda activate embodied-mac
> # 1) 在 Rerun 中交互查看三套场景的逐帧 3D 场景理解（彩色反投影 3D 点云 + 拟合 3D OBB + 法向支撑面 + 可见 3D Scene Graph + 双语稠密 Caption & QA）
> rerun docs/lerobot_v2_w24_3d_understanding/w24_3d_understanding_w23_ep00_ai55_multi_obj_chain.rrd    # AI55_002 酒廊 (6.37 MB)
> rerun docs/lerobot_v2_w24_3d_understanding/w24_3d_understanding_w23_ep02_ai043_paperbag_push.rrd    # AI043_001 厨房 (4.28 MB)
> rerun docs/lerobot_v2_w24_3d_understanding/w24_3d_understanding_w23_ep04_studio_box32_toy_chain.rrd # 3FO4K5IX34GN 游乐厅 (5.24 MB)
>
> # 2) 命令行一键切换三种 Stage 4 后端（qwen25vl / gemini / geometry_only）
> python sim/w24_run_3d_understanding_pipeline.py --manifest_json <manifest.json> --dataset_root docs/lerobot_v2_w23_multiscene --out_rrd_dir docs/lerobot_v2_w24_3d_understanding --out_showcase_png assets/w24_framewise_3d_understanding_showcase.png --vlm_backend geometry_only
> # 切本地 Qwen2.5-VL-3B/7B（V100 或充足磁盘本地）：--vlm_backend qwen25vl --qwen_model Qwen/Qwen2.5-VL-3B-Instruct
> # 切新版 Gemini Interactions API（需 export GEMINI_API_KEY=...）：--vlm_backend gemini --gemini_model gemini-4-hydrogen
> ```

![Week 24 Frame-Wise Sensor-Driven 3D Scene Understanding Across All 3 Scenes](assets/w24_framewise_3d_understanding_showcase.png)

---

### Week 23：全三场景 MuJoCo 水密网格破面修复 + 3 场景 × 6 条自然语言 LeRobot v2 / Rerun `.rrd` & 4 宫格多模态 PBR 高清视频库（Milestone 28）

> 🚀 **Mac 本地一键回放全部 3 套场景 × 6 个交互 Rerun `.rrd` & 零破面实时 3D 交互**：
> ```bash
> conda activate embodied-mac
> # 1) 一键在 Rerun 中交互式回放全部 3 套真实 3D 场景的 6 条多自然语言多模态数据（3视角 PBR 160°鱼眼 + Depth/Normal/Flow/Seg + 41-DoF骨架 + 多物体实时3D盒 + 零特权VLM 2D/3D + 3D Scene Graph + 双语标注）
> rerun docs/lerobot_v2_w23_multiscene/w23_ep00_ai55_multi_obj_chain.rrd       # [AI55_002酒廊] 4轮单窗口连续切换：推摆件→推28号雕塑庆祝→摸29号雕塑挥手→搬摆件4.5m到咖啡桌
> rerun docs/lerobot_v2_w23_multiscene/w23_ep01_ai55_unseen_bottle395.rrd      # [AI55_002酒廊] 盲测未见酒瓶 4.5m 纯物理直立搬运放稳 + 挥手
> rerun docs/lerobot_v2_w23_multiscene/w23_ep02_ai043_paperbag_push.rrd        # [AI043厨房] 大理石台面原位牛皮纸袋纯物理推滑 (+27.2cm) + 挥手
> rerun docs/lerobot_v2_w23_multiscene/w23_ep03_ai043_bowl_touch_cheer.rrd     # [AI043厨房] 绕行全部8把餐椅 → 原位白碗触摸 + 庆祝
> rerun docs/lerobot_v2_w23_multiscene/w23_ep04_studio_box32_toy_chain.rrd     # [OpenUSD游乐厅] 多物体连续切换：推32号纸箱 (+10.3cm) → 摸玩具 + 挥手
> rerun docs/lerobot_v2_w23_multiscene/w23_ep05_studio_horse_toy24_chain.rrd   # [OpenUSD游乐厅] 绕兔耳椅找大树旁摇木马摸+庆祝 → 切书架摸24号玩具 + 挥手
>
> # 2) 本地零破面水密静态房间实时 3D 自然语言交互（三套房间全部已入库固定水密 STL，开箱即用！）
> mjpython sim/w21_humoto_nsm_v7_scene_agent.py --viewer --interactive --compiled_scene assets_compiled/ai55_002_lounge_v2
> mjpython sim/w21_humoto_nsm_v7_scene_agent.py --viewer --interactive --compiled_scene assets_compiled/ai043_kitchen_v2
> mjpython sim/w21_humoto_nsm_v7_scene_agent.py --viewer --interactive --compiled_scene assets_compiled/usd_3fo4_studio_v2
> ```

#### 1. 三套静态房间 MuJoCo 网格破面彻底修复（同机位 Before vs After）
![Week 23 MuJoCo Static-Scene Watertight Mesh Fix Before vs After](assets/w23_mujoco_mesh_fix_before_after.png)

#### 2. 全三场景 × 6 条自然语言多模态 PBR 数据集总览（`6/6 = 100%` 零瞬移全通）

| 场景资产 | Episode & 自然语言指令 | 25 Hz 帧数 / 时长 | 纯物理量化审计（零瞬移） | 零特权 VLM 检测 / `SigLIP` | Rerun `.rrd` & 4 宫格 PBR 视频 |
|---|---|---|---|---|---|
| **AI55_002 酒廊** (`.blend`) | `ep00`: 4 轮连续切换（推摆件 → 推 28 号雕塑庆祝 → 摸 29 号雕塑挥手 → 搬摆件 4.5 m 到咖啡桌挥手） | `2,928` 帧 (`117.1 s`) | `lift=+8.7cm`, `push=29.6cm`, `jump=3.06cm`, `0.0%` 抬脚 | `201` dets (`0.544`) | [`ep00.rrd`](docs/lerobot_v2_w23_multiscene/w23_ep00_ai55_multi_obj_chain.rrd) (`6.69 MB`) |
| **AI55_002 酒廊** (`.blend`) | `ep01`: 把吧台上的未见酒瓶搬到咖啡桌上直立放稳，然后挥挥手 | `1,600` 帧 (`64.0 s`) | `lift=+8.6cm`, `jump=3.13cm`, `0.0%` 抬脚 (`0.59 mm`) | `207` dets (`0.589`) | [`ep01.rrd`](docs/lerobot_v2_w23_multiscene/w23_ep01_ai55_unseen_bottle395.rrd) (`2.31 MB`) · [🎬 **AI55 HD MP4**](assets/w23_ai55_multiscene_showcase.mp4) |
| **AI043_001 厨房** (`.blend`) | `ep02`: 把台面上的牛皮纸袋推一下，然后挥挥手 | `723` 帧 (`28.9 s`) | `push=27.2cm`, `still_on_table=True`, `jump=0.96cm` | `222` dets (**`0.716`**) | [`ep02.rrd`](docs/lerobot_v2_w23_multiscene/w23_ep02_ai043_paperbag_push.rrd) (`3.35 MB`) |
| **AI043_001 厨房** (`.blend`) | `ep03`: 避开所有餐椅，走到白碗旁边摸一下，再庆祝一下 | `784` 帧 (`31.4 s`) | `8` 餐椅零碰绕行, `jump=0.01cm`, `100%` 直立 | `221` dets (**`0.807`**) | [`ep03.rrd`](docs/lerobot_v2_w23_multiscene/w23_ep03_ai043_bowl_touch_cheer.rrd) (`1.16 MB`) · [🎬 **AI043 HD MP4**](assets/w23_ai043_kitchen_showcase.mp4) |
| **3FO4K5IX34GN 游乐厅** (`.usda`) | `ep04`: 把 32 号纸箱推一下 → 走到玩具旁边摸一下，再挥挥手 | `1,250` 帧 (`50.0 s`) | `push=10.3cm`, `9` 实时物体, `jump=0.59cm` | `218` dets (`0.491`) | [`ep04.rrd`](docs/lerobot_v2_w23_multiscene/w23_ep04_studio_box32_toy_chain.rrd) (`2.24 MB`) |
| **3FO4K5IX34GN 游乐厅** (`.usda`) | `ep05`: 避开兔耳椅找大树旁摇木马摸+庆祝 → 走到书架摸 24 号玩具再挥手 | `1,200` 帧 (`48.0 s`) | 跨室多物体零碰切换, `jump=0.00cm`, `100%` 直立 | `222` dets (`0.505`) | [`ep05.rrd`](docs/lerobot_v2_w23_multiscene/w23_ep05_studio_horse_toy24_chain.rrd) (`2.23 MB`) · [🎬 **Studio HD MP4**](assets/w23_usd_studio_showcase.mp4) |

#### 3. 三套场景 Week-17 同款 1280×820 4 宫格多模态 PBR 高清展示视频（三视角 PBR + 160° 鱼眼零特权 VLM + Depth / Normal / Flow / Seg + 零幻觉双语标注）

![Week 23 3-Scene Multimodal PBR Hero Strip](assets/w23_multiscene_pbr_hero_strip.png)

- **Scene 1 — `AI55_002` Wine Lounge（4 轮连续多物体切换 + 未见酒瓶 4.5 m 直立搬运）** · [🎬 下载高清 MP4 (`7.61 MB`)](assets/w23_ai55_multiscene_showcase.mp4)

![Week 23 AI55_002 Lounge 4-Panel Multimodal PBR Showcase](assets/w23_ai55_multiscene_showcase.gif)

- **Scene 2 — `AI043_001` Nordic Kitchen（大理石台面牛皮纸袋纯物理推滑 `27.2 cm` + 绕 8 把餐椅摸白碗庆祝）** · [🎬 下载高清 MP4 (`6.33 MB`)](assets/w23_ai043_kitchen_showcase.mp4)

![Week 23 AI043_001 Kitchen 4-Panel Multimodal PBR Showcase](assets/w23_ai043_kitchen_showcase.gif)

- **Scene 3 — `3FO4K5IX34GN` OpenUSD Studio（32 号纸箱推滑 + 绕兔耳椅寻大树旁摇木马 + 书架 24 号玩具多轮切换）** · [🎬 下载高清 MP4 (`5.18 MB`)](assets/w23_usd_studio_showcase.mp4)

![Week 23 3FO4K5IX34GN Studio 4-Panel Multimodal PBR Showcase](assets/w23_usd_studio_showcase.gif)

---

### Week 22：全栈三路线闭环 — 盲测未见酒瓶 4.5 m 纯物理直立送达 + `push_object` 新原语 + 100% 零特权 PBR 160° 鱼眼视觉 3D 闭环 + 规模化多 Episode LeRobot v2 / Parquet & 一键 Rerun `.rrd`（Milestone 27）

> 🚀 **Mac 本地一键交互式体验（实时 3D 物理仿真 + 一键打开 Rerun 多模态时空回放）**：
> ```bash
> conda activate embodied-mac
> # 1) 一键在 Rerun 中打开 3 条已验证零瞬移真接触多模态 Episode（3视角 PBR 160°鱼眼 + Depth/Normal/Flow/Seg + 41-DoF 骨架 + 3D Scene Graph + 双语标注）
> rerun docs/lerobot_v2_w22_omninsmv7/w22_ep000000_prop170.rrd       # 吧台摆件 4.5 m 搬运 + 挥手
> rerun docs/lerobot_v2_w22_omninsmv7/w22_ep000001_bottle395.rrd     # 盲测未见酒瓶 4.5 m 搬运 + 直立轻放 (2.87 cm XY!)
> rerun docs/lerobot_v2_w22_omninsmv7/w22_ep000002_prop170_push.rrd  # 新增纯物理桌面推滑 (19.09 cm) + 挥手
> # 2) 实时 MuJoCo 3D 自然语言交互（单窗口不重启！自动加载全房可达多物体独立 freejoint，支持任意切换搬/推/摸/挥手/庆祝，内置 list / reset / quit 指令）
> mjpython sim/w21_humoto_nsm_v7_scene_agent.py --viewer --interactive                                      # AI55_002 客厅（3 个实时可动吧台物体 + 4 张桌台）
> mjpython sim/w21_humoto_nsm_v7_scene_agent.py --viewer --interactive --compiled_scene assets_compiled/usd_3fo4_studio_v2  # 游乐厅（9 个实时可动纸箱/玩具/书本）
> mjpython sim/w21_humoto_nsm_v7_scene_agent.py --viewer --prompt "把吧台上的摆件推一下，然后挥挥手"
> ```

| 路线 & 里程碑维度 | 核心实测结果（100% 真物理零瞬移 / 零特权） | 产物路径 |
|---|---|---|
| **路线 1：单窗口不重启多物体实时切换** | `--interactive` 自动实例化全房所有无重叠可达物体为独立 `freejoint` + 实时位姿追踪 + 编号/语义切换（`list`/`reset`）：**`AI55_002`（3 物体，0 重启连续 4 轮：推摆件 `21.69 cm` → 切 28 号雕塑推 `29.59 cm` 并庆祝 → 切 29 号雕塑触摸挥手 → 切回新位置摆件抓起 `+8.69 cm` 跨房 4.5 m 送达咖啡桌 `1.34 cm XY` 误差）`4/4 = 100%`**；**`usd_3fo4_studio_v2`（9 实时物体，静置漂移 `0.1 cm`）`2/2 = 100%`** | `sim/w21_humoto_nsm_v7_scene_agent.py`, `sim/w22_test_multi_object_interactive.py` |
| **路线 1：盲测未见酒瓶 `UNSEEN Bottle395`** | **4.5 m 跨室纯物理直立送达 `FULL PASS`**：起吊 `+8.59 cm`、`0.0%` 抬脚 (`0.59 mm`)、到桌 `25.43 N`、**XY 误差 `2.87 cm` / Z 误差 `0.51 cm` / 4 桌台触点 / `max_jump=3.13 cm`** | `sim/w21_humoto_nsm_v7_scene_agent.py` |
| **路线 1：新增 `push_object` + 跨三场景** | 吧台纯物理推滑 **`19.09 cm`**（留台零掉落、`max_jump=1.80 cm`、挥手全通）；零改代码跨场景 `AI043` 厨房（115 刚体盒）& `3FO4` USD 游乐厅（459 刚体盒）**`2/2 = 100%` 通关** | `sim/w22_record_episodes_and_cross_scene.py` |
| **路线 2：零特权 PBR 160° 鱼眼 3D 定位** | V100 SAPIEN 3 PBR 8 视角 + `GroundingDINO-tiny + SigLIP + Z-band Depth` **4/4 目标 3D 锁定**（`Sculpt28` `4.9 cm`/`1.00`, `Bottle395` `12.2 cm`/`0.99`, `Prop170` `27.6 cm`/`0.90`, `CoffeeTable top_z` **`0.14 cm`**/`1.00`）+ 闭环送达 | `assets/w22_zero_oracle_pbr_vision_grounding.png` |
| **路线 3：多 Episode LeRobot v2 + Rerun** | **`3` Episodes / `3,631` 帧 @ 25 Hz / `90` PBR 3 视角关键帧**（V100 批渲染 **`10.5 s/Ep`**）/ **`516` 零特权 2D/3D 检测（`SigLIP mean=0.688`）** / **`90/90` 零幻觉双语 Caption** + **3 个交互 `.rrd`** | [`docs/lerobot_v2_w22_omninsmv7/`](docs/lerobot_v2_w22_omninsmv7/) |

![Week 22 Route 2 Zero-Oracle PBR Fisheye Vision Grounding](assets/w22_zero_oracle_pbr_vision_grounding.png)

![Week 22 Route 3 Scaled Multi-Episode LeRobot v2 PBR Multimodal Showcase](assets/w22_scaled_lerobot_multiepisode_showcase.png)

![Week 22 Omni-NSM v7 PBR 4-Panel Animated Showcase](assets/w22_omninmsv7_pbr_showcase.gif)

---

### Week 21：`Omni-NSM v7` 全量公开 Adobe `HUMOTO-70` (140 条真实人-物交互) + 多高度 CG 0–2 kg 力矩 DR + 镜像对称深度收敛（Mac Suite A `11/11 = 100%` / 8 s 静立 `0.13 mm` 抬脚 / 真实房间 4/4 零跌倒 + `Prop170` 4.5 m 跨室零瞬移 `FULL PASS`！Milestone 26）

> 🚀 **Mac 本地一条命令启动最新 `Omni-NSM v7`（默认加载 `g1_15dof_humoto_nsm_v7_moe.onnx` + Plan B 扩散抓姿 + 50 Hz 触觉伺服 + LLM 任务图）**：
> ```bash
> conda activate embodied-mac
> # 单条复合自然语言指令（563 刚体盒真实房间：吧台真接触抓起 -> 4.5 m 跨室搬运 -> 咖啡桌精准轻放 -> 挥手）
> mjpython sim/w21_humoto_nsm_v7_scene_agent.py --viewer \
>   --prompt "把吧台上的摆件拿到咖啡桌上放稳，然后挥挥手"
> # 或进入实时自然语言对话模式（支持任意中/英文指令持续交互）
> mjpython sim/w21_humoto_nsm_v7_scene_agent.py --viewer --interactive
> ```

| 核心对比指标 | `Omni-NSM v6.0` (W20 v1) | `Omni-NSM v6.1` (W20 v2) | **`Omni-NSM v7` (Week 21 本版)** | 关键突破 |
|---|---|---|---|---|
| **运动先验数据规模** | 合成姿态 | 合成 + ZMP 静立 | **全量公开 Adobe `HUMOTO-70` (`140` 镜像条 / `74,302` 帧 / `24.77 min`)** | 真实人类 4D HOI |
| **V100 物理训练步数 / 并发** | `26.2M` / `1,024` | `35.0M` / `1,024` | **`118.9M` 步 / `2,048` 并发 (`48k–108.9k sps`)** | 4× 吞吐深度收敛 |
| **8.0 s 高吧台→低桌前伸静立** | `86.4%` 抬脚 (`108.6 mm` 跌倒) | 0–4 s `0%` (`>4.4 s` 共振跌倒) | **`0.0%` 抬脚 / `0.13 mm` 最大抬脚 / `0.0019 m/s` 滑移 (全 8 s 存活!)** | **98× 低滑移，根除共振** |
| **左右镜像对称性 (`piv- / piv+`)** | 存在偏航漂移 | `-0.84 rad` 直行左偏 | **`-0.88 / +0.89 rad` (`98.9%` 对称)，直行偏航仅 `-0.09 rad`** | **镜像对称 PPO** |
| **10 s 多阶段切态 + `2× ±35 N` 推搡** | 未通过 | 未通过 | **`100% PASS` (`Walk→Plant→Bwd→Pivot→Walk`)** | 跨模态无缝过渡 |
| **真实 563 刚体盒房间 `AI55_002` 存活** | `2/4` 跌倒 | `2/4` 跌倒 | **`4/4 (100.0%)` 全程直立零跌倒，`3/3` `0.0%` 抬脚纯物理起吊** | **零跌倒突破** |
| **4.5 m 零瞬移跨室搬运-放置-挥手** | 跨室跌倒 | 途中滑落/跌倒 | **`NL: Prop170 Carry+Wave FULL PASS` (`+10.95 cm` 起吊 / `7.68 cm` XY / `0.49 cm` Z / `max_jump=3.26 cm`)** | **全链路闭环达成** |

![Week 21 Omni-NSM v7 HUMOTO-70 Scene Benchmark](assets/w21_humoto_nsm_v7_scene_benchmark.png)

| V100 `118.9M` 物理步 HUMOTO-70 + 0–2 kg 力矩 DR 收敛曲线 | `Omni-NSM v7` (`K=8` MoE) 5×8 专家分化热力图（步态 `E0/E1/E4/E5/E7` vs 静立操作 `E2/E3/E6`） |
|---|---|
| ![Week 21 Training Curves](assets/w21_humoto_nsm_v7_training_curves.png) | ![Week 21 MoE Specialization](assets/w21_humoto_nsm_v7_moe_specialization.png) |

---

### Week 20 v2：`Omni-NSM v6.1` 双足扎根零踏步 + 全向移动操作单一 41-DoF MoE（V100 静立抬脚 `0.00%` / 滑移 `0.0024 m/s` 降 78× / Mode-1 纯物理抬升 `99.09%`！Milestone 25）

> 🚀 **Mac 本地一条命令启动最新 `Omni-NSM v6.1`（默认加载 `g1_41dof_omni_nsm_v6_1_moe.onnx`）+ Plan B 扩散抓姿 + LLM 任务图实时 3D 对话窗口**：
> ```bash
> conda activate embodied-mac
> # 单条复合自然语言指令
> mjpython sim/w20_unified_nl_scene_agent.py --viewer \
>   --prompt "把吧台上的摆件拿到咖啡桌上放稳，然后挥挥手"
> # 或进入实时自然语言对话模式（支持任意中/英文指令持续交互）
> mjpython sim/w20_unified_nl_scene_agent.py --viewer --interactive
> ```

| 核心对比指标 | `Omni-NSM v6.0` (旧基线) | `Omni-NSM v6.1` (本版升级) | 改进幅度 |
|---|---|---|---|
| **静立/抓取双脚抬起率 (`>1 cm`)** | `86.4%` (Mac 5s 实测，且跌倒) | **`0.00%`** (V100 1,024 并发) / **`0.0%`** (Mac 0–4s) | **根除原地踏步** |
| **静立/抓取足底滑移速度** | `0.1870 m/s` | **`0.0024 m/s`** (V100) / **`0.0121 m/s`** (Mac 实景抓瓶) | **降低 15×–78×** |
| **V100 1,024 并发存活 / 速度误差** | `99.91%` / `0.306 m/s` | **`99.97%`** (`3.71%` 整回合跌倒) / **`0.149 m/s`** | **速度精度 2.05×** |
| **Mode-1 纯物理抬升 `>6 cm` 成功率** | `0.9%` | **`99.09%`** (`14.44 cm` 终态抬升) | **+98.2 pp** |
| **Mode-2 抱物保持率 / 垂直起伏** | `63.6%` / `0.122 m/s` | **`72.7%` (`79.7%` DET-EVAL) / `0.0495 m/s`** | **起伏降低 59%** |

![Week 20 v2 Omni-NSM v6.1 Scene Benchmark](assets/w20_v61_unified_41dof_scene_benchmark.png)

| V100 Critic-Warmed 41-DoF PPO 收敛曲线（静立抬脚归零 `0.00%`） | 5×12 权重混合 MoE 专家分化热力图（静态扎根 vs 动态步态零重叠解耦！） |
|---|---|
| ![Week 20 v6.1 Training Curves](assets/w20_v61_omni_nsm_training_curves.png) | ![Week 20 v6.1 MoE Specialization](assets/w20_v61_omni_nsm_moe_specialization.png) |

<details>
<summary>📂 保留历史基线：Week 20 v1 (`Omni-NSM v6.0`) 评测与收敛图（点击展开）</summary>

![Week 20 Unified 41-DoF Omni-NSM v6 Scene Benchmark](assets/w20_unified_41dof_scene_benchmark.png)

| V100 `v6.0` 收敛曲线 | `v6.0` 4×12 MoE 热力图 |
|---|---|
| ![Week 20 Training Curves](assets/w20_omni_nsm_v6_training_curves.png) | ![Week 20 MoE Specialization](assets/w20_omni_nsm_v6_moe_specialization.png) |

</details>

---

### Week 19 Plan B：原生 Inspire 五指 `DexGraspAnything-Inspire` 物理引导扩散模型（ONNX 提速 `8.9×–17.7×`，零样本未见 3D 物体纯物理起吊 `+14.98 cm`！Milestone 24）

> 🚀 **Mac 本地一条命令直接用 Plan B 扩散 ONNX + 完整房间网格打开 MuJoCo 3D 实时交互窗口**：
> ```bash
> conda activate embodied-mac
> mjpython sim/w18_true_contact_dex_agent.py --viewer --prompt "把吧台上的摆件拿到咖啡桌上放稳，然后挥挥手"
> ```

![Week 19 Plan A vs Plan B Benchmark](assets/w19_planA_vs_planB_benchmark.png)

| V100 240 轮扩散 + 可微物理损失收敛曲线（ERF 穿模骤降 96%） | 严格盲测未见 3D 物体零样本 Inspire 五指抓姿（`ERF=0.00 mm / FC=0.97–0.98`） |
|---|---|
| ![Week 19 Diffusion Training Curves](assets/w19_dexgrasp_training_curves.png) | ![Week 19 Unseen 3D Grasp Gallery](assets/w19_dexgrasp_unseen_3d_gallery.png) |

---

### Week 18 Plan A：零瞬移真接触！`DexGraspAnything` + Inspire 五指纯物理触碰起吊-4.5 米跨室搬运-零穿桌轻放（Milestone 23）

> 🚀 **一行命令在 Rerun 中逐帧检查“无隔空吸附 → 指腹贴面真实接触 → 纯物理起吊 `+11.98 cm` → 10 指跨室纯物理搬运 → 咖啡桌外 23 cm 零穿桌轻放”**：
> ```bash
> conda activate embodied-mac
> rerun assets/w18_true_contact_prop170.rrd
> ```

![Week 18 6-Stage True-Contact PBR Verification Strip (Third-Person + Chest 160-deg Inspire Close-Up)](assets/w18_true_contact_closeup_strip.png)

> 🎬 **4 面板多模态 PBR 高清视频（零瞬移真接触 `ai55_002_prop_170 → ai55_002_furniture_109`）**：[`assets/w18_true_contact_prop170_showcase.mp4`](assets/w18_true_contact_prop170_showcase.mp4)

| 全程 50 s 纯物理接触力 / 物体高度 / 指尖开度零瞬移审计曲线 | 跨室搬运瞬间（10 指紧贴物体双侧壁零间隙、零穿模） |
|---|---|
| ![Week 18 Contact Audit Plot](assets/w18_true_contact_prop170_contact_audit.png) | ![Week 18 Hero Panel](assets/w18_true_contact_prop170_hero.png) |

---

### Week 17 G1 29-DoF + Inspire 五指灵巧手 × `AI55_002.blend` 零残影多模态 PBR / 零特权 VLM / LeRobot v2 / Rerun 闭环（Milestone 22）

> 🚀 **一行命令在 Rerun 中交互式浏览全 3D 骨骼 + 64 连杆 + 3 视角 `160°` 鱼眼 RGB/Depth/Normal/光流/分割 + 零特权 2D/3D BBox + 3D Scene Graph + 无幻觉双语逐帧 Caption**：
> ```bash
> conda activate embodied-mac
> rerun assets/w17_ai55_002_dex_multimodal.rrd
> ```

![Week 17 AI55_002 G1-29DoF + Inspire 5-Finger Multimodal PBR 4-Panel Showcase](assets/w17_ai55_002_dex_multimodal_showcase.gif)

> 🎬 **4 面板多模态 PBR 高清视频（SAPIEN 3 Vulkan PBR 第三视角 + 头部 160° 鱼眼零特权 GroundingDINO+SigLIP + 胸口 160° 五指抓花束特写 + Depth/Normal/Flow/Seg + 防幻觉双语标注）**：[`assets/w17_ai55_002_dex_multimodal_showcase.mp4`](assets/w17_ai55_002_dex_multimodal_showcase.mp4)
> 🖐️ **V100 `mujoco_warp` 纯物理 Inspire 五指抓握-举升-放手 RL 评估视频（`100% 8/8` 举升 `+23.34 cm` / 零吸附，W&B [`sexdrb2t`](https://forge.coreweave.com/wandb/wastoon/OmniEmbodiedAISimulation/runs/sexdrb2t)）**：[`assets/g1_29dof_inspire_dex_grasp_eval.mp4`](assets/g1_29dof_inspire_dex_grasp_eval.mp4)

| 4 面板多模态英雄帧（手握原位花束零残影 + 10 指特写 + 全传感器通道） | 全程 4 阶段实景抽帧对比（接近 → 搬运 → 摸中岛吧台 → 五指挥手） |
|---|---|
| ![Week 17 Hero Panel](assets/w17_ai55_002_dex_hero.png) | ![Week 17 4-Stage Contact Sheet](assets/w17_ai55_002_dex_contact_sheet.png) |

| `AI55_002.blend`（563 刚体盒）G1-29DoF+Inspire5F 多样化指令实测 | 物理安全审计（全场景 563 刚体碰撞盒） | 2D ESDF 轨迹与离线 Blender 零残影高画质渲染 |
|---|---|---|
| **① 复合 5 步长指令（原位搬花束 → 摸中岛吧台 → 挥手）**<br>`"找到咖啡桌上的花瓶摆件，避开所有扶手椅和高脚凳把它搬到另一张咖啡桌上放稳，然后走到中岛吧台旁边摸一下再挥挥手"` | **`survived=True \| succ=True`<br>`pen=0.00 mm \| cols=0 \| min_esdf=+0.550 m`<br>`指尖开度 4.6–9.6 cm \| 落点 0.49 cm`** | ![Ep1 ESDF](assets/w17_dex_ai55_compound_vase_carry_esdf_nav.png)<br>![Blender Hero](assets/w17_ai55_002_blender_hero.png) |
| **② 吧台原位酒瓶搬运至咖啡桌**<br>`"找到吧台上的酒瓶，避开家具把它搬到咖啡桌上放稳"` | **`survived=True \| succ=True`<br>`pen=0.00 mm \| cols=0 \| min_esdf=+0.636 m`<br>`指尖开度 4.6–9.6 cm \| dur=38.8 s`** | ![Ep2 ESDF](assets/w17_dex_ai55_bottle_island_esdf_nav.png) |
| **③ 跨室大盆栽巡检 + 高脚椅触摸 + 挥手**<br>`"绕过所有桌椅，先到室内大盆栽旁边巡检一下，再找到高脚酒吧椅走过去摸一下最后挥挥手"` | **`survived=True \| succ=True`<br>`pen=0.00 mm \| cols=0 \| min_esdf=+0.500 m`<br>`全场景零碰撞 \| dur=60.6 s`** | ![Ep3 ESDF](assets/w17_dex_ai55_plant_chair_wave_esdf_nav.png) |

---

### Week 16 零自造 + 全场景几何真碰撞 + 开放自然语言原位交互（Milestone 21）：跨 `.blend` 与 OpenUSD 双资产 `3/3` 全场景 `0.00 mm / 0` 碰撞实景视频

> 🗣️ **直接用你自己的中/英文自然语言测试机器人在真实 Blender/USD 房间里的自主视觉探索、避障与原位交互**：
> ```bash
> conda activate embodied-mac
>
> # 1) 交互式实时对话 + 3D 窗口模式（在终端连续输入任意中文/英文指令实时看 G1 反应！）
> mjpython sim/w16_open_scene_agent.py \
>   --compiled_scene assets_compiled/usd_3fo4_studio_v2 \
>   --mjcf assets_robots/g1_description/g1_23dof.xml \
>   --interactive --viewer
>
> # 2) 单句开放自然语言测试（AI043 厨房原位搬碗 / USD 游乐厅搬箱或摸摇木马）
> mjpython sim/w16_open_scene_agent.py \
>   --compiled_scene assets_compiled/ai043_kitchen_v2 \
>   --mjcf assets_robots/g1_description/g1_23dof.xml \
>   --prompt "在厨房里找到台面上的白色陶瓷碗，避开所有餐椅走过去把它搬到餐桌上，然后挥挥手" \
>   --viewer
> ```

| 场景 & 开放自然语言指令 | 零自造 Blender 4.5 EEVEE Next 实景视频（`.gif` / `.mp4`） | 全场景 ESDF 轨迹与 160° 鱼眼发现 |
|---|---|---|
| **① OpenUSD 游乐厅（459 刚体盒，9 米跨室原位搬箱）**<br>`"找到房间里的纸箱，避开所有家具和桌子把它搬到椭圆桌上放稳"`<br>**`pen=0.00 mm \| cols=0 \| min_esdf=+0.421 m \| SigLIP=0.971 \| 落点 5.5 cm`** | ![Week 16 USD In-Situ Box](assets/w16_usd_in_situ_box_blender.gif)<br>[🎬 完整 MP4](assets/w16_usd_in_situ_box_blender.mp4) | ![USD Box ESDF](assets/w16_usd_in_situ_box_esdf_nav.png)<br>![USD Box Fisheye](assets/w16_usd_in_situ_box_fisheye_discovery.png) |
| **② Blender 厨房 `AI043_001`（115 刚体盒，多跳探索原位搬碗绕 8 餐椅+挥手）**<br>`"在厨房里找到台面上的白色陶瓷碗，避开所有餐椅走过去把它搬到餐桌上，然后挥挥手"`<br>**`pen=0.00 mm \| cols=0 \| min_esdf=+0.321 m \| Hop 1 发现 9.2 cm`** | ![Week 16 Kitchen In-Situ Bowl](assets/w16_kitchen_in_situ_bowl_blender.gif)<br>[🎬 完整 MP4](assets/w16_kitchen_in_situ_bowl_blender.mp4) | ![Kitchen Bowl ESDF](assets/w16_kitchen_in_situ_bowl_esdf_nav.png)<br>![Kitchen Bowl Fisheye](assets/w16_kitchen_in_situ_bowl_fisheye_discovery.png) |
| **③ OpenUSD 游乐厅（459 刚体盒，空间关系指代原位摸摇木马+挥手）**<br>`"避开所有兔耳椅和桌子，找到大树旁边的摇木马，走过去摸一下再挥挥手"`<br>**`pen=0.00 mm \| cols=0 \| min_esdf=+0.271 m \| 避开落地弧形柱体`** | ![Week 16 USD Rocking Horse](assets/w16_usd_rocking_horse_blender.gif)<br>[🎬 完整 MP4](assets/w16_usd_rocking_horse_blender.mp4) | ![USD Horse ESDF](assets/w16_usd_rocking_horse_esdf_nav.png) |

---

### Week 15 跨资产零改代码盲测（Milestone 20）：全新未见 312-Actor OpenUSD 游乐厅（`3FO4K5IX34GN/world.usda`）零样本零穿模迁移 + Blender 4.5 EEVEE Next 实景视频

![Week 15 Unseen 312-Actor OpenUSD Studio Blender 4.5 EEVEE Next Interaction Video: Zero-Code-Change Zero-Penetration Carry](assets/w15_usd_3fo4_studio_blender.gif)

> 🎬 **全新未见 OpenUSD 场景 Blender 4.5 EEVEE Next 完整高清交互视频（96 帧 / 854×480，`0.00 mm` 穿模 / `3.2 cm` 放置误差 / `VLM=8.71/10`）**：[`assets/w15_usd_3fo4_studio_blender.mp4`](assets/w15_usd_3fo4_studio_blender.mp4)

![Week 15 Unseen OpenUSD Studio Blender 4.5 EEVEE Next Hero Render](assets/w15_usd_3fo4_studio_blender_hero.png)

| 全自动 2D ESDF 避障路径（312-Actor OpenUSD） | 随机出生点 160° 鱼眼 + SigLIP 零真值视觉发现（`18.4 cm`） |
|---|---|
| ![Week 15 OpenUSD ESDF Navigation Map](assets/w15_usd_3fo4_studio_esdf_nav.png) | ![Week 15 OpenUSD Fisheye Visual Discovery](assets/w15_usd_3fo4_studio_fisheye_discovery.png) |

---

### Week 14 通用多形状/多原语小脑（Milestone 19）：V100 32GB `mujoco_warp 4.1.0` 2,048 并发分层通才策略（33.6 cm 高纸袋 / 10 cm 窄杯 / 3.8 kg 餐椅 / 24 cm 陶瓷碗）

![Week 14 V100 2,048-Env Hierarchical Generalist 4-Primitive Zero-Shot Mac Sim2Sim Showcase](assets/w14_generalist_4primitives.gif)

> 🎬 **单一通才 ONNX 四原语严格直立零样本 Sim2Sim 四宫格高清视频（960×640 @ 25 FPS）**：[`assets/w14_generalist_4primitives.mp4`](assets/w14_generalist_4primitives.mp4)

![Week 14 V100 2,048-Env Training Curve & Mac Zero-Shot Strict-Upright 4-Primitive Benchmark](assets/w14_generalist_benchmark.png)

---

### Week 13 零硬编码通用场景编译与出生点主动视觉发现（Milestone 18）：`AI043_001` 真实厨房 40D Local-ESDF 零穿模闭环

![Week 13 Zero-Handcode AI043 Kitchen Blender 4.5 EEVEE Next Interaction Video](assets/w13_ai043_kitchen_blender.gif)

> 🎬 **Week 13 零硬编码 `AI043_001` 厨房 Blender 4.5 EEVEE Next 完整高清视频（121 帧，`6.01 → 0.00 mm` 穿模 / `15 → 0` 碰撞）**：[`assets/w13_ai043_kitchen_blender.mp4`](assets/w13_ai043_kitchen_blender.mp4)

| 零硬编码全自动 2D ESDF 导航图 | 随机出生点 160° 鱼眼 + SigLIP 零真值发现（`7.8 cm`, `conf=0.995`） |
|---|---|
| ![Week 13 AI043 ESDF Map](assets/w13_ai043_kitchen_esdf_nav.png) | ![Week 13 AI043 Fisheye Discovery](assets/w13_ai043_kitchen_fisheye_discovery.png) |

> ⚡ **一键复现 Week 13 ~ Week 15 零改代码跨资产闭环与 V100 多原语通才训练**：
> ```bash
> conda activate embodied-mac
> # 1) 零改代码编译任意 .blend 或 OpenUSD .usda 静态场景（自动提取 ESDF / 出生点 / 桌面 / 原生静物 STL）
> /Applications/Blender.app/Contents/MacOS/Blender --background --python sim/universal_scene_compiler.py -- \
>   --input /path/to/world.usda --out_dir assets_compiled/my_scene --scene_name my_scene
>
> # 2) Week 13/15：零真值出生点 160° 鱼眼视觉发现 → ESDF 导航 → 40D Local-ESDF 双环零穿模自迭代 → Blender 视频
> python sim/w13_zero_handcode_scene_agent.py \
>   --compiled_scene assets_compiled/usd_3fo4_studio \
>   --source_asset /path/to/world.usda \
>   --object_query "storage box" \
>   --init_residual_ckpt checkpoints/w13_ai043_kitchen_local_esdf_residual.pt \
>   --spawn_seed 1 --outer_rounds 2 --tag w15 \
>   --export_blend /path/to/output_G1.blend --render_blender_video
>
> # 3) Week 14：V100 32GB 2,048 并发分层通才多原语训练 & Mac 严格直立零样本 4 原语评测
> python train/w14_train_generalist_mjwarp.py --mjcf assets_robots/g1_description/g1_23dof.xml \
>   --gait_bank motion_prior/g1_ai4anim_gait_bank_v2.npz --omni_onnx checkpoints/g1_23dof_omni_nsm_v5_mjwarp.onnx --num_envs 2048 --iterations 110
> python sim/w14_generalist_multi_primitive_eval.py --onnx checkpoints/g1_23dof_w14_generalist_mjwarp.onnx --trials 8
> ```

---

### Week 12 场景自适应零穿模闭环（Milestone 17）：物理硬约束 + VLM 外环语义 Critic 驱动 Residual PPO + 抓握真实 Blender 原生陶瓷碗

![Week 12 Real Blender 4.5 EEVEE Next Full Interaction Video: Unitree G1 Carrying Native White Ceramic Bowl Zero-Collision](assets/w12_blender_native_interaction.gif)

> 🎬 **Blender 4.5 EEVEE Next 实景交互完整高清视频（原生白色陶瓷碗零穿模抓握-绕椅搬运-放稳，13.1 s / 854×480）**：[`assets/w12_blender_native_interaction.mp4`](assets/w12_blender_native_interaction.mp4)

![Week 12 Real Blender 4.5 EEVEE Next Hero Render: Unitree G1 Carrying Native White Ceramic Bowl Zero-Collision](assets/w12_blender_native_hero.png)

![Week 12 Real Blender 4.5 EEVEE Next 6-Phase Storyboard: Native White Ceramic Bowl Adaptation](assets/w12_blender_native_eevee_filmstrip.png)

![Week 12 Bi-Level Scene-Adaptive Residual PPO Convergence & 3-Object Native Generalization Dashboard](assets/w12_bilevel_convergence.png)

![Week 12 Before vs After Scene-Adaptive Residual PPO Comparison](assets/w12_bilevel_before_vs_after.gif)

> 📹 **Before（冻结 Omni-NSM 穿模 7.03mm / 23 撞）vs After（双环 Residual PPO 0.00mm / 0 撞）对比高清视频**：[`assets/w12_bilevel_before_vs_after.mp4`](assets/w12_bilevel_before_vs_after.mp4) ｜ 📊 **W&B 全程在线观测面板**：[`wandb/wastoon/omni-embodied-g1-hoi/runs/0b2xsch6`](https://forge.coreweave.com/wandb/wastoon/omni-embodied-g1-hoi/runs/0b2xsch6)

> ⚡ **一键复现 Week 12 双环在线 Residual PPO 与 Blender 原生静物烘焙**：
> ```bash
> conda activate embodied-mac
> # Mac 端运行 3 轮内外双环 Residual PPO + 外环 SigLIP/Qwen2.5 VLM Critic + W&B 在线同步 + Blender 无损烘焙
> python sim/w12_bilevel_residual_ppo.py \
>   --primary_object white_ceramic_bowl --outer_rounds 3 --rollouts_per_round 18 \
>   --critic_backend siglip_qwen_mps --wandb_mode online \
>   --export_blend ~/Downloads/AI43_001/AI043_001_G1_Adapted_NativeObj.blend
>
> # 渲染任意烘焙后的 Blender 工程为 EEVEE Next 完整交互视频 (.mp4 + .gif)
> python sim/blender_render_video.py \
>   --blend ~/Downloads/AI43_001/AI043_001_G1_Adapted_NativeObj.blend \
>   --out_mp4 assets/w12_blender_native_interaction.mp4 --out_gif assets/w12_blender_native_interaction.gif
>
> # V100 32GB 云端运行 2,048 并发 mujoco_warp 内环高吞吐残差 PPO 适配
> python train/w12_scene_residual_ppo_mjwarp.py --num_envs 2048 --object_key white_ceramic_bowl --outer_rounds 3
> ```

---

### Week 11 真实场景突破（Milestone 16）：真实 LLM 任务图 + `160°` 鱼眼视觉 + 真实 Blender 北欧厨房双向物理交互

![Week 11 Real Blender 4.5 EEVEE Next Full Kitchen Interaction Video: Carry + Place + Wave](assets/w11_blender_kitchen_interaction.gif)

> 🎬 **Blender 4.5 EEVEE Next 实景交互完整高清视频（北欧厨房搬运-橡木餐桌放置-挥手直立，22.5 s / 854×480）**：[`assets/w11_blender_kitchen_interaction.mp4`](assets/w11_blender_kitchen_interaction.mp4)

![Week 11 Real Blender 4.5 EEVEE Next Hero Render: Unitree G1 Carrying Crate Across AI043_001 Kitchen](assets/w11_blender_kitchen_hero.png)

![Week 11 Real Blender 4.5 EEVEE Next 6-Frame Studio Storyboard](assets/w11_blender_eevee_filmstrip.png)

![Week 11 Real Blender Kitchen MuJoCo Dual-View Showcase (160-deg Fisheye RGB-D + Studio View)](assets/w11_kitchen_mujoco_dualview.gif)

> 📹 **真实厨房双屏高清视频（左：`160°` 鱼眼 RGB + 径向深度，右：真实北欧厨房 3D 视角）**：[`assets/w11_kitchen_mujoco_dualview.mp4`](assets/w11_kitchen_mujoco_dualview.mp4)

![Week 10/11 Camera Upgrade: 68-deg Pinhole vs 160-deg Equidistant Fisheye + Unwarped SigLIP Tangent Crops](assets/w10_fisheye160_vs_pinhole.png)

> 🏠 **macOS 一键体验三大升级入口（`mjpython`）**：
> ```bash
> conda activate embodied-mac
> # 1) Week 11：真实 Blender 厨房（AI043_001）实时自然语言交互（按 '[' / ']' 切摄影机/鱼眼视角）
> mjpython sim/w11_blender_kitchen_sim.py --mjcf assets_robots/g1_description/g1_23dof.xml --kitchen_assets assets_kitchen --viewer
>
> # 2) Week 10：160° 鱼眼零真值视觉 + LLM 多步任务图（双手+障碍物全可见，动作结束稳态不倒）
> mjpython sim/w10_visual_hoi_sim.py --mjcf assets_robots/g1_description/g1_23dof.xml --camera fisheye160 --prompt "把红色箱子搬到蓝色平台上，放稳后挥挥手" --viewer
>
> # 3) Week 9：LLM 任务图交互大脑（已根治启动跌倒与收尾倾倒，支持本地 Qwen2.5 MPS 或配置 GEMINI_API_KEY / OPENAI_API_KEY）
> mjpython sim/w9_nl_brain_sim.py --mjcf assets_robots/g1_description/g1_23dof.xml --viewer
> ```

---

### Week 10 终极闭环（Milestone 15）：零真值第一视角 RGB-D + 预训练 `SigLIP` 开放词表 3D 视觉定位自主搬运

彻底摆脱物体与桌台真值（Oracle）坐标，让 Unitree G1 真正**“听懂自然语言 + 用眼睛看着环境中的物体”**在含黄色干扰箱与随机互换颜色平台的房间内自主完成 **头部主动视觉搜寻 → 开放词表 3D 定位 → 接近抓取 → 视觉对准搬运 → 精准轻放与 3.0 s 稳态站立**（全流程驱动仍运行在单一 `Omni-NSM v5` 小脑上）：

- **严格零真值保证（Zero-Oracle）**：推理与规划全程严禁读取 `data.qpos[30:37]`（箱子真值位姿）与 `data.mocap_pos[table_*]`（桌台真值位姿）；源箱与目标平台完全由 `head_rgbd_cam` 渲染的原始 RGB + 深度图经针孔反投影与透视补偿重建，抱箱盲区则完全依靠 G1 自身双掌前向运动学（FK）与平滑速度滤波闭环控制。
- **V100 预训练 `SigLIP` 开放词表 3D 定位实测（`sim/w10_siglip_v100_verify.py` → `assets/w10_siglip_v100_eval.json`）**：在 V100 上采用类别无关深度突变自底向上候选框提取（零颜色规则、零提示词泄露）+ 预训练 `google/siglip-base-patch16-224` 图文语义匹配，在 8 组中英文指代（含近邻黄色干扰箱与随机左右蓝/绿平台）上达到 **`8/8 (100.0%)`** 准确率、均值 3D 定位误差 **`9.51 cm`**（红箱 `1.4–2.1 cm`）、均值延迟 `76.1 ms`（稳态 `23–42 ms`）。
- **Mac 10 组随机零真值端到端闭环视觉 HOI 实测（`sim/w10_visual_hoi_sim.py` → `assets/w10_visual_hoi_eval.json`）**：**`10/10 (100%)`** 锁定目标红箱（均值 3D 误差 **`0.28 cm`**，100% 拒识黄色干扰箱）、**`10/10 (100%)`** 锁定目标平台（均值 3D 误差 **`5.61 cm`**）、**`8/10 (80.0%)`** 全链路成功放稳并笔直站立 3.0 s（均值放置误差 **`9.89 cm`**，追平有真值坐标的 Week 8 v5！）。

![Week 10 Zero-Oracle Egocentric RGB-D + Open-Vocab VLM 3D Grounding Dual-View Showcase](assets/w10_visual_hoi_dualview.gif)

> 📹 **第一视角 RGB+BBox+Depth × 第三视角同步双屏高清视频**：[`assets/w10_visual_hoi_dualview.mp4`](assets/w10_visual_hoi_dualview.mp4)

![Week 10 Zero-Oracle Dual-View 6-Frame Storyboard](assets/w10_visual_hoi_filmstrip.png)

![Week 10 V100 Pretrained SigLIP Open-Vocabulary 3D Grounding 8-Scene Verification Grid](assets/w10_siglip_grounding_grid.png)

![Week 10 Multi-Frame Filtered Egocentric RGB-D 3D Grounding Telemetry](assets/w10_visual_hoi_telemetry.png)

| 评测维度 | 测试环境 & 视觉后端 | 视觉锁定 / 识别率 | 均值 3D 定位误差 | 端到端闭环成功率（放后 3.0 s 站稳） | 最终放置均值误差 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **开放词表 VLM 3D 定位（8 随机多干扰场景）** | V100 EGL · `google/siglip-base-patch16-224` | **`8/8 (100.0%)`** | **`9.51 cm`**（红箱 `1.4–2.1 cm`） | —（延迟 `23–42 ms` 稳态） | — |
| **端到端零真值视觉 HOI（10 随机房间 + 干扰箱）** | Mac MuJoCo 4.1 · `head_rgbd_cam` + `Omni-NSM v5` | **红箱 `10/10` · 平台 `10/10`** | **红箱 `0.28 cm` · 平台 `5.61 cm`** | **`8/10 (80.0%)`**（追平 Oracle 基线！） | **`9.89 cm`** |

> 👁️ **macOS 一键体验 Week 10 零真值第一视角视觉闭环（`mjpython --viewer` 实时交互 & 全量 10 轮基准评测）**：
> ```bash
> conda activate embodied-mac
> # 实时 3D 交互窗口（按 '[' / ']' 可切 G1 头部第一视角 head_rgbd_cam，终端可随时输入新指令！）
> mjpython sim/w10_visual_hoi_sim.py --mjcf assets_robots/g1_description/g1_23dof.xml --prompt "把红色箱子搬到蓝色平台上" --seed 0 --viewer
> # 全量 10 轮随机零真值闭环基准 + 双屏高清视频渲染
> python sim/w10_visual_hoi_sim.py --mjcf assets_robots/g1_description/g1_23dof.xml
> ```

---

### Week 9 交互里程碑（Milestone 14）：自然语言交互大脑（多步规划 + 2D A* 避障 + 实时中途打断重规划）

基于单一 `Omni-NSM v5` 全能小脑搭建无视觉自然语言交互大脑（`sim/w9_nl_brain_planner.py` + `sim/w9_nl_brain_sim.py`），将任意中/英文复合自然语言指令解析为行为树 `[Navigate(run/walk) → Pick → CarryTo → Place → PerformSkill(kimodo/hybrik)]`，结合 2D 占据栅格 A* 避障与 `sync_gait_phase_to_pose` 32-bin 步态相位匹配器消除跨模式切换踏空，支持任务执行期间**实时中途改指令在线重规划**：

![Week 9 Natural-Language Brain + Single Omni-NSM v5 Showcase](assets/w9_nl_brain_showcase.gif)

> 📹 **高清端到端视频（`"快跑到红色箱子旁边，把它搬到右侧蓝色平台上，然后停下来挥挥手"`）**：[`assets/w9_nl_brain_showcase.mp4`](assets/w9_nl_brain_showcase.mp4)
>
> 🗣️ **macOS 一键体验：Week 9 终端自然语言对话 + 3D 实时交互窗口（支持中途打断改指令，`mjpython`）**：
> ```bash
> conda activate embodied-mac
> mjpython sim/w9_nl_brain_sim.py --mjcf assets_robots/g1_description/g1_23dof.xml --viewer
> ```

![Week 9 Natural-Language Brain 6-Frame Keyframe Storyboard](assets/w9_nl_brain_filmstrip.png)

![Week 9 Top-Down 3-Zone 2D A* Room Execution Map](assets/w9_nl_brain_map.png)

| Task | 自然语言指令类型（12 项多步复合实测，目标 `≥ 85%`） | 完成节点 | 落点误差 | 结果 |
| :---: | :--- | :---: | :---: | :---: |
| 1 | 中文快跑减速 → 搬运至右蓝平台 C → 停稳挥手 | `3/3` | `24.9 cm` | **✅** |
| 2 | HybrIK 视频动作走两步 → A 区箱子搬去 B 区 | `2/2` | **`6.9 cm`** | **✅** |
| 3 | 左手挥手 → 搬运至左绿平台 B → 深蹲 → 太极 | `4/4` | **`7.5 cm`** | **✅** |
| 4 | 未见英文改写：`Sprint to the red box, haul it onto right blue, throw two punches` | `3/3` | `23.9 cm` | **✅** |
| 5 | 未见英文改写：`Greet me with a wave, relocate to left green table, crouch once` | `3/3` | `16.3 cm` | **✅** |
| 6 | 搬运至 C 区蓝台 → 放稳打两拳 → 挥手 | `3/3` | `22.7 cm` | **✅** |
| 7 | 先深蹲 → 搬运至 B 区绿台 → 跳一段视频街舞 | `3/3` | `17.4 cm` | **✅** |
| 8 | 先迈大步走 2 秒 → 搬运至右蓝台（大步长横向偏航 `63 cm` 实证边界） | `2/3` | — | ❌ |
| 9 | 四技能连续串烧（挥手 → 深蹲 → 拳击 → 太极） | `4/4` | — | **✅** |
| 10 | 搬运至左绿台 + **途中 `+30 N` 侧推** → 打一段太极 | `2/2` | **`7.0 cm`** | **✅** |
| 11 | **实时中途打断重规划**：搬往 B 区途中改口改搬至 C 区蓝台并深蹲 | `2/2` | **`6.6 cm`** | **✅** |
| 12 | **实时中途打断重规划**：打太极途中喊停并改为搬运至 B 区绿台后挥手 | `2/2` | **`9.9 cm`** | **✅** |
| **汇总** | **12 项全自动闭环（含 `2/2` 实时中途打断重规划 + `+30 N` 抗推）** | — | — | **`11/12 (91.7%)`** |

---

### Week 8 终极合体（Milestone 13 · v5 `Omni-NSM` + v1/v2/v4 完整留档）：单一 $K=12$ MoE 全能神经状态机小脑

为解决“物理搬运专用策略与自由动作库分离、跨技能硬切风险高”的问题，**Week 8 v5（`Omni-NSM`，`train/omni_nsm_network.py` / `train/g1_23dof_mjwarp_omni_nsm_v5_train.py` / `sim/g1_23dof_omni_nsm_v5_sim.py` / [W&B `omninsmv5k12upcycle`](https://forge.coreweave.com/wandb/wastoon/omni-embodied-g1-hoi/runs/omninsmv5k12upcycle)）** 采用 **MoE Upcycling** 将已验证的 Week 8 v4 物理 HOI 专家（`E0..E7`）与 Week 7 v2 通用动作库专家（`E8..E11`，保留精确缩放 `[0.22]*13+[0.25]*10`）融合成**单一 `1.15M` 参数 $K=12$ 权重混合专家 ONNX（`checkpoints/g1_23dof_omni_nsm_v5_mjwarp.onnx`）**，在 V100 `mujoco_warp 4.1.0`（2,048 并发，`1.97M` 步）上协同训练 `K=4` 动作库特化门控（`E8..E11 = [25.0%, 24.6%, 25.5%, 25.0%]` 均衡激活），在 Mac 原生 `MuJoCo 4.1.0` 三大套件全项通过：

- **Suite A（通用动作库 + 跨源硬切）**：**`13/13 (100.0%)`** 全库存活、均值 23-DoF RMSE **`5.11°`**（甚至优于原 W7 v2 的 `5.51°`！）、**`8/8 (100.0%)`** 任意跨源硬切零跌倒！
- **Suite B（真实物理拾取-搬运-放置 + 3.0 s 站稳）**：**`8/10 (80.0%)`** 严格通关、**`2/2 (100.0%)`** `±30 N` 侧推抗扰、左右膝不对称 **`0.47°`**、上肢高频抖动 **`1.45%`**、放后 3.0 s 俯仰 **`2.49°`**、落点误差 **`8.89 cm`**！
- **Suite C（单模型跨域连续长链路）**：**`29.30 s` `100%` 存活**（拾箱 → 扛 `+30 N` 搬运 → 放稳 3.0 s → 走离桌台 → 深蹲 → 挥手 → 拳击 → HybrIK 太极，全程单一 ONNX 零策略切换）！

![Week 8 v5 Unified Omni-NSM K=12 MoE Single-ONNX Cross-Domain Showcase](assets/g1_23dof_omni_nsm_v5_showcase.gif)

> 📹 **单一 `Omni-NSM v5` 全能小脑 29.3 s 跨域高清演示视频**：[`assets/g1_23dof_omni_nsm_v5_showcase.mp4`](assets/g1_23dof_omni_nsm_v5_showcase.mp4)
>
> 🎮 **macOS 一键体验 `Omni-NSM v5` 单模型全能小脑（`mjpython`）**：
> ```bash
> conda activate embodied-mac
> # 默认进入真实物理 HOI 搬运，终端可随时输入 wave/squat/boxing/taiji/dance/chain/push/hoi 无缝切换技能
> mjpython sim/g1_23dof_omni_nsm_v5_sim.py --mjcf assets_robots/g1_description/g1_23dof.xml --viewer
> # 或直接启动完整单 ONNX 跨领域长链路演示（搬运+30N抗推 -> 站稳 -> 深蹲 -> 挥手 -> 拳击 -> 太极）
> mjpython sim/g1_23dof_omni_nsm_v5_sim.py --mjcf assets_robots/g1_description/g1_23dof.xml --viewer --demo_chain
> ```

![Week 8 v5 Unified Omni-NSM 8-Frame Cross-Domain Storyboard](assets/g1_23dof_omni_nsm_v5_filmstrip.png)

![Week 8 v5 Unified Omni-NSM K=12 MoE Gating Weights & Cross-Domain Telemetry](assets/g1_23dof_omni_nsm_v5_telemetry.png)

---

### Week 8 历史演进留档（v1 → v2 → v4 `NSM-HOI`）：SIGGRAPH Asia 2019 神经状态机 + `HUMOTO` 4D Mocap 真实物理双桌台自主搬运

摆脱“假焊死 / 瞬移”简化假设，**Week 8** 在 `mujoco_warp 4.1.0` 与 Mac 原生 `MuJoCo 4.1.0` 中构建 **100% 真实自由刚体接触场景**（`0.65 kg`、`20×24×18 cm` 重力自由刚体箱 + 可移动源桌 A / 目标桌 B 高度 `0.72 m` + G1 双掌高摩擦橡胶掌垫与下缘托边），并完整保留了从 **v1 → v2 → v4** 的三代架构演进与实证对比（全部历史脚本、权重与评测账本均留存于仓库中）：

- **Week 8 v1（已留档基线 `sim/hoi_v1_baseline.py`）**：2 专家拼接（W6 v2 行走 + W8 抓放专家），可完成物理搬运，但暴露四大运动质量问题：空手接近时上肢高频抖动（`48.87%` >4 Hz PSD）、搬箱躯干剧烈前倾（`10.15°` RMS）、下肢步态生硬、以及**放稳箱子后持续前倾倾倒（严格 3.0 s 站稳门禁 `0/10`）**。
- **Week 8 v2（已留档尝试 `sim/g1_23dof_hoi_pcp_v2.py` / `checkpoints/g1_23dof_hoi_carry_v2_mjwarp.onnx` / [W&B `6a74bgt4`](https://forge.coreweave.com/wandb/wastoon/omni-embodied-g1-hoi/runs/6a74bgt4)）**：通过 3 专家状态机（W7 v2 站姿 + V100 重训 `carry_v2` + 掩码上臂观测的 `ai4anim_idle` 站稳）**彻底攻克了四大运动质量问题**（空手上肢抖动降至 `0.94%`、搬箱俯仰 `2.95°`、左右膝不对称度 `0.78°`、放后 3.0 s 俯仰 `2.05°`），但受限于离散多专家硬切换边界敏感与 `carry_v2` 左右转向速率不对称，端到端 10 组严格门禁止步于 **`5/10（50%）`**（实测账本保留于 `assets/g1_23dof_hoi_pcp_v2_eval.json` 与 `assets/g1_23dof_hoi_pcp_v2_showcase.mp4`）。
- **Week 8 v4（当前默认 · `sim/g1_23dof_hoi_nsm_v4_sim.py` / `train/nsm_hoi_network.py` / [W&B `nsmv4moe20261211`](https://forge.coreweave.com/wandb/wastoon/omni-embodied-g1-hoi/runs/nsmv4moe20261211)）**：借鉴 **SIGGRAPH Asia 2019 *Neural State Machine for Character-Scene Interactions***（[`sebastianstarke/AI4Animation`](https://github.com/sebastianstarke/AI4Animation/tree/master/AI4Animation/SIGGRAPH_Asia_2019)），用**单一统一权重混合专家网络（`NSMHOIActor`，`855.4K` 参数，`checkpoints/g1_23dof_hoi_nsm_v4_mjwarp.onnx`）** 取代全部离散策略切换：
  1. **48 体素柱面 3D 场景占据传感器 + Environment Encoder (`48 → 32 → 16`)**：实时对 A 桌与 B 桌计算精确 OBB 局部体素占据，让策略直接“感知”桌沿与安全净空；
  2. **双向控制（Bi-Directional Control）+ 连续 5 模式动作向量 $c_{\text{action}} \in \Delta^4$**：以平滑高斯权重 $\lambda_{\text{goal}} = \exp(-d^2/0.40^2)$ 将以机器人为中心的巡航速度控制无缝融合至以目标桌台为中心的物体空间精细对齐；
  3. **门控网络 $\Omega$ + $K=8$ 权重混合专家网络 $\Theta$（$W_\ell(t) = \sum_{k=1}^8 \omega_k(t) W_\ell^{(k)}$）+ 严格 Z2 左右镜像对称多模式 DAgger 蒸馏**：在 V100 `mujoco_warp 4.1.0`（2,048 并发，`19.66M` 物理步，`35.6 min`）上将右转最优教师镜像反演至左转半空间并施加显式 Z2 等变约束，**$K=8$ 专家自动分化出抓举专家（`E4: 76.7%`）、放置释放专家（`E3: 43.2%`）、静止站稳专家（`E2/E3/E4`）与周期步态波（`E0/E1/E5/E6/E7`）**，Mac 原生 `MuJoCo 4.1.0` 零样本 10 组严苛门禁跃升至 **`8/10（80.0%）`**（`+30 pp`）且左右膝不对称度降至 **`0.47°`**！（消融实证记录：Phase 1 纯镜像对称 DAgger 在零样本 Mac 闭环评测 `8/10` 显著优于无强俯仰惩罚的 Phase 2 Online PPO，后者因前倾换速出现 Reward Hacking 降级，故正式部署 Phase 1 最优统一 ONNX）。

![Week 8 v4 SIGGRAPH Asia 2019 NSM-HOI Autonomous Pick-Carry-Place Showcase](assets/g1_23dof_hoi_pcp_showcase.gif)

> 📹 **高清端到端视频（含实时 K=8 专家门控 HUD + 途中 +30 N 侧推 + 放稳后 3.0 s 笔直站立）**：[`assets/g1_23dof_hoi_pcp_showcase.mp4`](assets/g1_23dof_hoi_pcp_showcase.mp4)
>
> 🎬 **三代演进同场景同屏对比（Week 8 v1 vs v2 Preserved vs v4 NSM-HOI，Trial 9 +30 N 侧推）**：[`assets/g1_23dof_hoi_v4_vs_v2_vs_v1.mp4`](assets/g1_23dof_hoi_v4_vs_v2_vs_v1.mp4)

![Week 8 v1 vs v2 (Preserved) vs v4 (NSM-HOI) Side-by-Side Sync Video](assets/g1_23dof_hoi_v4_vs_v2_vs_v1.gif)

![Week 8 v1 vs v2 vs v4 Architectural Evolution & 6-Panel Quantitative Comparison](assets/g1_23dof_hoi_v4_vs_v2_vs_v1_comparison.png)

> 🗣️ **macOS 一键体验：Week 8 v4 (`SIGGRAPH'19 NSM-HOI`) 实时自然语言交互查看器（`mjpython`）**：
> ```bash
> conda activate embodied-mac
> mjpython sim/g1_23dof_hoi_pick_carry_place_sim.py \
>   --mjcf assets_robots/g1_description/g1_23dof.xml \
>   --viewer
> ```
> 启动后可直接在终端输入中英文指令实时切换任务或触发外力扰动：`左` / `left`（搬运至左前 B 桌 `+54.4°`）、`右` / `right`（搬运至右前 B 桌 `-54.4°`）、`远` / `far`（搬运至远距 B 桌 `+65.9°`）、`推` / `push`（途中实时施加 `±30 N` 侧向推搡测试抗扰），亦支持在 3D 窗口直接 **`Ctrl + 鼠标拖拽`** 交互拉扯！如需复现已留档的历史版本，可直接运行 `sim/g1_23dof_hoi_pcp_v2.py`（v2）或 `sim/hoi_v1_baseline.py`（v1）。

![Week 8 v4 8-Frame Physical Pick-Carry-Place Storyboard](assets/g1_23dof_hoi_pcp_filmstrip.png)

![Week 8 v4 Physical Box Z, Pitch Stability, Palm Span, XY Path & Live K=8 NSM Gating Weights](assets/g1_23dof_hoi_pcp_telemetry.png)

![Adobe Research HUMOTO 4D Mocap to Unitree G1 23-DoF MuJoCo FK Verification](assets/w8_humoto_retarget_verify.png)

#### Week 8 三代架构定量演进对比（相同 Mac MuJoCo 4.1 10 组盲测 + 严格 3.0 s 放稳笔直站立门禁）

| 演进版本（全部源码与记录均完整保留于仓库） | 控制范式 & 策略数量 | 接近 A 桌 | 真实物理抬箱 | 抱箱抵达 B 桌 | **全程成功 + 3.0s 笔直站稳** | `±30 N` 侧推 | 空手上肢高频抖动 (`>4 Hz`) | 搬箱俯仰 RMS | 放后 3.0s 俯仰 / 最低骨盆高 | 左右膝不对称度 | 落点均值误差 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Week 8 v1** (`sim/hoi_v1_baseline.py`) | 2 专家离散拼接 | `10/10` | `10/10` | `9/10` | **`0/10` (`0%`)**（放后倾倒） | — | `48.87%` | `10.15°` | 跌倒 (`0.419 m`) | — | `11.47 cm` |
| **Week 8 v2** (`sim/g1_23dof_hoi_pcp_v2.py`, 留档) | 3 专家离散 FSM ([W&B `6a74bgt4`](https://forge.coreweave.com/wandb/wastoon/omni-embodied-g1-hoi/runs/6a74bgt4)) | `10/10` | `9/10` | `6/10` | **`5/10` (`50%`)** | `2/2` | **`0.94%`** | **`2.95°`** | **`2.05°` / `0.781 m`** | `0.78°` | `17.14 cm` |
| **Week 8 v4 (`NSM-HOI`, 当前默认)** | **单一统一 `K=8` MoE + 48 体素传感器** ([W&B `nsmv4moe20261211`](https://forge.coreweave.com/wandb/wastoon/omni-embodied-g1-hoi/runs/nsmv4moe20261211)) | **`10/10`** | **`9/10`** | **`9/10` (+30 pp)** | **`8/10` (`80%`, +30 pp)** | **`2/2` (`100%`)** | **`1.45%` (-29.7×)** | **`4.50°`** | **`2.49°` / `0.781 m`** | **`0.47°`** | **`8.89 cm`** |

#### Week 8 v4 (`NSM-HOI`) 10 组 Mac 原生 MuJoCo 4.1 逐次实测明细（含严格 3.0 s 站稳门禁）

| Trial | B 桌夹角 | A→B 搬运距 | 途中侧推 | S0 走近 A 桌 | S1 物理抬箱 | S2 抱抵 B 桌 | **S3 放稳 + 3.0s 笔直站稳** | 空手抖动 PSD | 搬箱俯仰 RMS | 放后 3.0s 俯仰 | 落地目标误差 | 完成用时 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `+48.7°` | `1.80 m` | — | ✅ | ✅ | ✅ | **✅** | `1.4%` | `4.8°` | `2.7°` | `11.6 cm` | `12.98 s` |
| 2 | `-48.7°` | `1.80 m` | — | ✅ | ✅ | ✅ | **✅** | `1.6%` | `4.5°` | `2.4°` | `11.1 cm` | `14.04 s` |
| 3 | `+60.2°` | `1.85 m` (+15 cm 横偏) | — | ✅ | ✅ | ✅ | **✅** | `1.6%` | `4.0°` | `2.7°` | `9.6 cm` | `11.40 s` |
| 4 | `-60.2°` | `1.85 m` (-15 cm 横偏) | — | ✅ | ✅ | ✅ | ❌ (放箱偏出) | `1.8%` | `5.1°` | — | `31.8 cm` | — |
| 5 | `+71.6°` | `1.90 m` | — | ✅ | ✅ | ✅ | **✅** | `1.4%` | `4.3°` | `2.4°` | **`3.9 cm`** | `11.78 s` |
| 6 | `-71.6°` | `1.90 m` | — | ✅ | ✅ | ✅ | **✅** | `1.6%` | `4.4°` | `2.9°` | **`2.2 cm`** | `12.10 s` |
| 7 | `+43.0°` | `1.70 m` (-10 cm 横偏) | — | ✅ | ✅ | ✅ | **✅** | `1.2%` | `4.9°` | **`1.5°`** | `18.5 cm` | `15.48 s` |
| 8 | `-43.0°` | `1.70 m` (+10 cm 横偏) | — | ✅ | ❌ | ❌ | ❌ (夹持滑脱) | `1.1%` | — | — | — | — |
| 9 | `+54.4°` | `1.85 m` | **`+30 N`** | ✅ | ✅ | ✅ | **✅** | `1.4%` | `4.5°` | `2.8°` | **`7.2 cm`** | `12.94 s` |
| 10 | `-54.4°` | `1.85 m` | **`-30 N`** | ✅ | ✅ | ✅ | **✅** | `1.5%` | `4.2°` | `2.7°` | **`6.9 cm`** | `12.96 s` |
| **汇总** | **`±43.0°~±71.6°`** | **`1.70~1.90 m`** | **2/2 (`100%`)** | **`10/10`** | **`9/10`** | **`9/10`** | **`8/10 (80.0%)`** | **`1.45%`** | **`4.50°`** | **`2.49°` (`0.781 m`)** | **`8.89 cm`** | **打滑 `0.074 m/s`** |

---

### Week 7 终极突破（v2 · Milestone 12）：BeyondMimic 级通用 G1 23-DoF 全身小脑 + 实时中英文自然语言控制

针对 Week 7 v1 在用户实测中暴露的五大根因（单条动作循环跳变 `64.5°–90°` 与角速度毛刺 `14 rad/s`、`kimodo_jog` 未做 G1 速度重标定、`t+5/t+10` 未来观测未同步混合导致切招瞬间残差暴涨至 `max|a|=6.64` 变形扭曲、缺乏 3D 关键部位末端监督、缺少自然语言交互入口），**Week 7 v2** 从动作库物理精修、BeyondMimic 级奖励与同步混合训练、到端侧实时中英文自然语言控制全栈重构：

1. **全库物理精修（`motion_library/refine_universal_library_v2.py` → `g1_universal_motion_lib_v2.npz`）**：全部 13 条动作循环跳变降至 **`0.0°`**（周期动作相位匹配循环过渡、非周期动作 `0.40 s` 规范中性站姿进出），角速度限幅 `≤ 8.5 rad/s`，G1 速度重标定至 `0.72–1.35 m/s`，并预计算精确 MuJoCo 4.1 FK **7 点 3D KeyBody 局部坐标**（双脚/双膝/双手/躯干）。
2. **全轨迹同步 `0.50 s` 余弦混合 + 3D KeyBody 监督 + 平滑软限幅防饱和**：训练与推理严格对齐当前帧 `t` 与未来视窗 `t+5/t+10` 同步混合，训练期每 `3.2–5.6 s` 主动跨源切招 + PHC 困难动作重采样；以平滑二次软惩罚（`|a| > 1.5`）替代硬截断彻底消除 PPO 熵饱和振荡，V100 `mujoco_warp 4.1.0` 2,048 并发 × 950 轮（`31.6 min`，`~98k sim-sps`）训得 `checkpoints/g1_23dof_universal_tracker_v2_mjwarp.onnx`（`882 KB`）。
3. **实时中英文自然语言运动控制（`sim/nl_motion_controller.py` + `--viewer --nl`）**：直接在终端输入中/英文自然语言（支持单步/多步串接、时长与次数解析、自动利用左右镜像技能如 `右转 → kimodo_turn_left_mirror` / `左手挥手 → kimodo_wave_mirror`、高速切换自动插入 `ai4anim_walk` 过渡桥、支持 `--llm` 开放语义解析与 `--extra_clips` 零样本热加载新 Kimodo-G1 / HybrIK 动作）。

![Week 7 v1 (Before) vs Week 7 v2 (After) Side-by-Side Comparison](assets/g1_23dof_universal_v2_vs_v1.gif)

> 📹 **优化前后左右同屏对比视频**：[`assets/g1_23dof_universal_v2_vs_v1.mp4`](assets/g1_23dof_universal_v2_vs_v1.mp4)（左：Week 7 v1 优化前 vs 右：Week 7 v2 BeyondMimic 级重构版，展示切招稳定性与深蹲/挥手/拳击/太极动作还原度的肉眼级提升）

![Week 7 v2 Chinese Natural-Language Multi-Skill Execution Showcase](assets/g1_23dof_universal_v2_showcase.gif)

> 📹 **高清 31.5 秒真实中文多步自然语言控制视频**：[`assets/g1_23dof_universal_v2_showcase.mp4`](assets/g1_23dof_universal_v2_showcase.mp4)（一句指令 `"先往前走3秒，然后向右转，停下来深蹲一次，再左手挥手打招呼，接着打两拳，最后打一段太极"` 叠加 2× `±40 N` 侧推，100% 存活、均值 RMSE `4.78°`、支撑脚打滑 `0.068 m/s`）
>
> 🗣️ **macOS 一键体验：实时中英文自然语言控制 + 13 种技能瞬切 + 鼠标/键盘推搡（`mjpython`）**：
> ```bash
> conda activate embodied-mac
> mjpython sim/g1_23dof_mjwarp_universal_v2_sim.py \
>   --onnx checkpoints/g1_23dof_universal_tracker_v2_mjwarp.onnx \
>   --motion_lib motion_library/g1_universal_motion_lib_v2.npz \
>   --mjcf assets_robots/g1_description/g1_23dof.xml \
>   --viewer --nl
> ```
> 启动后即可在终端直接输入自然语言指令（如 `先往前走3秒，然后向右转，停下来深蹲一次，再左手挥手打招呼，最后打一段太极`、`抱箱子走4秒然后打两拳`、`Walk forward 3s then wave hello and dance`），亦可按键盘 **`1`–`9` / `0` / `-` / `=` / `[`** 无扭曲 `0.50 s` 同步切招、**`P/O/K/I`** 施加 `±45 N` 推力、**`Ctrl + 鼠标拖拽`** 实时外力交互，或加 `--extra_clips my_new_kimodo_clip.npz` 零样本热加载全新动作！

![Week 7 v2 Natural-Language Multi-Skill Filmstrip](assets/g1_23dof_universal_v2_filmstrip.png)

![Week 7 v2 Per-Clip Benchmark, v1-vs-v2 Switch Distortion & Telemetry](assets/g1_23dof_universal_v2_comparison.png)

| 动作名称 | 基础动作源 | Mac 评测时长（周期动作 2× 循环） | v1 存活 / RMSE | **v2 存活 / 23-DoF RMSE** | **v2 3D KeyBody 误差** | **v2 支撑脚打滑 (`m/s`)** | **v2 高频抖动 (`>6 Hz`)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ai4anim_idle` | Meta `ai4animationpy` | `6.0 s` | `100%` / `1.39°` | **`100%` / `2.36°`** | **`0.83 cm`** | **`0.001`** | `7.5%` |
| `ai4anim_walk` | Meta `ai4animationpy` (Neutral) | `7.9 s` | `100%` / `4.94°` | **`100%` / `3.84°`** | **`2.87 cm`** | **`0.054`** | `5.8%` |
| `ai4anim_bigsteps` | Meta `ai4animationpy` (Big Steps) | `8.0 s` | ❌ 跌倒 | **`100%` / `5.98°`** | **`5.06 cm`** | **`0.102`** | **`5.2%`** |
| `ai4anim_run` | Meta `ai4animationpy` (Run Mocap) | `8.0 s` | `100%` / `8.83°` | **`100%` / `6.89°`** | **`4.04 cm`** | **`0.095`** | **`5.4%`** |
| `kimodo_walk` | NVIDIA `Kimodo-G1-RP-v1` | `8.8 s` | `100%` / `5.22°` | **`100%` / `4.95°`** | **`4.76 cm`** | **`0.098`** | **`3.4%`** |
| `kimodo_jog` | NVIDIA `Kimodo-G1-RP-v1` (慢跑) | `8.8 s` | ❌ 跌倒 | **`100%` / `5.78°`** | **`4.54 cm`** | **`0.105`** | **`4.7%`** |
| `kimodo_turn_left` | NVIDIA `Kimodo-G1-RP-v1` (左/右转) | `5.3 s` | `100%` / `4.80°` | **`100%` / `5.47°`** | **`5.02 cm`** | **`0.111`** | **`3.9%`** |
| `kimodo_squat` | NVIDIA `Kimodo-G1-RP-v1` (深蹲起立) | `5.3 s` | `100%` / `5.60°` (塌腰 `0.38m`) | **`100%` / `7.67°` (稳 `0.49m`!)** | **`7.98 cm`** | **`0.111`** | `7.9%` |
| `kimodo_wave` | NVIDIA `Kimodo-G1-RP-v1` (右/左手挥手) | `4.8 s` | `100%` / `2.92°` | **`100%` / `3.76°`** | **`3.24 cm`** | **`0.014`** | **`0.9%`** |
| `kimodo_carry_box` | NVIDIA `Kimodo-G1-RP-v1` (双手抱箱走) | `8.6 s` | `100%` / `5.89°` (2× 循环跌倒) | **`100%` / `7.36°`** | **`8.93 cm`** | **`0.131`** | **`4.4%`** |
| `kimodo_boxing` | NVIDIA `Kimodo-G1-RP-v1` (拳击出拳) | `4.8 s` | `100%` / `3.74°` | **`100%` / `4.29°`** | **`3.37 cm`** | **`0.073`** | **`3.7%`** |
| `hybrik_taiji` | `HybrIK` HRNet-W48 (`taiji.mp4`) | `6.8 s` | `100%` / `5.23°` | **`100%` / `5.79°`** | **`4.58 cm`** | **`0.077`** | `9.4%` |
| `hybrik_dance` | `HybrIK` HRNet-W48 (`dance.mp4`) | `6.8 s` | `100%` / `7.55°` | **`100%` / `7.44°`** | **`5.57 cm`** | **`0.111`** | `6.7%` |
| **全库 13 条汇总 + 8/8 任意切招压测** | **AI4Anim + Kimodo-G1 + HybrIK** | **全覆盖** | `84.6%` (`11/13`) · `max|a|=6.64` | **`100.0%` (`13/13`) · `5.51°` · 切招 `8/8` 零跌倒** | **`4.68 cm`** | **`0.083`** | **`5.3%`** |
| **中文多步自然语言实测 + 2× ±40 N 侧推** | **6 动作含镜像自动规划** | **`31.5 s`** | 不支持自然语言 | **`100%` 全存活 · `4.78°`** | — | **`0.068`** | — |

*(历史归档：Week 7 v1 原始 10 技能演示视频 [`assets/g1_23dof_universal_tracker_showcase.mp4`](assets/g1_23dof_universal_tracker_showcase.mp4) 与 3 源 FK 校验图 [`assets/w7_multisource_retarget_verify.png`](assets/w7_multisource_retarget_verify.png) 均完整保留供复现对比。)*

---

### Week 6 终极突破（v2）：AI4AnimationPy 残差前馈 + 镜像对称丝滑类人全身移动操作（Milestone 11）

针对 v1 初版仍存在的 4 个步态不够流畅根因（双支撑占比 `74.7%` 偏高、支撑脚打滑 `0.39 m/s`、`action_scale` 截断膝摆引发左/右膝不对称 `8.27°`、慢走周期 `1.40 s` 不适配硬平底脚），**Week 6 v2** 采用 **Reference Feedforward + Residual**（`q_target_leg = q_ref(v, φ) + 0.25·a_res`）、**`rsl_rl` 原生 Mirror Symmetry**（数据增强 + 对称损失）、**足端防滑/9.5 cm 净离地/腾空时间三件套** 与 **G1 动态步频重标定（`0.88–1.18 s`）**，在 V100 `mujoco_warp 4.1.0` 训练 800 iters（`157.3M` 物理步 / `97,266 sim-sps`），实现优化前后肉眼可见的“拖地不对称 → 丝滑对称大步迈进”质变：

![Week 6 v1 (Before) vs Week 6 v2 (After) Side-by-Side Comparison](assets/g1_23dof_humanlike_v2_vs_v1.gif)

> 📹 **优化前后左右同屏对比视频**：[`assets/g1_23dof_humanlike_v2_vs_v1.mp4`](assets/g1_23dof_humanlike_v2_vs_v1.mp4)（左：Week 6 v1 优化前 vs 右：Week 6 v2 丝滑对称重构版，1280×596 @ 25 FPS，同条件 14 s 四阶段 1.0 kg 搬运编排 + 3× ±40 N 侧推）；另附 Week 5 基线 vs Week 6 v1 对比视频 [`assets/g1_23dof_humanlike_vs_baseline.mp4`](assets/g1_23dof_humanlike_vs_baseline.mp4)
>
> 🎮 **macOS 一键实时 3D 交互推搡体验（`mjpython`）**：
> ```bash
> conda activate embodied-mac
> mjpython sim/g1_23dof_mjwarp_humanlike_v2_sim.py --viewer              # 默认 v2（可切 --policy v1 / w5 实时体感对比！）
> ```
> 支持 **鼠标双击躯干 → 按住 `Ctrl + 右键拖拽` 施加实时外力 / `Ctrl + 左键拖拽` 施加力矩**，以及键盘 **`P`/`O`**（±45 N 侧推）、**`K`/`I`**（前后推）、**`1/2/3/4`**（切搬运姿态）、**`W/S/A/D`**（变速转向）、**`C`**（自动编排开关）、**`R`**（重置）。

![Week 6 v2 Fluid Symmetric Human-Like 6-Frame Storyboard](assets/g1_23dof_humanlike_v2_filmstrip.png)

![3-Generation Evolution W5 Baseline to W6 v1 to W6 v2 Verification](assets/g1_23dof_humanlike_v2_comparison.png)

![AI4AnimationPy to Unitree G1 23-DoF Retargeting & MuJoCo FK Verification](assets/g1_ai4anim_retarget_verify.png)

| 三代演进同条件对标（Mac 原生 `MuJoCo 4.1.0`，`1.0 kg` 物理双掌负载，14s 编排 + 3× `±40 N` 侧推） | 存活 | 高频抖动 (`>6 Hz` PSD) | 下肢 Jerk RMS (`rad/s³`) | 动作二阶 Jerk (`‖Δ²a‖`) | 双支撑占比 (`<5.5cm`) | 支撑脚打滑 (`m/s`) | 摆动脚峰高 (`cm`) | 左右膝峰值 & 差值 | 人类步态 RMSE | 速度 `vx MAE` | 双掌 3D 误差 / 倾角 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Week 5 基线 PPO**（启发式 0.8s） | `100%` | `92.74%` | `8,046.2` | `0.860` | `85.8%` | `0.451` | `6.80` | `35.3° / 33.5°` (`1.8°`) | `11.36°` | `0.185` | `1.15 cm / 0.70°` |
| **Week 6 v1**（AI4Anim 模仿 + AMP） | `100%` | `32.18%` | `2,830.6` | `0.227` | `74.7%` | `0.388` | `8.66` | `48.3° / 52.0°` (`3.6°`, 稳态 `8.3°`) | `6.82°` | `0.155` | `1.41 cm / 0.63°` |
| **Week 6 v2（残差前馈 + 镜像对称 + 防滑）** | **`100%`** | **`6.80%`** | **`1,597.9`** | **`0.093`** | **`20.7%`** | **`0.061`** | **`13.46`** | **`63.4° / 63.5°` (`0.17°`, 稳态 `0.07°`!)** | **`3.81°`** | **`0.040`** | **`0.82 cm / 0.32°`** |
| **Week 6 v2（10 组随机 5D 指令盲测）** | **`10/10`** | **`7.89%`** | **`1,433.0`** | **`0.085`** | **`21.4%`** | **`0.071`** | **`12.78`** | **差值 `0.23°`** | **`3.25°`** | **`0.038`** | **`0.73 cm / 0.35°`** |
| **V100 `mujoco_warp` ↔ Mac 跨引擎域差** | V100 `1,024/1,024` | — | — | `0.062` (V100) | **`Δ = 0.0%`** | `0.047` (V100) | `13.07` (V100) | — | **`Δ = 0.08°`** | **`Δ = 0.0005`** | **`Δ = 0.06 cm / 0.00°`** |

---

### Week 5 全景总览 & 两大前沿融合突破（M9 统一融合 VLA · M10 全身移动操作）

![OmniEmbodiedAISimulation Full-Stack Benchmark Overview](assets/omni_benchmark_overview.png)

![6 Critical Embodied AI Engineering Pitfalls & Quantified Impact](assets/omni_pitfalls_impact.png)

#### Milestone 9：统一融合 VLA — `SigLIP+LoRA` 双相机 Flow Matching + 语言锚定在线 Residual RL（`96.4%` Seen / `94.3%` Zero-Shot Unseen）

将预训练 `SigLIP-Base + PEFT LoRA (r=16)` 与 `Base + Wrist` 双相机 `SpatialSoftmax` 4 步 `Rectified Flow Matching`、语言锚定零初始化在线 `Residual PPO` 合体为**单一统一模型**（推理期零物体位姿、零 Task ID），实现零遗忘与高精密抓取双突破：

![Week 5 Unified SigLIP+LoRA Dual-Cam Flow + Residual RL Showcase](assets/w5_vla_siglip_dualcam_showcase.gif)

> 📹 **高清双视角 6 路分屏视频**：[`assets/w5_vla_siglip_dualcam_showcase.mp4`](assets/w5_vla_siglip_dualcam_showcase.mp4)（同步呈现 Base RGB + Wrist RGB 与 Seen / Zero-Shot Unseen 改写指令执行，6/6 全胜）

![Week 5 Unified VLA Progression Dashboard](assets/w5_vla_siglip_dualcam_comparison.png)

| 演进阶段（未见种子 `seed=200`, 64 envs/task, 零物体位姿 / 零 Task ID） | 评测模式 | `PickCube-v1` | `PushCube-v1` | `PullCube-v1` | **3 任务均值** | 零样本保持率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| W4 Dir A: Single-Cam SigLIP+LoRA (ACT) | Seen / Unseen | `45.3%` / `43.8%` | `100.0%` / `98.4%` | `98.4%` / `98.4%` | `81.2%` / `80.2%` | `98.7%` |
| W5 Stage 2: Dual-Cam SigLIP+LoRA Flow (`ODE-4`) | Seen / Unseen | `67.2%` / `65.6%` | `98.4%` / `96.9%` | `95.3%` / `95.3%` | `87.0%` / `85.9%` | `98.8%` |
| **W5 Stage 3: + 语言锚定在线 Residual PPO (`176k` 步)** | **Seen / Unseen** | **`92.2%` / `87.5%`** | **`98.4%` / `98.4%`** | **`98.4%` / `96.9%`** | **`96.4%` / `94.3%`** | **`97.8%`** |

---

#### Milestone 10：MuJoCo Warp 4.1 原生 GPU PPO 全身 23-DoF G1 移动操作（1.0 kg 负载搬运 + 3× ±40 N 抗推搡）

直接在 V100 `mujoco_warp 4.1.0` 中以 `117,393 sim-steps/s` 训练双掌带真实 `1.0 kg` 物理惯性负载（训练期 `0.6–1.4 kg` DR）的 23-DoF G1，行走中动态完成 **低位抱持 → 高胸举升 → 前伸递送 → 巡航搬运** 并硬抗 3 次 `±40 N` 侧推，零样本迁入 Mac 原生 MuJoCo 4.1.0 实现近乎零误差复现（`Δ_hand = 0.00 cm`, `Δ_vx = 1.4 mm/s`）：

![Unitree G1 23-DoF Whole-Body Loco-Manipulation Showcase](assets/g1_23dof_mjwarp_locomanip_showcase.gif)

> 📹 **高清 3D 展示视频**：[`assets/g1_23dof_mjwarp_locomanip_showcase.mp4`](assets/g1_23dof_mjwarp_locomanip_showcase.mp4)（960×544 @ 25 FPS，14 秒 4 阶段全任务 + 3 次红色 `±40 N` 推力冲击，`700/700` 全存活）

![Unitree G1 23-DoF Whole-Body Loco-Manipulation 6-Frame Storyboard](assets/g1_23dof_mjwarp_locomanip_filmstrip.png)

![Unitree G1 23-DoF Whole-Body Loco-Manipulation 4-Panel Telemetry](assets/g1_23dof_mjwarp_locomanip_telemetry.png)

---

### (-2)、MuJoCo Warp 4.1 原生 GPU PPO：23-DoF G1 爬/下 7 级台阶（零跨引擎域差，Week 4 Direction B）

完全绕过 Genesis，在 V100 **`mujoco_warp 4.1.0`** 内部以 2,048 并发零拷贝 `wp.to_torch` 原生训练 23-DoF G1（89D 含 9 点前向高程轮廓 Actor / 117D 含 5×5 高程扫描 Critic，`450` 轮 / `8,847 万`物理步），直接导出 `checkpoints/g1_23dof_stairs_mjwarp.onnx` 迁入 **Mac 原生 MuJoCo 4.1.0** 同款 7 级上行（`+31.5 cm`）→ 顶层平台 → 7 级下行楼梯赛道：

![Unitree G1 23-DoF Native MuJoCo Warp PPO 7-Step Staircase Showcase](assets/g1_23dof_mjwarp_stairs_showcase.gif)

> 📹 **高清 H.264 视频**：[`assets/g1_23dof_mjwarp_stairs_showcase.mp4`](assets/g1_23dof_mjwarp_stairs_showcase.mp4)（960×540 @ 25 FPS，19 秒全程通关 `10.37 m`，爬升 `+31.5 cm` 顶层平台并平滑下梯）

![Unitree G1 23-DoF 7-Step Staircase 6-Frame Storyboard](assets/g1_23dof_mjwarp_stairs_filmstrip.png)

![Unitree G1 23-DoF Staircase Pelvis Elevation & Velocity Telemetry](assets/g1_23dof_mjwarp_stairs_telemetry.png)

| 验证平台（同一 `g1_23dof_stairs_mjwarp.onnx` & 同款 7 级楼梯 MJCF） | 并发/试次 | 存活 / 登顶 (`+31.5 cm`) / 全程通关 (`>9.1m`) | 稳态速度 `vx` | 相对高程 / 摆臂 |
| :--- | :---: | :---: | :---: | :---: |
| **V100 `mujoco_warp 4.1.0`**（原生 GPU PPO 训练与评测） | `2,048` 并发 (`14s`) | 存活 **`86.5%`** / 登顶 **`88.3%`** (`1,809/2,048`) | `0.5579 m/s` | 均值峰高 `29.1 cm` (`83.2k sim-sps`) |
| **Mac 原生 MuJoCo 4.1.0**（10 组随机起点 `x0 ∈ [-0.2, 0.52]`，`19s`） | `10` 组盲测 | 存活 **`8/10`** / 登顶 **`8/10`** / **全程通关 `8/10`** | **`0.561 m/s`**（差 **`0.5%`**） | 全程 `10.1–11.7 m`，摆臂 `r = -0.9735` |

---

### (-1)、`PickCube-v1` 精度攻坚：双相机 Flow Matching + 在线 Residual RL（`7.8% → 96.9%`，Week 4 Direction C）

针对 Week 3 单相机 Diffusion Policy 在 2 cm 立方体抓取上仅 `7.8%` 的根本痛点（单视角末端遮挡 + 8 步 DDIM 随机噪声抖动 + 离线协变量偏移），实施三阶消融攻坚（所有阶段在相同未见测试种子 `seed=200`、64 并发、**零物体 3D 位姿**下评估）：

![PickCube-v1 Dual-Cam Flow Matching + Online Residual RL Showcase](assets/pickcube_dualcam_flow_residual_showcase.gif)

> 📹 **高清三联视觉视频**：[`assets/pickcube_dualcam_flow_residual_showcase.mp4`](assets/pickcube_dualcam_flow_residual_showcase.mp4)（左：Base Camera RGB | 中：Wrist Eye-in-Hand RGB | 右：Wrist Depth，含实时残差幅值 `||dA_res||` HUD，未见测试 3/3 全胜）

![PickCube-v1 4-Stage Precision Progression 7.8% to 96.9%](assets/pickcube_dualcam_flow_residual_progression.png)

| 演进阶段（`PickCube-v1`, 未见种子 `seed=200`, 64 envs, 零物体位姿） | 视觉与策略范式 | V100 耗时 | `success_once` | `success_at_end` | 均值回报 | 动作抖动 `L2` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Week 3 基线（单视角离线） | Single-Cam Diffusion (`DDIM-8`) | `482 s` | `7.8%` | `7.8%` | `8.34` | `0.4975` |
| Stage C2-A（+ 腕部相机 & SpatialSoftmax） | Dual-Cam Diffusion (`x0-DDIM-8` + EMA) | `284 s` | **`75.0%`**（验证 `84.4%`） | `73.4%` | `33.43` | `0.4050` |
| Stage C2-B（+ Rectified Flow ODE） | Dual-Cam Flow Matching (`ODE-4`, `z0=0` + TE) | `284 s` | **`73.4%`** | **`73.4%`** | `32.54` | **`0.1654`**（平滑 **2.45×**） |
| **Stage C3（+ 零初始化在线 Residual PPO）** | **Frozen Flow 先验 + Online Residual PPO (`176k` 步)** | **`372 s`** | **`96.9%`**（**12.4×!**） | **`96.9%`** | **`41.59`** | **`0.1360`**（残差均值 `0.057`） |

---

### 零、预训练 VLM（SigLIP-Base）+ PEFT LoRA 三任务 VLA 与零样本语言泛化（Week 4 Direction A）

在 `PickCube-v1` + `PushCube-v1` + `PullCube-v1` 三任务（750 条零物体位姿 RGB-D 演示，每任务 5 条训练模板）上，接入预训练 **`google/siglip-base-patch16-224`** 视觉-语言双塔 + 中心化语言嵌入噪声正则化 + **PEFT LoRA (`r=16, alpha=32`, 仅微调 `1.28%` ViT 参数)**，在全新环境种子 `seed=200` 上同时评测**已见指令**与**零词面重叠的完全未见同义改写指令**（如 `"hoist the crimson square upward onto the emerald beacon"` / `"shove the crimson box outward into the striped landing pad"` / `"tug the crimson square back toward yourself onto the mat"`）：

![SigLIP-Base + PEFT LoRA 3-Task VLA Seen vs Zero-Shot Unseen Showcase](assets/maniskill_vla_siglip_lora_showcase.gif)

> 📹 **高清 3×2 同步分屏视频**：[`assets/maniskill_vla_siglip_lora_showcase.mp4`](assets/maniskill_vla_siglip_lora_showcase.mp4)（上排：Seen 训练指令 `[PickCube | PushCube | PullCube]`；下排：**Zero-Shot Unseen 零样本未见改写指令** `[PickCube | PushCube | PullCube]`）

![SigLIP-Base vs SigLIP+LoRA 3-Task VLA Comparison Dashboard](assets/maniskill_vla_siglip_lora_comparison.png)

| 模型（相同 750 条 3 任务 RGB-D 演示，零物体位姿） | 指令评测模式 | `PickCube-v1` | `PushCube-v1` | `PullCube-v1` | **3 任务均值（测试）** | 动作平滑 `L2` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Frozen SigLIP VLA（`0%` ViT 微调，`4.90M` Head） | Seen 已见指令 | `6.2%` | `45.3%` | `96.9%` | `49.5%` | `0.1028` |
| Frozen SigLIP VLA | **Zero-Shot Unseen 未见改写** | `6.2%` | `37.5%` | `100.0%` | `47.9%` | `0.1241` |
| **SigLIP + LoRA VLA（`1.28%` ViT LoRA `r=16`）** | **Seen 已见指令** | **`45.3%`**（**7.3×**） | **`100.0%`** | **`98.4%`** | **`81.2%`**（**+31.8 pp**） | **`0.0996`** |
| **SigLIP + LoRA VLA（`1.28%` ViT LoRA `r=16`）** | **Zero-Shot Unseen 未见改写** | **`43.8%`**（**7.0×**） | **`98.4%`** | **`98.4%`** | **`80.2%`**（**+32.3 pp**） | **`0.1002`** |

> **核心实证洞察**：① 仅凭 `1.28%` ViT LoRA 参数（`1.20M`）即可将预训练 SigLIP 视觉注意力从互联网图文语义对齐至毫米级桌面操控几何（3 任务均值暴涨 `+31.8 pp` / `+32.3 pp`）；② 保留冻结 SigLIP 文本空间 + 均值中心化 + 训练期语言嵌入高斯噪声正则化后，面对完全未见同义改写指令仍保持 **`98.7%`** 相对成功率（`81.2% → 80.2%`，仅掉 `1.0 pp`）。

---

### 一、ManiSkill 3 多任务 VLA 视觉操作：ACT vs Diffusion Policy（Week 3 Part 2）

在 `PickCube-v1`（`"pick up the red cube and lift it to the green goal"`）与 `PushCube-v1`（`"push the red cube across the table to the target region"`）双任务上，以**完全相同的 600 条 `128×128` RGB-D 演示数据 + 统一 29D 本体感知 + DrQ-v2 `RandomShift (±4px)` 增强**同场训练两套单一多任务策略（推理期均**零物体 3D 位姿**）：

![ManiSkill 3 Multi-Task VLA ACT vs Diffusion Policy 2x2 Showcase](assets/maniskill_vla_multitask_showcase.gif)

> 📹 **高清 2×2 同步分屏视频**：[`assets/maniskill_vla_multitask_showcase.mp4`](assets/maniskill_vla_multitask_showcase.mp4)（上排：Multi-Task ACT `[PickCube | PushCube]` 6/6 全成功；下排：Multi-Task Diffusion Policy DDIM-8 `[PickCube | PushCube]`）

#### 2×2 关键帧对比 & 3 联收敛/延迟基准图

![ManiSkill 3 VLA 2x2 Keyframe Storyboard](assets/maniskill_vla_filmstrip.png)

![ManiSkill 3 ACT vs Diffusion Policy Benchmark](assets/maniskill_vla_comparison.png)

| 多任务 VLA 模型（`128×128` RGB-D + 语言指令，零物体位姿） | 参数量 | V100 耗时 | `PickCube` 验证/测试 | `PushCube` 验证/测试 | 多任务均值（测试） | 推理延迟 (`b=64`) | 动作平滑度 `L2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multi-Task ACT（CVAE `beta=10` + Transformer + Temporal Ensembling）** | `4.61M` | `550 s` | **`79.7%` / `67.2%`** | **`98.4%` / `100.0%`** | **`83.6%`**（验证 `89.1%`） | **`7.27 ms`** | **`0.2045`** |
| Multi-Task Diffusion Policy（FiLM 1D-UNet + `x0-DDPM` + EMA + `DDIM-8`） | `3.45M` | `482 s` | `14.1%` / `7.8%` | **`100.0%` / `100.0%`** | `53.9%`（验证 `56.2%`） | `35.66 ms` | `0.4975` |

> **核心实证洞察**：在粗接触推动任务（`PushCube-v1`）上两者均达 `100%`；而在 2 cm 毫米级精密抓取任务（`PickCube-v1`）上，ACT 凭借 16-token 空间注意力 + 确定性 `Temporal Ensembling`（动作抖动仅 `0.205`，比 DDIM-8 低 2.4×、推理快 4.9×）大幅领先于每 2 步从高斯噪声重采样的 Diffusion Policy。

---

### 二、全身 23-DoF Unitree G1 复杂地形与 MuJoCo Warp GPU 加速（Week 3 Part 1）

在云端 V100 上以 `Genesis 1.2.3` 4,096 并发 × 700 轮（6,881 万步，平均存活 `1,000/1,000`，手臂反相摆动协调 `96.7%`）训练出 80D 盲态全身策略 `g1_23dof_policy.onnx`（推理期**无需任何视觉或地形高程输入**），零样本迁入 **macOS 原生 MuJoCo 4.1.0 3D 起伏地形（`hfield`）**，于 `cmd_vx = 0.75 m/s` 爬坡下坡行走中依次承受 **3 次强外力骨盆推搡**（`+45 N` / `-45 N` / `48 N` 斜推），**12 秒（600/600 步）100% 稳定存活、跨越 `8.02 cm` 高程起伏稳走 `6.99 米`**，同时呈现自然拟人的左右臂反相摆动（`r = -0.974`）：

![Unitree G1 23-DoF Whole-Body Rough Terrain & Push Recovery](assets/g1_23dof_rough_push.gif)

> 📹 **高清 H.264 视频**：[`assets/g1_23dof_rough_push.mp4`](assets/g1_23dof_rough_push.mp4)（960×540 @ 25 FPS，含起伏地形、3D 红色外力箭头与实时高程/速度 HUD）

#### 23-DoF G1 复杂地形 6 帧分镜 & 4 联全身遥测（含高程起伏与左右臂反相摆动曲线）

![Unitree G1 23-DoF Rough Terrain 6-Frame Storyboard](assets/g1_23dof_filmstrip.png)

![Unitree G1 23-DoF Whole-Body Telemetry](assets/g1_23dof_telemetry.png)

#### V100 `mujoco_warp 4.1.0` 4,096 并发 GPU 吞吐扩展 & 1,024 并发零样本 Sim2Sim 盲测

![V100 MuJoCo Warp 4.1 Scaling & 1024-World Parallel Sim2Sim](assets/g1_23dof_mjwarp_scaling.png)

- **Panel A（1,060× 碰撞优化与近线性 GPU 扩展）**：原始 `g1_23dof.xml` 重复内置高面数 STL 碰撞网格导致 `mujoco_warp` 陷入网格 CCD 瓶颈（仅 `439 sim-steps/s`）；经 `train/g1_23dof_utils.py` 剥离重复 STL 碰撞体仅保留 8 个官方足底接触球与躯干球后，V100 上 64→4,096 并发近线性扩展至 **`465,723 sim-steps/s`（`116,431 ctrl-steps/s`）**；
- **Panel B（1,024 并发跨引擎零样本 Sim2Sim）**：在 `mujoco_warp` GPU 上用 `17.99 秒` 同步完成 1,024 个不同指令（`0.40 → 0.90 m/s`）+ 随机初始关节扰动世界的 8 秒闭环仿真，**`1,024 / 1,024`（`100.0%`）全存活**，全并发平均速度误差仅 **`0.0064 m/s`（`6.4 mm/s`）**！

---

### 二、Unitree G1 12-DoF 人形双足行走与外力推搡恢复（Week 2）

在云端 V100 上以 `Genesis 1.2.3` + `rsl-rl 6.1.0` 非对称 Actor-Critic 训练 600 轮（5,898 万步，约 11 分钟）导出 `g1_policy.onnx`，零样本迁入 **macOS 原生 MuJoCo 4.1.0** 后，于 `cmd_vx = 0.7 m/s` 行走中依次施加 **3 次强外力骨盆推搡**：
- **Push #1（`t = 2.50–2.75 s`）**：左侧向 `+42 N`
- **Push #2（`t = 5.50–5.75 s`）**：右侧向 `-42 N`
- **Push #3（`t = 8.50–8.75 s`）**：斜后向 `(-32 N, +32 N)`（合力 `45.3 N`）

G1 在 3 次冲击下自动加大抬脚与侧向跨步吸收动量（侧向速度峰值 `0.95 m/s` 迅速收敛回 `0`），**12 秒（600/600 步）100% 稳定存活**，稳态速度 `0.6912 m/s`（98.7% 跟踪精度），骨盆最低高度 `0.7484 m`：

![Unitree G1 12-DoF Push Recovery in MuJoCo](assets/g1_push_recovery.gif)

> 📹 **高清 H.264 视频**：[`assets/g1_push_recovery.mp4`](assets/g1_push_recovery.mp4)（960×540 @ 25 FPS，含 3D 红色推力箭头与实时遥测 HUD）

#### G1 6 帧步态与恢复分镜 & 遥测曲线（含左右脚交替周期）

![Unitree G1 Sim2Sim 6-Frame Storyboard](assets/g1_sim2sim_filmstrip.png)

![Unitree G1 Sim2Sim Telemetry](assets/g1_sim2sim_telemetry.png)

---

### 三、ManiSkill 3 `PickCube-v1` 纯 RGB-D 视觉抓取（Week 2）

采用具身智能领域经典两阶段 **Privileged State Teacher PPO → Pure 128×128 RGB-D SpatialSoftmax Online DAgger Student** 架构：
- **测试期 100% 零特权**：Teacher 完全丢弃，策略仅接收 `128×128` 相机 RGB + 深度图与 29 维机械臂本体感知（**不含方块 3D 坐标**），通过可微 `SpatialSoftmax` 提取 2D 空间关键点完成端到端视觉伺服抓取与举升；
- **64 并发零特权盲测**：**`success_once = 100.0%`、`success_at_end = 100.0%`、均值回报 `42.91`、抓持率 `93.1%`**，连续 4 个未见种子 **4/4 全成功**！

![ManiSkill 3 PickCube-v1 Pure RGB-D Visual Grasping](assets/maniskill_pickcube_rgbd.gif)

> 📹 **高清 H.264 视频**：[`assets/maniskill_pickcube_rgbd.mp4`](assets/maniskill_pickcube_rgbd.mp4)（720×480 @ 20 FPS，左：第三人称主视角，右上：`Agent RGB 128×128`，右下：`Agent Depth 128×128`）

#### 视觉抓取 4 阶段分镜 & 两阶段收敛消融曲线

![ManiSkill 3 PickCube RGB-D Filmstrip](assets/maniskill_pickcube_filmstrip.png)

![ManiSkill 3 Teacher-Student DAgger Curves](assets/maniskill_pickcube_curve.png)

| 方法对比（`PickCube-v1`, `pd_ee_delta_pos`） | 推理期观测输入 | 训练耗时 (V100) | 评估 `Success Once` | 评估 `Success At End` | 评估均值回报 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Direct RGB-D PPO（从零直训 1.6M 步基线） | `64×64` RGB-D + 29D 本体感知 | `12.5 min` | `14.1%` | `0.0%` | `20.26` |
| Stage 1 Privileged Teacher PPO（512 并发 2.59M 步） | 42D 特权状态（含方块位姿） | `8.6 min` | **`100.0%`** | **`100.0%`** | **`43.02`** |
| **Stage 2 Online DAgger Student（12 轮 / 76.8k 帧）** | **`128×128` RGB-D + 29D 本体感知（零方块坐标）** | **`5.4 min`** | **`100.0%`** | **`100.0%`** | **`42.91`** |

---

### 四、Unitree Go2 四足行走与外力推搡恢复（Week 1）

在 `Genesis (CUDA)` 中以 4,096 并发仅用 **3 分 10 秒** 训出 `go2_policy.onnx`，零样本迁入 macOS 原生 `MuJoCo 4.1.0`，于 `cmd_vx = 0.8 m/s` 行走中承受 3 次外力冲击（`+45 N` / `-45 N` / 斜向 `(-35 N, +25 N)`），**12 秒全程 0 摔倒、稳走 9.07 米**（跟踪精度 98.0%–98.9%）：

![Unitree Go2 Push Disturbance Recovery in MuJoCo](assets/go2_push_recovery.gif)

> 📹 **高清 H.264 视频**：[`assets/go2_push_recovery.mp4`](assets/go2_push_recovery.mp4)

![Unitree Go2 Sim2Sim 6-Frame Storyboard](assets/sim2sim_gait_filmstrip.png)

![Sim2Sim Telemetry and Armature Ablation](assets/sim2sim_telemetry.png)

---

## 📊 全量量化验收指标汇总

### 全身 23-DoF Unitree G1 三引擎交叉验证（Genesis V100 ↔ MuJoCo Warp V100 ↔ MuJoCo Mac）
| 测试场景 | 仿真引擎 | 存活情况 | 稳态速度 `vx` / 误差 | 相对地形高度 `z-h` | 左右臂反相相关 `r` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 起伏地形 `(0.7, 0.0)` [训练同引擎] | Genesis 1.2.3 (V100, 4,096 并发) | ✅ `100.0%` | `0.6840 m/s` | `0.7604 m` | 摆幅 `0.158 rad` |
| 1,024 并发指令扫频 `(0.4→0.9 m/s)` | **MuJoCo Warp 4.1 (V100 GPU)** | ✅ **`1024 / 1024`** | **MAE `0.0064 m/s`** | `0.7623 m` | `17.99 s` 跑完 8s×1024 |
| 起伏地形 `hfield` `(0.7, 0.0)` | MuJoCo 4.1.0 (Mac) | ✅ `500 / 500` | **`0.6777 m/s`**（跨引擎差 `0.9%`） | `0.7590 m` | **`-0.9886`** |
| 起伏地形 `hfield` `(0.9, 0.0)` | MuJoCo 4.1.0 (Mac) | ✅ `500 / 500` | **`0.8898 m/s`**（`98.9%`） | `0.7529 m` | **`-0.9926`** |
| 起伏地形 `hfield` `(0.6, 0.4)` 转向 | MuJoCo 4.1.0 (Mac) | ✅ `500 / 500` | `0.5746 m/s` | `0.7626 m` | **`-0.9890`** |
| 平地 `(0.7, 0.0)` | MuJoCo 4.1.0 (Mac) | ✅ `500 / 500` | **`0.6933 m/s`**（`99.0%`） | `0.7607 m` | **`-0.9907`** |
| 起伏地形 `(0.75)` + 3 次推搡 (`+45/-45/48N`) | MuJoCo 4.1.0 (Mac) | ✅ **`600 / 600`** | `0.6473 m/s`（行走 `6.99 m`） | `0.7552 m` | **`-0.9743`** |

### Unitree G1 12-DoF 跨引擎 Sim2Sim 盲测（Genesis V100 → MuJoCo 4.1.0 Mac）
| 测试场景 `(cmd_vx, cmd_wz)` | 仿真引擎 | 存活步数 | 稳态前向速度 `vx` | 稳态骨盆高度 `z` | 位移 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `(0.7 m/s, 0.0)` [训练同引擎对照] | Genesis 1.2.3 (V100) | ✅ `300 / 300` | `0.7093 m/s` | `0.7825 m` | — |
| `(0.4 m/s, 0.0)` | MuJoCo 4.1.0 (Mac) | ✅ `500 / 500` | `0.4506 m/s` | `0.7884 m` | `4.32 m` |
| `(0.7 m/s, 0.0)` | MuJoCo 4.1.0 (Mac) | ✅ `500 / 500` | **`0.7217 m/s`**（跨引擎误差 1.7%） | **`0.7819 m`**（误差 0.6 mm） | `6.81 m` |
| `(0.9 m/s, 0.0)` | MuJoCo 4.1.0 (Mac) | ✅ `500 / 500` | `0.9321 m/s` | `0.7765 m` | `8.64 m` |
| `(0.6 m/s, 0.4 rad/s 转向)` | MuJoCo 4.1.0 (Mac) | ✅ `500 / 500` | `0.6261 m/s` | `0.7834 m` | 完整平滑转向 |
| `(0.7 m/s, 0.0)` + 3 次外力推搡 | MuJoCo 4.1.0 (Mac) | ✅ `600 / 600` | **`0.6912 m/s`**（98.7%） | `0.7803 m`（最低 `0.7484 m`） | `6.31 m` |

### Unitree Go2 跨引擎 Sim2Sim 盲测（10 秒 / 500 控制步）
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
├── docs/
│   ├── BENCHMARK.md                       # Week 1-4 全量量化基准总表、10-Run W&B 账本与复现指南
│   └── EMBODIED_AI_FULLSTACK_TECH_SHARING.md # 标杆级对外技术分享综述（飞书 Wiki 友好 + 6 大排坑 + 实证溯源账本）
├── configs/
│   ├── requirements-v100.txt              # 云端 Linux + V100 32GB (CUDA 12.4) 全栈训练依赖
│   └── requirements-mac-arm64.txt         # 本地 macOS Apple Silicon (arm64) 仿真与渲染依赖
├── scripts/
│   └── download_g1_assets.sh              # 一键拉取 Unitree 官方 G1 12-DoF & 23-DoF MJCF + STL 网格
├── train/
│   ├── go2_env.py                         # Unitree Go2 GPU 向量化环境（Genesis + rsl-rl 6.1）
│   ├── go2_train.py                       # Go2 4,096 并发 PPO + W&B 日志 + ONNX 导出
│   ├── g1_env.py                          # Unitree G1 12-DoF 非对称 AC 环境（相位时钟 + 接触/抬脚奖励）
│   ├── g1_train.py                        # G1 12-DoF 4,096 并发 PPO + W&B 日志 + ONNX 导出
│   ├── g1_23dof_utils.py                  # G1 23-DoF STL 碰撞清洗器（1,060x Warp 提速）与统一复杂地形生成
│   ├── g1_23dof_env.py                    # 全身 23-DoF 起伏地形环境（80D 盲态 Actor / 108D 地形扫描 Critic）
│   ├── g1_23dof_train.py                  # 23-DoF G1 4,096 并发 PPO + W&B 日志 + ONNX 导出
│   ├── g1_23dof_mjwarp_stairs_env.py      # Week 4 Dir B: MuJoCo Warp 4.1 零拷贝 GPU 7 级台阶 RL 环境
│   ├── g1_23dof_mjwarp_stairs_train.py    # Week 4 Dir B: MuJoCo Warp 4.1 原生 GPU PPO 训练与 ONNX 导出
│   ├── g1_23dof_mjwarp_locomanip_env.py   # Week 5 Route 2: MuJoCo Warp 4.1 23-DoF G1 1.0kg 负载全身移动操作环境
│   └── g1_23dof_mjwarp_locomanip_train.py # Week 5 Route 2: MuJoCo Warp 4.1 原生 GPU PPO 全身移动操作训练与导出
├── sim/
│   ├── go2_sim2sim_mujoco.py              # Go2 原生 MuJoCo 4.1.0 Sim2Sim 验证与 3D 交互查看器
│   ├── render_push_showcase.py            # Go2 推搡恢复视频/分镜/遥测复现脚本
│   ├── g1_sim2sim_mujoco.py               # G1 12-DoF 原生 MuJoCo 4.1.0 Sim2Sim 与 mjpython 3D 查看器
│   ├── render_g1_showcase.py              # G1 12-DoF 推搡恢复视频/分镜/步态遥测复现脚本
│   ├── g1_23dof_sim2sim_mujoco.py         # G1 23-DoF 起伏地形/平地原生 MuJoCo Sim2Sim 与 mjpython 查看器
│   ├── render_g1_23dof_showcase.py        # G1 23-DoF 起伏地形 + 外力推搡视频/分镜/全身遥测复现脚本
│   ├── g1_23dof_mujoco_warp_eval.py       # V100 MuJoCo Warp 4.1 64~4,096 并发吞吐与 1,024 并发 Sim2Sim
│   ├── g1_23dof_mjwarp_stairs_sim.py      # Week 4 Dir B: Mac 原生 MuJoCo 4.1 7 级楼梯同引擎验证与 3D 渲染
│   └── g1_23dof_mjwarp_locomanip_sim.py   # Week 5 Route 2: Mac 原生 MuJoCo 4.1 全身移动操作 4 阶段抗推搡验证与渲染
├── manipulation/
│   ├── pickcube_rgbd_ppo.py               # ManiSkill 3 PickCube-v1 纯 RGB-D 直训 PPO 基线
│   ├── pickcube_rgbd_dagger.py            # 两阶段 State-PPO Teacher -> 128x128 RGB-D DAgger Student + W&B
│   ├── vla_collect_multitask_demos.py     # Stage 1: PickCube + PushCube 专家训练与 600 条 RGB-D 演示集采集
│   ├── vla_train_act_vs_diffusion.py      # Stage 2: Multi-Task ACT vs Diffusion Policy 同场训练、评估与 2x2 录屏
│   ├── vla_vlm_collect_3task_demos.py     # Week 4 Dir A Stage 1: 3 任务（Pick/Push/Pull）专家与 750 条 RGB-D 演示集
│   ├── vla_vlm_train_siglip_lora.py       # Week 4 Dir A Stage 2: SigLIP-Base + PEFT LoRA 3 任务 VLA 与零样本语言泛化
│   ├── pickcube_dualcam_flow_residual.py  # Week 4 Dir C: 双相机 Diffusion / Flow Matching + 在线 Residual PPO (96.9%)
│   └── vla_siglip_dualcam_flow_residual.py # Week 5 Route 1: 统一融合 SigLIP+LoRA 双相机 Flow + 语言锚定 Residual RL (96.4%)
├── checkpoints/
│   ├── go2_policy.onnx                    # Unitree Go2 已验证 ONNX 策略（741 KB, opset 17）
│   ├── g1_policy.onnx                     # Unitree G1 12-DoF 已验证 ONNX 策略（745 KB, opset 17）
│   ├── g1_23dof_policy.onnx               # Unitree G1 23-DoF 全身复杂地形 ONNX 策略（816 KB, opset 17）
│   ├── g1_23dof_stairs_mjwarp.onnx        # Week 4 Dir B: MuJoCo Warp 4.1 原生 PPO 7 级台阶 ONNX 策略（834 KB）
│   ├── g1_23dof_locomanip_mjwarp.onnx     # Week 5 Route 2: MuJoCo Warp 4.1 全身 1.0kg 移动操作 ONNX 策略（832 KB）
│   └── pickcube_rgbd_student.pt           # ManiSkill 3 纯 128x128 RGB-D 视觉抓取权重（1.1 MB）
└── assets/
    ├── g1_23dof_rough_push.{gif,mp4}
    ├── g1_23dof_filmstrip.png
    ├── g1_23dof_telemetry.png
    ├── g1_23dof_mjwarp_scaling.png
    ├── g1_push_recovery.{gif,mp4}
    ├── g1_sim2sim_filmstrip.png
    ├── g1_sim2sim_telemetry.png
    ├── maniskill_pickcube_rgbd.{gif,mp4}
    ├── maniskill_pickcube_filmstrip.png
    ├── maniskill_pickcube_curve.png
    ├── go2_push_recovery.{gif,mp4}
    ├── sim2sim_gait_filmstrip.png
    └── sim2sim_telemetry.png
```

---

## ⚙️ 运行环境要求（训练端 vs 仿真端）

### 1. 策略训练环境（Cloud Linux + NVIDIA GPU）
针对 **NVIDIA Tesla V100-SXM2-32GB（Volta `sm_70`，Driver ≥ 550.54，CUDA 12.4）** 深度锁版验证（同时兼容 Ampere/Ada/Hopper）：
- **PyTorch**：锁定 `torch==2.6.0+cu124` 以保留 Volta `sm_70` 支持；混合精度请使用 `FP16`（V100 无原生 BF16，无 RT Cores）；
- **核心仿真与 RL**：`genesis-world==1.2.3`、`rsl-rl-lib==6.1.0`、`mujoco==4.1.0`、`mujoco-warp==4.1.0`、`warp-lang==1.15.0`（CUDA 12.4 驱动必须锁 `1.15.0`）、`mani_skill==3.0.1`、`sapien==3.0.3`、`wandb>=0.18.0`；
- **无头渲染变量**：跑 ManiSkill 3 GPU 视觉渲染时导出 `VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json` 与 `PYOPENGL_PLATFORM=egl`。

```bash
conda create -n embodied-v100 python=3.11 -y
conda activate embodied-v100
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124
pip install -r configs/requirements-v100.txt
```

### 2. 本地仿真与 Sim2Sim 环境（macOS Apple Silicon `arm64`）
```bash
CONDA_SUBDIR=osx-arm64 conda create -n embodied-mac python=3.11 -y
conda activate embodied-mac
conda config --env --set subdir osx-arm64
pip install -r configs/requirements-mac-arm64.txt
```
> **macOS 弹窗提示**：MuJoCo `launch_passive` 必须通过 `mjpython` 启动（而非普通 `python`）。

---

## 🚀 快速开始（含 Weights & Biases 全链路观测）

所有训练脚本均内置 `--wandb_project OmniEmbodiedAISimulation --wandb_mode online|offline|disabled`，自动记录训练/测试 Loss、Reward、RL 过程观察量（`is_grasped`、末端/目标距离、质心高度、动作标准差等）以及 RGB-D 传感器快照与测试视频。若训练机出网受限，可传 `--wandb_mode offline`，训练结束后在联网终端执行 `wandb sync <offline-run-dir>` 一键上云。

### 1. ManiSkill 3 多任务 VLA（ACT vs Diffusion Policy）
```bash
conda activate embodied-v100
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export PYOPENGL_PLATFORM=egl

# Stage 1: 训练 PickCube + PushCube 专家并采集 600 条 128x128 RGB-D 多任务演示集
python manipulation/vla_collect_multitask_demos.py \
    --demos_per_task 300 --img_size 128 --out_dir logs/vla_demos --wandb_mode online

# Stage 2: 同场对比训练 Multi-Task ACT 与 Multi-Task Diffusion Policy (DDIM-8) 并渲染 2x2 分屏视频
python manipulation/vla_train_act_vs_diffusion.py \
    --dataset logs/vla_demos/multitask_rgbd_demos.pt \
    --epochs 80 --chunk_size 4 --ddim_steps 8 --out_dir logs/vla_results --wandb_mode online
```

### 2. 全身 23-DoF Unitree G1 复杂地形与 MuJoCo Warp
```bash
# Step 1: 下载官方 G1 12-DoF & 23-DoF MJCF 与全部 STL 网格
bash scripts/download_g1_assets.sh assets_robots/g1_description

# Step 2 (云端 V100): 4,096 并发起伏地形非对称 AC 训练 + W&B 日志 + ONNX 导出
conda activate embodied-v100
python train/g1_23dof_train.py \
    --mjcf assets_robots/g1_description/g1_23dof.xml \
    --num_envs 4096 --max_iterations 700 --rough_scale 1.0 \
    --log_dir logs/g1_23dof_rough_4096 --wandb_mode online

# Step 3 (云端 V100): 运行 MuJoCo Warp 4.1 64~4,096 并发吞吐与 1,024 并发零样本 Sim2Sim
python sim/g1_23dof_mujoco_warp_eval.py \
    --mjcf assets_robots/g1_description/g1_23dof.xml \
    --onnx checkpoints/g1_23dof_policy.onnx --out_dir assets

# Step 4 (本地 Mac): 原生 MuJoCo 4.1.0 3D 起伏地形交互仿真（Ctrl+右键拖动可实时推搡！）
conda activate embodied-mac
mjpython sim/g1_23dof_sim2sim_mujoco.py \
    --mjcf assets_robots/g1_description/g1_23dof.xml \
    --onnx checkpoints/g1_23dof_policy.onnx \
    --terrain rough --cmd_vx 0.75 --duration_s 20.0 --viewer
```

### 2. Unitree G1 12-DoF 人形双足行走
```bash
# Step 1: 下载官方 G1 12-DoF MJCF 与 27 个 STL 网格（不污染仓库体积）
bash scripts/download_g1_assets.sh assets_robots/g1_12dof

# Step 2 (云端 V100): 4,096 并发非对称 AC 训练并导出 ONNX + W&B 日志
conda activate embodied-v100
python train/g1_train.py \
    --mjcf assets_robots/g1_12dof/g1_12dof.xml \
    --num_envs 4096 --max_iterations 600 \
    --log_dir logs/g1_walk_4096 --wandb_mode online

# Step 3 (本地 Mac): 零样本 MuJoCo 3D 交互仿真（Ctrl+右键拖动可实时推搡 G1！）
conda activate embodied-mac
mjpython sim/g1_sim2sim_mujoco.py \
    --mjcf assets_robots/g1_12dof/g1_12dof.xml \
    --onnx checkpoints/g1_policy.onnx \
    --cmd_vx 0.7 --duration_s 20.0 --viewer

# Step 4 (本地 Mac): 复现 G1 三次推搡恢复视频与步态遥测图
python sim/render_g1_showcase.py \
    --mjcf assets_robots/g1_12dof/g1_12dof.xml \
    --onnx checkpoints/g1_policy.onnx --out_dir assets
```

### 2. ManiSkill 3 `PickCube-v1` 纯 128×128 RGB-D 视觉抓取
```bash
conda activate embodied-v100
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export PYOPENGL_PLATFORM=egl

# 两阶段 State-PPO Teacher -> 128x128 RGB-D SpatialSoftmax Online DAgger Student（含 W&B 图像/视频监控）
python manipulation/pickcube_rgbd_dagger.py \
    --control_mode pd_ee_delta_pos \
    --teacher_envs 512 --teacher_steps 2600000 \
    --img_size 128 --dagger_envs 128 --dagger_rounds 12 \
    --out_dir logs/maniskill_pickcube_rgbd \
    --wandb_project OmniEmbodiedAISimulation --wandb_mode online
```

### 3. Unitree Go2 四足运动控制
```bash
# 本地 Mac 零样本 3D 交互推搡体验
conda activate embodied-mac
mjpython sim/go2_sim2sim_mujoco.py --onnx checkpoints/go2_policy.onnx --cmd_vx 0.8 --duration_s 20.0 --viewer
```

---

## 🧠 关键工程避坑复盘

1. **跨引擎 `armature` 与浮动基座对齐**：Go2 URDF 在 Genesis 中会静默注入 `armature=0.10`（MuJoCo 默认 `0.0`），必须对齐并启用 `mjINT_IMPLICITFAST` 隐式 PD；G1 的 `g1_12dof.xml` 显式声明了 `armature=0.01`，但需在双引擎同步将 6-DoF 浮动基座的 `damping/armature/frictionloss` 清零以消除空气阻尼误差，实现一次零样本迁移（误差仅 1.7%）。
2. **`rsl-rl 6.1.0` + `Genesis` 集成要点**：脚本须先 `import rsl_rl` 再 `import genesis`；导出 CPU ONNX 时须包裹在 `with torch.device("cpu"):` 中；评测循环需使用 `with torch.inference_mode():`。
3. **ManiSkill 3 视觉 RL 收敛核心**：
   - `PickCube-v1` 优先选用 4-DoF `pd_ee_delta_pos`（避免 7-DoF 随机手腕旋转导致夹爪倾斜抓空）；
   - `ManiSkillVectorEnv` 在回合末自动重置环境，真实回合末成功率须从 `info["final_info"]["success"]` 读取；
   - 在 `64×64` 下小方块易被夹爪遮挡导致从零直训探索瓶颈（`14.1%`），升级为 `128×128` RGB-D + `SpatialSoftmax` 空间关键点编码器 + 两阶段 Online DAgger 蒸馏后，纯视觉闭环抓取成功率跃升至 **`100.0%`**。
