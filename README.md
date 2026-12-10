# OmniEmbodiedAISimulation

端到端具身智能（Embodied AI）强化学习全栈仿真、Sim2Sim 与视觉操作工程实战：**云端 NVIDIA V100 32GB（Genesis 4,096 并发 + ManiSkill 3 GPU 视觉仿真 + Weights & Biases 全链路观测）→ 本地 macOS Apple Silicon（原生 MuJoCo 4.1.0 零样本跨引擎盲测与交互式 3D 推搡验收）**。

本项目已完成**十三大核心里程碑（Week 1 ~ Week 8 全栈闭环）**，并配套完整量化基准表与技术复盘长文：
> 📊 **[完整量化基准与复现手册 (`docs/BENCHMARK.md`)](docs/BENCHMARK.md)** ｜ 📖 **[标杆级对外技术分享长文与 6 大致命排坑实录 (`docs/EMBODIED_AI_FULLSTACK_TECH_SHARING.md`)](docs/EMBODIED_AI_FULLSTACK_TECH_SHARING.md)**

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
13. **Milestone 13 — Adobe Research `HUMOTO` 4D Mocap + 真实物理箱体与双桌台自主拾取-搬运-放置 HOI（Week 8）**：零“假焊死”、零瞬移，在真实刚体物理接触下实现 Unitree G1 23-DoF 自主走近 A 桌 → 双手橡胶掌摩擦夹持抬起 `0.65 kg` 自由刚体箱体 → 抱箱转向穿越场景（抗 `±30 N` 侧推）→ 轻放至 B 桌绿色目标区并松手退出！纯 Python 解析官方 [`adobe-research/humoto`](https://github.com/adobe-research/humoto) 5 条真实双手 HOI `.glb` 序列（2,691 帧 / 53.8 s @ 50 Hz，MuJoCo 4.1 FK 校验）提取规范抱箱先验，在 V100 `mujoco_warp 4.1.0`（2,048 并发，`52.2k sim-sps`）训练物理拾取-放置 RL 专家（`checkpoints/g1_23dof_hoi_pick_place_mjwarp.onnx`，V100 泛化盲测抬箱 **`90.5%`** / 放置 **`92.3%`**），并与 Week 6 v2 对称类人下肢 + 阻尼 Raibert `hip_yaw` 落脚转向 + HUMOTO 胸前托抱构型解耦组合：**Mac 原生 `MuJoCo 4.1.0` 零样本 10 组跨角度/距离/侧推盲测实现 `100%`（10/10）双足存活、`100%`（10/10）走近 A 桌、`100%`（10/10）真实物理抬箱（均值峰高 `0.999 m`，离桌 `+18.9 cm`）、`90%`（9/10）全链路端到端拾取-搬运-放置成功（含 2/2 途中 `±30 N` 侧向推搡全胜，落地均值精度 `11.47 cm`，双支撑脚打滑 `0.086 m/s`）**，并集成**双模中英文自然语言交互查看器**（一句指令串联 Week 8 物理搬箱 + Week 7 v2 13 种表达动作）！

---

## 🎬 效果展示

### Week 8 物理交互里程碑（Milestone 13）：Adobe Research `HUMOTO` 4D Mocap + 真实物理箱体与双桌台自主拾取-搬运-放置 HOI

摆脱前几周“绑定胸前负载”的简化假设，**Week 8** 在 `mujoco_warp 4.1.0` 与 Mac 原生 `MuJoCo 4.1.0` 中构建 **100% 真实自由刚体接触场景**（`0.65 kg`、`20×24×18 cm` 重力自由刚体箱 + 可移动源桌 A / 目标桌 B 高度 `0.72 m` + G1 双掌高摩擦橡胶掌垫与下缘托边，**零假焊死、零瞬移**）：

1. **纯 Python 解析官方 Adobe Research `HUMOTO` 4D HOI 数据集（`motion_library/humoto_g1_retargeter.py` → `g1_humoto_hoi_priors.npz`）**：零 Blender 依赖直接解析官方 [`adobe-research/humoto`](https://github.com/adobe-research/humoto) 5 条真实双手搬运 `.glb` 序列（`carry_organizer` / `lift_basket` / `lift_put_down` / `transfer_both_hands` / `table_organizer`，共 2,691 帧 / 53.8 s @ 50 Hz），按精确 G1 肘关节符号约定（`q_elbow = π/2 - θ_bend`）解析重定向并经 MuJoCo 4.1 FK 校验，提取规范双手胸前托抱先验。
2. **V100 `mujoco_warp 4.1.0` 物理拾取-放置专家训练（`train/g1_23dof_mjwarp_hoi_env.py` + `train/g1_23dof_mjwarp_hoi_train.py`）**：通过势能差分奖励（`Δbox_z` / `Δdist` / `Δhand_span_y`）与阶段硬超时根除密集奖励悬停作弊，结合 L/R 镜像对称约束（`116D` 盲态 Actor / `130D` 特权 Critic，`52.2k sim-sps`），训得 `checkpoints/g1_23dof_hoi_pick_place_mjwarp.onnx`（`888 KB`），V100 在 `±7 cm XY / ±11°` 站位扰动下实现 **`90.5%` 真实物理双掌夹持抬箱** 与 **`92.3%` 轻放并张手退出**。
3. **解耦全身 HOI 控制架构（`sim/g1_23dof_hoi_pick_carry_place_sim.py`）**：将 **Week 6 v2 对称类人移动小脑**（S0/S2 下肢平衡 + 阻尼 Raibert `hip_yaw` 落脚转向）+ **HUMOTO 胸前托抱闭环先验**（S2 双臂防滑托抱）+ **Week 8 物理拾取-放置 RL 专家**（S1/S3 真实摩擦夹持与轻放）平滑衔接，**零样本迁移至 Mac 原生 `MuJoCo 4.1.0` 达成 9/10（`90.0%`）全链路真实物理搬运成功，含 2/2 途中 `±30 N` 侧推全胜！**

![Week 8 Autonomous Real-Physics Pick-Carry-Place HOI Showcase](assets/g1_23dof_hoi_pcp_showcase.gif)

> 📹 **高清端到端真实物理拾取-搬运-放置视频（含途中 +30 N 侧向推搡）**：[`assets/g1_23dof_hoi_pcp_showcase.mp4`](assets/g1_23dof_hoi_pcp_showcase.mp4)
>
> 🗣️ **macOS 一键体验：双模自然语言交互查看器（物理搬箱 HOI + Week 7 v2 13 种表达动作无缝串接，`mjpython`）**：
> ```bash
> conda activate embodied-mac
> mjpython sim/g1_23dof_hoi_pick_carry_place_sim.py \
>   --mjcf assets_robots/g1_description/g1_23dof.xml \
>   --viewer --nl
> ```
> 启动后可直接在终端输入中英文指令，例如：
> - `把箱子从A桌搬到B桌`
> - `把箱子搬回A桌`（源/目标桌一键反转！）
> - `先挥手打招呼，再把箱子搬到B桌，最后打一段太极`
> - `Move the box from table A to table B then wave hello`
>
> 3D 窗口热键：**`G`** 自主 A→B 搬箱、**`H`** 反转 B→A 搬回、**`N`** 随机重置桌台布局、**`P/O/K/I`** 途中施加 `±35 N` 推搡、**`Ctrl + 鼠标拖拽`** 实时物理拉扯！

![Week 8 8-Frame Physical Pick-Carry-Place Storyboard](assets/g1_23dof_hoi_pcp_filmstrip.png)

![Week 8 Physical Box Z, Bilateral Palm Span, XY Transport Path & 10-Trial Funnel](assets/g1_23dof_hoi_pcp_telemetry.png)

![Adobe Research HUMOTO 4D Mocap to Unitree G1 23-DoF MuJoCo FK Verification](assets/w8_humoto_retarget_verify.png)

| Trial | B 桌夹角 | A→B 搬运距 | 途中侧推 | S0 走近 A 桌 | S1 真实物理抬箱 (峰高) | S2 抱箱行进至 B 桌 | **S3 轻放松手全程成功** | 落地距目标误差 | 双足跌倒 | 完成用时 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `+48.7°` | `1.80 m` | — | ✅ | ✅ (`0.996 m`) | ✅ | **✅** | **`12.6 cm`** | `0` | `10.80 s` |
| 2 | `-48.7°` | `1.80 m` | — | ✅ | ✅ (`1.002 m`) | ✅ | **✅** | **`12.2 cm`** | `0` | `12.14 s` |
| 3 | `+52.7°` | `1.70 m` | — | ✅ | ✅ (`0.996 m`) | ✅ | **✅** | **`19.2 cm`** | `0` | `10.44 s` |
| 4 | `-52.7°` | `1.70 m` | — | ✅ | ✅ (`1.003 m`) | ✅ | **✅** | **`7.7 cm`** | `0` | `13.12 s` |
| 5 | `+60.2°` | `1.85 m` | — | ✅ | ✅ (`0.996 m`) | ✅ | **✅** | **`5.2 cm`** | `0` | `11.36 s` |
| 6 | `-60.2°` | `1.85 m` | — | ✅ | ✅ (`1.003 m`) | ✅ | **✅** | **`16.2 cm`** | `0` | `15.28 s` |
| 7 | `+64.2°` | `1.95 m` | — | ✅ | ✅ (`0.996 m`) | ✅ | **✅** | **`5.0 cm`** | `0` | `12.64 s` |
| 8 | `-64.2°` | `1.95 m` | — | ✅ | ✅ (`1.004 m`) | ❌ (急右转滑落) | ❌ | `—` | `0` | `—` |
| 9 | `+54.4°` | `1.85 m` | **`+30 N`** | ✅ | ✅ (`0.996 m`) | ✅ | **✅** | **`18.7 cm`** | `0` | `12.68 s` |
| 10 | `-54.4°` | `1.85 m` | **`-30 N`** | ✅ | ✅ (`1.003 m`) | ✅ | **✅** | **`6.5 cm`** | `0` | `14.22 s` |
| **汇总** | **`±48.7°~±64.2°`** | **`1.70~1.95 m`** | **2/2 全胜** | **`100%` (10/10)** | **`100%` (`0.999 m`, +18.9 cm)** | **`90%` (9/10)** | **`90.0%` (9/10)** | **`11.47 cm`** | **`0/10` (`100%` 存活)** | **打滑 `0.086 m/s`** |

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
