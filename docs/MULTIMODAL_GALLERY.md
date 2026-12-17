# OmniEmbodiedAISimulation — Multi-View × Multi-Modal Dataset Visual Explorer (GitHub Native)

> **无需本地安装 Rerun，直接在 GitHub 网页浏览全部 3 套真实 3D 资产的完整多视角 × 多模态传感器流（含全新 Week 27 远程 Tesla V100 开源 Blender 4.2.23 LTS Cycles CUDA 光线追踪版 + SAPIEN 3 Vulkan PBR 基线对比）、纯传感器重构 3D 点云/OBB、25 Hz 41-DoF Parquet 运动学曲线与逐帧零幻觉 3D 场景理解标注！**
>
> - **渲染升级（Week 27 / Milestone 32）**：全部 3 套场景 × 36 关键帧 × 3 同步视角（共 `324/324` 帧）已由远程 Linux **Tesla V100-SXM2-32GB** 上的官方开源 **Blender 4.2.23 LTS Cycles CUDA + OpenImageDenoise + AgX** 重新渲染，并自动解析还原 `3FO4K5IX34GN/world.usda` 全部 `786/804` 个 Omniverse `OmniPBR.mdl` 真实彩色材质贴图。
> - **数据源**：[`docs/lerobot_v2_w23_multiscene/`](lerobot_v2_w23_multiscene/)（LeRobot v2 / Apache Parquet `8,485` 帧 @ 25 Hz）+ [`docs/lerobot_v2_w24_3d_understanding/`](lerobot_v2_w24_3d_understanding/)（Rerun `.rrd` + `understanding_3d.jsonl`）

## 零、Blender 4.2.23 LTS Cycles CUDA 光追 PBR vs SAPIEN 3 Vulkan 光栅 PBR 同帧对比（Week 27）

![SAPIEN 3 Vulkan PBR vs Blender 4.2.23 LTS Cycles CUDA Path-Traced Comparison](../assets/w27_cycles_vs_sapien_pbr_comparison.png)

| 场景资产 | Cycles CUDA 10 通道动态展示 | Cycles 12 通道全分辨率图板 | SAPIEN 3 基线 10 通道 MP4 | Rerun 3D 理解 `.rrd` |
|---|---|---|---|---|
| **AI55_002 Wine Lounge** (`ep00`) | [🎬 Cycles HD MP4 (3.7 MB)](../assets/w27_cycles_ai55_10ch_multimodal.mp4) | [🖼️ Cycles 12-Panel Board (1.0 MB)](../assets/w27_cycles_multimodal_board_ai55.png) | [SAPIEN MP4 (4.04 MB)](../assets/w26_ai55_10ch_multimodal_v2.mp4) | [`w24_3d`](../docs/lerobot_v2_w24_3d_understanding/w24_3d_understanding_w23_ep00_ai55_multi_obj_chain.rrd) |
| **AI043_001 Nordic Kitchen** (`ep02`) | [🎬 Cycles HD MP4 (2.5 MB)](../assets/w27_cycles_ai043_10ch_multimodal.mp4) | [🖼️ Cycles 12-Panel Board (870 KB)](../assets/w27_cycles_multimodal_board_ai043.png) | [SAPIEN MP4 (3.09 MB)](../assets/w26_ai043_10ch_multimodal_v2.mp4) | [`w24_3d`](../docs/lerobot_v2_w24_3d_understanding/w24_3d_understanding_w23_ep02_ai043_paperbag_push.rrd) |
| **3FO4K5IX34GN OpenUSD Studio** (`ep04`) | [🎬 Cycles HD MP4 (2.7 MB)](../assets/w27_cycles_studio_10ch_multimodal.mp4) | [🖼️ Cycles 12-Panel Board (943 KB)](../assets/w27_cycles_multimodal_board_studio.png) | [SAPIEN MP4 (3.00 MB)](../assets/w26_studio_10ch_multimodal_v2.mp4) | [`w24_3d`](../docs/lerobot_v2_w24_3d_understanding/w24_3d_understanding_w23_ep04_studio_box32_toy_chain.rrd) |

### Cycles 光追全模态直览（全部 3 套场景）

#### 1. AI55_002 Wine Lounge — Blender Cycles CUDA (`ep00`)
![AI55_002 Cycles 10-Channel Animated Showcase](../assets/w27_cycles_ai55_10ch_multimodal.gif)
![AI55_002 Cycles 12-Panel Full-Modality Board](../assets/w27_cycles_multimodal_board_ai55.png)

#### 2. AI043_001 Nordic Kitchen — Blender Cycles CUDA (`ep02`)
![AI043_001 Cycles 10-Channel Animated Showcase](../assets/w27_cycles_ai043_10ch_multimodal.gif)
![AI043_001 Cycles 12-Panel Full-Modality Board](../assets/w27_cycles_multimodal_board_ai043.png)

#### 3. 3FO4K5IX34GN OpenUSD Studio — Blender Cycles CUDA + 786 还原材质 (`ep04`)
![3FO4K5IX34GN Cycles 10-Channel Animated Showcase](../assets/w27_cycles_studio_10ch_multimodal.gif)
![3FO4K5IX34GN Cycles 12-Panel Full-Modality Board](../assets/w27_cycles_multimodal_board_studio.png)

---

## 一、SAPIEN 3 Vulkan PBR 基线版与逐帧原始 3D JSONL 标注展开浏览器（Week 26 归档保留）

| 场景资产 | 自然语言指令 | 10 通道动态展示 | 12 通道全分辨率图板 | Rerun 3D 理解 `.rrd` |
|---|---|---|---|---|
| **AI55_002 Wine Lounge** | 把吧台上的摆件推一下 ｜ 把28号雕塑推一下并庆祝 ｜ 摸29号雕塑挥手 ｜ 把摆件搬到咖啡桌放稳并挥手 | [🎬 HD MP4 (4.04 MB)](../assets/w26_ai55_10ch_multimodal_v2.mp4) | [🖼️ 12-Panel Board (0.97 MB)](../assets/w26_multimodal_board_ai55.png) | [`w24_3d_understanding`](../docs/lerobot_v2_w24_3d_understanding/w24_3d_understanding_w23_ep00_ai55_multi_obj_chain.rrd) · [`w23_full`](../docs/lerobot_v2_w23_multiscene/w23_ep00_ai55_multi_obj_chain.rrd) |
| **AI043_001 Nordic Kitchen** | 把台面上的牛皮纸袋推一下，然后挥挥手 | [🎬 HD MP4 (3.09 MB)](../assets/w26_ai043_10ch_multimodal_v2.mp4) | [🖼️ 12-Panel Board (0.8 MB)](../assets/w26_multimodal_board_ai043.png) | [`w24_3d_understanding`](../docs/lerobot_v2_w24_3d_understanding/w24_3d_understanding_w23_ep02_ai043_paperbag_push.rrd) · [`w23_full`](../docs/lerobot_v2_w23_multiscene/w23_ep02_ai043_paperbag_push.rrd) |
| **3FO4K5IX34GN OpenUSD Studio** | 把32号纸箱推一下 ｜ 走到玩具旁边摸一下，再挥挥手 | [🎬 HD MP4 (3.0 MB)](../assets/w26_studio_10ch_multimodal_v2.mp4) | [🖼️ 12-Panel Board (0.87 MB)](../assets/w26_multimodal_board_studio.png) | [`w24_3d_understanding`](../docs/lerobot_v2_w24_3d_understanding/w24_3d_understanding_w23_ep04_studio_box32_toy_chain.rrd) · [`w23_full`](../docs/lerobot_v2_w23_multiscene/w23_ep04_studio_box32_toy_chain.rrd) |

---

## 1. AI55_002 Wine Lounge（`w23_ep00_ai55_multi_obj_chain`）

- **自然语言任务**：`把吧台上的摆件推一下 ｜ 把28号雕塑推一下并庆祝 ｜ 摸29号雕塑挥手 ｜ 把摆件搬到咖啡桌放稳并挥手`
- **10 通道动态同步预览**（含 3 视角 PBR + Depth / World Normals / Optical Flow / Instance Seg + 实时 3D 点云/OBB BEV + 41-DoF HUD + 3D Caption/QA）· [🎬 下载 1440×860 高清 MP4 (`4.04 MB`)](../assets/w26_ai55_10ch_multimodal_v2.mp4)

![AI55_002 Wine Lounge 10-Channel Animated Multimodal Showcase](../assets/w26_ai55_10ch_multimodal_v2.gif)

- **12 通道全分辨率单帧全景图板**（`t = 33.44s`，额外展示去畸变左右 `94°` 针孔视图、胸部 Depth/Seg 以及 25 Hz 41-DoF Parquet 关节/手指开度波形）：

![AI55_002 Wine Lounge 12-Panel Full-Modality Board](../assets/w26_multimodal_board_ai55.png)

<details>
<summary><b>📄 展开查看该帧（t=33.44s）原始零特权 3D 场景理解标注 JSON（understanding_3d.jsonl & 3D Spatial QA）</b></summary>

**Dense 3D Caption (EN)**: [t=33.44s | AI55_002 Wine Lounge] Unitree G1 is standing steady at (13.39, 0.61) m executing 'v7_nav_push:ai55_002_prop_sculpture_28' with hands free (aperture 8.9 cm). Visible 3D instances in the 160-deg fisheye view include: [2] warm beige sculpture (0.26 m directly ahead, 3D box 0.07x0.04x0.06 m, dynamically moved 12 cm); [3] dark brown sculpture (0.29 m directly ahead, 3D box 0.08x0.04x0.09 m, dynamically moved 31 cm); [0] light gray wine bottle (0.31 m directly ahead, 3D box 0.13x0.12x0.31 m, dynamically moved 47 cm); [5] light gray wine bottle (0.35 m directly ahead, 3D box 0.20x0.13x0.29 m). 3D geometry & topology: world-normal analysis detects a horizontal high counter or bar at z=1.07 m; [0]wine bottle is to the left of [1]wine bottle; [0]wine bottle is next to [1]wine bottle.

**Dense 3D Caption (ZH)**: [t=33.44s | AI55_002 Wine Lounge] G1 位于 (13.39, 0.61) m 稳态站立，执行 v7_nav_push:ai55_002_prop_sculpture_28，双掌空手（开度 8.9 cm）。160° 鱼眼当前视野内重建出可见 3D 物体：[2]暖米色sculpture（正前方 0.26 m，3D 尺寸 0.07×0.04×0.06 m（已动态位移 12 cm））；[3]深棕色sculpture（正前方 0.29 m，3D 尺寸 0.08×0.04×0.09 m（已动态位移 31 cm））；[0]浅灰色wine bottle（正前方 0.31 m，3D 尺寸 0.13×0.12×0.31 m（已动态位移 47 cm））；[5]浅灰色wine bottle（正前方 0.35 m，3D 尺寸 0.20×0.13×0.29 m）。3D 几何与拓扑关系：法向分析检测到 z=1.07 m 的水平支撑台面（high_counter_or_bar）；[0]wine bottle位于左侧[1]wine bottle；[0]wine bottle紧邻[1]wine bottle。

**Sample Reconstructed 3D Object (`visible_objects_3d[0]`)**:
```json
{
  "label": "wine bottle",
  "bbox_xyxy": [
    139,
    82,
    187,
    217
  ],
  "gdino_conf": 0.488,
  "siglip_pbr_conf": 0.994,
  "mask_strategy": "depth_band_cluster",
  "seg_id": -1,
  "pixel_count": 4601,
  "mask_fill_ratio": 0.69,
  "border_truncated": false,
  "center_world_m": [
    13.8855,
    0.5497,
    1.2221
  ],
  "center_cam_m": [
    0.286,
    0.085,
    0.085
  ],
  "center_ego_m": [
    0.453,
    0.076,
    0.491
  ],
  "size_lwh_m": [
    0.132,
    0.119,
    0.312
  ],
  "yaw_world_rad": 0.9889,
  "z_min_m": 1.0659,
  "z_max_m": 1.3782,
  "aabb_min_m": [
    13.832,
    0.4824,
    1.0663
  ],
  "aabb_max_m": [
    13.9449,
    0.5889,
    1.3675
  ],
  "dist_cam_m": 0.311,
  "dist_ego_xy_m": 0.459,
  "bearing_cam_en": "directly ahead",
  "bearing_cam_zh": "正前方",
  "azimuth_cam_deg": 16.4,
  "bearing_ego_en": "directly ahead",
  "bearing_ego_zh": "正前方",
  "azimuth_ego_deg": 9.6,
  "normal_analysis": {
    "surface_type": "vertical_structure",
    "horizontal_frac": 0.062,
    "upward_frac": 0.062,
    "vertical_frac": 0.783,
    "mean_normal_world": [
      -0.981,
      0.064,
      0.184
    ],
    "tilt_deg": 79.4
  },
  "appearance": {
    "color_en": "light gray",
    "color_zh": "浅灰色",
    "rgb_median": [
      143,
      141,
      139
    ],
    "brightness": "medium"
  },
  "flow_mag_px": 14.43,
  "flow_residual_px": 11.1,
  "som_id": 0,
  "track_id": "trk_007",
  "track_seen_frames": 2,
  "fused_size_lwh_m": [
    0.132,
    0.119,
    0.312
  ],
  "world_displacement_m": 0.468,
  "hand_dist_m": 0.349,
  "motion_status": "dynamic_manipulated",
  "supported_by": "plane_support_0"
}
```

**Sample Auto-Derived 3D Spatial QA (`spatial_qa_pairs[0]`)**:
```json
{
  "qa_type": "3d_localization_and_size",
  "question_en": "Where is the closest visible sculpture ([2]) relative to the robot camera, and what are its estimated 3D dimensions?",
  "answer_en": "The warm beige sculpture ([2], track trk_003) is 0.26 m directly ahead of the camera (azimuth +16.7 deg), with reconstructed 3D size 0.07 x 0.04 x 0.06 m and surface type 'compact_3d_object'.",
  "question_zh": "画面中距离相机最近的sculpture（[2]）位于什么方位和距离，其 3D 尺寸是多少？",
  "answer_zh": "该暖米色sculpture（[2]，追踪ID trk_003）位于相机正前方 0.26 m 处（方位角 +16.7°），点云拟合 3D 尺寸约 0.07 × 0.04 × 0.06 m，表面几何属性为 compact_3d_object。"
}
```

</details>

---

## 2. AI043_001 Nordic Kitchen（`w23_ep02_ai043_paperbag_push`）

- **自然语言任务**：`把台面上的牛皮纸袋推一下，然后挥挥手`
- **10 通道动态同步预览**（含 3 视角 PBR + Depth / World Normals / Optical Flow / Instance Seg + 实时 3D 点云/OBB BEV + 41-DoF HUD + 3D Caption/QA）· [🎬 下载 1440×860 高清 MP4 (`3.09 MB`)](../assets/w26_ai043_10ch_multimodal_v2.mp4)

![AI043_001 Nordic Kitchen 10-Channel Animated Multimodal Showcase](../assets/w26_ai043_10ch_multimodal_v2.gif)

- **12 通道全分辨率单帧全景图板**（`t = 9.88s`，额外展示去畸变左右 `94°` 针孔视图、胸部 Depth/Seg 以及 25 Hz 41-DoF Parquet 关节/手指开度波形）：

![AI043_001 Nordic Kitchen 12-Panel Full-Modality Board](../assets/w26_multimodal_board_ai043.png)

<details>
<summary><b>📄 展开查看该帧（t=9.88s）原始零特权 3D 场景理解标注 JSON（understanding_3d.jsonl & 3D Spatial QA）</b></summary>

**Dense 3D Caption (EN)**: [t=9.88s | AI043_001 Nordic Kitchen] Unitree G1 is moving at 0.34 m/s at (1.31, 2.16) m executing 'v7_nav_push:am134_38_paper_bag_001' with hands free (aperture 8.9 cm). Visible 3D instances in the 160-deg fisheye view include: [1] brownish wood dining table (1.55 m front-left, 3D box 1.80x1.26x0.78 m); [2] light gray dining chair (1.96 m directly ahead, 3D box 1.33x0.97x0.78 m); [4] dark red books (1.96 m directly ahead, 3D box 0.16x0.14x0.13 m); [3] warm beige wooden cabinet (2.01 m directly ahead, 3D box 1.29x0.81x1.02 m). 3D geometry & topology: world-normal analysis detects a horizontal tabletop surface at z=0.71 m; [2]dining chair is in front of [0]wooden cabinet; [2]dining chair is to the left of [0]wooden cabinet.

**Dense 3D Caption (ZH)**: [t=9.88s | AI043_001 Nordic Kitchen] G1 位于 (1.31, 2.16) m 以 0.34 m/s 行进，执行 v7_nav_push:am134_38_paper_bag_001，双掌空手（开度 8.9 cm）。160° 鱼眼当前视野内重建出可见 3D 物体：[1]木棕色dining table（左前方 1.55 m，3D 尺寸 1.80×1.26×0.78 m）；[2]浅灰色dining chair（正前方 1.96 m，3D 尺寸 1.33×0.97×0.78 m）；[4]深红色books（正前方 1.96 m，3D 尺寸 0.16×0.14×0.13 m）；[3]暖米色wooden cabinet（正前方 2.01 m，3D 尺寸 1.29×0.81×1.02 m）。3D 几何与拓扑关系：法向分析检测到 z=0.71 m 的水平支撑台面（tabletop_surface）；[2]dining chair位于前方遮挡[0]wooden cabinet；[2]dining chair位于左侧[0]wooden cabinet。

**Sample Reconstructed 3D Object (`visible_objects_3d[0]`)**:
```json
{
  "label": "wooden cabinet",
  "bbox_xyxy": [
    208,
    200,
    247,
    249
  ],
  "gdino_conf": 0.397,
  "siglip_pbr_conf": 0.998,
  "mask_strategy": "depth_band_cluster",
  "seg_id": -1,
  "pixel_count": 587,
  "mask_fill_ratio": 0.293,
  "border_truncated": false,
  "center_world_m": [
    -2.6412,
    1.9236,
    0.5265
  ],
  "center_cam_m": [
    3.78,
    -1.043,
    -1.049
  ],
  "center_ego_m": [
    3.879,
    -0.484,
    -0.653
  ],
  "size_lwh_m": [
    1.057,
    0.583,
    1.077
  ],
  "yaw_world_rad": 1.5597,
  "z_min_m": -0.012,
  "z_max_m": 1.0651,
  "aabb_min_m": [
    -2.906,
    1.4003,
    -0.0105
  ],
  "aabb_max_m": [
    -2.3904,
    2.4189,
    1.0044
  ],
  "dist_cam_m": 4.06,
  "dist_ego_xy_m": 3.909,
  "bearing_cam_en": "directly ahead",
  "bearing_cam_zh": "正前方",
  "azimuth_cam_deg": -15.4,
  "bearing_ego_en": "directly ahead",
  "bearing_ego_zh": "正前方",
  "azimuth_ego_deg": -7.1,
  "normal_analysis": {
    "surface_type": "vertical_structure",
    "horizontal_frac": 0.205,
    "upward_frac": 0.205,
    "vertical_frac": 0.591,
    "mean_normal_world": [
      0.955,
      -0.093,
      0.282
    ],
    "tilt_deg": 73.6
  },
  "appearance": {
    "color_en": "warm beige",
    "color_zh": "暖米色",
    "rgb_median": [
      161,
      134,
      103
    ],
    "brightness": "medium"
  },
  "flow_mag_px": 12.81,
  "flow_residual_px": 14.5,
  "som_id": 0,
  "track_id": "trk_015",
  "track_seen_frames": 5,
  "fused_size_lwh_m": [
    1.189,
    0.635,
    1.219
  ],
  "world_displacement_m": 0.47,
  "hand_dist_m": 3.804,
  "motion_status": "static_scene_element",
  "supported_by": null
}
```

**Sample Auto-Derived 3D Spatial QA (`spatial_qa_pairs[0]`)**:
```json
{
  "qa_type": "3d_localization_and_size",
  "question_en": "Where is the closest visible dining table ([1]) relative to the robot camera, and what are its estimated 3D dimensions?",
  "answer_en": "The brownish wood dining table ([1], track trk_000) is 1.55 m front-left of the camera (azimuth +22.2 deg), with reconstructed 3D size 1.80 x 1.26 x 0.78 m and surface type 'horizontal_support_surface'.",
  "question_zh": "画面中距离相机最近的dining table（[1]）位于什么方位和距离，其 3D 尺寸是多少？",
  "answer_zh": "该木棕色dining table（[1]，追踪ID trk_000）位于相机左前方 1.55 m 处（方位角 +22.2°），点云拟合 3D 尺寸约 1.80 × 1.26 × 0.78 m，表面几何属性为 horizontal_support_surface。"
}
```

</details>

---

## 3. 3FO4K5IX34GN OpenUSD Studio（`w23_ep04_studio_box32_toy_chain`）

- **自然语言任务**：`把32号纸箱推一下 ｜ 走到玩具旁边摸一下，再挥挥手`
- **10 通道动态同步预览**（含 3 视角 PBR + Depth / World Normals / Optical Flow / Instance Seg + 实时 3D 点云/OBB BEV + 41-DoF HUD + 3D Caption/QA）· [🎬 下载 1440×860 高清 MP4 (`3.0 MB`)](../assets/w26_studio_10ch_multimodal_v2.mp4)

![3FO4K5IX34GN OpenUSD Studio 10-Channel Animated Multimodal Showcase](../assets/w26_studio_10ch_multimodal_v2.gif)

- **12 通道全分辨率单帧全景图板**（`t = 47.08s`，额外展示去畸变左右 `94°` 针孔视图、胸部 Depth/Seg 以及 25 Hz 41-DoF Parquet 关节/手指开度波形）：

![3FO4K5IX34GN OpenUSD Studio 12-Panel Full-Modality Board](../assets/w26_multimodal_board_studio.png)

<details>
<summary><b>📄 展开查看该帧（t=47.08s）原始零特权 3D 场景理解标注 JSON（understanding_3d.jsonl & 3D Spatial QA）</b></summary>

**Dense 3D Caption (EN)**: [t=47.08s | 3FO4K5IX34GN OpenUSD Studio] Unitree G1 is standing steady at (0.03, -3.00) m executing 'v7_skill:ai4anim_wave' with hands free (aperture 8.9 cm). Visible 3D instances in the 160-deg fisheye view include: [1] white wooden bookshelf (1.83 m directly ahead, 3D box 1.26x1.01x0.74 m); [3] light gray chair (1.93 m front-right, 3D box 0.79x0.69x0.43 m); [0] light gray chair (2.01 m front-right, 3D box 1.28x0.81x1.06 m); [2] white chair (3.63 m front-right, 3D box 0.80x0.64x0.53 m). 3D geometry & topology: world-normal analysis detects a horizontal tabletop surface at z=0.74 m; [1]wooden bookshelf is to the left of [0]chair; [0]chair is in front of [2]chair.

**Dense 3D Caption (ZH)**: [t=47.08s | 3FO4K5IX34GN OpenUSD Studio] G1 位于 (0.03, -3.00) m 稳态站立，执行 v7_skill:ai4anim_wave，双掌空手（开度 8.9 cm）。160° 鱼眼当前视野内重建出可见 3D 物体：[1]白色wooden bookshelf（正前方 1.83 m，3D 尺寸 1.26×1.01×0.74 m）；[3]浅灰色chair（右前方 1.93 m，3D 尺寸 0.79×0.69×0.43 m）；[0]浅灰色chair（右前方 2.01 m，3D 尺寸 1.28×0.81×1.06 m）；[2]白色chair（右前方 3.63 m，3D 尺寸 0.80×0.64×0.53 m）。3D 几何与拓扑关系：法向分析检测到 z=0.74 m 的水平支撑台面（tabletop_surface）；[1]wooden bookshelf位于左侧[0]chair；[0]chair位于前方遮挡[2]chair。

**Sample Reconstructed 3D Object (`visible_objects_3d[0]`)**:
```json
{
  "label": "chair",
  "bbox_xyxy": [
    253,
    168,
    307,
    259
  ],
  "gdino_conf": 0.648,
  "siglip_pbr_conf": 0.822,
  "mask_strategy": "depth_band_cluster",
  "seg_id": -1,
  "pixel_count": 3216,
  "mask_fill_ratio": 0.636,
  "border_truncated": false,
  "center_world_m": [
    0.0333,
    -1.027,
    0.5292
  ],
  "center_cam_m": [
    1.513,
    -1.282,
    -0.317
  ],
  "center_ego_m": [
    1.514,
    -1.274,
    -0.221
  ],
  "size_lwh_m": [
    1.091,
    0.778,
    1.07
  ],
  "yaw_world_rad": 1.6051,
  "z_min_m": -0.0058,
  "z_max_m": 1.0642,
  "aabb_min_m": [
    -0.3375,
    -1.562,
    -0.0053
  ],
  "aabb_max_m": [
    0.3941,
    -0.5062,
    1.0508
  ],
  "dist_cam_m": 2.008,
  "dist_ego_xy_m": 1.979,
  "bearing_cam_en": "front-right",
  "bearing_cam_zh": "右前方",
  "azimuth_cam_deg": -40.3,
  "bearing_ego_en": "front-right",
  "bearing_ego_zh": "右前方",
  "azimuth_ego_deg": -40.1,
  "normal_analysis": {
    "surface_type": "compact_3d_object",
    "horizontal_frac": 0.298,
    "upward_frac": 0.298,
    "vertical_frac": 0.509,
    "mean_normal_world": [
      -0.332,
      -0.72,
      0.61
    ],
    "tilt_deg": 52.4
  },
  "appearance": {
    "color_en": "light gray",
    "color_zh": "浅灰色",
    "rgb_median": [
      186,
      183,
      179
    ],
    "brightness": "bright"
  },
  "flow_mag_px": 3.33,
  "flow_residual_px": 1.86,
  "som_id": 0,
  "track_id": "trk_017",
  "track_seen_frames": 5,
  "fused_size_lwh_m": [
    1.283,
    0.813,
    1.057
  ],
  "world_displacement_m": 0.56,
  "hand_dist_m": 1.658,
  "motion_status": "static_scene_element",
  "supported_by": "plane_floor"
}
```

**Sample Auto-Derived 3D Spatial QA (`spatial_qa_pairs[0]`)**:
```json
{
  "qa_type": "3d_localization_and_size",
  "question_en": "Where is the closest visible wooden bookshelf ([1]) relative to the robot camera, and what are its estimated 3D dimensions?",
  "answer_en": "The white wooden bookshelf ([1], track trk_018) is 1.83 m directly ahead of the camera (azimuth -7.2 deg), with reconstructed 3D size 1.26 x 1.01 x 0.74 m and surface type 'compact_3d_object'.",
  "question_zh": "画面中距离相机最近的wooden bookshelf（[1]）位于什么方位和距离，其 3D 尺寸是多少？",
  "answer_zh": "该白色wooden bookshelf（[1]，追踪ID trk_018）位于相机正前方 1.83 m 处（方位角 -7.2°），点云拟合 3D 尺寸约 1.26 × 1.01 × 0.74 m，表面几何属性为 compact_3d_object。"
}
```

</details>
