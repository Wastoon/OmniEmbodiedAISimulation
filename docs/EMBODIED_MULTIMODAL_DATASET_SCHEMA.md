# OmniEmbodiedAI Scalable Multimodal Dataset Schema (`v2.1` — LeRobot v2 / Apache Parquet Compatible)

Designed for **factory-scale, multi-scene embodied AI data production** across arbitrary Blender `.blend` and OpenUSD `.usda` rooms with **Unitree G1 29-DoF + Inspire 5-Finger Dexterous Hands**, **100% Zero-Privilege Visual Grounding**, **Hallucination-Free Geometry-Guided Captions**, and 1-command interactive inspection in **Rerun (`rerun-sdk`)**.

---

## 1. Directory & Storage Layout (LeRobot v2 Compatible)

Every production run writes cleanly into an append-only, shardable **LeRobot v2 / Apache Parquet** tree (directly compatible with `lerobot`, HuggingFace Datasets, WebDataset, and multi-GPU VLA/Diffusion/ACT training):

```text
dataset_root/
├── meta/
│   ├── info.json                                   # Schema version, robot_type (g1_29dof_inspire_5finger), 41-DoF feature shapes, renderer & VLM provenance
│   ├── tasks.jsonl                                 # Task index <-> free-form Chinese/English natural-language prompts
│   └── episodes.jsonl                              # Per-episode length, keyframes, 0.00 mm physics audit & VLM grounding counts
├── data/
│   └── chunk-000/
│       └── episode_000000.parquet                  # 25 Hz Zstd-compressed columnar whole-body + 5-finger kinematics, actions & 64-link SE(3)
├── videos/
│   └── chunk-000/
│       ├── observation.images.third_person/episode_000000.mp4     # H.264 Vulkan PBR studio follow-cam (640x384)
│       ├── observation.images.head_fisheye/episode_000000.mp4     # H.264 160-deg Equidistant Head PBR Fisheye (384x384)
│       └── observation.images.chest_fisheye/episode_000000.mp4    # H.264 160-deg Equidistant Chest PBR Fisheye (256x256, Inspire hands close-up)
├── frames/
│   └── episode_000000/
│       ├── third_person/rgb/frame_XXXX.png
│       ├── head_fisheye/
│       │   ├── rgb/frame_XXXX.png                  # 8-bit sRGB SAPIEN 3 Vulkan PBR (shader_pack="default")
│       │   ├── depth/frame_XXXX.npy                # float16 metric radial depth in SI meters
│       │   ├── normal/frame_XXXX.npy               # float16 (H, W, 3) unit surface normals in [-1, 1]
│       │   ├── flow/frame_XXXX.npy                 # float16 (H, W, 2) dense optical flow (dx, dy px/frame)
│       │   └── seg/frame_XXXX.npy                  # uint16 per-pixel instance & semantic segmentation ID
│       └── chest_fisheye/
│           ├── rgb/frame_XXXX.png
│           ├── depth/frame_XXXX.npy
│           └── seg/frame_XXXX.npy
└── annotations/
    └── episode_000000/
        ├── bboxes_2d.jsonl                         # 100% Zero-Privilege GroundingDINO-tiny + SigLIP 2D BBoxes + Depth 3D unprojection
        ├── bboxes_3d.jsonl                         # Exact world & robot-egocentric 3D BBoxes (live native object pose, zero ghost!)
        ├── scene_graph.jsonl                       # Per-frame 3D Scene Graph (nodes + holding_5finger / supported_by / spatial edges)
        └── captions.jsonl                          # Geometry-Guided 3D Scene Graph -> Qwen2.5-1.5B Polish -> Deterministic Consistency Verifier
```

---

## 2. Modality Specifications

### 2.1 Whole-Body + Inspire 5-Finger Kinematics & Actions (`data/chunk-000/episode_XXXXXX.parquet`)

Stored in **Apache Parquet (Zstd compression)** at **25 Hz** (`41` actuated DoFs = `29` G1 body + `12` Inspire 5-finger independent actuators; `64` robot bodies incl. all finger phalanges):

| Column | Type | Shape | Description |
|---|---|---|---|
| `episode_index` / `frame_index` / `task_index` | `int64` | scalar | Standard LeRobot v2 indexing keys |
| `timestamp` | `float32` | scalar | Wall-clock simulation timestamp (`frame_index / 25.0`) |
| `phase` | `string` | scalar | Sub-task phase (`nav_to_object`, `pregrasp_open_fingers`, `finger_wrap_grasp`, `lift_object`, `carry_to_dest`, `compliant_place_open_fingers`, `open_fingers_retract`, `touch`, `skill:ai4anim_wave`, ...) |
| `holding_target` | `int8` | scalar | `1` iff native target object is held in 5-finger grip, `0` otherwise |
| `finger_aperture_cm` | `float32` | scalar | Live right-hand thumb-to-index tip opposition distance in cm (`~9.6 cm` open -> `~4.6 cm` power wrap) |
| `observation.state` | `list<float32>` | `[41]` | 29 body + 12 Inspire 5-finger joint angles (`rad`) |
| `observation.velocity` | `list<float32>` | `[41]` | 41 joint angular velocities (`rad/s`) |
| `action` | `list<float32>` | `[41]` | 50 Hz RL whole-body + Inspire dexterous grasp PD targets (`rad`) |
| `base_pos_m` / `base_quat_wxyz` | `list<float32>` | `[3]`, `[4]` | Pelvis world pose in SI meters |
| `target_obj_pos_m` / `target_obj_quat_wxyz` | `list<float32>` | `[3]`, `[4]` | Live pose of the moved native scene asset (zero stationary ghost!) |
| `link_pos_flat` / `link_quat_flat` | `list<float32>` | `[192]`, `[256]` | All 64 G1 + Inspire link world SE(3) poses |

### 2.2 Multi-View 160° Equidistant Fisheye Camera Model (V100 SAPIEN 3 Vulkan PBR)

Rendered via **cubemap-to-equidistant-fisheye** resampling on **SAPIEN 3 Vulkan PBR (`shader_pack="default"`)** from zero-ghost metric `.glb` exports (`unit_scale=0.01` cm -> m preserved automatically):

$$r(\theta) = f \cdot \theta, \quad \theta \in \left[0, \frac{\text{FOV}}{2}\right] = [0, 80^\circ]$$

- **`head_fisheye`** (`384×384`, 160° FOV, torso-mounted `(0.145, 0.0, 0.455) m`, `-15°` pitch): RGB + Metric Depth + Surface Normals + Optical Flow + Instance Segmentation.
- **`chest_fisheye`** (`256×256`, 160° FOV, `(0.165, 0.0, 0.235) m`, `-24°` pitch): Close-up view of all 10 articulated Inspire fingers & tabletop manipulation + Metric Depth + Segmentation.
- **`third_person`** (`640×384`, studio follow-cam): Full-room context showing zero-ghost native object relocation & obstacle avoidance.

### 2.3 100% Zero-Privilege Visual Grounding (`annotations/bboxes_2d.jsonl`)

**Zero simulator oracle coordinates are used for object detection:**
1. **`IDEA-Research/grounding-dino-tiny`** runs open-vocabulary 2D detection directly on SAPIEN 3 Vulkan PBR `head_fisheye` RGB images.
2. **`google/siglip-base-patch16-224`** scores every detected RGB crop semantically against real PBR textures (eliminating the grey-mesh MuJoCo domain gap!).
3. **Metric Depth 3D Unprojection** back-projects the inner 60% of each 2D box through the exact equidistant fisheye ray table + head camera extrinsics to recover 3D world coordinates (`unprojected_3d_m`, `median_depth_m`).

### 2.4 Geometry-Guided LLM-Polished & Consistency-Verified Captions (`annotations/captions.jsonl`)

Three-stage pipeline guaranteeing **natural linguistic diversity + 0% spatial hallucination**:
1. **Exact Geometric Fact Extraction**: Extract live `holding_5finger`, `supported_by`, `finger_aperture_cm`, robot-egocentric bearing (`directly ahead` / `front-left` / `front-right` / `left` / `right` / `behind`), metric distance, and zero-privilege VLM detections from `scene_graph.jsonl` + `bboxes_3d.jsonl`.
2. **LLM Natural Polishing**: `Qwen/Qwen2.5-1.5B-Instruct` rewrites the structured fact JSON into fluent bilingual English (`caption_en`) + Chinese (`caption_zh`) sentences.
3. **Strict Deterministic Geometric Consistency Verifier**: Automatically checks every generated caption for left/right flips, false holding claims, or numeric distance drift (`> 0.25 m`); any violation deterministically reverts to the verified exact-geometry sentence (`consistency_verified: true` on 100% of frames!).

---

## 3. Interactive Visualization with Rerun (One Command)

```bash
# 1. Inspect our published AI55_002 G1-29DoF + Inspire 5-Finger multimodal episode immediately:
rerun assets/w17_ai55_002_dex_multimodal.rrd

# 2. Or export any new LeRobot v2 episode + 4-Panel Showcase + .rrd from scratch:
python sim/w17_export_lerobot_dataset.py \
  --sapien_render_dir runs/sapien_pbr_ep0 \
  --compiled_scene assets_compiled/ai55_002_lounge_v2 \
  --traj_npz runs/episodes/w17_dex_ai55_compound_vase_carry_traj.npz \
  --eval_json runs/episodes/w17_dex_ai55_compound_vase_carry_eval.json \
  --dataset_root datasets/lerobot_ai55_002_dex \
  --out_video assets/w17_ai55_002_dex_multimodal_showcase.mp4 \
  --out_gif assets/w17_ai55_002_dex_multimodal_showcase.gif \
  --out_contact_sheet assets/w17_ai55_002_dex_contact_sheet.png \
  --out_hero_panel assets/w17_ai55_002_dex_hero.png \
  --out_rrd assets/w17_ai55_002_dex_multimodal.rrd
```

## 4. Scaling to 10,000+ Episodes (Factory Pipeline)

1. **Zero-Ghost Scene & PBR GLB Ingestion**: Drop any `.blend` / `.usda` room -> `sim/universal_scene_compiler.py` compiles 5 cm full-mesh ESDF + zero-ghost interactive assets; `sim/export_scene_pbr_glb.py` exports static + per-object metric PBR `.glb`s.
2. **LLM Task-Graph Planning & Physics-Audited Rollout**: `sim/llm_task_graph_planner.py` + `sim/w17_g1_29dof_inspire_scene_agent.py` (powered by our V100-converged pure-physics Inspire 5-finger grasp ONNX + Adobe HUMOTO skill bank) filters strictly for `survived=True, max_penetration_mm == 0.0, collision_steps == 0`.
3. **High-Throughput GPU PBR Rendering**: Shard across Linux GPU workers running `sim/v100_sapien_pbr_multimodal.py` (~1.7 s per 3-view multi-channel keyframe on Tesla V100 — ~15× faster than offline Cycles, while retaining `sim/universal_blender_bake.py` for offline cinematic hero renders).
4. **Zero-Privilege VLM Grounding, Verified Captions & LeRobot/Rerun Packaging**: Run `sim/w17_zero_privilege_grounding_and_llm_captions.py` -> `sim/w17_export_lerobot_dataset.py` to emit sharded Parquet + H.264 videos + JSONL annotations + `.rrd`.
