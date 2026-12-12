# Week 18 Engineering Roadmap: Fine-Grained Dexterous Finger/Wrist Grasping via HUMOTO

## 1. Diagnosis of Current Manipulation Bottleneck (Week 16–17)

In Week 16–17, we solved **open-scene full-mesh collision avoidance (`0.00 mm / 0 cols`), zero-ghost native object movement, multi-clause NL planning, and full-PBR multimodal data generation**. However, the object pick-up and placement phase still relies on:
1. **23-DoF G1 Rigid Rubber Palms** (no articulated finger joints in `g1_23dof.xml`).
2. **Kinematic Palm-Cradle Carry Assist**: Once G1 reaches the table standoff and clamps its wrists inward, the target object's freejoint smoothly blends toward the midpoint between the two palms (and linearly lowers onto the destination table at placement), causing a visible "snap/pop-in" during grasp and "drop-out" during release.

To achieve **physically realistic, finger-level dexterous grasping & placement** across arbitrary room objects (wine bottles, flower vases, coffee mugs, ceramic bowls, boxes), we transition in **Week 18** to a **HUMOTO-Guided Articulated Hand-Object Interaction (HOI) Architecture**.

---

## 2. Proposed Architecture (4-Stage Upgrade Inspired by Adobe `HUMOTO`)

Reference corpus: [adobe-research/humoto](https://github.com/adobe-research/humoto) (4D Human-Object Interaction motions with articulated SMPL-X 52-joint body + **MANO 15-joint articulated fingers per hand** + synchronized 6-DoF object trajectories and contact states).

### Stage A — Upgrade Robot Embodiment (`g1_23dof` -> `g1_29dof + Dex3-1 / Inspire 5-Finger Dexterous Hands`)
- Replace fixed `*_wrist_roll_rubber_hand` end-effectors with **Unitree G1 29-DoF** (adding 3-DoF wrists: `wrist_roll`, `wrist_pitch`, `wrist_yaw`) + **Unitree Dex3-1 (7-DoF × 2 = 14 finger DoFs)** or **Inspire RH56DFX (6-DoF × 2 = 12 actuated finger DoFs)** MJCF assets.
- Add high-friction soft fingertip contact capsules (`mu = 1.8`, compliant `solref=[0.008, 1.0]`) + virtual **tactile force-sensor sites** on thumb, index, middle, and palm pads.

### Stage B — HUMOTO-to-G1 Whole-Body + Dexterous Finger Retargeting Pipeline (`motion_prior/humoto_dex_retargeter.py`)
1. **Body & Wrist Retargeting**: Extend our existing `ai4anim` / `HybrIK` analytical retargeter to map HUMOTO SMPL-X torso + 7-DoF arm + 3-DoF wrist poses onto G1 29-DoF.
2. **MANO Finger -> Dex3-1/Inspire Grasp Retargeting**:
   - Solve per-frame fingertip keypoint IK (thumb tip, index tip, middle tip, palm normal) in the **object-centric frame** (`T_obj^{-1} p_fingertip`) rather than world frame!
   - Why object-centric? Preserves exact **contact points and force-closure geometry** even when the object's size, table height, or yaw differs from the original HUMOTO clip!
3. **Contact Phase Auto-Labeling**: Extract continuous 4-phase contact schedules directly from HUMOTO fingertip-to-mesh signed distance (`d_tip < 8 mm`):
   - `Phase 1 (Pre-Grasp Approach)`: Fingers open to object-diameter-scaled aperture (`aperture = 1.25 * d_obj`).
   - `Phase 2 (Contact & Force Closure)`: Thumb opposes index/middle/ring fingers until antipodal normal forces satisfy friction-cone closure (`sum F_n >= m g / mu`).
   - `Phase 3 (Pure-Physics Transport)`: **ZERO kinematic teleport / zero `qpos[30:33]` override!** Object moves strictly via MuJoCo Coulomb contact friction & fingertip PD torques.
   - `Phase 4 (Compliant Placement & Finger Release)`: Lower until object bottom contacts table (`F_table > 0.8 m g`), progressively open fingers (`0.4 s` ramp), and retract wrist along surface normal.

### Stage C — Residual Contact-Aware RL Policy in `mujoco_warp` (V100 32GB, 2,048 Parallel Envs)
Train a **Dexterous HOI Tracking Policy** on V100 (`mujoco_warp 4.1`, `~200k+ steps/s`) conditioned on:
- **Observation (`obs`)**: G1 29-DoF + 14 finger proprioception, object relative 6-DoF pose + 3D bounding dimensions `(sx, sy, sz)` + local object SDF samples (`8×8×8` object-frame grid), fingertip tactile forces (`10-D`), and future HUMOTO reference window (`t, t+5, t+10`).
- **Reward Function (Pure Physics, Anti-Hacking)**:
  $$r = r_{\text{body\_track}} + r_{\text{finger\_obj\_frame}} + r_{\text{contact\_closure}} + r_{\text{obj\_6dof\_track}} - \lambda_{\text{slip}} \|\mathbf{v}_{\text{slip}}\|^2 - \lambda_{\text{pen}} d_{\text{scene\_pen}} - \lambda_{\text{imp}} \|\mathbf{F}_{\text{table\_slam}}\|$$
- **Curriculum (3 Stages)**:
  1. *Stage 1 (Tabletop Grasp Mastery)*: Randomized cylinders (bottles/glasses), vases, bowls, boxes across heights `0.60..1.05 m` and masses `0.15..1.5 kg` with **zero kinematic assist** (`obj` stays grasped solely by finger friction!).
  2. *Stage 2 (Loco-Manipulation Handoff)*: Seamlessly switch between our frozen `Omni-NSM` whole-body ESDF locomotion policy and the Dexterous Grasp-Hold-Place policy (lower-body balance coupled with upper-body finger force closure during walking acceleration!).
  3. *Stage 3 (Scene-Specific 2-Round Dual-Loop Residual RL)*: Deploy into unseen rooms (`AI55_002`, `AI043_001`, `3FO4K5IX34GN`) with full-scene `voxel_colliders` + Qwen-VL / SigLIP outer critic to guarantee `0.00 mm` collision and natural finger posture.

### Stage D — Verification & Acceptance Criteria for Week 18
- **Zero Kinematic Override**: `qpos[30:37]` NEVER written after reset — 100% pure MuJoCo contact physics from table lift to table release.
- **Pure-Physics Grasp Success Rate**: `>= 85%` across 4 unseen object geometries (wine bottle, flower vase, ceramic bowl, cardboard box) on randomized table heights (`0.65..1.00 m`).
- **Smooth Force-Closure Release**: Peak placement impulse `< 15 N`, zero bounce/tip-over, visually verified in close-up Blender PBR `chest_fisheye` & Rerun 3D contact-force vectors!
