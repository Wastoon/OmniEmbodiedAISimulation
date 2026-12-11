"""Week 8 v5: Unified Omni-NSM (K=12 Weight-Blended Mixture-of-Experts Whole-Body Cerebellum)
for Unitree G1 23-DoF — ONE single neural network unifying:
  - Real-Physics Dual-Table Pick-Carry-Place HOI (Modes 0..4, 48-Voxel Cylindrical Scene Sensor
    + Bi-Directional Object-Space Control, ZERO fake welds); AND
  - General Whole-Body Motion Tracking (Mode 5, ALL 26 Kimodo-G1 / AI4AnimationPy / HybrIK
    clips + zero-shot open-vocabulary --extra_clips via 38D future reference window!).

Faithfully extends Sebastian Starke et al. (SIGGRAPH Asia 2019),
"Neural State Machine for Character-Scene Interactions" into a truly universal single-policy
embodied cerebellum with ZERO discrete policy swaps across all 6 continuous modes.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from g1_23dof_mjwarp_hoi_env import (
    G1_HOI_DEFAULT_LEGS,
    _DOF_MIRROR_PERM,
    _DOF_MIRROR_SIGN,
)
from nsm_hoi_network import (
    NSMHOIActor,
    NSM_ARM_MODES_5X10,
    NSM_VOXEL_DIM,
    ONNXMLPTeacher,
    VOXEL_OFFSETS_LOCAL_NP,
    WeightBlendedExpertLinear,
    _VOXEL_MIRROR_PERM,
    compute_volumetric_occupancy_np,
    compute_volumetric_occupancy_torch,
    mirror_dof_torch,
)


def load_nsm_v4_teacher_from_onnx(onnx_path: str | Path) -> NSMHOIActor:
    """Load verified Week 8 v4 NSMHOIActor weights directly from ONNX onto PyTorch GPU (bit-exact <1e-6)."""
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(onnx_path))
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    net = NSMHOIActor()
    sd = net.state_dict()
    for k in sd:
        if k in inits:
            sd[k] = torch.from_numpy(inits[k].copy())
    # Map flattened WeightBlendedExpertLinear weights by exact flat shape
    flat_map = {arr.shape: arr for name, arr in inits.items() if name not in sd and arr.ndim == 2}
    for k in ("expert_fc1.weight", "expert_fc2.weight", "expert_fc3.weight"):
        shp = sd[k].shape  # (K, out, in)
        flat_shp = (shp[0], shp[1] * shp[2])
        assert flat_shp in flat_map, f"Missing ONNX weight for {k} with flat shape {flat_shp}"
        sd[k] = torch.from_numpy(flat_map[flat_shp].reshape(shp).copy())
    net.load_state_dict(sd)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net

# ---------------------------------------------------------------------------
# Unified Omni-NSM v5 Dimensions & Constants (bit-for-bit identical GPU/CPU)
# ---------------------------------------------------------------------------
OMNI_NUM_EXPERTS = 12
OMNI_NUM_MODES = 6  # [0: Idle, 1: EmptyWalk, 2: PickLift, 3: LoadedCarry, 4: PlaceRelease, 5: GeneralMimic]

# Observation Layout (203D total):
#   [0:3]     base_ang_vel_local * 0.25               (3)
#   [3:6]     proj_grav                               (3)
#   [6:29]    dof_pos - q_base_23                     (23)
#   [29:52]   dof_vel * 0.05                          (23)
#   [52:75]   prev_action_23                          (23)
#   [75:77]   [sin(2pi*phi), cos(2pi*phi)]            (2)
#   [77:80]   egocentric vel cmd [vx*2, vy*2, wz*0.25](3)
#   [80:86]   continuous 6-mode c_action in Delta^5   (6)
#   [86:91]   bi-dir goal [gx, gy, sin, cos, lam]     (5)
#   [91:94]   box_pos_l                               (3)
#   [94:97]   box_vel_l                               (3)
#   [97:103]  box_rot6d                               (6)
#   [103:106] l_palm_to_box_err                       (3)
#   [106:109] r_palm_to_box_err                       (3)
#   [109:112] box_in_table_b_frame                    (3)
#   [112:115] box_to_goal_l                           (3)
#   [115:117] [lifted_h, both_near]                   (2)
#   [117:165] 48-voxel cylindrical occupancy          (48)
#   --- General Mimic Future Reference Window (38D, smoothly gated by c_action[5]) ---
#   [165:168] ref_lin_vel_0 * 2.0                     (3)
#   [168:171] ref_ang_vel_0 * 0.25                    (3)
#   [171:172] (ref_pz_0 - 0.78) * 3.0                 (1)
#   [172:195] ref_q_t5 - dof_pos                      (23)
#   [195:197] ref_contact_0                           (2)
#   [197:199] ref_lin_vel_t10[0:2] * 2.0              (2)
#   [199:200] ref_ang_vel_t10[2:3] * 0.25             (1)
#   [200:203] ref_proj_grav_0                         (3)
#   [203:206] base_ang_vel_rot * 0.25 (HOI IMU frame) (3)
OMNI_OBS_DIM = 206
OMNI_ACTION_DIM = 23
OMNI_ACTION_EMA_ALPHA = 0.72
OMNI_ACTION_SCALE = np.array([0.32] * 13 + [0.48] * 10, dtype=np.float32)
W7_MIMIC_ACTION_SCALE = np.array([0.22] * 13 + [0.25] * 10, dtype=np.float32)

OMNI_MODE_NAMES = [
    "Idle",
    "EmptyWalk",
    "PickLift",
    "LoadedCarry",
    "PlaceRelease",
    "GeneralMimic",
]


def compute_omni_base_pose_np(
    c_action: np.ndarray,
    gait_leg_q13: np.ndarray,
    mimic_ref_q23: np.ndarray | None = None,
) -> np.ndarray:
    """Smooth continuous 23-DoF base pose across ALL 6 modes (zero jumps between HOI & GeneralMimic!)."""
    w_hoi = float(np.sum(c_action[:5]))
    w_mimic = float(c_action[5])
    if w_hoi > 1e-6:
        c5 = c_action[:5] / w_hoi
    else:
        c5 = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    w_move = float(np.clip(c5[1] + c5[3], 0.0, 1.0))
    leg_hoi = w_move * gait_leg_q13 + (1.0 - w_move) * np.asarray(G1_HOI_DEFAULT_LEGS, dtype=np.float32)
    arm_hoi = c5 @ NSM_ARM_MODES_5X10
    q_hoi = np.concatenate([leg_hoi, arm_hoi]).astype(np.float32)

    if mimic_ref_q23 is None or w_mimic <= 1e-6:
        return q_hoi
    return ((1.0 - w_mimic) * q_hoi + w_mimic * mimic_ref_q23.astype(np.float32)).astype(np.float32)


def compute_omni_base_pose_torch(
    c_action: torch.Tensor,
    gait_leg_q13: torch.Tensor,
    default_legs: torch.Tensor,
    arm_modes_5x10: torch.Tensor,
    mimic_ref_q23: torch.Tensor,
) -> torch.Tensor:
    """Vectorized GPU version of compute_omni_base_pose_np [N, 23]."""
    c5_raw = c_action[:, :5]
    w_hoi = c5_raw.sum(dim=-1, keepdim=True)  # [N, 1]
    c5_safe = torch.where(
        w_hoi > 1e-5,
        c5_raw / w_hoi.clamp(min=1e-5),
        torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=c_action.device, dtype=c_action.dtype).unsqueeze(0),
    )
    w_move = (c5_safe[:, 1:2] + c5_safe[:, 3:4]).clamp(0.0, 1.0)
    leg_hoi = w_move * gait_leg_q13 + (1.0 - w_move) * default_legs.unsqueeze(0)
    arm_hoi = c5_safe @ arm_modes_5x10
    q_hoi = torch.cat([leg_hoi, arm_hoi], dim=-1)

    w_mimic = c_action[:, 5:6].clamp(0.0, 1.0)
    return (1.0 - w_mimic) * q_hoi + w_mimic * mimic_ref_q23


def mirror_omni_nsm_obs_torch(obs: torch.Tensor) -> torch.Tensor:
    """Exact Z2 Left/Right Mirror Symmetry Involution on 203-dim Omni-NSM observations [B, 203]."""
    m = obs.clone()
    # [0:3] base_ang_vel: flip wx, wz
    m[:, 0] = -obs[:, 0]
    m[:, 2] = -obs[:, 2]
    # [3:6] proj_grav: flip gy
    m[:, 4] = -obs[:, 4]
    # [6:29] dof_pos - q_base, [29:52] dof_vel, [52:75] prev_action
    m[:, 6:29] = mirror_dof_torch(obs[:, 6:29])
    m[:, 29:52] = mirror_dof_torch(obs[:, 29:52])
    m[:, 52:75] = mirror_dof_torch(obs[:, 52:75])
    # [75:77] gait clock: shift phase by 0.5 -> negate (sin, cos)
    m[:, 75:77] = -obs[:, 75:77]
    # [77:80] vel_cmd [vx, vy, wz]: flip vy, wz
    m[:, 78] = -obs[:, 78]
    m[:, 79] = -obs[:, 79]
    # [80:86] c_action (6 modes): invariant!
    # [86:91] bi_dir_goal [gx, gy, sin_dyaw, cos_dyaw, lam]: flip gy, sin_dyaw
    m[:, 87] = -obs[:, 87]
    m[:, 88] = -obs[:, 88]
    # [91:94] box_pos_l, [94:97] box_vel_l: flip y
    m[:, 92] = -obs[:, 92]
    m[:, 95] = -obs[:, 95]
    # [97:103] box_rot6d = [col0_x, col0_y, col0_z, col1_x, col1_y, col1_z]:
    # Under Y-reflection: col0 flips y (idx 98); col1 (box +Y axis) flips x, z (idx 100, 102)
    m[:, 98] = -obs[:, 98]
    m[:, 100] = -obs[:, 100]
    m[:, 102] = -obs[:, 102]
    # [103:106] l_palm_err <-> [106:109] r_palm_err (swap + flip y!)
    m[:, 103:106] = obs[:, 106:109]
    m[:, 106:109] = obs[:, 103:106]
    m[:, 104] = -obs[:, 107]
    m[:, 107] = -obs[:, 104]
    # [109:112] box_in_table_b_frame: flip y
    m[:, 110] = -obs[:, 110]
    # [112:115] box_to_goal_l: flip y
    m[:, 113] = -obs[:, 113]
    # [115:117] [lifted_h, both_near]: invariant!
    # [117:165] 48 cylindrical voxels: permute sector s -> (-s) % 8
    vperm = torch.tensor(_VOXEL_MIRROR_PERM, device=obs.device, dtype=torch.long)
    m[:, 117:165] = obs[:, 117:165][:, vperm]
    # [165:168] ref_lin_vel_0: flip vy
    m[:, 166] = -obs[:, 166]
    # [168:171] ref_ang_vel_0: flip wx, wz
    m[:, 168] = -obs[:, 168]
    m[:, 170] = -obs[:, 170]
    # [171:172] ref_pz_0: invariant
    # [172:195] ref_q_t5 - dof_pos: exact 23-DoF mirror!
    m[:, 172:195] = mirror_dof_torch(obs[:, 172:195])
    # [195:197] ref_contact_0: swap L <-> R
    m[:, 195] = obs[:, 196]
    m[:, 196] = obs[:, 195]
    # [197:199] ref_lin_vel_t10[0:2]: flip vy10
    m[:, 198] = -obs[:, 198]
    # [199:200] ref_ang_vel_t10[2]: flip wz10
    m[:, 199] = -obs[:, 199]
    # [200:203] ref_proj_grav_0: flip gy
    m[:, 201] = -obs[:, 201]
    # [203:206] base_ang_vel_rot: flip wx, wz
    if obs.shape[1] >= 206:
        m[:, 203] = -obs[:, 203]
        m[:, 205] = -obs[:, 205]
    return m


class OmniNSMActor(nn.Module):
    """Single Unified SIGGRAPH Asia 2019 Omni-NSM Whole-Body Cerebellum (K=12 Weight-Blended Experts).

    Outputs BOTH:
      - actions:      [B, 23] unified residual joint targets (shared across ALL 6 modes!)
      - gate_weights: [B, 12] live expert blending weights omega(t) in Delta^11
    """

    def __init__(
        self,
        obs_dim: int = OMNI_OBS_DIM,
        action_dim: int = OMNI_ACTION_DIM,
        num_experts: int = OMNI_NUM_EXPERTS,
        env_latent_dim: int = 16,
        gate_hidden: int = 128,
        motion_h1: int = 384,
        motion_h2: int = 256,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_experts = num_experts

        # 1. Volumetric 3D Scene Environment Encoder (48 voxels -> 32 -> 16)
        self.env_encoder = nn.Sequential(
            nn.Linear(NSM_VOXEL_DIM, 32),
            nn.ELU(),
            nn.Linear(32, env_latent_dim),
            nn.ELU(),
        )

        # 2. Gating Network Omega -> K=12 softmax blending weights
        # Inputs: ang_v(3) + grav(3) + phase(2) + vel_cmd(3) + c_action(6) + bi_dir_goal(5)
        #         + hoi_flags(2) + mimic_cues(12: lv0(3), av0(3), pz0(1), ct0(2), pg0(3)) + env_z(16) = 52D
        gate_in_dim = 3 + 3 + 2 + 3 + OMNI_NUM_MODES + 5 + 2 + 12 + env_latent_dim
        self.gating_net = nn.Sequential(
            nn.Linear(gate_in_dim, gate_hidden),
            nn.ELU(),
            nn.Linear(gate_hidden, gate_hidden),
            nn.ELU(),
            nn.Linear(gate_hidden, num_experts),
        )

        # 3. K=12 Weight-Blended Mixture-of-Experts Motion Prediction Network Theta
        # Main input: all non-voxel state (155D) + env_z(16D) = 171D -> 384 -> 256 -> 23
        motion_in_dim = (obs_dim - NSM_VOXEL_DIM) + env_latent_dim
        self.fc1 = WeightBlendedExpertLinear(motion_in_dim, motion_h1, num_experts)
        self.fc2 = WeightBlendedExpertLinear(motion_h1, motion_h2, num_experts)
        self.fc3 = WeightBlendedExpertLinear(motion_h2, action_dim, num_experts)

        self.log_std = nn.Parameter(torch.full((action_dim,), -1.8))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        vox = obs[:, 117:165]
        env_z = self.env_encoder(vox)

        gate_in = torch.cat(
            [
                obs[:, 0:6],      # ang_vel(3), grav(3)
                obs[:, 75:91],    # phase(2), vel_cmd(3), c_action(6), bi_dir_goal(5)
                obs[:, 115:117],  # [lifted_h, both_near]
                obs[:, 165:172],  # ref_lv0(3), ref_av0(3), ref_pz0(1)
                obs[:, 195:197],  # ref_ct0(2)
                obs[:, 200:203],  # ref_pg0(3)
                env_z,            # 3D scene occupancy latent(16)
            ],
            dim=-1,
        )
        omega = F.softmax(self.gating_net(gate_in), dim=-1)

        main_in = torch.cat([obs[:, :117], obs[:, 165:203], env_z], dim=-1)
        h = F.elu(self.fc1(main_in, omega))
        h = F.elu(self.fc2(h, omega))
        actions = self.fc3(h, omega)
        return actions, omega


class OmniNSMUpcycledActor(nn.Module):
    """MoE-Upcycled Single Unified SIGGRAPH'19 Omni-NSM Whole-Body Cerebellum (K=12 Experts).

    Combines inside ONE single differentiable ONNX graph (ZERO discrete policy swaps!):
      - E0..E7  (K=8 Weight-Blended HOI Experts): Upcycled from verified 8/10 Week 8 v4 NSM-HOI
        (48-voxel cylindrical scene occupancy + Bi-Directional goal control + ±30 N push recovery).
      - E8..E11 (K=4 Weight-Blended Universal-Skill Experts): Upcycled from verified 13/13 Week 7 v2
        Universal Tracker with a learned K=4 motion-cue gating network specializing across
        locomotion, acrobatics (squat), upper-body gestures (wave/boxing), and HybrIK video clips.
      - Learned Cross-Domain Transition Adapter: Activated smoothly by 4*alpha*(1-alpha) ONLY during
        continuous HOI <-> GeneralMimic blending (0 < c_action[5] < 1), guaranteeing ZERO catastrophic
        forgetting on pure HOI (alpha=0) and pure Universal Mimic (alpha=1)!

    Single input: obs [B, 206] -> Single outputs: (actions [B, 23], gate_weights [B, 12]).
    """

    def __init__(self, nsm_v4_onnx: str | Path, w7_v2_onnx: str | Path) -> None:
        super().__init__()
        import onnx
        from onnx import numpy_helper

        self.obs_dim = OMNI_OBS_DIM
        self.action_dim = OMNI_ACTION_DIM
        self.num_experts = OMNI_NUM_EXPERTS

        # 1. E0..E7: Upcycled K=8 Weight-Blended NSM-HOI manifold
        self.hoi_nsm = load_nsm_v4_teacher_from_onnx(nsm_v4_onnx)
        for p in self.hoi_nsm.parameters():
            p.requires_grad_(False)

        # 2. E8..E11: Upcycled K=4 Universal-Skill Weight-Blended Experts (initialized from verified W7 v2 MLP)
        w7_model = onnx.load(str(w7_v2_onnx))
        w7_init = {t.name: numpy_helper.to_array(t).copy() for t in w7_model.graph.initializer}
        lin_params: list[tuple[np.ndarray, np.ndarray]] = []
        for node in w7_model.graph.node:
            if node.op_type == "Gemm":
                w = w7_init[node.input[1]]
                b = w7_init[node.input[2]]
                trans_b = any(a.name == "transB" and a.i == 1 for a in node.attribute)
                if not trans_b:
                    w = w.T
                lin_params.append((w, b))
        assert len(lin_params) == 4, f"Expected 4 Gemm layers in W7 v2 ONNX, got {len(lin_params)}"
        self.w7_layers = nn.ModuleList()
        for w, b in lin_params:
            lin = nn.Linear(w.shape[1], w.shape[0])
            with torch.no_grad():
                lin.weight.copy_(torch.from_numpy(w))
                lin.bias.copy_(torch.from_numpy(b))
            for p in lin.parameters():
                p.requires_grad_(False)
            self.w7_layers.append(lin)

        # K=4 Learned Skill-Specialization Gating Head for E8..E11 (driven by 12D motion cues: lv0, av0, pz0, ct0, pg0)
        self.mimic_gating = nn.Sequential(
            nn.Linear(12, 64),
            nn.ELU(),
            nn.Linear(64, 4),
        )

        # 3. Learned Cross-Domain Transition Residual Adapter (active smoothly at 0 < c_action[5] < 1)
        self.trans_adapter = nn.Sequential(
            nn.Linear(OMNI_OBS_DIM, 192),
            nn.ELU(),
            nn.Linear(192, 128),
            nn.ELU(),
            nn.Linear(128, OMNI_ACTION_DIM),
        )
        nn.init.zeros_(self.trans_adapter[-1].weight)
        nn.init.zeros_(self.trans_adapter[-1].bias)

        self.register_buffer("omni_to_w7_scale", torch.tensor(OMNI_ACTION_SCALE / W7_MIMIC_ACTION_SCALE, dtype=torch.float32))
        self.register_buffer("w7_to_omni_scale", torch.tensor(W7_MIMIC_ACTION_SCALE / OMNI_ACTION_SCALE, dtype=torch.float32))
        self.register_buffer("idle_c5", torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Continuous domain blending scalar alpha_m in [0, 1] from c_action[5]
        alpha_m = torch.clamp(obs[:, 85:86], 0.0, 1.0)
        one_minus_a = 1.0 - alpha_m

        # --- Branch A (E0..E7): K=8 Weight-Blended HOI Manifold ---
        c5_raw = obs[:, 80:85]
        c5_sum = c5_raw.sum(dim=-1, keepdim=True)
        c5_eff = torch.where(c5_sum > 1e-4, c5_raw / c5_sum.clamp(min=1e-4), self.idle_c5.expand_as(c5_raw))
        obs164 = torch.cat([obs[:, 203:206], obs[:, 3:80], c5_eff, obs[:, 86:165]], dim=-1)
        act_hoi, om_hoi_8 = self.hoi_nsm(obs164)
        act_hoi = torch.clamp(act_hoi, -6.0, 6.0)

        # --- Branch B (E8..E11): K=4 Universal-Skill Manifold (exact W7 v2 113D slice!) ---
        # Note: obs[:, 165:203] was scaled by w_m=c_action[5] during obs build; unscale cleanly when active!
        inv_wm = 1.0 / alpha_m.clamp(min=0.05)
        mimic_raw = obs[:, 165:203] * inv_wm
        prev_w7 = obs[:, 52:75] * self.omni_to_w7_scale.unsqueeze(0)
        obs113 = torch.cat([
            obs[:, 0:6],           # ang_v_local(3), grav(3)
            mimic_raw[:, 0:7],     # ref_lv0(3), ref_av0(3), ref_pz0(1)
            obs[:, 6:52],          # dp - q_base(23), dv(23)
            prev_w7,               # prev_action in W7 scale(23)
            mimic_raw[:, 7:38],    # ref_q5-dp(23), ct0(2), lv10(2), av10z(1), pg0(3)
        ], dim=-1)
        h = F.elu(self.w7_layers[0](obs113))
        h = F.elu(self.w7_layers[1](h))
        h = F.elu(self.w7_layers[2](h))
        act_w7 = torch.clamp(self.w7_layers[3](h), -3.0, 3.0)
        act_mimic = act_w7 * self.w7_to_omni_scale.unsqueeze(0)

        mimic_cues = torch.cat([mimic_raw[:, 0:7], mimic_raw[:, 30:32], mimic_raw[:, 35:38]], dim=-1)  # 12D
        om_mimic_4 = F.softmax(self.mimic_gating(mimic_cues), dim=-1)

        # --- Unified K=12 Gating Vector & Smooth Cross-Domain Transition Residual ---
        omega_12 = torch.cat([one_minus_a * om_hoi_8, alpha_m * om_mimic_4], dim=-1)
        trans_gate = 4.0 * alpha_m * one_minus_a
        delta_trans = torch.tanh(self.trans_adapter(obs)) * 0.85
        actions = one_minus_a * act_hoi + alpha_m * act_mimic + trans_gate * delta_trans
        return actions, omega_12


def export_omni_nsm_onnx(actor: nn.Module, onnx_path: str | Path) -> Path:
    """Export unified Omni-NSM actor to ONNX (single input obs_206 -> outputs actions_23 & gate_weights_12)."""
    actor_cpu = actor.to("cpu").eval()
    out_p = Path(onnx_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros((1, OMNI_OBS_DIM), dtype=torch.float32)
    torch.onnx.export(
        actor_cpu,
        dummy,
        str(out_p),
        input_names=["obs"],
        output_names=["actions", "gate_weights"],
        opset_version=17,
        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}, "gate_weights": {0: "batch"}},
        dynamo=False,
    )
    return out_p


if __name__ == "__main__":
    import time
    import onnxruntime as ort

    torch.manual_seed(0)
    # 1. Exact Z2 mirror involution test on 203D obs
    x = torch.randn(32, OMNI_OBS_DIM)
    x_mm = mirror_omni_nsm_obs_torch(mirror_omni_nsm_obs_torch(x))
    inv_diff = float((x - x_mm).abs().max().item())
    print(f"[Unit Test 1] 203D Z2 Mirror Involution max_diff = {inv_diff:.2e}")
    assert inv_diff == 0.0

    # 2. NumPy vs PyTorch base pose parity
    c_np = np.array([0.1, 0.2, 0.0, 0.3, 0.0, 0.4], dtype=np.float32)
    gl_np = np.random.randn(13).astype(np.float32)
    mr_np = np.random.randn(23).astype(np.float32)
    qb_np = compute_omni_base_pose_np(c_np, gl_np, mr_np)
    qb_th = compute_omni_base_pose_torch(
        torch.tensor(c_np).unsqueeze(0),
        torch.tensor(gl_np).unsqueeze(0),
        torch.tensor(G1_HOI_DEFAULT_LEGS, dtype=torch.float32),
        torch.tensor(NSM_ARM_MODES_5X10, dtype=torch.float32),
        torch.tensor(mr_np).unsqueeze(0),
    )[0].numpy()
    bp_diff = float(np.max(np.abs(qb_np - qb_th)))
    print(f"[Unit Test 2] Base Pose NumPy vs PyTorch max_diff = {bp_diff:.2e}")
    assert bp_diff < 1e-6

    # 3. OmniNSMActor ONNX export & Mac CPU inference benchmark
    net = OmniNSMActor()
    n_params = sum(p.numel() for p in net.parameters())
    tmp_onnx = Path("/tmp/ephemeral-ctx/w8v5-w10-20261211/test_omni_nsm.onnx")
    export_omni_nsm_onnx(net, tmp_onnx)
    sess = ort.InferenceSession(str(tmp_onnx), providers=["CPUExecutionProvider"])
    x1 = torch.randn(1, OMNI_OBS_DIM)
    with torch.no_grad():
        a_th, g_th = net(x1)
    a_ort, g_ort = sess.run(["actions", "gate_weights"], {"obs": x1.numpy()})
    ad = float(np.max(np.abs(a_th.numpy() - a_ort)))
    gd = float(np.max(np.abs(g_th.numpy() - g_ort)))
    t0 = time.perf_counter()
    for _ in range(500):
        sess.run(["actions", "gate_weights"], {"obs": x1.numpy()})
    ms = (time.perf_counter() - t0) * 1000.0 / 500.0
    tmp_onnx.unlink(missing_ok=True)
    print(f"[Unit Test 3] OmniNSMActor ({n_params/1e6:.2f}M params, K=12): ONNX act_diff={ad:.2e}, gate_diff={gd:.2e}, Mac CPU={ms:.3f} ms/step ({1000/ms:.1f} kHz)")
    assert ad < 1e-5 and gd < 1e-5
    print("ALL OMNI-NSM V5 UNIT TESTS PASSED!")
