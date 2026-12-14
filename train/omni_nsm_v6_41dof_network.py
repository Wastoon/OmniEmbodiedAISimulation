"""Week 20 (Milestone 25): Unified 41-DoF Whole-Body Loco-Manipulation Omni-NSM v6 (K=12 Weight-Blended MoE).

ONE single 50 Hz neural network controlling ALL 41 active DoFs of Unitree G1 29-DoF + Inspire 5-Finger hands:
  - 12 Legs + 3 Waist + 14 Dual-Arms (7L + 7R) + 12 Active Inspire 5-Finger Joints (plus 12 mechanical mimic links = 53 actuators!)

Faithfully extends SIGGRAPH Asia 2019 Neural State Machine (`WeightBlendedExpertLinear`, K=12 experts)
to 4 unified whole-body modes with ZERO policy switching and ZERO upper/lower observation hacks:
  - Mode 0 (`LOCO_NAV`):       Omnidirectional bipedal locomotion + natural arm swing + open fingers
  - Mode 1 (`GRASP_LIFT`):     Whole-body waist-lean + 6D palm reaching + 10-finger pure-physics grasp & lift
  - Mode 2 (`CARRY_WALK`):     Low-bobbing bipedal walking while holding a real free-body physics object in Inspire hands
  - Mode 3 (`EXPRESSIVE_SKILL`): Whole-body balance + expressive skills (`wave`, `celebrate`, `bow`, `salute`, `touch`, `humoto`)

Observation (`180D`, 100% world-position invariant & scene-agnostic):
  [0:3]     base_ang_vel * 0.25 (pelvis frame)
  [3:6]     projected_gravity (pelvis frame)
  [6:9]     cmd_vel * [2.0, 2.0, 0.25]
  [9:50]    q_rel_41 = q41 - default_41
  [50:91]   dq_41 * 0.05 (clipped [-5, 5])
  [91:132]  last_act_41
  [132:134] [sin(2*pi*phase), cos(2*pi*phase)]
  [134:138] mode_onehot (4D)
  [138:150] [l_palm_tgt_torso(3), l_palm_err_torso(3), r_palm_tgt_torso(3), r_palm_err_torso(3)]
  [150:162] finger_tgt_12 (from DexGraspAnything-Inspire Diffusion ONNX!)
  [162:166] [obj_rel_torso(3), squeeze_gate(1)]
  [166:180] arm_skill_ref_14 (relative arm target for Mode 3 expressive skills; zero in Modes 0/1/2)

Exports cleanly to `< 3.8 MB` FP32 ONNX (`opset 17`) with `< 0.5 ms` Mac CPU inference latency!
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OBS_DIM_V6 = 180
ACT_DIM_V6 = 41
NUM_EXPERTS_V6 = 12

# Per-DoF action scaling around G1_41_DEFAULT_ANGLES:
#   12 legs (0.25), 3 waist (yaw=0.25, roll=0.18, pitch=0.30), 14 arms (0.85), 12 Inspire active fingers (0.85)
ACT_SCALE_41_NP = np.array(
    [0.25] * 12
    + [0.25, 0.18, 0.30]
    + [0.85] * 14
    + [0.85] * 12,
    dtype=np.float32,
)

# Exact 34D gating feature slice indices inside the 180D observation vector (for fast ONNX-native slicing):
#   ang_vel(0:3), proj_grav(3:6), cmd_vel(6:9), phase(132:134), mode(134:138),
#   palm_err_L(141:144), palm_err_R(147:150), finger_tgt(150:162), squeeze_gate(165:166) -> 34D!
GATE_DIM_V6 = 34


def extract_gate_features_v6(obs: torch.Tensor) -> torch.Tensor:
    """Extract 34D gating context directly from the 180D unified observation (ONNX-native slices)."""
    return torch.cat([
        obs[:, 0:9],        # 9: ang_vel, proj_grav, cmd_vel
        obs[:, 132:138],    # 6: sin/cos phase + 4D mode_onehot
        obs[:, 141:144],    # 3: L palm error in torso frame
        obs[:, 147:150],    # 3: R palm error in torso frame
        obs[:, 150:162],    # 12: Inspire 12D finger target
        obs[:, 165:166],    # 1: squeeze gate
    ], dim=-1)


class WeightBlendedExpertLinear(nn.Module):
    """SIGGRAPH Asia 2019 Neural State Machine Weight-Blended MoE Linear Layer (ONNX opset-17 native!)."""

    def __init__(self, in_features: int, out_features: int, num_experts: int = NUM_EXPERTS_V6) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_experts = num_experts
        bound = 1.0 / math.sqrt(in_features)
        self.weight = nn.Parameter(torch.empty(num_experts, out_features, in_features).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.zeros(num_experts, out_features))

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Compute y_b = (sum_k w_{b,k} W_k) x_b + sum_k w_{b,k} b_k using pure matmul (clean ONNX export!)."""
        B = x.shape[0]
        # Blend weights: (B, K) @ (K, O*I) -> (B, O, I)
        w_flat = self.weight.reshape(self.num_experts, self.out_features * self.in_features)
        W_blend = torch.matmul(w, w_flat).reshape(B, self.out_features, self.in_features)
        b_blend = torch.matmul(w, self.bias)  # (B, O)
        return torch.bmm(W_blend, x.unsqueeze(-1)).squeeze(-1) + b_blend


class OmniNSMv6Actor(nn.Module):
    """Unified 41-DoF K=12 Weight-Blended MoE Whole-Body Cerebellum (~885k params, ~3.55 MB ONNX!)."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM_V6,
        act_dim: int = ACT_DIM_V6,
        num_experts: int = NUM_EXPERTS_V6,
        hidden1: int = 192,
        hidden2: int = 160,
        gate_hidden: int = 96,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_experts = num_experts

        self.gating = nn.Sequential(
            nn.Linear(GATE_DIM_V6, gate_hidden),
            nn.ELU(),
            nn.Linear(gate_hidden, gate_hidden),
            nn.ELU(),
            nn.Linear(gate_hidden, num_experts),
        )
        self.expert_fc1 = WeightBlendedExpertLinear(obs_dim, hidden1, num_experts)
        self.expert_fc2 = WeightBlendedExpertLinear(hidden1, hidden2, num_experts)
        self.expert_fc3 = WeightBlendedExpertLinear(hidden2, act_dim, num_experts)

    def forward_with_gates(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        g_in = extract_gate_features_v6(obs)
        gate_w = F.softmax(self.gating(g_in), dim=-1)  # (B, K)
        h = F.elu(self.expert_fc1(obs, gate_w))
        h = F.elu(self.expert_fc2(h, gate_w))
        act = self.expert_fc3(h, gate_w)
        return act, gate_w

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        act, _ = self.forward_with_gates(obs)
        return act


class OmniNSMv6ActorCritic(nn.Module):
    """PPO Actor-Critic wrapper around OmniNSMv6Actor with asymmetric privileged Critic."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM_V6,
        critic_obs_dim: int = OBS_DIM_V6 + 12,
        act_dim: int = ACT_DIM_V6,
        num_experts: int = NUM_EXPERTS_V6,
        init_noise_std: float = 0.22,
    ) -> None:
        super().__init__()
        self.actor = OmniNSMv6Actor(obs_dim=obs_dim, act_dim=act_dim, num_experts=num_experts)
        self.log_std = nn.Parameter(torch.full((act_dim,), math.log(init_noise_std), dtype=torch.float32))
        self.critic = nn.Sequential(
            nn.Linear(critic_obs_dim, 384),
            nn.ELU(),
            nn.Linear(384, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        critic_obs: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, gate_w = self.actor.forward_with_gates(obs)
        std = torch.exp(torch.clamp(self.log_std, -3.5, 0.35)).unsqueeze(0).expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(critic_obs).squeeze(-1)
        return action, log_prob, entropy, value, gate_w


def load_loco_23dof_teacher_torch(onnx_path: str, device: torch.device) -> nn.Module:
    """Load verified `g1_23dof_policy.onnx` directly onto PyTorch GPU for ultra-fast batched Stage-1 warmstart!"""
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(onnx_path))
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    # Extract Linear weight/bias pairs in graph topological order
    layers: list[nn.Module] = []
    for node in m.graph.node:
        if node.op_type == "Gemm":
            w_arr = inits[node.input[1]]
            b_arr = inits[node.input[2]]
            trans_b = any(a.name == "transB" and a.i == 1 for a in node.attribute)
            if not trans_b:
                w_arr = w_arr.T
            lin = nn.Linear(w_arr.shape[1], w_arr.shape[0])
            with torch.no_grad():
                lin.weight.copy_(torch.tensor(w_arr, dtype=torch.float32))
                lin.bias.copy_(torch.tensor(b_arr, dtype=torch.float32))
            layers.append(lin)
        elif node.op_type == "MatMul":
            w_arr = inits[node.input[1]].T
            lin = nn.Linear(w_arr.shape[1], w_arr.shape[0], bias=False)
            with torch.no_grad():
                lin.weight.copy_(torch.tensor(w_arr, dtype=torch.float32))
            layers.append(lin)
        elif node.op_type == "Add" and layers and isinstance(layers[-1], nn.Linear) and layers[-1].bias is None:
            for inp in node.input:
                if inp in inits:
                    b_arr = inits[inp]
                    layers[-1].bias = nn.Parameter(torch.tensor(b_arr, dtype=torch.float32))
        elif node.op_type == "Elu":
            layers.append(nn.ELU())
        elif node.op_type == "Relu":
            layers.append(nn.ReLU())
        elif node.op_type == "Tanh":
            layers.append(nn.Tanh())
        elif node.op_type == "Silu":
            layers.append(nn.SiLU())
    net = nn.Sequential(*layers).to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net
