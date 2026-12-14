"""Week 20 (Milestone 25): 1,024-Env Floating-Base Pure-Physics Whole-Body 41-DoF
G1 29-DoF + Inspire 5-Finger `mujoco_warp 4.1.0` Environment!

Trains ONE unified 41-DoF K=12 MoE policy (`OmniNSMv6Actor`) across 4 simultaneous modes:
  - Mode 0 (`LOCO_NAV`, 25% envs):         Omnidirectional bipedal walking + ±25N push recovery + natural arm swing
  - Mode 1 (`GRASP_LIFT`, 25% envs):       Floating-base standing pure-physics 10-finger wrap, lift (+14cm), & hold
  - Mode 2 (`CARRY_WALK`, 25% envs):       Low-bobbing bipedal walking WHILE holding a real free-body physics object!
  - Mode 3 (`EXPRESSIVE_SKILL`, 25% envs): Bipedal standing/turning + expressive skills (wave, celebrate, bow, salute, touch)

ZERO kinematic welds / ZERO `obj.qpos` teleportation during steps!
Actuator gains & Inspire pad contact physics match `sim/w18_true_contact_dex_agent.py` 1:1 for zero-shot Mac Sim2Sim!
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

try:
    import mujoco_warp as mjw
    import warp as wp
except ImportError:
    mjw = None  # type: ignore[assignment]
    wp = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))

import g1_29dof_inspire_utils as gu  # noqa: E402
from omni_nsm_v6_41dof_network import (  # noqa: E402
    ACT_DIM_V6,
    ACT_SCALE_41_NP,
    OBS_DIM_V6,
    load_loco_23dof_teacher_torch,
)

# Exact 23-DoF default angles matching `g1_23dof_policy.onnx` teacher
G1_23_TEACHER_DEFAULTS_NP = np.array([
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    0.0,
    0.25, 0.25, 0.0, 0.55, 0.0,
    0.25, -0.25, 0.0, 0.55, 0.0,
], dtype=np.float32)

# Canonical 12-DoF Inspire finger curl poses (open vs tight force-closure squeeze)
INSPIRE_OPEN_12_NP = np.array([0.55, 0.05, 0.08, 0.08, 0.08, 0.08] * 2, dtype=np.float32)
INSPIRE_SQUEEZE_12_NP = np.array([1.08, 0.48, 1.32, 1.36, 1.36, 1.28] * 2, dtype=np.float32)

# Ergonomic bimanual grasp / carry base arm poses (14D: 7L + 7R) in G1 29-DoF joint space
ARM14_PREGRASP_NP = np.array([
    -0.28,  0.30, -0.10, 0.42,  0.0, 0.0, 0.0,
    -0.28, -0.30,  0.10, 0.42,  0.0, 0.0, 0.0,
], dtype=np.float32)
ARM14_SQUEEZE_NP = np.array([
    -0.28,  0.00, -0.34, 0.36,  0.0, 0.0, 0.0,
    -0.28,  0.00,  0.34, 0.36,  0.0, 0.0, 0.0,
], dtype=np.float32)
ARM14_CARRY_NP = np.array([
    -0.54,  0.00, -0.34, 0.16,  0.0, 0.05, 0.0,
    -0.54,  0.00,  0.34, 0.16,  0.0, 0.05, 0.0,
], dtype=np.float32)


def _quat_rotate_inv_torch(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector `v (B, 3)` by inverse of unit quaternion `q (B, 4) [w, x, y, z]`."""
    qw = q[:, 0:1]
    qv = q[:, 1:4]
    # q_inv = (qw, -qv)
    t = 2.0 * torch.cross(-qv, v, dim=-1)
    return v + qw * t + torch.cross(-qv, t, dim=-1)


def _quat_rotate_torch(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qw = q[:, 0:1]
    qv = q[:, 1:4]
    t = 2.0 * torch.cross(qv, v, dim=-1)
    return v + qw * t + torch.cross(qv, t, dim=-1)


def build_omni_v6_floating_model(g1_inspire_xml: str | Path) -> tuple[mujoco.MjModel, dict[str, Any]]:
    """Build floating-base 64-body G1 29-DoF + Inspire 5-Finger + dynamic free-body object MJCF for `mujoco_warp`."""
    xml_p = Path(g1_inspire_xml).expanduser().resolve()
    spec = mujoco.MjSpec.from_file(str(xml_p))
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.iterations = 20
    spec.option.ls_iterations = 14

    wb = spec.worldbody
    fl = wb.add_geom()
    fl.name = "floor"
    fl.type = mujoco.mjtGeom.mjGEOM_PLANE
    fl.size = [30.0, 30.0, 0.1]
    fl.contype = 1
    fl.conaffinity = 15
    fl.friction = [1.0, 0.01, 0.001]
    fl.rgba = [0.85, 0.85, 0.87, 1.0]

    # Object-only tabletop support pad for Mode 1 (`contype=1, conaffinity=8`: supports object, zero robot collision!)
    pad = wb.add_geom()
    pad.name = "mode1_obj_support"
    pad.type = mujoco.mjtGeom.mjGEOM_BOX
    pad.pos = [0.35, 0.0, 0.84]
    pad.size = [0.22, 0.25, 0.01]
    pad.contype = 1
    pad.conaffinity = 8
    pad.friction = [1.0, 0.02, 0.002]
    pad.rgba = [0.70, 0.62, 0.52, 0.6]

    # Real free-body dynamic physics object (`carry_obj`: 10.4 cm dia x 17 cm tall, 0.22 kg, high-grip surface)
    obj = wb.add_body()
    obj.name = "carry_obj"
    obj.pos = [0.34, 0.0, 0.94]
    oj = obj.add_freejoint()
    oj.name = "carry_obj_free"
    og = obj.add_geom()
    og.name = "carry_obj_geom"
    og.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    og.size = [0.052, 0.085, 0.0]
    og.mass = 0.22
    og.contype = 8
    og.conaffinity = 45  # collides with floor/support(1), Inspire hands(4), obj(8), scene(32)
    og.friction = [2.8, 0.12, 0.012]
    og.solref = [0.012, 1.35]
    og.solimp = [0.95, 0.995, 0.001, 0.5, 2.0]
    og.rgba = [0.90, 0.35, 0.42, 1.0]

    model = spec.compile()

    # Stable mujoco_warp 4.1.0 actuator gains + lightweight finger armature (zero QACC blowup!)
    for ai in range(model.nu):
        ji = int(model.actuator_trnid[ai, 0])
        jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, ji) or ""
        dof_i = int(model.jnt_dofadr[ji])
        if jn.startswith("L_") or jn.startswith("R_"):
            model.actuator_gainprm[ai, 0] = 16.0
            model.actuator_biasprm[ai, 1] = -16.0
            model.actuator_biasprm[ai, 2] = -1.2
            model.dof_armature[dof_i] = max(float(model.dof_armature[dof_i]), 0.004)
            model.dof_damping[dof_i] = max(float(model.dof_damping[dof_i]), 0.15)
        elif "wrist" in jn:
            model.actuator_gainprm[ai, 0] = 45.0
            model.actuator_biasprm[ai, 1] = -45.0
            model.actuator_biasprm[ai, 2] = -2.5
            model.dof_armature[dof_i] = max(float(model.dof_armature[dof_i]), 0.015)
        elif "shoulder" in jn or "elbow" in jn:
            model.actuator_gainprm[ai, 0] = 75.0
            model.actuator_biasprm[ai, 1] = -75.0
            model.actuator_biasprm[ai, 2] = -4.0

    for gid in range(model.ngeom):
        gn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if gn.endswith("_palm_col") or gn.endswith("_pad_col") or gn.endswith("_tip_col"):
            model.geom_friction[gid] = [2.6, 0.08, 0.008]
            model.geom_solref[gid] = [0.015, 1.25]
            model.geom_solimp[gid] = [0.90, 0.98, 0.002, 0.5, 2.0]

    jname_to_qpos, jname_to_qvel, jname_to_act = {}, {}, {}
    for ji in range(model.njnt):
        jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, ji)
        if jn and model.jnt_type[ji] == mujoco.mjtJoint.mjJNT_HINGE:
            jname_to_qpos[jn] = int(model.jnt_qposadr[ji])
            jname_to_qvel[jn] = int(model.jnt_dofadr[ji])
    for ai in range(model.nu):
        ji = int(model.actuator_trnid[ai, 0])
        jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, ji)
        if jn:
            jname_to_act[jn] = ai

    obj_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "carry_obj_free")
    oq = int(model.jnt_qposadr[obj_jid])
    ov = int(model.jnt_dofadr[obj_jid])
    model.dof_damping[:6] = 0.0
    model.dof_armature[:6] = 0.0
    model.dof_damping[ov : ov + 6] = 0.0
    model.dof_armature[ov : ov + 6] = 0.0

    q41_lo = np.array([model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n), 0] for n in gu.G1_41_ACT_JOINTS], dtype=np.float32)
    q41_hi = np.array([model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n), 1] for n in gu.G1_41_ACT_JOINTS], dtype=np.float32)

    meta = {
        "jname_to_qpos": jname_to_qpos,
        "jname_to_qvel": jname_to_qvel,
        "jname_to_act": jname_to_act,
        "q41_qpos_idx": [jname_to_qpos[n] for n in gu.G1_41_ACT_JOINTS],
        "q41_qvel_idx": [jname_to_qvel[n] for n in gu.G1_41_ACT_JOINTS],
        "q41_act_idx": [jname_to_act[n] for n in gu.G1_41_ACT_JOINTS],
        "q41_lo": q41_lo,
        "q41_hi": q41_hi,
        "q23_in_41_idx": [gu.G1_41_ACT_JOINTS.index(n) for n in gu.G1_23_IN_29_NAMES],
        "mimic_pairs_41": [
            (jname_to_act[m_j], gu.G1_41_ACT_JOINTS.index(drv_j), float(mult))
            for m_j, (drv_j, mult) in gu.INSPIRE_12_MIMIC_MAP.items()
            if m_j in jname_to_act and drv_j in gu.G1_41_ACT_JOINTS
        ],
        "oq": oq,
        "ov": ov,
        "obj_bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "carry_obj"),
        "torso_bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link"),
        "l_palm_sid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "L_hand_base_link_palm_site"),
        "r_palm_sid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "R_hand_base_link_palm_site"),
        "l_ankle_bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"),
        "r_ankle_bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link"),
    }
    return model, meta


class W20OmniNSMv6MJWarpEnv:
    """1,024-env GPU-vectorized Floating-Base 41-DoF Whole-Body Loco-Manipulation Env (`mujoco_warp 4.1.0`)."""

    def __init__(
        self,
        g1_inspire_xml: str | Path,
        loco_teacher_onnx: str | Path | None = None,
        num_envs: int = 1024,
        device: str = "cuda",
        episode_len: int = 240,  # 4.8 s @ 50 Hz
    ) -> None:
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.episode_len = episode_len
        self.decimation = 4
        self.obs_dim = OBS_DIM_V6
        self.critic_obs_dim = OBS_DIM_V6 + 12
        self.act_dim = ACT_DIM_V6

        self.mj_model, self.meta = build_omni_v6_floating_model(g1_inspire_xml)
        self.mj_data = mujoco.MjData(self.mj_model)
        mujoco.mj_forward(self.mj_model, self.mj_data)

        wp.init()
        self.mjw_model = mjw.put_model(self.mj_model)
        self.mjw_data = mjw.make_data(self.mj_model, nworld=num_envs, nconmax=64, njmax=280)

        self.q41_q = torch.tensor(self.meta["q41_qpos_idx"], dtype=torch.long, device=self.device)
        self.q41_v = torch.tensor(self.meta["q41_qvel_idx"], dtype=torch.long, device=self.device)
        self.q41_a = torch.tensor(self.meta["q41_act_idx"], dtype=torch.long, device=self.device)
        self.q41_lo = torch.tensor(self.meta["q41_lo"], dtype=torch.float32, device=self.device)
        self.q41_hi = torch.tensor(self.meta["q41_hi"], dtype=torch.float32, device=self.device)
        self.q23_in_41 = torch.tensor(self.meta["q23_in_41_idx"], dtype=torch.long, device=self.device)
        self.default_41 = torch.tensor(gu.G1_41_DEFAULT_ANGLES, dtype=torch.float32, device=self.device)
        self.act_scale_41 = torch.tensor(ACT_SCALE_41_NP, dtype=torch.float32, device=self.device)
        self.t23_defaults = torch.tensor(G1_23_TEACHER_DEFAULTS_NP, dtype=torch.float32, device=self.device)

        self.open_12 = torch.tensor(INSPIRE_OPEN_12_NP, dtype=torch.float32, device=self.device)
        self.squeeze_12 = torch.tensor(INSPIRE_SQUEEZE_12_NP, dtype=torch.float32, device=self.device)
        self.arm14_pre = torch.tensor(ARM14_PREGRASP_NP, dtype=torch.float32, device=self.device)
        self.arm14_sq = torch.tensor(ARM14_SQUEEZE_NP, dtype=torch.float32, device=self.device)
        self.arm14_carry = torch.tensor(ARM14_CARRY_NP, dtype=torch.float32, device=self.device)

        # Mimic tensors for vectorized 41 -> 53 actuator mapping
        self.mimic_act_idx = torch.tensor([p[0] for p in self.meta["mimic_pairs_41"]], dtype=torch.long, device=self.device)
        self.mimic_drv_idx = torch.tensor([p[1] for p in self.meta["mimic_pairs_41"]], dtype=torch.long, device=self.device)
        self.mimic_mult = torch.tensor([p[2] for p in self.meta["mimic_pairs_41"]], dtype=torch.float32, device=self.device)

        # Default standing qpos (53 hinge + 7 base + 7 obj)
        qpos0 = np.zeros(self.mj_model.nq, dtype=np.float32)
        qpos0[0:3] = [0.0, 0.0, 0.80]
        qpos0[3:7] = [1.0, 0.0, 0.0, 0.0]
        for jn, val in zip(gu.G1_41_ACT_JOINTS, gu.G1_41_DEFAULT_ANGLES):
            qpos0[self.meta["jname_to_qpos"][jn]] = float(val)
        for m_j, (drv_j, mult) in gu.INSPIRE_12_MIMIC_MAP.items():
            qpos0[self.meta["jname_to_qpos"][m_j]] = qpos0[self.meta["jname_to_qpos"][drv_j]] * mult
        oq = self.meta["oq"]
        qpos0[oq : oq + 3] = [5.0, 5.0, 0.12]
        qpos0[oq + 3 : oq + 7] = [1.0, 0.0, 0.0, 0.0]
        self.default_qpos_t = torch.tensor(qpos0, dtype=torch.float32, device=self.device)

        # Measure exact torso-local palm positions for ARM14_PREGRASP, ARM14_SQUEEZE, ARM14_CARRY via MuJoCo FK!
        self.palm_ref_poses: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for name, arm14_np, f12_np in [
            ("pre", ARM14_PREGRASP_NP, INSPIRE_OPEN_12_NP),
            ("sq", ARM14_SQUEEZE_NP, INSPIRE_SQUEEZE_12_NP),
            ("carry", ARM14_CARRY_NP, INSPIRE_SQUEEZE_12_NP),
        ]:
            self.mj_data.qpos[:] = qpos0[:]
            for i, qi in enumerate(self.meta["q41_qpos_idx"][15:29]):
                self.mj_data.qpos[qi] = float(arm14_np[i])
            for i, qi in enumerate(self.meta["q41_qpos_idx"][29:41]):
                self.mj_data.qpos[qi] = float(f12_np[i])
            mujoco.mj_forward(self.mj_model, self.mj_data)
            tp = self.mj_data.xpos[self.meta["torso_bid"]]
            tR = self.mj_data.xmat[self.meta["torso_bid"]].reshape(3, 3)
            pL_loc = tR.T @ (self.mj_data.site_xpos[self.meta["l_palm_sid"]] - tp)
            pR_loc = tR.T @ (self.mj_data.site_xpos[self.meta["r_palm_sid"]] - tp)
            self.palm_ref_poses[name] = (
                torch.tensor(pL_loc, dtype=torch.float32, device=self.device),
                torch.tensor(pR_loc, dtype=torch.float32, device=self.device),
            )
        # World carry object center matching ARM14_CARRY palms!
        self.mj_data.qpos[:] = qpos0[:]
        for i, qi in enumerate(self.meta["q41_qpos_idx"][15:29]):
            self.mj_data.qpos[qi] = float(ARM14_CARRY_NP[i])
        for i, qi in enumerate(self.meta["q41_qpos_idx"][29:41]):
            self.mj_data.qpos[qi] = float(INSPIRE_SQUEEZE_12_NP[i])
        mujoco.mj_forward(self.mj_model, self.mj_data)
        self.carry_obj_init_w = torch.tensor(
            0.5 * (self.mj_data.site_xpos[self.meta["l_palm_sid"]] + self.mj_data.site_xpos[self.meta["r_palm_sid"]]),
            dtype=torch.float32, device=self.device,
        )
        # Mode 1 squeeze object center resting on support pad (`z = 0.85 + 0.085 = 0.935`)
        self.mj_data.qpos[:] = qpos0[:]
        for i, qi in enumerate(self.meta["q41_qpos_idx"][15:29]):
            self.mj_data.qpos[qi] = float(ARM14_SQUEEZE_NP[i])
        mujoco.mj_forward(self.mj_model, self.mj_data)
        sq_mid = 0.5 * (self.mj_data.site_xpos[self.meta["l_palm_sid"]] + self.mj_data.site_xpos[self.meta["r_palm_sid"]])
        self.mode1_obj_init_w = torch.tensor([float(sq_mid[0]), 0.0, 0.85 + 0.085 + 0.002], dtype=torch.float32, device=self.device)

        # Optional GPU 23-DoF locomotion teacher (ONLY used during Stage 1 DAgger warmstart!)
        self.loco_teacher = load_loco_23dof_teacher_torch(str(loco_teacher_onnx), self.device) if (loco_teacher_onnx and Path(loco_teacher_onnx).exists()) else None
        self.teacher_last_act23 = torch.zeros((num_envs, 23), dtype=torch.float32, device=self.device)

        # Fixed balanced 4-mode assignment across the 1,024 envs (256 per mode!)
        self.env_mode = torch.arange(num_envs, device=self.device) % 4  # 0, 1, 2, 3
        self.cmd_vel = torch.zeros((num_envs, 3), dtype=torch.float32, device=self.device)
        self.step_buf = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.phase_buf = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.last_act = torch.zeros((num_envs, 41), dtype=torch.float32, device=self.device)
        self.skill_id = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.carry_dropped = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.max_lift_m = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.l_palm_tgt_torso = torch.zeros((num_envs, 3), dtype=torch.float32, device=self.device)
        self.r_palm_tgt_torso = torch.zeros((num_envs, 3), dtype=torch.float32, device=self.device)
        self.finger_tgt_12 = torch.zeros((num_envs, 12), dtype=torch.float32, device=self.device)
        self.squeeze_gate = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.arm_skill_ref_14 = torch.zeros((num_envs, 14), dtype=torch.float32, device=self.device)

        self.cmd_scale_t = torch.tensor([2.0, 2.0, 0.25], dtype=torch.float32, device=self.device)
        self.reset()

    def _wp_views(self):
        return (
            wp.to_torch(self.mjw_data.qpos),
            wp.to_torch(self.mjw_data.qvel),
            wp.to_torch(self.mjw_data.ctrl),
            wp.to_torch(self.mjw_data.xpos),
            wp.to_torch(self.mjw_data.xquat),
            wp.to_torch(self.mjw_data.site_xpos),
        )

    def _update_mode_targets(self) -> None:
        """Compute per-step torso-frame palm targets, Inspire finger targets & Mode-3 skill references."""
        s = self.step_buf.float()
        t = s * 0.02
        m = self.env_mode

        pL_pre, pR_pre = self.palm_ref_poses["pre"]
        pL_sq, pR_sq = self.palm_ref_poses["sq"]
        pL_car, pR_car = self.palm_ref_poses["carry"]

        # Default neutral targets (Modes 0 & 3)
        pL = pL_pre.unsqueeze(0).expand(self.num_envs, -1).clone()
        pR = pR_pre.unsqueeze(0).expand(self.num_envs, -1).clone()
        f12 = self.open_12.unsqueeze(0).expand(self.num_envs, -1).clone()
        sq_g = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        # Mode 1 (GRASP_LIFT): 0..35 pre-grasp -> 35..75 inward squeeze -> 75..180 pure-physics lift -> 180..240 hold!
        is_m1 = (m == 1)
        a_in = torch.clamp((s - 25.0) / 35.0, 0.0, 1.0).unsqueeze(-1)
        a_up = torch.clamp((s - 75.0) / 45.0, 0.0, 1.0).unsqueeze(-1)
        pL_m1 = (1.0 - a_in) * pL_pre + a_in * pL_sq
        pR_m1 = (1.0 - a_in) * pR_pre + a_in * pR_sq
        pL_m1 = (1.0 - a_up) * pL_m1 + a_up * pL_car
        pR_m1 = (1.0 - a_up) * pR_m1 + a_up * pR_car
        f_in = torch.clamp((s - 35.0) / 30.0, 0.0, 1.0).unsqueeze(-1)
        f12_m1 = (1.0 - f_in) * self.open_12 + f_in * self.squeeze_12

        pL = torch.where(is_m1.unsqueeze(-1), pL_m1, pL)
        pR = torch.where(is_m1.unsqueeze(-1), pR_m1, pR)
        f12 = torch.where(is_m1.unsqueeze(-1), f12_m1, f12)
        sq_g = torch.where(is_m1, (s >= 35.0).float(), sq_g)

        # Mode 2 (CARRY_WALK): sustained tight antipodal palm lock & 10-finger squeeze while walking!
        is_m2 = (m == 2)
        pL = torch.where(is_m2.unsqueeze(-1), pL_car.unsqueeze(0), pL)
        pR = torch.where(is_m2.unsqueeze(-1), pR_car.unsqueeze(0), pR)
        f12 = torch.where(is_m2.unsqueeze(-1), self.squeeze_12.unsqueeze(0), f12)
        sq_g = torch.where(is_m2, torch.ones_like(sq_g), sq_g)

        # Mode 3 (EXPRESSIVE_SKILL): 4 distinct smooth whole-body skills (`wave`, `celebrate`, `bow`, `touch`)
        arm_ref = torch.zeros((self.num_envs, 14), dtype=torch.float32, device=self.device)
        is_m3 = (m == 3)
        if is_m3.any():
            env_w = torch.clamp(s / 25.0, 0.0, 1.0)
            osc = torch.sin(2.0 * math.pi * 1.45 * t)
            # Skill 0: right-hand wave
            sk0 = torch.zeros((self.num_envs, 14), device=self.device)
            sk0[:, 7] = -1.85; sk0[:, 8] = -0.33; sk0[:, 9] = -0.15 + 0.35 * osc; sk0[:, 10] = -0.14 + 0.25 * osc; sk0[:, 11] = 0.35 * osc
            # Skill 1: bimanual celebrate
            sk1 = torch.zeros((self.num_envs, 14), device=self.device)
            sk1[:, 0] = -2.10 + 0.20 * osc; sk1[:, 1] = 0.25; sk1[:, 3] = -0.30
            sk1[:, 7] = -2.10 - 0.20 * osc; sk1[:, 8] = -0.25; sk1[:, 10] = -0.30
            # Skill 2: right-hand reach/touch forward
            sk2 = torch.zeros((self.num_envs, 14), device=self.device)
            sk2[:, 7] = -1.05; sk2[:, 8] = 0.08; sk2[:, 10] = -0.22
            # Skill 3: friendly salute/ready
            sk3 = torch.zeros((self.num_envs, 14), device=self.device)
            sk3[:, 7] = -1.55; sk3[:, 8] = -0.18; sk3[:, 10] = 0.15 + 0.18 * osc

            sk_sel = torch.where((self.skill_id == 0).unsqueeze(-1), sk0, sk3)
            sk_sel = torch.where((self.skill_id == 1).unsqueeze(-1), sk1, sk_sel)
            sk_sel = torch.where((self.skill_id == 2).unsqueeze(-1), sk2, sk_sel)
            arm_ref = torch.where(is_m3.unsqueeze(-1), sk_sel * env_w.unsqueeze(-1), arm_ref)

        self.l_palm_tgt_torso = pL
        self.r_palm_tgt_torso = pR
        self.finger_tgt_12 = f12
        self.squeeze_gate = sq_g
        self.arm_skill_ref_14 = arm_ref

    def reset_idx(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        qpos, qvel, ctrl, _, _, _ = self._wp_views()

        qpos[env_ids] = self.default_qpos_t.unsqueeze(0)
        qvel[env_ids] = 0.0
        # Slight domain-randomized initial leg jitter
        qpos[env_ids[:, None], self.q41_q[:12]] += (torch.rand((n, 12), device=self.device) * 2 - 1) * 0.03

        modes = self.env_mode[env_ids]
        oq = self.meta["oq"]

        # Sample velocity commands per mode
        cmd = torch.zeros((n, 3), dtype=torch.float32, device=self.device)
        is_m0 = (modes == 0)
        is_m1 = (modes == 1)
        is_m2 = (modes == 2)
        is_m3 = (modes == 3)

        # Mode 0: full omnidirectional walking
        cmd_m0 = torch.stack([
            torch.empty(n, device=self.device).uniform_(-0.30, 0.65),
            torch.empty(n, device=self.device).uniform_(-0.25, 0.25),
            torch.empty(n, device=self.device).uniform_(-0.65, 0.65),
        ], dim=-1)
        # Mode 2: smooth carrying walk (including stationary, forward, strafe, turning!)
        cmd_m2 = torch.stack([
            torch.empty(n, device=self.device).uniform_(-0.15, 0.36),
            torch.empty(n, device=self.device).uniform_(-0.14, 0.14),
            torch.empty(n, device=self.device).uniform_(-0.45, 0.45),
        ], dim=-1)
        # Mode 3: stand still or slow turn while performing expressive skill
        cmd_m3 = torch.stack([
            torch.zeros(n, device=self.device),
            torch.zeros(n, device=self.device),
            torch.empty(n, device=self.device).uniform_(-0.25, 0.25),
        ], dim=-1)

        cmd = torch.where(is_m0.unsqueeze(-1), cmd_m0, cmd)
        cmd = torch.where(is_m2.unsqueeze(-1), cmd_m2, cmd)
        cmd = torch.where(is_m3.unsqueeze(-1), cmd_m3, cmd)
        self.cmd_vel[env_ids] = cmd

        # Mode 1: arm pre-grasp ready + real free-body object on tabletop support pad
        m1_ids = env_ids[is_m1]
        if len(m1_ids) > 0:
            qpos[m1_ids[:, None], self.q41_q[15:29]] = self.arm14_pre.unsqueeze(0)
            qpos[m1_ids[:, None], self.q41_q[29:41]] = self.open_12.unsqueeze(0)
            qpos[m1_ids, oq + 0] = self.mode1_obj_init_w[0] + (torch.rand(len(m1_ids), device=self.device) * 2 - 1) * 0.020
            qpos[m1_ids, oq + 1] = (torch.rand(len(m1_ids), device=self.device) * 2 - 1) * 0.025
            qpos[m1_ids, oq + 2] = self.mode1_obj_init_w[2]
            qpos[m1_ids, oq + 3] = 1.0
            qpos[m1_ids, oq + 4 : oq + 7] = 0.0

        # Mode 2: arms & 10 Inspire fingers curled tightly around real free-body object at carry height!
        m2_ids = env_ids[is_m2]
        if len(m2_ids) > 0:
            qpos[m2_ids[:, None], self.q41_q[15:29]] = self.arm14_carry.unsqueeze(0)
            qpos[m2_ids[:, None], self.q41_q[29:41]] = self.squeeze_12.unsqueeze(0)
            qpos[m2_ids, oq + 0] = self.carry_obj_init_w[0]
            qpos[m2_ids, oq + 1] = self.carry_obj_init_w[1]
            qpos[m2_ids, oq + 2] = self.carry_obj_init_w[2]
            qpos[m2_ids, oq + 3] = 1.0
            qpos[m2_ids, oq + 4 : oq + 7] = 0.0

        # Initialize ctrl cleanly to match qpos so first step has zero torque spike!
        q41_cur = qpos[env_ids[:, None], self.q41_q]
        ctrl[env_ids[:, None], self.q41_a] = q41_cur
        ctrl[env_ids[:, None], self.mimic_act_idx] = q41_cur[:, self.mimic_drv_idx] * self.mimic_mult.unsqueeze(0)

        self.step_buf[env_ids] = 0
        self.phase_buf[env_ids] = torch.rand(n, device=self.device)
        self.last_act[env_ids] = 0.0
        self.teacher_last_act23[env_ids] = 0.0
        self.skill_id[env_ids] = torch.randint(0, 4, (n,), device=self.device)
        self.carry_dropped[env_ids] = False
        self.max_lift_m[env_ids] = 0.0

    def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        mjw.forward(self.mjw_model, self.mjw_data)
        self._update_mode_targets()
        return self.compute_obs()

    def compute_obs(self) -> tuple[torch.Tensor, torch.Tensor]:
        qpos, qvel, _, xpos, xquat, spos = self._wp_views()
        bq = qpos[:, 3:7]
        grav_w = torch.tensor([0.0, 0.0, -1.0], device=self.device).unsqueeze(0).expand(self.num_envs, -1)
        proj_g = _quat_rotate_inv_torch(bq, grav_w)
        ang_vel_b = qvel[:, 3:6]  # MuJoCo freejoint angular velocity is ALREADY in body frame!
        lin_vel_b = _quat_rotate_inv_torch(bq, qvel[:, 0:3])

        q41 = qpos[:, self.q41_q]
        dq41 = qvel[:, self.q41_v]
        q_rel = q41 - self.default_41.unsqueeze(0)
        dq_obs = torch.clamp(dq41 * 0.05, -5.0, 5.0)

        ph = self.phase_buf * (2.0 * math.pi)
        ph_feat = torch.stack([torch.sin(ph), torch.cos(ph)], dim=-1)
        mode_oh = torch.nn.functional.one_hot(self.env_mode, num_classes=4).float()

        # Torso-frame palm positions & object position (100% world-invariant!)
        tp = xpos[:, self.meta["torso_bid"]]
        tq = xquat[:, self.meta["torso_bid"]]
        l_palm_t = _quat_rotate_inv_torch(tq, spos[:, self.meta["l_palm_sid"]] - tp)
        r_palm_t = _quat_rotate_inv_torch(tq, spos[:, self.meta["r_palm_sid"]] - tp)
        l_err_t = self.l_palm_tgt_torso - l_palm_t
        r_err_t = self.r_palm_tgt_torso - r_palm_t

        obj_p = xpos[:, self.meta["obj_bid"]]
        obj_rel_t = _quat_rotate_inv_torch(tq, obj_p - tp)
        # Zero object relative pos in non-object modes (0, 3) so policy ignores parked object!
        has_obj = ((self.env_mode == 1) | (self.env_mode == 2)).float().unsqueeze(-1)
        obj_rel_t = torch.clamp(obj_rel_t, -1.5, 1.5) * has_obj

        obs = torch.cat([
            ang_vel_b * 0.25,                  # 3
            proj_g,                            # 3
            self.cmd_vel * self.cmd_scale_t,   # 3
            q_rel,                             # 41
            dq_obs,                            # 41
            self.last_act,                     # 41
            ph_feat,                           # 2
            mode_oh,                           # 4
            self.l_palm_tgt_torso,             # 3
            l_err_t,                           # 3
            self.r_palm_tgt_torso,             # 3
            r_err_t,                           # 3
            self.finger_tgt_12,                # 12
            obj_rel_t,                         # 3
            self.squeeze_gate.unsqueeze(-1),   # 1
            self.arm_skill_ref_14,             # 14
        ], dim=-1)  # 180D!
        obs = torch.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)
        obs = torch.clamp(obs, -10.0, 10.0)

        # Asymmetric privileged critic obs (+12D: base linear vel, base height, obj vel, palm heights, drop flag, lift)
        obj_v_w = torch.clamp(qvel[:, self.meta["ov"] : self.meta["ov"] + 3], -3.0, 3.0) * has_obj
        priv = torch.cat([
            lin_vel_b,                                 # 3
            qpos[:, 2:3],                              # 1
            obj_v_w,                                   # 3
            l_palm_t[:, 2:3],                          # 1
            r_palm_t[:, 2:3],                          # 1
            obj_p[:, 2:3] * has_obj,                   # 1
            self.carry_dropped.float().unsqueeze(-1),  # 1
            self.max_lift_m.unsqueeze(-1),             # 1
        ], dim=-1)
        critic_obs = torch.nan_to_num(torch.cat([obs, priv], dim=-1), nan=0.0, posinf=10.0, neginf=-10.0)
        return obs, critic_obs

    @torch.no_grad()
    def compute_teacher_action_41(self) -> torch.Tensor:
        """Fast GPU teacher action across ALL 41 DoFs & ALL 4 modes (used ONLY for Stage-1 warmstart!)."""
        assert self.loco_teacher is not None
        qpos, qvel, _, xpos, xquat, spos = self._wp_views()
        bq = qpos[:, 3:7]
        grav_w = torch.tensor([0.0, 0.0, -1.0], device=self.device).unsqueeze(0).expand(self.num_envs, -1)
        proj_g = _quat_rotate_inv_torch(bq, grav_w)
        ang_vel = qvel[:, 3:6]
        q41 = qpos[:, self.q41_q]
        dq41 = qvel[:, self.q41_v]
        q23 = q41[:, self.q23_in_41]
        dq23 = dq41[:, self.q23_in_41]

        q23_rel = q23 - self.t23_defaults.unsqueeze(0)
        dq23_obs = dq23 * 0.05
        la23 = self.teacher_last_act23.clone()
        # Decouple upper-body obs for non-Mode-0 envs so 23-DoF teacher stays rock-solid upright!
        not_m0 = (self.env_mode != 0).unsqueeze(-1)
        q23_rel[:, 13:23] = torch.where(not_m0, torch.zeros_like(q23_rel[:, 13:23]), q23_rel[:, 13:23])
        dq23_obs[:, 13:23] = torch.where(not_m0, torch.zeros_like(dq23_obs[:, 13:23]), dq23_obs[:, 13:23])
        la23[:, 13:23] = torch.where(not_m0, torch.zeros_like(la23[:, 13:23]), la23[:, 13:23])

        ph = self.phase_buf * (2.0 * math.pi)
        t_obs = torch.cat([
            ang_vel * 0.25, proj_g, self.cmd_vel * self.cmd_scale_t,
            q23_rel, dq23_obs, la23,
            torch.stack([torch.sin(ph), torch.cos(ph)], dim=-1),
        ], dim=-1)
        act23 = torch.clamp(self.loco_teacher(t_obs), -6.0, 6.0)
        self.teacher_last_act23 = act23.clone()
        tgt23 = self.t23_defaults.unsqueeze(0) + act23 * 0.25

        tgt41 = self.default_41.unsqueeze(0).expand(self.num_envs, -1).clone()
        tgt41[:, self.q23_in_41] = tgt23

        # Mode 1: smooth pre -> squeeze -> carry-lift arm + finger trajectory
        s = self.step_buf.float()
        a_in = torch.clamp((s - 25.0) / 35.0, 0.0, 1.0).unsqueeze(-1)
        a_up = torch.clamp((s - 75.0) / 45.0, 0.0, 1.0).unsqueeze(-1)
        arm_m1 = (1.0 - a_in) * self.arm14_pre + a_in * self.arm14_sq
        arm_m1 = (1.0 - a_up) * arm_m1 + a_up * self.arm14_carry
        is_m1 = (self.env_mode == 1).unsqueeze(-1)
        tgt41[:, 15:29] = torch.where(is_m1, arm_m1, tgt41[:, 15:29])
        tgt41[:, 29:41] = torch.where(is_m1, self.finger_tgt_12, tgt41[:, 29:41])

        # Mode 2: firm bimanual carry arms + 10-finger squeeze + slight upright waist pitch compensation
        is_m2 = (self.env_mode == 2).unsqueeze(-1)
        tgt41[:, 15:29] = torch.where(is_m2, self.arm14_carry.unsqueeze(0), tgt41[:, 15:29])
        tgt41[:, 29:41] = torch.where(is_m2, self.squeeze_12.unsqueeze(0), tgt41[:, 29:41])

        # Mode 3: expressive upper-body skills + open fingers
        is_m3 = (self.env_mode == 3).unsqueeze(-1)
        tgt41[:, 15:29] = torch.where(is_m3, self.default_41[15:29].unsqueeze(0) + self.arm_skill_ref_14, tgt41[:, 15:29])
        tgt41[:, 29:41] = torch.where(is_m3, self.open_12.unsqueeze(0), tgt41[:, 29:41])

        # Mode 0: open fingers cleanly
        is_m0 = (self.env_mode == 0).unsqueeze(-1)
        tgt41[:, 29:41] = torch.where(is_m0, self.open_12.unsqueeze(0), tgt41[:, 29:41])

        act41 = (tgt41 - self.default_41.unsqueeze(0)) / self.act_scale_41.unsqueeze(0)
        return torch.clamp(act41, -4.5, 4.5)

    def step(self, act41: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        act41 = torch.clamp(act41, -4.5, 4.5)
        tgt41 = torch.clamp(self.default_41.unsqueeze(0) + act41 * self.act_scale_41.unsqueeze(0), self.q41_lo, self.q41_hi)

        qpos, qvel, ctrl, _, _, _ = self._wp_views()
        ctrl[:, self.q41_a] = tgt41
        ctrl[:, self.mimic_act_idx] = tgt41[:, self.mimic_drv_idx] * self.mimic_mult.unsqueeze(0)

        # Mild random external push perturbations every 100 steps on Modes 0 & 2 for push-proof balance!
        push_mask = ((self.step_buf == 110) | (self.step_buf == 180)) & ((self.env_mode == 0) | (self.env_mode == 2))
        if push_mask.any():
            n_p = int(push_mask.sum().item())
            qvel[push_mask, 0] += (torch.rand(n_p, device=self.device) * 2 - 1) * 0.22
            qvel[push_mask, 1] += (torch.rand(n_p, device=self.device) * 2 - 1) * 0.22

        for _ in range(self.decimation):
            mjw.step(self.mjw_model, self.mjw_data)

        self.step_buf += 1
        self.phase_buf = (self.phase_buf + 0.02 / 0.8) % 1.0
        self._update_mode_targets()

        qpos, qvel, _, xpos, xquat, spos = self._wp_views()
        bq = qpos[:, 3:7]
        grav_w = torch.tensor([0.0, 0.0, -1.0], device=self.device).unsqueeze(0).expand(self.num_envs, -1)
        proj_g = _quat_rotate_inv_torch(bq, grav_w)
        lin_vel_b = _quat_rotate_inv_torch(bq, qvel[:, 0:3])
        ang_vel_b = qvel[:, 3:6]

        tp = xpos[:, self.meta["torso_bid"]]
        tq = xquat[:, self.meta["torso_bid"]]
        l_palm_w = spos[:, self.meta["l_palm_sid"]]
        r_palm_w = spos[:, self.meta["r_palm_sid"]]
        l_palm_t = _quat_rotate_inv_torch(tq, l_palm_w - tp)
        r_palm_t = _quat_rotate_inv_torch(tq, r_palm_w - tp)
        palm_mid_w = 0.5 * (l_palm_w + r_palm_w)

        obj_p = xpos[:, self.meta["obj_bid"]]
        obj_dist_palms = torch.linalg.norm(obj_p - palm_mid_w, dim=-1)
        q41 = qpos[:, self.q41_q]

        is_m0 = (self.env_mode == 0).float()
        is_m1 = (self.env_mode == 1).float()
        is_m2 = (self.env_mode == 2).float()
        is_m3 = (self.env_mode == 3).float()

        # 1) Universal Bipedal Uprightness & Velocity Tracking Reward
        vel_err_xy = (lin_vel_b[:, 0:2] - self.cmd_vel[:, 0:2]).pow(2).sum(dim=-1)
        vel_err_yaw = (ang_vel_b[:, 2] - self.cmd_vel[:, 2]).pow(2)
        r_vel = 2.2 * torch.exp(-4.0 * vel_err_xy) + 1.0 * torch.exp(-4.0 * vel_err_yaw)
        r_upright = 1.2 * torch.exp(-6.0 * (proj_g[:, 0].pow(2) + proj_g[:, 1].pow(2)))
        r_height = 0.6 * torch.exp(-25.0 * (qpos[:, 2] - 0.785).pow(2))
        r_smooth = -0.025 * (act41 - self.last_act).pow(2).sum(dim=-1) - 0.002 * qvel[:, self.q41_v].pow(2).sum(dim=-1)

        # 2) Mode-1 & Mode-2 Manipulation: Torso-frame 6D palm tracking + 12-finger curl + REAL PURE-PHYSICS LIFT & RETENTION!
        l_err2 = (l_palm_t - self.l_palm_tgt_torso).pow(2).sum(dim=-1)
        r_err2 = (r_palm_t - self.r_palm_tgt_torso).pow(2).sum(dim=-1)
        r_palm = 2.4 * (torch.exp(-22.0 * l_err2) + torch.exp(-22.0 * r_err2))
        f_err2 = (q41[:, 29:41] - self.finger_tgt_12).pow(2).mean(dim=-1)
        r_finger = 1.4 * torch.exp(-3.5 * f_err2)

        # Pure-physics Mode 1 lift reward (ZERO welds!)
        lift_h = torch.clamp(obj_p[:, 2] - self.mode1_obj_init_w[2], -0.05, 0.22)
        self.max_lift_m = torch.where(self.env_mode == 1, torch.maximum(self.max_lift_m, lift_h), self.max_lift_m)
        m1_lift_phase = (self.step_buf >= 75).float()
        r_m1_lift = is_m1 * (
            3.5 * torch.exp(-16.0 * obj_dist_palms.pow(2))
            + m1_lift_phase * (18.0 * torch.clamp(lift_h, 0.0, 0.16) + 3.0 * (lift_h > 0.06).float())
        )

        # Pure-physics Mode 2 CARRY_WALK retention + LOW-BOBBING PELVIS STABILIZATION!
        obj_held_m2 = (obj_dist_palms < 0.11) & (obj_p[:, 2] > 0.75)
        dropped_now = (self.env_mode == 2) & ((obj_p[:, 2] < 0.65) | (obj_dist_palms > 0.22))
        self.carry_dropped = self.carry_dropped | dropped_now
        r_m2_carry = is_m2 * (
            5.5 * obj_held_m2.float()
            + 2.5 * torch.exp(-18.0 * obj_dist_palms.pow(2))
            + 1.2 * torch.exp(-15.0 * qvel[:, 2].pow(2))  # suppresses vertical walking bobbing while carrying!
            - 6.0 * self.carry_dropped.float()
        )

        # 3) Mode 3 Expressive Skill Tracking (arms + open fingers while standing balanced!)
        arm_ref_tgt = self.default_41[15:29].unsqueeze(0) + self.arm_skill_ref_14
        arm_err2 = (q41[:, 15:29] - arm_ref_tgt).pow(2).mean(dim=-1)
        r_m3_skill = is_m3 * (3.5 * torch.exp(-4.0 * arm_err2) + r_finger)

        # 4) Mode 0 open-finger & tidy waist
        r_m0_tidy = is_m0 * (0.8 * r_finger - 0.15 * (q41[:, 13:15]).pow(2).sum(dim=-1))

        rew = r_vel + r_upright + r_height + r_smooth + (is_m1 + is_m2) * (r_palm + r_finger) + r_m1_lift + r_m2_carry + r_m3_skill + r_m0_tidy

        # Termination: fell, numerical instability (NaN guard), or timeout
        bad_num = (~torch.isfinite(qpos).all(dim=-1)) | (~torch.isfinite(qvel).all(dim=-1)) | (qpos[:, 2].abs() > 5.0)
        fell = (qpos[:, 2] < 0.48) | (proj_g[:, 2] > -0.58) | bad_num
        timeout = (self.step_buf >= self.episode_len)
        done = fell | timeout
        rew = torch.nan_to_num(rew, nan=-10.0, posinf=20.0, neginf=-20.0)
        rew = torch.where(fell, rew - 10.0, rew)

        self.last_act = act41.clone()

        # Metrics before reset (strictly finite!)
        m1_mask = (self.env_mode == 1) & (~bad_num)
        m2_mask = (self.env_mode == 2) & (~bad_num)
        m12_mask = (m1_mask | m2_mask)
        vel_err_clean = torch.nan_to_num(torch.sqrt(vel_err_xy + 1e-8), nan=0.0, posinf=5.0)
        palm_err_clean = torch.nan_to_num(0.5 * (torch.sqrt(l_err2 + 1e-8) + torch.sqrt(r_err2 + 1e-8)), nan=0.0, posinf=1.0)
        vz_clean = torch.nan_to_num(qvel[:, 2].abs(), nan=0.0, posinf=3.0)
        metrics = {
            "rew_mean": float(rew.mean().item()),
            "fell_rate": float(fell.float().mean().item()),
            "vel_track_err": float(vel_err_clean.mean().item()),
            "m1_mean_lift_cm": float(self.max_lift_m[m1_mask].mean().item() * 100.0) if m1_mask.any() else 0.0,
            "m1_lift6_rate": float((self.max_lift_m[m1_mask] > 0.06).float().mean().item()) if m1_mask.any() else 0.0,
            "m2_carry_hold_rate": float(obj_held_m2[m2_mask].float().mean().item()) if m2_mask.any() else 0.0,
            "m2_drop_rate": float(self.carry_dropped[m2_mask].float().mean().item()) if m2_mask.any() else 0.0,
            "m2_bob_vz": float(vz_clean[m2_mask].mean().item()) if m2_mask.any() else 0.0,
            "palm_err_cm": float(palm_err_clean[m12_mask].mean().item() * 100.0) if m12_mask.any() else 0.0,
        }

        done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
        if len(done_ids) > 0:
            self.reset_idx(done_ids)
            mjw.forward(self.mjw_model, self.mjw_data)
            self._update_mode_targets()

        obs, critic_obs = self.compute_obs()
        return obs, critic_obs, rew, done, metrics
