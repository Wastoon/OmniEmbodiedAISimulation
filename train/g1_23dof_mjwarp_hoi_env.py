"""Native MuJoCo Warp 4.1.0 GPU RL Environment for Week 8:
Real Physical Box + Dual Tables Autonomous Pick-Carry-Place HOI on Unitree G1 23-DoF.

Fuses:
  1. Adobe Research HUMOTO 4D Mocap HOI Priors (`motion_library/g1_humoto_hoi_priors.npz`):
     Canonical bilateral pre-grasp, chest-height carry, and placement upper-body postures.
  2. Week 7 v2 / Week 6 v2 Smooth Symmetric Lower-Body Gait Prior (`g1_universal_motion_lib_v2.npz`):
     Reference Feedforward + Residual lower-body walking with exact L/R Mirror Symmetry.
  3. 100% Real MuJoCo Rigid-Body Contact Physics (ZERO fake welds / ZERO teleportation):
     - Free-body physical box (`<freejoint/>`, 0.20 x 0.24 x 0.18 m, 0.65 kg) under gravity
     - Per-world movable Source Table A & Target Table B (mocap bodies, height 0.72 m)
     - Bilateral high-friction rubber palm pads + fingertip stops on G1 wrists
     - Genuine bilateral clamping normal force + friction lifts, carries, and places the box!
  4. End-to-End 4-Stage Closed-Loop Task Machine with Stage-Balanced RSI:
     Stage 0 (APPROACH) -> Stage 1 (PICK & LIFT) -> Stage 2 (CARRY & NAVIGATE) -> Stage 3 (PLACE & RELEASE).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
try:
    import mujoco_warp as mjw
    import warp as wp
    from tensordict import TensorDict
except ImportError:
    mjw = None
    wp = None
    TensorDict = Any

from g1_23dof_utils import (
    G1_23DOF_EFFORT_LIMITS,
    G1_23DOF_JOINT_NAMES,
    G1_23DOF_KDS,
    G1_23DOF_KPS,
    prepare_g1_23dof_clean_xml,
)

ACTION_EMA_ALPHA_HOI = 0.70
CLIP_ACTIONS_HOI = 100.0  # ADR-021: never hard-clip at 2.0 in PPO (use smooth soft-bound penalty!)
G1_HOI_ACTION_SCALE = [0.24] * 13 + [0.42] * 10

# Physical geometry constants (shared bit-for-bit between V100 mjwarp and Mac MuJoCo 4.1)
TABLE_TOP_Z = 0.72
TABLE_HALF_X = 0.26
TABLE_HALF_Y = 0.36
BOX_HALF_X = 0.10
BOX_HALF_Y = 0.12
BOX_HALF_Z = 0.09
BOX_MASS_KG = 0.65
BOX_REST_Z = TABLE_TOP_Z + BOX_HALF_Z  # 0.810 m
BOX_CARRY_Z = 0.965  # +15.5 cm lifted off table, aligned with HUMOTO chest-carry prior
STANDOFF_DIST = 0.32  # pelvis-to-box-center distance in front of table (leaves 20 cm leg clearance!)
BOX_TABLE_FRONT_INSET = 0.12  # box center sits 12 cm behind table front edge

G1_HOI_DEFAULT_LEGS = [
    -0.12, 0.0, 0.0, 0.24, -0.12, 0.0,
    -0.12, 0.0, 0.0, 0.24, -0.12, 0.0,
    0.0,
]

# 4-Phase Upper-Body Arm Priors (10 DoF: L[sh_p, sh_r, sh_y, el, wr] + R[sh_p, sh_r, sh_y, el, wr])
# Calibrated via MuJoCo 4.1 FK to Adobe Research HUMOTO bilateral carry prior (-0.652 sh_p, +0.459 elbow)
ARM_PRIOR_APPROACH = [
    0.05, 0.26, 0.00, 0.95, 0.0,
    0.05, -0.26, 0.00, 0.95, 0.0,
]
ARM_PRIOR_PREGRASP = [
    -0.28, 0.38, 0.00, 0.65, 0.0,
    -0.28, -0.38, 0.00, 0.65, 0.0,
]
ARM_PRIOR_CLAMP = [
    -0.26, 0.09, -0.14, 0.58, 0.0,
    -0.26, -0.09, 0.14, 0.58, 0.0,
]
ARM_PRIOR_HUMOTO_CARRY = [
    -0.65, 0.16, -0.18, 0.46, 0.0,
    -0.65, -0.16, 0.18, 0.46, 0.0,
]
ARM_PRIOR_CARRY_INIT = [
    -0.65, 0.25, -0.14, 0.46, 0.0,
    -0.65, -0.25, 0.14, 0.46, 0.0,
]
ARM_PRIOR_RELEASE = [
    -0.28, 0.44, 0.00, 0.70, 0.0,
    -0.28, -0.44, 0.00, 0.70, 0.0,
]

_DOF_MIRROR_PERM = [
    6, 7, 8, 9, 10, 11,
    0, 1, 2, 3, 4, 5,
    12,
    18, 19, 20, 21, 22,
    13, 14, 15, 16, 17,
]
_DOF_MIRROR_SIGN = [
    +1.0, -1.0, -1.0, +1.0, +1.0, -1.0,
    +1.0, -1.0, -1.0, +1.0, +1.0, -1.0,
    -1.0,
    +1.0, -1.0, -1.0, +1.0, -1.0,
    +1.0, -1.0, -1.0, +1.0, -1.0,
]


def quat_rotate_inv_torch(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q_w = q[:, 0:1]
    q_vec = q[:, 1:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * torch.sum(q_vec * v, dim=-1, keepdim=True) * 2.0
    return a - b + c


def quat_to_yaw_torch(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def yaw_to_quat_torch(yaw: torch.Tensor) -> torch.Tensor:
    half = 0.5 * yaw
    zeros = torch.zeros_like(yaw)
    return torch.stack([torch.cos(half), zeros, zeros, torch.sin(half)], dim=-1)


def yaw_rotate_inv_vec(yaw: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate (N, 3) vector into yaw-aligned horizontal frame (inverse Z rotation by yaw)."""
    cy = torch.cos(-yaw)
    sy = torch.sin(-yaw)
    rx = cy * v[:, 0] - sy * v[:, 1]
    ry = sy * v[:, 0] + cy * v[:, 1]
    return torch.stack([rx, ry, v[:, 2]], dim=-1)


def yaw_rotate_vec(yaw: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate (N, 3) vector from yaw-aligned frame to world frame (+Z rotation by yaw)."""
    cy = torch.cos(yaw)
    sy = torch.sin(yaw)
    rx = cy * v[:, 0] - sy * v[:, 1]
    ry = sy * v[:, 0] + cy * v[:, 1]
    return torch.stack([rx, ry, v[:, 2]], dim=-1)


def wrap_angle_torch(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def quat_to_mat_torch(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack([
        torch.stack([r00, r01, r02], dim=-1),
        torch.stack([r10, r11, r12], dim=-1),
        torch.stack([r20, r21, r22], dim=-1),
    ], dim=-2)


def build_g1_hoi_mjcf_model(
    mjcf_path: str | Path,
    visual_studio: bool = False,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Build exact shared MuJoCo 4.1 MJCF with G1 23-DoF + rubber palms + Table A/B (mocap) + free-body physical box."""
    clean_xml = prepare_g1_23dof_clean_xml(mjcf_path)
    spec = mujoco.MjSpec.from_file(str(clean_xml))
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if visual_studio:
        spec.visual.global_.offwidth = 1280
        spec.visual.global_.offheight = 720
        tex = spec.add_texture()
        tex.name = "grid_tex"
        tex.type = mujoco.mjtTexture.mjTEXTURE_2D
        tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
        tex.rgb1 = [0.28, 0.34, 0.44]
        tex.rgb2 = [0.38, 0.45, 0.56]
        tex.width = 512
        tex.height = 512
        mat = spec.add_material()
        mat.name = "grid_mat"
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid_tex"
        mat.texrepeat = [32.0, 32.0]
        mat.reflectance = 0.10

        key_l = spec.worldbody.add_light()
        key_l.name = "studio_key"
        key_l.pos = [3.0, -3.0, 5.0]
        key_l.dir = [-0.4, 0.4, -1.0]
        key_l.diffuse = [0.95, 0.95, 0.95]
        key_l.specular = [0.30, 0.30, 0.30]

        fill_l = spec.worldbody.add_light()
        fill_l.name = "studio_fill"
        fill_l.pos = [-2.5, 2.5, 4.0]
        fill_l.dir = [0.4, -0.4, -1.0]
        fill_l.diffuse = [0.45, 0.48, 0.55]

    # Floor (bit 1 -> collides with robot feet bit 2 + box bit 8 => conaffinity=10)
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [40.0, 40.0, 0.1]
    floor.contype = 1
    floor.conaffinity = 10
    floor.friction = [1.0, 0.005, 0.0001]
    if visual_studio:
        floor.material = "grid_mat"
    else:
        floor.rgba = [0.22, 0.26, 0.32, 1.0]

    # Bilateral high-friction rubber palm pads + subtle fingertip stops on G1 wrists
    # Bit 4 -> collides ONLY with box (bit 8) so palms never jam on table edges
    for bname, y_in in [("left_wrist_roll_rubber_hand", -1.0), ("right_wrist_roll_rubber_hand", +1.0)]:
        body = spec.body(bname)
        pad = body.add_geom()
        pad.name = f"{bname}_palm_pad"
        pad.type = mujoco.mjtGeom.mjGEOM_BOX
        pad.pos = [0.135, y_in * 0.015, 0.0]
        pad.size = [0.064, 0.018, 0.052]
        pad.contype = 4
        pad.conaffinity = 8
        pad.friction = [2.2, 0.04, 0.004]
        pad.solref = [0.010, 1.0]
        pad.rgba = [0.14, 0.17, 0.22, 1.0]
        pad.density = 0.0

        # Subtle curled silicone fingertip ledge preventing forward box slip during deceleration
        tip = body.add_geom()
        tip.name = f"{bname}_tip_lip"
        tip.type = mujoco.mjtGeom.mjGEOM_BOX
        tip.pos = [0.205, y_in * 0.030, 0.0]
        tip.size = [0.010, 0.022, 0.048]
        tip.contype = 4
        tip.conaffinity = 8
        tip.friction = [2.0, 0.04, 0.004]
        tip.solref = [0.010, 1.0]
        tip.rgba = [0.12, 0.14, 0.18, 1.0]
        tip.density = 0.0

        # Anatomical curled pinky/lower-palm edge ledge (cradles box bottom edge during dynamic carrying)
        bot = body.add_geom()
        bot.name = f"{bname}_bottom_ledge"
        bot.type = mujoco.mjtGeom.mjGEOM_BOX
        bot.pos = [0.135, y_in * 0.036, -0.052]
        bot.size = [0.064, 0.026, 0.010]
        bot.contype = 4
        bot.conaffinity = 8
        bot.friction = [2.4, 0.05, 0.005]
        bot.solref = [0.010, 1.0]
        bot.rgba = [0.14, 0.17, 0.22, 1.0]
        bot.density = 0.0

    # Source Table A (mocap body 0; bit 16 -> collides with feet/torso bit 2 + box bit 8 => conaffinity=10)
    def _add_table(name: str, pos: list[float], top_rgba: list[float], mat_rgba: list[float]) -> None:
        tb = spec.worldbody.add_body()
        tb.name = name
        tb.mocap = True
        tb.pos = pos
        top = tb.add_geom()
        top.name = f"{name}_top"
        top.type = mujoco.mjtGeom.mjGEOM_BOX
        top.pos = [0.0, 0.0, TABLE_TOP_Z - 0.02]
        top.size = [TABLE_HALF_X, TABLE_HALF_Y, 0.02]
        top.contype = 16
        top.conaffinity = 10
        top.friction = [0.9, 0.005, 0.0001]
        top.rgba = top_rgba

        # Central pedestal collider (prevents walking through table while leaving clean toe clearance)
        ped = tb.add_geom()
        ped.name = f"{name}_pedestal"
        ped.type = mujoco.mjtGeom.mjGEOM_BOX
        ped.pos = [0.0, 0.0, (TABLE_TOP_Z - 0.04) * 0.5]
        ped.size = [TABLE_HALF_X - 0.04, TABLE_HALF_Y - 0.04, (TABLE_TOP_Z - 0.04) * 0.5]
        ped.contype = 16
        ped.conaffinity = 2  # blocks robot feet/torso
        ped.rgba = [0.20, 0.23, 0.28, 1.0]

        # Visual zone mat on front side of table top (zero collision)
        zmat = tb.add_geom()
        zmat.name = f"{name}_zone_mat"
        zmat.type = mujoco.mjtGeom.mjGEOM_BOX
        zmat.pos = [-(TABLE_HALF_X - BOX_TABLE_FRONT_INSET), 0.0, TABLE_TOP_Z + 0.0015]
        zmat.size = [0.125, 0.145, 0.0015]
        zmat.contype = 0
        zmat.conaffinity = 0
        zmat.rgba = mat_rgba

    _add_table("table_a", [1.80, 0.0, 0.0], [0.36, 0.45, 0.58, 1.0], [0.23, 0.51, 0.96, 0.95])
    _add_table("table_b", [0.0, 2.00, 0.0], [0.32, 0.48, 0.42, 1.0], [0.06, 0.72, 0.50, 0.95])

    # Free-body Physical Carry Box (bit 8 -> collides with floor 1 + palms 4 + tables 16 => conaffinity=21)
    box = spec.worldbody.add_body()
    box.name = "carry_box"
    box.pos = [1.80 - (TABLE_HALF_X - BOX_TABLE_FRONT_INSET), 0.0, BOX_REST_Z + 0.002]
    bj = box.add_freejoint()
    bj.name = "carry_box_free"
    bg = box.add_geom()
    bg.name = "carry_box_geom"
    bg.type = mujoco.mjtGeom.mjGEOM_BOX
    bg.size = [BOX_HALF_X, BOX_HALF_Y, BOX_HALF_Z]
    bg.mass = BOX_MASS_KG
    bg.contype = 8
    bg.conaffinity = 21
    bg.friction = [1.8, 0.03, 0.003]
    bg.solref = [0.010, 1.0]
    bg.rgba = [0.92, 0.56, 0.14, 1.0]

    # Visual tape stripe on top of box (zero mass/collision) to show box orientation clearly
    stripe = box.add_geom()
    stripe.name = "carry_box_stripe"
    stripe.type = mujoco.mjtGeom.mjGEOM_BOX
    stripe.pos = [0.0, 0.0, BOX_HALF_Z + 0.001]
    stripe.size = [BOX_HALF_X * 0.92, 0.022, 0.001]
    stripe.contype = 0
    stripe.conaffinity = 0
    stripe.density = 0.0
    stripe.rgba = [0.98, 0.94, 0.80, 1.0]

    # PD actuators matching all G1 23-DoF models
    kp_map = dict(zip(G1_23DOF_JOINT_NAMES, G1_23DOF_KPS))
    kd_map = dict(zip(G1_23DOF_JOINT_NAMES, G1_23DOF_KDS))
    eff_map = dict(zip(G1_23DOF_JOINT_NAMES, G1_23DOF_EFFORT_LIMITS))
    for act in spec.actuators:
        jname = act.target
        if jname in kp_map:
            kp, kd, eff = float(kp_map[jname]), float(kd_map[jname]), float(eff_map[jname])
            act.dyntype = mujoco.mjtDyn.mjDYN_NONE
            act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0] = kp
            act.biasprm[0] = 0.0
            act.biasprm[1] = -kp
            act.biasprm[2] = -kd
            act.forcelimited = True
            act.forcerange = [-eff, eff]

    model = spec.compile()
    # Zero damping/armature on BOTH robot freejoint (0..5) and box freejoint (29..34)!
    model.dof_damping[:6] = 0.0
    model.dof_armature[:6] = 0.0
    model.dof_frictionloss[:6] = 0.0
    model.dof_damping[29:35] = 0.0
    model.dof_armature[29:35] = 0.0
    model.dof_frictionloss[29:35] = 0.0

    data = mujoco.MjData(model)
    data.qpos[0:3] = [0.0, 0.0, 0.793]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:30] = G1_HOI_DEFAULT_LEGS + ARM_PRIOR_APPROACH
    data.qpos[30:33] = [1.80 - (TABLE_HALF_X - BOX_TABLE_FRONT_INSET), 0.0, BOX_REST_Z + 0.002]
    data.qpos[33:37] = [1.0, 0.0, 0.0, 0.0]
    data.ctrl[:] = G1_HOI_DEFAULT_LEGS + ARM_PRIOR_APPROACH
    mujoco.mj_forward(model, data)
    return model, data


def _mirror_dof23(x: torch.Tensor) -> torch.Tensor:
    perm = torch.tensor(_DOF_MIRROR_PERM, device=x.device, dtype=torch.long)
    sign = torch.tensor(_DOF_MIRROR_SIGN, device=x.device, dtype=x.dtype)
    return x[..., perm] * sign


def _mirror_vec3_y(v: torch.Tensor) -> torch.Tensor:
    out = v.clone()
    out[..., 1] = -v[..., 1]
    return out


def _mirror_policy_obs116(obs: torch.Tensor) -> torch.Tensor:
    """Exact L/R mirror of 116-dim Actor HOI observation."""
    m = obs.clone()
    # 0:3 base_ang_vel [wx, wy, wz] -> [-wx, +wy, -wz]
    m[..., 0] = -obs[..., 0]
    m[..., 2] = -obs[..., 2]
    # 3:6 projected_gravity -> flip gy
    m[..., 4] = -obs[..., 4]
    # 6:9 nav_cmd [vx, vy, wz] -> [+vx, -vy, -wz]
    m[..., 7] = -obs[..., 7]
    m[..., 8] = -obs[..., 8]
    # 9:32 dof_pos_rel, 32:55 dof_vel, 55:78 filtered_actions
    m[..., 9:32] = _mirror_dof23(obs[..., 9:32])
    m[..., 32:55] = _mirror_dof23(obs[..., 32:55])
    m[..., 55:78] = _mirror_dof23(obs[..., 55:78])
    # 78:80 [sin(2pi*phi), cos(2pi*phi)] -> phase + 0.5 negates both!
    m[..., 78:80] = -obs[..., 78:80]
    # 80:83 box_pos_local, 83:86 box_vel_local -> flip y
    m[..., 80:83] = _mirror_vec3_y(obs[..., 80:83])
    m[..., 83:86] = _mirror_vec3_y(obs[..., 83:86])
    # 86:92 box_rot6d [col0(x_axis), col1(y_axis)] under Y-reflection:
    # R' = S R S with S=diag(1,-1,1): col0' = [r00, -r10, r20], col1' = [-r01, r11, -r21]
    m[..., 87] = -obs[..., 87]
    m[..., 89] = -obs[..., 89]
    m[..., 91] = -obs[..., 91]
    # 92:95 l_palm_to_box_side <-> 95:98 r_palm_to_box_side (with y flipped)
    lp = obs[..., 92:95]
    rp = obs[..., 95:98]
    m[..., 92:95] = _mirror_vec3_y(rp)
    m[..., 95:98] = _mirror_vec3_y(lp)
    # 98:101 goal_pos_local, 101:104 box_to_goal_local -> flip y
    m[..., 98:101] = _mirror_vec3_y(obs[..., 98:101])
    m[..., 101:104] = _mirror_vec3_y(obs[..., 101:104])
    # 104:108 stage_onehot, 108:110 grasp_state -> invariant!
    # 110:116 table_front_local [ta_x, ta_y, ta_dz, tb_x, tb_y, tb_dz] -> flip y indices 111, 114
    m[..., 111] = -obs[..., 111]
    m[..., 114] = -obs[..., 114]
    return m


def _mirror_critic_obs130(cobs: torch.Tensor) -> torch.Tensor:
    m = cobs.clone()
    m[..., 0:116] = _mirror_policy_obs116(cobs[..., 0:116])
    # 116:119 base_lin_vel -> flip y
    m[..., 117] = -cobs[..., 117]
    # 119:122 l_palm_local <-> 122:125 r_palm_local (flip y)
    m[..., 119:122] = _mirror_vec3_y(cobs[..., 122:125])
    m[..., 122:125] = _mirror_vec3_y(cobs[..., 119:122])
    # 125:128 box_ang_vel_local [wx, wy, wz] -> [-wx, +wy, -wz]
    m[..., 125] = -cobs[..., 125]
    m[..., 127] = -cobs[..., 127]
    # 128:130 [lf_z, rf_z] -> swap!
    m[..., 128] = cobs[..., 129]
    m[..., 129] = cobs[..., 128]
    return m


def g1_hoi_symmetry_fn(
    env: Any,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    obs_aug = None
    if obs is not None:
        if isinstance(obs, TensorDict):
            pol = obs["policy"]
            td = {"policy": torch.cat([pol, _mirror_policy_obs116(pol)], dim=0)}
            if "critic" in obs.keys():
                cri = obs["critic"]
                td["critic"] = torch.cat([cri, _mirror_critic_obs130(cri)], dim=0)
            obs_aug = TensorDict(td, batch_size=[pol.shape[0] * 2])
        else:
            obs_aug = torch.cat([obs, _mirror_policy_obs116(obs)], dim=0)
    act_aug = torch.cat([actions, _mirror_dof23(actions)], dim=0) if actions is not None else None
    return obs_aug, act_aug


def verify_hoi_symmetry_involution() -> None:
    p = torch.randn(4, 116)
    c = torch.randn(4, 130)
    a = torch.randn(4, 23)
    assert torch.allclose(_mirror_policy_obs116(_mirror_policy_obs116(p)), p, atol=1e-6)
    assert torch.allclose(_mirror_critic_obs130(_mirror_critic_obs130(c)), c, atol=1e-6)
    assert torch.allclose(_mirror_dof23(_mirror_dof23(a)), a, atol=1e-6)


class G1MjWarpHOIPickCarryPlaceEnv:
    """2,048-world GPU Physical Pick-Carry-Place HOI Environment in MuJoCo Warp 4.1.0."""

    def __init__(
        self,
        num_envs: int,
        mjcf_path: str | Path,
        motion_lib_path: str | Path,
        humoto_prior_path: str | Path | None = None,
        device: str = "cuda:0",
        max_episode_s: float = 18.0,
        eval_mode: bool = False,
        task_mode: str = "all",
    ) -> None:
        verify_hoi_symmetry_involution()
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.eval_mode = bool(eval_mode)
        self.task_mode = str(task_mode)  # "all" | "pick_place" | "loco_carry"
        self.dt = 0.02
        self.decimation = 4
        self.max_episode_length = int(round(max_episode_s / self.dt))
        self.num_actions = 23
        self.num_obs = 116
        self.num_privileged_obs = 130
        self.cfg = {
            "num_actions": self.num_actions,
            "num_obs": self.num_obs,
            "num_privileged_obs": self.num_privileged_obs,
            "dt": self.dt,
            "episode_length_s": max_episode_s,
        }
        self.unwrapped = self

        # Load exact 1-cycle symmetric AI4AnimationPy gait bank v2 (64 phase bins, T~1.02s @ 0.55 m/s)
        # Ensures 1.0x natural human cadence & exact phi+0.5 L/R mirror involution!
        lib = np.load(str(motion_lib_path), allow_pickle=True)
        if lib["q_ref"].ndim == 3:
            # g1_ai4anim_gait_bank_v2.npz: (5 speeds, 64 bins, 13 DoF) -> use 0.55 m/s symmetric bin 2
            self.walk_leg_q = torch.tensor(lib["q_ref"][2], device=self.device, dtype=torch.float32)
            self.walk_contacts = torch.tensor(lib["contact_ref"][2], device=self.device, dtype=torch.float32)
            self.walk_len = int(lib["q_ref"].shape[1])
        else:
            names = [str(n) for n in lib["clip_names"]]
            offsets = lib["clip_offsets"]
            lengths = lib["clip_lengths"]
            walk_idx = names.index("ai4anim_walk")
            w0, wL = int(offsets[walk_idx]), int(lengths[walk_idx])
            # Take single 1-cycle slice (~50 frames = 1.0 s) so 1 Hz phase matches 1.0x gait speed
            one_cyc = min(50, wL)
            self.walk_leg_q = torch.tensor(lib["q_ref"][w0:w0 + one_cyc, :13], device=self.device, dtype=torch.float32)
            self.walk_contacts = torch.tensor(lib["contact_ref"][w0:w0 + one_cyc], device=self.device, dtype=torch.float32)
            self.walk_len = one_cyc

        # Load HUMOTO canonical carry arm prior if provided (blend with exact G1 palm-width clamp angles)
        carry_arm = np.array(ARM_PRIOR_HUMOTO_CARRY, dtype=np.float32)
        if humoto_prior_path is not None and Path(humoto_prior_path).exists():
            hnpz = np.load(str(humoto_prior_path), allow_pickle=True)
            if "canonical_carry_arm10" in hnpz:
                h_arm = hnpz["canonical_carry_arm10"].astype(np.float32)
                # Preserve HUMOTO shoulder pitch & elbow flexion while enforcing exact bilateral box-width roll/yaw!
                carry_arm = carry_arm.copy()
                carry_arm[0] = 0.55 * h_arm[0] + 0.45 * carry_arm[0]
                carry_arm[5] = carry_arm[0]
                carry_arm[3] = 0.55 * h_arm[3] + 0.45 * carry_arm[3]
                carry_arm[8] = carry_arm[3]

        self.default_legs = torch.tensor(G1_HOI_DEFAULT_LEGS, device=self.device, dtype=torch.float32)
        self.arm_approach = torch.tensor(ARM_PRIOR_APPROACH, device=self.device, dtype=torch.float32)
        self.arm_pregrasp = torch.tensor(ARM_PRIOR_PREGRASP, device=self.device, dtype=torch.float32)
        self.arm_clamp = torch.tensor(ARM_PRIOR_CLAMP, device=self.device, dtype=torch.float32)
        self.arm_carry = torch.tensor(carry_arm, device=self.device, dtype=torch.float32)
        self.arm_carry_init = torch.tensor(ARM_PRIOR_CARRY_INIT, device=self.device, dtype=torch.float32)
        self.arm_release = torch.tensor(ARM_PRIOR_RELEASE, device=self.device, dtype=torch.float32)
        self.action_scale = torch.tensor(G1_HOI_ACTION_SCALE, device=self.device, dtype=torch.float32)

        # Compile MJCF & initialize MuJoCo Warp 4.1
        self.mj_model, self.mj_data = build_g1_hoi_mjcf_model(mjcf_path, visual_studio=False)
        self.lf_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.rf_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.lh_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_roll_rubber_hand")
        self.rh_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_roll_rubber_hand")
        self.pelvis_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.box_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "carry_box")
        self.table_a_mocap = int(self.mj_model.body_mocapid[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "table_a")])
        self.table_b_mocap = int(self.mj_model.body_mocapid[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "table_b")])

        ctrl_lo, ctrl_hi = [], []
        for jname in G1_23DOF_JOINT_NAMES:
            jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            lo, hi = self.mj_model.jnt_range[jid]
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo) * 0.96
            ctrl_lo.append(mid - half)
            ctrl_hi.append(mid + half)
        self.ctrl_lo = torch.tensor(ctrl_lo, device=self.device, dtype=torch.float32)
        self.ctrl_hi = torch.tensor(ctrl_hi, device=self.device, dtype=torch.float32)

        wp.init()
        self.mjw_model = mjw.put_model(self.mj_model)
        if hasattr(self.mjw_model, "opt") and hasattr(self.mjw_model.opt, "warn_overflow"):
            self.mjw_model.opt.warn_overflow = 0
        self.mjw_data = mjw.make_data(self.mj_model, nworld=self.num_envs, nconmax=24, njmax=96)

        self.qpos_t = wp.to_torch(self.mjw_data.qpos)
        self.qvel_t = wp.to_torch(self.mjw_data.qvel)
        self.ctrl_t = wp.to_torch(self.mjw_data.ctrl)
        self.xpos_t = wp.to_torch(self.mjw_data.xpos)
        self.xquat_t = wp.to_torch(self.mjw_data.xquat)
        self.mocap_pos_t = wp.to_torch(self.mjw_data.mocap_pos)
        self.mocap_quat_t = wp.to_torch(self.mjw_data.mocap_quat)
        self.xfrc_t = wp.to_torch(self.mjw_data.xfrc_applied)

        # Buffers
        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.stage = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)  # 0..3
        self.stage_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.init_stage = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.lift_hold_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.place_hold_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.task_succeeded = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.prev_box_z = torch.zeros(self.num_envs, device=self.device)
        self.prev_box_goal_3d = torch.zeros(self.num_envs, device=self.device)
        self.prev_hand_span_y = torch.zeros(self.num_envs, device=self.device)

        # Per-env Table A / Table B centers, orientations (facing robot!), standoff & box goal coordinates
        self.table_a_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self.table_a_yaw = torch.zeros(self.num_envs, device=self.device)
        self.table_b_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self.table_b_yaw = torch.zeros(self.num_envs, device=self.device)
        self.stand_a_xy = torch.zeros((self.num_envs, 2), device=self.device)
        self.stand_b_xy = torch.zeros((self.num_envs, 2), device=self.device)
        self.goal_b_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self.prev_box_goal_dist = torch.zeros(self.num_envs, device=self.device)
        self.prev_stand_dist = torch.zeros(self.num_envs, device=self.device)

        self.gait_phase = torch.zeros(self.num_envs, device=self.device)
        self.nav_cmd = torch.zeros((self.num_envs, 3), device=self.device)
        self.actions = torch.zeros((self.num_envs, 23), device=self.device)
        self.filtered_actions = torch.zeros((self.num_envs, 23), device=self.device)
        self.last_filtered_actions = torch.zeros((self.num_envs, 23), device=self.device)
        self.last_actions = torch.zeros((self.num_envs, 23), device=self.device)
        self.last_last_actions = torch.zeros((self.num_envs, 23), device=self.device)
        self.last_lf_xy = torch.zeros((self.num_envs, 2), device=self.device)
        self.last_rf_xy = torch.zeros((self.num_envs, 2), device=self.device)
        self.ref_q23 = torch.zeros((self.num_envs, 23), device=self.device)

        # Random external push state (during Stage 2 Carry for robustness)
        self.push_timer = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.push_force = torch.zeros((self.num_envs, 3), device=self.device)

        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=self.device)
        self.priv_obs_buf = torch.zeros((self.num_envs, self.num_privileged_obs), device=self.device)
        self.rew_buf = torch.zeros(self.num_envs, device=self.device)
        self.reset_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.extras: dict[str, Any] = {"log": {}}
        self.episode_sums: dict[str, torch.Tensor] = {}

        # Stage success counters for W&B logging
        self.ep_reached_s1 = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.ep_reached_s2 = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.ep_reached_s3 = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        self.reset()

    def _compute_palm_world(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact rubber palm centers (+0.135 m along wrist +X axis) in world frame."""
        off = torch.tensor([0.135, 0.0, 0.0], device=self.device, dtype=torch.float32)
        l_mat = quat_to_mat_torch(self.xquat_t[:, self.lh_bid])
        r_mat = quat_to_mat_torch(self.xquat_t[:, self.rh_bid])
        lp = self.xpos_t[:, self.lh_bid] + torch.einsum("nij,j->ni", l_mat, off)
        rp = self.xpos_t[:, self.rh_bid] + torch.einsum("nij,j->ni", r_mat, off)
        return lp, rp

    def _update_nav_and_ref(self) -> None:
        """Compute smooth pursuit navigation command & HUMOTO+AI4Anim 23-DoF feedforward reference."""
        pelvis_xy = self.qpos_t[:, 0:2]
        yaw = quat_to_yaw_torch(self.qpos_t[:, 3:7])

        # Stage 0 -> walk to stand_a_xy & face table_a_yaw; Stage 2 -> walk to stand_b_xy & face table_b_yaw
        tgt_xy = torch.where((self.stage == 0).unsqueeze(-1), self.stand_a_xy, self.stand_b_xy)
        tgt_face_yaw = torch.where(self.stage == 0, self.table_a_yaw, self.table_b_yaw)

        diff_w = torch.zeros((self.num_envs, 3), device=self.device)
        diff_w[:, :2] = tgt_xy - pelvis_xy
        diff_l = yaw_rotate_inv_vec(yaw, diff_w)
        dist = torch.norm(diff_w[:, :2], dim=-1)

        # Smooth heading control: face travel direction when far (>0.35 m), face table normal when close!
        travel_yaw = torch.atan2(diff_w[:, 1], diff_w[:, 0])
        far_mask = dist > 0.38
        des_yaw = torch.where(far_mask, travel_yaw, tgt_face_yaw)
        yaw_err = wrap_angle_torch(des_yaw - yaw)

        max_vx = torch.where(self.stage == 0, torch.full_like(dist, 0.62), torch.full_like(dist, 0.54))
        # Smooth curved turning arc while walking (never stalls vx below 0.22 m/s when turning!)
        turn_scale = torch.clamp(1.0 - torch.abs(yaw_err) / 1.85, 0.42, 1.0)
        vx_cmd = torch.where(
            far_mask,
            torch.clamp(dist * 0.95, 0.0, 1.0) * max_vx * turn_scale,
            torch.clamp(diff_l[:, 0] * 1.4, -0.20, 0.35),
        )
        vy_cmd = torch.where(far_mask, torch.zeros_like(dist), torch.clamp(diff_l[:, 1] * 1.1, -0.22, 0.22))
        wz_cmd = torch.clamp(yaw_err * 1.50, -0.85, 0.85)

        moving_stage = (self.stage == 0) | (self.stage == 2)
        self.nav_cmd[:, 0] = torch.where(moving_stage, vx_cmd, torch.zeros_like(vx_cmd))
        self.nav_cmd[:, 1] = torch.where(moving_stage, vy_cmd, torch.zeros_like(vy_cmd))
        self.nav_cmd[:, 2] = torch.where(moving_stage, wz_cmd, torch.zeros_like(wz_cmd))

        # Lower-body smooth gait reference (blend idle <-> AI4Anim walk proportionally to speed!)
        speed_mag = torch.sqrt(self.nav_cmd[:, 0] ** 2 + self.nav_cmd[:, 1] ** 2 + (0.35 * self.nav_cmd[:, 2]) ** 2)
        walk_blend = torch.clamp(speed_mag / 0.45, 0.0, 1.0)
        idx_f = (self.gait_phase * self.walk_len).long() % self.walk_len
        walk_q = self.walk_leg_q[idx_f]
        self.ref_q23[:, :13] = (1.0 - walk_blend.unsqueeze(-1)) * self.default_legs + walk_blend.unsqueeze(-1) * walk_q

        # Upper-body HUMOTO 4-phase HOI prior reference
        box_z = self.qpos_t[:, 32]
        box_xy_err = torch.norm(self.qpos_t[:, 30:32] - self.goal_b_pos[:, :2], dim=-1)
        ready_release = (self.stage == 3) & (box_z <= BOX_REST_Z + 0.032) & (box_xy_err < 0.14)

        # In Stage 1: interpolate smoothly from clamp -> HUMOTO carry as box lifts!
        lift_frac = torch.clamp((box_z - BOX_REST_Z) / max(BOX_CARRY_Z - BOX_REST_Z, 0.05), 0.0, 1.0).unsqueeze(-1)
        s1_arm = (1.0 - lift_frac) * self.arm_clamp + lift_frac * self.arm_carry

        # In Stage 3: lower from HUMOTO carry -> clamp height, then open to release once box touches Table B!
        s3_arm = torch.where(ready_release.unsqueeze(-1), self.arm_release, self.arm_clamp)

        arm_ref = self.arm_approach.unsqueeze(0).expand(self.num_envs, -1).clone()
        arm_ref = torch.where((self.stage == 1).unsqueeze(-1), s1_arm, arm_ref)
        arm_ref = torch.where((self.stage == 2).unsqueeze(-1), self.arm_carry, arm_ref)
        arm_ref = torch.where((self.stage == 3).unsqueeze(-1), s3_arm, arm_ref)
        self.ref_q23[:, 13:23] = arm_ref

    def _compute_observations(self) -> None:
        pelvis_pos = self.qpos_t[:, 0:3]
        pelvis_quat = self.qpos_t[:, 3:7]
        yaw = quat_to_yaw_torch(pelvis_quat)
        base_lin_vel = quat_rotate_inv_torch(pelvis_quat, self.qvel_t[:, 0:3])
        base_ang_vel = quat_rotate_inv_torch(pelvis_quat, self.qvel_t[:, 3:6])
        grav_w = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3)
        proj_grav = quat_rotate_inv_torch(pelvis_quat, grav_w)

        dof_pos = self.qpos_t[:, 7:30]
        dof_vel = self.qvel_t[:, 6:29]

        box_pos = self.qpos_t[:, 30:33]
        box_quat = self.qpos_t[:, 33:37]
        box_lin_vel = self.qvel_t[:, 29:32]
        box_ang_vel = self.qvel_t[:, 32:35]

        box_pos_l = yaw_rotate_inv_vec(yaw, box_pos - pelvis_pos)
        box_vel_l = yaw_rotate_inv_vec(yaw, box_lin_vel)
        box_ang_l = yaw_rotate_inv_vec(yaw, box_ang_vel)

        # Box orientation 6D in pelvis yaw-aligned frame
        R_box = quat_to_mat_torch(box_quat)
        col0_l = yaw_rotate_inv_vec(yaw, R_box[:, :, 0])
        col1_l = yaw_rotate_inv_vec(yaw, R_box[:, :, 1])
        box_rot6d = torch.cat([col0_l, col1_l], dim=-1)

        # Bilateral palm-to-box-side vectors in pelvis frame (side_L = +BOX_HALF_Y, side_R = -BOX_HALF_Y in pelvis Y)
        lp_w, rp_w = self._compute_palm_world()
        lp_l = yaw_rotate_inv_vec(yaw, lp_w - pelvis_pos)
        rp_l = yaw_rotate_inv_vec(yaw, rp_w - pelvis_pos)

        side_l_target = box_pos_l.clone()
        side_l_target[:, 1] += BOX_HALF_Y + 0.030
        side_r_target = box_pos_l.clone()
        side_r_target[:, 1] -= BOX_HALF_Y + 0.030

        l_err = side_l_target - lp_l
        r_err = side_r_target - rp_l

        goal_l = yaw_rotate_inv_vec(yaw, self.goal_b_pos - pelvis_pos)
        goal_l_clip = goal_l * torch.clamp(3.0 / torch.clamp(torch.norm(goal_l, dim=-1, keepdim=True), min=1e-5), max=1.0)
        b2g_l = yaw_rotate_inv_vec(yaw, self.goal_b_pos - box_pos)
        b2g_l_clip = b2g_l * torch.clamp(3.0 / torch.clamp(torch.norm(b2g_l, dim=-1, keepdim=True), min=1e-5), max=1.0)

        stage_oh = torch.nn.functional.one_hot(self.stage, num_classes=4).float()
        lifted_h = torch.clamp((box_pos[:, 2] - BOX_REST_Z) / 0.16, -0.5, 1.5).unsqueeze(-1)
        both_near = ((torch.norm(l_err, dim=-1) < 0.075) & (torch.norm(r_err, dim=-1) < 0.075)).float().unsqueeze(-1)

        # Table front-edge coordinates in pelvis yaw frame
        ta_front_w = self.table_a_pos.clone()
        ta_front_w[:, 0] -= torch.cos(self.table_a_yaw) * TABLE_HALF_X
        ta_front_w[:, 1] -= torch.sin(self.table_a_yaw) * TABLE_HALF_X
        ta_front_w[:, 2] = TABLE_TOP_Z
        ta_l = yaw_rotate_inv_vec(yaw, ta_front_w - pelvis_pos)

        tb_front_w = self.table_b_pos.clone()
        tb_front_w[:, 0] -= torch.cos(self.table_b_yaw) * TABLE_HALF_X
        tb_front_w[:, 1] -= torch.sin(self.table_b_yaw) * TABLE_HALF_X
        tb_front_w[:, 2] = TABLE_TOP_Z
        tb_l = yaw_rotate_inv_vec(yaw, tb_front_w - pelvis_pos)
        table_feat = torch.cat([
            torch.clamp(ta_l[:, :2], -3.0, 3.0), ta_l[:, 2:3],
            torch.clamp(tb_l[:, :2], -3.0, 3.0), tb_l[:, 2:3],
        ], dim=-1)

        sin_p = torch.sin(2.0 * math.pi * self.gait_phase).unsqueeze(-1)
        cos_p = torch.cos(2.0 * math.pi * self.gait_phase).unsqueeze(-1)
        nav_scaled = torch.stack([self.nav_cmd[:, 0] * 2.0, self.nav_cmd[:, 1] * 2.0, self.nav_cmd[:, 2] * 0.25], dim=-1)

        clean_obs = torch.cat([
            base_ang_vel * 0.25,
            proj_grav,
            nav_scaled,
            dof_pos - self.ref_q23,
            dof_vel * 0.05,
            self.filtered_actions,
            sin_p, cos_p,
            torch.clamp(box_pos_l, -3.0, 3.0),
            torch.clamp(box_vel_l, -3.0, 3.0),
            box_rot6d,
            torch.clamp(l_err, -1.5, 1.5),
            torch.clamp(r_err, -1.5, 1.5),
            goal_l_clip,
            b2g_l_clip,
            stage_oh,
            lifted_h, both_near,
            table_feat,
        ], dim=-1)

        # Mild realistic sensor noise during training
        if not self.eval_mode:
            noise = torch.zeros_like(clean_obs)
            noise[:, 0:3] = (torch.rand_like(base_ang_vel) * 2 - 1) * 0.03
            noise[:, 3:6] = (torch.rand_like(proj_grav) * 2 - 1) * 0.02
            noise[:, 9:32] = (torch.rand_like(dof_pos) * 2 - 1) * 0.01
            noise[:, 32:55] = (torch.rand_like(dof_vel) * 2 - 1) * 0.04
            self.obs_buf = torch.clamp(clean_obs + noise, -10.0, 10.0)
        else:
            self.obs_buf = torch.clamp(clean_obs, -10.0, 10.0)

        lf_z = self.xpos_t[:, self.lf_bid, 2:3]
        rf_z = self.xpos_t[:, self.rf_bid, 2:3]
        self.priv_obs_buf = torch.clamp(torch.cat([
            clean_obs,
            base_lin_vel * 2.0,
            lp_l,
            rp_l,
            box_ang_l * 0.25,
            lf_z, rf_z,
        ], dim=-1), -10.0, 10.0)

    def reset_idx(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return

        # Place Table A at origin-ish (x=0, y=0, facing -X so robot approaches from -X facing +X -> yaw=0)
        # Randomize Table A global yaw in [-pi, pi] so policy is 100% orientation-agnostic!
        ta_yaw = (torch.rand(n, device=self.device) * 2.0 - 1.0) * math.pi if not self.eval_mode else torch.zeros(n, device=self.device)
        ta_pos = torch.zeros((n, 3), device=self.device)
        ta_pos[:, 0] = 1.60 + (torch.rand(n, device=self.device) * 0.40 - 0.20)
        ta_pos[:, 1] = (torch.rand(n, device=self.device) * 0.40 - 0.20)
        if self.eval_mode:
            ta_pos[:, 0] = 1.70
            ta_pos[:, 1] = 0.0

        # Box sits on Table A near its front edge (in Table A local frame: x = -(TABLE_HALF_X - BOX_TABLE_FRONT_INSET))
        fwd_a = torch.stack([torch.cos(ta_yaw), torch.sin(ta_yaw)], dim=-1)
        box_a_xy = ta_pos[:, :2] - fwd_a * (TABLE_HALF_X - BOX_TABLE_FRONT_INSET)
        stand_a_xy = box_a_xy - fwd_a * STANDOFF_DIST

        # Place Table B at 1.4 - 2.3 m away from Table A at randomized angle ([-100, +100] deg from Table A's +X or lateral!)
        if self.eval_mode:
            # Diverse deterministic angles across eval envs: -75 deg .. +75 deg
            rel_ang = torch.linspace(-1.2, 1.2, n, device=self.device)
            dist_ab = torch.full((n,), 1.85, device=self.device)
        else:
            # Sample side/forward placement avoiding overlapping Table A (angle in [-2.1, -0.55] U [0.55, 2.1] rad around stand_a)
            side_sign = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
            rel_ang = side_sign * (0.65 + torch.rand(n, device=self.device) * 1.45)
            dist_ab = 1.45 + torch.rand(n, device=self.device) * 0.85

        tb_yaw = wrap_angle_torch(ta_yaw + rel_ang)
        fwd_b = torch.stack([torch.cos(tb_yaw), torch.sin(tb_yaw)], dim=-1)
        # Table B center positioned so stand_b is dist_ab away from stand_a along fwd_b
        stand_b_xy = stand_a_xy + fwd_b * dist_ab.unsqueeze(-1)
        goal_b_xy = stand_b_xy + fwd_b * STANDOFF_DIST
        tb_pos = torch.zeros((n, 3), device=self.device)
        tb_pos[:, :2] = goal_b_xy + fwd_b * (TABLE_HALF_X - BOX_TABLE_FRONT_INSET)

        self.table_a_pos[env_ids] = ta_pos
        self.table_a_yaw[env_ids] = ta_yaw
        self.table_b_pos[env_ids] = tb_pos
        self.table_b_yaw[env_ids] = tb_yaw
        self.stand_a_xy[env_ids] = stand_a_xy
        self.stand_b_xy[env_ids] = stand_b_xy
        self.goal_b_pos[env_ids, :2] = goal_b_xy
        self.goal_b_pos[env_ids, 2] = BOX_REST_Z

        # Update MuJoCo mocap poses for Table A & Table B
        self.mocap_pos_t[env_ids, self.table_a_mocap] = ta_pos
        self.mocap_quat_t[env_ids, self.table_a_mocap] = yaw_to_quat_torch(ta_yaw)
        self.mocap_pos_t[env_ids, self.table_b_mocap] = tb_pos
        self.mocap_quat_t[env_ids, self.table_b_mocap] = yaw_to_quat_torch(tb_yaw)

        # Stage-Balanced RSI per task_mode ("all" | "pick_place" | "loco_carry"); eval starts ALL at S0!
        if self.eval_mode:
            st = torch.zeros(n, device=self.device, dtype=torch.long)
        elif self.task_mode == "pick_place":
            u = torch.rand(n, device=self.device)
            st = torch.where(u < 0.50, torch.ones(n, device=self.device, dtype=torch.long), torch.full((n,), 3, device=self.device, dtype=torch.long))
        elif self.task_mode == "loco_carry":
            u = torch.rand(n, device=self.device)
            st = torch.where(u < 0.50, torch.zeros(n, device=self.device, dtype=torch.long), torch.full((n,), 2, device=self.device, dtype=torch.long))
        else:
            u = torch.rand(n, device=self.device)
            st = torch.zeros(n, device=self.device, dtype=torch.long)
            st = torch.where(u >= 0.25, torch.ones_like(st), st)
            st = torch.where(u >= 0.55, torch.full_like(st, 2), st)
            st = torch.where(u >= 0.80, torch.full_like(st, 3), st)

        self.stage[env_ids] = st
        self.stage_steps[env_ids] = 0
        self.init_stage[env_ids] = st
        self.lift_hold_steps[env_ids] = 0
        self.place_hold_steps[env_ids] = 0
        self.task_succeeded[env_ids] = False
        self.ep_reached_s1[env_ids] = st >= 1
        self.ep_reached_s2[env_ids] = st >= 2
        self.ep_reached_s3[env_ids] = st >= 3

        # Initialize robot & box poses per starting stage
        rob_xy = torch.zeros((n, 2), device=self.device)
        rob_yaw = torch.zeros(n, device=self.device)
        box_xyz = torch.zeros((n, 3), device=self.device)
        box_yaw = torch.zeros(n, device=self.device)
        init_arm = self.arm_approach.unsqueeze(0).expand(n, -1).clone()

        # Stage 0: Robot starts 0.9 - 1.8 m behind stand_a with lateral & heading jitter; box on Table A
        s0 = st == 0
        if s0.any():
            back_d = 1.25 if self.eval_mode else (0.75 + torch.rand(n, device=self.device) * 1.05)
            lat_off = 0.0 if self.eval_mode else (torch.rand(n, device=self.device) * 0.90 - 0.45)
            left_a = torch.stack([-torch.sin(ta_yaw), torch.cos(ta_yaw)], dim=-1)
            r0_xy = stand_a_xy - fwd_a * (back_d if isinstance(back_d, float) else back_d.unsqueeze(-1)) + left_a * (lat_off if isinstance(lat_off, float) else lat_off.unsqueeze(-1))
            r0_yaw = wrap_angle_torch(ta_yaw + (0.0 if self.eval_mode else (torch.rand(n, device=self.device) * 0.90 - 0.45)))
            rob_xy = torch.where(s0.unsqueeze(-1), r0_xy, rob_xy)
            rob_yaw = torch.where(s0, r0_yaw, rob_yaw)
            box_xyz[s0, :2] = box_a_xy[s0]
            box_xyz[s0, 2] = BOX_REST_Z + 0.002
            box_yaw = torch.where(s0, ta_yaw, box_yaw)

        # Stage 1: Robot stands in front of Table A (generous ±7 cm / ±11 deg jitter matching Expert A arrival!)
        s1 = st == 1
        if s1.any():
            jit_x = (torch.rand(n, device=self.device) * 0.14 - 0.07)
            jit_y = (torch.rand(n, device=self.device) * 0.16 - 0.08)
            left_a = torch.stack([-torch.sin(ta_yaw), torch.cos(ta_yaw)], dim=-1)
            r1_xy = stand_a_xy + fwd_a * jit_x.unsqueeze(-1) + left_a * jit_y.unsqueeze(-1)
            r1_yaw = wrap_angle_torch(ta_yaw + (torch.rand(n, device=self.device) * 0.36 - 0.18))
            rob_xy = torch.where(s1.unsqueeze(-1), r1_xy, rob_xy)
            rob_yaw = torch.where(s1, r1_yaw, rob_yaw)
            box_xyz[s1, :2] = box_a_xy[s1]
            box_xyz[s1, 2] = BOX_REST_Z + 0.002
            box_yaw = torch.where(s1, ta_yaw, box_yaw)
            init_arm[s1] = self.arm_pregrasp

        # Stage 2: Robot initialized in open air (0.40 m clear of Table A!) holding physical box cleanly!
        s2 = st == 2
        if s2.any():
            r2_xy = stand_a_xy - fwd_a * 0.40
            # Face partway between Table A and Table B (realistic post-lift turn start)
            r2_yaw = wrap_angle_torch(tb_yaw + (torch.rand(n, device=self.device) * 1.4 - 0.7))
            fwd_r2 = torch.stack([torch.cos(r2_yaw), torch.sin(r2_yaw)], dim=-1)
            rob_xy = torch.where(s2.unsqueeze(-1), r2_xy, rob_xy)
            rob_yaw = torch.where(s2, r2_yaw, rob_yaw)
            box_xyz[s2, :2] = r2_xy[s2] + fwd_r2[s2] * 0.340
            box_xyz[s2, 2] = BOX_CARRY_Z + 0.015
            box_yaw = torch.where(s2, r2_yaw, box_yaw)
            init_arm[s2] = self.arm_carry_init

        # Stage 3: Robot standing in front of Table B holding physical box (±7 cm / ±11 deg jitter!)
        s3 = st == 3
        if s3.any():
            jit_x = (torch.rand(n, device=self.device) * 0.14 - 0.07)
            jit_y = (torch.rand(n, device=self.device) * 0.16 - 0.08)
            left_b = torch.stack([-torch.sin(tb_yaw), torch.cos(tb_yaw)], dim=-1)
            r3_xy = stand_b_xy + fwd_b * jit_x.unsqueeze(-1) + left_b * jit_y.unsqueeze(-1)
            r3_yaw = wrap_angle_torch(tb_yaw + (torch.rand(n, device=self.device) * 0.36 - 0.18))
            fwd_r3 = torch.stack([torch.cos(r3_yaw), torch.sin(r3_yaw)], dim=-1)
            rob_xy = torch.where(s3.unsqueeze(-1), r3_xy, rob_xy)
            rob_yaw = torch.where(s3, r3_yaw, rob_yaw)
            box_xyz[s3, :2] = r3_xy[s3] + fwd_r3[s3] * 0.340
            box_xyz[s3, 2] = BOX_CARRY_Z + 0.015
            box_yaw = torch.where(s3, r3_yaw, box_yaw)
            init_arm[s3] = self.arm_carry_init

        # Write full qpos / qvel / ctrl into MuJoCo Warp
        self.qpos_t[env_ids, 0:2] = rob_xy
        self.qpos_t[env_ids, 2] = 0.793
        self.qpos_t[env_ids, 3:7] = yaw_to_quat_torch(rob_yaw)
        self.qpos_t[env_ids, 7:20] = self.default_legs.unsqueeze(0)
        self.qpos_t[env_ids, 20:30] = init_arm
        self.qpos_t[env_ids, 30:33] = box_xyz
        self.qpos_t[env_ids, 33:37] = yaw_to_quat_torch(box_yaw)
        self.qvel_t[env_ids] = 0.0
        self.ctrl_t[env_ids, :13] = self.default_legs.unsqueeze(0)
        self.ctrl_t[env_ids, 13:23] = init_arm
        self.xfrc_t[env_ids] = 0.0

        self.episode_length_buf[env_ids] = 0
        self.gait_phase[env_ids] = torch.rand(n, device=self.device)
        self.actions[env_ids] = 0.0
        self.filtered_actions[env_ids] = 0.0
        self.last_filtered_actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0
        self.last_last_actions[env_ids] = 0.0
        self.push_timer[env_ids] = 0
        self.push_force[env_ids] = 0.0

        mjw.forward(self.mjw_model, self.mjw_data)
        self.last_lf_xy[env_ids] = self.xpos_t[env_ids, self.lf_bid, :2]
        self.last_rf_xy[env_ids] = self.xpos_t[env_ids, self.rf_bid, :2]
        self.prev_box_goal_dist[env_ids] = torch.norm(self.qpos_t[env_ids, 30:32] - self.goal_b_pos[env_ids, :2], dim=-1)
        self.prev_stand_dist[env_ids] = torch.norm(self.qpos_t[env_ids, 0:2] - self.stand_a_xy[env_ids], dim=-1)
        self.prev_box_z[env_ids] = self.qpos_t[env_ids, 32]
        self.prev_box_goal_3d[env_ids] = torch.norm(self.qpos_t[env_ids, 30:33] - self.goal_b_pos[env_ids], dim=-1)
        self.prev_hand_span_y[env_ids] = 0.30

    def reset(self) -> tuple[TensorDict, dict]:
        all_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self.reset_idx(all_ids)
        self._update_nav_and_ref()
        self._compute_observations()
        return self.get_observations(), {}

    def get_observations(self) -> TensorDict:
        # ADR-020: ALWAYS .clone() for rsl_rl 5.0!
        return TensorDict(
            {"policy": self.obs_buf.clone(), "critic": self.priv_obs_buf.clone()},
            batch_size=[self.num_envs],
        )

    def _compute_rewards_and_transitions(self) -> tuple[torch.Tensor, torch.Tensor]:
        pelvis_pos = self.qpos_t[:, 0:3]
        pelvis_quat = self.qpos_t[:, 3:7]
        yaw = quat_to_yaw_torch(pelvis_quat)
        base_lin_vel = quat_rotate_inv_torch(pelvis_quat, self.qvel_t[:, 0:3])
        base_ang_vel = quat_rotate_inv_torch(pelvis_quat, self.qvel_t[:, 3:6])
        grav_w = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3)
        proj_grav = quat_rotate_inv_torch(pelvis_quat, grav_w)

        box_pos = self.qpos_t[:, 30:33]
        box_quat = self.qpos_t[:, 33:37]
        box_vel = self.qvel_t[:, 29:32]
        R_box = quat_to_mat_torch(box_quat)
        box_up_z = R_box[:, 2, 2]  # 1.0 when perfectly upright

        lp_w, rp_w = self._compute_palm_world()
        lp_l = yaw_rotate_inv_vec(yaw, lp_w - pelvis_pos)
        rp_l = yaw_rotate_inv_vec(yaw, rp_w - pelvis_pos)
        box_l = yaw_rotate_inv_vec(yaw, box_pos - pelvis_pos)

        side_l = box_l.clone(); side_l[:, 1] += BOX_HALF_Y + 0.030
        side_r = box_l.clone(); side_r[:, 1] -= BOX_HALF_Y + 0.030
        d_lp = torch.norm(lp_l - side_l, dim=-1)
        d_rp = torch.norm(rp_l - side_r, dim=-1)
        palm_err_sq = d_lp ** 2 + d_rp ** 2
        both_clamped = (d_lp < 0.085) & (d_rp < 0.085)
        hand_span_y = torch.abs(lp_l[:, 1] - rp_l[:, 1])

        # Stage masks
        is_s0 = self.stage == 0
        is_s1 = self.stage == 1
        is_s2 = self.stage == 2
        is_s3 = self.stage == 3

        # 1. Locomotion & Balance Rewards (Sharp sigma=0.05 + double_support penalty eliminates standing-still local minimum!)
        vx_err = (base_lin_vel[:, 0] - self.nav_cmd[:, 0]) ** 2
        vy_err = (base_lin_vel[:, 1] - self.nav_cmd[:, 1]) ** 2
        wz_err = (base_ang_vel[:, 2] - self.nav_cmd[:, 2]) ** 2
        r_lin_vel = torch.exp(-(vx_err + vy_err) / 0.05) * 4.5
        r_ang_vel = torch.exp(-wz_err / 0.10) * 2.2

        leg_q_err = torch.mean((self.qpos_t[:, 7:20] - self.ref_q23[:, :13]) ** 2, dim=-1)
        r_leg_imitation = torch.exp(-leg_q_err / 0.14) * 1.8

        # Anti-drag foot kinematics (slip + swing clearance + anti-double-support when moving!)
        lf_vel_xy = torch.norm((self.xpos_t[:, self.lf_bid, :2] - self.last_lf_xy) / self.dt, dim=-1)
        rf_vel_xy = torch.norm((self.xpos_t[:, self.rf_bid, :2] - self.last_rf_xy) / self.dt, dim=-1)
        lf_z = self.xpos_t[:, self.lf_bid, 2]
        rf_z = self.xpos_t[:, self.rf_bid, 2]
        st_l = (lf_z < 0.052).float()
        st_r = (rf_z < 0.052).float()
        r_foot_slip = -(lf_vel_xy * st_l + rf_vel_xy * st_r) * 0.70

        moving = (torch.norm(self.nav_cmd[:, :2], dim=-1) > 0.10) | (torch.abs(self.nav_cmd[:, 2]) > 0.12)
        double_support = (st_l > 0.5) & (st_r > 0.5) & moving
        r_double_support = -double_support.float() * 0.90

        idx_f = (self.gait_phase * self.walk_len).long() % self.walk_len
        ref_ct = self.walk_contacts[idx_f]
        sw_l = (ref_ct[:, 0] < 0.5).float() * moving.float()
        sw_r = (ref_ct[:, 1] < 0.5).float() * moving.float()
        r_swing_clear = (torch.exp(-((lf_z - 0.12) ** 2) / 0.004) * sw_l + torch.exp(-((rf_z - 0.12) ** 2) / 0.004) * sw_r) * 0.85

        r_upright = -(proj_grav[:, 0] ** 2 + proj_grav[:, 1] ** 2) * 3.0
        r_pelvis_z = -((pelvis_pos[:, 2] - 0.785) ** 2) * 3.5

        # Smooth action & soft-bound regularization (ADR-021!)
        r_act_rate = -torch.mean((self.actions - self.last_actions) ** 2, dim=-1) * 0.05
        r_act_jerk = -torch.mean((self.actions - 2.0 * self.last_actions + self.last_last_actions) ** 2, dim=-1) * 0.025
        excess = torch.clamp(torch.abs(self.actions) - 1.8, min=0.0)
        r_soft_bound = -torch.mean(excess ** 2, dim=-1) * 1.5
        r_res_l2 = -torch.mean(self.actions ** 2, dim=-1) * 0.025

        # 2. Zero-Farming Potential-Based Stage Rewards (stalling ALWAYS loses vs advancing!)
        # Stage 0: Approach Table A (strong potential progress + velocity toward Table A!)
        dist_a = torch.norm(pelvis_pos[:, :2] - self.stand_a_xy, dim=-1)
        prog_a = torch.clamp(self.prev_stand_dist - dist_a, -0.05, 0.05) * 65.0
        self.prev_stand_dist = dist_a.clone()
        arm_app_err = torch.mean((self.qpos_t[:, 20:30] - self.arm_approach) ** 2, dim=-1)
        r_s0 = is_s0.float() * (prog_a + torch.exp(-arm_app_err / 0.30) * 0.5 + torch.exp(-dist_a / 0.45) * 0.8 - 0.40)

        # Stage 1: Bilateral palm clamping + physical lift (smooth bootstrap + potential + hard 160-step timeout!)
        d_box_z = torch.clamp(box_pos[:, 2] - self.prev_box_z, -0.025, 0.030)
        self.prev_box_z = box_pos[:, 2].clone()
        lift_h = torch.clamp(box_pos[:, 2] - BOX_REST_Z, 0.0, 0.16)
        r_palm_reach = torch.exp(-palm_err_sq / 0.035) * 2.2 + torch.exp(-palm_err_sq / 0.16) * 0.8
        r_lift_prog = d_box_z * 160.0 * both_clamped.float() + (lift_h / 0.14) * both_clamped.float() * 2.8
        r_s1 = is_s1.float() * (r_palm_reach + r_lift_prog + torch.clamp(box_up_z, 0.0, 1.0) * both_clamped.float() * 0.5 - 0.55)

        # Stage 2: Carry physical box to Table B (strong progress + crisp bilateral carry hold!)
        dist_bg = torch.norm(box_pos[:, :2] - self.goal_b_pos[:, :2], dim=-1)
        prog_bg = torch.clamp(self.prev_box_goal_dist - dist_bg, -0.05, 0.05) * 75.0
        self.prev_box_goal_dist = dist_bg.clone()
        box_carry_pos_err = (box_l[:, 0] - 0.33) ** 2 + box_l[:, 1] ** 2 + (box_pos[:, 2] - 0.93) ** 2
        r_carry_hold = (
            torch.exp(-palm_err_sq / 0.025) * 2.0
            + torch.exp(-box_carry_pos_err / 0.020) * 2.2
            + torch.clamp(box_up_z, 0.0, 1.0) * 0.6
        )
        r_s2 = is_s2.float() * (prog_bg + r_carry_hold - 0.35)

        # Stage 3: POTENTIAL-BASED lower onto Table B + POTENTIAL-BASED arm opening release (zero hovering!)
        box_goal_xy_err = torch.norm(box_pos[:, :2] - self.goal_b_pos[:, :2], dim=-1)
        box_goal_3d_err = torch.norm(box_pos - self.goal_b_pos, dim=-1)
        prog_lower = torch.clamp(self.prev_box_goal_3d - box_goal_3d_err, -0.03, 0.03) * 100.0
        self.prev_box_goal_3d = box_goal_3d_err.clone()

        prog_open = torch.clamp(hand_span_y - self.prev_hand_span_y, -0.03, 0.04) * 70.0
        self.prev_hand_span_y = hand_span_y.clone()

        box_on_table_b = (box_pos[:, 2] <= BOX_REST_Z + 0.030) & (box_pos[:, 2] >= BOX_REST_Z - 0.025) & (box_goal_xy_err < 0.13) & (box_up_z > 0.90)
        box_still = torch.norm(box_vel, dim=-1) < 0.10
        r_place_lower = (~box_on_table_b).float() * (prog_lower + torch.exp(-(box_goal_3d_err ** 2) / 0.03) * 1.2)
        r_release = box_on_table_b.float() * (prog_open + torch.exp(-(torch.norm(box_vel, dim=-1) ** 2) / 0.01) * 1.2)
        r_s3 = is_s3.float() * (r_place_lower + r_release - 0.45)

        # 3. Physically-Earned Stage Transitions & Dominant Completion Bonus (Anti-Farming!)
        heading_err_a = torch.abs(wrap_angle_torch(self.table_a_yaw - yaw))
        trans_01 = is_s0 & (dist_a < 0.14) & (heading_err_a < 0.26) & (torch.norm(base_lin_vel[:, :2], dim=-1) < 0.32)

        lift_ok = is_s1 & (box_pos[:, 2] >= BOX_REST_Z + 0.105) & both_clamped & (box_up_z > 0.88)
        self.lift_hold_steps = torch.where(lift_ok, self.lift_hold_steps + 1, torch.zeros_like(self.lift_hold_steps))
        trans_12 = is_s1 & (self.lift_hold_steps >= 12)  # 0.24 s physical aerial hold!

        dist_b = torch.norm(pelvis_pos[:, :2] - self.stand_b_xy, dim=-1)
        heading_err_b = torch.abs(wrap_angle_torch(self.table_b_yaw - yaw))
        trans_23 = is_s2 & (dist_b < 0.16) & (heading_err_b < 0.28) & both_clamped & (box_pos[:, 2] >= BOX_REST_Z + 0.06)

        placed_ok = is_s3 & box_on_table_b & box_still & (hand_span_y >= 0.38)
        self.place_hold_steps = torch.where(placed_ok, self.place_hold_steps + 1, torch.zeros_like(self.place_hold_steps))
        done_s3 = is_s3 & (self.place_hold_steps >= 15)  # 0.30 s clean resting release!

        rem_steps = torch.clamp(self.max_episode_length - self.episode_length_buf, min=0).float()

        # Expert-scoped termination when training factorized experts ("pick_place" or "loco_carry")
        if self.task_mode == "pick_place":
            done_success = trans_12 | done_s3
            r_bonus = trans_12.float() * (160.0 + 0.25 * rem_steps) + done_s3.float() * (180.0 + 0.25 * rem_steps)
        elif self.task_mode == "loco_carry":
            done_success = trans_01 | trans_23
            r_bonus = trans_01.float() * (160.0 + 0.25 * rem_steps) + trans_23.float() * (200.0 + 0.25 * rem_steps)
        else:
            done_success = done_s3
            r_bonus = (
                trans_01.float() * 65.0
                + trans_12.float() * 120.0
                + trans_23.float() * 120.0
                + done_s3.float() * (220.0 + 0.35 * rem_steps)
            )

        # Advance stages & reset per-stage step clock on transition
        any_trans = trans_01 | trans_12 | trans_23
        if self.task_mode == "all":
            self.stage = torch.where(trans_01, torch.ones_like(self.stage), self.stage)
            self.stage = torch.where(trans_12, torch.full_like(self.stage, 2), self.stage)
            self.stage = torch.where(trans_23, torch.full_like(self.stage, 3), self.stage)
        self.stage_steps = torch.where(any_trans, torch.zeros_like(self.stage_steps), self.stage_steps + 1)
        self.ep_reached_s1 |= trans_01
        self.ep_reached_s2 |= trans_12
        self.ep_reached_s3 |= trans_23
        self.task_succeeded |= done_success

        # 4. Termination checks (robot fall, box dropped after 10-step settle grace, OR per-stage stalling timeout!)
        robot_fell = (pelvis_pos[:, 2] < 0.42) | (proj_grav[:, 2] > -0.52)
        past_grace = self.episode_length_buf >= 10
        box_dropped = past_grace & (
            (box_pos[:, 2] < 0.56)
            | ((is_s2) & ((torch.norm(box_l - 0.5 * (lp_l + rp_l), dim=-1) > 0.28) | (box_pos[:, 2] < 0.82)))
        )
        if not self.eval_mode:
            stage_timeout = (
                (is_s0 & (self.stage_steps >= 320))
                | (is_s1 & (self.stage_steps >= 160))
                | (is_s2 & (self.stage_steps >= 450))
                | (is_s3 & (self.stage_steps >= 160))
            )
        else:
            stage_timeout = torch.zeros_like(robot_fell)
        timeout = (self.episode_length_buf >= self.max_episode_length) | stage_timeout

        r_fail_pen = (robot_fell.float() * -20.0) + (box_dropped.float() * -16.0) + (stage_timeout.float() * -12.0)

        rew = (
            r_lin_vel + r_ang_vel + r_leg_imitation + r_foot_slip + r_double_support + r_swing_clear
            + r_upright + r_pelvis_z + r_act_rate + r_act_jerk + r_soft_bound + r_res_l2
            + r_s0 + r_s1 + r_s2 + r_s3 + r_bonus + r_fail_pen
        )
        rew = torch.clamp(rew, -30.0, 520.0)

        # Track episode sums for W&B
        terms = {
            "r_loco": r_lin_vel + r_ang_vel + r_leg_imitation,
            "r_s0_approach": r_s0,
            "r_s1_pick": r_s1,
            "r_s2_carry": r_s2,
            "r_s3_place": r_s3,
            "r_bonus": r_bonus,
            "r_foot_slip": r_foot_slip,
        }
        for k, v in terms.items():
            if k not in self.episode_sums:
                self.episode_sums[k] = torch.zeros(self.num_envs, device=self.device)
            self.episode_sums[k] += v

        dones = robot_fell | box_dropped | done_success | timeout
        return rew, dones

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        self.actions = torch.clamp(actions, -CLIP_ACTIONS_HOI, CLIP_ACTIONS_HOI)
        self.filtered_actions = ACTION_EMA_ALPHA_HOI * self.actions + (1.0 - ACTION_EMA_ALPHA_HOI) * self.last_filtered_actions

        self._update_nav_and_ref()
        q_target = torch.clamp(self.ref_q23 + self.last_filtered_actions * self.action_scale, self.ctrl_lo, self.ctrl_hi)
        self.ctrl_t[:] = q_target

        # Optional random torso pushes during Stage 2 carry (in training, after warm-up)
        self.xfrc_t[:] = 0.0
        if not self.eval_mode:
            trigger = (self.stage == 2) & (self.push_timer == 0) & (torch.rand(self.num_envs, device=self.device) < 0.004)
            if trigger.any():
                nt = int(trigger.sum().item())
                ang = torch.rand(nt, device=self.device) * 2.0 * math.pi
                mag = 12.0 + torch.rand(nt, device=self.device) * 20.0  # 12 - 32 N while carrying box
                self.push_force[trigger, 0] = torch.cos(ang) * mag
                self.push_force[trigger, 1] = torch.sin(ang) * mag
                self.push_force[trigger, 2] = 0.0
                self.push_timer[trigger] = 8  # 0.16 s impulse
            active_p = self.push_timer > 0
            if active_p.any():
                self.xfrc_t[active_p, self.pelvis_bid, 0:3] = self.push_force[active_p]
                self.push_timer[active_p] -= 1

        for _ in range(self.decimation):
            mjw.step(self.mjw_model, self.mjw_data)

        # Advance gait phase smoothly proportional to commanded speed
        speed = torch.sqrt(self.nav_cmd[:, 0] ** 2 + self.nav_cmd[:, 1] ** 2 + (0.35 * self.nav_cmd[:, 2]) ** 2)
        cadence_hz = torch.where(speed > 0.08, 0.85 + 0.35 * torch.clamp(speed, 0.0, 0.8), torch.zeros_like(speed))
        self.gait_phase = (self.gait_phase + cadence_hz * self.dt) % 1.0
        self.episode_length_buf += 1

        self.rew_buf, self.reset_buf = self._compute_rewards_and_transitions()

        self.last_lf_xy = self.xpos_t[:, self.lf_bid, :2].clone()
        self.last_rf_xy = self.xpos_t[:, self.rf_bid, :2].clone()
        self.last_last_actions = self.last_actions.clone()
        self.last_actions = self.actions.clone()
        self.last_filtered_actions = self.filtered_actions.clone()

        reset_ids = torch.nonzero(self.reset_buf, as_tuple=False).flatten()
        timeout_mask = (self.episode_length_buf >= self.max_episode_length) & (~self.task_succeeded)
        self.extras["time_outs"] = timeout_mask.float()

        if len(reset_ids) > 0:
            log = {}
            for k, v in self.episode_sums.items():
                log[f"Episode/{k}"] = float(v[reset_ids].mean().item())
                v[reset_ids] = 0.0
            log["HOI/stage_final_mean"] = float(self.stage[reset_ids].float().mean().item())
            log["HOI/task_success_rate"] = float(self.task_succeeded[reset_ids].float().mean().item())
            # Per-starting-stage completion breakdown!
            for s_i in range(4):
                ms = reset_ids[self.init_stage[reset_ids] == s_i]
                if len(ms) > 0:
                    if s_i == 0:
                        log["HOI/s0_approach_ok"] = float(self.ep_reached_s1[ms].float().mean().item())
                    elif s_i == 1:
                        log["HOI/s1_pick_lift_ok"] = float(self.ep_reached_s2[ms].float().mean().item())
                    elif s_i == 2:
                        log["HOI/s2_carry_nav_ok"] = float(self.ep_reached_s3[ms].float().mean().item())
                    elif s_i == 3:
                        log["HOI/s3_place_release_ok"] = float(self.task_succeeded[ms].float().mean().item())
            self.extras["log"] = log
            self.reset_idx(reset_ids)

        self._update_nav_and_ref()
        self._compute_observations()
        return self.get_observations(), self.rew_buf, self.reset_buf.to(torch.float32), self.extras
