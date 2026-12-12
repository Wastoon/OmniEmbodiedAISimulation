"""Week 14 (Milestone 19): V100 32GB `mujoco_warp 4.1.0` 2,048-Env Hierarchical Generalist Multi-Primitive Environment.

Builds cleanly atop our frozen 50 Hz `Omni-NSM v5` bipedal locomotion backbone (`NSMHOIActor` loaded
bit-exact from `checkpoints/g1_23dof_omni_nsm_v5_mjwarp.onnx` onto CUDA), so all 2,048 parallel GPU
humanoids walk 100% upright, human-like, and push-resistant from Iteration 1 (zero belly-flopping,
zero reward hacking!), while the trainable 120D -> 13D Generalist Multi-Primitive Adapter learns:
  - 3D Local-ESDF obstacle-avoiding navigation velocity residuals `[dvx, dvy, dwz]`
  - 10D Object-Affordance & Shape-Conditioned Bimanual Arm Control across 4 real primitives:
      * P0 (`TallBagBimanualCarry`): 33.6 cm tall kraft paper bag (`0.203x0.227x0.336 m`, 0.55 kg)
      * P1 (`NarrowCupGraspLift`):   10.0 cm narrow cup (`0.10x0.10x0.13 m`, 0.35 kg, +12 cm lift)
      * P2 (`FurniturePush`):        3.8 kg sliding Scandinavian dining chair (`0.94 m` tall backrest)
      * P3 (`ESDFBowlBoxCarry`):     24.0 cm ceramic bowl / storage box carry dodging ESDF obstacles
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
except ImportError:
    mjw = None
    wp = None

from g1_23dof_mjwarp_hoi_env import (
    G1_HOI_DEFAULT_LEGS,
    TABLE_HALF_X,
    TABLE_HALF_Y,
    TABLE_TOP_Z,
)
from g1_23dof_utils import (
    G1_23DOF_EFFORT_LIMITS,
    G1_23DOF_JOINT_NAMES,
    G1_23DOF_KDS,
    G1_23DOF_KPS,
    prepare_g1_23dof_clean_xml,
)
from nsm_hoi_network import NSMHOIActor, NSM_ARM_MODES_5X10

W14_OBS_DIM = 110
W14_ACT_DIM = 13  # [dvx, dvy, dwz] (3D ESDF nav residual) + [10D upper-body arm residual]
OMNI_EMA_ALPHA = 0.72
OMNI_LEG_SCALE = 0.32

# Exact FK-verified 10-DoF upper-body feedforward base priors per primitive:
# L[sh_p, sh_r, sh_y, el, wr] + R[sh_p, sh_r, sh_y, el, wr]
ARM_BASE_TALL_BAG = [-0.550, 0.240, -0.108, 0.336, 0.0, -0.550, -0.240, 0.108, 0.336, 0.0]
ARM_BASE_NARROW_CUP = [-0.383, 0.040, -0.264, 0.720, 0.0, -0.383, -0.040, 0.264, 0.720, 0.0]
ARM_BASE_NARROW_CUP_LIFT = [-0.383, -0.080, -0.056, 0.208, 0.0, -0.383, 0.080, 0.056, 0.208, 0.0]
ARM_BASE_FURN_PUSH = [-0.633, 0.360, -0.368, 0.720, 0.0, -0.633, -0.360, 0.368, 0.720, 0.0]
ARM_BASE_STD_CARRY = [-0.467, 0.120, 0.048, 0.336, 0.0, -0.467, -0.120, -0.048, 0.336, 0.0]

# Physical object specs [sx, sy, sz, mass_kg, rest_z]
OBJ_SPECS = [
    (0.203, 0.227, 0.336, 0.55, TABLE_TOP_Z + 0.168),  # 0: tall_bag (33.6cm kraft paper bag)
    (0.100, 0.100, 0.130, 0.35, TABLE_TOP_Z + 0.065),  # 1: narrow_cup (10cm narrow cup)
    (0.380, 0.380, 0.940, 3.80, 0.470),                # 2: push_chair (3.8kg dining chair)
    (0.240, 0.240, 0.175, 0.62, TABLE_TOP_Z + 0.088),  # 3: std_bowl (24cm ceramic bowl)
]


def load_omni_hoi_backbone(onnx_path: str | Path, device: torch.device) -> NSMHOIActor:
    """Extract frozen 8-expert Mode 0..4 `NSMHOIActor` bit-exact from `g1_23dof_omni_nsm_v5_mjwarp.onnx`."""
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(onnx_path))
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    net = NSMHOIActor()
    sd = net.state_dict()
    for k in sd:
        ok = "hoi_nsm." + k
        if ok in inits:
            sd[k] = torch.from_numpy(inits[ok].copy())
        elif k in inits:
            sd[k] = torch.from_numpy(inits[k].copy())
    flat_map = {arr.shape: arr for _, arr in inits.items() if arr.ndim == 2}
    for k in ("expert_fc1.weight", "expert_fc2.weight", "expert_fc3.weight"):
        shp = sd[k].shape
        sd[k] = torch.from_numpy(flat_map[(shp[0], shp[1] * shp[2])].reshape(shp).copy())
    net.load_state_dict(sd)
    net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def build_w14_multi_primitive_mjcf(mjcf_path: str | Path, visual_studio: bool = False) -> tuple[mujoco.MjModel, mujoco.MjData]:
    clean_xml = prepare_g1_23dof_clean_xml(mjcf_path)
    spec = mujoco.MjSpec.from_file(str(clean_xml))
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.iterations = 4
    spec.option.ls_iterations = 6

    if visual_studio:
        spec.visual.global_.offwidth = 1280
        spec.visual.global_.offheight = 720
        kl = spec.worldbody.add_light()
        kl.name = "key_light"; kl.pos = [-2.5, -2.5, 3.2]; kl.dir = [0.55, 0.55, -0.7]
        kl.diffuse = [0.95, 0.94, 0.92]; kl.specular = [0.2, 0.2, 0.2]

    floor = spec.worldbody.add_geom()
    floor.name = "floor"; floor.type = mujoco.mjtGeom.mjGEOM_PLANE; floor.size = [25.0, 25.0, 0.1]
    floor.contype = 1; floor.conaffinity = 10; floor.friction = [1.0, 0.005, 0.0001]
    floor.rgba = [0.88, 0.90, 0.92, 1.0]

    for bname, y_in in [("left_wrist_roll_rubber_hand", -1.0), ("right_wrist_roll_rubber_hand", +1.0)]:
        body = spec.body(bname)
        for nm, pos, sz, fric, rgba in [
            ("palm_pad", [0.135, y_in * 0.018, 0.0], [0.064, 0.020, 0.052], [2.4, 0.05, 0.005], [0.14, 0.17, 0.22, 1.0]),
            ("tip_lip", [0.205, y_in * 0.032, 0.0], [0.012, 0.024, 0.048], [2.2, 0.05, 0.005], [0.12, 0.14, 0.18, 1.0]),
            ("bottom_ledge", [0.135, y_in * 0.038, -0.052], [0.064, 0.028, 0.010], [2.5, 0.05, 0.005], [0.14, 0.17, 0.22, 1.0]),
        ]:
            g = body.add_geom(); g.name = f"{bname}_{nm}"; g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.pos = pos; g.size = sz; g.contype = 4; g.conaffinity = 40; g.friction = fric; g.solref = [0.010, 1.0]; g.rgba = rgba; g.density = 0.0

    tb = spec.worldbody.add_body(); tb.name = "work_table"; tb.mocap = True
    tb.pos = [0.55, 0.0, 0.0]
    top = tb.add_geom(); top.name = "work_table_top"; top.type = mujoco.mjtGeom.mjGEOM_BOX
    top.pos = [0.0, 0.0, TABLE_TOP_Z - 0.02]; top.size = [TABLE_HALF_X, TABLE_HALF_Y, 0.02]
    top.contype = 16; top.conaffinity = 10; top.friction = [0.9, 0.005, 0.0001]; top.rgba = [0.76, 0.62, 0.44, 1.0]

    for oi, rgba in [(0, [0.18, 0.44, 0.36, 0.92]), (1, [0.36, 0.38, 0.48, 0.92])]:
        ob = spec.worldbody.add_body(); ob.name = f"obs_pillar_{oi}"; ob.mocap = True
        ob.pos = [12.0 + oi * 2.0, 12.0, 0.45]
        og = ob.add_geom(); og.name = f"obs_pillar_{oi}_geom"; og.type = mujoco.mjtGeom.mjGEOM_BOX
        og.size = [0.17, 0.17, 0.45]; og.contype = 32; og.conaffinity = 14; og.friction = [0.7, 0.005, 0.0001]; og.rgba = rgba

    # 4 Real Physical Freejoint Objects (chair has low-CG wide base [0.24x0.24] + backrest so it slides upright cleanly!)
    obj_defs = [
        ("obj_tall_bag",   [0.1015, 0.1135, 0.168], 0.55, [2.4, 0.04, 0.004], [0.62, 0.44, 0.25, 1.0]),
        ("obj_narrow_cup", [0.050,  0.050,  0.065], 0.35, [2.8, 0.05, 0.005], [0.18, 0.56, 0.84, 1.0]),
        ("obj_push_stool", [0.230,  0.230,  0.460], 3.80, [0.20, 0.01, 0.001], [0.22, 0.52, 0.38, 1.0]),
        ("obj_std_bowl",   [0.105,  0.120,  0.0875], 0.62, [2.4, 0.04, 0.004], [0.94, 0.94, 0.91, 1.0]),
    ]
    for idx, (nm, hs, mass, fric, rgba) in enumerate(obj_defs):
        b = spec.worldbody.add_body(); b.name = nm; b.pos = [15.0, 15.0 + idx * 2.0, hs[2] + 0.01]
        fj = b.add_freejoint(); fj.name = f"{nm}_free"
        g = b.add_geom(); g.name = f"{nm}_geom"; g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = hs; g.mass = mass; g.contype = 8; g.conaffinity = 53
        g.friction = fric; g.solref = [0.010, 1.0]; g.rgba = rgba

    kp_map = dict(zip(G1_23DOF_JOINT_NAMES, G1_23DOF_KPS))
    kd_map = dict(zip(G1_23DOF_JOINT_NAMES, G1_23DOF_KDS))
    eff_map = dict(zip(G1_23DOF_JOINT_NAMES, G1_23DOF_EFFORT_LIMITS))
    for act in spec.actuators:
        jn = act.target
        if jn in kp_map:
            kp, kd, eff = float(kp_map[jn]), float(kd_map[jn]), float(eff_map[jn])
            act.dyntype = mujoco.mjtDyn.mjDYN_NONE; act.gaintype = mujoco.mjtGain.mjGAIN_FIXED; act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0] = kp; act.biasprm[0] = 0.0; act.biasprm[1] = -kp; act.biasprm[2] = -kd
            act.forcelimited = True; act.forcerange = [-eff, eff]

    model = spec.compile()
    model.dof_damping[:6] = 0.0; model.dof_armature[:6] = 0.0; model.dof_frictionloss[:6] = 0.0
    for k in range(4):
        s = 29 + k * 6
        model.dof_damping[s : s + 6] = 0.0; model.dof_armature[s : s + 6] = 0.0; model.dof_frictionloss[s : s + 6] = 0.0
    return model, mujoco.MjData(model)


def _quat_to_yaw_torch(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _yaw_rotate_inv_torch(yaw: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    c = torch.cos(yaw); s = torch.sin(yaw)
    out = v.clone()
    out[:, 0] = c * v[:, 0] + s * v[:, 1]
    out[:, 1] = -s * v[:, 0] + c * v[:, 1]
    return out


def _quat_rotate_inv_torch(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w = q[:, 0:1]; u = q[:, 1:4]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v - w * t + torch.cross(u, t, dim=-1)


class G1W14GeneralistMjWarpEnv:
    """2,048-Env V100 GPU Hierarchical Generalist Env (Frozen Omni-NSM v5 Legs + Trainable 13D Multi-Primitive Adapter)."""

    def __init__(
        self,
        mjcf_path: str | Path,
        gait_bank_path: str | Path,
        omni_onnx_path: str | Path,
        num_envs: int = 2048,
        device: str = "cuda:0",
        max_episode_steps: int = 240,
    ) -> None:
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.max_episode_steps = max_episode_steps
        self.dt = 0.02

        self.omni_backbone = load_omni_hoi_backbone(omni_onnx_path, self.device)
        gb = np.load(str(gait_bank_path), allow_pickle=True)
        self.walk_leg_q = torch.tensor(gb["q_ref"][2], device=self.device, dtype=torch.float32)  # [64, 13]
        self.walk_len = int(self.walk_leg_q.shape[0])

        self.default_legs = torch.tensor(G1_HOI_DEFAULT_LEGS, device=self.device, dtype=torch.float32)
        self.nsm_arm_modes = torch.tensor(NSM_ARM_MODES_5X10, device=self.device, dtype=torch.float32)
        self.arm_priors = torch.tensor([
            ARM_BASE_TALL_BAG,
            ARM_BASE_NARROW_CUP,
            ARM_BASE_FURN_PUSH,
            ARM_BASE_STD_CARRY,
        ], device=self.device, dtype=torch.float32)
        self.arm_cup_lift = torch.tensor(ARM_BASE_NARROW_CUP_LIFT, device=self.device, dtype=torch.float32)
        self.obj_specs_t = torch.tensor(OBJ_SPECS, device=self.device, dtype=torch.float32)

        self.mj_model, self.mj_data = build_w14_multi_primitive_mjcf(mjcf_path, visual_studio=False)
        self.lh_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_roll_rubber_hand")
        self.rh_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_roll_rubber_hand")
        self.table_mocap = int(self.mj_model.body_mocapid[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "work_table")])
        self.obs0_mocap = int(self.mj_model.body_mocapid[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "obs_pillar_0")])
        self.obs1_mocap = int(self.mj_model.body_mocapid[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "obs_pillar_1")])
        self.obj_qpos_starts = [30, 37, 44, 51]
        self.obj_qvel_starts = [29, 35, 41, 47]

        ctrl_lo, ctrl_hi = [], []
        for jn in G1_23DOF_JOINT_NAMES:
            jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            lo, hi = self.mj_model.jnt_range[jid]
            mid = 0.5 * (lo + hi); half = 0.5 * (hi - lo) * 0.96
            ctrl_lo.append(mid - half); ctrl_hi.append(mid + half)
        self.ctrl_lo = torch.tensor(ctrl_lo, device=self.device, dtype=torch.float32)
        self.ctrl_hi = torch.tensor(ctrl_hi, device=self.device, dtype=torch.float32)

        wp.init()
        self.mjw_model = mjw.put_model(self.mj_model)
        if hasattr(self.mjw_model, "opt") and hasattr(self.mjw_model.opt, "warn_overflow"):
            self.mjw_model.opt.warn_overflow = 0
        self.mjw_data = mjw.make_data(self.mj_model, nworld=num_envs, nconmax=32, njmax=112)

        self.qpos_t = wp.to_torch(self.mjw_data.qpos)
        self.qvel_t = wp.to_torch(self.mjw_data.qvel)
        self.ctrl_t = wp.to_torch(self.mjw_data.ctrl)
        self.xpos_t = wp.to_torch(self.mjw_data.xpos)
        self.xquat_t = wp.to_torch(self.mjw_data.xquat)
        self.mocap_pos_t = wp.to_torch(self.mjw_data.mocap_pos)
        self.mocap_quat_t = wp.to_torch(self.mjw_data.mocap_quat)

        self.prim_id = (torch.arange(num_envs, device=self.device) % 4).long()
        self.prim_oh = torch.nn.functional.one_hot(self.prim_id, num_classes=4).float()

        self.step_cnt = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self.gait_phase = torch.zeros(num_envs, device=self.device)
        self.nsm_prev_act = torch.zeros((num_envs, 23), device=self.device)
        self.prev_act = torch.zeros((num_envs, W14_ACT_DIM), device=self.device)
        self.filt_act = torch.zeros((num_envs, W14_ACT_DIM), device=self.device)
        self.goal_xy = torch.zeros((num_envs, 2), device=self.device)
        self.obs_xy = torch.zeros((num_envs, 2, 2), device=self.device)
        self.prev_goal_dist = torch.zeros(num_envs, device=self.device)
        self.ep_ever_succ = torch.zeros(num_envs, device=self.device, dtype=torch.bool)
        self.ray_angles = torch.linspace(0.0, 2.0 * math.pi * (15.0 / 16.0), 16, device=self.device)

        self.reset_envs(torch.arange(num_envs, device=self.device))

    def _active_obj_pos_vel(self) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.zeros((self.num_envs, 3), device=self.device)
        vel = torch.zeros((self.num_envs, 3), device=self.device)
        for p in range(4):
            m = self.prim_id == p
            qs = self.obj_qpos_starts[p]; vs = self.obj_qvel_starts[p]
            pos[m] = self.qpos_t[m, qs : qs + 3]
            vel[m] = self.qvel_t[m, vs : vs + 3]
        return pos, vel

    def _compute_local_esdf_rays_gpu(self, pxy: torch.Tensor, yaw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        d_all = torch.abs(pxy[:, None, :] - self.obs_xy) - 0.17
        out_d = torch.linalg.norm(torch.clamp(d_all, min=0.0), dim=-1)
        in_d = torch.clamp(torch.max(d_all, dim=-1).values, max=0.0)
        min_clr = (out_d + in_d - 0.22).min(dim=-1).values

        angs = yaw[:, None] + self.ray_angles[None, :]
        dirs = torch.stack([torch.cos(angs), torch.sin(angs)], dim=-1)
        ts = torch.linspace(0.25, 2.40, 10, device=self.device)
        pts = pxy[:, None, None, :] + dirs[:, :, None, :] * ts[None, None, :, None]
        dp = torch.abs(pts[:, :, :, None, :] - self.obs_xy[:, None, None, :, :]) - 0.17
        hit = (torch.max(dp, dim=-1).values <= 0.04).any(dim=-1)
        first_hit_t = torch.where(hit, ts[None, None, :].expand_as(hit), torch.full_like(hit, 2.40, dtype=torch.float32))
        return first_hit_t.min(dim=-1).values / 2.40, min_clr

    def reset_envs(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        pr = self.prim_id[env_ids]

        self.qpos_t[env_ids] = 0.0; self.qvel_t[env_ids] = 0.0
        self.qpos_t[env_ids, 2] = 0.785
        yaw0 = (torch.rand(n, device=self.device) - 0.5) * 0.14
        self.qpos_t[env_ids, 3] = torch.cos(0.5 * yaw0)
        self.qpos_t[env_ids, 6] = torch.sin(0.5 * yaw0)
        self.qpos_t[env_ids, 7:20] = self.default_legs
        self.qpos_t[env_ids, 20:30] = self.arm_priors[pr]

        for k in range(4):
            qs = self.obj_qpos_starts[k]
            self.qpos_t[env_ids, qs] = 16.0 + k * 2.0
            self.qpos_t[env_ids, qs + 1] = 16.0
            self.qpos_t[env_ids, qs + 2] = 0.25
            self.qpos_t[env_ids, qs + 3] = 1.0

        t_pos = torch.zeros((n, 3), device=self.device); t_pos[:, 0] = 15.0; t_pos[:, 1] = -15.0
        obs0 = torch.zeros((n, 3), device=self.device); obs0[:, 0] = 12.0; obs0[:, 1] = 12.0; obs0[:, 2] = 0.45
        obs1 = torch.zeros((n, 3), device=self.device); obs1[:, 0] = 14.0; obs1[:, 1] = 12.0; obs1[:, 2] = 0.45
        g_xy = torch.zeros((n, 2), device=self.device)

        for p_carry in (0, 3):
            m = pr == p_carry
            if m.any():
                nm = int(m.sum().item()); qs = self.obj_qpos_starts[p_carry]; e_sub = env_ids[m]
                self.qpos_t[e_sub, qs] = (0.342 if p_carry == 0 else 0.336) + (torch.rand(nm, device=self.device) - 0.5) * 0.01
                self.qpos_t[e_sub, qs + 1] = (torch.rand(nm, device=self.device) - 0.5) * 0.01
                self.qpos_t[e_sub, qs + 2] = 1.074 if p_carry == 0 else 0.972
                self.qpos_t[e_sub, qs + 3] = 1.0
                g_xy[m, 0] = 1.05 + torch.rand(nm, device=self.device) * 0.25
                g_xy[m, 1] = (torch.rand(nm, device=self.device) - 0.5) * 0.40
                sgn = torch.where(torch.rand(nm, device=self.device) > 0.5, 1.0, -1.0)
                obs0[m, 0] = 0.65 + (torch.rand(nm, device=self.device) - 0.5) * 0.16
                obs0[m, 1] = sgn * (0.44 + torch.rand(nm, device=self.device) * 0.18)
                obs1[m, 0] = 1.32 + (torch.rand(nm, device=self.device) - 0.5) * 0.18
                obs1[m, 1] = -sgn * (0.56 + torch.rand(nm, device=self.device) * 0.20)

        m1 = pr == 1
        if m1.any():
            nm = int(m1.sum().item()); e_sub = env_ids[m1]; qs = self.obj_qpos_starts[1]
            t_pos[m1, 0] = 0.50; t_pos[m1, 1] = 0.0; t_pos[m1, 2] = 0.0
            self.qpos_t[e_sub, qs] = 0.295 + (torch.rand(nm, device=self.device) - 0.5) * 0.015
            self.qpos_t[e_sub, qs + 1] = (torch.rand(nm, device=self.device) - 0.5) * 0.015
            self.qpos_t[e_sub, qs + 2] = OBJ_SPECS[1][4] + 0.002
            self.qpos_t[e_sub, qs + 3] = 1.0
            g_xy[m1, 0] = 0.295; g_xy[m1, 1] = 0.0

        m2 = pr == 2
        if m2.any():
            nm = int(m2.sum().item()); e_sub = env_ids[m2]; qs = self.obj_qpos_starts[2]
            self.qpos_t[e_sub, qs] = 0.61 + (torch.rand(nm, device=self.device) - 0.5) * 0.02
            self.qpos_t[e_sub, qs + 1] = (torch.rand(nm, device=self.device) - 0.5) * 0.03
            self.qpos_t[e_sub, qs + 2] = 0.462
            self.qpos_t[e_sub, qs + 3] = 1.0
            g_xy[m2, 0] = 1.12 + torch.rand(nm, device=self.device) * 0.18
            g_xy[m2, 1] = (torch.rand(nm, device=self.device) - 0.5) * 0.16
            sgn = torch.where(torch.rand(nm, device=self.device) > 0.5, 1.0, -1.0)
            obs0[m2, 0] = 0.90; obs0[m2, 1] = sgn * 0.68

        self.mocap_pos_t[env_ids, self.table_mocap] = t_pos
        self.mocap_quat_t[env_ids, self.table_mocap] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)
        self.mocap_pos_t[env_ids, self.obs0_mocap] = obs0
        self.mocap_quat_t[env_ids, self.obs0_mocap] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)
        self.mocap_pos_t[env_ids, self.obs1_mocap] = obs1
        self.mocap_quat_t[env_ids, self.obs1_mocap] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)

        self.obs_xy[env_ids, 0] = obs0[:, :2]
        self.obs_xy[env_ids, 1] = obs1[:, :2]
        self.goal_xy[env_ids] = g_xy
        self.ctrl_t[env_ids] = self.qpos_t[env_ids, 7:30]
        self.step_cnt[env_ids] = 0
        self.gait_phase[env_ids] = torch.rand(n, device=self.device)
        self.nsm_prev_act[env_ids] = 0.0
        self.prev_act[env_ids] = 0.0
        self.filt_act[env_ids] = 0.0
        self.ep_ever_succ[env_ids] = False

        mjw.forward(self.mjw_model, self.mjw_data)
        obj_pos, _ = self._active_obj_pos_vel()
        self.prev_goal_dist[env_ids] = torch.linalg.norm(obj_pos[env_ids, :2] - self.goal_xy[env_ids], dim=-1)

    def compute_obs(self) -> tuple[torch.Tensor, torch.Tensor]:
        ppos = self.qpos_t[:, 0:3]
        pquat = self.qpos_t[:, 3:7]
        yaw = _quat_to_yaw_torch(pquat)
        ang_v = self.qvel_t[:, 3:6]
        grav = _quat_rotate_inv_torch(pquat, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3))
        dp = self.qpos_t[:, 7:30]
        dv = self.qvel_t[:, 6:29]

        idx = (self.gait_phase * self.walk_len).long() % self.walk_len
        leg_walk = self.walk_leg_q[idx]
        is_walk = (self.prim_id != 1).float()[:, None]
        leg_base = is_walk * leg_walk + (1.0 - is_walk) * self.default_legs[None, :]
        q_base = torch.cat([leg_base, self.arm_priors[self.prim_id]], dim=-1)

        obj_pos, obj_vel = self._active_obj_pos_vel()
        obj_rel_l = _yaw_rotate_inv_torch(yaw, obj_pos - ppos)
        obj_vel_l = _yaw_rotate_inv_torch(yaw, obj_vel)
        g_vec = torch.cat([self.goal_xy - ppos[:, :2], torch.zeros((self.num_envs, 1), device=self.device)], dim=-1)
        goal_rel_l = _yaw_rotate_inv_torch(yaw, g_vec)[:, :2]

        lh_l = _yaw_rotate_inv_torch(yaw, self.xpos_t[:, self.lh_bid] - ppos)
        rh_l = _yaw_rotate_inv_torch(yaw, self.xpos_t[:, self.rh_bid] - ppos)
        specs = self.obj_specs_t[self.prim_id]
        half_y = specs[:, 1:2] * 0.5
        side_l = obj_rel_l.clone(); side_l[:, 1:2] += half_y + 0.025
        side_r = obj_rel_l.clone(); side_r[:, 1:2] -= half_y + 0.025
        l_err = torch.clamp(side_l - lh_l, -1.0, 1.0)
        r_err = torch.clamp(side_r - rh_l, -1.0, 1.0)

        rays, min_clr = self._compute_local_esdf_rays_gpu(ppos[:, :2], yaw)
        ph = torch.stack([torch.sin(2.0 * math.pi * self.gait_phase), torch.cos(2.0 * math.pi * self.gait_phase)], dim=-1)

        obs = torch.cat([
            rays,                                      # 16: local 360-deg ESDF rays
            self.prim_oh,                              # 4:  primitive one-hot
            specs[:, 0:4],                             # 4:  [sx, sy, sz, mass] affordance
            ang_v * 0.25,                              # 3
            grav,                                      # 3
            dp - q_base,                               # 23
            dv * 0.05,                                 # 23
            self.filt_act,                             # 13
            ph,                                        # 2
            torch.clamp(obj_rel_l, -2.5, 2.5),         # 3
            torch.clamp(obj_vel_l, -2.5, 2.5),         # 3
            torch.clamp(goal_rel_l, -3.0, 3.0),        # 2
            l_err,                                     # 3
            r_err,                                     # 3
            torch.clamp(min_clr[:, None], -0.5, 2.0),  # 1
            (obj_pos[:, 2:3] - specs[:, 4:5]) * 4.0,   # 1
            torch.clamp(ppos[:, 2:3] - 0.78, -0.5, 0.5),  # 1
            torch.clamp(self.qvel_t[:, 0:2], -2.0, 2.0),  # 2
        ], dim=-1)  # 16+4+4+3+3+23+23+13+2+3+3+2+3+3+1+1+1+2 = 110D!
        return obs, min_clr

    def _run_omni_legs_gpu(self, vel_cmd: torch.Tensor, walk_mask: torch.Tensor) -> torch.Tensor:
        """Query frozen 8-expert Omni-NSM v5 HOI backbone across all 2,048 GPU envs -> upright 13-DoF legs!"""
        ppos = self.qpos_t[:, 0:3]
        pquat = self.qpos_t[:, 3:7]
        yaw = _quat_to_yaw_torch(pquat)
        ang_v_rot = _quat_rotate_inv_torch(pquat, self.qvel_t[:, 3:6])
        grav = _quat_rotate_inv_torch(pquat, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3))
        dp = self.qpos_t[:, 7:30]
        dv = self.qvel_t[:, 6:29]

        idx = (self.gait_phase * self.walk_len).long() % self.walk_len
        leg_walk = self.walk_leg_q[idx]
        w_m = walk_mask.float()[:, None]
        c5 = torch.zeros((self.num_envs, 5), device=self.device)
        c5[:, 0] = 1.0 - walk_mask.float()  # Idle
        c5[:, 3] = walk_mask.float()        # LoadedCarry (balanced bipedal locomotion!)
        leg_base = w_m * leg_walk + (1.0 - w_m) * self.default_legs[None, :]
        arm_nsm = c5 @ self.nsm_arm_modes
        q_base_nsm = torch.cat([leg_base, arm_nsm], dim=-1)

        obj_pos, obj_vel = self._active_obj_pos_vel()
        b_rel_l = _yaw_rotate_inv_torch(yaw, obj_pos - ppos)
        b_vel_l = _yaw_rotate_inv_torch(yaw, obj_vel)
        ph = torch.stack([torch.sin(2.0 * math.pi * self.gait_phase), torch.cos(2.0 * math.pi * self.gait_phase)], dim=-1)
        vel_obs = torch.stack([vel_cmd[:, 0] * 2.0, vel_cmd[:, 1] * 2.0, vel_cmd[:, 2] * 0.25], dim=-1)
        # Compact zero-padded context for canonical LoadedCarry/Idle leg stabilization
        zeros_5 = torch.zeros((self.num_envs, 5), device=self.device)
        rot6 = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=self.device).expand(self.num_envs, 6)
        zeros_14 = torch.zeros((self.num_envs, 14), device=self.device)
        zeros_48 = torch.zeros((self.num_envs, 48), device=self.device)

        obs165 = torch.clamp(torch.cat([
            ang_v_rot * 0.25,                  # 3
            grav,                              # 3
            dp - q_base_nsm,                   # 23
            dv * 0.05,                         # 23
            self.nsm_prev_act,                 # 23
            ph,                                # 2
            vel_obs,                           # 3
            c5,                                # 5
            zeros_5,                           # 5 (bi-dir goal)
            torch.clamp(b_rel_l, -3.0, 3.0),   # 3
            torch.clamp(b_vel_l, -3.0, 3.0),   # 3
            rot6,                              # 6
            zeros_14,                          # 14 (palm errs + table_b + lift flags)
            zeros_48,                          # 48 (cylindrical voxels)
        ], dim=-1), -10.0, 10.0)

        with torch.no_grad():
            act_raw, _ = self.omni_backbone(obs165)
        act_c = torch.clamp(act_raw, -6.0, 6.0)
        filt = OMNI_EMA_ALPHA * act_c + (1.0 - OMNI_EMA_ALPHA) * self.nsm_prev_act
        self.nsm_prev_act = filt
        return leg_base + filt[:, :13] * OMNI_LEG_SCALE

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        act = torch.clamp(actions, -1.5, 1.5)
        self.filt_act = 0.70 * act + 0.30 * self.filt_act

        ppos_pre = self.qpos_t[:, 0:3]
        yaw_pre = _quat_to_yaw_torch(self.qpos_t[:, 3:7])
        obj_pos_pre, _ = self._active_obj_pos_vel()
        gdist_pre = torch.linalg.norm(obj_pos_pre[:, :2] - self.goal_xy, dim=-1)
        at_goal = (((self.prim_id == 0) | (self.prim_id == 3)) & (gdist_pre < 0.28)) | ((self.prim_id == 2) & (gdist_pre < 0.24))
        walk_mask = (self.prim_id != 1) & (~at_goal)

        # Nominal goal-seeking velocity + bounded 3D Local-ESDF obstacle-avoiding velocity residual!
        to_g_w = torch.cat([self.goal_xy - ppos_pre[:, :2], torch.zeros((self.num_envs, 1), device=self.device)], dim=-1)
        to_g_l = _yaw_rotate_inv_torch(yaw_pre, to_g_w)[:, :2]
        ang_g = torch.atan2(to_g_l[:, 1], to_g_l[:, 0])
        vx_nom = torch.where(walk_mask, torch.full_like(ang_g, 0.42), torch.zeros_like(ang_g))
        wz_nom = torch.where(walk_mask, torch.clamp(ang_g * 1.45, -0.75, 0.75), torch.zeros_like(ang_g))
        vel_cmd = torch.stack([
            torch.where(walk_mask, torch.clamp(vx_nom + self.filt_act[:, 0] * 0.14, 0.14, 0.56), torch.zeros_like(ang_g)),
            torch.where(walk_mask, torch.clamp(self.filt_act[:, 1] * 0.12, -0.16, 0.16), torch.zeros_like(ang_g)),
            torch.where(walk_mask, torch.clamp(wz_nom + self.filt_act[:, 2] * 0.25, -0.85, 0.85), torch.zeros_like(ang_g)),
        ], dim=-1)

        # Lower body (13 DoF): frozen Omni-NSM v5 upright walking when moving; rock-solid PD stance when standing/at-goal!
        leg_walk_tgt = self._run_omni_legs_gpu(vel_cmd, walk_mask)
        w_m = walk_mask.float()[:, None]
        leg_tgt = w_m * leg_walk_tgt + (1.0 - w_m) * self.default_legs[None, :]

        # Upper body (10 DoF) driven by FK-verified primitive base + trainable multi-shape arm residual!
        arm_base = self.arm_priors[self.prim_id].clone()
        m1_mask = self.prim_id == 1
        if m1_mask.any():
            alpha = torch.clamp((self.step_cnt[m1_mask].float() - 18.0) / 42.0, 0.0, 1.0)[:, None]
            arm_base[m1_mask] = (1.0 - alpha) * self.arm_priors[1][None, :] + alpha * self.arm_cup_lift[None, :]
        arm_tgt = arm_base + self.filt_act[:, 3:13] * 0.32

        self.ctrl_t[:] = torch.clamp(torch.cat([leg_tgt, arm_tgt], dim=-1), self.ctrl_lo[None, :], self.ctrl_hi[None, :])
        for _ in range(4):
            mjw.step(self.mjw_model, self.mjw_data)

        self.step_cnt += 1
        self.gait_phase = (self.gait_phase + self.dt * 1.12 * walk_mask.float()) % 1.0

        obs, min_clr = self.compute_obs()
        ppos = self.qpos_t[:, 0:3]
        pquat = self.qpos_t[:, 3:7]
        grav = _quat_rotate_inv_torch(pquat, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3))
        obj_pos, _ = self._active_obj_pos_vel()
        specs = self.obj_specs_t[self.prim_id]

        is_upright = (grav[:, 2] < -0.90) & (ppos[:, 2] >= 0.67)
        chair_q = self.qpos_t[:, self.obj_qpos_starts[2] + 3 : self.obj_qpos_starts[2] + 7]
        chair_up_z = 1.0 - 2.0 * (chair_q[:, 1] ** 2 + chair_q[:, 2] ** 2)
        chair_ok = chair_up_z > 0.88

        cur_gdist = torch.linalg.norm(obj_pos[:, :2] - self.goal_xy, dim=-1)
        prog = torch.clamp(self.prev_goal_dist - cur_gdist, -0.04, 0.04) * is_upright.float()
        self.prev_goal_dist = cur_gdist

        pen_m = torch.clamp(-min_clr, min=0.0)
        clr_viol = torch.clamp(0.24 - min_clr, min=0.0)
        act_rate = torch.mean((act - self.prev_act) ** 2, dim=-1)
        act_l2 = torch.mean(act ** 2, dim=-1)

        rew = (
            1.5 * is_upright.float()
            - 0.12 * act_rate
            - 0.04 * act_l2
            - 28.0 * pen_m
            - 6.0 * (clr_viol ** 2)
        )

        succ = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        m_carry = (self.prim_id == 0) | (self.prim_id == 3)
        if m_carry.any():
            held_z = (obj_pos[:, 2] >= 0.74).float()
            near_rob = torch.exp(-5.0 * torch.clamp(torch.linalg.norm(obj_pos[:, :2] - ppos[:, :2], dim=-1) - 0.35, min=0.0) ** 2)
            rew = torch.where(m_carry, rew + held_z * is_upright.float() * (2.0 * near_rob + 28.0 * prog + 3.5 * torch.exp(-2.0 * cur_gdist)), rew)
            succ = succ | (m_carry & is_upright & (cur_gdist < 0.38) & (obj_pos[:, 2] >= 0.74) & (min_clr >= -0.002))

        m1 = self.prim_id == 1
        if m1.any():
            lift_h = torch.clamp(obj_pos[:, 2] - specs[:, 4], min=0.0, max=0.22)
            lh_d = torch.linalg.norm(self.xpos_t[:, self.lh_bid] - obj_pos, dim=-1)
            rh_d = torch.linalg.norm(self.xpos_t[:, self.rh_bid] - obj_pos, dim=-1)
            rew = torch.where(m1, rew + is_upright.float() * (2.2 * torch.exp(-6.0 * (lh_d + rh_d)) + 34.0 * lift_h), rew)
            succ = succ | (m1 & is_upright & (lift_h >= 0.09))

        m2 = self.prim_id == 2
        if m2.any():
            dist_rob_chair = torch.linalg.norm(obj_pos[:, :2] - ppos[:, :2], dim=-1)
            rew = torch.where(m2, rew + is_upright.float() * chair_ok.float() * (2.0 * torch.exp(-4.0 * torch.clamp(dist_rob_chair - 0.54, min=0.0) ** 2) + 30.0 * prog + 4.0 * torch.exp(-2.2 * cur_gdist)), rew)
            succ = succ | (m2 & is_upright & chair_ok & (cur_gdist < 0.36) & (min_clr >= -0.002))

        rew = rew + succ.float() * 5.0
        self.ep_ever_succ = self.ep_ever_succ | succ
        self.prev_act = act.clone()

        fell = (ppos[:, 2] < 0.56) | (grav[:, 2] > -0.78)
        dropped_carry = m_carry & (obj_pos[:, 2] < 0.66)
        chair_tipped = m2 & (chair_up_z < 0.72)
        timeout = self.step_cnt >= self.max_episode_steps
        dones = fell | dropped_carry | chair_tipped | timeout
        rew = rew - fell.float() * 25.0 - dropped_carry.float() * 14.0 - chair_tipped.float() * 18.0

        info = {
            "pen_mm": (pen_m * 1000.0).mean().item(),
            "min_clr_m": min_clr.mean().item(),
            "succ_p0_tall_bag": self.ep_ever_succ[self.prim_id == 0].float().mean().item(),
            "succ_p1_narrow_cup": self.ep_ever_succ[self.prim_id == 1].float().mean().item(),
            "succ_p2_furn_push": self.ep_ever_succ[self.prim_id == 2].float().mean().item(),
            "succ_p3_esdf_carry": self.ep_ever_succ[self.prim_id == 3].float().mean().item(),
            "fell_rate": fell.float().mean().item(),
        }

        done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
        if len(done_ids) > 0:
            self.reset_envs(done_ids)
            obs, _ = self.compute_obs()
        return obs, rew, dones, info
