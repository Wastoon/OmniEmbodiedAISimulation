"""Mac Native MuJoCo 4.1.0 Exact Sim2Sim Verification & 3D Loco-Manipulation Renderer.

Loads the bit-identical Unitree G1 23-DoF + physical 1.0 kg dual-hand payload MjSpec
and the V100 mujoco_warp-trained ONNX policy (g1_23dof_locomanip_mjwarp.onnx).

Verifies:
  1) 14-second Multi-Phase Choreography Showcase + 3x +/-40 N Lateral Pelvis Pushes
     (Low Carry -> High Chest Carry -> Extended Forward Delivery -> Brisk Cruise Carry)
  2) Zero-Push Matched Choreography for exact cross-engine gap vs V100 mujoco_warp 4.1.0
  3) 10-Trial Randomized Whole-Body Command Sweep (vx, vy, wz, ee_x, ee_z + mid-walk switch)

Produces:
  - g1_23dof_mjwarp_locomanip_showcase.mp4 & .gif
  - g1_23dof_mjwarp_locomanip_filmstrip.png (2x3 keyframe strip)
  - g1_23dof_mjwarp_locomanip_telemetry.png (4-panel telemetry chart)
  - summary.json (merged V100 1,024-world + Mac choreography + 10-trial + cross-engine delta)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
for cand in [SCRIPT_DIR, SCRIPT_DIR.parent]:
    if str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from g1_23dof_utils import (
    G1_23DOF_DEFAULT_ANGLES,
    G1_23DOF_EFFORT_LIMITS,
    G1_23DOF_JOINT_NAMES,
    G1_23DOF_KDS,
    G1_23DOF_KPS,
    prepare_g1_23dof_clean_xml,
)

PALM_OFFSET_LOCAL = (0.12, 0.0, 0.0)
PAYLOAD_MASS_PER_HAND_KG = 0.50
EE_TARGET_Y_HALF = 0.16
EE_X_NOMINAL = 0.31
EE_Z_NOMINAL = 0.08

G1_LOCOMANIP_DEFAULT_ANGLES = G1_23DOF_DEFAULT_ANGLES.copy()
G1_LOCOMANIP_DEFAULT_ANGLES[13:18] = np.array([-0.45, 0.15, 0.00, 0.55, 0.00], dtype=np.float32)
G1_LOCOMANIP_DEFAULT_ANGLES[18:23] = np.array([-0.45, -0.15, 0.00, 0.55, 0.00], dtype=np.float32)
G1_LOCOMANIP_ACTION_SCALE = np.array([0.25] * 13 + [0.50] * 10, dtype=np.float32)


def choreography_command_at(t: float) -> tuple[float, float, float, float, float, str]:
    """Deterministic 4-phase 14-second choreography matching V100 evaluation."""
    phases = [
        (0.0, 0.60, 0.0, 0.0, 0.25, -0.05, "PHASE 1: WALK + LOW CARRY"),
        (3.5, 0.65, 0.0, 0.0, 0.32, 0.18, "PHASE 2: HIGH CHEST CARRY"),
        (7.5, 0.55, 0.0, 0.0, 0.39, 0.14, "PHASE 3: EXTENDED DELIVERY"),
        (11.0, 0.75, 0.0, 0.0, 0.29, 0.06, "PHASE 4: BRISK CRUISE CARRY"),
    ]
    ramp = 0.40
    idx = 0
    for i, p in enumerate(phases):
        if t >= p[0]:
            idx = i
    cur = phases[idx]
    if idx > 0 and (t - cur[0]) < ramp:
        prev = phases[idx - 1]
        alpha = (t - cur[0]) / ramp
        vals = [prev[j] + alpha * (cur[j] - prev[j]) for j in range(1, 6)]
        return vals[0], vals[1], vals[2], vals[3], vals[4], cur[6]
    return cur[1], cur[2], cur[3], cur[4], cur[5], cur[6]


def quat_rotate_inv_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qw = q[0]
    qv = -q[1:4]
    return v * (2.0 * qw * qw - 1.0) + np.cross(qv, v) * qw * 2.0 + qv * np.dot(qv, v) * 2.0


def quat_rotate_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qw = q[0]
    qv = q[1:4]
    return v * (2.0 * qw * qw - 1.0) + np.cross(qv, v) * qw * 2.0 + qv * np.dot(qv, v) * 2.0


def rotmat_to_quat_np(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 proper rotation matrix to MuJoCo (w, x, y, z) unit quaternion."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / max(1e-12, float(np.linalg.norm(q)))


def build_locomanip_mac_model(
    mjcf_path: str | Path,
    with_visual_props: bool = True,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile bit-identical G1 23-DoF + physical 1.0 kg dual-hand payload + studio visuals."""
    clean_xml = prepare_g1_23dof_clean_xml(mjcf_path)
    spec = mujoco.MjSpec.from_file(str(clean_xml))
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    # Studio lighting & high-res offscreen renderer
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.headlight.ambient = [0.46, 0.46, 0.50]
    spec.visual.headlight.diffuse = [0.68, 0.68, 0.72]

    l1 = spec.worldbody.add_light()
    l1.pos = [4.0, -4.5, 7.0]
    l1.dir = [-0.2, 0.45, -1.0]
    l1.diffuse = [0.95, 0.95, 0.96]
    l1.specular = [0.35, 0.35, 0.35]

    l2 = spec.worldbody.add_light()
    l2.pos = [3.0, 5.5, 5.5]
    l2.dir = [0.1, -0.5, -1.0]
    l2.diffuse = [0.55, 0.62, 0.72]

    # Studio skybox gradient + checkerboard laboratory floor
    sky = spec.add_texture()
    sky.name = "studio_sky"
    sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    sky.rgb1 = [0.16, 0.22, 0.32]
    sky.rgb2 = [0.05, 0.08, 0.14]
    sky.width = 512
    sky.height = 512

    tex = spec.add_texture()
    tex.name = "grid_tex"
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.rgb1 = [0.19, 0.23, 0.30]
    tex.rgb2 = [0.26, 0.31, 0.39]
    tex.width = 512
    tex.height = 512
    mat = spec.add_material()
    mat.name = "grid_mat"
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid_tex"
    mat.texrepeat = [40.0, 40.0]

    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [60.0, 60.0, 0.1]
    floor.material = "grid_mat"
    floor.contype = 1
    floor.conaffinity = 2
    floor.friction = [1.0, 0.005, 0.0001]

    # Distance marker stripes along x-axis every 2 meters (visual-only)
    if with_visual_props:
        for mx in range(0, 14, 2):
            mgeom = spec.worldbody.add_geom()
            mgeom.name = f"lane_mark_{mx}"
            mgeom.type = mujoco.mjtGeom.mjGEOM_BOX
            mgeom.pos = [float(mx), 0.0, 0.0015]
            mgeom.size = [0.03, 1.4, 0.0015]
            mgeom.contype = 0
            mgeom.conaffinity = 0
            mgeom.rgba = [0.35, 0.72, 0.95, 0.55]

    # Physical 0.50 kg palm load bodies (bit-identical to V100 mujoco_warp!)
    for body in spec.bodies:
        if body.name == "left_wrist_roll_rubber_hand":
            cb = body.add_body()
            cb.name = "left_palm_load"
            cb.pos = list(PALM_OFFSET_LOCAL)
            cb.mass = float(PAYLOAD_MASS_PER_HAND_KG)
            cb.inertia = [0.002, 0.002, 0.002]
            cb.explicitinertial = True
            if with_visual_props:
                g = cb.add_geom()
                g.name = "left_palm_dot"
                g.type = mujoco.mjtGeom.mjGEOM_SPHERE
                g.size = [0.022, 0.0, 0.0]
                g.density = 0.0
                g.contype = 0
                g.conaffinity = 0
                g.rgba = [0.15, 0.95, 0.55, 0.95]
        elif body.name == "right_wrist_roll_rubber_hand":
            cb = body.add_body()
            cb.name = "right_palm_load"
            cb.pos = list(PALM_OFFSET_LOCAL)
            cb.mass = float(PAYLOAD_MASS_PER_HAND_KG)
            cb.inertia = [0.002, 0.002, 0.002]
            cb.explicitinertial = True
            if with_visual_props:
                g = cb.add_geom()
                g.name = "right_palm_dot"
                g.type = mujoco.mjtGeom.mjGEOM_SPHERE
                g.size = [0.022, 0.0, 0.0]
                g.density = 0.0
                g.contype = 0
                g.conaffinity = 0
                g.rgba = [0.15, 0.95, 0.55, 0.95]

    # Visual-only mocap bodies (contype=0, zero physics perturbation!)
    if with_visual_props:
        # Carried 1.0 kg Logistics Parcel Box between both palms
        parcel = spec.worldbody.add_body()
        parcel.name = "carried_parcel"
        parcel.mocap = True
        parcel.pos = [0.32, 0.0, 0.90]
        box_main = parcel.add_geom()
        box_main.name = "parcel_body"
        box_main.type = mujoco.mjtGeom.mjGEOM_BOX
        box_main.size = [0.095, 0.140, 0.075]  # 19cm x 28cm x 15cm crisp logistics crate
        box_main.contype = 0
        box_main.conaffinity = 0
        box_main.rgba = [0.92, 0.56, 0.16, 0.96]  # Vivid logistics amber-orange

        strap1 = parcel.add_geom()
        strap1.name = "parcel_strap_x"
        strap1.type = mujoco.mjtGeom.mjGEOM_BOX
        strap1.size = [0.098, 0.022, 0.078]
        strap1.contype = 0
        strap1.conaffinity = 0
        strap1.rgba = [0.14, 0.18, 0.24, 1.0]

        label = parcel.add_geom()
        label.name = "parcel_label"
        label.type = mujoco.mjtGeom.mjGEOM_BOX
        label.pos = [0.0, 0.0, 0.076]
        label.size = [0.055, 0.075, 0.002]
        label.contype = 0
        label.conaffinity = 0
        label.rgba = [0.95, 0.97, 1.0, 1.0]

        # Live 3D Target Markers (left & right commanded palm spheres + center crosshair bar)
        for side_name in ("target_left_marker", "target_right_marker"):
            tb = spec.worldbody.add_body()
            tb.name = side_name
            tb.mocap = True
            tb.pos = [0.32, 0.16 if "left" in side_name else -0.16, 0.90]
            tg = tb.add_geom()
            tg.name = f"{side_name}_geom"
            tg.type = mujoco.mjtGeom.mjGEOM_SPHERE
            tg.size = [0.036, 0.0, 0.0]
            tg.contype = 0
            tg.conaffinity = 0
            tg.rgba = [0.08, 0.85, 1.0, 0.48]

        # Lateral Push Force Indicator (hidden underground when inactive)
        pb = spec.worldbody.add_body()
        pb.name = "push_indicator"
        pb.mocap = True
        pb.pos = [0.0, 0.0, -5.0]
        pg = pb.add_geom()
        pg.name = "push_arrow"
        pg.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        pg.fromto = [0.0, -0.18, 0.0, 0.0, 0.18, 0.0]
        pg.size = [0.032, 0.0, 0.0]
        pg.contype = 0
        pg.conaffinity = 0
        pg.rgba = [0.96, 0.18, 0.22, 0.92]

    # Exact PD actuators matching V100 mujoco_warp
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
    model.dof_damping[:6] = 0.0
    model.dof_armature[:6] = 0.0
    model.dof_frictionloss[:6] = 0.0

    data = mujoco.MjData(model)
    reset_mac_state(model, data)
    return model, data


def reset_mac_state(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_resetData(model, data)
    qpos_idx = [
        model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
        for n in G1_23DOF_JOINT_NAMES
    ]
    data.qpos[0:3] = [0.0, 0.0, 0.79]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for i, a in enumerate(qpos_idx):
        data.qpos[a] = float(G1_LOCOMANIP_DEFAULT_ANGLES[i])
    data.qvel[:] = 0.0
    data.xfrc_applied[:] = 0.0
    data.ctrl[:] = G1_LOCOMANIP_DEFAULT_ANGLES
    mujoco.mj_forward(model, data)


def build_obs_np(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cmd5: np.ndarray,
    last_actions: np.ndarray,
    phase: float,
    torso_bid: int,
    left_palm_bid: int,
    right_palm_bid: int,
) -> tuple[np.ndarray, dict[str, np.ndarray | float]]:
    base_quat = data.qpos[3:7].copy()
    base_lin_vel = quat_rotate_inv_np(base_quat, data.qvel[0:3])
    base_ang_vel = data.qvel[3:6].copy()
    proj_grav = quat_rotate_inv_np(base_quat, np.array([0.0, 0.0, -1.0], dtype=np.float64))
    dof_pos = data.qpos[7:30].copy()
    dof_vel = data.qvel[6:29].copy()

    torso_pos = data.xpos[torso_bid].copy()
    torso_quat = data.xquat[torso_bid].copy()
    lp_torso = quat_rotate_inv_np(torso_quat, data.xpos[left_palm_bid] - torso_pos)
    rp_torso = quat_rotate_inv_np(torso_quat, data.xpos[right_palm_bid] - torso_pos)

    lt_torso = np.array([cmd5[3], EE_TARGET_Y_HALF, cmd5[4]], dtype=np.float64)
    rt_torso = np.array([cmd5[3], -EE_TARGET_Y_HALF, cmd5[4]], dtype=np.float64)
    ee_err_l = lp_torso - lt_torso
    ee_err_r = rp_torso - rt_torso

    loco_scale = np.array([2.0, 2.0, 0.25], dtype=np.float64)
    ee_cmd_norm = np.array([(cmd5[3] - EE_X_NOMINAL) * 5.0, (cmd5[4] - EE_Z_NOMINAL) * 5.0], dtype=np.float64)
    obs = np.concatenate(
        [
            base_ang_vel * 0.25,
            proj_grav,
            cmd5[0:3] * loco_scale,
            ee_cmd_norm,
            dof_pos - G1_LOCOMANIP_DEFAULT_ANGLES,
            dof_vel * 0.05,
            last_actions,
            np.array([math.sin(2.0 * math.pi * phase), math.cos(2.0 * math.pi * phase)], dtype=np.float64),
            ee_err_l * 3.0,
            ee_err_r * 3.0,
        ]
    ).astype(np.float32)[None, :]

    diff_lr = lp_torso - rp_torso
    horiz = max(0.05, float(math.hypot(diff_lr[0], diff_lr[1])))
    tilt_deg = float(math.degrees(math.atan2(abs(diff_lr[2]), horiz)))
    info = {
        "base_lin_vel": base_lin_vel,
        "proj_grav": proj_grav,
        "lp_torso": lp_torso,
        "rp_torso": rp_torso,
        "lt_torso": lt_torso,
        "rt_torso": rt_torso,
        "ee_err_cm": 0.5 * (float(np.linalg.norm(ee_err_l)) + float(np.linalg.norm(ee_err_r))) * 100.0,
        "spacing_m": float(lp_torso[1] - rp_torso[1]),
        "parcel_tilt_deg": tilt_deg,
    }
    return obs, info


def run_choreography(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    sess: ort.InferenceSession,
    in_name: str,
    with_pushes: bool,
    render_out: Path | None = None,
) -> tuple[dict, dict]:
    """Run the 14s multi-phase choreography (optionally with 3x +/-40 N pushes & 3D rendering)."""
    reset_mac_state(model, data)
    pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    left_palm_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_palm_load")
    right_palm_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_palm_load")

    mocap_ids = {}
    vis_data = None
    if render_out is not None:
        for mname in ("carried_parcel", "target_left_marker", "target_right_marker", "push_indicator"):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, mname)
            mocap_ids[mname] = int(model.body_mocapid[bid])

        vis_data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height=544, width=960)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = pelvis_bid
        cam.distance = 2.65
        cam.elevation = -13.0
        cam.azimuth = 128.0
    else:
        renderer = None
        cam = None

    def load_font(sz: int):
        for fpath in (
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/SFNSMono.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ):
            if Path(fpath).exists():
                try:
                    return ImageFont.truetype(fpath, sz)
                except Exception:
                    pass
        return ImageFont.load_default()

    hud_font = load_font(16)
    tile_font = load_font(18)

    # 3x +/-40 N lateral pelvis pushes (0.30s pulse each = 12 N*s impulse -> ~0.34 m/s lateral velocity!)
    push_schedule = [
        (5.20, 5.50, +40.0),
        (8.80, 9.10, -40.0),
        (12.00, 12.30, +40.0),
    ]

    n_steps = 700  # 14.0 s at 50 Hz
    last_actions = np.zeros(23, dtype=np.float32)
    frames = []
    raw_frames = []
    survived_steps = 0

    trace: dict[str, list[float]] = {
        "t": [], "vx": [], "vy": [], "cmd_vx": [],
        "ee_x": [], "cmd_ee_x": [], "ee_z": [], "cmd_ee_z": [],
        "ee_err_cm": [], "spacing_cm": [], "parcel_tilt_deg": [],
        "pelvis_z": [], "roll_pitch_deg": [], "push_fy": [],
    }

    for step_i in range(n_steps):
        t = step_i * 0.02
        phase = (t % 0.8) / 0.8
        cvx, cvy, cwz, ceex, ceez, phase_label = choreography_command_at(t)
        cmd5 = np.array([cvx, cvy, cwz, ceex, ceez], dtype=np.float64)

        obs, info = build_obs_np(
            model, data, cmd5, last_actions, phase, torso_bid, left_palm_bid, right_palm_bid
        )
        actions = np.clip(sess.run(None, {in_name: obs})[0][0], -100.0, 100.0)
        target_pos = last_actions * G1_LOCOMANIP_ACTION_SCALE + G1_LOCOMANIP_DEFAULT_ANGLES
        last_actions = actions.copy()
        data.ctrl[:] = target_pos

        # Apply lateral push force if active
        push_fy = 0.0
        if with_pushes:
            for t0, t1, fy in push_schedule:
                if t0 <= t < t1:
                    push_fy = fy
                    break
        data.xfrc_applied[:] = 0.0
        if push_fy != 0.0:
            data.xfrc_applied[pelvis_bid, 1] = push_fy

        for _ in range(4):
            mujoco.mj_step(model, data)

        # Post-step measurements & visual mocap update
        _, post_info = build_obs_np(
            model, data, cmd5, last_actions, phase, torso_bid, left_palm_bid, right_palm_bid
        )
        pg = post_info["proj_grav"]
        ok = (float(data.qpos[2]) >= 0.45) and (float(pg[2]) <= -0.5)
        if ok:
            survived_steps += 1

        lp_t = post_info["lp_torso"]
        rp_t = post_info["rp_torso"]
        rp_deg = float(math.degrees(math.acos(np.clip(-float(pg[2]), -1.0, 1.0))))

        trace["t"].append(t)
        trace["vx"].append(float(post_info["base_lin_vel"][0]))
        trace["vy"].append(float(post_info["base_lin_vel"][1]))
        trace["cmd_vx"].append(cvx)
        trace["ee_x"].append(0.5 * float(lp_t[0] + rp_t[0]))
        trace["cmd_ee_x"].append(ceex)
        trace["ee_z"].append(0.5 * float(lp_t[2] + rp_t[2]))
        trace["cmd_ee_z"].append(ceez)
        trace["ee_err_cm"].append(float(post_info["ee_err_cm"]))
        trace["spacing_cm"].append(float(post_info["spacing_m"]) * 100.0)
        trace["parcel_tilt_deg"].append(float(post_info["parcel_tilt_deg"]))
        trace["pelvis_z"].append(float(data.qpos[2]))
        trace["roll_pitch_deg"].append(rp_deg)
        trace["push_fy"].append(push_fy)

        if renderer is not None and vis_data is not None and step_i % 2 == 0:
            # Render from isolated vis_data copy so physics data is 100% untouched!
            vis_data.qpos[:] = data.qpos
            vis_data.qvel[:] = data.qvel
            lp_w = data.xpos[left_palm_bid].copy()
            rp_w = data.xpos[right_palm_bid].copy()
            mid_w = 0.5 * (lp_w + rp_w)

            y_axis = lp_w - rp_w
            yn = float(np.linalg.norm(y_axis))
            y_axis = y_axis / yn if yn > 1e-4 else np.array([0.0, 1.0, 0.0])
            torso_x = quat_rotate_np(data.xquat[torso_bid], np.array([1.0, 0.0, 0.0]))
            z_axis = np.cross(torso_x, y_axis)
            zn = float(np.linalg.norm(z_axis))
            z_axis = z_axis / zn if zn > 1e-4 else np.array([0.0, 0.0, 1.0])
            x_axis = np.cross(y_axis, z_axis)
            R_box = np.column_stack([x_axis, y_axis, z_axis])
            vis_data.mocap_pos[mocap_ids["carried_parcel"]] = mid_w
            vis_data.mocap_quat[mocap_ids["carried_parcel"]] = rotmat_to_quat_np(R_box)

            torso_p = data.xpos[torso_bid]
            torso_q = data.xquat[torso_bid]
            lt_w = torso_p + quat_rotate_np(torso_q, np.array([ceex, EE_TARGET_Y_HALF, ceez]))
            rt_w = torso_p + quat_rotate_np(torso_q, np.array([ceex, -EE_TARGET_Y_HALF, ceez]))
            vis_data.mocap_pos[mocap_ids["target_left_marker"]] = lt_w
            vis_data.mocap_pos[mocap_ids["target_right_marker"]] = rt_w

            if push_fy != 0.0:
                side_off = -0.32 if push_fy > 0 else 0.32
                vis_data.mocap_pos[mocap_ids["push_indicator"]] = data.xpos[pelvis_bid] + np.array([0.0, side_off, 0.05])
            else:
                vis_data.mocap_pos[mocap_ids["push_indicator"]] = np.array([0.0, 0.0, -5.0])

            mujoco.mj_forward(model, vis_data)
            renderer.update_scene(vis_data, camera=cam)
            raw_img = renderer.render()
            pil = Image.fromarray(raw_img)
            draw = ImageDraw.Draw(pil)
            bar_color = (145, 20, 32) if push_fy != 0.0 else (12, 18, 30)
            draw.rectangle([0, 0, 960, 52], fill=bar_color)
            push_txt = f" | PUSH {push_fy:+.0f}N!" if push_fy != 0.0 else ""
            line1 = f"Unitree G1 23-DoF Loco-Manipulation (1.0 kg Payload)  |  {phase_label}{push_txt}"
            line2 = (
                f"t={t:4.1f}s  |  vx={trace['vx'][-1]:.2f}/{cvx:.2f} m/s  |  "
                f"z_ee={trace['ee_z'][-1]*100:+.1f}/{ceez*100:+.1f}cm   x_ee={trace['ee_x'][-1]*100:.1f}/{ceex*100:.1f}cm  |  "
                f"3D Err={trace['ee_err_cm'][-1]:.2f}cm  |  Tilt={trace['parcel_tilt_deg'][-1]:.2f}deg"
            )
            draw.text((14, 5), line1, fill=(248, 250, 255), font=hud_font)
            draw.text((14, 28), line2, fill=(186, 224, 255), font=hud_font)
            frames.append(np.asarray(pil))
            raw_frames.append((raw_img, t, phase_label, push_fy, trace["ee_err_cm"][-1], trace["ee_z"][-1] * 100.0, ceez * 100.0))

    if renderer is not None and render_out is not None:
        renderer.close()
        mp4_path = render_out / "g1_23dof_mjwarp_locomanip_showcase.mp4"
        gif_path = render_out / "g1_23dof_mjwarp_locomanip_showcase.gif"
        imageio.mimsave(mp4_path, frames, fps=25, quality=7)
        imageio.mimsave(gif_path, [f[::2, ::2] for f in frames[::2]], fps=12, loop=0)

        # 6-frame HD keyframe filmstrip (2x3, 640x360 per tile -> 1920x720) with crisp post-resize typography
        key_times = [1.8, 4.6, 5.35, 8.95, 10.2, 12.15]
        idxs = [min(len(raw_frames) - 1, int(round(kt / 0.04))) for kt in key_times]
        tiles = []
        for idx in idxs:
            rimg, rt, rphase, rpush, rerr, rze, rcz = raw_frames[idx]
            tpil = Image.fromarray(rimg).resize((640, 360), Image.Resampling.LANCZOS)
            tdraw = ImageDraw.Draw(tpil)
            tbar = (155, 22, 34) if rpush != 0.0 else (14, 21, 36)
            tdraw.rectangle([0, 0, 640, 50], fill=tbar)
            ptag = f"  [PUSH {rpush:+.0f}N]" if rpush != 0.0 else ""
            tdraw.text((10, 5), f"t={rt:4.1f}s | {rphase}{ptag}", fill=(250, 252, 255), font=tile_font)
            tdraw.text((10, 27), f"z_ee={rze:+.1f}cm (cmd {rcz:+.1f}cm)  |  3D Err={rerr:.2f}cm", fill=(175, 225, 255), font=hud_font)
            tiles.append(np.asarray(tpil))
        top = np.concatenate(tiles[:3], axis=1)
        bot = np.concatenate(tiles[3:], axis=1)
        Image.fromarray(np.concatenate([top, bot], axis=0)).save(
            render_out / "g1_23dof_mjwarp_locomanip_filmstrip.png"
        )

    steady = slice(25, None)
    vx_mae = float(np.mean(np.abs(np.array(trace["vx"][steady]) - np.array(trace["cmd_vx"][steady]))))
    ee_err = float(np.mean(trace["ee_err_cm"][steady]))
    spacing_err = float(np.mean(np.abs(np.array(trace["spacing_cm"][steady]) - 32.0)))
    tilt_mean = float(np.mean(trace["parcel_tilt_deg"][steady]))
    max_tilt = float(np.max(trace["parcel_tilt_deg"][steady]))
    mean_pz = float(np.mean(trace["pelvis_z"][steady]))
    max_rp = float(np.max(trace["roll_pitch_deg"][steady]))

    stats = {
        "duration_s": 14.0,
        "with_pushes": with_pushes,
        "pushes_rejected": "3/3 (+/-40 N)" if (with_pushes and survived_steps == n_steps) else "N/A",
        "survived_steps": survived_steps,
        "total_steps": n_steps,
        "survival_rate": round(survived_steps / n_steps, 4),
        "final_x_m": round(float(data.qpos[0]), 3),
        "vx_mae_mps": round(vx_mae, 4),
        "ee_3d_err_cm": round(ee_err, 2),
        "parcel_spacing_err_cm": round(spacing_err, 2),
        "parcel_tilt_deg": round(tilt_mean, 2),
        "max_parcel_tilt_deg": round(max_tilt, 2),
        "mean_pelvis_z_m": round(mean_pz, 4),
        "max_torso_tilt_deg": round(max_rp, 2),
    }
    return stats, trace


def run_10_trial_sweep(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    sess: ort.InferenceSession,
    in_name: str,
) -> dict:
    """10-trial randomized whole-body command sweep (10s each, mid-trial EE switch) in Mac MuJoCo 4.1."""
    rng = np.random.default_rng(2026)
    torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    left_palm_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_palm_load")
    right_palm_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_palm_load")

    trial_surv = []
    trial_vx_mae = []
    trial_ee_cm = []
    trial_tilt_deg = []

    n_steps = 500  # 10.0 s per trial
    for _ in range(10):
        reset_mac_state(model, data)
        last_actions = np.zeros(23, dtype=np.float32)
        cmd5 = np.array(
            [
                rng.uniform(0.30, 0.85),
                rng.uniform(-0.15, 0.15),
                rng.uniform(-0.30, 0.30),
                rng.uniform(0.22, 0.40),
                rng.uniform(-0.08, 0.24),
            ],
            dtype=np.float64,
        )
        ok_all = True
        vx_e, ee_e, tilt_e = [], [], []
        for step_i in range(n_steps):
            if step_i == 250:
                cmd5[3] = rng.uniform(0.22, 0.40)
                cmd5[4] = rng.uniform(-0.08, 0.24)
            t = step_i * 0.02
            phase = (t % 0.8) / 0.8
            obs, _ = build_obs_np(
                model, data, cmd5, last_actions, phase, torso_bid, left_palm_bid, right_palm_bid
            )
            actions = np.clip(sess.run(None, {in_name: obs})[0][0], -100.0, 100.0)
            data.ctrl[:] = last_actions * G1_LOCOMANIP_ACTION_SCALE + G1_LOCOMANIP_DEFAULT_ANGLES
            last_actions = actions.copy()
            for _ in range(4):
                mujoco.mj_step(model, data)

            _, post_info = build_obs_np(
                model, data, cmd5, last_actions, phase, torso_bid, left_palm_bid, right_palm_bid
            )
            pg = post_info["proj_grav"]
            if float(data.qpos[2]) < 0.45 or float(pg[2]) > -0.5:
                ok_all = False
            in_steady = (step_i >= 25) and not (250 <= step_i < 275)
            if in_steady and ok_all:
                vx_e.append(abs(float(post_info["base_lin_vel"][0]) - cmd5[0]))
                ee_e.append(float(post_info["ee_err_cm"]))
                tilt_e.append(float(post_info["parcel_tilt_deg"]))

        trial_surv.append(1.0 if ok_all else 0.0)
        if vx_e:
            trial_vx_mae.append(float(np.mean(vx_e)))
            trial_ee_cm.append(float(np.mean(ee_e)))
            trial_tilt_deg.append(float(np.mean(tilt_e)))

    return {
        "num_trials": 10,
        "trial_duration_s": 10.0,
        "survival_rate": round(float(np.mean(trial_surv)), 4),
        "vx_mae_mps": round(float(np.mean(trial_vx_mae)), 4) if trial_vx_mae else 99.0,
        "ee_3d_err_cm": round(float(np.mean(trial_ee_cm)), 2) if trial_ee_cm else 99.0,
        "parcel_tilt_deg": round(float(np.mean(trial_tilt_deg)), 2) if trial_tilt_deg else 99.0,
    }


def save_4panel_telemetry(trace: dict[str, list[float]], stats: dict, out_path: Path) -> None:
    """Generate crisp 4-panel telemetry PNG."""
    t = np.array(trace["t"])
    push_fy = np.array(trace["push_fy"])

    fig, axes = plt.subplots(4, 1, figsize=(12.2, 10.8), dpi=150, sharex=True)
    fig.suptitle(
        f"Unitree G1 23-DoF Whole-Body Loco-Manipulation (1.0 kg Payload) — V100 mujoco_warp 4.1 -> Mac MuJoCo 4.1\n"
        f"Survival: {stats['survival_rate']*100:.0f}% ({stats['pushes_rejected']})  |  "
        f"vx MAE: {stats['vx_mae_mps']:.3f} m/s  |  Dual-Hand 3D Error: {stats['ee_3d_err_cm']:.2f} cm  |  "
        f"Parcel Tilt: {stats['parcel_tilt_deg']:.2f} deg",
        fontsize=10.2,
        fontweight="bold",
    )

    def shade_pushes(ax):
        for t0, t1, fy in [(5.2, 5.5, 40), (8.8, 9.1, -40), (12.0, 12.3, 40)]:
            ax.axvspan(t0, t1, color="#ef4444", alpha=0.18)
        for pt in (3.5, 7.5, 11.0):
            ax.axvline(pt, color="#64748b", ls=":", lw=1.0, alpha=0.7)

    # Panel 1: Locomotion Velocity Tracking
    ax = axes[0]
    shade_pushes(ax)
    ax.plot(t, trace["vx"], color="#2563eb", lw=2.0, label="Actual vx (m/s)")
    ax.plot(t, trace["cmd_vx"], color="#dc2626", ls="--", lw=1.7, label="Commanded vx (m/s)")
    ax.plot(t, trace["vy"], color="#10b981", lw=1.3, alpha=0.85, label="Lateral vy (m/s, push response)")
    ax.set_ylabel("Velocity (m/s)")
    ax.set_title("1. Lower-Body Locomotion Velocity Tracking & Lateral Push Velocity Response", loc="left", fontsize=9.5, fontweight="bold")
    ax.legend(loc="upper right", ncol=3, fontsize=8.2)
    ax.grid(alpha=0.32)

    # Panel 2: Dual-Arm 3D Target Tracking (Height z_ee & Reach x_ee + 3D Error)
    ax = axes[1]
    shade_pushes(ax)
    ax.plot(t, np.array(trace["ee_z"]) * 100.0, color="#0284c7", lw=2.1, label="Actual Palm Height z_ee (cm)")
    ax.plot(t, np.array(trace["cmd_ee_z"]) * 100.0, color="#0369a1", ls="--", lw=1.6, label="Commanded z_ee (cm)")
    ax.plot(t, np.array(trace["ee_x"]) * 100.0, color="#d97706", lw=1.9, label="Actual Reach x_ee (cm)")
    ax.plot(t, np.array(trace["cmd_ee_x"]) * 100.0, color="#b45309", ls="--", lw=1.5, label="Commanded x_ee (cm)")
    ax.set_ylabel("Torso Frame (cm)")
    ax.set_title("2. Upper-Body Dual-Hand 3D Target Tracking (Low Carry -> High Chest -> Extended Delivery)", loc="left", fontsize=9.5, fontweight="bold")
    ax2_r = ax.twinx()
    ax2_r.fill_between(t, 0, trace["ee_err_cm"], color="#8b5cf6", alpha=0.22, label="3D Hand Error (cm)")
    ax2_r.set_ylabel("3D Error (cm)", color="#6d28d9")
    ax2_r.set_ylim(0, max(12.0, float(np.max(trace["ee_err_cm"])) * 1.25))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=3, fontsize=7.8)
    ax.grid(alpha=0.32)

    # Panel 3: Carried Parcel Stability (Spacing & Roll Tilt)
    ax = axes[2]
    shade_pushes(ax)
    ax.plot(t, trace["spacing_cm"], color="#059669", lw=2.0, label="Palm-to-Palm Spacing (cm)")
    ax.axhline(32.0, color="#047857", ls="--", lw=1.3, label="Target Box Width (32.0 cm)")
    ax.set_ylabel("Spacing (cm)")
    ax.set_ylim(24.0, 40.0)
    ax.set_title("3. Carried 1.0 kg Parcel Stability (Dual-Palm Grip Width & Roll Tilt)", loc="left", fontsize=9.5, fontweight="bold")
    ax3_r = ax.twinx()
    ax3_r.plot(t, trace["parcel_tilt_deg"], color="#ea580c", lw=1.6, alpha=0.9, label="Parcel Roll Tilt (deg)")
    ax3_r.set_ylabel("Tilt (deg)", color="#c2410c")
    ax3_r.set_ylim(0, max(15.0, float(np.max(trace["parcel_tilt_deg"])) * 1.3))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", ncol=3, fontsize=8.2)
    ax.grid(alpha=0.32)

    # Panel 4: Pelvis Push Recovery (Height, Uprightness, 3x +/-40 N Impulse Shaded)
    ax = axes[3]
    shade_pushes(ax)
    ax.plot(t, np.array(trace["pelvis_z"]) * 100.0, color="#0f766e", lw=2.0, label="Pelvis Height z (cm)")
    ax.axhline(78.0, color="#14b8a6", ls="--", lw=1.2, label="Nominal Height (78 cm)")
    ax.set_ylabel("Pelvis z (cm)")
    ax.set_ylim(60.0, 88.0)
    ax.set_xlabel("Time (s)  |  Shaded Red Bands = 3x +/-40 N Lateral Pelvis Pushes (0.30 s each)")
    ax.set_title("4. Whole-Body Balance & 3x +/-40 N Lateral Push Recovery", loc="left", fontsize=9.5, fontweight="bold")
    ax4_r = ax.twinx()
    ax4_r.plot(t, trace["roll_pitch_deg"], color="#e11d48", lw=1.6, label="Torso Tilt (deg)")
    ax4_r.step(t, np.abs(push_fy) * 0.4, where="post", color="#991b1b", ls=":", lw=1.2, label="Push Pulse (40N -> 16)")
    ax4_r.set_ylabel("Tilt (deg)", color="#be123c")
    ax4_r.set_ylim(0, max(20.0, float(np.max(trace["roll_pitch_deg"])) * 1.4))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax4_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", ncol=4, fontsize=7.8)
    ax.grid(alpha=0.32)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mjcf", type=str, required=True)
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--v100_summary", type=str, default=None)
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    # 1) 14s Multi-Phase Showcase + 3x +/-40 N Lateral Pushes (with 3D visuals)
    model_vis, data_vis = build_locomanip_mac_model(args.mjcf, with_visual_props=True)
    choreo_push_stats, trace = run_choreography(
        model_vis, data_vis, sess, in_name, with_pushes=True, render_out=out
    )
    save_4panel_telemetry(trace, choreo_push_stats, out / "g1_23dof_mjwarp_locomanip_telemetry.png")

    # 2) Pure-physics model (zero visual props) for exact V100 vs Mac Sim2Sim delta + 10-trial sweep
    model_pure, data_pure = build_locomanip_mac_model(args.mjcf, with_visual_props=False)
    choreo_nopush_stats, _ = run_choreography(
        model_pure, data_pure, sess, in_name, with_pushes=False, render_out=None
    )
    sweep_10_stats = run_10_trial_sweep(model_pure, data_pure, sess, in_name)

    merged: dict = {
        "task": "Unitree G1 23-DoF Whole-Body Dual-Arm Loco-Manipulation (1.0 kg Physical Payload)",
        "mac_choreography_with_3x40N_pushes": choreo_push_stats,
        "mac_choreography_nopush": choreo_nopush_stats,
        "mac_10_trial_randomized_sweep": sweep_10_stats,
    }
    if args.v100_summary and Path(args.v100_summary).exists():
        v100 = json.loads(Path(args.v100_summary).read_text(encoding="utf-8"))
        merged["v100_mjwarp_training"] = {
            "engine": v100.get("engine"),
            "num_envs": v100.get("num_envs"),
            "max_iterations": v100.get("max_iterations"),
            "train_wall_s": v100.get("train_wall_s"),
            "avg_train_sim_sps": v100.get("avg_train_sim_sps"),
            "avg_train_ctrl_sps": v100.get("avg_train_ctrl_sps"),
        }
        merged["v100_mjwarp_1024_eval"] = v100.get("eval_1024_mjwarp", {})
        v_ch = v100.get("eval_choreo_nopush_mjwarp", {})
        merged["v100_mjwarp_choreo_nopush"] = v_ch
        if v_ch:
            merged["cross_engine_gap_mjwarp_vs_mac"] = {
                "delta_final_x_m": round(abs(choreo_nopush_stats["final_x_m"] - v_ch["final_x_m"]), 4),
                "delta_vx_mae_mps": round(abs(choreo_nopush_stats["vx_mae_mps"] - v_ch["vx_mae_mps"]), 4),
                "delta_ee_3d_err_cm": round(abs(choreo_nopush_stats["ee_3d_err_cm"] - v_ch["ee_3d_err_cm"]), 2),
                "delta_parcel_tilt_deg": round(abs(choreo_nopush_stats["parcel_tilt_deg"] - v_ch["parcel_tilt_deg"]), 2),
                "delta_pelvis_z_mm": round(abs(choreo_nopush_stats["mean_pelvis_z_m"] - v_ch["mean_pelvis_z_m"]) * 1000.0, 2),
            }

    (out / "summary.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print("=== MAC NATIVE MUJOCO 4.1 LOCO-MANIPULATION SIM2SIM SUMMARY ===")
    print(json.dumps(merged, indent=2))


if __name__ == "__main__":
    main()
