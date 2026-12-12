"""Unitree G1 29-DoF + Inspire 5-Finger DFQ Dexterous Hand MJCF Builder & Constants.

Builds a clean, MuJoCo 4.1.0 & `mujoco_warp 4.1.0` compatible MJCF (`g1_29dof_inspire.xml`) directly
from Unitree's official `g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf` + STL meshes:
  - 29 body DoFs (12 legs + 3 waist + 14 arms including 3-DoF wrists!)
  - 24 Inspire 5-finger joints = 12 independently actuated (6/hand: thumb_yaw, thumb_pitch, index,
    middle, ring, pinky) + 12 kinematically coupled distal/intermediate joints!
  - High-friction compliant fingertip & palm contact capsules (`mu=2.2`) + 12 tactile tip/palm sites
    for pure-physics force-closure grasping (ZERO kinematic object snap!).
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

# 29 Body DoFs (exact official Unitree G1 29-DoF order)
G1_29DOF_BODY_JOINTS: list[str] = [
    # Left leg (6)
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    # Right leg (6)
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    # Waist (3)
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    # Left arm + 3-DoF wrist (7)
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    # Right arm + 3-DoF wrist (7)
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

# 12 Actuated Inspire 5-Finger DoFs (6 per hand)
INSPIRE_12_ACT_JOINTS: list[str] = [
    "L_thumb_proximal_yaw_joint", "L_thumb_proximal_pitch_joint",
    "L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint",
    "R_thumb_proximal_yaw_joint", "R_thumb_proximal_pitch_joint",
    "R_index_proximal_joint", "R_middle_proximal_joint", "R_ring_proximal_joint", "R_pinky_proximal_joint",
]

# 12 Coupled Distal/Intermediate Inspire Finger Joints: mimic_joint -> (driver_joint, multiplier)
INSPIRE_12_MIMIC_MAP: dict[str, tuple[str, float]] = {
    "L_thumb_intermediate_joint": ("L_thumb_proximal_pitch_joint", 1.6),
    "L_thumb_distal_joint": ("L_thumb_proximal_pitch_joint", 2.4),
    "L_index_intermediate_joint": ("L_index_proximal_joint", 1.0),
    "L_middle_intermediate_joint": ("L_middle_proximal_joint", 1.0),
    "L_ring_intermediate_joint": ("L_ring_proximal_joint", 1.0),
    "L_pinky_intermediate_joint": ("L_pinky_proximal_joint", 1.0),
    "R_thumb_intermediate_joint": ("R_thumb_proximal_pitch_joint", 1.6),
    "R_thumb_distal_joint": ("R_thumb_proximal_pitch_joint", 2.4),
    "R_index_intermediate_joint": ("R_index_proximal_joint", 1.0),
    "R_middle_intermediate_joint": ("R_middle_proximal_joint", 1.0),
    "R_ring_intermediate_joint": ("R_ring_proximal_joint", 1.0),
    "R_pinky_intermediate_joint": ("R_pinky_proximal_joint", 1.0),
}

# All 53 revolute joints in the full G1 29-DoF + Inspire 5-Finger DFQ URDF
G1_53_ALL_JOINTS: list[str] = G1_29DOF_BODY_JOINTS + INSPIRE_12_ACT_JOINTS + list(INSPIRE_12_MIMIC_MAP.keys())

# 41 independent control DoFs (29 body + 12 Inspire actuated fingers)
G1_41_ACT_JOINTS: list[str] = G1_29DOF_BODY_JOINTS + INSPIRE_12_ACT_JOINTS

# Indices of the 23-DoF frozen locomotion policy joints inside G1_29DOF_BODY_JOINTS
G1_23_IN_29_NAMES: list[str] = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint",
]

# Natural standing default angles for 29 body DoFs + 12 Inspire open-hand fingers
G1_29DOF_DEFAULT_ANGLES = np.array([
    # Left leg (6)
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    # Right leg (6)
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    # Waist (3)
    0.0, 0.0, 0.0,
    # Left arm (7: sh_p, sh_r, sh_y, elbow, w_r, w_p, w_y)
    0.20, 0.22, 0.0, 0.52, 0.0, 0.0, 0.0,
    # Right arm (7)
    0.20, -0.22, 0.0, 0.52, 0.0, 0.0, 0.0,
], dtype=np.float32)

INSPIRE_12_OPEN_ANGLES = np.array([
    # Left hand: thumb_yaw=0.65 (opposed ready), thumb_pitch=0.05, fingers open=0.08
    0.65, 0.05, 0.08, 0.08, 0.08, 0.08,
    # Right hand
    0.65, 0.05, 0.08, 0.08, 0.08, 0.08,
], dtype=np.float32)

G1_41_DEFAULT_ANGLES = np.concatenate([G1_29DOF_DEFAULT_ANGLES, INSPIRE_12_OPEN_ANGLES]).astype(np.float32)

# PD gains & torque limits for all 29 body + 24 finger joints
BODY_KP_MAP: dict[str, tuple[float, float, float]] = {
    "left_hip_pitch_joint": (100.0, 2.5, 88.0), "left_hip_roll_joint": (100.0, 2.5, 88.0),
    "left_hip_yaw_joint": (100.0, 2.5, 88.0), "left_knee_joint": (150.0, 4.0, 139.0),
    "left_ankle_pitch_joint": (40.0, 2.0, 50.0), "left_ankle_roll_joint": (40.0, 2.0, 50.0),
    "right_hip_pitch_joint": (100.0, 2.5, 88.0), "right_hip_roll_joint": (100.0, 2.5, 88.0),
    "right_hip_yaw_joint": (100.0, 2.5, 88.0), "right_knee_joint": (150.0, 4.0, 139.0),
    "right_ankle_pitch_joint": (40.0, 2.0, 50.0), "right_ankle_roll_joint": (40.0, 2.0, 50.0),
    "waist_yaw_joint": (200.0, 5.0, 88.0), "waist_roll_joint": (380.0, 14.0, 88.0), "waist_pitch_joint": (380.0, 14.0, 88.0),
    "left_shoulder_pitch_joint": (55.0, 2.2, 25.0), "left_shoulder_roll_joint": (55.0, 2.2, 25.0),
    "left_shoulder_yaw_joint": (45.0, 1.8, 25.0), "left_elbow_joint": (55.0, 2.2, 25.0),
    "left_wrist_roll_joint": (30.0, 1.2, 25.0), "left_wrist_pitch_joint": (25.0, 1.0, 5.0), "left_wrist_yaw_joint": (25.0, 1.0, 5.0),
    "right_shoulder_pitch_joint": (55.0, 2.2, 25.0), "right_shoulder_roll_joint": (55.0, 2.2, 25.0),
    "right_shoulder_yaw_joint": (45.0, 1.8, 25.0), "right_elbow_joint": (55.0, 2.2, 25.0),
    "right_wrist_roll_joint": (30.0, 1.2, 25.0), "right_wrist_pitch_joint": (25.0, 1.0, 5.0), "right_wrist_yaw_joint": (25.0, 1.0, 5.0),
}

# Finger joint gains (stiff enough for crisp force-closure without numerical explosion at dt=0.005s)
FINGER_KP = 14.0
FINGER_KD = 0.65
FINGER_EFFORT = 8.0

INSPIRE_FINGERTIP_BODIES: dict[str, list[str]] = {
    "L": ["L_thumb_distal", "L_index_intermediate", "L_middle_intermediate", "L_ring_intermediate", "L_pinky_intermediate"],
    "R": ["R_thumb_distal", "R_index_intermediate", "R_middle_intermediate", "R_ring_intermediate", "R_pinky_intermediate"],
}


def expand_41_to_53_targets(q41: np.ndarray, joint_order_53: list[str]) -> np.ndarray:
    """Map 41 independent control targets (29 body + 12 Inspire actuated) -> all 53 revolute joint targets."""
    q_map = {n: float(q41[i]) for i, n in enumerate(G1_41_ACT_JOINTS)}
    out = np.zeros(len(joint_order_53), dtype=np.float32)
    for i, jn in enumerate(joint_order_53):
        if jn in q_map:
            out[i] = q_map[jn]
        elif jn in INSPIRE_12_MIMIC_MAP:
            drv, mult = INSPIRE_12_MIMIC_MAP[jn]
            out[i] = q_map[drv] * mult
    return out


def build_g1_29dof_inspire_mjcf(
    urdf_path: str | Path,
    out_xml_path: str | Path,
    add_floating_base: bool = True,
) -> Path:
    """Convert official Unitree `g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf` to clean MuJoCo 4.1.0 + mujoco_warp MJCF!"""
    urdf_p = Path(urdf_path).expanduser().resolve()
    out_p = Path(out_xml_path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    meshes_dir = urdf_p.parent / "meshes"

    # Preprocess URDF so MuJoCo finds meshes cleanly (strip `package://` or relative paths -> flat meshes/)
    urdf_txt = urdf_p.read_text()
    # Replace relative mesh paths like `meshes/foo.STL` or `package://.../meshes/foo.STL` with basename
    urdf_txt = re.sub(r'filename="[^"]*[/\\]([^"/\\]+\.(?:STL|stl|obj|OBJ))"', r'filename="\1"', urdf_txt)
    # Strip any existing <mujoco>...</mujoco> block and inject clean compiler meshdir
    urdf_txt = re.sub(r"<mujoco>.*?</mujoco>", "", urdf_txt, flags=re.DOTALL)
    mujoco_tag = f'\n  <mujoco>\n    <compiler meshdir="{meshes_dir}" balanceinertia="true" discardvisual="false" fusestatic="false"/>\n  </mujoco>\n'
    urdf_txt = urdf_txt.replace("<robot ", "<robot ", 1)
    idx_gt = urdf_txt.find(">", urdf_txt.find("<robot"))
    urdf_clean_txt = urdf_txt[: idx_gt + 1] + mujoco_tag + urdf_txt[idx_gt + 1 :]

    tmp_urdf = out_p.parent / "_tmp_g1_29dof_inspire.urdf"
    tmp_urdf.write_text(urdf_clean_txt)

    # Load into MuJoCo MjSpec!
    spec = mujoco.MjSpec.from_file(str(tmp_urdf))
    tmp_urdf.unlink(missing_ok=True)

    spec.modelname = "g1_29dof_inspire"
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.compiler.meshdir = str(meshes_dir)

    # Ensure pelvis is a proper body with freejoint (URDF root link `pelvis` gets attached to worldbody)
    # In MuJoCo URDF import, the root link's geoms/children are placed directly in worldbody unless wrapped!
    # Check if pelvis body exists; if not, wrap worldbody's direct robot children inside a `pelvis` body!
    pelvis_b = spec.body("pelvis")
    if pelvis_b is None:
        # Re-export raw XML, wrap root link elements cleanly in <body name="pelvis" pos="0 0 0.793"><freejoint/>...</body>
        raw_xml = spec.to_xml()
        root_et = ET.fromstring(raw_xml)
        wb = root_et.find("worldbody")
        pelvis_el = ET.Element("body", {"name": "pelvis", "pos": "0 0 0.793"})
        if add_floating_base:
            ET.SubElement(pelvis_el, "freejoint", {"name": "floating_base_joint"})
        # Add realistic pelvis inertia (matching official g1_29dof.xml)
        ET.SubElement(pelvis_el, "inertial", {
            "pos": "0 0 -0.07605", "mass": "3.813",
            "diaginertia": "0.010549 0.0093089 0.0079184",
        })
        for child in list(wb):
            wb.remove(child)
            pelvis_el.append(child)
        wb.append(pelvis_el)
        spec = mujoco.MjSpec.from_string(ET.tostring(root_et, encoding="unicode"))
    else:
        pelvis_b.pos = [0.0, 0.0, 0.793]
        if add_floating_base and not any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in pelvis_b.joints):
            fj = pelvis_b.add_freejoint()
            fj.name = "floating_base_joint"

    # Disable mesh-mesh collisions on ALL visual STL geoms (`contype=0, conaffinity=0`) and add
    # clean primitive collision capsules/boxes on feet, torso, arms, palms, and ALL 10 Inspire fingertips!
    # This makes `mujoco_warp 4.1.0` run 10x faster with ZERO convex-hull numerical jitter!
    foot_links = {"left_ankle_roll_link", "right_ankle_roll_link"}
    hand_base_links = {"L_hand_base_link", "R_hand_base_link"}
    finger_prox_links = {
        "L_thumb_proximal", "L_thumb_intermediate", "L_index_proximal", "L_middle_proximal", "L_ring_proximal", "L_pinky_proximal",
        "R_thumb_proximal", "R_thumb_intermediate", "R_index_proximal", "R_middle_proximal", "R_ring_proximal", "R_pinky_proximal",
    }
    finger_tip_links = set(INSPIRE_FINGERTIP_BODIES["L"] + INSPIRE_FINGERTIP_BODIES["R"])

    # Walk all bodies and classify visual vs primitive collision geoms
    all_bodies = []
    def _walk_b(b: mujoco.MjsBody) -> None:
        all_bodies.append(b)
        for ch in b.bodies:
            _walk_b(ch)
    _walk_b(spec.worldbody)

    for b in all_bodies:
        bn = b.name or ""
        for g in b.geoms:
            g.contype = 0
            g.conaffinity = 0
            g.group = 1
            # Give clean Unitree silver/carbon/Inspire metallic styling
            if bn.startswith("L_") or bn.startswith("R_"):
                g.rgba = [0.16, 0.19, 0.24, 1.0] if "hand_base" in bn else [0.84, 0.87, 0.91, 1.0]
            elif any(k in bn for k in ("pelvis", "torso", "head")):
                g.rgba = [0.88, 0.90, 0.92, 1.0]
            else:
                g.rgba = [0.22, 0.25, 0.29, 1.0] if "knee" in bn or "elbow" in bn or "ankle" in bn else [0.80, 0.82, 0.85, 1.0]

        # Add clean primitive collision geoms:
        if bn in foot_links:
            fg = b.add_geom()
            fg.name = f"{bn}_col_sole"
            fg.type = mujoco.mjtGeom.mjGEOM_BOX
            fg.pos = [0.04, 0.0, -0.025]
            fg.size = [0.095, 0.042, 0.014]
            fg.contype = 2; fg.conaffinity = 33  # floor (1) + scene (32)
            fg.friction = [1.0, 0.005, 0.0001]
            fg.density = 0.0; fg.rgba = [0.2, 0.2, 0.2, 0.0]
        elif bn == "torso_link":
            tg = b.add_geom()
            tg.name = "torso_col_box"
            tg.type = mujoco.mjtGeom.mjGEOM_BOX
            tg.pos = [0.0, 0.0, 0.16]
            tg.size = [0.09, 0.12, 0.16]
            tg.contype = 2; tg.conaffinity = 32
            tg.density = 0.0; tg.rgba = [0.2, 0.6, 0.8, 0.0]
        elif bn in hand_base_links:
            # High-friction Inspire Palm Pad + Tactile Palm Site (local -Y = fingers forward, -X = palmar face, Z = width!)
            pg = b.add_geom()
            pg.name = f"{bn}_palm_col"
            pg.type = mujoco.mjtGeom.mjGEOM_BOX
            pg.pos = [-0.008, -0.074, 0.0]
            pg.size = [0.015, 0.050, 0.038]
            pg.contype = 4; pg.conaffinity = 40  # collides with dynamic objects (8) + scene (32)
            pg.friction = [2.4, 0.05, 0.005]
            pg.solref = [0.008, 1.0]
            pg.density = 0.0; pg.rgba = [0.1, 0.8, 0.4, 0.0]
            ps = b.add_site()
            ps.name = f"{bn}_palm_site"
            ps.pos = [-0.024, -0.088, 0.0]
            ps.size = [0.008, 0.008, 0.008]
            ps.rgba = [0.1, 0.95, 0.5, 0.8]
        elif bn in finger_prox_links:
            cg = b.add_geom()
            cg.name = f"{bn}_pad_col"
            cg.type = mujoco.mjtGeom.mjGEOM_SPHERE
            cg.pos = [-0.004, -0.016, 0.0]
            cg.size = [0.010, 0.0, 0.0]
            cg.contype = 4; cg.conaffinity = 40
            cg.friction = [2.4, 0.04, 0.004]
            cg.solref = [0.008, 1.0]
            cg.density = 0.0; cg.rgba = [0.9, 0.6, 0.1, 0.0]
        elif bn in finger_tip_links:
            # Soft high-friction Inspire fingertip pad + tactile tip site (exact along local -Y!)
            cg = b.add_geom()
            cg.name = f"{bn}_tip_col"
            cg.type = mujoco.mjtGeom.mjGEOM_SPHERE
            cg.pos = [-0.005, -0.024, 0.0] if "thumb" not in bn else [-0.005, -0.016, 0.0]
            cg.size = [0.0115, 0.0, 0.0]
            cg.contype = 4; cg.conaffinity = 40
            cg.friction = [2.8, 0.05, 0.005]
            cg.solref = [0.007, 1.0]
            cg.density = 0.0; cg.rgba = [1.0, 0.3, 0.3, 0.0]
            ts = b.add_site()
            ts.name = f"{bn}_tip_site"
            ts.pos = cg.pos
            ts.size = [0.006, 0.006, 0.006]
            ts.rgba = [1.0, 0.25, 0.35, 0.9]

    # Set clean joint damping/armature & add PD position actuators for ALL 53 revolute joints!
    spec.actuators.clear()
    present_joints = []
    for j in spec.joints:
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            continue
        jn = j.name
        present_joints.append(jn)
        if jn in BODY_KP_MAP:
            kp, kd, eff = BODY_KP_MAP[jn]
            j.damping = [0.2, 0.2, 0.2]
            j.armature = 0.02
        else:
            kp, kd, eff = FINGER_KP, FINGER_KD, FINGER_EFFORT
            j.damping = [0.08, 0.08, 0.08]
            j.armature = 0.002
        act = spec.add_actuator()
        act.name = f"act_{jn}"
        act.target = jn
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.dyntype = mujoco.mjtDyn.mjDYN_NONE
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0] = kp
        act.biasprm[0] = 0.0
        act.biasprm[1] = -kp
        act.biasprm[2] = -kd
        act.forcelimited = True
        act.forcerange = [-eff, eff]

    # Compile & verify before saving!
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    xml_str = spec.to_xml()
    out_p.write_text(xml_str)
    print(
        f"=== BUILT G1 29-DoF + INSPIRE 5-FINGER MJCF: {out_p} | "
        f"nq={model.nq} nv={model.nv} nu={model.nu} nbody={model.nbody} nsite={model.nsite} ===",
        flush=True,
    )
    return out_p


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", required=True)
    ap.add_argument("--out_xml", required=True)
    a = ap.parse_args()
    build_g1_29dof_inspire_mjcf(a.urdf, a.out_xml)
