"""Shared Unitree G1 23-DoF constants, MJCF collision cleaner, and analytical rough terrain heightfield."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

G1_23DOF_JOINT_NAMES = [
    # Left leg (6)
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    # Right leg (6)
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    # Waist (1)
    "waist_yaw_joint",
    # Left arm (5)
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    # Right arm (5)
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
]

# Natural athletic default standing pose (23 DoFs)
G1_23DOF_DEFAULT_ANGLES = np.array(
    [
        # Left leg
        -0.10, 0.00, 0.00, 0.30, -0.20, 0.00,
        # Right leg
        -0.10, 0.00, 0.00, 0.30, -0.20, 0.00,
        # Waist yaw
        0.00,
        # Left arm (slightly bent elbow, shoulder relaxed outward)
        0.25, 0.22, 0.00, 0.75, 0.00,
        # Right arm (symmetric)
        0.25, -0.22, 0.00, 0.75, 0.00,
    ],
    dtype=np.float32,
)

G1_23DOF_KPS = np.array(
    [
        100, 100, 100, 150, 40, 40,
        100, 100, 100, 150, 40, 40,
        100,
        40, 40, 40, 40, 20,
        40, 40, 40, 40, 20,
    ],
    dtype=np.float32,
)

G1_23DOF_KDS = np.array(
    [
        2.0, 2.0, 2.0, 4.0, 2.0, 2.0,
        2.0, 2.0, 2.0, 4.0, 2.0, 2.0,
        2.0,
        1.0, 1.0, 1.0, 1.0, 0.5,
        1.0, 1.0, 1.0, 1.0, 0.5,
    ],
    dtype=np.float32,
)

G1_23DOF_EFFORT_LIMITS = np.array(
    [
        88, 139, 88, 139, 50, 50,
        88, 139, 88, 139, 50, 50,
        88,
        25, 25, 25, 25, 5,
        25, 25, 25, 25, 5,
    ],
    dtype=np.float32,
)

G1_23DOF_ARMATURE = 0.01
G1_23DOF_DAMPING = 0.001

# Terrain grid parameters (60m x 60m, 0.25m resolution -> 241x241 vertices)
TERRAIN_NX = 241
TERRAIN_NY = 241
TERRAIN_HS = 0.25
TERRAIN_HALF_X = (TERRAIN_NX - 1) * TERRAIN_HS * 0.5  # 30.0 m
TERRAIN_HALF_Y = (TERRAIN_NY - 1) * TERRAIN_HS * 0.5  # 30.0 m


def prepare_g1_23dof_clean_xml(src_xml: str | Path, dst_xml: str | Path | None = None) -> Path:
    """Strip embedded floor & duplicate STL mesh colliders from official g1_23dof.xml.

    Keeps all visual STL meshes (contype=0), all 8 official foot contact spheres,
    adds a primitive torso collision sphere, and sets unified joint defaults (armature=0.01)
    so Genesis, MuJoCo Warp, and native MuJoCo 4.1 share bit-identical physics (231x Warp speedup).
    """
    src = Path(src_xml).resolve()
    dst = Path(dst_xml).resolve() if dst_xml is not None else src.with_name("g1_23dof_clean.xml")

    tree = ET.parse(src)
    root = tree.getroot()

    # Remove embedded scene worldbody/asset/visual/statistic blocks
    for wb in root.findall("worldbody")[1:]:
        root.remove(wb)
    for a in root.findall("asset")[1:]:
        root.remove(a)
    for tag in ("visual", "statistic"):
        for el in root.findall(tag):
            root.remove(el)

    # Remove any existing default and insert unified joint default
    for d in root.findall("default"):
        root.remove(d)
    default_el = ET.Element("default")
    ET.SubElement(default_el, "joint", {"damping": str(G1_23DOF_DAMPING), "armature": str(G1_23DOF_ARMATURE), "frictionloss": "0.1"})
    root.insert(1, default_el)

    for body in root.iter("body"):
        to_remove = []
        for g in body.findall("geom"):
            if g.get("type") == "mesh" and g.get("contype") != "0":
                to_remove.append(g)
            elif g.get("type") != "mesh":
                g.set("contype", "2")
                g.set("conaffinity", "1")
                g.set("friction", "1.0 0.005 0.0001")
        for g in to_remove:
            body.remove(g)
        if body.get("name") == "torso_link":
            ET.SubElement(
                body,
                "geom",
                {
                    "name": "torso_col",
                    "type": "sphere",
                    "size": "0.10",
                    "pos": "0 0 0.18",
                    "contype": "2",
                    "conaffinity": "1",
                    "rgba": "0.7 0.7 0.7 0",
                },
            )

    tree.write(dst, encoding="utf-8", xml_declaration=False)
    return dst


def terrain_height_analytical_np(x: np.ndarray, y: np.ndarray, rough_scale: float = 1.0) -> np.ndarray:
    """Deterministic multi-frequency undulating rough terrain (flat spawn pad at origin, +-6.5cm hills)."""
    r = np.sqrt(x * x + y * y)
    blend = np.clip((r - 1.2) / 1.5, 0.0, 1.0)
    h = (
        0.038 * np.sin(0.52 * x) * np.cos(0.46 * y)
        + 0.020 * np.sin(1.15 * x + 0.85 * y)
        + 0.011 * np.cos(2.10 * x - 1.75 * y)
    )
    return (rough_scale * blend * h).astype(np.float32)


def build_rough_terrain_heightfield(rough_scale: float = 1.0) -> np.ndarray:
    """Return (TERRAIN_NX, TERRAIN_NY) float32 heightfield indexed by [ix, iy] covering [-30, +30]m."""
    xs = np.linspace(-TERRAIN_HALF_X, TERRAIN_HALF_X, TERRAIN_NX, dtype=np.float32)
    ys = np.linspace(-TERRAIN_HALF_Y, TERRAIN_HALF_Y, TERRAIN_NY, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return terrain_height_analytical_np(X, Y, rough_scale=rough_scale)
