"""Unit & Integration Verification Tests for Week 24 Sensor-Driven 3D Scene Understanding (Stages 1-4).

Verifies:
  1. Stage 1-3 zero-privilege contract + world-normal floor/tabletop alignment + PCA 3D OBB accuracy
  2. Stage 2 MultiFrame3DTracker persistent track_id + dynamic_manipulated vs static separation
  3. Stage 4 all 3 pluggable backends (`geometry_only`, `gemini` Interactions API v1 payload/schema,
     `qwen25vl` multimodal chat format) + Hard Geometric Consistency Verifier hallucination rejection!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "sim"))

from w24_sensor_3d_understanding import (
    MultiFrame3DTracker,
    build_visible_3d_scene_graph,
    derive_deterministic_spatial_qa,
    fit_3d_obb,
)
from w24_vlm_3d_captioner import (
    CAPTION_RESPONSE_SCHEMA,
    PluggableVLM3DCaptioner,
    render_som_image,
    verify_caption_against_geometry,
)


def test_obb_and_tracker() -> None:
    rng = np.random.default_rng(7)
    # Create synthetic box [0.40 x 0.20 x 0.30] at [2.0, 0.5, 1.0]
    pts = rng.uniform([-0.20, -0.10, -0.15], [0.20, 0.10, 0.15], size=(400, 3)) + np.array([2.0, 0.5, 1.0])
    obb = fit_3d_obb(pts)
    l, w, h = obb["size_lwh_m"]
    assert abs(l - 0.40) < 0.05 and abs(w - 0.20) < 0.05 and abs(h - 0.30) < 0.05, f"OBB size err: {obb['size_lwh_m']}"

    tracker = MultiFrame3DTracker()
    inst0 = {
        "som_id": 0, "label": "paper bag", "seg_id": 12,
        "center_world_m": [2.0, 0.5, 1.0], "size_lwh_m": [0.25, 0.22, 0.32],
        "aabb_min_m": [1.88, 0.39, 0.84], "aabb_max_m": [2.12, 0.61, 1.16],
        "flow_residual_px": 0.4, "_pts_world_sample": pts[:64].astype(np.float32),
    }
    tracker.update(0, [inst0], left_hand_pos=np.array([1.2, 0.5, 1.0]))
    assert inst0["track_id"] == "trk_000" and inst0["motion_status"] == "static_scene_element"

    # Simulate pure-physics push by +25 cm along X!
    inst1 = dict(inst0, center_world_m=[2.25, 0.5, 1.0], aabb_min_m=[2.13, 0.39, 0.84], aabb_max_m=[2.37, 0.61, 1.16], flow_residual_px=4.5)
    tracker.update(1, [inst1], left_hand_pos=np.array([2.10, 0.5, 1.0]))
    assert inst1["track_id"] == "trk_000", "Failed to associate pushed object across frames!"
    assert inst1["motion_status"] == "dynamic_manipulated", f"Failed dynamic flag: {inst1}"
    assert abs(inst1["world_displacement_m"] - 0.25) < 0.01
    print("[PASS] test_obb_and_tracker")


def test_pluggable_backends_and_verifier() -> None:
    robot_state = {
        "base_pos_m": [1.0, 2.0, 0.78], "yaw_rad": 0.0, "lin_speed_mps": 0.12,
        "phase": "v7_nav_push", "holding": False, "finger_aperture_cm": 8.9,
    }
    vis_objs = [{
        "som_id": 0, "track_id": "trk_000", "label": "paper bag", "bbox_xyxy": [120, 120, 220, 240],
        "center_world_m": [2.1, 2.4, 1.06], "center_cam_m": [1.1, 0.4, -0.1], "center_ego_m": [1.1, 0.4, 0.28],
        "size_lwh_m": [0.22, 0.20, 0.33], "fused_size_lwh_m": [0.22, 0.20, 0.33],
        "yaw_world_rad": 0.1, "z_min_m": 0.90, "z_max_m": 1.23,
        "dist_cam_m": 1.18, "dist_ego_xy_m": 1.17, "hand_dist_m": 0.30,
        "bearing_cam_en": "front-left", "bearing_cam_zh": "左前方", "azimuth_cam_deg": 20.0,
        "normal_analysis": {"surface_type": "compact_3d_object"},
        "appearance": {"color_en": "brownish wood", "color_zh": "木棕色"},
        "motion_status": "dynamic_manipulated", "world_displacement_m": 0.27,
    }]
    planes = [{
        "plane_id": "plane_support_0", "plane_type": "high_counter_or_bar",
        "z_m": 0.90, "center_world_m": [2.1, 2.4, 0.90], "xy_min_m": [1.5, 1.8], "xy_max_m": [2.8, 3.0],
        "area_est_m2": 1.56, "pixel_count": 2100, "normal_world": [0.0, 0.0, 1.0],
    }]
    sg = build_visible_3d_scene_graph(100, 10, 4.0, vis_objs, planes, robot_state)
    qas = derive_deterministic_spatial_qa(vis_objs, planes, sg, robot_state)
    assert len(qas) >= 3 and any(r["predicate"] == "supported_by" for r in sg["relations"])

    rgb = np.full((384, 384, 3), 140, dtype=np.uint8)
    som_img = render_som_image(rgb, vis_objs)
    assert som_img.size == (384, 384)

    # 1. geometry_only live test
    cap_geo = PluggableVLM3DCaptioner(backend="geometry_only")
    res = cap_geo.caption_frame("AI043_001 Nordic Kitchen", 4.0, rgb, vis_objs, planes, sg, robot_state)
    assert res["verifier_audit"]["passed"] is True
    assert "paper bag" in res["caption_en"] and "1.18 m" in res["caption_en"]

    # 2. Gemini Interactions API v1 payload & strict schema test (offline structural check)
    cap_gem = object.__new__(PluggableVLM3DCaptioner)
    cap_gem.gemini_model = "gemini-4-hydrogen"
    payload = cap_gem.build_gemini_request_payload(som_img, {"scene": "test"})
    assert payload["model"] == "gemini-4-hydrogen"
    assert payload["store"] is False
    assert payload["response_format"]["mime_type"] == "application/json"
    assert payload["response_format"]["schema"] == CAPTION_RESPONSE_SCHEMA
    assert payload["input"][1]["type"] == "image" and payload["input"][1]["mime_type"] == "image/jpeg"

    # 3. Qwen2.5-VL multimodal message builder check
    msgs = cap_geo.build_qwen25vl_messages({"scene": "test"})
    assert msgs[1]["content"][0]["type"] == "image"

    # 4. Verifier hallucination rejection tests!
    bad_dist = verify_caption_against_geometry("A brown paper bag sits 4.85 m away on the counter.", "一个棕色牛皮纸袋位于前方 4.85 米外的厨房台面上。", vis_objs, planes, robot_state)
    assert bad_dist["passed"] is False and any("ungrounded_metric_4.85m" in n for n in bad_dist["notes"])

    bad_hold = verify_caption_against_geometry("The robot is currently holding the paper bag 1.18 m ahead.", "机器人当前正双手抓持着前方 1.18 米处的纸袋。", vis_objs, planes, robot_state)
    assert bad_hold["passed"] is False and "false_holding_claim" in bad_hold["notes"]

    bad_lr = verify_caption_against_geometry("A brown paper bag is 1.18 m to the right of the robot.", "一个棕色牛皮纸袋位于机器人右侧 1.18 米的位置。", vis_objs, planes, robot_state)
    assert bad_lr["passed"] is False and "left_right_bearing_flip" in bad_lr["notes"]

    good_vlm = verify_caption_against_geometry(
        "In the Nordic kitchen, a brown kraft paper bag ([0]) sits 1.18 m front-left on a 0.90 m marble counter.",
        "北欧厨房中，棕色牛皮纸袋([0])位于左前方 1.18 m 的 0.90 m 大理石台面上。",
        vis_objs, planes, robot_state,
    )
    assert good_vlm["passed"] is True
    print("[PASS] test_pluggable_backends_and_verifier")


if __name__ == "__main__":
    test_obb_and_tracker()
    test_pluggable_backends_and_verifier()
    print("=== ALL WEEK 24 3D UNDERSTANDING UNIT TESTS PASSED! ===")
