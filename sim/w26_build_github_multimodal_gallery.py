"""Week 26: Build GitHub-Native Multi-View x Multi-Modal Visual Gallery (ZERO Rerun Install Required!).

Renders EVERY single camera view, dense geometric/motion/semantic sensor channel, reconstructed 3D
point cloud + PCA 3D OBB + Normal support plane BEV, 25 Hz 41-DoF LeRobot Parquet kinematics waveform,
and bilingual 3D Scene Understanding Caption + Spatial QA directly as GitHub-viewable artifacts:
  1. Per-Scene 10-Channel Animated Multimodal Dashboard (`assets/w26_<tag>_10ch_multimodal_v2.{gif,mp4}`):
     - Row 1: Third-Person PBR | Head 160-deg Fisheye + v2 Clean BBoxes | Chest 160-deg Inspire 5F | Telemetry HUD
     - Row 2: Metric Depth | World Surface Normals (+Z=Blue) | Dense Optical Flow | Instance Seg | Live 3D OBB/Cloud BEV
     - Row 3: Bilingual Dense 3D Caption (EN + ZH) + Auto-Derived 3D Spatial QA + Consistency Verifier
  2. Per-Scene High-Res 12-Panel Full-Modality Contact Board (`assets/w26_multimodal_board_<tag>.png`):
     - Adds 2x Undistorted 94-deg Pinhole Views (Left/Right), Chest Depth/Seg split, AND 25 Hz 41-DoF Parquet Plot!
  3. Complete GitHub Markdown Explorer Page (`docs/MULTIMODAL_GALLERY.md`) with expandable live JSONL samples!
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "sim"))

from w17_export_lerobot_dataset import (
    _colorize_depth,
    _colorize_flow,
    _colorize_normal,
    _colorize_seg,
    _encode_mp4,
    _get_font,
)
from w24_run_3d_understanding_pipeline import _render_bev_panel
from w24_sensor_3d_understanding import (
    compute_world_points_and_normals,
    fisheye_equidistant_rays_local,
)
from w24_vlm_3d_captioner import render_som_image
from w25_v2_semantic_grounding import FisheyeToPinholeProjector


def _wrap_text_clip(txt: str, max_chars: int) -> str:
    txt = str(txt).replace("\n", " ").strip()
    return txt if len(txt) <= max_chars else (txt[: max_chars - 3] + "...")


def _render_parquet_kinematics_panel(
    parquet_path: Path,
    cur_ts: float,
    scene_title: str,
    width_px: int = 800,
    height_px: int = 320,
) -> Image.Image:
    """Plot actual 25 Hz 41-DoF LeRobot Parquet waveforms (joints + Inspire 5-finger aperture + holding)."""
    tbl = pq.read_table(parquet_path)
    ts = tbl["timestamp"].to_numpy().astype(np.float64)
    q41 = np.array(tbl["observation.state"].to_pylist(), dtype=np.float32)  # [T, 41]
    ap = tbl["finger_aperture_cm"].to_numpy().astype(np.float32)
    hold = tbl["holding_target"].to_numpy().astype(np.int8)
    bpos = np.array(tbl["base_pos_m"].to_pylist(), dtype=np.float32)

    dpi = 100
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(width_px / dpi, height_px / dpi), dpi=dpi, sharex=True)
    fig.patch.set_facecolor("#0f131c")
    for ax in (ax1, ax2):
        ax.set_facecolor("#141926")
        ax.grid(True, color="#253048", lw=0.6, alpha=0.65)
        ax.tick_params(colors="#a8b8d0", labelsize=8)
        ax.axvline(cur_ts, color="#ff4876", ls="--", lw=1.4, alpha=0.95)

    # Top: Key body & arm joint angles (rad) + pelvis Z
    ax1.plot(ts, q41[:, 3], color="#40e0ff", lw=1.2, label="left_knee (rad)")
    ax1.plot(ts, q41[:, 9], color="#78f58c", lw=1.2, label="right_knee (rad)")
    if q41.shape[1] >= 25:
        ax1.plot(ts, q41[:, 22], color="#ffc340", lw=1.2, label="R_shoulder_pitch (rad)")
    ax1.plot(ts, bpos[:, 2], color="#c482ff", lw=1.2, ls=":", label="pelvis_z (m)")
    ax1.set_title(f"12. LeRobot v2 Parquet 25 Hz 41-DoF Proprioception & Inspire 5F Kinematics ({scene_title})", color="#80f0c8", fontsize=9.5, pad=4)
    ax1.set_ylabel("Joint / Z", color="#a8b8d0", fontsize=8)
    ax1.legend(loc="upper right", ncol=4, fontsize=7, facecolor="#0e131d", edgecolor="#304060", labelcolor="#dce6f5")

    # Bottom: Inspire 5-Finger Aperture (cm) & True-Contact Holding Span
    ax2.plot(ts, ap, color="#ff9f43", lw=1.5, label="Inspire 5F Aperture (cm)")
    if np.any(hold == 1):
        ax2.fill_between(ts, 0, np.max(ap) * 1.08, where=(hold == 1), color="#ff4876", alpha=0.22, label="True-Contact Holding")
    ax2.set_ylabel("Aperture (cm)", color="#a8b8d0", fontsize=8)
    ax2.set_xlabel("Episode Time (s) @ 25 Hz  (Red Dashed Line = Displayed Keyframe)", color="#a8b8d0", fontsize=8)
    ax2.legend(loc="upper right", ncol=2, fontsize=7.5, facecolor="#0e131d", edgecolor="#304060", labelcolor="#dce6f5")

    fig.tight_layout(pad=0.6)
    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return Image.fromarray(arr).resize((width_px, height_px))


def build_scene_gallery(
    scene_tag: str,
    scene_title: str,
    ep_idx: int,
    ep_id: str,
    prompt_str: str,
    rdir: Path,
    traj_npz: Path,
    ds_root: Path,
    assets_dir: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ep_tag = f"episode_{ep_idx:06d}"
    rmeta = json.loads((rdir / "render_metadata.json").read_text())
    palette = json.loads((rdir / "segmentation_palette.json").read_text())
    u3d_rows = [json.loads(l) for l in (ds_root / f"annotations/{ep_tag}/understanding_3d.jsonl").read_text().splitlines() if l.strip()]
    b2d_rows = [json.loads(l) for l in (ds_root / f"annotations/{ep_tag}/bboxes_2d.jsonl").read_text().splitlines() if l.strip()]
    pq_path = ds_root / f"data/chunk-000/{ep_tag}.parquet"

    tr = np.load(traj_npz, allow_pickle=True)
    base_pos = tr["base_pos"].astype(np.float64)
    kf_indices = rmeta["keyframe_indices"]
    h_cams = rmeta["cameras"]["head_fisheye"]
    rays_local, valid_fe, _ = fisheye_equidistant_rays_local(384, 384, 160.0)
    proj_2view = FisheyeToPinholeProjector(384, 160.0, 256, 94.0, (-34.0, 34.0))

    font_xs, font_sm, font_md = _get_font(11), _get_font(13), _get_font(14)
    dash_frames: list[np.ndarray] = []

    best_board_score = -1.0
    best_board_data: dict[str, Any] | None = None

    for ki, fi in enumerate(kf_indices):
        u3d = u3d_rows[ki]
        b2d = b2d_rows[ki]
        ts = float(u3d["timestamp_s"])
        rstate = u3d["robot_ego_state"]
        vis_objs = u3d["visible_objects_3d"]
        planes = u3d["dominant_planes_3d"]
        sg = u3d["visible_scene_graph_3d"]
        cap = u3d["frame_dense_caption"]
        qas = u3d["spatial_qa_pairs"]
        ver = u3d["verifier_audit"]

        tp_rgb = np.asarray(Image.open(rdir / f"cameras/third_person/rgb/frame_{ki:04d}.png").convert("RGB"))
        hd_rgb = np.asarray(Image.open(rdir / f"cameras/head_fisheye/rgb/frame_{ki:04d}.png").convert("RGB"))
        ch_rgb = np.asarray(Image.open(rdir / f"cameras/chest_fisheye/rgb/frame_{ki:04d}.png").convert("RGB"))
        hd_dep = np.load(rdir / f"cameras/head_fisheye/depth/frame_{ki:04d}.npy").astype(np.float32)
        hd_flw = np.load(rdir / f"cameras/head_fisheye/flow/frame_{ki:04d}.npy").astype(np.float32)
        hd_seg = np.load(rdir / f"cameras/head_fisheye/seg/frame_{ki:04d}.npy")
        ch_dep = np.load(rdir / f"cameras/chest_fisheye/depth/frame_{ki:04d}.npy").astype(np.float32)
        ch_seg = np.load(rdir / f"cameras/chest_fisheye/seg/frame_{ki:04d}.npy")

        cam_pos = np.array(h_cams[ki]["cam_pos_m"], dtype=np.float64)
        cam_R = np.array(h_cams[ki]["cam_R_c2w"], dtype=np.float64)
        _, _, nrm_world, _ = compute_world_points_and_normals(hd_dep, rays_local, valid_fe, cam_pos, cam_R)

        # Render live BEV 3D map for EVERY frame (so animated GIF shows live 3D OBBs moving!)
        bev_im = _render_bev_panel(
            np.array(rstate["base_pos_m"]), float(rstate["yaw_rad"]), base_pos[:, :2],
            planes, vis_objs, sg, scene_title, width_px=352, height_px=316,
        )

        # --- Compose 1440 x 860 10-Channel v2 Broadcast Dashboard ---
        canvas = Image.new("RGB", (1440, 860), (13, 17, 25))
        dr = ImageDraw.Draw(canvas)

        # Row 1 (y=0..340): 3 Synced PBR Camera Views + Telemetry HUD
        canvas.paste(Image.fromarray(tp_rgb).resize((520, 316)), (0, 24))
        dr.rectangle([0, 0, 520, 24], fill=(10, 14, 22))
        dr.text((8, 5), f"1. Third-Person PBR ({scene_title}) | t={ts:5.1f}s | {rstate['phase'][:20]}", fill=(120, 245, 195), font=font_sm)

        som_im = render_som_image(hd_rgb, vis_objs).resize((316, 316))
        canvas.paste(som_im, (520, 24))
        dr.rectangle([520, 0, 836, 24], fill=(10, 14, 22))
        dr.text((528, 5), f"2. Head 160-deg PBR + v2 BBoxes ({len(vis_objs)})", fill=(100, 225, 255), font=font_sm)

        canvas.paste(Image.fromarray(ch_rgb).resize((316, 316)), (836, 24))
        dr.rectangle([836, 0, 1152, 24], fill=(10, 14, 22))
        dr.text((844, 5), "3. Chest 160-deg PBR (Inspire 5F)", fill=(185, 215, 255), font=font_sm)

        # Telemetry HUD (x=1152..1440, y=0..340)
        dr.rectangle([1152, 0, 1440, 24], fill=(10, 14, 22))
        dr.text((1160, 5), "4. 41-DoF & v2 Semantic HUD", fill=(255, 215, 115), font=font_sm)
        dr.rectangle([1156, 28, 1436, 336], fill=(19, 25, 37), outline=(52, 68, 98))
        sigs = [float(d.get("siglip_pbr_conf", 0.0)) for d in b2d.get("zero_privilege_detections", [])]
        msig = float(np.mean(sigs)) if sigs else 0.0
        hud_lines = [
            (f"Scene: {scene_title[:24]}", (220, 232, 248)),
            (f"Episode: {ep_tag} (KF {ki+1}/{len(kf_indices)})", (165, 200, 235)),
            (f"Ego XY: ({rstate['base_pos_m'][0]:.2f}, {rstate['base_pos_m'][1]:.2f}) m", (120, 245, 195)),
            (f"Speed: {rstate['lin_speed_mps']:.2f} m/s | Hold: {'YES' if rstate['holding'] else 'NO'}", (255, 210, 95)),
            (f"Inspire 5F Aperture: {rstate['finger_aperture_cm']:.1f} cm", (255, 175, 100)),
            (f"v2 Zero-Priv Objs: {len(vis_objs)} (SigLIP {msig:.2f})", (100, 230, 255)),
            (f"Normal Support Planes: {len(planes)}", (135, 210, 255)),
            (f"Visible 3D Relations: {len(sg['relations'])}", (205, 180, 255)),
            (f"3D Spatial QA Pairs: {len(qas)}", (145, 245, 165)),
            (f"Consistency Audit: {'100% PASS' if ver['passed'] else 'FAIL'}", (95, 250, 155)),
            ("Zero-Teleport Pure Physics: YES", (95, 250, 155)),
        ]
        yc = 38
        for txt_h, col_h in hud_lines:
            dr.text((1166, yc), txt_h, fill=col_h, font=font_sm)
            yc += 26

        # Row 2 (y=340..680): 5 Dense Geometric/Motion/Semantic Channels + Live 3D BEV!
        dense_panels = [
            ("5. Metric Depth (0..6.5m)", _colorize_depth(hd_dep, 6.5), (255, 190, 90)),
            ("6. World Normals (+Z=Blue)", _colorize_normal(nrm_world.astype(np.float32)), (150, 225, 255)),
            ("7. Dense Optical Flow (HSV)", _colorize_flow(hd_flw), (255, 130, 220)),
            ("8. Instance Segmentation", _colorize_seg(hd_seg, palette), (130, 255, 160)),
        ]
        for pi_d, (t_d, arr_d, c_d) in enumerate(dense_panels):
            xo = pi_d * 272
            dr.rectangle([xo, 340, xo + 272, 364], fill=(10, 14, 22))
            dr.text((xo + 8, 345), t_d, fill=c_d, font=font_sm)
            canvas.paste(Image.fromarray(arr_d).resize((272, 316)), (xo, 364))

        dr.rectangle([1088, 340, 1440, 364], fill=(10, 14, 22))
        dr.text((1096, 345), "9. Live 3D Point Clouds + PCA OBBs + SG", fill=(120, 245, 195), font=font_sm)
        canvas.paste(bev_im, (1088, 364))

        # Row 3 (y=680..860): Bilingual Dense 3D Scene Understanding Caption + Spatial QA!
        dr.rectangle([0, 680, 1440, 860], fill=(10, 13, 20), outline=(48, 66, 98))
        dr.text((12, 688), f"10. ZERO-PRIVILEGE 3D SCENE UNDERSTANDING CAPTION & QA | NL Prompt: {_wrap_text_clip(prompt_str, 72)}", fill=(110, 245, 200), font=font_sm)
        dr.text((12, 712), f"EN: {_wrap_text_clip(cap['en'], 132)}", fill=(235, 242, 252), font=font_sm)
        dr.text((12, 736), f"ZH: {_wrap_text_clip(cap['zh'], 78)}", fill=(255, 225, 145), font=font_sm)
        if qas:
            q0 = qas[0]
            dr.text((12, 766), f"3D-QA Q: {_wrap_text_clip(q0['question_en'], 128)}", fill=(135, 215, 255), font=font_sm)
            dr.text((12, 788), f"3D-QA A: {_wrap_text_clip(q0['answer_en'], 128)}", fill=(185, 235, 255), font=font_sm)
            if len(qas) > 1:
                q1 = qas[1]
                dr.text((12, 816), f"3D-Topology QA: {_wrap_text_clip(q1['question_zh'] + ' -> ' + q1['answer_zh'], 78)}", fill=(165, 245, 190), font=font_sm)
        dr.text((12, 840), "Modalities synced in LeRobot v2 Parquet + JSONL + Rerun .rrd: 3x PBR RGB | 2x Depth | World Normals | Optical Flow | 2x Seg | 3D Point Clouds & OBBs | 41-DoF Joints", fill=(130, 145, 175), font=font_xs)

        dash_frames.append(np.asarray(canvas))

        # Score frame for selecting best high-res 12-Panel Full-Modality Static Contact Board!
        tp_std = float(tp_rgb.std())
        sc_b = len(vis_objs) * 3.0 + len(planes) * 1.5 + (0.25 * tp_std) + (3.0 if rstate["holding"] else 0.0)
        if sc_b > best_board_score:
            best_board_score = sc_b
            best_board_data = dict(
                ki=ki, fi=fi, ts=ts, rstate=rstate, vis_objs=vis_objs, planes=planes, sg=sg, cap=cap, qas=qas,
                tp_rgb=tp_rgb, hd_rgb=hd_rgb, ch_rgb=ch_rgb, hd_dep=hd_dep, nrm_world=nrm_world,
                hd_flw=hd_flw, hd_seg=hd_seg, ch_dep=ch_dep, ch_seg=ch_seg,
            )

    # Save HD MP4 (1440x860 @ 4 fps) + GitHub-ready Animated GIF (780x466, 18 frames @ 300ms)
    out_mp4 = assets_dir / f"w26_{scene_tag}_10ch_multimodal_v2.mp4"
    out_gif = assets_dir / f"w26_{scene_tag}_10ch_multimodal_v2.gif"
    tmp_dir = assets_dir / f"_tmp_w26_{scene_tag}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for i, arr in enumerate(dash_frames):
        Image.fromarray(arr).save(str(tmp_dir / f"frame_{i:04d}.png"))
    _encode_mp4(tmp_dir, out_mp4, fps=4.0)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    gif_step = max(1, len(dash_frames) // 18)
    gif_imgs = [Image.fromarray(f).resize((780, 466), Image.Resampling.LANCZOS) for f in dash_frames[::gif_step]]
    gif_imgs[0].save(str(out_gif), save_all=True, append_images=gif_imgs[1:], duration=300, loop=0, optimize=True)

    # --- Build High-Res 1600 x 1060 12-Panel Full-Modality Static Contact Board ---
    bd = best_board_data
    assert bd is not None
    board = Image.new("RGB", (1600, 1080), (13, 17, 25))
    dr_b = ImageDraw.Draw(board)

    # Top Title Banner (y=0..36)
    dr_b.rectangle([0, 0, 1600, 36], fill=(17, 23, 35))
    dr_b.text((14, 10), f"FULL 12-MODALITY MULTI-VIEW DATASET SNAPSHOT — {scene_title} ({ep_id} | t={bd['ts']:.2f}s | 100% Zero-Privilege v2)", fill=(110, 245, 200), font=font_md)

    # Row 1 (y=36..356): ALL 5 RGB & Undistorted Pinhole Views (5 x 320px = 1600px!)
    views_ph = proj_2view.warp_rgb_and_mask(bd["hd_rgb"], np.zeros(bd["hd_rgb"].shape[:2], dtype=bool))
    row1 = [
        ("1. Third-Person SAPIEN 3 PBR", Image.fromarray(bd["tp_rgb"]).resize((320, 296)), (120, 245, 195)),
        (f"2. Head 160-deg Fisheye + v2 ({len(bd['vis_objs'])} objs)", render_som_image(bd["hd_rgb"], bd["vis_objs"]).resize((320, 296)), (100, 225, 255)),
        ("3. Undistorted 94-deg Left (-34 deg)", Image.fromarray(views_ph[0][0]).resize((320, 296)), (140, 220, 255)),
        ("4. Undistorted 94-deg Right (+34 deg)", Image.fromarray(views_ph[1][0]).resize((320, 296)), (140, 220, 255)),
        ("5. Chest 160-deg Fisheye (Inspire 5F)", Image.fromarray(bd["ch_rgb"]).resize((320, 296)), (195, 215, 255)),
    ]
    for ci, (lbl, im, col) in enumerate(row1):
        xo = ci * 320
        dr_b.rectangle([xo, 36, xo + 320, 60], fill=(10, 14, 22))
        dr_b.text((xo + 8, 41), lbl, fill=col, font=font_sm)
        board.paste(im, (xo, 60))

    # Row 2 (y=356..676): ALL 5 Dense Geometric / Motion / Semantic Sensor Channels (Head + Chest!)
    ch_dep_vis = _colorize_depth(bd["ch_dep"], 4.5)
    ch_seg_vis = _colorize_seg(bd["ch_seg"], palette)
    ch_split = np.concatenate([ch_dep_vis[:, :128], ch_seg_vis[:, 128:]], axis=1)  # clean left=Depth | right=Seg split!
    row2 = [
        ("6. Head Metric Depth (0..6.5m)", Image.fromarray(_colorize_depth(bd["hd_dep"], 6.5)).resize((320, 296)), (255, 190, 90)),
        ("7. Head World Surface Normals (+Z=Blue)", Image.fromarray(_colorize_normal(bd["nrm_world"].astype(np.float32))).resize((320, 296)), (150, 225, 255)),
        ("8. Head Dense Optical Flow (HSV)", Image.fromarray(_colorize_flow(bd["hd_flw"])).resize((320, 296)), (255, 130, 220)),
        ("9. Head Instance Segmentation", Image.fromarray(_colorize_seg(bd["hd_seg"], palette)).resize((320, 296)), (130, 255, 160)),
        ("10. Chest Depth (L) | Chest Seg (R)", Image.fromarray(ch_split).resize((320, 296)), (255, 210, 140)),
    ]
    for ci, (lbl, im, col) in enumerate(row2):
        xo = ci * 320
        dr_b.rectangle([xo, 356, xo + 320, 380], fill=(10, 14, 22))
        dr_b.text((xo + 8, 361), lbl, fill=col, font=font_sm)
        board.paste(im, (xo, 380))

    # Row 3 (y=676..1000): Left = 3D Point Clouds + PCA OBBs + Normal Planes BEV | Right = 25 Hz 41-DoF Parquet Waveforms!
    bev_hi = _render_bev_panel(
        np.array(bd["rstate"]["base_pos_m"]), float(bd["rstate"]["yaw_rad"]), base_pos[:, :2],
        bd["planes"], bd["vis_objs"], bd["sg"], scene_title, width_px=800, height_px=320,
    )
    pq_im = _render_parquet_kinematics_panel(pq_path, bd["ts"], scene_title, width_px=800, height_px=320)
    board.paste(bev_hi, (0, 676))
    board.paste(pq_im, (800, 676))

    # Bottom Caption & QA Strip (y=996..1080)
    dr_b.rectangle([0, 996, 1600, 1080], fill=(10, 13, 20), outline=(48, 66, 98))
    dr_b.text((12, 1002), f"DENSE 3D CAPTION (EN): {_wrap_text_clip(bd['cap']['en'], 146)}", fill=(235, 242, 252), font=font_sm)
    dr_b.text((12, 1024), f"DENSE 3D CAPTION (ZH): {_wrap_text_clip(bd['cap']['zh'], 86)}", fill=(255, 225, 145), font=font_sm)
    if bd["qas"]:
        q0 = bd["qas"][0]
        dr_b.text((12, 1050), f"AUTO-DERIVED 3D SPATIAL QA: {_wrap_text_clip(q0['question_en'] + '  ==>  ' + q0['answer_en'], 144)}", fill=(135, 225, 255), font=font_sm)

    out_board = assets_dir / f"w26_multimodal_board_{scene_tag}.png"
    board.save(str(out_board), optimize=True)

    # Extract concise JSON sample for docs/MULTIMODAL_GALLERY.md
    sample_obj = bd["vis_objs"][0] if bd["vis_objs"] else {}
    sample_qa = bd["qas"][0] if bd["qas"] else {}
    print(
        f"  [{scene_tag}] MP4={out_mp4.stat().st_size/1e6:.2f}MB | GIF={out_gif.stat().st_size/1e6:.2f}MB | "
        f"BOARD={out_board.stat().st_size/1e6:.2f}MB | hero_kf={bd['ki']} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return {
        "scene_tag": scene_tag,
        "scene_title": scene_title,
        "ep_id": ep_id,
        "ep_tag": ep_tag,
        "prompt": prompt_str,
        "hero_kf": bd["ki"],
        "hero_ts": bd["ts"],
        "mp4_rel": f"assets/{out_mp4.name}",
        "gif_rel": f"assets/{out_gif.name}",
        "board_rel": f"assets/{out_board.name}",
        "rrd_w24_rel": f"docs/lerobot_v2_w24_3d_understanding/w24_3d_understanding_{ep_id}.rrd",
        "rrd_w23_rel": f"docs/lerobot_v2_w23_multiscene/{ep_id}.rrd",
        "mp4_mb": round(out_mp4.stat().st_size / 1e6, 2),
        "gif_mb": round(out_gif.stat().st_size / 1e6, 2),
        "board_mb": round(out_board.stat().st_size / 1e6, 2),
        "n_vis_objs": len(bd["vis_objs"]),
        "n_planes": len(bd["planes"]),
        "n_rels": len(bd["sg"]["relations"]),
        "caption_en": bd["cap"]["en"],
        "caption_zh": bd["cap"]["zh"],
        "sample_obj": sample_obj,
        "sample_qa": sample_qa,
    }


def write_multimodal_gallery_md(entries: list[dict[str, Any]], out_md: Path) -> None:
    lines = [
        "# OmniEmbodiedAISimulation — Multi-View × Multi-Modal Dataset Visual Explorer (GitHub Native)",
        "",
        "> **无需本地安装 Rerun，直接在 GitHub 网页浏览全部 3 套真实 3D 资产的完整多视角 × 多模态传感器流、纯传感器重构 3D 点云/OBB、25 Hz 41-DoF Parquet 运动学曲线与逐帧零幻觉 3D 场景理解标注！**",
        ">",
        "> - **数据源**：[`docs/lerobot_v2_w23_multiscene/`](lerobot_v2_w23_multiscene/)（LeRobot v2 / Apache Parquet `8,485` 帧 @ 25 Hz）+ [`docs/lerobot_v2_w24_3d_understanding/`](lerobot_v2_w24_3d_understanding/)（Rerun `.rrd` + `understanding_3d.jsonl`）",
        "> - **涵盖的 12 个同步通道**：① 第三视角 SAPIEN 3 PBR RGB ② 头部 `160°` 鱼眼 PBR + v2 零特权 Set-of-Mark 2D 框 ③ 左前 `94°` 去畸变针孔视图 ④ 右前 `94°` 去畸变针孔视图 ⑤ 胸部 `160°` 鱼眼（Inspire 五指特写）⑥ 头部米制深度 ⑦ 头部世界系表面法向（`+Z` 蓝色水平支撑面）⑧ 头部稠密光流 ⑨ 头部实例分割 ⑩ 胸部深度与分割 ⑪ 纯传感器反投影 3D 点云 + PCA 3D OBB + 法向支撑面 + 可见 3D Scene Graph ⑫ 25 Hz 41-DoF 关节与五指开度 Parquet 曲线 + 中英双语 3D Caption & Spatial QA。",
        "",
        "## 一、三套场景多模态总览导航",
        "",
        "| 场景资产 | 自然语言指令 | 10 通道动态展示 | 12 通道全分辨率图板 | Rerun 3D 理解 `.rrd` |",
        "|---|---|---|---|---|",
    ]
    for e in entries:
        lines.append(
            f"| **{e['scene_title']}** | {e['prompt']} | [🎬 HD MP4 ({e['mp4_mb']} MB)](../{e['mp4_rel']}) | [🖼️ 12-Panel Board ({e['board_mb']} MB)](../{e['board_rel']}) | [`w24_3d_understanding`](../{e['rrd_w24_rel']}) · [`w23_full`](../{e['rrd_w23_rel']}) |"
        )
    lines.append("")

    for idx, e in enumerate(entries, start=1):
        lines.extend([
            "---",
            "",
            f"## {idx}. {e['scene_title']}（`{e['ep_id']}`）",
            "",
            f"- **自然语言任务**：`{e['prompt']}`",
            f"- **10 通道动态同步预览**（含 3 视角 PBR + Depth / World Normals / Optical Flow / Instance Seg + 实时 3D 点云/OBB BEV + 41-DoF HUD + 3D Caption/QA）· [🎬 下载 1440×860 高清 MP4 (`{e['mp4_mb']} MB`)](../{e['mp4_rel']})",
            "",
            f"![{e['scene_title']} 10-Channel Animated Multimodal Showcase](../{e['gif_rel']})",
            "",
            f"- **12 通道全分辨率单帧全景图板**（`t = {e['hero_ts']:.2f}s`，额外展示去畸变左右 `94°` 针孔视图、胸部 Depth/Seg 以及 25 Hz 41-DoF Parquet 关节/手指开度波形）：",
            "",
            f"![{e['scene_title']} 12-Panel Full-Modality Board](../{e['board_rel']})",
            "",
            "<details>",
            f"<summary><b>📄 展开查看该帧（t={e['hero_ts']:.2f}s）原始零特权 3D 场景理解标注 JSON（understanding_3d.jsonl & 3D Spatial QA）</b></summary>",
            "",
            f"**Dense 3D Caption (EN)**: {e['caption_en']}",
            "",
            f"**Dense 3D Caption (ZH)**: {e['caption_zh']}",
            "",
            "**Sample Reconstructed 3D Object (`visible_objects_3d[0]`)**:",
            "```json",
            json.dumps(e["sample_obj"], indent=2, ensure_ascii=False),
            "```",
            "",
            "**Sample Auto-Derived 3D Spatial QA (`spatial_qa_pairs[0]`)**:",
            "```json",
            json.dumps(e["sample_qa"], indent=2, ensure_ascii=False),
            "```",
            "",
            "</details>",
            "",
        ])

    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"=== WROTE GITHUB GALLERY DOC: {out_md} ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Week 26: Build GitHub-Native 10-Channel Animated & 12-Panel Full-Modality Gallery")
    ap.add_argument("--renders_root", required=True)
    ap.add_argument("--recordings_root", required=True)
    ap.add_argument("--dataset_root", required=True)
    ap.add_argument("--assets_dir", required=True)
    ap.add_argument("--out_gallery_md", required=True)
    args = ap.parse_args()

    r_root = Path(args.renders_root).expanduser().resolve()
    rec_root = Path(args.recordings_root).expanduser().resolve()
    ds_root = Path(args.dataset_root).expanduser().resolve()
    a_dir = Path(args.assets_dir).expanduser().resolve()
    a_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        (
            "ai55",
            "AI55_002 Wine Lounge",
            0,
            "w23_ep00_ai55_multi_obj_chain",
            "把吧台上的摆件推一下 ｜ 把28号雕塑推一下并庆祝 ｜ 摸29号雕塑挥手 ｜ 把摆件搬到咖啡桌放稳并挥手",
        ),
        (
            "ai043",
            "AI043_001 Nordic Kitchen",
            2,
            "w23_ep02_ai043_paperbag_push",
            "把台面上的牛皮纸袋推一下，然后挥挥手",
        ),
        (
            "studio",
            "3FO4K5IX34GN OpenUSD Studio",
            4,
            "w23_ep04_studio_box32_toy_chain",
            "把32号纸箱推一下 ｜ 走到玩具旁边摸一下，再挥挥手",
        ),
    ]

    entries = []
    for tag, title, ei, ep_id, prompt in jobs:
        entries.append(
            build_scene_gallery(
                scene_tag=tag,
                scene_title=title,
                ep_idx=ei,
                ep_id=ep_id,
                prompt_str=prompt,
                rdir=r_root / ep_id,
                traj_npz=rec_root / f"{ep_id}_traj_25hz.npz",
                ds_root=ds_root,
                assets_dir=a_dir,
            )
        )

    write_multimodal_gallery_md(entries, Path(args.out_gallery_md).expanduser().resolve())
    print("=== WEEK 26 GITHUB-NATIVE MULTIMODAL GALLERY COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
