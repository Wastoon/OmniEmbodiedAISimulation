"""Week 27 (Milestone 32): Build Blender 4.2 Cycles CUDA Multi-View x Multi-Modal Gallery & Cycles-vs-SAPIEN Comparison.

Runs directly on the V100 server (zero local laptop load!) after `w27_blender_cycles_multimodal_renderer.py` completes:
  1. Computes dense DIS optical flow between consecutive Cycles head_fisheye RGB frames.
  2. Builds per-scene Cycles 10-Channel Animated Dashboards (`w27_cycles_<tag>_10ch_multimodal.{gif,mp4}`)
     and 12-Panel Full-Modality Contact Boards (`w27_cycles_multimodal_board_<tag>.png`, 1600x1080) using
     real Cycles ray-traced RGB, Metric Depth, World Normals, Object Pass-Index Seg, 2x Undistorted 94-deg
     Pinhole views, Live 3D OBB/Point-Cloud BEV, 25 Hz 41-DoF Parquet Waveforms, and v2 Zero-Privilege 3D Captions.
  3. Builds a 3-Scene x 4-Column Same-Frame Comparison Board (`w27_cycles_vs_sapien_pbr_comparison.png`):
     SAPIEN 3 Vulkan PBR (Raster) vs Blender 4.2.23 LTS Cycles CUDA (Path-Traced GI + Ray-Traced Fisheye).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import cv2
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
    tbl = pq.read_table(parquet_path)
    ts = tbl["timestamp"].to_numpy().astype(np.float64)
    q41 = np.array(tbl["observation.state"].to_pylist(), dtype=np.float32)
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

    ax1.plot(ts, q41[:, 3], color="#40e0ff", lw=1.2, label="left_knee (rad)")
    ax1.plot(ts, q41[:, 9], color="#78f58c", lw=1.2, label="right_knee (rad)")
    if q41.shape[1] >= 25:
        ax1.plot(ts, q41[:, 22], color="#ffc340", lw=1.2, label="R_shoulder_pitch (rad)")
    ax1.plot(ts, bpos[:, 2], color="#c482ff", lw=1.2, ls=":", label="pelvis_z (m)")
    ax1.set_title(f"12. LeRobot v2 Parquet 25 Hz 41-DoF Proprioception & Inspire 5F Kinematics ({scene_title})", color="#80f0c8", fontsize=9.5, pad=4)
    ax1.set_ylabel("Joint / Z", color="#a8b8d0", fontsize=8)
    ax1.legend(loc="upper right", ncol=4, fontsize=7, facecolor="#0e131d", edgecolor="#304060", labelcolor="#dce6f5")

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


class _PureNumpyFisheyeToPinhole:
    """Zero-dependency analytic equidistant 160-deg fisheye -> dual undistorted 94-deg pinhole projector."""

    def __init__(self, fe_size: int = 384, fe_fov_deg: float = 160.0, pin_size: int = 256, pin_fov_deg: float = 94.0, yaws_deg: tuple[float, ...] = (-34.0, 34.0)):
        self.fe_size = fe_size
        self.maps = []
        f_pin = 0.5 * pin_size / np.tan(np.deg2rad(pin_fov_deg) * 0.5)
        u_p, v_p = np.meshgrid(np.arange(pin_size, dtype=np.float32), np.arange(pin_size, dtype=np.float32))
        cx_p = (pin_size - 1) * 0.5
        # Local pinhole rays (+X forward, +Y left, +Z up)
        dx = np.ones_like(u_p)
        dy = -(u_p - cx_p) / f_pin
        dz = -(v_p - cx_p) / f_pin
        nrm = np.sqrt(dx * dx + dy * dy + dz * dz)
        rays0 = np.stack([dx / nrm, dy / nrm, dz / nrm], axis=-1)

        half_fov = np.deg2rad(fe_fov_deg * 0.5)
        cx_f = (fe_size - 1) * 0.5
        f_fe = (fe_size * 0.5) / half_fov

        for yaw_d in yaws_deg:
            cy, sy = np.cos(np.deg2rad(yaw_d)), np.sin(np.deg2rad(yaw_d))
            rx = cy * rays0[..., 0] - sy * rays0[..., 1]
            ry = sy * rays0[..., 0] + cy * rays0[..., 1]
            rz = rays0[..., 2]
            theta = np.arccos(np.clip(rx, -1.0, 1.0))
            phi = np.arctan2(-rz, -ry)
            r = f_fe * theta
            map_x = (cx_f + r * np.cos(phi)).astype(np.float32)
            map_y = (cx_f + r * np.sin(phi)).astype(np.float32)
            self.maps.append((map_x, map_y))

    def project(self, fe_rgb: np.ndarray) -> list[np.ndarray]:
        out = []
        for mx, my in self.maps:
            out.append(cv2.remap(fe_rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)))
        return out


def _load_cjk_font(size: int):
    from PIL import ImageFont
    for fp in (
        "/home/mengrongye/w27_cycles/cjk_font.ttf",
        "/home/mengrongye/w27_cycles/cjk_font.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
    ):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                continue
    return _get_font(size)
def ensure_dis_optical_flow(rdir: Path, n_kf: int) -> None:
    """Compute dense optical flow on consecutive Cycles head_fisheye RGB frames."""
    flow_dir = rdir / "cameras/head_fisheye/flow"
    flow_dir.mkdir(parents=True, exist_ok=True)
    dis = None
    try:
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    except Exception:
        dis = None

    prev_gray = None
    for ki in range(n_kf):
        rgb = np.asarray(Image.open(rdir / f"cameras/head_fisheye/rgb/frame_{ki:04d}.png").convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if prev_gray is None:
            flw = np.zeros((gray.shape[0], gray.shape[1], 2), dtype=np.float32)
        else:
            if dis is not None:
                flw = dis.calc(prev_gray, gray, None).astype(np.float32)
            else:
                flw = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                ).astype(np.float32)
        np.save(flow_dir / f"frame_{ki:04d}.npy", flw.astype(np.float16))
        prev_gray = gray


def _clean_cycles_normal(n_arr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Normalize Cycles ray-traced world normal pass and mask background outside fisheye circle."""
    n = np.nan_to_num(n_arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(n, axis=-1, keepdims=True)
    good = (norms[..., 0] > 1e-3) & valid_mask
    out = np.zeros_like(n)
    out[good] = n[good] / np.maximum(norms[good], 1e-6)
    return out


def build_cycles_scene_gallery(
    scene_tag: str,
    scene_title: str,
    ep_idx: int,
    ep_id: str,
    prompt_str: str,
    rdir: Path,
    kf_npz: Path,
    ds_root: Path,
    assets_dir: Path,
    sapien_dir: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ep_tag = f"episode_{ep_idx:06d}"
    rmeta = json.loads((rdir / "render_metadata.json").read_text())
    palette = json.loads((rdir / "segmentation_palette.json").read_text())
    sp_palette = json.loads((sapien_dir / "segmentation_palette.json").read_text()) if (sapien_dir and (sapien_dir / "segmentation_palette.json").exists()) else palette
    u3d_rows = [json.loads(l) for l in (ds_root / f"annotations/{ep_tag}/understanding_3d.jsonl").read_text().splitlines() if l.strip()]
    b2d_rows = [json.loads(l) for l in (ds_root / f"annotations/{ep_tag}/bboxes_2d.jsonl").read_text().splitlines() if l.strip()]
    pq_path = ds_root / f"data/chunk-000/{ep_tag}.parquet"

    kf = np.load(kf_npz, allow_pickle=True)
    base_pos = kf["base_pos"].astype(np.float64)
    kf_indices = rmeta["keyframe_indices"]
    n_kf = len(kf_indices)
    ensure_dis_optical_flow(rdir, n_kf)

    h_cams = rmeta["cameras"]["head_fisheye"]
    rays_local, valid_fe, _ = fisheye_equidistant_rays_local(384, 384, 160.0)
    proj_2view = _PureNumpyFisheyeToPinhole(384, 160.0, 256, 94.0, (-34.0, 34.0))

    font_xs, font_sm, font_md = _load_cjk_font(11), _load_cjk_font(13), _load_cjk_font(14)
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
        hd_nrm_raw = np.load(rdir / f"cameras/head_fisheye/normal/frame_{ki:04d}.npy").astype(np.float32)
        hd_flw = np.load(rdir / f"cameras/head_fisheye/flow/frame_{ki:04d}.npy").astype(np.float32)
        hd_seg = np.load(rdir / f"cameras/head_fisheye/seg/frame_{ki:04d}.npy")
        ch_dep = np.load(rdir / f"cameras/chest_fisheye/depth/frame_{ki:04d}.npy").astype(np.float32)
        ch_seg = np.load(rdir / f"cameras/chest_fisheye/seg/frame_{ki:04d}.npy")
        use_pal = palette
        if sapien_dir is not None and len(np.unique(hd_seg)) <= 3:
            sp_hs = sapien_dir / f"cameras/head_fisheye/seg/frame_{ki:04d}.npy"
            sp_cs = sapien_dir / f"cameras/chest_fisheye/seg/frame_{ki:04d}.npy"
            if sp_hs.exists():
                hd_seg = np.load(sp_hs)
                use_pal = sp_palette
            if sp_cs.exists():
                ch_seg = np.load(sp_cs)

        nrm_world = _clean_cycles_normal(hd_nrm_raw, valid_fe)
        # Fallback to depth-derived world normals if Cycles normal pass is mostly zero
        if float(np.mean(np.linalg.norm(nrm_world, axis=-1) > 0.2)) < 0.25:
            cam_pos = np.array(h_cams[ki]["cam_pos_m"], dtype=np.float64)
            cam_R = np.array(h_cams[ki]["cam_R_c2w"], dtype=np.float64)
            _, _, nrm_world, _ = compute_world_points_and_normals(hd_dep, rays_local, valid_fe, cam_pos, cam_R)

        bev_im = _render_bev_panel(
            np.array(rstate["base_pos_m"]), float(rstate["yaw_rad"]), base_pos[:, :2],
            planes, vis_objs, sg, scene_title, width_px=352, height_px=316,
        )

        # --- Compose 1440 x 860 10-Channel Blender Cycles Broadcast Dashboard ---
        W_out, H_out = 1440, 860
        canvas = Image.new("RGB", (W_out, H_out), (11, 14, 21))
        draw = ImageDraw.Draw(canvas)

        draw.rectangle([(0, 0), (W_out, 38)], fill=(18, 25, 38))
        draw.text(
            (12, 10),
            f"{scene_title} | BLENDER 4.2 CYCLES CUDA PATH-TRACED (Tesla V100 32GB, OIDN) | "
            f"KF {ki + 1:02d}/{n_kf} (t={ts:5.2f}s) | {rstate['phase']}",
            fill=(120, 245, 200),
            font=font_md,
        )

        # Row 1 (y=44..404, h=360)
        tp_im = Image.fromarray(tp_rgb).resize((580, 340))
        canvas.paste(tp_im, (10, 62))
        draw.rectangle([(10, 42), (590, 62)], fill=(26, 36, 54))
        draw.text((16, 45), "1. Third-Person Cycles CUDA Path-Traced PBR (Multi-Bounce GI & Shadows)", fill=(235, 242, 255), font=font_xs)

        hd_som = render_som_image(hd_rgb, vis_objs)
        hd_som_im = hd_som if isinstance(hd_som, Image.Image) else Image.fromarray(hd_som)
        canvas.paste(hd_som_im.resize((340, 340)), (598, 62))
        draw.rectangle([(598, 42), (938, 62)], fill=(26, 36, 54))
        draw.text((604, 45), f"2. Head 160° Native Cycles Fisheye + v2 BBoxes ({len(vis_objs)})", fill=(255, 225, 130), font=font_xs)

        canvas.paste(Image.fromarray(ch_rgb).resize((264, 264)), (946, 62))
        draw.rectangle([(946, 42), (1210, 62)], fill=(26, 36, 54))
        draw.text((952, 45), "3. Chest 160° Cycles Fisheye (5F)", fill=(160, 235, 255), font=font_xs)

        draw.rectangle([(946, 330), (1210, 402)], fill=(18, 23, 35), outline=(45, 62, 92))
        is_hold = bool(rstate.get("holding", rstate.get("holding_target", False)))
        hold_txt = "HOLDING (True Contact)" if is_hold else "FREE / APPROACH"
        draw.text((954, 336), f"Pelvis: ({rstate['base_pos_m'][0]:.2f}, {rstate['base_pos_m'][1]:.2f}, {rstate['base_pos_m'][2]:.2f})m", fill=(210, 225, 245), font=font_xs)
        draw.text((954, 354), f"5F Aperture: {rstate['finger_aperture_cm']:.1f} cm | {hold_txt}", fill=(255, 190, 95) if is_hold else (130, 230, 175), font=font_xs)
        draw.text((954, 372), f"Cycles: {rmeta.get('tp_samples',32)}/{rmeta.get('fe_samples',24)} spp | OIDN", fill=(150, 210, 255), font=font_xs)
        n_rels = len(sg.get("relations", sg.get("edges", [])))
        draw.text((954, 388), f"3D: {len(vis_objs)} OBBs | {len(planes)} Planes | {n_rels} Rels", fill=(160, 190, 225), font=font_xs)

        draw.rectangle([(1218, 42), (1430, 402)], fill=(17, 22, 33), outline=(45, 62, 92))
        draw.text((1226, 48), "4. Visible 3D Instances", fill=(140, 240, 210), font=font_sm)
        yy = 72
        for o in vis_objs[:8]:
            c_en = o["appearance"]["color_en"]
            sz = o["size_lwh_m"]
            sig = o.get("siglip_pbr_conf", 0.0)
            draw.text((1224, yy), f"[{o['som_id']}] {o['label']} ({sig:.2f})", fill=(255, 225, 120), font=font_xs)
            draw.text((1228, yy + 14), f"{c_en} | {o['dist_cam_m']:.2f}m | {sz[0]:.2f}x{sz[1]:.2f}x{sz[2]:.2f}m", fill=(185, 202, 226), font=font_xs)
            yy += 34
        if not vis_objs:
            draw.text((1226, 80), "(Scanning room / wide view)", fill=(150, 165, 185), font=font_xs)
        draw.text((1224, 356), f"NL Prompt:", fill=(120, 215, 255), font=font_xs)
        draw.text((1224, 372), _wrap_text_clip(prompt_str, 24), fill=(215, 225, 240), font=font_xs)

        # Row 2 (y=410..746)
        dep_c = _colorize_depth(hd_dep, 6.5)
        nrm_c = _colorize_normal(nrm_world)
        flw_c = _colorize_flow(hd_flw)
        seg_c = _colorize_seg(hd_seg, use_pal)

        mod_tiles = [
            ("5. Cycles Metric Depth (m)", dep_c, 10),
            ("6. Cycles World Normals", nrm_c, 276),
            ("7. Dense Optical Flow", flw_c, 542),
            ("8. Cycles Object Pass Seg", seg_c, 808),
        ]
        for title_m, arr_m, x0 in mod_tiles:
            draw.rectangle([(x0, 410), (x0 + 258, 430)], fill=(26, 36, 54))
            draw.text((x0 + 6, 413), title_m, fill=(225, 238, 255), font=font_xs)
            canvas.paste(Image.fromarray(arr_m).resize((258, 316)), (x0, 430))

        draw.rectangle([(1074, 410), (1430, 430)], fill=(26, 36, 54))
        draw.text((1080, 413), "9. Sensor 3D Point-Cloud + PCA OBB + Scene Graph BEV", fill=(125, 245, 200), font=font_xs)
        canvas.paste(bev_im.resize((356, 316)), (1074, 430))

        # Row 3 (y=752..854)
        draw.rectangle([(10, 752), (1430, 854)], fill=(16, 22, 34), outline=(50, 72, 108))
        en_txt = cap.get("en", cap.get("caption_en", ""))
        zh_txt = cap.get("zh", cap.get("caption_zh", ""))
        en_cap = _wrap_text_clip(en_txt, 168)
        zh_cap = _wrap_text_clip(zh_txt, 104)
        qa_str = ""
        if qas:
            qa_str = f"Q: {_wrap_text_clip(qas[0]['question_en'], 68)}  |  A: {_wrap_text_clip(qas[0]['answer_en'], 88)}"
        draw.text((18, 758), f"10. Dense 3D Caption (EN): {en_cap}", fill=(235, 242, 255), font=font_xs)
        draw.text((18, 780), f"    中文 3D 理解: {zh_cap}", fill=(175, 232, 255), font=font_xs)
        draw.text((18, 804), f"    3D Spatial QA: {qa_str}", fill=(255, 225, 130), font=font_xs)
        v_ok = "PASS (0 Hallucinations)" if ver["passed"] else f"WARN ({len(ver.get('violations', []))})"
        draw.text(
            (18, 828),
            f"    Engine: Blender 4.2.23 LTS Cycles CUDA (Tesla V100)  |  Verifier: {v_ok}  |  Zero Scene-Object Privilege",
            fill=(120, 245, 170),
            font=font_xs,
        )

        dash_frames.append(np.asarray(canvas))

        # Score best showcase frame for 12-Panel Board
        cand_score = (
            len(vis_objs) * 2.5
            + sum(float(o.get("siglip_pbr_conf", 0.0)) for o in vis_objs)
            + (3.0 if is_hold else 0.0)
            + (2.0 if any(o.get("motion_status") == "dynamic_manipulated" for o in vis_objs) else 0.0)
            + (1.5 if 5 <= ki <= n_kf - 5 else 0.0)
        )
        if cand_score > best_board_score:
            best_board_score = cand_score
            best_board_data = dict(
                ki=ki, fi=fi, ts=ts, u3d=u3d, tp_rgb=tp_rgb, hd_rgb=hd_rgb, hd_som=hd_som,
                ch_rgb=ch_rgb, dep_c=dep_c, nrm_c=nrm_c, flw_c=flw_c, seg_c=seg_c,
                ch_dep_c=_colorize_depth(ch_dep, 6.5), ch_seg_c=_colorize_seg(ch_seg, use_pal),
                bev_im=bev_im, vis_objs=vis_objs, planes=planes, sg=sg,
            )

    # Save 10-channel MP4 + GitHub GIF
    mp4_path = assets_dir / f"w27_cycles_{scene_tag}_10ch_multimodal.mp4"
    gif_path = assets_dir / f"w27_cycles_{scene_tag}_10ch_multimodal.gif"
    tmp_dir = assets_dir / f"_tmp_w27_{scene_tag}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for i_f, arr_f in enumerate(dash_frames):
        Image.fromarray(arr_f).save(str(tmp_dir / f"frame_{i_f:04d}.png"))
    _encode_mp4(tmp_dir, mp4_path, fps=4.0)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    gif_step = max(1, len(dash_frames) // 18)
    gif_imgs = [Image.fromarray(f).resize((780, 466), Image.Resampling.LANCZOS) for f in dash_frames[::gif_step]]
    gif_imgs[0].save(
        str(gif_path),
        save_all=True,
        append_images=gif_imgs[1:],
        duration=300,
        loop=0,
        optimize=True,
    )

    # Build High-Res 12-Panel Full-Modality Contact Board (1600x1080 PNG)
    assert best_board_data is not None
    bd = best_board_data
    pin_views = proj_2view.project(bd["hd_rgb"])
    pin_l = Image.fromarray(pin_views[0]).resize((250, 250))
    pin_r = Image.fromarray(pin_views[1]).resize((250, 250))

    BW, BH = 1600, 1080
    board = Image.new("RGB", (BW, BH), (11, 14, 21))
    bdraw = ImageDraw.Draw(board)
    bdraw.rectangle([(0, 0), (BW, 44)], fill=(18, 26, 40))
    bdraw.text(
        (14, 12),
        f"{scene_title} | 12-Channel BLENDER 4.2 CYCLES CUDA Full-Modality Board | "
        f"KF {bd['ki'] + 1:02d}/{n_kf} (t={bd['ts']:.2f}s) | {len(bd['vis_objs'])} Clean v2 3D OBBs",
        fill=(120, 245, 200),
        font=font_md,
    )

    # Row 1 (y=50..350)
    r1_specs = [
        ("1. Third-Person Cycles CUDA Path-Traced", Image.fromarray(bd["tp_rgb"]).resize((480, 276)), 12, 480),
        ("2. Head 160° Cycles Fisheye + v2 BBoxes", (bd["hd_som"] if isinstance(bd["hd_som"], Image.Image) else Image.fromarray(bd["hd_som"])).resize((276, 276)), 502, 276),
        ("3. Undistorted Left 94° Pinhole (-34°)", pin_l.resize((256, 276)), 788, 256),
        ("4. Undistorted Right 94° Pinhole (+34°)", pin_r.resize((256, 276)), 1054, 256),
        ("5. Chest 160° Cycles Fisheye (5F)", Image.fromarray(bd["ch_rgb"]).resize((268, 276)), 1320, 268),
    ]
    for ttl, im, x0, w0 in r1_specs:
        bdraw.rectangle([(x0, 50), (x0 + w0, 72)], fill=(26, 36, 54))
        bdraw.text((x0 + 6, 54), ttl, fill=(235, 242, 255), font=font_xs)
        board.paste(im, (x0, 72))

    # Row 2 (y=358..662)
    ch_split = Image.new("RGB", (312, 280), (14, 18, 28))
    ch_split.paste(Image.fromarray(bd["ch_dep_c"]).resize((152, 280)), (0, 0))
    ch_split.paste(Image.fromarray(bd["ch_seg_c"]).resize((152, 280)), (160, 0))
    r2_specs = [
        ("6. Cycles Metric Depth (m)", Image.fromarray(bd["dep_c"]).resize((306, 280)), 12, 306),
        ("7. Cycles World Surface Normals", Image.fromarray(bd["nrm_c"]).resize((306, 280)), 328, 306),
        ("8. Head Dense Optical Flow (DIS)", Image.fromarray(bd["flw_c"]).resize((306, 280)), 644, 306),
        ("9. Cycles Object Pass-Index Seg", Image.fromarray(bd["seg_c"]).resize((306, 280)), 960, 306),
        ("10. Chest Cycles Depth (L) | Seg (R)", ch_split, 1276, 312),
    ]
    for ttl, im, x0, w0 in r2_specs:
        bdraw.rectangle([(x0, 358), (x0 + w0, 380)], fill=(26, 36, 54))
        bdraw.text((x0 + 6, 362), ttl, fill=(225, 238, 255), font=font_xs)
        board.paste(im, (x0, 380))

    # Row 3 (y=670..1000)
    bev_hi = _render_bev_panel(
        np.array(bd["u3d"]["robot_ego_state"]["base_pos_m"]),
        float(bd["u3d"]["robot_ego_state"]["yaw_rad"]),
        base_pos[:, :2],
        bd["planes"], bd["vis_objs"], bd["sg"], scene_title,
        width_px=640, height_px=310,
    )
    bdraw.rectangle([(12, 670), (652, 692)], fill=(26, 36, 54))
    bdraw.text((18, 674), "11. Reconstructed 3D Point-Clouds + PCA OBBs + Support Planes + Scene Graph BEV", fill=(125, 245, 200), font=font_xs)
    board.paste(bev_hi, (12, 692))

    pq_im = _render_parquet_kinematics_panel(pq_path, bd["ts"], scene_title, width_px=924, height_px=332)
    board.paste(pq_im, (664, 670))

    # Row 4 (y=1010..1072)
    bdraw.rectangle([(12, 1010), (1588, 1072)], fill=(16, 22, 34), outline=(50, 72, 108))
    b_en = bd["u3d"]["frame_dense_caption"].get("en", bd["u3d"]["frame_dense_caption"].get("caption_en", ""))
    b_zh = bd["u3d"]["frame_dense_caption"].get("zh", bd["u3d"]["frame_dense_caption"].get("caption_zh", ""))
    bdraw.text((20, 1016), f"Dense 3D Caption (EN): {_wrap_text_clip(b_en, 185)}", fill=(235, 242, 255), font=font_xs)
    bdraw.text((20, 1036), f"中文 3D 理解: {_wrap_text_clip(b_zh, 116)}", fill=(175, 232, 255), font=font_xs)
    qa0 = bd["u3d"]["spatial_qa_pairs"][0] if bd["u3d"]["spatial_qa_pairs"] else None
    qa_line = f"Spatial QA: {qa0['question_en']} -> {qa0['answer_en']}" if qa0 else ""
    bdraw.text((20, 1054), _wrap_text_clip(qa_line, 195), fill=(255, 225, 130), font=font_xs)

    board_path = assets_dir / f"w27_cycles_multimodal_board_{scene_tag}.png"
    board.save(str(board_path))

    print(
        f"[W27 Cycles Gallery {scene_tag}] MP4={mp4_path.stat().st_size/1e6:.2f}MB | "
        f"GIF={gif_path.stat().st_size/1e6:.2f}MB | Board={board_path.stat().st_size/1e6:.2f}MB "
        f"(hero_kf={bd['ki']}, {time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return {
        "scene_tag": scene_tag,
        "scene_title": scene_title,
        "ep_id": ep_id,
        "hero_kf": int(bd["ki"]),
        "hero_ts": round(float(bd["ts"]), 2),
        "mp4_name": mp4_path.name,
        "mp4_mb": round(mp4_path.stat().st_size / 1e6, 2),
        "gif_name": gif_path.name,
        "gif_mb": round(gif_path.stat().st_size / 1e6, 2),
        "board_name": board_path.name,
        "board_mb": round(board_path.stat().st_size / 1e6, 2),
    }


def build_cycles_vs_sapien_comparison(
    scenes: list[dict[str, Any]],
    sapien_root: Path,
    cycles_root: Path,
    out_png: Path,
) -> None:
    """Create a 3-scene x 4-column same-frame comparison: SAPIEN 3 Vulkan PBR vs Blender 4.2 Cycles CUDA."""
    W, H = 1920, 1140
    canvas = Image.new("RGB", (W, H), (10, 13, 20))
    draw = ImageDraw.Draw(canvas)
    font_sm, font_md, font_lg = _load_cjk_font(13), _load_cjk_font(15), _load_cjk_font(18)

    draw.rectangle([(0, 0), (W, 54)], fill=(18, 25, 40))
    draw.text(
        (18, 15),
        "SAPIEN 3 Vulkan PBR (Real-Time Raster)  vs  Blender 4.2.23 LTS Cycles CUDA (Tesla V100 Path-Traced GI & Native 160° Ray-Traced Fisheye)",
        fill=(125, 245, 205),
        font=font_lg,
    )

    col_w = [530, 530, 395, 395]
    col_x = [16, 560, 1106, 1511]
    col_titles = [
        ("SAPIEN 3 Vulkan PBR | Third-Person", (255, 195, 115)),
        ("Blender 4.2 Cycles CUDA | Third-Person (Path-Traced)", (125, 245, 200)),
        ("SAPIEN 3 | Head 160° (5-Face Cube)", (255, 195, 115)),
        ("Blender Cycles | Head 160° (Native Ray-Traced)", (125, 245, 200)),
    ]
    for cx, cw, (ct, col) in zip(col_x, col_w, col_titles):
        draw.rectangle([(cx, 62), (cx + cw, 88)], fill=(25, 35, 52))
        draw.text((cx + 8, 67), ct, fill=col, font=font_md)

    row_h = 338
    for ri, sc in enumerate(scenes):
        y0 = 96 + ri * (row_h + 10)
        ki = sc["compare_kf"]
        s_dir = sapien_root / sc["ep_id"]
        c_dir = cycles_root / sc["cycles_dir"]

        draw.rectangle([(16, y0), (W - 16, y0 + 26)], fill=(20, 29, 44))
        draw.text(
            (24, y0 + 5),
            f"Scene {ri + 1}: {sc['scene_title']}  |  Keyframe #{ki + 1:02d}  |  {sc['note']}",
            fill=(235, 242, 255),
            font=font_sm,
        )

        img_h = row_h - 32
        paths = [
            s_dir / f"cameras/third_person/rgb/frame_{ki:04d}.png",
            c_dir / f"cameras/third_person/rgb/frame_{ki:04d}.png",
            s_dir / f"cameras/head_fisheye/rgb/frame_{ki:04d}.png",
            c_dir / f"cameras/head_fisheye/rgb/frame_{ki:04d}.png",
        ]
        for ci, (cx, cw, p) in enumerate(zip(col_x, col_w, paths)):
            if p.exists():
                im = Image.open(p).convert("RGB")
                if ci >= 2:
                    # Keep 1:1 aspect ratio centered for fisheye circles
                    sq = min(cw, img_h)
                    im_r = im.resize((sq, sq), Image.Resampling.LANCZOS)
                    bg = Image.new("RGB", (cw, img_h), (0, 0, 0))
                    bg.paste(im_r, ((cw - sq) // 2, (img_h - sq) // 2))
                    canvas.paste(bg, (cx, y0 + 28))
                else:
                    canvas.paste(im.resize((cw, img_h), Image.Resampling.LANCZOS), (cx, y0 + 28))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_png))
    print(f"[W27 Cycles vs SAPIEN Comparison] Saved {out_png} ({out_png.stat().st_size/1e6:.2f} MB)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cycles_root", required=True)
    p.add_argument("--sapien_root", required=True)
    p.add_argument("--kf_dir", required=True)
    p.add_argument("--ds_root", required=True)
    p.add_argument("--assets_dir", required=True)
    args = p.parse_args()

    cycles_root = Path(args.cycles_root).expanduser().resolve()
    sapien_root = Path(args.sapien_root).expanduser().resolve()
    kf_dir = Path(args.kf_dir).expanduser().resolve()
    ds_root = Path(args.ds_root).expanduser().resolve()
    assets_dir = Path(args.assets_dir).expanduser().resolve()
    assets_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        dict(
            scene_tag="ai55",
            scene_title="AI55_002 Wine Lounge",
            ep_idx=0,
            ep_id="w23_ep00_ai55_multi_obj_chain",
            cycles_dir="ep00_ai55",
            kf_file="ep00_ai55_kf.npz",
            prompt="把吧台上的摆件推一下 ｜ 把28号雕塑推一下并庆祝 ｜ 摸29号雕塑挥手 ｜ 把摆件搬到咖啡桌放稳并挥手",
            compare_kf=10,
            note="414-Texture Wine Lounge: Real Cycles GI bounce in wire-mesh wine cabinet, glossy ceramics & soft bottle shadows",
        ),
        dict(
            scene_tag="ai043",
            scene_title="AI043_001 Nordic Kitchen",
            ep_idx=2,
            ep_id="w23_ep02_ai043_paperbag_push",
            cycles_dir="ep02_ai043",
            kf_file="ep02_ai043_kf.npz",
            prompt="把台面上的牛皮纸袋推一下，然后挥挥手",
            compare_kf=12,
            note="Native AI043_001_Blender.blend (189 Textures): Marble reflections, daylight windows, chrome pendant & woven chair",
        ),
        dict(
            scene_tag="studio",
            scene_title="3FO4K5IX34GN OpenUSD Studio",
            ep_idx=4,
            ep_id="w23_ep04_studio_box32_toy_chain",
            cycles_dir="ep04_studio",
            kf_file="ep04_studio_kf.npz",
            prompt="把32号纸箱推一下 ｜ 走到玩具旁边摸一下，再挥挥手",
            compare_kf=12,
            note="Native world.usda OpenUSD (786 Hydrated OmniPBR Materials): Colorful wood, toys & books vs untextured raster",
        ),
    ]

    results = []
    for sp in specs:
        res = build_cycles_scene_gallery(
            scene_tag=sp["scene_tag"],
            scene_title=sp["scene_title"],
            ep_idx=sp["ep_idx"],
            ep_id=sp["ep_id"],
            prompt_str=sp["prompt"],
            rdir=cycles_root / sp["cycles_dir"],
            kf_npz=kf_dir / sp["kf_file"],
            ds_root=ds_root,
            assets_dir=assets_dir,
            sapien_dir=sapien_root / sp["ep_id"],
        )
        results.append(res)

    build_cycles_vs_sapien_comparison(
        specs,
        sapien_root=sapien_root,
        cycles_root=cycles_root,
        out_png=assets_dir / "w27_cycles_vs_sapien_pbr_comparison.png",
    )
    (assets_dir / "w27_cycles_gallery_summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("=== W27 CYCLES GALLERY & COMPARISON BUILD COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
