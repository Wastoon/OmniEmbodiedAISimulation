"""Render full photorealistic Blender 4.5 EEVEE Next interaction videos (.mp4 + .gif)
from any baked Linked `.blend` animation project (e.g., AI043_001_G1_Adapted_NativeObj.blend
or AI043_001_G1_Interactive.blend).

Usage (from normal Python):
    python sim/blender_render_video.py \
        --blend ~/Downloads/AI43_001/AI043_001_G1_Adapted_NativeObj.blend \
        --out_mp4 assets/w12_blender_native_interaction.mp4 \
        --out_gif assets/w12_blender_native_interaction.gif \
        --width 854 --height 480 --samples 8 --frame_step 2
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def _run_inside_blender(argv: list[str]) -> None:
    import bpy

    p = argparse.ArgumentParser()
    p.add_argument("--frames_dir", required=True)
    p.add_argument("--width", type=int, default=854)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--frame_step", type=int, default=2)
    args = p.parse_args(argv)

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 15
    if hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = args.samples

    f_start = int(scene.frame_start)
    f_end = int(scene.frame_end)
    fps_src = float(scene.render.fps) / max(1.0, float(scene.render.fps_base))
    frames_dir = Path(args.frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    (frames_dir / "meta.txt").write_text(f"{f_start},{f_end},{fps_src:.3f},{args.frame_step}\n")

    frames_to_render = list(range(f_start, f_end + 1, args.frame_step))
    print(
        f"=== BLENDER EEVEE VIDEO RENDER: {len(frames_to_render)} frames "
        f"(f={f_start}..{f_end} step={args.frame_step}, {args.width}x{args.height}, {args.samples} spp) ===",
        flush=True,
    )
    for out_idx, fr in enumerate(frames_to_render):
        scene.frame_set(fr)
        scene.render.filepath = str(frames_dir / f"frame_{out_idx:05d}.png")
        bpy.ops.render.render(write_still=True)
        if (out_idx + 1) % 25 == 0 or out_idx == len(frames_to_render) - 1:
            print(f"  Rendered {out_idx + 1}/{len(frames_to_render)} frames (scene frame {fr}/{f_end})", flush=True)
    print("=== BLENDER EEVEE FRAME SEQUENCE COMPLETE ===", flush=True)


def _encode_video_and_gif(frames_dir: Path, out_mp4: Path, out_gif: Path | None, gif_width: int = 480) -> None:
    pngs = sorted(frames_dir.glob("frame_*.png"))
    if not pngs:
        raise RuntimeError(f"No rendered PNG frames found in {frames_dir}")

    meta_txt = (frames_dir / "meta.txt").read_text().strip().split(",")
    fps_src = float(meta_txt[2])
    f_step = int(meta_txt[3])
    out_fps = max(8.0, round(fps_src / max(1, f_step), 2))

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd_mp4 = [
        "ffmpeg", "-y",
        "-framerate", f"{out_fps}",
        "-i", str(frames_dir / "frame_%05d.png"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "22",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd_mp4, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    print(f"Saved MP4 ({len(pngs)} frames @ {out_fps} fps): {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)", flush=True)

    if out_gif is not None:
        out_gif.parent.mkdir(parents=True, exist_ok=True)
        pal = frames_dir / "palette.png"
        gif_fps = min(10.0, out_fps)
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-framerate", f"{out_fps}",
                "-i", str(frames_dir / "frame_%05d.png"),
                "-vf", f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos,palettegen=max_colors=160:stats_mode=diff",
                str(pal),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-framerate", f"{out_fps}",
                "-i", str(frames_dir / "frame_%05d.png"),
                "-i", str(pal),
                "-lavfi", f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3",
                str(out_gif),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        print(f"Saved GIF ({gif_width}px @ {gif_fps} fps): {out_gif} ({out_gif.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> None:
    # Detect whether invoked inside Blender (`--python ... -- ...`) or standalone Python
    if "--" in sys.argv and any("blender" in a.lower() for a in sys.argv[:2]):
        _run_inside_blender(sys.argv[sys.argv.index("--") + 1 :])
        return

    p = argparse.ArgumentParser(description="Render full EEVEE Next interaction video (.mp4 + .gif) from a baked .blend file")
    p.add_argument("--blend", type=str, required=True, help="Path to baked .blend file")
    p.add_argument("--out_mp4", type=str, required=True, help="Output H.264 MP4 path")
    p.add_argument("--out_gif", type=str, default=None, help="Optional output palette-optimized GIF path")
    p.add_argument("--width", type=int, default=854)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--frame_step", type=int, default=2)
    p.add_argument("--gif_width", type=int, default=480)
    p.add_argument("--blender_bin", type=str, default="/Applications/Blender.app/Contents/MacOS/Blender")
    args = p.parse_args()

    blend_path = Path(args.blend).expanduser().resolve()
    if not blend_path.exists():
        raise FileNotFoundError(f"Blend file not found: {blend_path}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="blender_eevee_vid_"))
    try:
        cmd = [
            args.blender_bin,
            "--background",
            str(blend_path),
            "--python",
            str(Path(__file__).resolve()),
            "--",
            "--frames_dir", str(tmp_dir),
            "--width", str(args.width),
            "--height", str(args.height),
            "--samples", str(args.samples),
            "--frame_step", str(args.frame_step),
        ]
        # Note: Blender 4.5 on macOS may emit a harmless Metal SIGBUS on process exit AFTER all PNG frames are saved.
        subprocess.run(cmd, check=False)
        _encode_video_and_gif(
            tmp_dir,
            Path(args.out_mp4).expanduser().resolve(),
            Path(args.out_gif).expanduser().resolve() if args.out_gif else None,
            gif_width=args.gif_width,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
