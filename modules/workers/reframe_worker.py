"""Isolated MediaPipe Smart Auto-Reframe + Ken Burns static image motion worker.

Prepares every user clip and static image to the exact target platform dimensions
and frame rate while keeping faces/subjects centered cleanly across aspect ratios.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _detect_subject_center_x(video_path: str) -> float:
    """Return normalized horizontal center [0.0..1.0] using MediaPipe face detection."""
    try:
        import cv2
        import mediapipe as mp
        import numpy as np

        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        indices = np.linspace(0, max(0, total - 1), num=min(10, max(1, total)), dtype=int)
        centers: List[float] = []

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection"):
            with mp.solutions.face_detection.FaceDetection(
                model_selection=1, min_detection_confidence=0.45
            ) as detector:
                for idx in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    res = detector.process(rgb)
                    if res.detections:
                        det = res.detections[0].location_data.relative_bounding_box
                        cx = det.xmin + det.width / 2.0
                        centers.append(float(max(0.0, min(1.0, cx))))
        cap.release()
        if centers:
            return float(np.median(centers))
    except Exception as exc:
        print(f"[reframe] MediaPipe fallback to center crop ({exc})")
    return 0.5


def _probe_video(path: str) -> Tuple[int, int, float, bool]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,width,height",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    data = json.loads(proc.stdout or "{}")
    width, height, has_audio = 1080, 1920, False
    for s in data.get("streams", []):
        if s.get("codec_type") == "video":
            width = int(s.get("width") or width)
            height = int(s.get("height") or height)
        elif s.get("codec_type") == "audio":
            has_audio = True
    duration = float(data.get("format", {}).get("duration") or 3.0)
    return width, height, duration, has_audio


def reframe_video(
    src: str,
    dst: str,
    target_w: int,
    target_h: int,
    fps: int,
    max_duration: Optional[float] = None,
) -> str:
    in_w, in_h, duration, has_audio = _probe_video(src)
    cx = _detect_subject_center_x(src)

    target_ar = target_w / target_h
    in_ar = in_w / max(1, in_h)

    if in_ar > target_ar:
        # Source is wider -> scale height to target_h, crop width around subject X
        scaled_w = max(target_w, int(round(target_h * in_ar)))
        crop_x = int(round(max(0, min(scaled_w - target_w, cx * scaled_w - target_w / 2.0))))
        vf = f"scale=-2:{target_h}:flags=lanczos,crop={target_w}:{target_h}:{crop_x}:0,fps={fps},format=yuv420p"
    else:
        # Source is taller or equal -> scale width to target_w, crop height centered
        vf = f"scale={target_w}:-2:flags=lanczos,crop={target_w}:{target_h}:(iw-{target_w})/2:(ih-{target_h})/2,fps={fps},format=yuv420p"

    cmd = ["ffmpeg", "-y", "-i", src]
    if max_duration and duration > max_duration:
        cmd.extend(["-t", f"{max_duration:.3f}"])
    cmd.extend(["-vf", vf])

    if not has_audio:
        # Add silent stereo track so concat filter never fails on mixed clips
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            src,
            "-f",
            "lavfi",
            "-i",
            "anullsrc=channel_layout=stereo:sample_rate=44100",
        ]
        if max_duration and duration > max_duration:
            cmd.extend(["-t", f"{max_duration:.3f}"])
        cmd.extend(["-vf", vf, "-map", "0:v:0", "-map", "1:a:0", "-shortest"])

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-c:a",
            "aac",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-b:a",
            "192k",
            dst,
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Reframe failed for {src}: {proc.stderr[-1000:]}")
    return dst


def make_ken_burns_clip(
    image_path: str,
    dst: str,
    target_w: int,
    target_h: int,
    fps: int,
    duration_s: float = 3.0,
    zoom_in: bool = True,
) -> str:
    """Turn a static image into a smooth Ken Burns motion video clip."""
    frames = max(int(round(fps * duration_s)), fps)
    # Oversample slightly before zoompan for jitter-free subpixel motion
    up_w, up_h = target_w * 2, target_h * 2
    if zoom_in:
        z_expr = f"min(zoom+0.0018,1.18)"
    else:
        z_expr = f"if(eq(on,1),1.16,max(1.0,zoom-0.0018))"

    vf = (
        f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,"
        f"crop={up_w}:{up_h},"
        f"zoompan=z='{z_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
        f"d={frames}:s={target_w}x{target_h}:fps={fps},"
        f"format=yuv420p"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-loop",
        "1",
        "-i",
        image_path,
        "-f",
        "lavfi",
        "-i",
        "anullsrc=channel_layout=stereo:sample_rate=44100",
        "-vf",
        vf,
        "-t",
        f"{duration_s:.3f}",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        dst,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Ken Burns failed for {image_path}: {proc.stderr[-1000:]}")
    return dst


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    media_files = cfg["media_files"]
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    target_w = int(cfg["width"])
    target_h = int(cfg["height"])
    fps = int(cfg.get("fps", 30))
    shot_duration = float(cfg.get("shot_duration_s", 3.0))

    outputs = []
    for idx, media in enumerate(media_files):
        ext = Path(media).suffix.lower()
        dst = str(out_dir / f"prep_{idx:03d}.mp4")
        if ext in IMAGE_EXTS:
            print(f"[reframe] Ken Burns image ({shot_duration:.1f}s): {Path(media).name}")
            make_ken_burns_clip(
                media, dst, target_w, target_h, fps, duration_s=shot_duration, zoom_in=(idx % 2 == 0)
            )
        else:
            print(f"[reframe] Smart MediaPipe reframe: {Path(media).name}")
            reframe_video(media, dst, target_w, target_h, fps, max_duration=None)
        outputs.append(dst)

    Path(args.result).write_text(json.dumps({"clips": outputs}, indent=2), encoding="utf-8")
    gc.collect()


if __name__ == "__main__":
    main()
