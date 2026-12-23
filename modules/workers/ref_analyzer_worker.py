"""Isolated worker analyzing a reference video's cuts, beats, and LAB color profile.

Uses:
  - Breakthrough/PySceneDetect for cut detection
  - Librosa for BPM & beat timestamps
  - OpenCV (cv2) for average CIELAB color distribution & contrast profile
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
from pathlib import Path
from typing import Dict, List


def detect_cuts(video_path: str) -> Dict:
    cuts: List[float] = []
    duration = 0.0
    try:
        import cv2

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        duration = float(frames / fps) if fps > 0 else 0.0
        cap.release()
    except Exception:
        pass

    try:
        from scenedetect import ContentDetector, detect

        scene_list = detect(video_path, ContentDetector(threshold=27.0))
        for scene in scene_list:
            start_t = scene[0].get_seconds()
            end_t = scene[1].get_seconds()
            if start_t > 0.05:
                cuts.append(round(float(start_t), 3))
            duration = max(duration, float(end_t))
    except Exception as exc:
        print(f"[ref_analyzer] PySceneDetect fallback ({exc})")

    avg_shot_len = round(duration / max(1, len(cuts) + 1), 2) if duration > 0 else 2.0
    return {
        "duration_s": round(duration, 2),
        "cut_timestamps": cuts[:80],
        "cut_count": len(cuts),
        "avg_shot_duration_s": max(0.7, min(6.0, avg_shot_len)),
    }


def detect_beats(media_path: str, work_dir: Path) -> Dict:
    wav_path = work_dir / "ref_audio.wav"
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        media_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "22050",
        str(wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size < 1024:
        return {"bpm": 120.0, "beat_timestamps": []}

    try:
        import librosa
        import numpy as np

        y, sr = librosa.load(str(wav_path), sr=22050, mono=True, duration=120.0)
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        bpm_val = float(np.atleast_1d(tempo)[0])
        beat_times = librosa.frames_to_time(beat_frames, sr=sr)
        return {
            "bpm": round(bpm_val, 1) if bpm_val > 0 else 120.0,
            "beat_timestamps": [round(float(t), 3) for t in beat_times[:160]],
        }
    except Exception as exc:
        print(f"[ref_analyzer] Librosa fallback ({exc})")
        return {"bpm": 120.0, "beat_timestamps": []}
    finally:
        wav_path.unlink(missing_ok=True)


def analyze_lab_color_profile(video_path: str) -> Dict:
    try:
        import cv2
        import numpy as np

        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sample_indices = np.linspace(0, max(0, total - 1), num=min(12, max(1, total)), dtype=int)

        l_means, l_stds, a_means, b_means = [], [], [], []
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            small = cv2.resize(frame, (320, 180))
            lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
            l_means.append(float(np.mean(lab[:, :, 0])))
            l_stds.append(float(np.std(lab[:, :, 0])))
            a_means.append(float(np.mean(lab[:, :, 1])))
            b_means.append(float(np.mean(lab[:, :, 2])))
        cap.release()

        if not l_means:
            raise ValueError("No readable video frames")

        l_mean = float(np.mean(l_means))
        l_std = float(np.mean(l_stds))
        a_mean = float(np.mean(a_means))
        b_mean = float(np.mean(b_means))

        # Translate LAB stats into safe FFmpeg eq/colorbalance adjustments
        brightness = round(max(-0.18, min(0.18, (l_mean - 128.0) / 380.0)), 3)
        contrast = round(max(0.85, min(1.30, l_std / 52.0)), 3)
        saturation = round(max(0.85, min(1.35, 1.0 + (abs(a_mean - 128.0) + abs(b_mean - 128.0)) / 90.0)), 3)
        warmth = round(max(-0.2, min(0.2, (b_mean - 128.0) / 80.0)), 3)
        tint = round(max(-0.2, min(0.2, (a_mean - 128.0) / 80.0)), 3)

        return {
            "lab_mean": [round(l_mean, 1), round(a_mean, 1), round(b_mean, 1)],
            "lab_l_std": round(l_std, 1),
            "ffmpeg_grade": {
                "brightness": brightness,
                "contrast": contrast,
                "saturation": saturation,
                "warmth": warmth,
                "tint": tint,
            },
        }
    except Exception as exc:
        print(f"[ref_analyzer] OpenCV LAB fallback ({exc})")
        return {
            "lab_mean": [128.0, 128.0, 128.0],
            "lab_l_std": 52.0,
            "ffmpeg_grade": {
                "brightness": 0.0,
                "contrast": 1.05,
                "saturation": 1.08,
                "warmth": 0.0,
                "tint": 0.0,
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    ref_video = cfg["reference_video"]
    work_dir = Path(cfg["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "reference_video": ref_video,
        "scenes": detect_cuts(ref_video),
        "audio": detect_beats(ref_video, work_dir),
        "color": analyze_lab_color_profile(ref_video),
    }
    Path(args.result).write_text(json.dumps(result, indent=2), encoding="utf-8")
    gc.collect()


if __name__ == "__main__":
    main()
