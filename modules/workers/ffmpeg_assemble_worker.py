"""Isolated FFmpeg video assembly, color grading, caption overlay & loudness export worker.

Features:
- Reference LAB color profile applied via `eq` + `colorbalance`
- Beat/cut-synced clip trimming & optional cross-dissolve transitions (`xfade`)
- Transparent Chromium-rendered Tamil/English caption track compositing (NO drawtext!)
- EBU R128 `-14 LUFS` loudness normalization (`loudnorm`)
- GPU `h264_nvenc` encoding with automatic `libx264` fallback
- AAC 192k, 30/60 FPS, `+faststart`
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Optional


def _has_nvenc() -> bool:
    proc = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, check=False)
    return "h264_nvenc" in proc.stdout


def _probe_duration(path: str) -> float:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            path,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return max(0.1, float(proc.stdout.strip()))
    except Exception:
        return 3.0


def _build_color_filter(grade: Dict) -> str:
    b = float(grade.get("brightness", 0.0))
    c = float(grade.get("contrast", 1.0))
    s = float(grade.get("saturation", 1.0))
    warmth = float(grade.get("warmth", 0.0))
    tint = float(grade.get("tint", 0.0))
    # Map warmth -> red/blue balance, tint -> green/magenta balance
    rm = max(-0.25, min(0.25, warmth * 0.65))
    bm = max(-0.25, min(0.25, -warmth * 0.65))
    gm = max(-0.25, min(0.25, -tint * 0.45))
    return (
        f"eq=brightness={b:.3f}:contrast={c:.3f}:saturation={s:.3f},"
        f"colorbalance=rm={rm:.3f}:gm={gm:.3f}:bm={bm:.3f}"
    )


def _concat_clips(
    clips: List[str],
    output_path: Path,
    fps: int,
    transition_type: str = "cut",
    transition_dur: float = 0.25,
) -> float:
    """Concatenate prepared same-resolution clips with hard cuts or xfade transitions."""
    if len(clips) == 1:
        subprocess.run(
            ["ffmpeg", "-y", "-i", clips[0], "-c", "copy", str(output_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        return _probe_duration(str(output_path))

    durations = [_probe_duration(c) for c in clips]
    can_xfade = transition_type != "cut" and len(clips) <= 12 and all(d > transition_dur * 2.2 for d in durations)

    if can_xfade:
        inputs: List[str] = []
        for c in clips:
            inputs.extend(["-i", c])

        xfade_name = transition_type if transition_type in {
            "fade", "wipeleft", "wiperight", "slideleft", "slideright", "smoothleft", "circleopen"
        } else "fade"

        filter_parts: List[str] = []
        prev_v = "[0:v]"
        prev_a = "[0:a]"
        offset = durations[0] - transition_dur
        for i in range(1, len(clips)):
            out_v = f"[v{i}]"
            out_a = f"[a{i}]"
            filter_parts.append(
                f"{prev_v}[{i}:v]xfade=transition={xfade_name}:duration={transition_dur:.3f}:offset={offset:.3f}{out_v}"
            )
            filter_parts.append(f"{prev_a}[{i}:a]acrossfade=d={transition_dur:.3f}{out_a}")
            prev_v, prev_a = out_v, out_a
            offset += durations[i] - transition_dur

        cmd = [
            "ffmpeg",
            "-y",
            *inputs,
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            prev_v,
            "-map",
            prev_a,
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(output_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and output_path.is_file():
            return _probe_duration(str(output_path))
        print(f"[assemble] xfade fallback to hard cut ({proc.stderr[-500:]})")

    # Robust concat demuxer fallback for arbitrary clip counts
    concat_txt = output_path.with_suffix(".concat.txt")
    lines = []
    for c in clips:
        escaped = str(Path(c).resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    concat_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_txt),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-r",
        str(fps),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    concat_txt.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg concat failed: {proc.stderr[-1200:]}")
    return _probe_duration(str(output_path))


def _trim_clips_to_pacing(clips: List[str], work_dir: Path, target_shot_s: float, max_clips: int = 40) -> List[str]:
    """Optionally trim long B-roll clips to match reference pacing."""
    out: List[str] = []
    # Only enforce tight pacing if user supplied 3+ clips so single talking-head clips stay intact
    if len(clips) < 3:
        return clips
    for idx, c in enumerate(clips[:max_clips]):
        dur = _probe_duration(c)
        if dur > target_shot_s * 1.8:
            dst = work_dir / f"paced_{idx:03d}.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    c,
                    "-t",
                    f"{target_shot_s:.3f}",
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
                    str(dst),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if dst.is_file() and dst.stat().st_size > 1024:
                out.append(str(dst))
                continue
        out.append(c)
    return out


def _encode_final(
    assembled: Path,
    final_output: Path,
    color_grade: Dict,
    fps: int,
    bitrate: str,
    target_lufs: float,
    custom_audio: Optional[str] = None,
    caption_concat_file: Optional[str] = None,
) -> None:
    color_vf = _build_color_filter(color_grade)
    use_nvenc = _has_nvenc()
    video_codec = "h264_nvenc" if use_nvenc else "libx264"
    print(f"[assemble] Final export encoder: {video_codec} | {fps}fps | {target_lufs} LUFS")

    cmd: List[str] = ["ffmpeg", "-y", "-i", str(assembled)]
    cap_idx: Optional[int] = None
    aud_idx: Optional[int] = None

    if caption_concat_file and Path(caption_concat_file).is_file():
        cap_idx = len([x for x in cmd if x == "-i"])
        cmd.extend(["-f", "concat", "-safe", "0", "-i", str(caption_concat_file)])

    if custom_audio and Path(custom_audio).is_file():
        aud_idx = len([x for x in cmd if x == "-i"])
        cmd.extend(["-i", str(custom_audio)])

    filter_parts: List[str] = [f"[0:v]{color_vf},fps={fps}[graded]"]
    if cap_idx is not None:
        filter_parts.append(f"[graded][{cap_idx}:v]overlay=0:0:eof_action=pass,format=yuv420p[vout]")
    else:
        filter_parts.append("[graded]format=yuv420p[vout]")

    if aud_idx is not None:
        # Mix original audio subtly (or preserve speech) with custom music ducked to 0.22
        filter_parts.append(
            f"[0:a]volume=1.0[a0];[{aud_idx}:a]volume=0.22[a1];"
            f"[a0][a1]amix=inputs=2:duration=first:dropout_transition=2,"
            f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11[aout]"
        )
    else:
        filter_parts.append(f"[0:a]loudnorm=I={target_lufs}:TP=-1.5:LRA=11[aout]")

    cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "[vout]", "-map", "[aout]"])

    if use_nvenc:
        cmd.extend(["-c:v", "h264_nvenc", "-preset", "p4", "-b:v", bitrate, "-maxrate", bitrate, "-bufsize", "16M"])
    else:
        cmd.extend(["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-b:v", bitrate])

    cmd.extend(
        [
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            str(final_output),
        ]
    )

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 and use_nvenc:
        print("[assemble] NVENC failed at runtime; retrying cleanly with libx264.")
        # Replace nvenc args with libx264
        safe_cmd = [x for x in cmd if x not in ("-preset", "p4", "-maxrate", bitrate, "-bufsize", "16M")]
        safe_cmd = [x if x != "h264_nvenc" else "libx264" for x in safe_cmd]
        idx = safe_cmd.index("libx264")
        safe_cmd[idx + 1 : idx + 1] = ["-preset", "medium", "-crf", "20"]
        proc = subprocess.run(safe_cmd, capture_output=True, text=True, check=False)

    if proc.returncode != 0:
        raise RuntimeError(f"Final FFmpeg encode failed:\n{proc.stderr[-1800:]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    mode = cfg.get("mode", "full")
    work_dir = Path(cfg["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)

    if mode == "concat_only":
        clips = cfg["clips"]
        fps = int(cfg.get("fps", 30))
        transition = cfg.get("transition", "fade")
        target_shot = float(cfg.get("target_shot_duration_s", 3.5))
        paced = _trim_clips_to_pacing(clips, work_dir, target_shot) if cfg.get("apply_pacing", True) else clips
        out_path = Path(cfg["output_path"])
        dur = _concat_clips(paced, out_path, fps=fps, transition_type=transition)
        Path(args.result).write_text(
            json.dumps({"assembled_path": str(out_path), "duration_s": dur}, indent=2),
            encoding="utf-8",
        )
        return

    # Finalize mode: grade + Chromium caption overlay + custom audio + -14 LUFS + NVENC/x264
    assembled = Path(cfg["assembled_path"])
    final_output = Path(cfg["output_path"])
    final_output.parent.mkdir(parents=True, exist_ok=True)
    _encode_final(
        assembled=assembled,
        final_output=final_output,
        color_grade=cfg.get("color_grade", {}),
        fps=int(cfg.get("fps", 30)),
        bitrate=cfg.get("video_bitrate", "8M"),
        target_lufs=float(cfg.get("target_lufs", -14.0)),
        custom_audio=cfg.get("custom_audio"),
        caption_concat_file=cfg.get("caption_concat_file"),
    )
    Path(args.result).write_text(
        json.dumps(
            {
                "output_path": str(final_output),
                "duration_s": _probe_duration(str(final_output)),
                "encoder": "h264_nvenc" if _has_nvenc() else "libx264",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
