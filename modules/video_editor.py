"""Tab 1 Orchestrator: Reference-Style Automated Video Editor (IG / YT / FB).

Runs every heavy engine in an isolated subprocess worker to guarantee strict
Colab Free T4 RAM/VRAM safety.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional

from core.config import WORKERS_DIR, backup_to_drive, get_paths, make_job_dir
from core.llm_client import LLMRouter, available_providers
from core.memory_utils import LogFn, cleanup_runtime, run_isolated_subprocess, run_python_worker
from core.platform_specs import get_platform_preset

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _download_reference_video(url: str, dest_dir: Path, log: LogFn) -> Optional[str]:
    """Download reference video using yt-dlp (with graceful fallback message for IG/FB walls)."""
    ytdlp = shutil.which("yt-dlp")
    if not ytdlp:
        log("[yt-dlp] Binary not found. Please upload a reference video file directly.")
        return None

    out_tmpl = str(dest_dir / "reference.%(ext)s")
    cmd = [
        ytdlp,
        "--no-playlist",
        "-f",
        "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/b",
        "--merge-output-format",
        "mp4",
        "-o",
        out_tmpl,
        url.strip(),
    ]
    log(f"[yt-dlp] Fetching reference video: {url.strip()}")
    res = run_isolated_subprocess(cmd, timeout=180, log_callback=log)
    if res.ok:
        matches = sorted(dest_dir.glob("reference.*"))
        if matches and matches[0].stat().st_size > 10_000:
            return str(matches[0])
    log("[yt-dlp] Download blocked or failed (common on IG/FB). Upload the reference video directly if needed.")
    return None


def _plan_edit_with_llm(analysis: Dict, preset_name: str, log: LogFn) -> Dict:
    """Ask free-tier LLM router for a concise JSON edit plan based on reference stats."""
    default_plan = {
        "transition": "fade",
        "target_shot_duration_s": analysis.get("scenes", {}).get("avg_shot_duration_s", 3.0),
        "caption_style": {
            "accent_color": "#FACC15",
            "text_color": "#FFFFFF",
            "pill_bg": True,
        },
        "notes": "Default pacing derived from PySceneDetect & Librosa metrics.",
    }
    if not available_providers():
        return default_plan

    prompt = (
        f"You are a viral short-form video editor targeting '{preset_name}'.\n"
        f"Reference video analysis:\n{json.dumps(analysis, indent=2)}\n\n"
        "Return a strict JSON object with keys:\n"
        '- "transition": one of ["cut", "fade", "wipeleft", "slideleft", "smoothleft"]\n'
        '- "target_shot_duration_s": float between 1.0 and 5.0\n'
        '- "caption_style": {"accent_color": "#HEX", "text_color": "#FFFFFF", "pill_bg": true|false}\n'
        '- "notes": short 1-sentence rationale\n'
    )
    try:
        plan = LLMRouter().generate_json(prompt=prompt, log_callback=log)
        default_plan.update({k: v for k, v in plan.items() if k in default_plan})
    except Exception as exc:
        log(f"[editor] LLM edit plan skipped ({exc}); using analyzer defaults.")
    return default_plan


def run_video_editor_pipeline(
    media_files: List[str],
    platform_preset_name: str,
    reference_url: str = "",
    reference_upload: Optional[str] = None,
    custom_audio: Optional[str] = None,
    auto_remove_silence: bool = True,
    enable_captions: bool = True,
    caption_backend: str = "auto",
    caption_language: str = "auto",
    fps_override: int = 30,
    log_callback: Optional[LogFn] = None,
) -> Dict:
    """Execute the full end-to-end automated video editing pipeline."""
    log = log_callback or (lambda msg: None)
    if not media_files:
        raise ValueError("Please upload at least one video clip or image.")

    preset = get_platform_preset(platform_preset_name)
    fps = int(fps_override or preset.fps)
    job_dir = make_job_dir("video_edit")
    paths = get_paths()

    try:
        log(f"[editor] Starting job for {preset.name} ({preset.width}x{preset.height} @ {fps}fps)")

        # 1. Separate video clips vs static images
        video_clips = [f for f in media_files if Path(f).suffix.lower() not in IMAGE_EXTS]
        image_clips = [f for f in media_files if Path(f).suffix.lower() in IMAGE_EXTS]

        # 2. Optional auto-editor silence removal on video clips
        if auto_remove_silence and video_clips:
            log("[editor] Step 1/7: Smart silence removal via WyattBlue/auto-editor ...")
            ae_res = run_python_worker(
                WORKERS_DIR / "auto_editor_worker.py",
                {
                    "clips": video_clips,
                    "output_dir": str(job_dir / "ae_clean"),
                    "margin": "0.2sec",
                    "threshold": 0.04,
                },
                timeout=600,
                log_callback=log,
            )
            cleaned_videos = ae_res["clips"]
        else:
            cleaned_videos = video_clips

        # Preserve original media ordering
        ordered_media: List[str] = []
        v_iter = iter(cleaned_videos)
        for orig in media_files:
            if Path(orig).suffix.lower() in IMAGE_EXTS:
                ordered_media.append(orig)
            else:
                ordered_media.append(next(v_iter))

        # 3. Reference video analysis (Direct upload takes priority over yt-dlp URL)
        ref_path: Optional[str] = None
        if reference_upload and Path(reference_upload).is_file():
            ref_path = reference_upload
            log(f"[editor] Step 2/7: Using uploaded reference video: {Path(ref_path).name}")
        elif reference_url and reference_url.strip():
            log("[editor] Step 2/7: Fetching reference video via yt-dlp ...")
            ref_path = _download_reference_video(reference_url, job_dir / "ref", log)

        if ref_path:
            analysis = run_python_worker(
                WORKERS_DIR / "ref_analyzer_worker.py",
                {"reference_video": ref_path, "work_dir": str(job_dir / "ref_work")},
                timeout=300,
                log_callback=log,
            )
            edit_plan = _plan_edit_with_llm(analysis, preset.name, log)
        else:
            log("[editor] Step 2/7: No reference provided; using clean cinematic defaults.")
            analysis = {
                "scenes": {"avg_shot_duration_s": 3.0},
                "audio": {"bpm": 120.0},
                "color": {
                    "ffmpeg_grade": {
                        "brightness": 0.0,
                        "contrast": 1.06,
                        "saturation": 1.08,
                        "warmth": 0.02,
                        "tint": 0.0,
                    }
                },
            }
            edit_plan = _plan_edit_with_llm(analysis, preset.name, log)

        shot_dur = float(edit_plan.get("target_shot_duration_s", 3.0))
        color_grade = analysis.get("color", {}).get("ffmpeg_grade", {})

        # 4. MediaPipe Smart Auto-Reframe & Ken Burns static image motion
        log("[editor] Step 3/7: MediaPipe Smart Auto-Reframe + Ken Burns preparation ...")
        prep_res = run_python_worker(
            WORKERS_DIR / "reframe_worker.py",
            {
                "media_files": ordered_media,
                "output_dir": str(job_dir / "reframed"),
                "width": preset.width,
                "height": preset.height,
                "fps": fps,
                "shot_duration_s": max(2.0, min(5.0, shot_dur)),
            },
            timeout=900,
            log_callback=log,
        )

        # 5. Assemble beat/cut-synced rough cut
        log("[editor] Step 4/7: Assembling timeline with matching transitions ...")
        assembled_path = job_dir / "assembled.mp4"
        concat_res = run_python_worker(
            WORKERS_DIR / "ffmpeg_assemble_worker.py",
            {
                "mode": "concat_only",
                "clips": prep_res["clips"],
                "output_path": str(assembled_path),
                "work_dir": str(job_dir / "concat_work"),
                "fps": fps,
                "transition": edit_plan.get("transition", "fade"),
                "target_shot_duration_s": shot_dur,
                "apply_pacing": bool(ref_path),
            },
            timeout=600,
            log_callback=log,
        )
        duration_s = float(concat_res["duration_s"])

        # 6. Word-level subtitles via whisperX / Groq Whisper -> Playwright Chromium PNGs
        caption_concat_file: Optional[str] = None
        transcript_text = ""
        if enable_captions:
            log("[editor] Step 5/7: Generating word-level timestamps (WhisperX / Groq Whisper) ...")
            trans_res = run_python_worker(
                WORKERS_DIR / "whisperx_worker.py",
                {
                    "media_path": str(assembled_path),
                    "backend": caption_backend,
                    "language": caption_language,
                    "model_size": "small",
                    "work_dir": str(job_dir / "whisper_work"),
                },
                timeout=900,
                log_callback=log,
            )
            words = trans_res.get("words", [])
            transcript_text = trans_res.get("text", "")
            if words:
                log(
                    f"[editor] Step 6/7: Rendering {len(words)} safe-zone caption words via "
                    f"shared Chromium (Noto Sans Tamil) ..."
                )
                cap_res = run_python_worker(
                    WORKERS_DIR / "playwright_worker.py",
                    {
                        "mode": "captions",
                        "words": words,
                        "width": preset.width,
                        "height": preset.height,
                        "duration_s": duration_s,
                        "safe_zone": preset.safe_zone_px(),
                        "caption_style": edit_plan.get("caption_style", {}),
                        "output_dir": str(job_dir / "captions_png"),
                    },
                    timeout=600,
                    log_callback=log,
                )
                caption_concat_file = cap_res.get("concat_file")
            else:
                log("[editor] No spoken words detected; skipping caption overlay.")
        else:
            log("[editor] Steps 5-6/7: Captions disabled by user.")

        # 7. Final color grade + caption overlay + custom audio + -14 LUFS + NVENC/x264
        log("[editor] Step 7/7: Final GPU FFmpeg export (-14 LUFS, AAC 192k) ...")
        out_name = f"edited_{preset.slug}_{job_dir.name}.mp4"
        final_output = paths.outputs_dir / out_name
        final_res = run_python_worker(
            WORKERS_DIR / "ffmpeg_assemble_worker.py",
            {
                "mode": "full",
                "assembled_path": str(assembled_path),
                "output_path": str(final_output),
                "work_dir": str(job_dir / "final_work"),
                "color_grade": color_grade,
                "fps": fps,
                "video_bitrate": preset.video_bitrate,
                "target_lufs": preset.target_lufs,
                "custom_audio": custom_audio if (custom_audio and Path(custom_audio).is_file()) else None,
                "caption_concat_file": caption_concat_file,
            },
            timeout=900,
            log_callback=log,
        )

        drive_path = backup_to_drive(final_output, category="video_editor")
        if drive_path:
            log(f"[drive] Backed up output to {drive_path}")

        return {
            "output_path": str(final_output),
            "drive_path": drive_path,
            "duration_s": final_res.get("duration_s", duration_s),
            "encoder": final_res.get("encoder", "libx264"),
            "edit_plan": edit_plan,
            "analysis": analysis,
            "transcript": transcript_text,
        }
    finally:
        cleanup_runtime(temp_paths=[job_dir])
