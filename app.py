"""Cloud Creative Studio — Unified 5-Tab Keyboard-First Gradio Web UI.

Strict memory safety: this process NEVER imports torch, whisperx, mediapipe,
bpy, manim, or diffusers. Every job executes inside isolated subprocess workers
with live streaming logs and automatic Google Drive backup.
"""

from __future__ import annotations

import argparse
import os
import queue
import threading
import time
import traceback
from pathlib import Path
from typing import Callable, Generator, List, Optional, Tuple

import gradio as gr

from core.config import (
    detect_runtime,
    get_paths,
    is_drive_mounted,
    resolve_blender_executable,
    resolve_chromium_executable,
)
from core.llm_client import available_providers
from core.memory_utils import get_memory_snapshot, prune_old_jobs
from core.platform_specs import PLATFORM_PRESETS, SOCIAL_EXPORT_FORMATS
from modules.blender_engine import run_blender_animation
from modules.illustration_engine import run_illustration_pipeline
from modules.manim_engine import run_manim_animation
from modules.remotion_engine import auto_pick_vector_engine, run_remotion_animation
from modules.social_packager import run_social_packager
from modules.video_editor import run_video_editor_pipeline

APP_CSS = """
.ccs-header {
  background: linear-gradient(135deg, #0b1120 0%, #172554 55%, #0f172a 100%);
  border: 1px solid rgba(56, 189, 248, 0.25);
  border-radius: 14px;
  padding: 16px 22px;
  margin-bottom: 12px;
  color: #f8fafc;
}
.ccs-log textarea {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
  font-size: 12px !important;
  line-height: 1.45 !important;
}
button:focus-visible, input:focus-visible, textarea:focus-visible, select:focus-visible {
  outline: 2px solid #38bdf8 !important;
  outline-offset: 2px !important;
}
"""


def _status_markdown() -> str:
    mem = get_memory_snapshot()
    providers = available_providers()
    prov_str = ", ".join(p.upper() for p in providers) if providers else "None (set API key!)"
    chromium = "Ready" if resolve_chromium_executable() else "Missing"
    blender = "Ready" if resolve_blender_executable() else "Missing"
    drive = "Mounted" if is_drive_mounted() else "Local Only"
    return (
        f"**Runtime:** `{detect_runtime()}` | "
        f"**Drive:** `{drive}` | "
        f"**RAM:** `{mem['ram']}` | "
        f"**GPU:** `{mem['vram']}` | "
        f"**LLMs:** `{prov_str}` | "
        f"**Chromium:** `{chromium}` | "
        f"**Blender:** `{blender}`"
    )


def _stream_job(
    worker_fn: Callable[[Callable[[str], None]], dict],
    done_formatter: Callable[[dict, str], Tuple],
    error_outputs: Callable[[str], Tuple],
) -> Generator[Tuple, None, None]:
    """Run a blocking orchestrator on a background thread while streaming live logs."""
    log_q: "queue.Queue[str]" = queue.Queue()
    result_box: dict = {"data": None, "error": None}
    lines: List[str] = []

    def push_log(msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        log_q.put(f"[{stamp}] {msg}")

    def _runner() -> None:
        try:
            result_box["data"] = worker_fn(push_log)
        except Exception as exc:
            result_box["error"] = f"{exc}\n\n{traceback.format_exc()[-1800:]}"

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()

    while thread.is_alive() or not log_q.empty():
        updated = False
        while True:
            try:
                lines.append(log_q.get_nowait())
                updated = True
            except queue.Empty:
                break
        if updated:
            yield error_outputs("\n".join(lines[-250:]))
        else:
            time.sleep(0.25)

    thread.join(timeout=1.0)
    full_log = "\n".join(lines[-300:])
    if result_box["error"]:
        full_log = f"{full_log}\n\n[FAILED] {result_box['error']}".strip()
        yield error_outputs(full_log)
    else:
        yield done_formatter(result_box["data"], full_log)


def _file_list(files) -> List[str]:
    if not files:
        return []
    out: List[str] = []
    for item in files:
        if isinstance(item, str):
            out.append(item)
        elif hasattr(item, "name"):
            out.append(item.name)
    return out


def _single_file(item) -> Optional[str]:
    if not item:
        return None
    if isinstance(item, str):
        return item
    return getattr(item, "name", None)


# --- Tab Handlers ---

def handle_video_editor(
    media_files,
    ref_url: str,
    ref_upload,
    custom_audio,
    platform_name: str,
    auto_silence: bool,
    enable_captions: bool,
    caption_backend: str,
    caption_lang: str,
    fps_choice: str,
):
    files = _file_list(media_files)
    ref_file = _single_file(ref_upload)
    aud_file = _single_file(custom_audio)
    fps = int(fps_choice)

    def _run(log):
        return run_video_editor_pipeline(
            media_files=files,
            platform_preset_name=platform_name,
            reference_url=ref_url or "",
            reference_upload=ref_file,
            custom_audio=aud_file,
            auto_remove_silence=bool(auto_silence),
            enable_captions=bool(enable_captions),
            caption_backend=caption_backend,
            caption_language=caption_lang,
            fps_override=fps,
            log_callback=log,
        )

    def _done(res: dict, logs: str):
        extra = f"\n\n[DONE] Encoder: {res['encoder']} | Duration: {res['duration_s']:.1f}s"
        if res.get("drive_path"):
            extra += f"\n[DRIVE] {res['drive_path']}"
        return (
            res["output_path"],
            res["output_path"],
            res.get("transcript", ""),
            logs + extra,
        )

    def _err(logs: str):
        return (None, None, "", logs)

    yield from _stream_job(_run, _done, _err)


def handle_vector_animation(
    prompt: str,
    svg_upload,
    piped_svg_path: str,
    engine_choice: str,
    duration_s: float,
    aspect_ratio: str,
    transparent: bool,
):
    svg_file = _single_file(svg_upload) or (piped_svg_path if piped_svg_path and Path(piped_svg_path).is_file() else None)

    def _run(log):
        if engine_choice.startswith("Manim"):
            selected = "manim"
        elif engine_choice.startswith("Remotion"):
            selected = "remotion"
        else:
            selected = auto_pick_vector_engine(prompt, svg_file)
            log(f"[vector] Auto-Pick selected engine: {selected.upper()}")

        if selected == "manim":
            return run_manim_animation(
                prompt=prompt,
                duration_s=float(duration_s),
                aspect_ratio=aspect_ratio,
                svg_path=svg_file,
                transparent=bool(transparent),
                fps=60,
                log_callback=log,
            )
        return run_remotion_animation(
            prompt=prompt,
            duration_s=float(duration_s),
            aspect_ratio=aspect_ratio,
            svg_path=svg_file,
            transparent=bool(transparent),
            fps=30,
            log_callback=log,
        )

    def _done(res: dict, logs: str):
        summary = f"\n\n[DONE] Engine: {res['engine'].upper()} | Self-heal attempts: {res['attempts']}"
        if res.get("drive_path"):
            summary += f"\n[DRIVE] {res['drive_path']}"
        return (
            res["output_path"],
            res["output_path"],
            res.get("code", ""),
            logs + summary,
        )

    def _err(logs: str):
        return (None, None, "", logs)

    yield from _stream_job(_run, _done, _err)


def handle_blender_3d(
    prompt: str,
    model_upload,
    style_preset: str,
    duration_s: float,
    aspect_ratio: str,
    transparent: bool,
    samples: int,
):
    model_file = _single_file(model_upload)

    def _run(log):
        return run_blender_animation(
            prompt=prompt,
            style_preset=style_preset,
            duration_s=float(duration_s),
            aspect_ratio=aspect_ratio,
            model_upload=model_file,
            transparent=bool(transparent),
            samples=int(samples),
            fps=24,
            log_callback=log,
        )

    def _done(res: dict, logs: str):
        vid_preview = res["output_path"] if res["output_path"].endswith(".mp4") else None
        summary = f"\n\n[DONE] Self-heal attempts: {res['attempts']}"
        if res.get("frame_count"):
            summary += f" | Transparent PNG frames: {res['frame_count']}"
        if res.get("drive_path"):
            summary += f"\n[DRIVE] {res['drive_path']}"
        return (
            vid_preview,
            res["output_path"],
            res.get("code", ""),
            logs + summary,
        )

    def _err(logs: str):
        return (None, None, "", logs)

    yield from _stream_job(_run, _done, _err)


def handle_illustration(
    prompt: str,
    style_preset: str,
    aspect_ratio: str,
    remove_bg: bool,
    vectorize_svg: bool,
    local_diffusers_fallback: bool,
):
    def _run(log):
        return run_illustration_pipeline(
            prompt=prompt,
            style_preset=style_preset,
            aspect_ratio=aspect_ratio,
            remove_bg=bool(remove_bg),
            vectorize_svg=bool(vectorize_svg),
            use_local_diffusers_fallback=bool(local_diffusers_fallback),
            log_callback=log,
        )

    def _done(res: dict, logs: str):
        extra = "\n\n[DONE] Illustration pipeline complete."
        if res.get("svg_path"):
            extra += f"\n[SVG READY] {res['svg_path']}"
        if res.get("drive_paths"):
            extra += f"\n[DRIVE] {len(res['drive_paths'])} files backed up."
        return (
            res["display_png"],
            res.get("transparent_png") or res["base_png"],
            res.get("svg_path"),
            res.get("svg_path") or "",
            res["display_png"],
            logs + extra,
        )

    def _err(logs: str):
        return (None, None, None, "", "", logs)

    yield from _stream_job(_run, _done, _err)


def handle_social_packager(
    artwork_upload,
    piped_art_path: str,
    headline: str,
    subtext: str,
    badge_text: str,
    formats: List[str],
    layout_style: str,
    accent_color: str,
):
    art_file = _single_file(artwork_upload) or (
        piped_art_path if piped_art_path and Path(piped_art_path).is_file() else None
    )

    def _run(log):
        return run_social_packager(
            headline=headline,
            subtext=subtext,
            selected_formats=formats or [],
            artwork_path=art_file,
            layout_style=layout_style,
            accent_color=accent_color,
            badge_text=badge_text,
            log_callback=log,
        )

    def _done(res: dict, logs: str):
        extra = f"\n\n[DONE] Rendered {len(res['posters'])} poster formats."
        if res.get("drive_zip"):
            extra += f"\n[DRIVE] {res['drive_zip']}"
        return (res["posters"], res["zip_path"], logs + extra)

    def _err(logs: str):
        return ([], None, logs)

    yield from _stream_job(_run, _done, _err)


def build_ui() -> gr.Blocks:
    paths = get_paths()
    prune_old_jobs(paths.jobs_dir, max_age_hours=6.0)

    with gr.Blocks(title="Cloud Creative Studio", css=APP_CSS, theme=gr.themes.Soft(primary_hue="sky")) as demo:
        piped_svg_state = gr.State("")
        piped_art_state = gr.State("")

        gr.HTML(
            """
            <div class="ccs-header">
              <h1 style="margin:0;font-size:1.55rem;">Cloud Creative Studio — 100% Free-Tier AI Media Suite</h1>
              <p style="margin:6px 0 0 0;opacity:0.86;font-size:0.92rem;">
                Zero-local T4/Kaggle execution • Subprocess VRAM Isolation • Shared Chromium (Tamil &amp; English) • 3-Retry Self-Healing Engine
              </p>
            </div>
            """
        )
        with gr.Row():
            status_md = gr.Markdown(_status_markdown())
            refresh_btn = gr.Button("Refresh Status", size="sm", scale=0)
        refresh_btn.click(fn=_status_markdown, outputs=[status_md])

        with gr.Tabs(elem_id="main-tabs") as tabs:
            # --- TAB 1: Reference-Style Video Editor ---
            with gr.Tab("1. Video Editor (IG/YT/FB)", id="tab_editor"):
                with gr.Row():
                    with gr.Column(scale=1):
                        t1_media = gr.File(
                            label="User Video Clips & Images (Multiple)",
                            file_count="multiple",
                            file_types=["video", "image"],
                        )
                        t1_audio = gr.File(label="Optional Custom Background Audio", file_types=["audio"])
                        t1_ref_url = gr.Textbox(
                            label="Reference Video URL (yt-dlp)",
                            placeholder="https://www.youtube.com/shorts/...",
                        )
                        t1_ref_upload = gr.File(
                            label="Reference Video Upload (Mandatory Fallback for IG/FB)",
                            file_types=["video"],
                        )
                        with gr.Row():
                            t1_platform = gr.Dropdown(
                                choices=list(PLATFORM_PRESETS.keys()),
                                value="IG Reels 9:16",
                                label="Target Platform Preset",
                            )
                            t1_fps = gr.Dropdown(choices=["30", "60"], value="30", label="FPS")
                        with gr.Row():
                            t1_silence = gr.Checkbox(label="Auto-Remove Silence (auto-editor)", value=True)
                            t1_caps = gr.Checkbox(label="Burn Safe-Zone Word Captions", value=True)
                        with gr.Row():
                            t1_cap_backend = gr.Dropdown(
                                choices=["auto", "groq", "whisperx"],
                                value="auto",
                                label="Caption Engine",
                            )
                            t1_cap_lang = gr.Dropdown(
                                choices=["auto", "en", "ta"],
                                value="auto",
                                label="Speech Language",
                            )
                        t1_btn = gr.Button("Run Automated Video Edit", variant="primary")
                    with gr.Column(scale=1):
                        t1_video = gr.Video(label="Edited Video Output")
                        t1_file = gr.File(label="Download MP4")
                        t1_transcript = gr.Textbox(label="Detected Transcript", lines=3, interactive=False)
                        t1_logs = gr.Textbox(
                            label="Live Subprocess Logs",
                            lines=12,
                            interactive=False,
                            elem_classes=["ccs-log"],
                        )

                t1_btn.click(
                    fn=handle_video_editor,
                    inputs=[
                        t1_media,
                        t1_ref_url,
                        t1_ref_upload,
                        t1_audio,
                        t1_platform,
                        t1_silence,
                        t1_caps,
                        t1_cap_backend,
                        t1_cap_lang,
                        t1_fps,
                    ],
                    outputs=[t1_video, t1_file, t1_transcript, t1_logs],
                )

            # --- TAB 2: Vector Animation (Manim + Remotion) ---
            with gr.Tab("2. Vector Animation (Manim + Remotion)", id="tab_vector"):
                with gr.Row():
                    with gr.Column(scale=1):
                        t2_prompt = gr.Textbox(
                            label="Vector Animation Prompt (English / தமிழ்)",
                            lines=4,
                            placeholder="Kinetic neon Tamil+English title card saying 'வணக்கம்' with spring physics and geometric waves...",
                        )
                        t2_svg = gr.File(label="Optional SVG Upload (or piped from Tab 4)", file_types=[".svg"])
                        t2_piped_info = gr.Textbox(label="Active Piped SVG from Tab 4", interactive=False)
                        t2_engine = gr.Dropdown(
                            choices=[
                                "Auto-Pick",
                                "Manim - Explainer/Morphing/Diagrams",
                                "Remotion - Kinetic Text/Social Motion Graphics/SVG",
                            ],
                            value="Auto-Pick",
                            label="Animation Engine",
                        )
                        with gr.Row():
                            t2_duration = gr.Slider(3, 20, value=6, step=1, label="Duration (s)")
                            t2_aspect = gr.Dropdown(
                                choices=["9:16", "16:9", "4:5", "1:1"],
                                value="9:16",
                                label="Aspect Ratio",
                            )
                        t2_transparent = gr.Checkbox(label="Transparent Background (.webm alpha)", value=False)
                        t2_btn = gr.Button("Generate & Render Vector Animation", variant="primary")
                    with gr.Column(scale=1):
                        t2_video = gr.Video(label="Rendered Motion Graphic")
                        t2_file = gr.File(label="Download Video")
                        t2_code = gr.Code(label="Final Verified Code (After Self-Healing)", language="python", lines=10)
                        t2_logs = gr.Textbox(
                            label="Live Subprocess & Self-Heal Logs",
                            lines=10,
                            interactive=False,
                            elem_classes=["ccs-log"],
                        )

                t2_btn.click(
                    fn=handle_vector_animation,
                    inputs=[t2_prompt, t2_svg, piped_svg_state, t2_engine, t2_duration, t2_aspect, t2_transparent],
                    outputs=[t2_video, t2_file, t2_code, t2_logs],
                )

            # --- TAB 3: Blender 3D Animation ---
            with gr.Tab("3. 3D Animation (Blender GPU)", id="tab_blender"):
                with gr.Row():
                    with gr.Column(scale=1):
                        t3_prompt = gr.Textbox(
                            label="3D Scene Prompt",
                            lines=4,
                            placeholder="Floating isometric glowing crystal monolith surrounded by orbiting metallic rings...",
                        )
                        t3_model = gr.File(label="Optional 3D Model (.glb / .fbx)", file_types=[".glb", ".gltf", ".fbx"])
                        t3_style = gr.Dropdown(
                            choices=[
                                "Isometric",
                                "3D Typography",
                                "Abstract Loop",
                                "Toon/Grease Pencil",
                                "Product Showcase",
                            ],
                            value="Isometric",
                            label="Style Preset",
                        )
                        with gr.Row():
                            t3_duration = gr.Slider(3, 15, value=4, step=1, label="Duration (s)")
                            t3_aspect = gr.Dropdown(
                                choices=["9:16", "16:9", "4:5", "1:1"],
                                value="9:16",
                                label="Aspect Ratio",
                            )
                        with gr.Row():
                            t3_samples = gr.Slider(12, 64, value=24, step=4, label="Cycles Samples (OIDN)")
                            t3_transparent = gr.Checkbox(label="Transparent PNG Sequence ZIP", value=False)
                        t3_btn = gr.Button("Render 3D Animation (Cycles GPU)", variant="primary")
                    with gr.Column(scale=1):
                        t3_video = gr.Video(label="3D Render Preview (MP4)")
                        t3_file = gr.File(label="Download MP4 / PNG Sequence ZIP")
                        t3_code = gr.Code(label="Final Verified bpy Script", language="python", lines=10)
                        t3_logs = gr.Textbox(
                            label="Live Blender & Self-Heal Logs",
                            lines=10,
                            interactive=False,
                            elem_classes=["ccs-log"],
                        )

                t3_btn.click(
                    fn=handle_blender_3d,
                    inputs=[t3_prompt, t3_model, t3_style, t3_duration, t3_aspect, t3_transparent, t3_samples],
                    outputs=[t3_video, t3_file, t3_code, t3_logs],
                )

            # --- TAB 4: 2D Illustration & vtracer ---
            with gr.Tab("4. 2D Art & Auto-Vectorizer (vtracer)", id="tab_illustrate"):
                with gr.Row():
                    with gr.Column(scale=1):
                        t4_prompt = gr.Textbox(
                            label="Illustration Prompt",
                            lines=3,
                            placeholder="Minimalist futuristic Tamil coffee cup mascot logo, bold clean shapes...",
                        )
                        with gr.Row():
                            t4_style = gr.Dropdown(
                                choices=[
                                    "Flat Vector",
                                    "Comic/Anime",
                                    "Line Art",
                                    "Digital Painting",
                                    "Sticker/Isolated PNG",
                                ],
                                value="Flat Vector",
                                label="Style Preset",
                            )
                            t4_aspect = gr.Dropdown(
                                choices=["1:1", "9:16", "16:9", "4:5"],
                                value="1:1",
                                label="Aspect Ratio",
                            )
                        t4_rembg = gr.Checkbox(label="Remove Background (rembg -> Transparent PNG)", value=True)
                        t4_vtracer = gr.Checkbox(label="Convert to Multi-Color Vector SVG (vtracer)", value=True)
                        t4_local_fb = gr.Checkbox(
                            label="Enable Isolated Local Diffusers Fallback (uses T4 VRAM)",
                            value=False,
                        )
                        t4_btn = gr.Button("Generate Art & Vectorize", variant="primary")
                        with gr.Row():
                            send_to_t2_btn = gr.Button("Send SVG → Tab 2 (Animate)")
                            send_to_t5_btn = gr.Button("Send Art → Tab 5 (Social Poster)")
                    with gr.Column(scale=1):
                        t4_preview = gr.Image(label="Artwork Preview", type="filepath")
                        t4_png_file = gr.File(label="Download PNG (Canva-Ready)")
                        t4_svg_file = gr.File(label="Download Vector SVG")
                        t4_logs = gr.Textbox(
                            label="Live Subprocess Logs",
                            lines=8,
                            interactive=False,
                            elem_classes=["ccs-log"],
                        )

                t4_btn.click(
                    fn=handle_illustration,
                    inputs=[t4_prompt, t4_style, t4_aspect, t4_rembg, t4_vtracer, t4_local_fb],
                    outputs=[t4_preview, t4_png_file, t4_svg_file, piped_svg_state, piped_art_state, t4_logs],
                )

                send_to_t2_btn.click(
                    fn=lambda svg_p: (svg_p or "No SVG generated yet", gr.Tabs(selected="tab_vector")),
                    inputs=[piped_svg_state],
                    outputs=[t2_piped_info, tabs],
                )

            # --- TAB 5: Social Media Packager ---
            with gr.Tab("5. Social Media Art & Safe-Zone Packager", id="tab_social"):
                with gr.Row():
                    with gr.Column(scale=1):
                        t5_art = gr.File(label="Artwork / SVG / 3D Frame Upload", file_types=["image", ".svg"])
                        t5_piped_info = gr.Textbox(label="Active Piped Artwork from Tab 4", interactive=False)
                        t5_headline = gr.Textbox(
                            label="Headline (English / தமிழ்)",
                            value="புதிய AI ஸ்டுடியோ",
                            placeholder="Bold poster headline...",
                        )
                        t5_subtext = gr.Textbox(
                            label="Subtext (English / தமிழ்)",
                            value="100% Free-Tier Cloud Automation for Creators",
                            lines=2,
                        )
                        t5_badge = gr.Textbox(label="Optional Top Badge", value="NEW")
                        t5_formats = gr.CheckboxGroup(
                            choices=list(SOCIAL_EXPORT_FORMATS.keys()),
                            value=list(SOCIAL_EXPORT_FORMATS.keys()),
                            label="Multi-Platform Export Batch",
                        )
                        with gr.Row():
                            t5_layout = gr.Dropdown(
                                choices=[
                                    "Modern Gradient",
                                    "Bold Creator Dark",
                                    "Minimal Editorial",
                                    "Neon Cyber Poster",
                                ],
                                value="Modern Gradient",
                                label="Layout Style",
                            )
                            t5_accent = gr.Textbox(label="Accent Hex Color", value="#38BDF8")
                        t5_btn = gr.Button("Render Safe-Zone Batch ZIP (Chromium)", variant="primary")
                    with gr.Column(scale=1):
                        t5_gallery = gr.Gallery(label="Rendered Posters", columns=2, height="auto")
                        t5_zip = gr.File(label="Download All Sizes (.zip)")
                        t5_logs = gr.Textbox(
                            label="Live Playwright Chromium Logs",
                            lines=8,
                            interactive=False,
                            elem_classes=["ccs-log"],
                        )

                t5_btn.click(
                    fn=handle_social_packager,
                    inputs=[t5_art, piped_art_state, t5_headline, t5_subtext, t5_badge, t5_formats, t5_layout, t5_accent],
                    outputs=[t5_gallery, t5_zip, t5_logs],
                )

                send_to_t5_btn.click(
                    fn=lambda art_p: (art_p or "No artwork generated yet", gr.Tabs(selected="tab_social")),
                    inputs=[piped_art_state],
                    outputs=[t5_piped_info, tabs],
                )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="Create public Gradio share link")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    demo = build_ui()
    demo.queue(max_size=8).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share or detect_runtime() in ("colab", "kaggle"),
        show_error=True,
    )


if __name__ == "__main__":
    main()
