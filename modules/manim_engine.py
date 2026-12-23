"""Tab 2 Engine A: Lightweight Manim Vector Animation (Cairo/Pango + Noto Sans Tamil).

Strictly avoids LaTeX/TeXLive (`Tex`/`MathTex`) so it installs in seconds on
Google Colab Free T4 & Kaggle Notebooks while rendering crisp Tamil/English
motion graphics and SVG animations via our 3-retry Self-Healing Executor.
"""

from __future__ import annotations

import ast
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, Optional

from core.config import TEMPLATES_DIR, backup_to_drive, get_paths, make_job_dir
from core.llm_client import LLMRouter
from core.memory_utils import LogFn, cleanup_runtime
from core.platform_specs import resolve_dimensions, safe_insets_for_aspect
from core.self_healer import SelfHealingExecutor

MANIM_SYSTEM_PROMPT = """You are a Principal Manim Community v0.18+ motion graphics engineer.
Write a clean, self-contained Python file defining a class named `GeneratedScene(StudioScene)`.

STRICT RULES:
1. Import base class via: `from manim_base import StudioScene`
   Also import needed Manim symbols directly from `manim`.
2. NEVER use `Tex`, `MathTex`, `SingleStringMathTex`, or any LaTeX/TeXLive class.
   Always use `self.make_text(...)` or `MarkupText(..., font="Noto Sans Tamil")` for text.
3. For Tamil text (`\u0B80-\u0BFF`) or mixed Tamil+English, `self.make_text(txt, font_size=..., color=...)`
   automatically uses Pango + Noto Sans Tamil and clamps width inside the UI Safe Zone.
4. Use `self.safe_center`, `self.safe_width`, `self.safe_height`, and `self.fit_in_safe_zone(obj)`.
5. If an SVG asset path is available, load it with `svg = self.load_safe_svg()`.
   Handle `if svg is not None:` gracefully!
6. Target the requested duration cleanly with smooth `Create`, `Write`, `FadeIn`,
   `Transform`, `ReplacementTransform`, `Indicate`, and `self.wait(...)` calls.
7. Output ONLY valid Python code inside a single ```python ... ``` block.
"""


def _validate_manim_code(code: str) -> Optional[str]:
    """Pre-flight AST check + strict ban on TeX/LaTeX classes."""
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return f"Python SyntaxError on line {exc.lineno}: {exc.msg}"

    if "class GeneratedScene" not in code:
        return "Missing required class `GeneratedScene(StudioScene)`."

    banned_tex = re.findall(r"\b(?:MathTex|SingleStringMathTex|TexTemplate|Tex)\s*\(", code)
    if banned_tex:
        return (
            f"Forbidden TeXLive classes detected: {sorted(set(banned_tex))}. "
            "This environment has NO TeXLive. Use `self.make_text(...)` or `MarkupText(...)` instead."
        )
    return None


def _build_initial_prompt(
    prompt: str,
    duration_s: float,
    aspect_ratio: str,
    width: int,
    height: int,
    svg_path: Optional[str],
    transparent: bool,
) -> str:
    svg_note = (
        f"An uploaded/piped SVG file is provided via `self.load_safe_svg()` (file: {Path(svg_path).name}). "
        "Animate it cleanly as a hero graphic!"
        if svg_path
        else "No external SVG uploaded; craft rich geometric/vector shapes natively with Manim."
    )
    bg_note = (
        "Transparent background is enabled — DO NOT add a full-frame opaque background rectangle."
        if transparent
        else "Use a sleek dark modern motion-graphics aesthetic with vibrant accent strokes."
    )
    return (
        f"Create a {duration_s:.1f}-second Manim vector animation.\n"
        f"Aspect ratio: {aspect_ratio} ({width}x{height}).\n"
        f"Prompt: {prompt}\n"
        f"{svg_note}\n"
        f"{bg_note}\n"
        "Use `class GeneratedScene(StudioScene):` with `def construct(self):`.\n"
        "Keep every visual element inside `self.safe_width` x `self.safe_height` around `self.safe_center`."
    )


def _find_rendered_video(media_dir: Path, ext: str) -> Optional[Path]:
    candidates = sorted(
        media_dir.rglob(f"*{ext}"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for c in candidates:
        if "partial_movie_files" not in str(c) and c.stat().st_size > 1024:
            return c
    return None


def run_manim_animation(
    prompt: str,
    duration_s: float = 6.0,
    aspect_ratio: str = "9:16",
    svg_path: Optional[str] = None,
    transparent: bool = False,
    fps: int = 60,
    log_callback: Optional[LogFn] = None,
) -> Dict:
    """Generate and render a Manim vector animation via the 3-retry self-healer."""
    log = log_callback or (lambda msg: None)
    if not prompt.strip():
        raise ValueError("Please provide an animation prompt.")

    width, height = resolve_dimensions(aspect_ratio)
    insets = safe_insets_for_aspect(aspect_ratio)
    job_dir = make_job_dir("manim")
    paths = get_paths()

    # Copy manim_base.py next to generated scene so isolated subprocess imports it cleanly
    shutil.copy2(TEMPLATES_DIR / "manim_base.py", job_dir / "manim_base.py")
    scene_file = job_dir / "generated_scene.py"
    media_dir = job_dir / "media"
    target_ext = ".webm" if transparent else ".mp4"
    expected_out = job_dir / f"manim_render{target_ext}"

    env = {
        "PYTHONPATH": str(job_dir),
        "CCS_TRANSPARENT": "1" if transparent else "0",
        "CCS_SAFE_TOP": str(insets["top"]),
        "CCS_SAFE_BOTTOM": str(insets["bottom"]),
        "CCS_SAFE_LEFT": str(insets["left"]),
        "CCS_SAFE_RIGHT": str(insets["right"]),
    }
    if svg_path and Path(svg_path).is_file():
        staged_svg = job_dir / "asset.svg"
        shutil.copy2(svg_path, staged_svg)
        env["CCS_SVG_ASSET"] = str(staged_svg)

    try:
        llm = LLMRouter()
        user_req = _build_initial_prompt(
            prompt, duration_s, aspect_ratio, width, height, svg_path, transparent
        )
        log("[manim] Generating Manim Scene code via free-tier LLM router ...")
        initial_code = llm.generate_code(
            prompt=user_req,
            system_prompt=MANIM_SYSTEM_PROMPT,
            lang="python",
            temperature=0.25,
            log_callback=log,
        )

        # Manim writes under media/videos/<stem>/<height>p<fps>/<output_file>
        def write_and_prepare(cpath: Path, code: str) -> None:
            cpath.write_text(code, encoding="utf-8")
            # Clear stale media outputs
            if media_dir.exists():
                shutil.rmtree(media_dir, ignore_errors=True)

        healer = SelfHealingExecutor(
            engine_name="manim",
            language="python",
            system_prompt=MANIM_SYSTEM_PROMPT,
            llm_router=llm,
            max_retries=3,
        )

        # Wrap execution so we locate Manim's nested output path accurately
        wrapper_path = job_dir / "run_manim_wrapper.py"
        wrapper_code = f"""
import glob, os, shutil, subprocess, sys
scene_file = {str(scene_file)!r}
media_dir = {str(media_dir)!r}
expected = {str(expected_out)!r}
cmd = [
    sys.executable, "-m", "manim", "render", scene_file, "GeneratedScene",
    "--media_dir", media_dir, "-r", "{width},{height}", "--fps", "{int(fps)}",
    "--disable_caching", "--output_file", os.path.basename(expected),
]
if {bool(transparent)!r}:
    cmd.extend(["-t", "--format=webm"])
else:
    cmd.extend(["--format=mp4"])
proc = subprocess.run(cmd, check=False)
if proc.returncode != 0:
    sys.exit(proc.returncode)
ext = os.path.splitext(expected)[1]
matches = [p for p in glob.glob(os.path.join(media_dir, "**", f"*{{ext}}"), recursive=True) if "partial_movie_files" not in p]
if not matches:
    print("No rendered Manim video found under media_dir", file=sys.stderr)
    sys.exit(2)
matches.sort(key=os.path.getmtime, reverse=True)
shutil.copy2(matches[0], expected)
"""
        wrapper_path.write_text(wrapper_code, encoding="utf-8")

        result = healer.execute(
            user_prompt=user_req,
            initial_code=initial_code,
            code_path=scene_file,
            output_path=expected_out,
            build_command=lambda _c, _o: [sys.executable, str(wrapper_path)],
            cwd=job_dir,
            env=env,
            timeout=600,
            validate_code=_validate_manim_code,
            write_code=write_and_prepare,
            log_callback=log,
            extra_fix_rules="- Never use Tex/MathTex. Always use self.make_text(...) or MarkupText.",
        )

        if not result.success or result.output_path is None:
            raise RuntimeError(
                "Manim failed after 3 auto-debug retries.\n"
                + "\n---\n".join(result.error_history[-2:])
            )

        final_out = paths.outputs_dir / f"manim_{job_dir.name}{target_ext}"
        shutil.copy2(result.output_path, final_out)
        drive_path = backup_to_drive(final_out, category="vector_manim")
        if drive_path:
            log(f"[drive] Backed up Manim render to {drive_path}")

        return {
            "engine": "manim",
            "output_path": str(final_out),
            "drive_path": drive_path,
            "attempts": result.attempts,
            "code": result.final_code,
        }
    finally:
        cleanup_runtime(temp_paths=[job_dir])
