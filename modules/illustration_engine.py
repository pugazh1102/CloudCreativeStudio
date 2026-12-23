"""Tab 4 Engine: Automated 2D Drawing, Illustration, Background Removal & SVG Vectorization.

Pipeline:
  1. Generate base art via free-tier cloud image APIs (Gemini Imagen / HuggingFace / Pollinations)
     or optional isolated low-VRAM Diffusers fallback worker.
  2. Optional `rembg` subprocess -> Canva-ready transparent PNG.
  3. Optional `visioncortex/vtracer` subprocess -> clean multi-color `.svg`
     ready to be piped directly into Tab 2 (`Manim` / `Remotion`).
"""

from __future__ import annotations

import json
import random
import shutil
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Optional

from core.config import WORKERS_DIR, backup_to_drive, get_paths, get_secret, make_job_dir
from core.memory_utils import LogFn, cleanup_runtime, run_python_worker
from core.platform_specs import resolve_dimensions

STYLE_PROMPTS = {
    "Flat Vector": "clean flat vector illustration, bold crisp geometric shapes, limited vibrant color palette, minimal gradients, centered composition, solid plain background, svg-friendly",
    "Comic/Anime": "vibrant anime comic art illustration, sharp clean ink linework, cel shading, expressive lighting, centered subject",
    "Line Art": "minimalist black and white ink line art drawing, crisp clean outlines, high contrast pure white background, vector-ready",
    "Digital Painting": "detailed modern digital painting, painterly brushwork, cinematic lighting, rich color harmony, studio quality",
    "Sticker/Isolated PNG": "die-cut sticker design, clean bold outline, centered single object, solid pure white background, flat crisp colors, vector-ready",
}


def _generate_via_pollinations(prompt: str, width: int, height: int, out_path: Path, log: LogFn) -> bool:
    seed = random.randint(1, 999999)
    encoded = urllib.parse.quote(prompt, safe="")
    url = f"https://image.pollinations.ai/prompt/{encoded}?width={width}&height={height}&seed={seed}&nologo=true"
    log("[illustrate] Requesting image from Pollinations.ai free endpoint ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "CloudCreativeStudio/1.0"})
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = resp.read()
        if len(data) > 4096:
            out_path.write_bytes(data)
            return True
    except Exception as exc:
        log(f"[illustrate] Pollinations fallback trigger ({exc})")
    return False


def _generate_via_hf(prompt: str, out_path: Path, log: LogFn) -> bool:
    hf_token = get_secret("HF_TOKEN")
    if not hf_token:
        return False
    log("[illustrate] Requesting image from HuggingFace Inference API ...")
    try:
        body = json.dumps({"inputs": prompt}).encode("utf-8")
        req = urllib.request.Request(
            "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell",
            data=body,
            headers={
                "Authorization": f"Bearer {hf_token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
        if len(data) > 4096:
            out_path.write_bytes(data)
            return True
    except Exception as exc:
        log(f"[illustrate] HuggingFace API fallback trigger ({exc})")
    return False


def _generate_via_gemini_image(prompt: str, out_path: Path, log: LogFn) -> bool:
    api_key = get_secret("GEMINI_API_KEY")
    if not api_key:
        return False
    try:
        from google import genai  # type: ignore

        log("[illustrate] Trying Gemini Image API (if enabled on key tier) ...")
        client = genai.Client(api_key=api_key)
        resp = client.models.generate_images(
            model="imagen-3.0-generate-002",
            prompt=prompt,
            config={"number_of_images": 1},
        )
        imgs = getattr(resp, "generated_images", None) or []
        if imgs:
            img_bytes = imgs[0].image.image_bytes
            if img_bytes:
                out_path.write_bytes(img_bytes)
                return True
    except Exception as exc:
        log(f"[illustrate] Gemini image tier unavailable/skipped ({str(exc)[:180]})")
    return False


def run_illustration_pipeline(
    prompt: str,
    style_preset: str = "Flat Vector",
    aspect_ratio: str = "1:1",
    remove_bg: bool = True,
    vectorize_svg: bool = True,
    use_local_diffusers_fallback: bool = False,
    log_callback: Optional[LogFn] = None,
) -> Dict:
    """Generate 2D art, optionally strip background (`rembg`), and trace SVG (`vtracer`)."""
    log = log_callback or (lambda msg: None)
    if not prompt.strip():
        raise ValueError("Please provide an illustration prompt.")

    width, height = resolve_dimensions(aspect_ratio)
    # Keep generation fast and crisp (max 1024px side)
    scale = min(1.0, 1024.0 / max(width, height))
    gen_w = max(512, int(round((width * scale) / 64) * 64))
    gen_h = max(512, int(round((height * scale) / 64) * 64))

    style_suffix = STYLE_PROMPTS.get(style_preset, STYLE_PROMPTS["Flat Vector"])
    full_prompt = f"{prompt.strip()}, {style_suffix}"

    job_dir = make_job_dir("illustrate")
    paths = get_paths()
    base_png = job_dir / "base_art.png"

    try:
        generated = (
            _generate_via_gemini_image(full_prompt, base_png, log)
            or _generate_via_hf(full_prompt, base_png, log)
            or _generate_via_pollinations(full_prompt, gen_w, gen_h, base_png, log)
        )

        if not generated and use_local_diffusers_fallback:
            log("[illustrate] Falling back to isolated low-VRAM Diffusers worker (FP16) ...")
            run_python_worker(
                WORKERS_DIR / "diffusers_worker.py",
                {
                    "prompt": full_prompt,
                    "width": min(gen_w, 768),
                    "height": min(gen_h, 768),
                    "output_path": str(base_png),
                },
                timeout=600,
                log_callback=log,
            )
            generated = base_png.is_file()

        if not generated:
            raise RuntimeError(
                "Could not generate image via free-tier cloud APIs. "
                "Enable `Local Diffusers Fallback` or set `HF_TOKEN` / `GEMINI_API_KEY`."
            )

        out_base = paths.outputs_dir / f"art_{job_dir.name}.png"
        shutil.copy2(base_png, out_base)
        active_png = out_base

        transparent_png: Optional[Path] = None
        if remove_bg:
            log("[illustrate] Running isolated `rembg` worker ...")
            nobg_path = paths.outputs_dir / f"art_nobg_{job_dir.name}.png"
            run_python_worker(
                WORKERS_DIR / "rembg_worker.py",
                {"input_path": str(out_base), "output_path": str(nobg_path)},
                timeout=300,
                log_callback=log,
            )
            transparent_png = nobg_path
            active_png = nobg_path

        svg_path: Optional[Path] = None
        if vectorize_svg:
            log("[illustrate] Running isolated `visioncortex/vtracer` SVG worker ...")
            out_svg = paths.outputs_dir / f"vector_{job_dir.name}.svg"
            colormode = "binary" if style_preset == "Line Art" else "color"
            run_python_worker(
                WORKERS_DIR / "vtracer_worker.py",
                {
                    "input_path": str(active_png),
                    "output_path": str(out_svg),
                    "colormode": colormode,
                    "filter_speckle": 6,
                    "color_precision": 6,
                },
                timeout=180,
                log_callback=log,
            )
            svg_path = out_svg

        # Backup deliverables to Drive
        drive_paths = []
        for f in (out_base, transparent_png, svg_path):
            if f is not None:
                d = backup_to_drive(f, category="illustrations_svg")
                if d:
                    drive_paths.append(d)

        return {
            "base_png": str(out_base),
            "transparent_png": str(transparent_png) if transparent_png else None,
            "svg_path": str(svg_path) if svg_path else None,
            "display_png": str(active_png),
            "drive_paths": drive_paths,
        }
    finally:
        cleanup_runtime(temp_paths=[job_dir])
