"""Tab 2 Engine B: Remotion React/SVG Motion Graphics Renderer (shared Chromium).

LLM generates a self-contained `src/GeneratedComp.tsx` component inside the
pre-bootstrapped `remotion_studio/` project, then renders headlessly via
`npx remotion render` reusing the single Playwright Chromium binary and
our universal 3-retry Self-Healing Auto-Debug Loop.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Dict, Optional

from core.config import REMOTION_DIR, backup_to_drive, get_paths, make_job_dir, resolve_chromium_executable
from core.llm_client import LLMRouter
from core.memory_utils import LogFn, cleanup_runtime
from core.platform_specs import resolve_dimensions, safe_insets_for_aspect
from core.self_healer import SelfHealingExecutor

REMOTION_SYSTEM_PROMPT = """You are a Principal Remotion v4 React/TypeScript motion graphics engineer.
Write a complete, self-contained `GeneratedComp.tsx` file for Remotion.

STRICT RULES:
1. Export `export interface GeneratedCompProps { ... }` and `export const GeneratedComp: React.FC<GeneratedCompProps> = (props) => { ... };`.
2. Import hooks ONLY from `'react'` and `'remotion'` (e.g., `AbsoluteFill`, `interpolate`, `spring`, `useCurrentFrame`, `useVideoConfig`, `Easing`, `Sequence`).
   DO NOT import uninstalled third-party libraries (no framer-motion, no lucide-react, no gsap, no @remotion/google-fonts).
3. Use `fontFamily: "'Noto Sans Tamil', 'Poppins', 'Montserrat', sans-serif"` so Tamil & English shape flawlessly in Chromium.
4. Keep hero text/content inside safe-zone insets provided via `props.safeTopPct`, `props.safeBottomPct`, `props.safeLeftPct`, `props.safeRightPct`.
5. If `props.svgMarkup` is non-empty, render it cleanly via `dangerouslySetInnerHTML={{__html: props.svgMarkup}}` inside an animated wrapper container.
6. Respect `props.transparent`: when true, root `AbsoluteFill` MUST use `backgroundColor: 'transparent'` with zero opaque backdrop.
7. Output ONLY valid TypeScript JSX code inside a single ```tsx ... ``` block.
"""


def auto_pick_vector_engine(prompt: str, svg_path: Optional[str] = None) -> str:
    """Heuristic auto-selector choosing between Manim and Remotion."""
    low = (prompt or "").lower()
    manim_keywords = (
        "diagram",
        "graph",
        "chart",
        "morph",
        "equation",
        "formula",
        "geometry",
        "explainer",
        "vector path",
        "axis",
        "timeline",
        "flowchart",
        "scientific",
        "math",
    )
    remotion_keywords = (
        "kinetic",
        "typography",
        "reel",
        "short",
        "lower third",
        "title",
        "promo",
        "social",
        "badge",
        "card",
        "countdown",
        "ui",
        "logo reveal",
        "intro",
        "outro",
        "bounce",
        "spring",
    )
    manim_score = sum(1 for k in manim_keywords if k in low)
    remotion_score = sum(1 for k in remotion_keywords if k in low)
    if re.search(r"[\u0B80-\u0BFF]", prompt or ""):
        remotion_score += 1  # Chromium Indic shaping shines for kinetic Tamil typography
    if manim_score > remotion_score:
        return "manim"
    return "remotion"


def _validate_tsx(code: str) -> Optional[str]:
    if "export const GeneratedComp" not in code and "export function GeneratedComp" not in code:
        return "Missing required named export `GeneratedComp`."
    if "from 'remotion'" not in code and 'from "remotion"' not in code:
        return "Missing import from `'remotion'`."
    # Catch accidental imports of uninstalled packages
    imports = re.findall(r"""from\s+['"]([^'"]+)['"]""", code)
    allowed = {"react", "remotion"}
    bad = [imp for imp in imports if imp not in allowed and not imp.startswith("./")]
    if bad:
        return f"Disallowed/uninstalled imports found: {bad}. Only import from 'react' and 'remotion'."
    return None


def _build_initial_prompt(
    prompt: str,
    duration_s: float,
    aspect_ratio: str,
    width: int,
    height: int,
    has_svg: bool,
    transparent: bool,
) -> str:
    svg_note = (
        "An SVG string is supplied in `props.svgMarkup`. Display and animate it prominently "
        "(scale spring, glow, gentle float, or rotate) without altering its XML."
        if has_svg
        else "No external SVG uploaded; draw crisp inline `<svg>` vector art and kinetic typography."
    )
    bg_note = (
        "`props.transparent` is true — keep background completely transparent for video compositing."
        if transparent
        else "Use a sleek dark modern creator gradient background with high contrast."
    )
    return (
        f"Build a {duration_s:.1f}-second Remotion motion graphics component (`GeneratedComp`).\n"
        f"Canvas: {aspect_ratio} ({width}x{height}).\n"
        f"User prompt: {prompt}\n"
        f"{svg_note}\n"
        f"{bg_note}\n"
        "Include smooth entrance spring animations, staggered reveals, subtle continuous ambient motion, and clean exit fade."
    )


def run_remotion_animation(
    prompt: str,
    duration_s: float = 6.0,
    aspect_ratio: str = "9:16",
    svg_path: Optional[str] = None,
    transparent: bool = False,
    fps: int = 30,
    log_callback: Optional[LogFn] = None,
) -> Dict:
    """Generate and render a Remotion motion graphic using shared Chromium + 3-retry self-healer."""
    log = log_callback or (lambda msg: None)
    if not prompt.strip():
        raise ValueError("Please provide an animation prompt.")

    if not (REMOTION_DIR / "node_modules").is_dir():
        raise RuntimeError(
            "Remotion `node_modules` is not installed yet. Run Cell 1 of `colab_launcher.ipynb` "
            "or `bash setup_cloud.sh` first."
        )

    width, height = resolve_dimensions(aspect_ratio)
    insets = safe_insets_for_aspect(aspect_ratio)
    duration_frames = max(30, int(round(duration_s * fps)))
    job_dir = make_job_dir("remotion")
    paths = get_paths()

    comp_path = REMOTION_DIR / "src" / "GeneratedComp.tsx"
    backup_comp = comp_path.read_text(encoding="utf-8") if comp_path.is_file() else ""

    svg_markup = ""
    if svg_path and Path(svg_path).is_file():
        svg_markup = Path(svg_path).read_text(encoding="utf-8", errors="ignore")

    props = {
        "title": prompt[:70],
        "subtitle": "",
        "transparent": bool(transparent),
        "svgMarkup": svg_markup,
        "width": width,
        "height": height,
        "fps": int(fps),
        "durationInFrames": duration_frames,
        "safeTopPct": insets["top"],
        "safeBottomPct": insets["bottom"],
        "safeLeftPct": insets["left"],
        "safeRightPct": insets["right"],
    }
    props_file = job_dir / "input_props.json"
    props_file.write_text(json.dumps(props, ensure_ascii=False), encoding="utf-8")

    out_ext = ".webm" if transparent else ".mp4"
    expected_out = job_dir / f"remotion_render{out_ext}"
    shared_chromium = resolve_chromium_executable()

    try:
        llm = LLMRouter()
        user_req = _build_initial_prompt(
            prompt, duration_s, aspect_ratio, width, height, bool(svg_markup), transparent
        )
        log("[remotion] Generating React/SVG GeneratedComp.tsx via free-tier LLM router ...")
        initial_code = llm.generate_code(
            prompt=user_req,
            system_prompt=REMOTION_SYSTEM_PROMPT,
            lang="tsx",
            temperature=0.25,
            log_callback=log,
        )

        def build_cmd(_code_path: Path, out_path: Path):
            npx_bin = shutil.which("npx") or "npx"
            cmd = [
                npx_bin,
                "remotion",
                "render",
                "src/index.ts",
                "GeneratedComp",
                str(out_path),
                f"--props={props_file}",
                "--concurrency=2",
                "--log=warn",
            ]
            if shared_chromium:
                cmd.append(f"--browser-executable={shared_chromium}")
            if transparent:
                cmd.extend(["--image-format=png", "--pixel-format=yuva420p", "--codec=vp9"])
            else:
                cmd.extend(["--codec=h264", "--pixel-format=yuv420p"])
            return cmd

        healer = SelfHealingExecutor(
            engine_name="remotion",
            language="tsx",
            system_prompt=REMOTION_SYSTEM_PROMPT,
            llm_router=llm,
            max_retries=3,
        )

        result = healer.execute(
            user_prompt=user_req,
            initial_code=initial_code,
            code_path=comp_path,
            output_path=expected_out,
            build_command=build_cmd,
            cwd=REMOTION_DIR,
            timeout=600,
            validate_code=_validate_tsx,
            log_callback=log,
            extra_fix_rules="- Import ONLY from 'react' and 'remotion'. Ensure JSX tags close cleanly.",
        )

        if not result.success or result.output_path is None:
            raise RuntimeError(
                "Remotion render failed after 3 auto-debug retries.\n"
                + "\n---\n".join(result.error_history[-2:])
            )

        final_out = paths.outputs_dir / f"remotion_{job_dir.name}{out_ext}"
        shutil.copy2(result.output_path, final_out)
        drive_path = backup_to_drive(final_out, category="vector_remotion")
        if drive_path:
            log(f"[drive] Backed up Remotion render to {drive_path}")

        return {
            "engine": "remotion",
            "output_path": str(final_out),
            "drive_path": drive_path,
            "attempts": result.attempts,
            "code": result.final_code,
        }
    finally:
        # Always restore clean default component so repository remains spotless
        if backup_comp:
            try:
                comp_path.write_text(backup_comp, encoding="utf-8")
            except Exception:
                pass
        cleanup_runtime(temp_paths=[job_dir])
