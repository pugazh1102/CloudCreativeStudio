"""Tab 3 Engine: Automated 3D Animation Art (Latest Stable Linux Blender 4.x/5.x Headless).

Uses verified Cycles GPU (OptiX/CUDA) + OpenImageDenoise base template and executes
LLM-generated Blender Python (`bpy`) scenes through the 3-retry Self-Healing Executor.
"""

from __future__ import annotations

import ast
import shutil
import zipfile
from pathlib import Path
from typing import Dict, Optional

from core.config import TEMPLATES_DIR, backup_to_drive, get_paths, make_job_dir, resolve_blender_executable
from core.llm_client import LLMRouter
from core.memory_utils import LogFn, cleanup_runtime
from core.platform_specs import resolve_dimensions
from core.self_healer import SelfHealingExecutor

BLENDER_SYSTEM_PROMPT = """You are a Principal Blender 4.x/5.x Technical Artist writing headless `bpy` scripts.

STRICT COMPATIBILITY RULES (Blender 4.x & 5.x):
1. `blender_base.py` is in the same directory — import helpers from it:
   `from blender_base import clear_scene, configure_cycles_gpu, configure_output, make_pbr_material, setup_world_background, add_studio_lighting, add_camera, look_at, import_optional_model, parse_script_args`
2. Always call `args = parse_script_args()`, `clear_scene()`, and
   `scene = configure_cycles_gpu(width=int(args['width']), height=int(args['height']), fps=int(args['fps']), duration_sec=float(args['duration']), samples=int(args['samples']), transparent=args['transparent']=='1')`
   `configure_output(scene, args['output'], transparent=args['transparent']=='1')`
3. NEVER use `mesh.use_auto_smooth` (removed in Blender 4.1) — use `bpy.ops.object.shade_smooth()` or `poly.use_smooth = True`.
4. NEVER use `action.fcurves` (removed in Blender 5.0 slotted actions) — animate via `obj.keyframe_insert(data_path='...', frame=...)`.
5. NEVER use `BLENDER_EEVEE_NEXT` (5.x uses `BLENDER_EEVEE`) and stick to Cycles via `configure_cycles_gpu(...)`.
6. Use `Principled BSDF` sockets by name via `make_pbr_material(...)`.
7. NEVER use `bpy.ops.wm.quit_blender()` before `bpy.ops.render.render(animation=True)` finishes.
8. For `model_path` passed in `args.get('model_path')`, call `import_optional_model(args['model_path'])` cleanly.
9. Finish with `bpy.ops.render.render(animation=True)`.
10. Output ONLY valid Python code inside a single ```python ... ``` block.
"""


def _validate_blender_code(code: str) -> Optional[str]:
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return f"Python SyntaxError on line {exc.lineno}: {exc.msg}"
    if "render.render" not in code:
        return "Script must call `bpy.ops.render.render(animation=True)`."
    if "use_auto_smooth" in code:
        return "`use_auto_smooth` was removed in Blender 4.1; use `shade_smooth()`."
    if ".fcurves" in code:
        return "Direct `action.fcurves` was removed in Blender 5.0; use `obj.keyframe_insert(...)`."
    return None


def run_blender_animation(
    prompt: str,
    style_preset: str = "Isometric",
    duration_s: float = 4.0,
    aspect_ratio: str = "9:16",
    model_upload: Optional[str] = None,
    transparent: bool = False,
    samples: int = 24,
    fps: int = 24,
    log_callback: Optional[LogFn] = None,
) -> Dict:
    """Generate and render a headless Blender 4.x/5.x 3D animation via 3-retry self-healing."""
    log = log_callback or (lambda msg: None)
    if not prompt.strip():
        raise ValueError("Please provide a 3D scene prompt.")

    blender_bin = resolve_blender_executable()
    if not blender_bin:
        raise RuntimeError(
            "Blender executable not found. Run Cell 1 of `colab_launcher.ipynb` or `bash setup_cloud.sh` "
            "to download and Drive-cache the latest stable Linux Blender build."
        )

    width, height = resolve_dimensions(aspect_ratio)
    # Keep T4 free-tier render times brisk by capping longest side at 1280px unless needed
    scale = min(1.0, 1280.0 / max(width, height))
    render_w = max(256, int(round((width * scale) / 2) * 2))
    render_h = max(256, int(round((height * scale) / 2) * 2))

    job_dir = make_job_dir("blender")
    paths = get_paths()
    shutil.copy2(TEMPLATES_DIR / "blender_base.py", job_dir / "blender_base.py")
    script_path = job_dir / "generated_scene.py"
    raw_out = job_dir / ("frames_out.png" if transparent else "blender_render.mp4")

    staged_model = ""
    if model_upload and Path(model_upload).is_file():
        dst_model = job_dir / f"uploaded{Path(model_upload).suffix.lower()}"
        shutil.copy2(model_upload, dst_model)
        staged_model = str(dst_model)

    user_req = (
        f"Create a polished 3D Blender animation scene.\n"
        f"Style Preset: {style_preset}\n"
        f"Prompt: {prompt}\n"
        f"Duration: {duration_s:.1f}s @ {fps} FPS | Render size: {render_w}x{render_h}\n"
        f"Transparent background: {transparent}\n"
        f"Uploaded 3D model path: {staged_model or 'NONE (build rich procedural 3D meshes)'}\n"
        "Include dramatic lighting, smooth camera motion, PBR materials, and keyframed animation."
    )

    try:
        llm = LLMRouter()
        log(f"[blender] Generating bpy scene script ({style_preset}, {render_w}x{render_h}) ...")
        initial_code = llm.generate_code(
            prompt=user_req,
            system_prompt=BLENDER_SYSTEM_PROMPT,
            lang="python",
            temperature=0.25,
            log_callback=log,
        )

        # Wrapper handles transparent PNG sequence validation & ZIP packaging cleanly
        def build_cmd(cpath: Path, out_target: Path):
            return [
                blender_bin,
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(cpath),
                "--",
                f"width={render_w}",
                f"height={render_h}",
                f"fps={fps}",
                f"duration={duration_s}",
                f"samples={samples}",
                f"transparent={'1' if transparent else '0'}",
                f"output={out_target}",
                f"model_path={staged_model}",
            ]

        healer = SelfHealingExecutor(
            engine_name="blender",
            language="python",
            system_prompt=BLENDER_SYSTEM_PROMPT,
            llm_router=llm,
            max_retries=3,
        )

        # For transparent PNG sequences, verify rendered frames exist via a small post-step marker
        if transparent:
            seq_marker = job_dir / "transparent_frames.zip"
            check_target = raw_out
            # Run self-healer targeting the first frame file written by blender_base.configure_output
            first_frame = job_dir / "frames_out_frame_0001.png"
            result = healer.execute(
                user_prompt=user_req,
                initial_code=initial_code,
                code_path=script_path,
                output_path=first_frame,
                build_command=lambda c, _o: build_cmd(c, check_target),
                cwd=job_dir,
                env={"PYTHONPATH": str(job_dir)},
                timeout=900,
                validate_code=_validate_blender_code,
                log_callback=log,
                extra_fix_rules="- Never use mesh.use_auto_smooth or action.fcurves.",
            )
            if not result.success:
                raise RuntimeError(
                    "Blender render failed after 3 auto-debug retries.\n"
                    + "\n---\n".join(result.error_history[-2:])
                )
            frames = sorted(job_dir.glob("frames_out_frame_*.png"))
            with zipfile.ZipFile(seq_marker, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for fr in frames:
                    zf.write(fr, arcname=fr.name)
            final_out = paths.outputs_dir / f"blender_pngseq_{job_dir.name}.zip"
            shutil.copy2(seq_marker, final_out)
            preview_out = str(paths.outputs_dir / f"blender_preview_{job_dir.name}.png")
            if frames:
                shutil.copy2(frames[0], preview_out)
            drive_path = backup_to_drive(final_out, category="blender_3d")
            return {
                "output_path": str(final_out),
                "preview_path": preview_out if frames else None,
                "drive_path": drive_path,
                "attempts": result.attempts,
                "frame_count": len(frames),
                "code": result.final_code,
            }

        result = healer.execute(
            user_prompt=user_req,
            initial_code=initial_code,
            code_path=script_path,
            output_path=raw_out,
            build_command=build_cmd,
            cwd=job_dir,
            env={"PYTHONPATH": str(job_dir)},
            timeout=900,
            validate_code=_validate_blender_code,
            log_callback=log,
            extra_fix_rules="- Never use mesh.use_auto_smooth or action.fcurves. Use media_type='VIDEO' guard from blender_base.",
        )
        if not result.success or result.output_path is None:
            raise RuntimeError(
                "Blender render failed after 3 auto-debug retries.\n"
                + "\n---\n".join(result.error_history[-2:])
            )

        final_out = paths.outputs_dir / f"blender_{job_dir.name}.mp4"
        shutil.copy2(result.output_path, final_out)
        drive_path = backup_to_drive(final_out, category="blender_3d")
        if drive_path:
            log(f"[drive] Backed up Blender render to {drive_path}")

        return {
            "output_path": str(final_out),
            "preview_path": str(final_out),
            "drive_path": drive_path,
            "attempts": result.attempts,
            "code": result.final_code,
        }
    finally:
        cleanup_runtime(temp_paths=[job_dir])
