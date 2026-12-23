"""Tab 5 Engine: Social Media Art & Safe-Zone Packager (Playwright Shared Chromium).

Renders Tamil & English typography cleanly via Noto Sans Tamil / Poppins / Montserrat
across multiple platform dimensions and exports a downloadable ZIP + Drive backup.
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

from core.config import WORKERS_DIR, backup_to_drive, get_paths, make_job_dir
from core.memory_utils import LogFn, cleanup_runtime, run_python_worker
from core.platform_specs import SOCIAL_EXPORT_FORMATS


def run_social_packager(
    headline: str,
    subtext: str,
    selected_formats: List[str],
    artwork_path: Optional[str] = None,
    layout_style: str = "Modern Gradient",
    accent_color: str = "#38BDF8",
    badge_text: str = "",
    log_callback: Optional[LogFn] = None,
) -> Dict:
    """Batch-render safe-zone compliant posters via shared Playwright Chromium."""
    log = log_callback or (lambda msg: None)
    if not selected_formats:
        raise ValueError("Select at least one output platform format.")

    targets = []
    for fmt_name in selected_formats:
        spec = SOCIAL_EXPORT_FORMATS.get(fmt_name)
        if spec is None:
            continue
        targets.append(
            {
                "name": spec.name,
                "slug": spec.slug,
                "width": spec.width,
                "height": spec.height,
                "safe_zone": spec.safe_zone_px(),
            }
        )
    if not targets:
        raise ValueError("No valid export formats selected.")

    job_dir = make_job_dir("social_pack")
    paths = get_paths()

    try:
        log(f"[packager] Rendering {len(targets)} poster sizes via shared Chromium (Noto Sans Tamil) ...")
        res = run_python_worker(
            WORKERS_DIR / "playwright_worker.py",
            {
                "mode": "posters",
                "targets": targets,
                "artwork_path": artwork_path if (artwork_path and Path(artwork_path).is_file()) else None,
                "headline": headline,
                "subtext": subtext,
                "layout_style": layout_style,
                "accent_color": accent_color,
                "badge_text": badge_text,
                "output_dir": str(job_dir / "renders"),
            },
            timeout=300,
            log_callback=log,
        )

        rendered_pngs = res.get("posters", [])
        if not rendered_pngs:
            raise RuntimeError("Playwright returned no rendered posters.")

        # Copy PNGs into persistent outputs directory for Gradio Gallery preview
        final_pngs: List[str] = []
        zip_path = paths.outputs_dir / f"social_pack_{job_dir.name}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for png in rendered_pngs:
                p = Path(png)
                dest = paths.outputs_dir / f"{job_dir.name}_{p.name}"
                shutil.copy2(p, dest)
                final_pngs.append(str(dest))
                zf.write(dest, arcname=p.name)

        drive_zip = backup_to_drive(zip_path, category="social_packs")
        if drive_zip:
            log(f"[drive] Backed up ZIP package to {drive_zip}")

        return {
            "posters": final_pngs,
            "zip_path": str(zip_path),
            "drive_zip": drive_zip,
        }
    finally:
        cleanup_runtime(temp_paths=[job_dir])
