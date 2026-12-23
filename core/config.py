"""Environment paths, Google Drive caching, and shared tool resolution.

Supports Google Colab (Free T4), Kaggle Notebooks, and local Linux runs
with zero hardcoded paths to a developer's home directory.
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = PROJECT_ROOT / "templates"
WORKERS_DIR = PROJECT_ROOT / "modules" / "workers"
REMOTION_DIR = PROJECT_ROOT / "remotion_studio"


def detect_runtime() -> str:
    """Detect current execution environment: colab, kaggle, or local."""
    if os.environ.get("COLAB_RELEASE_TAG") or os.path.isdir("/content"):
        if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
            return "kaggle"
        return "colab"
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.path.isdir("/kaggle/working"):
        return "kaggle"
    return "local"


def is_drive_mounted() -> bool:
    """Return True if Google Drive is mounted at /content/drive/MyDrive."""
    return os.path.isdir("/content/drive/MyDrive")


@dataclass(frozen=True)
class StudioPaths:
    runtime: str
    root: Path
    outputs_dir: Path
    temp_dir: Path
    cache_dir: Path
    drive_outputs_dir: Optional[Path]
    blender_cache_dir: Path
    remotion_cache_dir: Path
    chromium_cache_dir: Path
    jobs_dir: Path


def get_paths() -> StudioPaths:
    """Resolve and ensure studio workspace, cache, and output directories."""
    runtime = detect_runtime()

    if runtime == "colab":
        base_work = Path(os.environ.get("CCS_WORK_DIR", "/content/ccs_work"))
        drive_root = Path("/content/drive/MyDrive/CloudCreativeStudio")
        if is_drive_mounted():
            cache_dir = drive_root / "cache"
            drive_outputs_dir: Optional[Path] = drive_root / "outputs"
        else:
            cache_dir = base_work / "cache"
            drive_outputs_dir = None
    elif runtime == "kaggle":
        base_work = Path(os.environ.get("CCS_WORK_DIR", "/kaggle/working/ccs_work"))
        cache_dir = Path("/kaggle/working/CloudCreativeStudio/cache")
        drive_outputs_dir = None
    else:
        base_work = Path(os.environ.get("CCS_WORK_DIR", str(PROJECT_ROOT / "work")))
        cache_dir = base_work / "cache"
        drive_outputs_dir = None

    outputs_dir = base_work / "outputs"
    temp_dir = base_work / "tmp"
    jobs_dir = base_work / "jobs"
    blender_cache_dir = cache_dir / "blender"
    remotion_cache_dir = cache_dir / "remotion"
    chromium_cache_dir = cache_dir / "chromium"

    for directory in (
        outputs_dir,
        temp_dir,
        jobs_dir,
        cache_dir,
        blender_cache_dir,
        remotion_cache_dir,
        chromium_cache_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    if drive_outputs_dir is not None:
        drive_outputs_dir.mkdir(parents=True, exist_ok=True)

    return StudioPaths(
        runtime=runtime,
        root=PROJECT_ROOT,
        outputs_dir=outputs_dir,
        temp_dir=temp_dir,
        cache_dir=cache_dir,
        drive_outputs_dir=drive_outputs_dir,
        blender_cache_dir=blender_cache_dir,
        remotion_cache_dir=remotion_cache_dir,
        chromium_cache_dir=chromium_cache_dir,
        jobs_dir=jobs_dir,
    )


def make_job_dir(prefix: str) -> Path:
    """Create a uniquely timestamped working directory for a single job."""
    paths = get_paths()
    stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
    job_dir = paths.jobs_dir / f"{prefix}_{stamp}"
    job_dir.mkdir(parents=True, exist_ok=True)
    return job_dir


def backup_to_drive(file_path: str | Path, category: str = "general") -> Optional[str]:
    """Copy a finished output artifact into Google Drive if mounted."""
    src = Path(file_path)
    if not src.is_file():
        return None
    paths = get_paths()
    if paths.drive_outputs_dir is None:
        return None
    dest_dir = paths.drive_outputs_dir / category
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    shutil.copy2(src, dest)
    return str(dest)


def get_secret(name: str, default: str = "") -> str:
    """Read an API key or config secret from env vars or Colab Secrets."""
    val = os.environ.get(name, "").strip()
    if val:
        return val
    # Try Google Colab Secrets only when running inside Colab
    if detect_runtime() == "colab":
        try:
            from google.colab import userdata  # type: ignore

            secret = userdata.get(name)
            if secret:
                os.environ[name] = str(secret).strip()
                return os.environ[name]
        except Exception:
            pass
    return default


def resolve_chromium_executable() -> Optional[str]:
    """Find the single shared Chromium binary used by Playwright and Remotion.

    Resolution order:
    1. SHARED_CHROMIUM_EXECUTABLE env var (set by setup_cloud.sh)
    2. Cached/installed Playwright Chromium (prefers full chrome, falls back to headless shell)
    3. System chromium / google-chrome binaries on PATH
    """
    env_bin = os.environ.get("SHARED_CHROMIUM_EXECUTABLE", "").strip()
    if env_bin and os.path.isfile(env_bin) and os.access(env_bin, os.X_OK):
        return env_bin

    # Search Playwright browser cache locations
    search_roots = []
    pw_env = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "").strip()
    if pw_env:
        search_roots.append(pw_env)
    paths = get_paths()
    search_roots.extend(
        [
            str(paths.chromium_cache_dir),
            "/root/.cache/ms-playwright",
            os.path.expanduser("~/.cache/ms-playwright"),
            "/opt/ms-playwright",
        ]
    )

    candidate_patterns = [
        "chromium-*/chrome-linux/chrome",
        "chromium-*/chrome-linux64/chrome",
        "chromium_headless_shell-*/chrome-linux/headless_shell",
        "chromium_headless_shell-*/chrome-linux64/chrome-headless-shell",
    ]
    for root in search_roots:
        if not os.path.isdir(root):
            continue
        for pat in candidate_patterns:
            matches = sorted(glob.glob(os.path.join(root, pat)), reverse=True)
            for match in matches:
                if os.path.isfile(match) and os.access(match, os.X_OK):
                    return match

    for binary in ("chromium", "chromium-browser", "google-chrome-stable", "google-chrome"):
        found = shutil.which(binary)
        if found:
            return found
    return None


def resolve_blender_executable() -> Optional[str]:
    """Locate the installed Blender binary (preferring latest cached build)."""
    env_bin = os.environ.get("BLENDER_EXECUTABLE", "").strip()
    if env_bin and os.path.isfile(env_bin) and os.access(env_bin, os.X_OK):
        return env_bin

    for candidate in (
        "/usr/local/bin/blender",
        "/opt/blender/blender",
        "/content/blender/blender",
    ):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate

    found = shutil.which("blender")
    if found:
        return found

    opt_matches = sorted(glob.glob("/opt/blender-*/blender"), reverse=True)
    for match in opt_matches:
        if os.path.isfile(match) and os.access(match, os.X_OK):
            return match
    return None


def ffmpeg_has_encoder(encoder: str) -> bool:
    """Check whether the installed ffmpeg supports a given video encoder (e.g. h264_nvenc)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return encoder in proc.stdout
    except Exception:
        return False


def has_nvidia_gpu() -> bool:
    """Check if an NVIDIA GPU is accessible without importing PyTorch."""
    if not shutil.which("nvidia-smi"):
        return False
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        return proc.returncode == 0 and "GPU" in proc.stdout
    except Exception:
        return False


def build_shared_env(extra: Optional[dict[str, str]] = None) -> dict[str, str]:
    """Build subprocess environment variables propagating shared Chromium & font settings."""
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("NODE_OPTIONS", "--max-old-space-size=3072")

    chromium = resolve_chromium_executable()
    if chromium:
        env["SHARED_CHROMIUM_EXECUTABLE"] = chromium
        env["REMOTION_BROWSER_EXECUTABLE"] = chromium
        env["PUPPETEER_EXECUTABLE_PATH"] = chromium

    if extra:
        env.update(extra)
    return env
