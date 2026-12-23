"""Strict memory/VRAM isolation helpers and subprocess worker runner.

Design guarantee: the main Gradio process NEVER imports torch, whisperx,
mediapipe, bpy, manim, or diffusers. Every heavy engine runs in its own
short-lived OS process so the Linux kernel immediately reclaims 100% of
CPU RAM and GPU VRAM upon job exit.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from core.config import build_shared_env

LogFn = Callable[[str], None]


@dataclass
class SubprocessResult:
    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    def error_tail(self, max_chars: int = 4000) -> str:
        combined = "\n".join(part for part in (self.stderr.strip(), self.stdout.strip()) if part)
        if len(combined) <= max_chars:
            return combined
        return "... [truncated] ...\n" + combined[-max_chars:]


def get_memory_snapshot() -> Dict[str, str]:
    """Read lightweight RAM/VRAM telemetry without importing PyTorch."""
    info = {"ram": "n/a", "vram": "CPU only"}

    # Parse /proc/meminfo on Linux
    try:
        meminfo = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split(":")
                if len(parts) == 2:
                    key = parts[0].strip()
                    val = parts[1].strip().split()[0]
                    meminfo[key] = int(val)
        total_kb = meminfo.get("MemTotal", 0)
        avail_kb = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
        if total_kb > 0:
            used_gb = (total_kb - avail_kb) / (1024 * 1024)
            total_gb = total_kb / (1024 * 1024)
            pct = ((total_kb - avail_kb) / total_kb) * 100
            info["ram"] = f"{used_gb:.1f}/{total_gb:.1f} GB ({pct:.0f}%)"
    except Exception:
        pass

    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=6,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                row = proc.stdout.strip().splitlines()[0]
                name, used_mb, total_mb = [x.strip() for x in row.split(",")[:3]]
                info["vram"] = f"{name}: {float(used_mb)/1024:.1f}/{float(total_mb)/1024:.1f} GB"
        except Exception:
            pass
    return info


def cleanup_runtime(temp_paths: Optional[Iterable[str | Path]] = None) -> None:
    """Force Python GC, clear CUDA cache if torch is already loaded, and delete temp paths."""
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
                torch_mod.cuda.ipc_collect()
        except Exception:
            pass

    if temp_paths:
        for raw_path in temp_paths:
            try:
                p = Path(raw_path)
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                elif p.exists():
                    p.unlink(missing_ok=True)
            except Exception:
                pass


def prune_old_jobs(jobs_dir: Path, max_age_hours: float = 6.0) -> int:
    """Remove old job scratch directories to protect Colab disk space."""
    if not jobs_dir.is_dir():
        return 0
    cutoff = time.time() - max_age_hours * 3600
    removed = 0
    for child in jobs_dir.iterdir():
        try:
            if child.stat().st_mtime < cutoff:
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
                removed += 1
        except Exception:
            continue
    return removed


def run_isolated_subprocess(
    cmd: Sequence[str],
    cwd: Optional[str | Path] = None,
    env: Optional[Dict[str, str]] = None,
    timeout: int = 900,
    log_callback: Optional[LogFn] = None,
) -> SubprocessResult:
    """Run an external engine command inside its own process group with live streaming logs."""
    full_env = build_shared_env(env)
    start = time.monotonic()
    stdout_chunks: List[str] = []
    stderr_chunks: List[str] = []
    timed_out = False

    def emit(prefix: str, line: str) -> None:
        if log_callback:
            clean = line.rstrip("\n")
            if clean:
                log_callback(f"{prefix}{clean}")

    proc = subprocess.Popen(
        list(cmd),
        cwd=str(cwd) if cwd else None,
        env=full_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        start_new_session=True,
        errors="replace",
    )

    def _reader(stream, store: List[str], prefix: str) -> None:
        if stream is None:
            return
        for line in iter(stream.readline, ""):
            store.append(line)
            emit(prefix, line)
        stream.close()

    t_out = threading.Thread(target=_reader, args=(proc.stdout, stdout_chunks, ""), daemon=True)
    t_err = threading.Thread(target=_reader, args=(proc.stderr, stderr_chunks, "[err] "), daemon=True)
    t_out.start()
    t_err.start()

    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        emit("[timeout] ", f"Process exceeded {timeout}s; terminating process group.")
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=5)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
    finally:
        t_out.join(timeout=5)
        t_err.join(timeout=5)

    duration = time.monotonic() - start
    return SubprocessResult(
        returncode=proc.returncode if proc.returncode is not None else -1,
        stdout="".join(stdout_chunks),
        stderr="".join(stderr_chunks),
        duration_s=duration,
        timed_out=timed_out,
    )


def run_python_worker(
    worker_path: Path,
    payload: Dict,
    timeout: int = 900,
    log_callback: Optional[LogFn] = None,
    extra_env: Optional[Dict[str, str]] = None,
) -> Dict:
    """Execute a Python worker script with JSON IPC inside a clean subprocess.

    Raises RuntimeError if the worker exits non-zero or fails to write result JSON.
    """
    if not worker_path.is_file():
        raise FileNotFoundError(f"Worker script not found: {worker_path}")

    with tempfile.TemporaryDirectory(prefix="ccs_ipc_") as ipc_dir:
        cfg_file = Path(ipc_dir) / "input.json"
        res_file = Path(ipc_dir) / "output.json"
        cfg_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        env = {"PYTHONPATH": str(worker_path.resolve().parents[2])}
        if extra_env:
            env.update(extra_env)

        cmd = [
            sys.executable,
            str(worker_path),
            "--config",
            str(cfg_file),
            "--result",
            str(res_file),
        ]
        if log_callback:
            log_callback(f"[worker] Starting {worker_path.name}")
        result = run_isolated_subprocess(
            cmd,
            cwd=str(worker_path.resolve().parents[2]),
            env=env,
            timeout=timeout,
            log_callback=log_callback,
        )
        if not result.ok:
            raise RuntimeError(
                f"Worker {worker_path.name} failed (exit={result.returncode}, "
                f"timeout={result.timed_out}):\n{result.error_tail()}"
            )
        if not res_file.is_file():
            raise RuntimeError(
                f"Worker {worker_path.name} finished without writing result JSON.\n{result.error_tail()}"
            )
        return json.loads(res_file.read_text(encoding="utf-8"))
