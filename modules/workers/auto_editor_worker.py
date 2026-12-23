"""Isolated worker wrapping WyattBlue/auto-editor for smart silence removal."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def run_auto_editor(input_path: str, output_path: str, margin: str = "0.2sec", threshold: float = 0.04) -> str:
    src = Path(input_path)
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    auto_ed = shutil.which("auto-editor")
    if not auto_ed:
        print("[auto-editor] Binary not found; copying original clip unchanged.")
        shutil.copy2(src, dst)
        return str(dst)

    # Probe if clip actually has an audio track first
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(src),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if not probe.stdout.strip():
        print(f"[auto-editor] No audio stream in {src.name}; skipping silence trim.")
        shutil.copy2(src, dst)
        return str(dst)

    # auto-editor 22.x -> 31.x compatible invocation with fallback
    candidate_cmds = [
        [
            auto_ed,
            str(src),
            "--edit",
            f"audio:threshold={threshold}",
            "--margin",
            margin,
            "--no-open",
            "-o",
            str(dst),
        ],
        [
            auto_ed,
            str(src),
            "--margin",
            margin,
            "--no-open",
            "-o",
            str(dst),
        ],
    ]

    last_err = ""
    for cmd in candidate_cmds:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and dst.is_file() and dst.stat().st_size > 1024:
            print(f"[auto-editor] Trimmed silence: {src.name} -> {dst.name}")
            return str(dst)
        last_err = (proc.stderr or proc.stdout)[-800:]

    print(f"[auto-editor] Fallback to original clip after warning: {last_err}")
    shutil.copy2(src, dst)
    return str(dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    clips = cfg.get("clips", [])
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    margin = cfg.get("margin", "0.2sec")
    threshold = float(cfg.get("threshold", 0.04))

    cleaned = []
    for idx, clip in enumerate(clips):
        ext = Path(clip).suffix or ".mp4"
        out_file = out_dir / f"clean_{idx:03d}{ext}"
        cleaned.append(run_auto_editor(clip, str(out_file), margin=margin, threshold=threshold))

    Path(args.result).write_text(json.dumps({"clips": cleaned}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
