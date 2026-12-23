"""Isolated background removal worker using danielgatis/rembg."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    input_path = Path(cfg["input_path"])
    output_path = Path(cfg["output_path"])
    model_name = cfg.get("model_name", "u2net")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    from rembg import new_session, remove

    print(f"[rembg] Removing background with model={model_name} ...")
    session = new_session(model_name)
    raw = input_path.read_bytes()
    result_bytes = remove(raw, session=session)
    output_path.write_bytes(result_bytes)
    del session
    gc.collect()

    Path(args.result).write_text(json.dumps({"output_path": str(output_path)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
