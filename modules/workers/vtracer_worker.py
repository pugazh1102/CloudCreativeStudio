"""Isolated raster-to-multi-color SVG vectorization worker using visioncortex/vtracer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    input_path = str(Path(cfg["input_path"]).resolve())
    output_path = str(Path(cfg["output_path"]).resolve())
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    colormode = cfg.get("colormode", "color")
    filter_speckle = int(cfg.get("filter_speckle", 6))
    color_precision = int(cfg.get("color_precision", 6))
    corner_threshold = int(cfg.get("corner_threshold", 60))

    import vtracer

    print(f"[vtracer] Vectorizing {Path(input_path).name} (mode={colormode}) -> {Path(output_path).name}")
    vtracer.convert_image_to_svg_py(
        input_path,
        output_path,
        colormode=colormode,
        hierarchical="stacked",
        mode="spline",
        filter_speckle=filter_speckle,
        color_precision=color_precision,
        layer_difference=16,
        corner_threshold=corner_threshold,
        length_threshold=4.0,
        max_iterations=10,
        splice_threshold=45,
        path_precision=3,
    )

    out_file = Path(output_path)
    if not out_file.is_file() or out_file.stat().st_size < 100:
        raise RuntimeError("vtracer produced an empty SVG output.")

    Path(args.result).write_text(
        json.dumps({"svg_path": str(out_file), "size_bytes": out_file.stat().st_size}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
