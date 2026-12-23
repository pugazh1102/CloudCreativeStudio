"""Optional isolated low-VRAM Diffusers local fallback worker (Colab T4 safe).

Runs in its own OS process with FP16, attention slicing, and strict cleanup.
Only invoked if cloud image APIs are unavailable and the user enables local fallback.
"""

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
    prompt = cfg["prompt"]
    width = int(cfg.get("width", 768))
    height = int(cfg.get("height", 768))
    output_path = Path(cfg["output_path"])
    model_id = cfg.get("model_id", "stabilityai/sd-turbo")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    import torch
    from diffusers import AutoPipelineForText2Image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"[diffusers] Loading {model_id} on {device} ({dtype})")
    pipe = AutoPipelineForText2Image.from_pretrained(model_id, torch_dtype=dtype, variant="fp16" if device == "cuda" else None)
    pipe = pipe.to(device)
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()

    # Ensure dimensions are multiples of 8
    w = max(256, (width // 8) * 8)
    h = max(256, (height // 8) * 8)
    steps = 4 if "turbo" in model_id.lower() else 20
    guidance = 0.0 if "turbo" in model_id.lower() else 7.0

    image = pipe(prompt=prompt, width=w, height=h, num_inference_steps=steps, guidance_scale=guidance).images[0]
    image.save(str(output_path))

    del pipe, image
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    Path(args.result).write_text(json.dumps({"output_path": str(output_path)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
