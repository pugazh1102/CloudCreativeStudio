"""Isolated word-level forced-alignment transcription worker.

Backends:
  1. m-bain/whisperX (local GPU T4 float16 / CPU int8 fallback) with word alignment
  2. Groq Whisper API (`whisper-large-v3-turbo`) with word-level timestamps (zero VRAM!)
"""

from __future__ import annotations

import argparse
import gc
import json
import mimetypes
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional


def _extract_wav_16k(media_path: str, wav_path: Path) -> bool:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        media_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        str(wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.returncode == 0 and wav_path.is_file() and wav_path.stat().st_size > 1024


def _transcribe_groq_whisper(wav_path: Path, api_key: str, language: Optional[str]) -> Dict:
    """Multipart upload to Groq Whisper API with word-level timestamps."""
    boundary = "----CCSWhisperBoundary7MA4YWxkTrZu0gW"
    parts: List[bytes] = []

    def add_field(name: str, value: str) -> None:
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            ).encode("utf-8")
        )

    add_field("model", "whisper-large-v3-turbo")
    add_field("response_format", "verbose_json")
    add_field("timestamp_granularities[]", "word")
    if language and language != "auto":
        add_field("language", language)

    mime = mimetypes.guess_type(str(wav_path))[0] or "audio/wav"
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{wav_path.name}"\r\n'
            f"Content-Type: {mime}\r\n\r\n"
        ).encode("utf-8")
    )
    parts.append(wav_path.read_bytes())
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))

    body = b"".join(parts)
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/audio/transcriptions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "CloudCreativeStudio/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    words = []
    for w in data.get("words", []) or []:
        txt = str(w.get("word", "")).strip()
        if not txt:
            continue
        words.append(
            {
                "word": txt,
                "start": round(float(w.get("start", 0.0)), 3),
                "end": round(float(w.get("end", w.get("start", 0.0) + 0.25)), 3),
            }
        )
    return {
        "backend": "groq_whisper",
        "language": data.get("language", language or "auto"),
        "text": data.get("text", ""),
        "words": words,
    }


def _transcribe_whisperx(
    wav_path: Path, model_size: str = "small", language: Optional[str] = None
) -> Dict:
    import torch
    import whisperx

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    batch_size = 8 if device == "cuda" else 4
    lang_arg = None if (not language or language == "auto") else language

    print(f"[whisperx] Loading {model_size} on {device} ({compute_type})")
    model = whisperx.load_model(model_size, device, compute_type=compute_type, language=lang_arg)
    audio = whisperx.load_audio(str(wav_path))
    result = model.transcribe(audio, batch_size=batch_size, language=lang_arg)
    detected_lang = result.get("language") or lang_arg or "en"

    # Free transcription model VRAM before loading alignment model (Colab 15GB T4 safety!)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    words: List[Dict] = []
    try:
        model_a, metadata = whisperx.load_align_model(language_code=detected_lang, device=device)
        aligned = whisperx.align(
            result["segments"], model_a, metadata, audio, device, return_char_alignments=False
        )
        for seg in aligned.get("segments", []):
            for w in seg.get("words", []):
                txt = str(w.get("word", "")).strip()
                if not txt:
                    continue
                start = w.get("start", seg.get("start", 0.0))
                end = w.get("end", start + 0.22)
                words.append(
                    {
                        "word": txt,
                        "start": round(float(start), 3),
                        "end": round(float(max(end, start + 0.08)), 3),
                    }
                )
        del model_a
    except Exception as exc:
        print(f"[whisperx] Alignment fallback to segment interpolation ({exc})")
        for seg in result.get("segments", []):
            tokens = str(seg.get("text", "")).strip().split()
            if not tokens:
                continue
            s0, s1 = float(seg.get("start", 0.0)), float(seg.get("end", 1.0))
            step = max(0.08, (s1 - s0) / len(tokens))
            for i, tok in enumerate(tokens):
                words.append(
                    {
                        "word": tok,
                        "start": round(s0 + i * step, 3),
                        "end": round(s0 + (i + 1) * step, 3),
                    }
                )
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    full_text = " ".join(w["word"] for w in words)
    return {
        "backend": "whisperx",
        "language": detected_lang,
        "text": full_text,
        "words": words,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    media_path = cfg["media_path"]
    backend = cfg.get("backend", "auto")
    language = cfg.get("language", "auto")
    model_size = cfg.get("model_size", "small")
    work_dir = Path(cfg["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)
    wav_path = work_dir / "whisper_input_16k.wav"

    if not _extract_wav_16k(media_path, wav_path):
        print("[whisperx] No audio detected; skipping captions.")
        Path(args.result).write_text(
            json.dumps({"backend": "none", "language": "none", "text": "", "words": []}),
            encoding="utf-8",
        )
        return

    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    out: Optional[Dict] = None
    try:
        if backend == "groq" or (backend == "auto" and groq_key):
            if not groq_key:
                raise RuntimeError("GROQ_API_KEY missing for Groq Whisper API.")
            try:
                out = _transcribe_groq_whisper(wav_path, groq_key, language)
            except urllib.error.HTTPError as exc:
                print(f"[whisperx] Groq Whisper HTTP {exc.code}; falling back to local WhisperX")
            except Exception as exc:
                print(f"[whisperx] Groq Whisper error ({exc}); falling back to local WhisperX")

        if out is None:
            out = _transcribe_whisperx(wav_path, model_size=model_size, language=language)
    finally:
        wav_path.unlink(missing_ok=True)
        gc.collect()

    Path(args.result).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
