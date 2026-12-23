"""Shared Headless Chromium worker (Playwright) for Tamil/English typography.

Modes:
  1. `captions`: Converts word-level timestamps into transparent RGBA PNG caption
     cards + an FFmpeg concat demuxer file strictly inside platform Safe Zones.
     Guarantees pixel-perfect Indic/Tamil shaping (Noto Sans Tamil, HarfBuzz)
     with ZERO FFmpeg drawtext or Pillow ImageDraw usage.
  2. `posters`: Renders multi-platform social media art, covers, and thumbnails
     using crisp CSS layouts, gradients, SVG/PNG artwork, and Tamil/English fonts.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional


def _file_to_data_uri(path: Optional[str]) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.is_file():
        return ""
    ext = p.suffix.lower()
    mime_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".svg": "image/svg+xml",
    }
    mime = mime_map.get(ext, "application/octet-stream")
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _launch_shared_browser(pw):
    exec_path = os.environ.get("SHARED_CHROMIUM_EXECUTABLE", "").strip()
    kwargs = {
        "headless": True,
        "args": [
            "--no-sandbox",
            "--disable-setuid-sandbox",
            "--disable-dev-shm-usage",
            "--font-render-hinting=none",
        ],
    }
    if exec_path and os.path.isfile(exec_path):
        kwargs["executable_path"] = exec_path
    return pw.chromium.launch(**kwargs)


def _group_words_into_chunks(words: List[Dict], max_words: int = 4, max_gap_s: float = 0.7) -> List[List[Dict]]:
    chunks: List[List[Dict]] = []
    current: List[Dict] = []
    for w in words:
        if current:
            gap = float(w["start"]) - float(current[-1]["end"])
            if len(current) >= max_words or gap > max_gap_s:
                chunks.append(current)
                current = []
        current.append(w)
    if current:
        chunks.append(current)
    return chunks


def _build_caption_html(
    width: int,
    height: int,
    safe_bottom_px: int,
    safe_left_px: int,
    safe_right_px: int,
    chunk: List[Dict],
    active_index: int,
    style: Dict,
) -> str:
    accent = html.escape(str(style.get("accent_color", "#FACC15")))
    text_color = html.escape(str(style.get("text_color", "#FFFFFF")))
    font_size = int(style.get("font_size", max(38, int(min(width, height) * 0.056))))
    bg_pill = bool(style.get("pill_bg", True))

    spans = []
    for idx, w in enumerate(chunk):
        word_txt = html.escape(str(w["word"]))
        if idx == active_index:
            spans.append(f'<span class="word active">{word_txt}</span>')
        else:
            spans.append(f'<span class="word">{word_txt}</span>')

    container_bg = "rgba(9, 13, 24, 0.72)" if bg_pill else "transparent"
    return f"""<!doctype html>
<html lang="ta">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: {width}px;
    height: {height}px;
    background: transparent !important;
    overflow: hidden;
    font-family: 'Noto Sans Tamil', 'Poppins', 'Montserrat', sans-serif;
  }}
  .safe-anchor {{
    position: absolute;
    left: {safe_left_px}px;
    right: {safe_right_px}px;
    bottom: {safe_bottom_px}px;
    display: flex;
    justify-content: center;
    align-items: flex-end;
  }}
  .caption-box {{
    background: {container_bg};
    backdrop-filter: blur(8px);
    padding: 18px 30px;
    border-radius: 22px;
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 10px 14px;
    max-width: 100%;
    text-align: center;
    border: 2px solid rgba(255,255,255,0.12);
    box-shadow: 0 12px 32px rgba(0,0,0,0.45);
  }}
  .word {{
    font-size: {font_size}px;
    font-weight: 800;
    line-height: 1.25;
    color: {text_color};
    text-shadow: 0 3px 12px rgba(0,0,0,0.85);
    padding: 2px 8px;
    border-radius: 12px;
  }}
  .word.active {{
    color: #090D18;
    background: {accent};
    text-shadow: none;
    transform: scale(1.06);
  }}
</style>
</head>
<body>
  <div class="safe-anchor">
    <div class="caption-box">{''.join(spans)}</div>
  </div>
</body>
</html>"""


def render_captions(cfg: Dict) -> Dict:
    from playwright.sync_api import sync_playwright

    words = cfg.get("words", [])
    width = int(cfg["width"])
    height = int(cfg["height"])
    total_duration = float(cfg.get("duration_s", 10.0))
    safe = cfg["safe_zone"]
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    style = cfg.get("caption_style", {})

    if not words:
        return {"concat_file": None, "frame_count": 0}

    # Build timeline segments including transparent gaps
    chunks = _group_words_into_chunks(words, max_words=4 if width < height else 6)
    events: List[Dict] = []
    cursor = 0.0

    with sync_playwright() as pw:
        browser = _launch_shared_browser(pw)
        page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)

        # Render one reusable fully transparent blank PNG for silence intervals
        blank_png = out_dir / "cap_blank.png"
        page.set_content(
            f"<html><body style='margin:0;width:{width}px;height:{height}px;background:transparent;'></body></html>"
        )
        page.screenshot(path=str(blank_png), omit_background=True)

        img_idx = 0
        for chunk in chunks:
            for active_i, w in enumerate(chunk):
                start = max(cursor, float(w["start"]))
                end = max(start + 0.08, float(w["end"]))
                if start - cursor > 0.04:
                    events.append({"path": str(blank_png), "duration": start - cursor})
                html_doc = _build_caption_html(
                    width=width,
                    height=height,
                    safe_bottom_px=int(safe["bottom"]) + 28,
                    safe_left_px=int(safe["left"]),
                    safe_right_px=int(safe["right"]),
                    chunk=chunk,
                    active_index=active_i,
                    style=style,
                )
                page.set_content(html_doc, wait_until="load")
                page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
                png_path = out_dir / f"cap_{img_idx:04d}.png"
                page.screenshot(path=str(png_path), omit_background=True)
                events.append({"path": str(png_path), "duration": end - start})
                cursor = end
                img_idx += 1

        if cursor < total_duration:
            events.append({"path": str(blank_png), "duration": total_duration - cursor})

        browser.close()

    # Build FFmpeg concat demuxer script
    concat_file = out_dir / "captions_track.txt"
    lines: List[str] = []
    for ev in events:
        escaped = str(Path(ev["path"]).resolve()).replace("'", "'\\''")
        dur = max(0.04, float(ev["duration"]))
        lines.append(f"file '{escaped}'")
        lines.append(f"duration {dur:.4f}")
    if events:
        last_escaped = str(Path(events[-1]["path"]).resolve()).replace("'", "'\\''")
        lines.append(f"file '{last_escaped}'")
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {"concat_file": str(concat_file), "frame_count": img_idx}


def _build_poster_html(
    width: int,
    height: int,
    headline: str,
    subtext: str,
    layout_style: str,
    accent: str,
    badge_text: str,
    media_uri: str,
    safe: Dict,
    is_svg: bool = False,
) -> str:
    h_esc = html.escape(headline or "")
    s_esc = html.escape(subtext or "")
    b_esc = html.escape(badge_text or "")
    accent_esc = html.escape(accent or "#38BDF8")

    is_wide = width > height
    base = min(width, height)
    headline_px = int(base * (0.095 if is_wide else 0.088))
    sub_px = int(base * (0.040 if is_wide else 0.036))

    themes = {
        "Modern Gradient": {
            "bg": f"radial-gradient(circle at 18% 20%, {accent_esc}44 0%, transparent 48%), linear-gradient(145deg, #090D18 0%, #111936 55%, #0B1020 100%)",
            "card": "rgba(15, 23, 42, 0.72)",
            "border": "rgba(255,255,255,0.16)",
        },
        "Bold Creator Dark": {
            "bg": f"radial-gradient(circle at 80% 15%, {accent_esc}55 0%, transparent 45%), #05070E",
            "card": "rgba(10, 10, 18, 0.82)",
            "border": f"{accent_esc}99",
        },
        "Minimal Editorial": {
            "bg": "linear-gradient(160deg, #F8FAFC 0%, #E2E8F0 100%)",
            "card": "rgba(255, 255, 255, 0.88)",
            "border": "rgba(15, 23, 42, 0.14)",
        },
        "Neon Cyber Poster": {
            "bg": f"radial-gradient(circle at 25% 80%, #EC489944 0%, transparent 50%), radial-gradient(circle at 85% 20%, {accent_esc}55 0%, transparent 48%), #070514",
            "card": "rgba(17, 10, 42, 0.74)",
            "border": f"{accent_esc}",
        },
    }
    theme = themes.get(layout_style, themes["Modern Gradient"])
    is_light = layout_style == "Minimal Editorial"
    fg = "#0F172A" if is_light else "#FFFFFF"
    sub_fg = "#334155" if is_light else "#CBD5E1"

    media_html = ""
    if media_uri:
        obj_fit = "contain" if is_svg else "cover"
        media_html = f"""
        <div class="media-wrap">
          <img src="{media_uri}" alt="artwork" style="object-fit:{obj_fit};" />
        </div>"""

    flex_dir = "row" if is_wide else "column"
    return f"""<!doctype html>
<html lang="ta">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: {width}px;
    height: {height}px;
    overflow: hidden;
    background: {theme['bg']};
    font-family: 'Noto Sans Tamil', 'Poppins', 'Montserrat', sans-serif;
    color: {fg};
  }}
  .glow-ring {{
    position: absolute;
    width: {int(base * 0.9)}px;
    height: {int(base * 0.9)}px;
    border-radius: 999px;
    border: 2px solid {accent_esc}22;
    top: -15%;
    right: -18%;
    pointer-events: none;
  }}
  .safe-frame {{
    position: absolute;
    top: {int(safe['top'])}px;
    bottom: {int(safe['bottom'])}px;
    left: {int(safe['left'])}px;
    right: {int(safe['right'])}px;
    display: flex;
    flex-direction: {flex_dir};
    align-items: center;
    justify-content: center;
    gap: {int(base * 0.045)}px;
  }}
  .media-wrap {{
    flex: { '1.05' if is_wide else '1.1' };
    width: 100%;
    height: {'100%' if is_wide else '55%'};
    border-radius: 32px;
    overflow: hidden;
    border: 2px solid {theme['border']};
    background: rgba(255,255,255,0.04);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 24px 60px rgba(0,0,0,0.38);
  }}
  .media-wrap img {{
    width: 100%;
    height: 100%;
    display: block;
    padding: {'24px' if is_svg else '0'};
  }}
  .copy-card {{
    flex: {'0.95' if is_wide else '0 0 auto'};
    width: 100%;
    background: {theme['card']};
    border: 2px solid {theme['border']};
    border-radius: 32px;
    padding: {int(base * 0.05)}px;
    backdrop-filter: blur(14px);
    display: flex;
    flex-direction: column;
    gap: {int(base * 0.025)}px;
    justify-content: center;
    align-items: {'flex-start' if is_wide else 'center'};
    text-align: {'left' if is_wide else 'center'};
    box-shadow: 0 20px 48px rgba(0,0,0,0.28);
  }}
  .badge {{
    display: inline-block;
    padding: 10px 22px;
    border-radius: 999px;
    background: {accent_esc};
    color: #090D18;
    font-size: {max(18, int(base * 0.024))}px;
    font-weight: 800;
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }}
  .headline {{
    font-size: {headline_px}px;
    font-weight: 800;
    line-height: 1.18;
    letter-spacing: -0.02em;
    word-break: break-word;
  }}
  .subtext {{
    font-size: {sub_px}px;
    font-weight: 500;
    line-height: 1.42;
    color: {sub_fg};
    word-break: break-word;
  }}
</style>
</head>
<body>
  <div class="glow-ring"></div>
  <div class="safe-frame">
    {media_html}
    <div class="copy-card">
      {f'<div class="badge">{b_esc}</div>' if b_esc else ''}
      <div class="headline">{h_esc}</div>
      {f'<div class="subtext">{s_esc}</div>' if s_esc else ''}
    </div>
  </div>
</body>
</html>"""


def render_posters(cfg: Dict) -> Dict:
    from playwright.sync_api import sync_playwright

    targets = cfg["targets"]
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    artwork = cfg.get("artwork_path")
    is_svg = bool(artwork and str(artwork).lower().endswith(".svg"))
    media_uri = _file_to_data_uri(artwork)

    generated: List[str] = []
    with sync_playwright() as pw:
        browser = _launch_shared_browser(pw)
        for target in targets:
            w, h = int(target["width"]), int(target["height"])
            slug = re.sub(r"[^a-zA-Z0-9_-]", "_", target["slug"])
            page = browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=1)
            doc = _build_poster_html(
                width=w,
                height=h,
                headline=cfg.get("headline", ""),
                subtext=cfg.get("subtext", ""),
                layout_style=cfg.get("layout_style", "Modern Gradient"),
                accent=cfg.get("accent_color", "#38BDF8"),
                badge_text=cfg.get("badge_text", ""),
                media_uri=media_uri,
                safe=target["safe_zone"],
                is_svg=is_svg,
            )
            page.set_content(doc, wait_until="load")
            page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
            out_png = out_dir / f"{slug}.png"
            page.screenshot(path=str(out_png), full_page=False)
            page.close()
            generated.append(str(out_png))
        browser.close()
    return {"posters": generated}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    mode = cfg.get("mode", "posters")
    if mode == "captions":
        res = render_captions(cfg)
    else:
        res = render_posters(cfg)
    Path(args.result).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
