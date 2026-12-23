"""Verified lightweight Manim base scene (Cairo/Pango + Noto Sans Tamil, NO TeXLive).

All LLM-generated Manim scenes inherit from `StudioScene` so that:
- Zero TeX/LaTeX calls are ever needed (pure Pango `MarkupText` + Cairo shapes).
- Tamil script (`\u0B80-\u0BFF`) and English render accurately with Noto Sans Tamil.
- Platform resolution, FPS, transparency, and UI Safe-Zone bounds are pre-wired.
- Optional SVG assets from Tab 4 (`vtracer`) load cleanly via `load_safe_svg()`.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from manim import (
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UP,
    Create,
    FadeIn,
    FadeOut,
    MarkupText,
    Rectangle,
    RoundedRectangle,
    Scene,
    SVGMobject,
    VGroup,
    config,
)

TAMIL_FONT = os.environ.get("CCS_TAMIL_FONT", "Noto Sans Tamil")
LATIN_FONT = os.environ.get("CCS_LATIN_FONT", "Poppins")
SVG_ASSET_PATH = os.environ.get("CCS_SVG_ASSET", "").strip()
SAFE_TOP = float(os.environ.get("CCS_SAFE_TOP", "0.14"))
SAFE_BOTTOM = float(os.environ.get("CCS_SAFE_BOTTOM", "0.25"))
SAFE_LEFT = float(os.environ.get("CCS_SAFE_LEFT", "0.06"))
SAFE_RIGHT = float(os.environ.get("CCS_SAFE_RIGHT", "0.12"))
TRANSPARENT_BG = os.environ.get("CCS_TRANSPARENT", "0") == "1"


def contains_tamil(text: str) -> bool:
    return bool(re.search(r"[\u0B80-\u0BFF]", text or ""))


def pango_escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


class StudioScene(Scene):
    """Base Manim scene providing safe-zone layout and Pango Tamil/English text."""

    def setup(self) -> None:
        if TRANSPARENT_BG:
            self.camera.background_color = "#000000"
            config.transparent = True
        else:
            self.camera.background_color = os.environ.get("CCS_BG_COLOR", "#0B0F1A")

    @property
    def safe_width(self) -> float:
        return config.frame_width * (1.0 - SAFE_LEFT - SAFE_RIGHT)

    @property
    def safe_height(self) -> float:
        return config.frame_height * (1.0 - SAFE_TOP - SAFE_BOTTOM)

    @property
    def safe_center(self):
        dx = ((SAFE_LEFT - SAFE_RIGHT) / 2.0) * config.frame_width
        dy = ((SAFE_BOTTOM - SAFE_TOP) / 2.0) * config.frame_height
        return RIGHT * dx + UP * dy

    def make_text(
        self,
        text: str,
        font_size: int = 36,
        color: str = "#FFFFFF",
        weight: str = "BOLD",
        max_width_ratio: float = 0.92,
    ) -> MarkupText:
        """Create crisp Pango MarkupText with automatic Noto Sans Tamil shaping."""
        font_name = TAMIL_FONT if contains_tamil(text) else LATIN_FONT
        safe_str = pango_escape(text)
        mob = MarkupText(
            f'<span weight="{weight.lower()}">{safe_str}</span>',
            font=font_name,
            font_size=font_size,
            color=color,
        )
        target_w = self.safe_width * max_width_ratio
        if mob.width > target_w and target_w > 0:
            mob.scale_to_fit_width(target_w)
        return mob

    def fit_in_safe_zone(self, mob, width_ratio: float = 0.9, height_ratio: float = 0.85):
        """Scale and center any Mobject inside the platform safe zone."""
        max_w = self.safe_width * width_ratio
        max_h = self.safe_height * height_ratio
        if mob.width > max_w and max_w > 0:
            mob.scale_to_fit_width(max_w)
        if mob.height > max_h and max_h > 0:
            mob.scale_to_fit_height(max_h)
        mob.move_to(self.safe_center)
        return mob

    def load_safe_svg(self, svg_path: str | None = None, height_ratio: float = 0.45):
        """Load an external SVG (e.g. from Tab 4 vtracer) safely inside frame bounds."""
        path_str = (svg_path or SVG_ASSET_PATH or "").strip()
        if not path_str or not Path(path_str).is_file():
            return None
        svg_mob = SVGMobject(path_str)
        target_h = self.safe_height * height_ratio
        target_w = self.safe_width * 0.82
        if svg_mob.height > 0:
            svg_mob.scale_to_fit_height(target_h)
        if svg_mob.width > target_w:
            svg_mob.scale_to_fit_width(target_w)
        return svg_mob

    def safe_zone_overlay(self, color: str = "#00FF88", opacity: float = 0.25) -> Rectangle:
        """Optional debug rectangle showing the exact UI-safe drawing region."""
        rect = Rectangle(
            width=self.safe_width,
            height=self.safe_height,
            color=color,
            stroke_width=2,
            stroke_opacity=opacity,
            fill_opacity=0.0,
        )
        rect.move_to(self.safe_center)
        return rect

    def make_card(self, width: float, height: float, fill: str = "#161E31", stroke: str = "#38BDF8"):
        return RoundedRectangle(
            corner_radius=0.22,
            width=min(width, self.safe_width * 0.96),
            height=min(height, self.safe_height * 0.88),
            fill_color=fill,
            fill_opacity=0.88,
            stroke_color=stroke,
            stroke_width=2.5,
        )
