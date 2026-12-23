"""Social media platform dimensions, aspect ratios, and UI Safe-Zone specs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class PlatformPreset:
    name: str
    slug: str
    width: int
    height: int
    aspect_ratio: str
    fps: int
    # Safe-zone insets as fraction of frame height/width to avoid UI chrome overlays
    safe_top_pct: float
    safe_bottom_pct: float
    safe_left_pct: float
    safe_right_pct: float
    target_lufs: float = -14.0
    video_bitrate: str = "8M"
    audio_bitrate: str = "192k"

    @property
    def is_vertical(self) -> bool:
        return self.height > self.width

    def safe_zone_px(self) -> Dict[str, int]:
        """Return safe-zone rectangle and inset margins in pixels."""
        top = int(round(self.height * self.safe_top_pct))
        bottom = int(round(self.height * self.safe_bottom_pct))
        left = int(round(self.width * self.safe_left_pct))
        right = int(round(self.width * self.safe_right_pct))
        return {
            "top": top,
            "bottom": bottom,
            "left": left,
            "right": right,
            "safe_width": self.width - left - right,
            "safe_height": self.height - top - bottom,
            "center_x": self.width // 2,
            "caption_y_bottom": self.height - bottom - int(self.height * 0.03),
        }

    def caption_max_width_px(self) -> int:
        return int(self.width * (1.0 - self.safe_left_pct - self.safe_right_pct))


PLATFORM_PRESETS: Dict[str, PlatformPreset] = {
    "IG Reels 9:16": PlatformPreset(
        name="IG Reels 9:16",
        slug="ig_reels_9x16",
        width=1080,
        height=1920,
        aspect_ratio="9:16",
        fps=30,
        safe_top_pct=0.14,
        safe_bottom_pct=0.25,
        safe_left_pct=0.06,
        safe_right_pct=0.13,
        video_bitrate="8M",
    ),
    "YT Shorts 9:16": PlatformPreset(
        name="YT Shorts 9:16",
        slug="yt_shorts_9x16",
        width=1080,
        height=1920,
        aspect_ratio="9:16",
        fps=30,
        safe_top_pct=0.14,
        safe_bottom_pct=0.25,
        safe_left_pct=0.06,
        safe_right_pct=0.14,
        video_bitrate="10M",
    ),
    "FB Reels 9:16": PlatformPreset(
        name="FB Reels 9:16",
        slug="fb_reels_9x16",
        width=1080,
        height=1920,
        aspect_ratio="9:16",
        fps=30,
        safe_top_pct=0.14,
        safe_bottom_pct=0.25,
        safe_left_pct=0.06,
        safe_right_pct=0.13,
        video_bitrate="8M",
    ),
    "YT Standard 16:9": PlatformPreset(
        name="YT Standard 16:9",
        slug="yt_standard_16x9",
        width=1920,
        height=1080,
        aspect_ratio="16:9",
        fps=30,
        safe_top_pct=0.05,
        safe_bottom_pct=0.12,
        safe_left_pct=0.05,
        safe_right_pct=0.05,
        video_bitrate="12M",
    ),
    "IG/FB Feed 4:5": PlatformPreset(
        name="IG/FB Feed 4:5",
        slug="ig_fb_feed_4x5",
        width=1080,
        height=1350,
        aspect_ratio="4:5",
        fps=30,
        safe_top_pct=0.07,
        safe_bottom_pct=0.09,
        safe_left_pct=0.06,
        safe_right_pct=0.06,
        video_bitrate="8M",
    ),
}

SOCIAL_EXPORT_FORMATS: Dict[str, PlatformPreset] = {
    "IG Post 4:5": PlatformPreset(
        name="IG Post 4:5",
        slug="ig_post_4x5",
        width=1080,
        height=1350,
        aspect_ratio="4:5",
        fps=30,
        safe_top_pct=0.06,
        safe_bottom_pct=0.07,
        safe_left_pct=0.06,
        safe_right_pct=0.06,
    ),
    "Reels/Shorts Cover 9:16": PlatformPreset(
        name="Reels/Shorts Cover 9:16",
        slug="reels_cover_9x16",
        width=1080,
        height=1920,
        aspect_ratio="9:16",
        fps=30,
        safe_top_pct=0.14,
        safe_bottom_pct=0.25,
        safe_left_pct=0.07,
        safe_right_pct=0.07,
    ),
    "YT Thumbnail 16:9": PlatformPreset(
        name="YT Thumbnail 16:9",
        slug="yt_thumbnail_16x9",
        width=1280,
        height=720,
        aspect_ratio="16:9",
        fps=30,
        safe_top_pct=0.06,
        safe_bottom_pct=0.10,
        safe_left_pct=0.05,
        safe_right_pct=0.05,
    ),
    "Square 1:1": PlatformPreset(
        name="Square 1:1",
        slug="square_1x1",
        width=1080,
        height=1080,
        aspect_ratio="1:1",
        fps=30,
        safe_top_pct=0.06,
        safe_bottom_pct=0.06,
        safe_left_pct=0.06,
        safe_right_pct=0.06,
    ),
}

ASPECT_DIMENSIONS: Dict[str, Tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "4:5": (1080, 1350),
    "1:1": (1080, 1080),
}


def get_platform_preset(name: str) -> PlatformPreset:
    if name in PLATFORM_PRESETS:
        return PLATFORM_PRESETS[name]
    return PLATFORM_PRESETS["IG Reels 9:16"]


def resolve_dimensions(aspect_ratio: str) -> Tuple[int, int]:
    return ASPECT_DIMENSIONS.get(aspect_ratio, (1080, 1920))


def safe_insets_for_aspect(aspect_ratio: str) -> Dict[str, float]:
    if aspect_ratio == "9:16":
        return {"top": 0.14, "bottom": 0.25, "left": 0.06, "right": 0.12}
    if aspect_ratio == "16:9":
        return {"top": 0.06, "bottom": 0.10, "left": 0.05, "right": 0.05}
    return {"top": 0.06, "bottom": 0.08, "left": 0.06, "right": 0.06}
