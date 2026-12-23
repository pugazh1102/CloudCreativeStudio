"""Lightweight offline smoke tests for Cloud Creative Studio.

Verifies:
- Platform dimensions & Reels/Shorts Safe-Zone insets (top 14%, bottom 25%)
- Strict zero-heavy-import guarantee in `app.py` and `core/`
- Pre-flight validators for Manim (no TeX), Remotion (allowed imports), Blender (4.x/5.x deltas)
- Universal 3-Retry Self-Healing Auto-Debug loop (simulated crash -> patch -> success)
- Notebook JSON structure (`colab_launcher.ipynb`)
"""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.llm_client import strip_code_fences
from core.platform_specs import get_platform_preset, resolve_dimensions
from core.self_healer import SelfHealingExecutor
from modules.blender_engine import _validate_blender_code
from modules.manim_engine import _validate_manim_code
from modules.remotion_engine import _validate_tsx, auto_pick_vector_engine


class SmokeTests(unittest.TestCase):
    def test_reels_safe_zones(self) -> None:
        ig = get_platform_preset("IG Reels 9:16")
        self.assertEqual((ig.width, ig.height), (1080, 1920))
        sz = ig.safe_zone_px()
        self.assertEqual(sz["top"], round(1920 * 0.14))
        self.assertEqual(sz["bottom"], round(1920 * 0.25))
        self.assertGreater(sz["safe_height"], 1000)
        self.assertEqual(resolve_dimensions("4:5"), (1080, 1350))

    def test_no_heavy_imports_in_main_process(self) -> None:
        banned = {"torch", "whisperx", "mediapipe", "bpy", "manim", "diffusers", "rembg"}
        targets = [ROOT / "app.py", *sorted((ROOT / "core").glob("*.py"))]
        for path in targets:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, banned, f"Heavy import {top} found in {path.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, banned, f"Heavy import {top} found in {path.name}")

    def test_strip_code_fences(self) -> None:
        raw = "Here you go:\n```python\nprint('ok')\n```\nDone!"
        self.assertEqual(strip_code_fences(raw, "python"), "print('ok')")

    def test_manim_validator_bans_tex(self) -> None:
        bad = "from manim import *\nclass GeneratedScene(StudioScene):\n    def construct(self):\n        x = MathTex('E=mc^2')"
        err = _validate_manim_code(bad)
        self.assertIsNotNone(err)
        self.assertIn("TeXLive", err)

        good = "from manim_base import StudioScene\nclass GeneratedScene(StudioScene):\n    def construct(self):\n        t = self.make_text('வணக்கம்')"
        self.assertIsNone(_validate_manim_code(good))

    def test_remotion_validator_and_autopick(self) -> None:
        self.assertEqual(auto_pick_vector_engine("Kinetic Tamil title card for Reels"), "remotion")
        self.assertEqual(auto_pick_vector_engine("Scientific diagram morphing flowchart"), "manim")

        bad = "import {motion} from 'framer-motion';\nimport {AbsoluteFill} from 'remotion';\nexport const GeneratedComp = () => <AbsoluteFill/>;"
        err = _validate_tsx(bad)
        self.assertIsNotNone(err)
        self.assertIn("framer-motion", err)

        good = "import React from 'react';\nimport {AbsoluteFill} from 'remotion';\nexport const GeneratedComp = () => <AbsoluteFill/>;"
        self.assertIsNone(_validate_tsx(good))

    def test_blender_validator_checks_5x_deltas(self) -> None:
        bad_auto = "import bpy\nmesh.use_auto_smooth = True\nbpy.ops.render.render(animation=True)"
        self.assertIn("use_auto_smooth", _validate_blender_code(bad_auto) or "")

        bad_fcurves = "import bpy\nobj.animation_data.action.fcurves.new('location')\nbpy.ops.render.render(animation=True)"
        self.assertIn("fcurves", _validate_blender_code(bad_fcurves) or "")

        good = "import bpy\nbpy.ops.render.render(animation=True)"
        self.assertIsNone(_validate_blender_code(good))

    def test_self_healer_retries_and_succeeds(self) -> None:
        mock_llm = MagicMock()
        mock_llm.generate_code.return_value = (
            "from pathlib import Path\n"
            "import sys\n"
            "Path(sys.argv[1]).write_bytes(b'X' * 2048)\n"
        )
        healer = SelfHealingExecutor(
            engine_name="mock_engine",
            language="python",
            system_prompt="fix it",
            llm_router=mock_llm,
            max_retries=3,
        )
        with tempfile.TemporaryDirectory() as tmp:
            code_path = Path(tmp) / "script.py"
            out_path = Path(tmp) / "out.bin"
            broken = "import sys\nraise RuntimeError('boom')\n"
            res = healer.execute(
                user_prompt="write file",
                initial_code=broken,
                code_path=code_path,
                output_path=out_path,
                build_command=lambda c, o: [sys.executable, str(c), str(o)],
            )
            self.assertTrue(res.success)
            self.assertEqual(res.attempts, 2)
            self.assertTrue(out_path.is_file())
            self.assertEqual(mock_llm.generate_code.call_count, 1)

    def test_notebook_and_manifests_valid_json(self) -> None:
        nb = json.loads((ROOT / "colab_launcher.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(len([c for c in nb["cells"] if c["cell_type"] == "code"]), 3)

        pkg = json.loads((ROOT / "remotion_studio" / "package.json").read_text(encoding="utf-8"))
        self.assertIn("remotion", pkg["dependencies"])
        self.assertIn("@remotion/cli", pkg["dependencies"])

    def test_llm_router_2026_models_and_discovery(self) -> None:
        import os
        from unittest.mock import patch
        from core.llm_client import (
            GEMINI_MODELS,
            GROQ_MODELS,
            LLMRouter,
            OPENROUTER_MODELS,
            _is_gemini_v3_or_newer,
            _is_model_unavailable,
            available_providers,
        )

        # No retired defaults left
        self.assertNotIn("gemini-2.5-flash", GEMINI_MODELS)
        self.assertNotIn("gemini-2.0-flash", GEMINI_MODELS)
        self.assertIn("gemini-3.8-flash", GEMINI_MODELS)
        self.assertIn("gemini-3.5-flash-lite", GEMINI_MODELS)
        self.assertIn("openai/gpt-oss-120b", GROQ_MODELS)
        self.assertIn("openrouter/free", OPENROUTER_MODELS)

        self.assertTrue(_is_gemini_v3_or_newer("gemini-3.8-flash"))
        self.assertTrue(_is_gemini_v3_or_newer("gemini-3.5-flash-lite"))
        self.assertFalse(_is_gemini_v3_or_newer("gemini-2.5-flash"))
        self.assertTrue(_is_model_unavailable("404 NOT_FOUND: no longer available"))

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key", "HF_TOKEN": "hf-test"}, clear=False):
            self.assertIn("huggingface", available_providers())
            router = LLMRouter(preferred_provider="gemini")
            seen = []

            def fake_invoke(provider, model, *args, **kwargs):
                seen.append((provider, model))
                if model != "gemini-9.0-flash":
                    raise RuntimeError("404 NOT_FOUND: This model is no longer available.")
                return "recovered-ok"

            with (
                patch.object(router, "_invoke", side_effect=fake_invoke),
                patch("core.llm_client._discover_gemini_models", return_value=["gemini-9.0-flash"]),
            ):
                out = router.generate_text("hello", retries_per_model=2)
                self.assertEqual(out, "recovered-ok")
                self.assertIn(("gemini", "gemini-9.0-flash"), seen)


if __name__ == "__main__":
    unittest.main()
