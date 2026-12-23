# Cloud Creative Studio

A modular, **100% Free-Tier Cloud Creative, Vector Animation & Video Automation Suite** engineered strictly for **Google Colab (Free T4 GPU)** and **Kaggle Notebooks** — with zero local heavy execution.

## Architecture Highlights

1. **Zero-Local Execution & Drive Caching:**
   - Caches the latest stable Linux **Blender (4.x/5.x)** tarball, **Remotion `node_modules`**, and **Playwright Chromium** inside `/content/drive/MyDrive/CloudCreativeStudio/cache/`.
   - First run bootstraps once; subsequent Colab sessions start in under 2 minutes.

2. **Shared Chromium Binary (Playwright + Remotion):**
   - `setup_cloud.sh` installs Playwright Chromium **once** and writes `SHARED_CHROMIUM_EXECUTABLE` to `/tmp/ccs_env.sh`.
   - `remotion_studio/remotion.config.ts` calls `Config.setBrowserExecutable(sharedBrowser)`, `modules/remotion_engine.py` passes `--browser-executable=...`, and `modules/workers/playwright_worker.py` passes `executable_path=...` — saving ~400 MB of disk and download time per session.

3. **Non-TeX Manim Pango Tamil Rendering:**
   - Zero 4 GB TeXLive installation required.
   - `templates/manim_base.py` provides `StudioScene` using Cairo + Pango `MarkupText` with `Noto Sans Tamil` (for Tamil Unicode `\u0B80-\u0BFF`) and `Poppins` / `Montserrat` (for English).
   - `modules/manim_engine.py` enforces a pre-flight check rejecting `Tex` / `MathTex` / `SingleStringMathTex` before rendering.

4. **Strict Subprocess VRAM Isolation (12.7 GB RAM / 15 GB T4 Safety):**
   - The main Gradio process (`app.py`) **never** imports `torch`, `whisperx`, `mediapipe`, `bpy`, `manim`, or `diffusers`.
   - Every heavy engine runs in its own short-lived OS process group under `modules/workers/` via `core/memory_utils.py`, guaranteeing immediate kernel-level RAM/VRAM reclamation and automatic timeout cleanup.

5. **Universal 3-Retry Self-Healing Auto-Debug Loop:**
   - `core/self_healer.py` wraps **Blender (`bpy`)**, **Manim (`manim`)**, and **Remotion (`npx remotion render`)**.
   - On failure or empty output, the stderr/traceback tail is routed through the multi-provider free-tier LLM router (`GEMINI_API_KEY` → `GROQ_API_KEY` → `OPENROUTER_API_KEY`) to patch and retry up to 3 times automatically.

6. **Flawless Tamil & English Subtitles / Posters:**
   - Never uses Pillow `ImageDraw` or FFmpeg `drawtext`.
   - Both Tab 1 word-level captions and Tab 5 multi-platform posters render via **Headless Chromium (Playwright)** with full HarfBuzz Indic shaping inside platform UI Safe Zones (top 14% / bottom 25% excluded on 9:16 Reels & Shorts).

## Folder Structure

```text
CloudCreativeStudio/
├── colab_launcher.ipynb               # 3-cell Colab Free T4 & Kaggle launcher
├── setup_cloud.sh                     # Idempotent setup + Drive caching + shared Chromium
├── requirements.txt                   # Conflict-free lightweight Python stack
├── app.py                             # Unified 5-tab keyboard-first Gradio Web UI
├── core/
│   ├── config.py                      # Runtime paths, Drive backup, Chromium/Blender resolvers
│   ├── platform_specs.py              # Aspect ratios & UI Safe-Zone inset specs
│   ├── memory_utils.py                # Subprocess worker runner, RAM/VRAM telemetry, cleanup
│   ├── llm_client.py                  # Free-tier router (Gemini, Groq, OpenRouter) + backoff
│   └── self_healer.py                 # Universal 3-retry Auto-Debug subprocess executor
├── templates/
│   ├── manim_base.py                  # Non-TeX Cairo/Pango Noto Sans Tamil base scene
│   └── blender_base.py                # Blender 4.x/5.x Cycles GPU (OptiX/CUDA) + OIDN base
├── remotion_studio/                   # Pre-bootstrapped Remotion React/TS template
│   ├── package.json
│   ├── tsconfig.json
│   ├── remotion.config.ts
│   └── src/{index.ts,Root.tsx,GeneratedComp.tsx}
├── modules/
│   ├── video_editor.py                # Tab 1: Reference-style automated editor
│   ├── manim_engine.py                # Tab 2A: Manim vector animation engine
│   ├── remotion_engine.py             # Tab 2B: Remotion kinetic motion engine
│   ├── blender_engine.py              # Tab 3: Headless Blender 3D animation engine
│   ├── illustration_engine.py         # Tab 4: 2D art, rembg & vtracer SVG pipeline
│   ├── social_packager.py             # Tab 5: Multi-platform Chromium poster packager
│   └── workers/                       # Isolated CLI workers (OS-level memory isolation)
│       ├── auto_editor_worker.py      # WyattBlue/auto-editor silence trimming
│       ├── ref_analyzer_worker.py     # PySceneDetect + Librosa + OpenCV LAB profile
│       ├── reframe_worker.py          # MediaPipe Smart Auto-Reframe + Ken Burns
│       ├── whisperx_worker.py         # WhisperX forced alignment + Groq Whisper API
│       ├── ffmpeg_assemble_worker.py  # Color grade, transitions, captions, -14 LUFS NVENC/x264
│       ├── playwright_worker.py       # Shared Chromium Tamil/English captions & posters
│       ├── rembg_worker.py            # Background removal -> transparent PNG
│       ├── vtracer_worker.py          # Raster -> multi-color vector SVG
│       └── diffusers_worker.py        # Optional isolated low-VRAM local image fallback
└── tests/
    └── test_smoke.py                  # Lightweight offline unit & syntax checks
```

## Quick Start (GitHub → Google Colab Free T4)

1. Push this directory to a GitHub repository.
2. Open `colab_launcher.ipynb` in Google Colab (or upload it via *File → Upload notebook*).
3. Select **Runtime → Change runtime type → T4 GPU**.
4. In Cell 1, replace `REPO_URL` with your GitHub repo URL.
5. (Recommended) Add your free-tier keys in **Colab Secrets** (key icon in sidebar):
   - `GEMINI_API_KEY` (Google AI Studio — `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite`, plus live auto-discovery)
   - `GROQ_API_KEY` (Groq — `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`, plus fast Whisper API captions)
   - `OPENROUTER_API_KEY` (OpenRouter — `openrouter/free`, Nemotron 3 Ultra/Lightning/Nano, Gemma 4 31B, Laguna XS 2.1, Flint 1.1, plus live `:free` discovery)
   - `HF_TOKEN` *(optional)* for HuggingFace Inference Router LLMs & image generation
6. Run Cells 1 → 2 → 3 and open the printed `gradio.live` URL.

## Quick Start (Kaggle Notebooks)

1. Create a new Kaggle Notebook with **Accelerator: GPU T4 x2** and **Internet: ON**.
2. Upload/import `colab_launcher.ipynb` and add your API keys under **Add-ons → Secrets**.
3. Run Cells 1 → 2 → 3. (Kaggle persists caches under `/kaggle/working/CloudCreativeStudio/cache/`.)

## Google Drive Cache Layout

```text
/content/drive/MyDrive/CloudCreativeStudio/
├── cache/
│   ├── blender/blender-5.x.x-linux-x64.tar.xz
│   ├── remotion/node_modules.tar.gz
│   └── chromium/chromium-*/...
└── outputs/
    ├── video_editor/
    ├── vector_manim/
    ├── vector_remotion/
    ├── blender_3d/
    ├── illustrations_svg/
    └── social_packs/
```

## Keyboard-First Tips

- All tabs, inputs, toggles, and buttons support standard `Tab` / `Shift+Tab` focus navigation with clear high-contrast focus rings.
- Tab 4 includes one-click piping buttons to send generated `.svg` files straight to **Tab 2** or artwork straight to **Tab 5**.
