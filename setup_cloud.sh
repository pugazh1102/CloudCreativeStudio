#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Cloud Creative Studio — Fast Idempotent Setup (Colab Free T4 & Kaggle)
# Caches Blender tarball, Remotion node_modules, and Playwright Chromium
# inside Google Drive (/content/drive/MyDrive/CloudCreativeStudio/cache/)
# so subsequent sessions start in under 2 minutes.
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="/tmp/ccs_env.sh"

# Detect Drive cache location (Colab) vs Kaggle vs local
if [[ -d "/content/drive/MyDrive" ]]; then
  CACHE_ROOT="/content/drive/MyDrive/CloudCreativeStudio/cache"
  echo "[setup] Google Drive detected -> cache: $CACHE_ROOT"
elif [[ -d "/kaggle/working" ]]; then
  CACHE_ROOT="/kaggle/working/CloudCreativeStudio/cache"
  echo "[setup] Kaggle environment detected -> cache: $CACHE_ROOT"
else
  CACHE_ROOT="$SCRIPT_DIR/work/cache"
  echo "[setup] Local Linux environment -> cache: $CACHE_ROOT"
fi

BLENDER_CACHE="$CACHE_ROOT/blender"
REMOTION_CACHE="$CACHE_ROOT/remotion"
CHROMIUM_CACHE="$CACHE_ROOT/chromium"
mkdir -p "$BLENDER_CACHE" "$REMOTION_CACHE" "$CHROMIUM_CACHE"

export DEBIAN_FRONTEND=noninteractive

echo "[1/7] Installing minimal system dependencies (Cairo/Pango, Tamil fonts, FFmpeg, Blender headless libs)..."
apt-get update -qq
apt-get install -y -qq --no-install-recommends \
  ffmpeg \
  curl \
  wget \
  xz-utils \
  ca-certificates \
  pkg-config \
  build-essential \
  libcairo2-dev \
  libpango1.0-dev \
  libffi-dev \
  fonts-noto-core \
  fonts-noto-ui-core \
  fonts-lohit-taml \
  fonts-liberation \
  libxi6 \
  libxrender1 \
  libxxf86vm1 \
  libxfixes3 \
  libxkbcommon0 \
  libsm6 \
  libgl1 \
  libegl1 \
  libnss3 \
  libatk1.0-0 \
  libatk-bridge2.0-0 \
  libcups2 \
  libdrm2 \
  libgbm1 \
  libasound2t64 || apt-get install -y -qq --no-install-recommends libasound2 || true

# Install Poppins & Montserrat fonts cleanly for Chromium/Remotion/Playwright
FONT_DIR="/usr/local/share/fonts/ccs"
if [[ ! -f "$FONT_DIR/Poppins-Bold.ttf" ]]; then
  mkdir -p "$FONT_DIR"
  curl -fsSL "https://github.com/google/fonts/raw/main/ofl/poppins/Poppins-Regular.ttf" -o "$FONT_DIR/Poppins-Regular.ttf" || true
  curl -fsSL "https://github.com/google/fonts/raw/main/ofl/poppins/Poppins-Bold.ttf" -o "$FONT_DIR/Poppins-Bold.ttf" || true
  curl -fsSL "https://github.com/google/fonts/raw/main/ofl/montserrat/Montserrat%5Bwght%5D.ttf" -o "$FONT_DIR/Montserrat.ttf" || true
  curl -fsSL "https://github.com/google/fonts/raw/main/ofl/notosanstamil/NotoSansTamil%5Bwdth%2Cwght%5D.ttf" -o "$FONT_DIR/NotoSansTamil.ttf" || true
  fc-cache -fv >/dev/null 2>&1 || true
fi

echo "[2/7] Ensuring Node.js 20+ LTS..."
if ! command -v node >/dev/null 2>&1 || [[ "$(node -v | sed 's/v//' | cut -d. -f1)" -lt 18 ]]; then
  curl -fsSL https://deb.nodesource.com/setup_20.x | bash - >/dev/null
  apt-get install -y -qq nodejs
fi
echo "  Node: $(node -v) | npm: $(npm -v)"

echo "[3/7] Installing conflict-free Python dependencies..."
pip install -q --upgrade pip wheel setuptools
pip install -q -r "$SCRIPT_DIR/requirements.txt"

echo "[4/7] Installing WhisperX cleanly (preserving preinstalled Colab/Kaggle CUDA PyTorch)..."
if ! python3 -c "import whisperx" >/dev/null 2>&1; then
  pip install -q "faster-whisper>=1.0.3" "pyannote-audio>=3.1.1" || true
  pip install -q --no-deps "git+https://github.com/m-bain/whisperX.git" || \
    echo "[warn] WhisperX install skipped; Groq Whisper API remains available."
fi

echo "[5/7] Setting up SHARED Chromium (Playwright + Remotion)..."
export PLAYWRIGHT_BROWSERS_PATH="$CHROMIUM_CACHE"
if ! find "$PLAYWRIGHT_BROWSERS_PATH" -type f \( -name "chrome" -o -name "chrome-headless-shell" -o -name "headless_shell" \) 2>/dev/null | grep -q .; then
  python3 -m playwright install chromium
else
  echo "  Reusing cached Chromium in $PLAYWRIGHT_BROWSERS_PATH"
fi
python3 -m playwright install-deps chromium >/dev/null 2>&1 || true

SHARED_CHROMIUM="$(find "$PLAYWRIGHT_BROWSERS_PATH" -type f \( -name "chrome" -o -name "chrome-headless-shell" -o -name "headless_shell" \) 2>/dev/null | sort -r | head -n 1 || true)"
if [[ -z "$SHARED_CHROMIUM" ]]; then
  echo "[warn] Could not resolve Playwright Chromium executable automatically."
else
  echo "  SHARED_CHROMIUM_EXECUTABLE=$SHARED_CHROMIUM"
fi

echo "[6/7] Setting up Remotion studio with Drive-cached node_modules..."
REMOTION_DIR="$SCRIPT_DIR/remotion_studio"
REMOTION_TAR="$REMOTION_CACHE/node_modules.tar.gz"
if [[ ! -d "$REMOTION_DIR/node_modules/remotion" ]]; then
  if [[ -f "$REMOTION_TAR" ]]; then
    echo "  Extracting cached node_modules from Drive..."
    tar -xzf "$REMOTION_TAR" -C "$REMOTION_DIR"
  else
    echo "  Running initial npm install for remotion_studio (will cache to Drive)..."
    (cd "$REMOTION_DIR" && npm install --no-audit --no-fund --legacy-peer-deps)
    tar -czf "$REMOTION_TAR" -C "$REMOTION_DIR" node_modules package-lock.json 2>/dev/null || \
      tar -czf "$REMOTION_TAR" -C "$REMOTION_DIR" node_modules
  fi
else
  echo "  Remotion node_modules already present."
fi

echo "[7/7] Setting up Latest Stable Linux Blender (4.x/5.x) with Drive cache..."
BLENDER_LINK="/usr/local/bin/blender"
BLENDER_CHANNEL="${BLENDER_CHANNEL:-lts}"  # lts (5.2 LTS) or latest

find_latest_blender_url() {
  python3 - "$BLENDER_CHANNEL" <<'PY'
import re, sys, urllib.request
channel = sys.argv[1].lower()
base = "https://download.blender.org/release/"
try:
    html = urllib.request.urlopen(base, timeout=20).read().decode("utf-8", "ignore")
    series = sorted(
        set(re.findall(r'href="(Blender([45]\.\d+)/)"', html)),
        key=lambda t: tuple(map(int, t[1].split("."))),
        reverse=True,
    )
    # Prefer LTS (5.2 / 4.5 / 4.2) if requested
    if channel == "lts":
        preferred = [s for s in series if s[1] in ("5.2", "4.5", "4.2")]
        ordered = preferred + [s for s in series if s not in preferred]
    else:
        ordered = series
    for folder, _ver in ordered[:4]:
        sub = urllib.request.urlopen(base + folder, timeout=20).read().decode("utf-8", "ignore")
        tarballs = sorted(
            set(re.findall(r'href="(blender-\d+\.\d+\.\d+-linux-x64\.tar\.xz)"', sub)),
            reverse=True,
        )
        if tarballs:
            print(base + folder + tarballs[0])
            sys.exit(0)
except Exception as exc:
    print(f"ERROR:{exc}", file=sys.stderr)
print("https://download.blender.org/release/Blender5.2/blender-5.2.4-linux-x64.tar.xz")
PY
}

if [[ ! -x "$BLENDER_LINK" ]]; then
  CACHED_TAR="$(ls -1t "$BLENDER_CACHE"/blender-*-linux-x64.tar.xz 2>/dev/null | head -n 1 || true)"
  if [[ -z "$CACHED_TAR" ]]; then
    BLENDER_URL="$(find_latest_blender_url)"
    TAR_NAME="$(basename "$BLENDER_URL")"
    CACHED_TAR="$BLENDER_CACHE/$TAR_NAME"
    echo "  Downloading $BLENDER_URL ..."
    wget -q --show-progress -O "$CACHED_TAR.part" "$BLENDER_URL" && mv "$CACHED_TAR.part" "$CACHED_TAR"
  else
    echo "  Reusing cached Blender tarball: $CACHED_TAR"
  fi
  mkdir -p /opt/blender_extract
  rm -rf /opt/blender
  tar -xf "$CACHED_TAR" -C /opt/blender_extract
  EXTRACTED_DIR="$(find /opt/blender_extract -maxdepth 1 -type d -name "blender-*" | head -n 1)"
  mv "$EXTRACTED_DIR" /opt/blender
  ln -sf /opt/blender/blender "$BLENDER_LINK"
fi

if [[ -x "$BLENDER_LINK" ]]; then
  echo "  Blender: $("$BLENDER_LINK" --version | head -n 1)"
fi

# Persist shared environment for Cell 3 launcher
cat > "$ENV_FILE" <<EOF
export PLAYWRIGHT_BROWSERS_PATH="$PLAYWRIGHT_BROWSERS_PATH"
export SHARED_CHROMIUM_EXECUTABLE="$SHARED_CHROMIUM"
export REMOTION_BROWSER_EXECUTABLE="$SHARED_CHROMIUM"
export PUPPETEER_EXECUTABLE_PATH="$SHARED_CHROMIUM"
export BLENDER_EXECUTABLE="$BLENDER_LINK"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"
EOF

echo "=================================================================="
echo "Setup complete! Export file written to $ENV_FILE"
echo "Launch UI with: source $ENV_FILE && python3 $SCRIPT_DIR/app.py --share"
echo "=================================================================="
