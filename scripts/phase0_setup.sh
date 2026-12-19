#!/usr/bin/env bash
# Phase 0 setup script for QuietBox 2 (Ubuntu 24.04 + Python 3.12 + tt-metal --build-tt-train + LeRobot).
# Uses a dedicated Python 3.12.3 .venv inside tt-lerobot so LeRobot v0.7 (numpy>=2, datasets>=4.8,
# transformers>=5.22) coexists cleanly with built ttnn + _ttml STABLE_ABI extensions without
# tt-metal's requirements-dev.txt pins (numpy<2, datasets<3, opencv 4.8) colliding.
set -euo pipefail

TT_METAL_HOME="${TT_METAL_HOME:-/home/ttuser/experiments/tt-metal}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$REPO_ROOT/.venv"
SYS_PY="/usr/bin/python3"

echo "=== [Phase 0.1] Verify tt-metal checkout & system Python 3.12 ==="
if [ ! -d "$TT_METAL_HOME/.git" ]; then
  echo "ERROR: $TT_METAL_HOME not found" >&2
  exit 1
fi
PY_VER="$("$SYS_PY" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "System Python: $SYS_PY ($PY_VER)"
if [ "$PY_VER" != "3.12" ]; then
  echo "ERROR: Expected Python 3.12, got $PY_VER" >&2
  exit 1
fi
cd "$TT_METAL_HOME"
git log -1 --oneline

echo "=== [Phase 0.2] Initialize tt-metal submodules ==="
git submodule update --init --recursive

echo "=== [Phase 0.3] Install Ubuntu 24.04 build dependencies ==="
sudo DEBIAN_FRONTEND=noninteractive ./install_dependencies.sh

echo "=== [Phase 0.4] Build tt-metal + tt-train against system Python 3.12 ==="
# Put /usr/bin first so build_metal.sh binds Python3_EXECUTABLE to system Python 3.12.3
# rather than ~/.tenstorrent-venv.
PATH="/usr/local/bin:/usr/bin:/bin:$PATH" ./build_metal.sh --build-tt-train --enable-ccache --release

echo "=== [Phase 0.5] Create dedicated Python 3.12.3 venv ($VENV_DIR) ==="
if [ ! -d "$VENV_DIR" ]; then
  "$SYS_PY" -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
pip install --upgrade pip "setuptools==80.10.2" "setuptools-scm==8.1.0" wheel

echo "=== [Phase 0.6] Install CPU PyTorch + LeRobot v0.7+ + ttnn runtime deps ==="
pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  "torch==2.11.0+cpu" "torchvision==0.26.0+cpu"
pip install "lerobot[dataset,training,smolvla,pi]>=0.7.1"
pip install loguru networkx graphviz pyyaml click pandas seaborn ml_dtypes pytest

echo "=== [Phase 0.7] Wire built ttnn (editable --no-deps) + ttml/.pth into .venv ==="
pip install --no-deps --no-build-isolation -e "$TT_METAL_HOME"
SITE_PACKAGES="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "$TT_METAL_HOME/tt-train/sources/ttml" > "$SITE_PACKAGES/ttml.pth"
echo "$TT_METAL_HOME/build/tt-train/sources/ttml" > "$SITE_PACKAGES/_ttml.pth"
echo "Wired ttml.pth and _ttml.pth in $SITE_PACKAGES"

echo "=== [Phase 0.8] Import & ABI sanity verification (Gate 0a) ==="
export TT_METAL_HOME
export TT_METAL_RUNTIME_ROOT="$TT_METAL_HOME"
export TT_METAL_ARCH_NAME=blackhole
export TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0
python -c "
import numpy as np, torch, lerobot, ttnn, ttml
print('numpy:', np.__version__)
print('torch:', torch.__version__)
print('lerobot:', lerobot.__version__)
print('ttnn:', ttnn.__file__)
print('ttml:', ttml.__file__)
"

echo "=== [Phase 0] DONE ==="
