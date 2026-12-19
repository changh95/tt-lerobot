#!/usr/bin/env bash
# Phase 0 setup script for QuietBox 2 (Ubuntu 24.04 + Python 3.12 + tt-metal --build-tt-train + LeRobot).
# Review before running; installs system build deps via sudo apt and compiles tt-metal + tt-train.
set -euo pipefail

TT_METAL_HOME="${TT_METAL_HOME:-/home/ttuser/experiments/tt-metal}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "=== [Phase 0.1] Verify tt-metal checkout ==="
if [ ! -d "$TT_METAL_HOME/.git" ]; then
  echo "ERROR: $TT_METAL_HOME not found" >&2
  exit 1
fi
cd "$TT_METAL_HOME"
git log -1 --oneline

echo "=== [Phase 0.2] Initialize submodules ==="
git submodule update --init --recursive

echo "=== [Phase 0.3] Install Ubuntu 24.04 build dependencies ==="
sudo ./install_dependencies.sh

echo "=== [Phase 0.4] Ensure Python 3.12 is active before CMake configure ==="
PYTHON3_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "Detected python3: $(command -v python3) ($PYTHON3_VER)"
if [ "$PYTHON3_VER" != "3.12" ]; then
  echo "ERROR: Expected Python 3.12 (required by LeRobot v0.7), got $PYTHON3_VER" >&2
  exit 1
fi

echo "=== [Phase 0.5] Build tt-metal + tt-train (Release, ccache) ==="
./build_metal.sh --build-tt-train --enable-ccache --release

echo "=== [Phase 0.6] Create Python 3.12 venv with ttnn + ttml ==="
./create_venv.sh --python-version 3.12

echo "=== [Phase 0.7] Install LeRobot v0.7+ (dataset, training, smolvla, pi) ==="
# shellcheck disable=SC1091
source "$TT_METAL_HOME/python_env/bin/activate"
uv pip install --no-deps --dry-run "lerobot>=0.7.1" || true
uv pip install "lerobot[dataset,training,smolvla,pi]>=0.7.1"

echo "=== [Phase 0.8] Import verification (Gate 0a) ==="
python -c "import ttnn, ttml, lerobot; print('Imports OK:', lerobot.__version__, ttml.__file__)"

echo "=== [Phase 0] Build & Python environment ready ==="
echo "Next: run 1-chip and 4-chip ttml smoke tests with:"
echo "  source $REPO_ROOT/scripts/tt_env.sh 1chip 0"
echo "  source $REPO_ROOT/scripts/tt_env.sh 4chip"
