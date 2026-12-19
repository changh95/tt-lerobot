#!/usr/bin/env bash
# Source this file before running Blackhole ttnn / ttml jobs on QuietBox 2:
#   source scripts/tt_env.sh 1chip [chip_id]
#   source scripts/tt_env.sh 2chip [board_chips]
#   source scripts/tt_env.sh 4chip
#
# Guardrails (Linux 7.0 + TT-KMD 2.9.0 + 2x p300c QuietBox 2):
#   - TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0 prevents MAP_PRIVATE RO-pin livelock
#     and 64-bit AMD IOMMU IOVA overlap with Blackhole PCIe NoC register window.
#   - Single-chip mode sets p150_mesh_graph_descriptor.textproto so UMD does not
#     classify half-P300c as CUSTOM and abort.
#   - 4-chip mode unsets single-chip MGD and selects bh_qb_1_4_ring_ring.textproto
#     for 1x4 ring DDP/FSDP in ttml.

MODE="${1:-1chip}"
CHIP_ARG="${2:-0}"

export TT_METAL_HOME="${TT_METAL_HOME:-/home/ttuser/experiments/tt-metal}"
export TT_METAL_RUNTIME_ROOT="$TT_METAL_HOME"
export TT_METAL_ARCH_NAME="blackhole"
export TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0
export TT_LOGGER_LEVEL="${TT_LOGGER_LEVEL:-WARNING}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$REPO_ROOT/.run/tt_metal_cache" "$REPO_ROOT/.run/tt_logs"
export TT_METAL_CACHE="$REPO_ROOT/.run/tt_metal_cache"
export TT_METAL_LOGS_PATH="$REPO_ROOT/.run/tt_logs"

case "$MODE" in
  1chip)
    export TT_VISIBLE_DEVICES="$CHIP_ARG"
    export TT_MESH_GRAPH_DESC_PATH="$TT_METAL_HOME/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto"
    ;;
  2chip)
    export TT_VISIBLE_DEVICES="${2:-0,1}"
    export TT_MESH_GRAPH_DESC_PATH="$TT_METAL_HOME/tt-train/configs/mgd/bh_1_2_line_line.textproto"
    ;;
  4chip)
    unset TT_VISIBLE_DEVICES
    export TT_MESH_GRAPH_DESC_PATH="$TT_METAL_HOME/tt-train/configs/mgd/bh_qb_1_4_ring_ring.textproto"
    ;;
  4chip-default)
    unset TT_VISIBLE_DEVICES
    unset TT_MESH_GRAPH_DESC_PATH
    ;;
  *)
    echo "Usage: source scripts/tt_env.sh [1chip <id> | 2chip <id0,id1> | 4chip | 4chip-default]" >&2
    return 1 2>/dev/null || exit 1
    ;;
esac

if [ -d "$REPO_ROOT/.venv/bin" ]; then
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.venv/bin/activate"
elif [ -d "$TT_METAL_HOME/python_env/bin" ]; then
  # shellcheck disable=SC1091
  source "$TT_METAL_HOME/python_env/bin/activate"
fi

echo "[tt_env] MODE=$MODE TT_VISIBLE_DEVICES=${TT_VISIBLE_DEVICES:-all} MGD=${TT_MESH_GRAPH_DESC_PATH:-default} PY=$(command -v python)"
