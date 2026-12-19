# Environment Specification (QuietBox 2)

Recorded: 2026-12-19 (Phase 0 preflight).

## Host Hardware & OS
| Item | Value |
| :--- | :--- |
| Hostname | `tt-quietbox` (Tenstorrent QuietBox 2) |
| OS / Kernel | Ubuntu 24.04.4 LTS, Linux `7.0.0-38-generic` |
| CPU / RAM | AMD Ryzen 7 9700X (16 logical CPUs, AMD IOMMU enabled), 249 GiB RAM |
| Storage | NVMe, 3.3 TiB available |
| Accelerators | 2× dual-ASIC Blackhole `p300c` (`/dev/tenstorrent/0..3`, 4 chips, `11×10` compute grid, `8×1` DRAM grid, `1,461,248 B` worker L1, `P300_X2` 2×2 ring mesh) |
| Kernel Driver | `TT-KMD 2.9.0` |
| Host Tools | `tt-smi 5.3.0`, `tt-umd 0.9.5`, `tt-flash 3.10.0`, `sfpi 7.61.0`, Docker `29.9.2` |
| System Python | `Python 3.12.3` (`libpython3-dev` / `python3-dev` installed) |

## Source Trees & Venv Plan
| Component | Path / Version | Status |
| :--- | :--- | :--- |
| `tt-metal` + `tt-train` | `/home/ttuser/experiments/tt-metal` @ `fc953f683af` (2026-12-16) | **Built** (`Release`, `--build-tt-train`, `--enable-ccache`, Python 3.12.3, 16.3 min) |
| Python 3.12 Venv | `/home/ttuser/experiments/tt-lerobot/.venv` (Python 3.12.3, `numpy 2.5.5`, `torch 2.11.0+cpu`, `lerobot 0.7.1`, editable `ttnn --no-deps` + `ttml.pth`/`_ttml.pth`) | **Verified** (Gate 0a & 0b PASS) |
| `lerobot` | `0.7.1` (`lerobot[dataset,training,smolvla,pi]` — unmodified upstream) | **Installed & verified** |
| `tt-lerobot` | `/home/ttuser/experiments/tt-lerobot` | Active (`phase-0-done`) |

## Verified Mesh Graph Descriptors (in `/home/ttuser/experiments/tt-metal`)
- **1-chip isolated (half-P300c)**: `tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto`
- **2-chip single-board P300c**: `tt_metal/fabric/mesh_graph_descriptors/p300_mesh_graph_descriptor.textproto` (or `tt-train/configs/mgd/bh_1_2_line_line.textproto`)
- **4-chip QuietBox 2 (`P300_X2`, `1×4` ring for `ttml` — VERIFIED)**: `tt-train/configs/mgd/bh_1_4_line_ring.textproto` (`channels { count: 2 }`, `FABRIC_2D_TORUS_X`). Note: `bh_qb_1_4_ring_ring.textproto` assumes 4× p150 (`channels { count: 4 }`) and fails on 2× p300c (`Expected 4 eth links`).
- **4-chip QuietBox 2 (`P300_X2` `2×2` default)**: `tt_metal/fabric/mesh_graph_descriptors/p300_x2_mesh_graph_descriptor.textproto`

## Mandatory Runtime Guardrails (`scripts/tt_env.sh`)
```bash
export TT_METAL_HOME=/home/ttuser/experiments/tt-metal
export TT_METAL_RUNTIME_ROOT=$TT_METAL_HOME
export TT_METAL_ARCH_NAME=blackhole
export TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0
```
- **Never** set `p150_mesh_graph_descriptor.textproto` when all 4 chips are visible.
- **Always** clone file-backed `safetensors` mmaps > 32 MiB into anonymous RAM before uploading to device on Linux 7.0 + KMD 2.9.0.
- If a crashed run leaves the Ethernet/Fabric router in a stale state (`Fabric Router Sync: Timeout`), run `tt-smi -r` to reset the boards before retrying.
