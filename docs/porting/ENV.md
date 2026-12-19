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
| `tt-metal` + `tt-train` | `/home/ttuser/experiments/tt-metal` @ `fc953f683af` (2026-12-16) | Cloned; submodules & `--build-tt-train` build pending Phase 0 execution |
| Python 3.12 Venv | `/home/ttuser/experiments/tt-lerobot/.venv` (system `/usr/bin/python3` 3.12.3, editable `ttnn --no-deps` + `ttml.pth`/`_ttml.pth` to avoid `tt-metal/requirements-dev.txt` `numpy<2` & `datasets<3` conflicts with LeRobot v0.7) | Pending Phase 0 (`scripts/phase0_setup.sh`) |
| `lerobot` | `>= 0.7.1` (`lerobot[dataset,training,smolvla,pi]` — unmodified upstream) | Pending Phase 0 |
| `tt-lerobot` | `/home/ttuser/experiments/tt-lerobot` (editable install `pip install -e .`) | Initialized locally |

## Verified Mesh Graph Descriptors (in `/home/ttuser/experiments/tt-metal`)
- **1-chip isolated (half-P300c)**: `tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto`
- **2-chip single-board P300c**: `tt_metal/fabric/mesh_graph_descriptors/p300_mesh_graph_descriptor.textproto` (or `tt-train/configs/mgd/bh_1_2_line_line.textproto`)
- **4-chip QuietBox 2 (`P300_X2`, `1×4` ring for `ttml`)**: `tt-train/configs/mgd/bh_qb_1_4_ring_ring.textproto`
- **4-chip QuietBox 2 (`P300_X2` default)**: `tt_metal/fabric/mesh_graph_descriptors/p300_x2_mesh_graph_descriptor.textproto`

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
