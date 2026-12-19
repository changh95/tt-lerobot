# Progress Log

---

## 2026-12-19 — Project Bootstrap, `tt_rsl_rl` Audit & Phase 0 Preparation

### Completed
- **Repository & Documentation Structure**:
  - Initialized `tt-lerobot` with [`PLAN.md`](PLAN.md), [`PROGRESS.md`](PROGRESS.md), [`README.md`](README.md), [`docs/porting/DECISIONS.md`](docs/porting/DECISIONS.md), and [`docs/porting/ENV.md`](docs/porting/ENV.md) following [`changh95/tt_rsl_rl`](https://github.com/changh95/tt_rsl_rl)'s ADR & phase-gated porting discipline.
  - Defined explicit scope separation from `changh95/tt_rsl_rl` (no classic PPO/SAC/locomotion duplication; focus on VLA/Transformer/DiT training, Zenoh remote serving + RTC, VLM planner/annotation, and `Robometer-4B`).
- **Owner Decisions Locked**:
  - **ADR-0001**: Primary `lerobot-train` backend = **`tt-train` (`ttml`)** (excluding abandoned `tt-xla` / `tt-blacksmith`).
  - **ADR-0002**: First targets = **VLA LoRA & Action Expert fine-tuning** directly (**Target 1A: `SmolVLA` ~450M** → **Target 1B: `π0.5` ~3.3B**, connecting into `changh95/tt-pi-0.5` 53 ms megakernel).
- **Host & Source-Level Audits**:
  - Verified QuietBox 2 hardware: 4× Blackhole (`2× p300c`, `/dev/tenstorrent/0..3`), `TT-KMD 2.9.0`, `Ubuntu 24.04.4 LTS` (`Linux 7.0.0-38-generic`), `Python 3.12.3`, 16 threads, 249 GiB RAM, 3.3 TiB NVMe.
  - Audited `/home/ttuser/experiments/tt-metal` (`fc953f683af`, 2026-12-16):
    - Verified `tt-train` is Blackhole-only and provides `ttml.autograd.Function`, `LoraModel`, `ttml.fsdp`, `SFTTrainer`, `GRPOTrainer`, `mse_loss`/`cross_entropy_loss`, `rmsnorm`/`layernorm`, `swiglu`/`gelu`, `rope`, `conv3d`, `AdamW`/`Muon`.
    - Verified `scaled_dot_product_attention_composite` in `tt-train/sources/ttml/ops/scaled_dot_product_attention.cpp` **already supports arbitrary 4D masks, GQA, unequal `S_q != S_k` (SmolVLA cross-attention), and selective K/V grad skip (frozen VLM / `π0.5` knowledge insulation)**.
    - Located QuietBox 2 mesh graph descriptors: `p150_mesh_graph_descriptor.textproto` (1-chip), `bh_1_2_line_line.textproto` (2-chip), `bh_qb_1_4_ring_ring.textproto` & `p300_x2_mesh_graph_descriptor.textproto` (4-chip).
  - Audited upstream LeRobot v0.7 `modeling_smolvla.py`, `smolvlm_with_expert.py`, and `modeling_pi05.py` to map exact op requirements.
- **Phase 0 Scripts Prepared**:
  - Added `scripts/tt_env.sh` (QuietBox 2 KMD 2.9.0 / Linux 7.0 / MGD topology selector) and `scripts/phase0_setup.sh` (submodules, Ubuntu 24.04 deps, `--build-tt-train`, Python 3.12 venv, LeRobot install).

- **GitHub Push**: Configured `gh auth setup-git` and pushed initial `PLAN.md`, `PROGRESS.md`, `docs/porting/{DECISIONS,ENV}.md`, and Phase 0 scripts to [`https://github.com/changh95/tt-lerobot`](https://github.com/changh95/tt-lerobot).
- **Venv Conflict Prevention**: Audited `tt-metal/tt_metal/python_env/requirements-dev.txt` (`numpy<2`, `datasets<3`, `transformers==5.12.1`) vs LeRobot v0.7 (`numpy>=2`, `datasets>=4.8`, `transformers>=5.22`) and confirmed `_ttml` uses `nanobind STABLE_ABI`. Updated `scripts/phase0_setup.sh` to create a clean dedicated Python 3.12.3 `.venv` with `torch==2.11.0+cpu`, `lerobot[dataset,training,smolvla,pi]`, and `--no-deps` editable `ttnn` + `ttml.pth`/`_ttml.pth`.

### In Progress
- Moving to **Phase 1** (`tests/test_ops_parity.py` + `tt_lerobot/ops/`).

## 2026-12-19 — Phase 0 Complete (`phase-0-done`)

### Completed
- **Build (`scripts/phase0_setup.sh`)**: Built `/home/ttuser/experiments/tt-metal` (`fc953f683af`) with `--build-tt-train --enable-ccache --release` against Ubuntu 24.04 system Python `3.12.3` in **16.3 min** (exit code `0`).
- **Unified Python 3.12.3 Environment (`.venv`)**:
  - Verified `numpy 2.5.5`, `torch 2.11.0+cpu`, `lerobot 0.7.1`, `ttnn` (editable `--no-deps`), and `ttml` (`_ttml.abi3.so` via `.pth`) coexist cleanly in one process with zero dependency conflicts.
- **Gate 0b Hardware Smoke Tests (`tests/test_phase0_smoke.py`)**:
  - **1-chip (`p150_mesh_graph_descriptor.textproto`, chip 0)**:
    - NumPy 2.5.5 ↔ `ttml` BF16 round-trip verified (`max_abs_err=0.01411`).
    - 30-step `TinyMLP` (`RMSNorm` + `SiLU` + `mse_loss` + `AdamW`) converged cleanly (`loss: 1.703125 -> 0.197266`, 9.34 s incl. cold JIT).
  - **4-chip DDP (`bh_1_4_line_ring.textproto`, `FABRIC_2D_TORUS_X`, all 4 `p300c` chips)**:
    - Discovered `bh_qb_1_4_ring_ring.textproto` expects 4 Ethernet links (for 4× p150) and fails on 2× p300c (`Expected 4 eth links`); switched `scripts/tt_env.sh 4chip` to `bh_1_4_line_ring.textproto` (`channels { count: 2 }`).
    - 20-step `1×4` DDP training (`ttml.sync_gradients` + `AdamW`) converged cleanly (`mean_loss: 1.738281 -> 0.282227`, 9.84 s incl. cold CCL JIT) with **bit-identical parameters across all 4 chips** (`max_diff=0.0`).

### Next Steps (Phase 1)
1. Scaffold `tt_lerobot` package (`pyproject.toml`, `tt_lerobot/ops/`, `docs/porting/TOLERANCES.md`).
2. Implement missing robotics ops via `ttml` / `ttml.autograd.Function`: masked Flow-Matching MSE, sinusoidal timestep embedding + `action_time_mlp`, `GeGLU`, and `π0.5` `adaRMS` + gated residual.
3. Build and run `tests/test_ops_parity.py` verifying forward PCC & backward gradient L2 parity vs PyTorch for SmolVLA (`GQA 15/5, head_dim=64`, unequal `S_q != S_k` cross-attn) and `π0.5` (`GQA 8/1, head_dim=256`, joint block-causal mask, `knowledge_insulation` detached K/V) + single Expert Transformer layer.
