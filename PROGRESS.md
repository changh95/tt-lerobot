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
- **Phase 0 Build**: Launching `scripts/phase0_setup.sh` (`tt-metal` submodules, Ubuntu 24.04 build deps, `./build_metal.sh --build-tt-train --enable-ccache --release`, Python 3.12.3 `.venv`, Gate 0a import verification).

### Next Steps
1. Verify Phase 0 build completion & Gate 0a (`import ttnn, ttml, lerobot` + numpy 2.x round-trip).
2. Run 1-chip (`p150_mesh_graph_descriptor.textproto`) and 4-chip (`bh_qb_1_4_ring_ring.textproto`) `ttml` smoke tests to clear Gate 0.
3. Start Phase 1 (`tests/test_ops_parity.py` for SmolVLA & `π0.5` attention/expert ops).
