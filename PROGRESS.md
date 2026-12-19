# Progress Log

---

## 2026-12-19 — Project Bootstrap & Phase 0 Host Audit

### Completed
- **Repository Initialized**: Created `tt-lerobot` repository structure with master [`PLAN.md`](PLAN.md), [`README.md`](README.md), and `.gitignore`.
- **Host & Hardware Verification (`tt-quietbox`)**:
  - OS / CPU / RAM: Ubuntu 24.04.4 LTS (`Linux 7.0.0-38-generic`), AMD Ryzen 7 9700X (16 threads), 249 GiB RAM, 3.3 TB free NVMe.
  - Python: `3.12.3` (satisfies LeRobot v0.7 `requires-python >= 3.12`).
  - Accelerators: 4× Blackhole chips (`/dev/tenstorrent/0..3`, 2× `p300c` boards), `TT-KMD 2.9.0`, `tt-smi 5.3.0`, `tt-umd 0.9.5`, `sfpi 7.61.0` installed, Docker `29.9.2` available.
  - Confirmed `tt-smi -s` healthy across devices.
- **Local `tt-metal` & `tt-train` (`ttml`) Audit**:
  - Located existing `tt-metal` checkout at `/home/ttuser/experiments/tt-metal` (`fc953f683af`, 2026-12-16).
  - Verified `tt-train` is Blackhole-only and already includes Python nanobind (`_ttml`), `ttml.autograd.Function`, `ttml.modules.lora`, `ttml.fsdp`, `ttml.trainers.SFTTrainer`, `ttml.distributed_checkpointing` (`_safetensors.py`), `mse_loss`/`cross_entropy_loss`/`nll_loss`, `conv3d`, `sdpa`, `rope`, `rmsnorm`/`layernorm`, `swiglu`, `AdamW`/`SGD`/`Muon`, and `qwen3`/`llama`/`nanogpt` reference models.
  - Confirmed `tt-metal` is not built yet (`build/` and `python_env/` absent; submodules `tracy`, `tt-cluster-descriptors`, `umd` not yet initialized; `cmake` not yet installed on host).
  - Confirmed `create_venv.sh` supports `--python-version 3.12` and `build_metal.sh` binds against `command -v python3` (`3.12.3`).

### Blockers / Pending Setup
- **GitHub Push Auth**: Remote `https://github.com/changh95/tt-lerobot.git` is reachable (empty repo), but no SSH key, `gh` CLI auth, or GitHub token is configured on this host yet. Initial commit is ready locally and awaiting GitHub credentials to push.

### Next Steps (Phase 0)
1. Push initial `PLAN.md`, `PROGRESS.md`, `README.md` to `https://github.com/changh95/tt-lerobot.git`.
2. Initialize `tt-metal` submodules, run `sudo ./install_dependencies.sh`, and build `tt-metal` with `--build-tt-train --enable-ccache` against Python 3.12.
3. Create Python 3.12 venv with `ttnn`, `ttml`, and `lerobot[dataset,training,pusht]`.
4. Run `ttml` 1-chip & 4-chip (`P300_X2`) smoke tests to clear Gate 0.
