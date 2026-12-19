# Architectural Decision Records (ADRs)

Modeled on the porting discipline of [`changh95/tt_rsl_rl`](https://github.com/changh95/tt_rsl_rl).

---

## ADR-0001 — Primary Training Backend: `tt-train` (`ttml`) over Hand-Written `ttnn` or `TT-XLA`
- **Status**: Accepted (Owner confirmed, 2026-12-19)
- **Context**:
  - `TT-XLA` and `tt-blacksmith` are abandoned and excluded from consideration.
  - In `changh95/tt_rsl_rl` (ADR-0001), hand-written `ttnn` forward/backward was chosen over `ttml` because `rsl_rl` targeted small ELU-MLP / GRU / CNN RL models needing exact FP32 PPO/SAC parity and `ttml` was not built on that host.
  - In `tt-lerobot`, the primary workloads are **BF16 Transformer / DiT / Vision-Language-Action (VLA) models** (`SmolVLA`, `π0.5`, `VLA-JEPA`, `FineART-VLA`) requiring SDPA, RoPE, RMSNorm, SwiGLU/GeGLU, LoRA, FSDP, gradient checkpointing, and AdamW/Muon.
  - Local `/home/ttuser/experiments/tt-metal` (`fc953f683af`, 2026-12-16) already contains Blackhole-only `tt-train` (`ttml`) with C++/Metal autograd for all core Transformer ops, `scaled_dot_product_attention_composite` (arbitrary 4D masks, GQA, unequal `S_q != S_k`), `LoraModel`, `ttml.fsdp`, `SFTTrainer`, `GRPOTrainer`, and Python `ttml.autograd.Function` for custom robotics losses/layers.
- **Decision**: Use **`tt-train` (`ttml`)** as the primary training backend for `lerobot-train`. Missing robotics-specific ops (masked Flow-Matching MSE, L1/KL, `adaRMS`, sinusoidal timestep embeddings) are implemented cleanly via `ttml.autograd.Function` (and promoted to C++/Metal only if profiling shows a bottleneck).
- **Consequences**: Requires a one-time source build of `tt-metal` with `--build-tt-train` against Python 3.12 on QuietBox 2, in exchange for immediate access to Blackhole-tuned Transformer backward kernels, LoRA, FSDP, and 4-chip DDP.

---

## ADR-0002 — First VLA Targets: `SmolVLA` (Target 1A) → `π0.5` (Target 1B)
- **Status**: Accepted (Owner confirmed VLA LoRA/Action Expert priority, 2026-12-19)
- **Context**:
  - Classic RL (`PPO`, `SAC`, `Distillation`, locomotion MLPs/RNNs/CNNs) is already solved in `changh95/tt_rsl_rl` and is explicitly out of scope for `tt-lerobot`.
  - Source audit of `lerobot/policies/smolvla/smolvlm_with_expert.py` and `lerobot/policies/pi05/modeling_pi05.py`:
    - **`SmolVLA` (~450M)**: Upstream defaults are `freeze_vision_encoder=True` and `train_expert_only=True`. Uses 16 standard Llama layers (`RMSNorm`, `SwiGLU`, `RoPE`, `GQA 15/5`, `head_dim=64`), no `adaRMS`, and alternating cross/self-attention supported directly by `ttml`'s `scaled_dot_product_attention_composite`. Fits comfortably on 1 Blackhole chip for rapid debugging and scales cleanly to 4-chip DDP.
    - **`π0.5` (~3.3B)**: Uses 18-layer PaliGemma-2B + 18-layer Gemma-300M Action Expert (`GQA 8/1`, `head_dim=256`, `GeGLU`, joint block-causal self-attention, `adaRMS` on expert, `knowledge_insulation` K/V detach). Directly connects to `changh95/tt-pi-0.5` (53 ms Blackhole TTNN megakernel) for end-to-end Blackhole training → inference.
- **Decision**: Bring up **`SmolVLA`** first (Phase 2) to validate the `LeRobotDataset` ↔ `ttml` ↔ `safetensors` ↔ `lerobot-eval` pipeline rapidly on 1 and 4 chips, then bring up **`π0.5`** (Phase 3) with 4-chip FSDP/LoRA + `adaRMS` and verify exported checkpoints directly on `changh95/tt-pi-0.5`.

---

## ADR-0003 — Upstream Isolation & Checkpoint Interoperability
- **Status**: Accepted
- **Decision**:
  - Do **not** fork or patch upstream `lerobot` (`>= 0.7.1`). All Tenstorrent training/serving code lives in `tt_lerobot/` (and `lerobot_policy_tt_*` plugins for Priority 2).
  - Every checkpoint saved by `tt-lerobot` must be written in standard Hugging Face LeRobot format (`model.safetensors`, `config.json`, `policy_preprocessor.json`, `policy_postprocessor.json`) so unmodified `lerobot-eval` and `lerobot-rollout` can load and evaluate it bit-identically.
  - Every parity test compares against unmodified PyTorch LeRobot implementations as the ground-truth oracle.

---

## ADR-0004 — QuietBox 2 Runtime Guardrails & Python 3.12 Native Build
- **Status**: Accepted
- **Context**:
  - LeRobot v0.7 requires `Python >= 3.12`, while Tenstorrent's Ubuntu 22.04 release container ships Python 3.10 and omits `ttml`.
  - QuietBox 2 runs Ubuntu 24.04.4 LTS (`Python 3.12.3`) with `Linux 7.0.0-38-generic`, `TT-KMD 2.9.0`, and 2× `p300c` boards (4 Blackhole chips in `P300_X2` ring topology).
  - Known host pitfalls:
    1. Linux 7.0 `FileHugePages` + KMD 2.9.0 `MAP_PRIVATE` RO-pin livelock (> 2 MiB) & 64-bit AMD IOMMU IOVA range hitting Blackhole PCIe NoC window → always set `TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0` and copy `safetensors` > 32 MiB out of file-backed mmaps into anonymous RAM.
    2. Single-chip `p300c` isolation triggers UMD `CUSTOM` cluster fatal error unless `TT_MESH_GRAPH_DESC_PATH` points to `p150_mesh_graph_descriptor.textproto` (never set this when opening all 4 chips).
    3. Multi-chip `ttml` on `P300_X2` (2-channel inter-chip Ethernet) requires **`tt-train/configs/mgd/bh_1_4_line_ring.textproto`** (`channels { count: 2 }`, `FABRIC_2D_TORUS_X`) rather than `bh_qb_1_4_ring_ring.textproto` (`channels { count: 4 }`, for 4× p150) to avoid channel-count fatal errors and `Fabric Router Sync: Timeout`.
- **Decision**: Build `tt-metal --build-tt-train` natively on the Ubuntu 24.04 host against Python 3.12 (`./create_venv.sh --python-version 3.12`) and centralize all device/MGD/cache env vars in `scripts/tt_env.sh`.

---

## ADR-0005 — Native HF Half-Split RoPE (`apply_hf_rope`) for `head_dim > 128` (`π0.5`)
- **Status**: Accepted (Measured on Blackhole chip 0, 2026-12-19)
- **Context**:
  - `ttml.ops.rope.rope` wraps `ttnn::experimental::rotary_embedding_llama` with `ComputeKernelConfig::precise()` (`fp32_dest_acc_en=True`), which triggers `TT_FATAL: If head_dim is > 128, fp32_dest_acc_en must be False` on `π0.5` (`head_dim=256`).
  - Additionally, `ttml.ops.rope.rope` uses interleaved channel pairs `(2i, 2i+1)`, requiring Q/K weight row/column permutation for HuggingFace checkpoints.
- **Decision**: Implement `apply_hf_rope` + `build_hf_rope_cos_sin` directly in `tt_lerobot/ops/rope.py` using tile-aligned `ttml.ops` (`slice`, `mul`, `sub`, `add`, `concat`) in HuggingFace half-split layout.
- **Consequences**:
  - Works natively for any even tile-aligned `head_dim` (including `π0.5` `head_dim=256` with full layer forward PCC `0.999938` and backward grad PCC `0.999849` vs PyTorch FP32).
  - Eliminates Q/K weight permutation at load/export time, simplifying 1:1 HuggingFace safetensors interoperability and LoRA merging.
  - Keep `unpermute_hf_qk_rows` / `ttml.ops.rope` available as an optional fast path for `head_dim <= 128` models if profiling warrants it.
