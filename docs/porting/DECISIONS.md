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

---

## ADR-0006 — Hybrid Host-Encoder + Blackhole-Backbone Exact Autograd (`ACT`, `Diffusion`, `VQ-BeT`, `MultiTaskDiT`)
- **Status**: Accepted (Verified ≥ 0.999 grad PCC across all 4 policies on QuietBox 2, 2026-12-22)
- **Context**: Classical visuomotor policies combine small 2D CNN/CLIP image encoders (and in VQ-BeT, ResidualVQ codebooks) with deep Transformer or 1D Conditional U-Net action backbones.
- **Decision**: Execute the heavy Transformer / 1D U-Net / Causal GPT / DiT backbone natively in Blackhole `ttml`, mark the uploaded feature/conditioning boundary tensor `requires_grad=True`, and after Blackhole `loss.backward()` pull the exact boundary gradient back to host PyTorch (`d_cam_features`, `d_global_cond`, `d_input_tokens`, `d_cond_vec`) to step the vision encoder / VQ-BeT head synchronously (averaging across DP shards on 4-chip DDP).
- **Consequences**: Achieves `0.9985–0.99998` end-to-end gradient PCC vs PyTorch FP32 while training ResNet18/CLIP encoders end-to-end (raising PushT ACT closed-loop success 7× from `5%` to `35%`).

---

## ADR-0007 — Topology-Agnostic Checkpointing & 4-Chip FSDP Exact Resume
- **Status**: Accepted (Verified bit-exact `step3_diff = 0.0`, `step4_diff = 0.0` on 4-chip QuietBox 2, 2026-12-22)
- **Context**: `ttml.fsdp.fully_shard` shards linear weights across the `fsdp` mesh axis, and `ttml.optimizers.AdamW` maintains equally sharded `exp_avg` / `exp_avg_sq` moment tensors.
- **Decision**: Inspect `ttml.fsdp._get_placements(tensor)` inside `_read_replicated_param` / `_write_replicated_param` in `tt_lerobot/train/train_utils.py` to automatically compose sharded tensors along their shard dim on save and redistribute via `ttnn.ShardTensorToMesh` on load.
- **Consequences**: A single portable `training_state.safetensors` format supports exact save/resume across 1-chip, 4-chip DDP, and 4-chip FSDP (including weights, AdamW moments, float32 EMA shadows, and RNGs).

---

## ADR-0008 — Upstream-Identical `@parser.wrap()` CLI Layer with Legacy Flag Fallback
- **Status**: Accepted (2026-12-22)
- **Context**: To enable clean upstream contribution into `huggingface/lerobot`, users must be able to run `tt-lerobot-train`, `tt-lerobot-eval`, `tt-lerobot-rollout`, `tt-lerobot-record`, and `tt-lerobot-info` with exact upstream `TrainPipelineConfig`, `EvalPipelineConfig`, `RolloutConfig`, and `RecordConfig` flags and YAML configs.
- **Decision**: Wrap unmodified upstream `draccus` dataclasses via `@parser.wrap()` (without `from __future__ import annotations` on wrapper modules so `draccus` resolves annotations natively), while inspecting `sys.argv` only when legacy `tt-lerobot` flags are passed so existing scripts remain backward compatible.

---

## ADR-0009 — Pluggable `changh95/tt-pi-0.5` Megakernel Auto-Routing & RTC Fail-Fast
- **Status**: Accepted (2026-12-22)
- **Decision**: Default `engine="auto"` in `resolve_effective_engine` selects the 53.5 ms `changh95/tt-pi-0.5` Metal-trace megakernel for `pi05` chunk-mode inference when present and falls back to Blackhole `ttml` for `rtc_trained` or all other policies. Explicit `engine="megakernel"` + `rtc_trained` without a fallback fails fast with an actionable error.

---

## ADR-0010 — Board-Partitioned QuietBox 2 Serving (2-Chip TP VLM + Isolated 1-Chip System 1)
- **Status**: Accepted (Verified `58.7 tok/s` Board A + live Board B Zenoh PolicyServer, 2026-12-22)
- **Decision**: On QuietBox 2 (`2× p300c`), pair Chips `[2, 3]` (Board A, `bh_1_2_line_line.textproto`, `FABRIC_1D`) for 2-chip TP `Qwen3-VL-4B-Instruct` while dedicating Chips `0` and `1` (Board B, `p150_mesh_graph_descriptor.textproto`) to independent 1-chip Zenoh PolicyServers or isolated 2-chip `Policy (Chip 0) + Robometer-4B (Chip 1)` GRPO RL loops.
- **Consequences**: Prevents UMD chip-ownership collisions while maximizing both System 2 VLM decode throughput and System 1 control latency.

---

## ADR-0011 — Zero-UMD Pure-CPU Import Isolation for CI & Diagnostics
- **Status**: Accepted (Verified 9/9 CPU unit tests in `3.8 s` with zero UMD init, 2026-12-22)
- **Decision**: Keep all `ttml`/`ttnn` imports lazy inside functions or `__getattr__` package loaders (`models/__init__.py`, `train/__init__.py`, `serve/__init__.py`, `eval_cli.py`, `rollout_cli.py`, `info_cli.py`).
- **Consequences**: `tt-lerobot-info` and `pytest -m "not tt"` run safely on CPU-only GitHub Actions runners and on busy Blackhole hosts without touching `/dev/tenstorrent/*`.

---

## ADR-0012 — On-Device Blackhole `RTC mode="guided"` via Frozen-Weight VJP
- **Status**: Accepted (Verified `0.999961` PCC on SmolVLA, `0.998167` PCC on 3.3B `π0.5`, 2026-12-22)
- **Context**: Real-Time Chunking `mode="guided"` requires the Vector-Jacobian Product $\nabla_{x_t}\langle v_t(x_t), \text{err}\rangle$ at every Euler denoising step.
- **Decision**: Freeze all model weights (`requires_grad=False`) inside `TTSmolVLAInferenceEngine`, `TTPI0InferenceEngine`, and `TTPI05InferenceEngine`, set `x_t.set_requires_grad(True)` before the KV-cached Action Expert forward pass on Blackhole `ttml`, and compute the exact VJP via `mean(v_t * err).backward(False)` -> `x_t.get_grad() * numel`.
- **Consequences**: Zero weight-gradient DRAM overhead, full on-device Blackhole guidance, and avoids upstream `lerobot==0.7.1`'s `RTCProcessor.denoise_step` bug where `requires_grad_(True)` is called too late.
