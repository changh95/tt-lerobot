# Engineering Plan: Hugging Face LeRobot on Tenstorrent Blackhole

> **Stack Policy**: Built exclusively on Tenstorrent's active native stack — **`tt-metal` / `ttnn`**, **`tt-train` (`ttml`)**, and **`vLLM TT Plugin` / `tt-inference-server`**. Abandoned/deprecated stacks (`tt-xla`, `tt-blacksmith`, `tt-torch`) are excluded.
>
> **Scope Boundary vs. [`changh95/tt_rsl_rl`](https://github.com/changh95/tt_rsl_rl)**:
> `tt_rsl_rl` already covers large-scale parallel simulation RL on Blackhole (`PPO`, `Distillation`, `SAC/FlashSAC`, `MLP`/`GRU`/`LSTM`/`CNN`, Isaac Lab & MuJoCo, up to 1.47M steps/s).
> `tt-lerobot` deliberately avoids duplicating classic RL/locomotion training and focuses on the complementary half of Physical AI: **dataset-driven Vision-Language-Action (VLA) & Transformer/DiT policy training (`lerobot-train`), Zenoh remote deployment (`lerobot-policy-server` + `RTC`), VLM-in-the-loop planning/annotation, and reward models (`Robometer`)**.

---

## Confirmed Architectural Decisions
See [`docs/porting/DECISIONS.md`](docs/porting/DECISIONS.md) for full ADRs and [`docs/porting/ENV.md`](docs/porting/ENV.md) for the exact QuietBox 2 host spec.
- **ADR-0001 (Training Backend)**: **`tt-train` (`ttml`)** is the primary training backend for `lerobot-train` (unlike `tt_rsl_rl`, which needed exact FP32 ELU-MLP/GRU/CNN ops, LeRobot VLA training is BF16 Transformer/SDPA/RoPE/SwiGLU/LoRA/FSDP/GRPO — directly aligned with `ttml`).
- **ADR-0002 (First Targets)**: **VLA LoRA & Action Expert Fine-Tuning** directly — **Target 1A: `SmolVLA` (~450M)** for fast 1-chip/4-chip bring-up, immediately followed by **Target 1B: `π0.5` (~3.3B)** to close the end-to-end Blackhole loop into [`changh95/tt-pi-0.5`](https://github.com/changh95/tt-pi-0.5) (53 ms megakernel inference).
- **ADR-0003 (Upstream Isolation)**: Keep upstream `lerobot` (`>= 0.7.1`) **unmodified**; implement all Tenstorrent training/serving code in an external package (`tt_lerobot/`) with bidirectional native LeRobot checkpoint (`model.safetensors`, `config.json`, processor JSONs) compatibility.
- **ADR-0004 (Host Guardrails)**: Native Ubuntu 24.04 + Python 3.12 build of `/home/ttuser/experiments/tt-metal` (`fc953f683af`) with `TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0` and topology-matched `TT_MESH_GRAPH_DESC_PATH` (see `scripts/tt_env.sh`).

---

## Priority 1 (Complete): `lerobot-train` on Blackhole (`tt-train` / `ttml`)

### Source-Level Op Audit (`tt-metal @ fc953f683af` vs. `SmolVLA` & `π0.5`)

| Requirement | `SmolVLA` (~450M) | `π0.5` (~3.3B) | Local `tt-train` (`ttml`) Status |
| :--- | :--- | :--- | :--- |
| **Vision Encoder** | SigLIP (`freeze_vision_encoder=True` default) | SigLIP (`freeze_vision_encoder=True` option) | Frozen forward (CPU/TTNN cached or online frozen embeddings — no ViT backward needed for v1) |
| **VLM Backbone** | SmolVLM2-500M (16 Llama layers, `RMSNorm`, `SwiGLU`, `GQA` 15/5, `head_dim=64`) | PaliGemma-2B (18 Gemma layers, `RMSNorm`, `GeGLU`, `GQA` 8/1, `head_dim=256`) | `ttml.ops`: `rmsnorm`, `swiglu`, `gelu`, `rope`, `linear`, `embedding`, `LoraModel`, `FSDP` **all present** |
| **Action Expert** | 16-layer Llama Expert (`train_expert_only=True` default), `action_time_mlp` (SiLU) | 18-layer Gemma-300M Expert with **`adaRMS`** + `knowledge_insulation` (detach VLM K/V) | `adaRMS` modulation + gated residual to be added via `ttml` ops / `ttml.autograd.Function` |
| **Attention Pattern** | Alternating **cross-attn** (`S_q=50, S_k=prefix`) & joint self-attn | Joint block-causal self-attn (`concat([prefix, suffix])`, 4D mask) | `scaled_dot_product_attention_composite` **already supports arbitrary 4D masks, GQA, unequal `S_q != S_k`, and selective frozen-K/V grad skip**; fused `sdpa_fw`/`sdpa_bw` supports `Arbitrary` mask for `(1,1,S,S)` |
| **Flow Matching Loss** | Masked per-step `F.mse_loss(u_t, v_t)` (Beta-sampled time `t`, Gaussian noise) | Masked per-step `F.mse_loss(u_t, v_t)` + optional `RTC` `prefix_mask` | `ttml.ops.loss.mse_loss` present; masked reduction + `action_is_pad` mask via `ttml.autograd.Function` / binary ops |
| **Multi-Chip Parallelism** | 1-chip (`1×1`) & 4-chip DDP (`1×4` ring) | 4-chip `P300_X2` DDP / FSDP + `RunnerType.MemoryEfficient` | `ttml.fsdp`, `ttml.parallel`, `SFTTrainer` DDP, `bh_1_4_line_ring.textproto` **all verified on hardware** |

---

### Execution Phases (Priority 1)

#### Phase 0 — Environment, Build & Hardware Smoke (`phase-0-done`)
- **Prepared scripts**: `scripts/tt_env.sh`, `scripts/phase0_setup.sh`.
- **Steps**:
  1. Initialize `tt-metal` submodules (`tracy`, `tt-cluster-descriptors`, `umd`).
  2. Install Ubuntu 24.04 build dependencies (`sudo ./install_dependencies.sh`).
  3. Build `tt-metal` + `tt-train` against Python `3.12.3` (`./build_metal.sh --build-tt-train --enable-ccache`).
  4. Create Python 3.12 venv (`./create_venv.sh --python-version 3.12`) and install `lerobot[dataset,training,smolvla,pi]` without clobbering `ttnn`/`ttml`.
  5. Run 1-chip (`p150_mesh_graph_descriptor.textproto`) and 4-chip (`bh_qb_1_4_ring_ring.textproto`) `ttml` smoke tests.
- **Exit Gate 0**:
  - `import ttnn, ttml, lerobot` succeeds in one Python 3.12 venv.
  - 1-chip and 4-chip `ttml` smoke runs converge monotonically with zero `Fabric Router Sync` timeouts and zero KMD livelocks.

#### Phase 1 — Op & Block Parity Harness (`phase-1-done`)
- Establish `docs/porting/TOLERANCES.md` and `tests/test_ops_parity.py` (host PyTorch fp32/bf16 oracle vs Blackhole `ttml` bf16):
  1. Verify `scaled_dot_product_attention_composite` & fused `sdpa` for:
     - SmolVLA geometry: `GQA (15/5)`, `head_dim=64`, unequal `S_q=50` vs `S_k=prefix_len` cross-attention, and arbitrary block-causal masks.
     - `π0.5` geometry: `GQA (8/1)`, `head_dim=256`, joint `[prefix; suffix]` block-causal mask, and detached VLM K/V (`knowledge_insulation`).
  2. Verify custom robotics primitives (`tt_lerobot/ops/`):
     - Masked `flow_matching_mse_loss` (with `action_is_pad` mask)
     - Sinusoidal timestep embedding + `action_time_mlp` (`SiLU`)
     - `GeGLU` MLP & **`adaRMS`** (adaptive RMSNorm + gated residual) for `π0.5`
     - Tile-alignment (`% 32`) sequence/feature padding & unpadding autograd wrappers
  3. Verify single Transformer Expert layer forward (PCC ≥ 0.999) + backward per-parameter gradient relative L2 error + 10-step `AdamW` trajectory vs PyTorch.
- **Exit Gate 1**: Full op & single-layer parity suite green on 1 Blackhole chip.

#### Phase 2 — Target 1A: `SmolVLA` Action Expert & VLM LoRA Fine-Tuning (`phase-2-done`)
- **Architecture (`tt_lerobot/models/smolvla_ttml.py`)**:
  - Implement `SmolVLMWithExpertTTML` matching `lerobot/policies/smolvla/smolvlm_with_expert.py` layer-for-layer (loading exact weights from `lerobot/smolvla_base` safetensors, cloning mmaps > 32 MiB into anonymous RAM per host guardrail).
  - Phase 2a (`train_expert_only=True`, upstream default): frozen Vision Encoder + frozen VLM prefix embeddings/K/V, full trainable 16-layer Action Expert + `state_proj` + `action_in_proj` + `action_out_proj` + `action_time_mlp`.
  - Phase 2b (VLM LoRA + Expert): inject `ttml.modules.LoraModel` into SmolVLM2 text layers alongside trainable Action Expert.
- **Data & Training Loop (`tt_lerobot/train/`)**:
  - Standard `LeRobotDataset` v3 (including `--dataset.streaming=true`) + unmodified `PolicyProcessorPipeline` on CPU feeding tile-aligned batches to `ttml`.
  - `Trackio` logging (loss, grad norm, LR, samples/sec, TFLOPS/MFU).
  - Bidirectional checkpoint export: write standard LeRobot `model.safetensors` + `config.json` + processor JSONs loadable by unmodified `lerobot-eval` / `lerobot-rollout`.
- **Scaling & Evaluation**:
  - 1-chip (`1×1`) and 4-chip DDP (`1×4`, `bh_qb_1_4_ring_ring.textproto`) training on a real benchmark dataset (e.g., LIBERO / SO-101 pick-place).
  - Evaluate exported checkpoint via unmodified `lerobot-eval --env.type=libero` (or CPU/sim eval) and compare loss curve & task success rate against PyTorch baseline.
- **Exit Gate 2**:
  - Loss matches PyTorch BF16 baseline; exported checkpoint loads cleanly in unmodified LeRobot and reproduces fine-tuned task success rate; 4-chip DDP scaling measured and documented.

#### Phase 3 — Target 1B: `π0.5` Action Expert + PaliGemma LoRA on 4-Chip QuietBox 2 (`phase-3-done`)
- **Architecture (`tt_lerobot/models/pi05_ttml.py`)**:
  - Implement `PaliGemmaWithExpertTTML` matching `lerobot/policies/pi05/modeling_pi05.py`:
    - 18-layer PaliGemma-2B text backbone (`GQA 8/1`, `head_dim=256`, `GeGLU`, `ttml.modules.LoraModel`).
    - 18-layer Gemma-300M Action Expert with **`adaRMS`** conditioning, `knowledge_insulation` (detached VLM K/V), and optional `RTC` training-time `prefix_mask`.
    - Frozen SigLIP vision encoder (pre-extracted or online frozen forward embeddings).
  - Enable 4-chip `P300_X2` **FSDP / DDP** (`ttml.fsdp`) + activation checkpointing (`RunnerType.MemoryEfficient`).
- **Closed-Loop Blackhole Payoff**:
  - Export fine-tuned `π0.5` weights in exact `lerobot/pi05_base` layout (with LoRA merged into base weights).
  - Load directly into unmodified LeRobot **and** into [`changh95/tt-pi-0.5`](https://github.com/changh95/tt-pi-0.5) (53 ms Blackhole TTNN megakernel) to demonstrate **100% Blackhole Fine-Tune → Blackhole Inference** on LIBERO / real robot tasks.
- **Exit Gate 3**:
  - Fine-tuned `π0.5` checkpoint shows verified task success gain on LIBERO (or target robot dataset) when served on Blackhole, with 4-chip memory, throughput, and accuracy documented.

#### Phase 4 — Generalized `tt-lerobot-train` Extensions (Post-VLA Bring-Up)
Once Phases 0–3 prove the `ttml` ↔ `LeRobotDataset` trainer core, extend cleanly to:
- **System 2 + System 1 Joint Text+Action VLAs** (`FineART-VLA`, `EO-1`, `Wall-OSS-0.5`, `G0.5` — combining `cross_entropy_loss` on `lerobot-annotate` chat recipes + `flow_matching_mse_loss` on actions).
- **VLA RL Post-Training (`GRPO`)**: bridge `ttml.trainers.grpo_trainer` with `lerobot-env-server` / `Robometer` rewards.
- **Lightweight Transformer/DiT Policies** (`ACT`, `Multitask DiT`, RA-BC weighted training).

---

## Priority 2 (Complete): `ttnn` `lerobot-policy-server` (Zenoh) + `RTC (trained)`
- Wrap `ttnn`/`ttml` VLA & imitation engines (`π0.5` 53.5 ms megakernel, `π0.5`/`π0`/`SmolVLA`/`ACT`/`Diffusion`/`VQ-BeT`/`MultiTaskDiT`) behind `attach_tt_inference` for `tt-lerobot-policy-server` and `tt-lerobot-rollout`.
- Support `mode=chunk` (`chunk_merge=aligned`) and **`mode=rtc_trained`** (forward-only hard-prefix conditioning).
- Validated loopback, `SimRobot` (`--robot.type=sim`), and 4-chip multi-robot serving (`tt-lerobot-cluster`).

## Priority 3 (Complete): 4-Chip System 2 (VLM Planner) + System 1 (VLA) & `lerobot-annotate`
- **Offline**: `lerobot-annotate` verified against `tt-lerobot-vlm-server` (`Qwen3-VL-4B-Instruct`, 1-chip `46.9 tok/s` & 2-chip TP `58.7 tok/s`) with 100% `StagingValidator` pass rate.
- **Online**: Board-partitioned QuietBox 2 — **Board A (Chips 2–3, `1×2` TP `FABRIC_1D`)** serving `tt-lerobot-vlm-server` + **Board B (Chips 0–1)** serving Zenoh `tt-lerobot-policy-server` — driving unmodified `lerobot-rollout --interactive=true` (`/vqa`, `/autosteer`, `/subtask`).

## Priority 4 (Complete): `Robometer-4B` & `TOPReward` (`tt-lerobot-score`) in `ttnn`
- Ported `lerobot/Robometer-4B` (`14.9×` vs CPU) and `TOPReward` (`10.0×` vs CPU) atop Blackhole `ttnn` Qwen3-VL prefill with 4-chip episode-parallel `tt-lerobot-score` (`47.78 frames/s`), closed-loop RABC training, and 2-chip Blackhole `Robometer-4B + GRPO` post-training (`tt-lerobot-grpo`).

## Priority 5 (Complete — `feature-complete-v1`): Upstream-Identical CLI & Full Policy Parity
- **FC-1**: Upstream-identical `tt-lerobot-train` (`@parser.wrap()` over `TrainPipelineConfig`) with EMA (`constant`/`warmup`/`power`), `image_transforms`, `exclude_episodes`, `eval_split` val loss, `env_eval_freq` + `best_model/`, `save_checkpoint_to_hub`, and bit-exact 4-chip FSDP resume (`step3_diff = 0.0`).
- **FC-2**: Upstream-identical `tt-lerobot-eval` (`EvalPipelineConfig` + `--eval.recording` + temporal ensemble), `tt-lerobot-rollout` (local Blackhole `SimRobot`/real + Zenoh), `tt-lerobot-record`, `tt-lerobot-info` (zero-UMD), `tt-lerobot-train-pi0`, `tt-lerobot-train-joint`, 2-chip `tt-lerobot-grpo` (`Robometer-4B`), and 2-chip TP `tt-lerobot-cluster`.
- **FC-3**: Native Blackhole `VQBeTPolicy` (`VQBeTTTML`, `0.99997` PCC) & `MultiTaskDiTPolicy` (`MultiTaskDiTTTML`, Diffusion & Flow Matching `0.99999` PCC) + inference engines.
- **FC-4**: GitHub Actions CPU CI (`.github/workflows/ci.yml`), ADR/doc sync, and ASD-STE100 `README.md` completeness matrix.
