# Engineering Plan: Hugging Face LeRobot on Tenstorrent Blackhole

> **Stack Constraint**: Built exclusively on Tenstorrent's active native stack — `tt-metal` / `ttnn`, `tt-train` (`ttml`), and `vLLM TT Plugin` / `tt-inference-server`. Deprecated/abandoned stacks (`tt-xla`, `tt-blacksmith`, `tt-torch`) are explicitly excluded.

---

## Host & Hardware Baseline (QuietBox 2)
- **Host**: AMD Ryzen 7 9700X (16 threads), 249 GiB RAM, 3.3 TB NVMe, Ubuntu 24.04.4 LTS, Linux `7.0.0-38-generic`, Python `3.12.3` (matches LeRobot v0.7 `requires-python >= 3.12`).
- **Accelerators**: 2× dual-ASIC Blackhole `p300c` (`/dev/tenstorrent/0..3`, 4 chips, `11×10` compute grid, `1.46 MiB` worker L1, `P300_X2` 2×2 ring fabric).
- **Driver / Local Repo**: `TT-KMD 2.9.0`, `tt-metal` cloned at `fc953f683af` (2026-12-16, includes Blackhole-only `tt-train` / `ttml`).
- **Mandatory Host Guardrails**:
  1. Set `TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0` (mitigates Linux 7.0 `FileHugePages` + KMD 2.9.0 `MAP_PRIVATE` RO-pin livelock and 64-bit AMD IOMMU IOVA range hitting PCIe NoC window; clone `safetensors` > 32 MiB into anonymous RAM before device upload).
  2. Set `TT_MESH_GRAPH_DESC_PATH` carefully per topology:
     - **1-chip isolated run**: `p150_mesh_graph_descriptor.textproto`
     - **4-chip (`P300_X2`) run**: do **not** set the 1-chip descriptor; supply the `p300x2` / 4-chip MGD required by `ttml` to avoid `Fabric Router Sync: Timeout`.

---

## Priority 1 (Current Focus): `lerobot-train` on Blackhole (`tt-train` / `ttml`)

### Goal
Bring end-to-end robotics policy training to Tenstorrent Blackhole by keeping LeRobot's data stack (`LeRobotDataset` v3 streaming / LanceDB, `PolicyProcessorPipeline`, `Trackio` logging, standard `safetensors` + `config.json` checkpoint format) on the host while executing forward, backward, optimizer, and multi-chip DDP/FSDP steps on Blackhole via `tt-train` (`ttml`).

### Audited `ttml` Capabilities (`tt-metal @ fc953f683af`)
Already available in C++/Metal + Python nanobind (`_ttml`):
- **Autograd & Extensibility**: Full C++ autograd + Python `ttml.autograd.Function` (allows implementing any missing op such as L1/Huber loss, sinusoidal timestep embeddings, or AdaLN in Python on top of `ttnn` primitives).
- **Core Ops**: `linear`, `matmul_op`, `embedding`, `layernorm`, `rmsnorm`, `gated_rmsnorm`, `scaled_dot_product_attention`, `ring_attention_sdpa`, `rope`, `heads_creation`/`split_heads`/`heads_fusion`, `swiglu`/`swiglu_packed`, `gelu`, `silu`, `relu`, `exp`, `clip`, `mean`, `log_softmax`, `binary.{add,sub,mul,div,min,max}`, `reshape`, `concat`, `slice`, `dropout`, `conv3d` (dense autograd; supports `D=1` for patch/2D conv if needed), `rand`, `randn`.
- **Losses**: `mse_loss`, `cross_entropy_loss`, `nll_loss` (L1 / Smooth-L1 / masked flow-matching MSE to be added via `ttml.autograd.Function`).
- **Training Infrastructure**: `AdamW`, `SGD`, `Muon`, `clip_grad_norm`, cosine/linear/sequential LR schedulers, `LoraConfig`/`LoraModel` (supports `LinearLayer`, `ColumnParallelLinear`, `RowParallelLinear`), `SFTTrainer`, `ttml.fsdp`, `ttml.parallel`, `ttml.sharding`, `ttml.distributed_checkpointing` (`_safetensors.py`).
- **Reference Architectures in `ttml.models`**: `llama`, `qwen3`, `nanogpt`, `deepseek`, `minimax_m3`.

### Execution Phases

#### Phase 0: Build `tt-metal` + `tt-train` (`ttml`) & LeRobot Python 3.12 Environment
1. Install build prerequisites on Ubuntu 24.04 (`sudo ./install_dependencies.sh` in `/home/ttuser/experiments/tt-metal`) and initialize submodules (`git submodule update --init --recursive`).
2. Build `tt-metal` with `--build-tt-train` targeting Python 3.12 (`./build_metal.sh --build-tt-train --enable-ccache`).
3. Create unified Python 3.12 virtual environment (`./create_venv.sh --python-version 3.12`) and install `lerobot[dataset,training,pusht]` (without letting pip overwrite `ttnn`/`ttml`).
4. **Gate 0**:
   - `python -c "import ttnn, ttml, lerobot; print('OK')"` passes cleanly.
   - `ttml` 1-chip and 4-chip (`[1, 4]` DDP on `P300_X2`) smoke tests converge monotonically with zero `Fabric Router Sync` timeouts.

#### Phase 1: Op Parity & Building-Block Verification Suite
Before wiring full policies, verify every op needed for robotics policies on Blackhole (`bf16`) against PyTorch `fp32`/`bf16` reference:
1. Implement missing robotics primitives using `ttml.autograd.Function` (or C++ if perf-critical):
   - Masked `l1_loss` / `smooth_l1_loss` (needed for ACT action reconstruction & padded episode tails)
   - Masked `mse_loss` (needed for Diffusion / Flow-Matching velocity matching with `action_is_pad`)
   - KL divergence loss (for ACT CVAE latent posterior vs standard normal prior)
   - Sinusoidal positional & diffusion/flow timestep embeddings + AdaLN-Zero modulation (for DiT / Flow-Matching Action Expert)
   - `transpose` / permutation helpers where needed for `(B, T, D)` ↔ `(B, 1, T, D)` tile alignment (`% 32` padding/unpadding utilities)
2. Build `tests/test_ops_parity.py`: forward PCC ≥ 0.999 and backward gradient relative L2 error check against PyTorch for every op and composite Transformer Encoder/Decoder block.
3. **Gate 1**: All op & block forward/backward parity tests pass on Blackhole.

#### Phase 2: Track A — End-to-End Policy Training & Simulation Eval (`ACT` / `DiT` on `lerobot/pusht`)
Validate the entire `LeRobotDataset` → `ttml` → `safetensors` → `lerobot-eval` loop on a fast, reproducible robotics benchmark before scaling to billion-parameter VLAs:
1. **Data & Processor Bridge (`tt_lerobot/train/data_bridge.py`)**:
   - Wrap standard `LeRobotDataset` + PyTorch `DataLoader` + `PolicyProcessorPipeline` (stats normalization on host CPU).
   - Pack batches into tile-aligned 4D `ttml` tensors (`[B, 1, S, D]`, with mesh sharding mapper for 4-chip DDP).
2. **Policy Implementation (`tt_lerobot/models/act_ttml.py` & `dit_flow_ttml.py`)**:
   - Start with state/keypoint **ACT** (CVAE Encoder + Transformer Encoder-Decoder + L1 + KL loss) or **Flow-Matching DiT** on `lerobot/pusht_keypoints` (fast iteration, zero vision-backbone ambiguity).
   - Add frozen-backbone image support: host/TTNN ResNet18 or SigLIP feature extraction (precomputed or online frozen forward) feeding the `ttml` Transformer policy on `lerobot/pusht` (RGB).
3. **Trainer & CLI (`tt-lerobot-train`)**:
   - Mirror `lerobot-train` CLI conventions (`--dataset.repo_id`, `--policy.type`, `--steps`, `--batch_size`, `--output_dir`, `--mesh_shape`).
   - Log step loss, grad norm, LR, samples/sec to `Trackio`.
   - Export checkpoints directly into **native LeRobot format** (`model.safetensors`, `config.json`, `policy_preprocessor.json`, `policy_postprocessor.json`) so standard `lerobot-eval` loads them without modification.
4. **Gate 2**:
   - Loss curve matches PyTorch reference within BF16 tolerance.
   - Exported checkpoint evaluated via standard `lerobot-eval --env.type=pusht` matches PyTorch baseline success rate.
   - 4-chip DDP (`mesh=[1, 4]`) scaling benchmarked (target ≥ 80% scaling efficiency vs 1 chip).

#### Phase 3: Track B — VLA Action Expert & LoRA Fine-Tuning on 4-Chip QuietBox 2
Scale from small policies to real Vision-Language-Action fine-tuning:
1. **Target Architecture**: `SmolVLA` (~450M) first, then **`π0.5` / `VLA-JEPA` Action Expert + VLM LoRA** (`Gemma-300M` / `Qwen3` / DiT flow-matching head — matches existing `ttml.models.{llama,qwen3}` & `ttml.modules.lora` blocks directly).
2. **Training Strategy**:
   - Keep Vision Encoder frozen (pre-extracted or `ttnn` forward-only embeddings) to avoid unsupported Conv/ViT backward bottlenecks.
   - Apply `ttml.modules.LoraModel` to the VLM language backbone (`q_proj`, `k_proj`, `v_proj`, `o_proj`, etc.) + full trainable weights on the Flow-Matching Action Expert.
   - Enable 4-chip DDP / FSDP (`ttml.fsdp`) + gradient checkpointing (`RunnerType.MemoryEfficient`) + BF16/FP32 master weight hygiene.
3. **Checkpoint Export & Closed-Loop Verification**:
   - Merge LoRA weights (or export PEFT adapter) + Action Expert weights into standard LeRobot checkpoint layout.
   - Validate on a downstream dataset (e.g., LIBERO / SO-101) via `lerobot-eval` (and later directly on Priority 2's `ttnn` `lerobot-policy-server`).
4. **Gate 3**:
   - Measurable task success improvement after fine-tuning on Blackhole 4-chip vs base/untrained checkpoint, with full throughput & scaling numbers documented.

---

## Priority 2 (Planned): `ttnn` `lerobot-policy-server` (Zenoh) + `RTC (trained)`
1. Wrap existing/new `ttnn` VLA inference engines (`π0.5`, `VLA-JEPA`, and checkpoints produced by Priority 1) as `lerobot_policy_tt_*` plugins compatible with `lerobot-policy-server` (`lerobot.remote_inference`, Zenoh protocol).
2. Support `mode=chunk` (`chunk_merge=aligned`) and **`mode=rtc_trained`** (hard-prefix action conditioning in forward-only `ttnn` / Metal trace).
3. Validate loopback (`tests/remote_inference/test_library_client.py`), `lerobot-env-server` sim robot (`--robot.type=sim`), 4-chip multi-robot serving (`--deployment=arm-0..3`), and real hardware latency/starvation metrics.

## Priority 3 (Planned): 4-Chip System 2 (VLM Planner) + System 1 (VLA) & `lerobot-annotate`
1. **Offline Annotation**: Connect `lerobot-annotate` to `tt-inference-server` serving `Qwen3.6-27B` / `Qwen3-VL` on QuietBox 2 (`P300X2`), with `--vlm.chat_template_kwargs='{"enable_thinking": false}'`, verifying 100% `StagingValidator` pass rate on LeRobot v3 datasets.
2. **Online Interactive Rollout**: Partition QuietBox 2 physically by board — **Board A (chips 0–1)** running `vLLM TT Plugin` as external VLM planner (`--planner.api_base`), **Board B (chips 2–3)** running Priority 2's `ttnn` `lerobot-policy-server` — driving `lerobot-rollout --interactive=true` (`/vqa`, `/autosteer`, `/subtask`, `dagger`/`sentry`).

## Priority 4 (Planned): `Robometer-4B` (`lerobot-score`) in `ttnn`
1. Port `lerobot/Robometer-4B` (`Qwen3-VL-4B-Instruct` prefill-only backbone, resized vocab `151674`, hidden-state gather at `<|prog_token|>`, 10-bin `progress_head` + `success_head`) on top of `tt-metal`'s existing `Qwen3-VL` TTNN blocks.
2. Integrate as a `PreTrainedRewardModel` backend for `lerobot-score` with 4-chip episode-parallel sharding (target PCC ≥ 0.995 vs PyTorch, end-to-end RA-BC `sample_weighting.type=rabc` compatibility).
3. Optional: add zero-shot `TOPReward` via direct TTNN next-token logits (bypassing `vLLM TT Plugin`'s current lack of `prompt logprobs`).
