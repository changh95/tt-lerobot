# tt-lerobot

Tenstorrent Blackhole backend for Hugging Face [LeRobot](https://github.com/huggingface/lerobot) (v0.7+).
Built on `tt-metal` (`ttnn`) and `tt-train` (`ttml`).
Exports native LeRobot checkpoints that load in unmodified `lerobot` tools.

---

## Feature Completeness vs Upstream LeRobot v0.7.1

Pure CPU/IO tools (`lerobot-calibrate`, `lerobot-teleoperate`, `lerobot-find-port`, `lerobot-find-cameras`, `lerobot-setup-motors`, `lerobot-dataset-viz`, `lerobot-edit-dataset`, `lerobot-replay`, `lerobot-env-server`) run unmodified on CPU.
The matrix below tracks neural compute features accelerated on Tenstorrent Blackhole.

### 1. Compute CLIs

| Upstream CLI | Blackhole CLI | Upstream Interface Match | Status |
| :--- | :--- | :---: | :---: |
| `lerobot-train` | `tt-lerobot-train` | Exact `TrainPipelineConfig` (`--policy.type`, `--dataset.*`, ...) | In Progress |
| `lerobot-eval` | `tt-lerobot-eval` | Exact `EvalPipelineConfig` (`--policy.path`, `--env.*`, `--eval.*`) | In Progress |
| `lerobot-policy-server` | `tt-lerobot-policy-server` | Exact `ServerConfig` (`--config_path`, Zenoh + RTC + 53 ms megakernel) | Done |
| `lerobot-rollout` | `lerobot-rollout` (Zenoh) / `tt-lerobot-rollout` (local) | Exact `RolloutConfig` | Partial (Zenoh Done, Local In Progress) |
| `lerobot-record` | `tt-lerobot-record` | Exact `RecordConfig` (Blackhole policy inference) | In Progress |
| `lerobot-annotate` | `lerobot-annotate` + `tt-lerobot-vlm-server` | Exact OpenAI HTTP (`/v1/chat/completions`, 1-chip & 2-chip TP) | Done |
| `lerobot-score` | `tt-lerobot-score` | Native `scores/<name>.parquet` (1-chip & 4-chip) | Done |
| `lerobot-info` | `tt-lerobot-info` | Exact Markdown system + Blackhole hardware report | In Progress |
| *(Multi-chip ops)* | `tt-lerobot-cluster` | Multi-robot Zenoh + VLM orchestrator (4 chips) | Done |
| *(RL post-training)* | `tt-lerobot-grpo` | Clipped GRPO + KL anchor (sim / Robometer-4B reward) | In Progress |

### 2. Training Pipeline Features (`lerobot-train`)

| Feature | Status | Notes |
| :--- | :---: | :--- |
| 1-chip & 4-chip DDP (`1×4` ring) | Done | `max_shard_diff = 0.0` across all policies |
| 4-chip FSDP + Activation Checkpointing | Done | Full 2.41B PaliGemma-2B + Gemma-300M unfreeze (`3.97×` sharded) |
| VLM LoRA (`ttml.modules.LoraModel`) | Done | Merges into native `model.safetensors` on export |
| On-device Blackhole `SigLIP` (`ttnn`) | Done | 1-chip & 4-chip data-parallel (cached and online) |
| `StreamingLeRobotDataset` (`--dataset.streaming`) | Done | Zero full-dataset download |
| RABC sample weighting (`scores/<name>.parquet`) | Done | Matches upstream `(loss * weight).mean()` |
| Gradient accumulation (`num_steps`) | Done | Zero extra Blackhole DRAM |
| Resumable checkpoints (DDP) | Done | Exact weights, AdamW moments, LR schedule, RNG |
| Resumable checkpoints (FSDP) | In Progress | Export works; sharded AdamW resume in progress |
| EMA weights (`--ema`) | In Progress | Planned in unified `tt-lerobot-train` |
| Image transforms (`--dataset.image_transforms`) | In Progress | Planned in unified `tt-lerobot-train` |
| Validation split & eval loss (`--dataset.eval_split`) | In Progress | Planned in unified `tt-lerobot-train` |
| In-training sim eval (`--env_eval_freq`, `best_model`) | In Progress | Planned in unified `tt-lerobot-train` |
| Hugging Face Hub push (`--save_checkpoint_to_hub`) | In Progress | Planned in unified `tt-lerobot-train` |
| JSONL / Trackio / WandB logging | Done | Structured step metrics |

### 3. Policies

| Policy | Train (`ttml`) | Inference (`ttml` / `ttnn`) | 4-Chip DDP / FSDP | Closed-Loop Sim Verified |
| :--- | :---: | :---: | :---: | :---: |
| **`SmolVLA`** (`smolvla`) | Done | Done (`134.9 ms`) | Done (DDP) | Done (PushT + Interactive Rollout) |
| **`π0.5`** (`pi05`) | Done | Done (`53.5 ms` megakernel / `255.6 ms` `ttml` + RTC) | Done (DDP + 2.41B FSDP) | Done (LIBERO Spatial `30–40%` from `pi05_base`) |
| **`π0`** (`pi0`) | Done (model) | Done | Done (model) | Trainer CLI In Progress |
| **`ACT`** (`act`) | Done (+ `--train_backbone`) | Done | Done (DDP) | Done (PushT `35.0%` / `0.811` max reward) |
| **`DiffusionPolicy`** (`diffusion`) | Done (1D U-Net + DDPM/DDIM) | Done | Done (DDP) | Done (PushT DDIM) |
| **`FineART-VLA` (Joint S2+S1)** (`fineart_vla`) | Done (CE + Flow + KI) | — | Done (DDP) | Trainer CLI In Progress |
| **`VQ-BeT`** (`vqbet`) | In Progress | In Progress | In Progress | In Progress |
| **`Multitask DiT`** (`multi_task_dit`) | In Progress | In Progress | In Progress | In Progress |
| **`Robometer-4B` & `TOPReward`** (Rewards) | — | Done (`14.9×` / `10.0×` vs CPU) | Done (4-chip episode-parallel) | Done (Closed-loop RABC) |
| **`Qwen3-VL-4B-Instruct`** (System 2 VLM) | — | Done (`46.9 tok/s` 1c / `58.7 tok/s` 2c TP) | Done (`1×2` TP `FABRIC_1D`) | Done (`VlmPlanner` + `lerobot-annotate`) |

![Blackhole-trained pi0.5 LIBERO Spatial closed-loop rollout via 53 ms megakernel](docs/assets/pi05_libero_spatial_success.png)

---

## Requirements

- Tenstorrent Blackhole host (QuietBox 2 `2× p300c`, or single-chip `p150`) with `TT-KMD`.
- Ubuntu 24.04 and Python 3.12.
- `tt-metal` built with `--build-tt-train`.

---

## Setup

1. Clone this repository and build the environment:
   ```bash
   git clone https://github.com/changh95/tt-lerobot.git
   cd tt-lerobot
   bash scripts/phase0_setup.sh
   ```
2. *(Optional)* Clone the 53 ms `π0.5` megakernel next to `tt-lerobot`:
   ```bash
   git clone https://github.com/changh95/tt-pi-0.5.git ../tt-pi-0.5
   ```
3. Source the environment wrapper before every Blackhole command:
   ```bash
   source scripts/tt_env.sh 1chip 0      # Single chip (0, 1, 2, or 3)
   source scripts/tt_env.sh 2chip 2,3    # 2-chip TP on one p300c board
   source scripts/tt_env.sh 4chip        # All 4 chips (1x4 DDP / FSDP)
   ```

---

## How to Run

### Train Policies

**SmolVLA (4 chips, VLM LoRA + Blackhole SigLIP):**
```bash
source scripts/tt_env.sh 4chip
.venv/bin/tt-lerobot-train-smolvla \
  --dataset.repo_id lerobot/svla_so101_pickplace \
  --policy.path lerobot/smolvla_base \
  --rename_map '{"observation.images.up":"observation.images.camera1","observation.images.side":"observation.images.camera2"}' \
  --empty_cameras 1 --chips 4 --batch_size 16 --steps 500 --lora_rank 8 --cache_vision \
  --output_dir outputs/smolvla_so101_4chip
```

**3.3B `π0.5` (4 chips, LoRA or full 2.41B FSDP unfreeze):**
```bash
source scripts/tt_env.sh 4chip
.venv/bin/tt-lerobot-train-pi05 \
  --dataset.repo_id lerobot/libero_spatial_image \
  --policy.path lerobot/pi05_base \
  --rename_map '{"observation.images.wrist_image":"observation.images.image2"}' \
  --chips 4 --batch_size 4 --grad_accum_steps 2 --steps 400 --lora_rank 8 --cache_vision \
  --output_dir outputs/pi05_libero_4chip

# Add --fsdp --memory_efficient --unfreeze_vlm to unfreeze all 2.41B parameters.
```

**ACT (`PushT`, 4 chips, hybrid trainable ResNet18):**
```bash
source scripts/tt_env.sh 4chip
.venv/bin/tt-lerobot-train-act \
  --dataset.repo_id lerobot/pusht \
  --chips 4 --batch_size 32 --steps 4000 --train_backbone --preload_images \
  --output_dir outputs/act_pusht_bb_4chip
```

**DiffusionPolicy (`PushT`, 4 chips, DDIM):**
```bash
source scripts/tt_env.sh 4chip
.venv/bin/tt-lerobot-train-diffusion \
  --dataset.repo_id lerobot/pusht \
  --chips 4 --batch_size 32 --steps 1200 --preload_images \
  --noise_scheduler_type DDIM --num_inference_steps 15 \
  --output_dir outputs/diffusion_pusht_4chip
```

### Evaluate in Simulation

```bash
source scripts/tt_env.sh 1chip 0

# LIBERO Spatial (auto-selects 53.5 ms megakernel for pi05):
MUJOCO_GL=egl .venv/bin/tt-lerobot-eval \
  --policy_path outputs/pi05_libero_4chip/pretrained_model \
  --env_type libero --env_task libero_spatial --env_task_ids 0 \
  --n_episodes 10 --n_action_steps 10 --engine auto \
  --output_dir outputs/eval_libero

# PushT:
SDL_VIDEODRIVER=dummy .venv/bin/tt-lerobot-eval \
  --policy_path outputs/act_pusht_bb_4chip/pretrained_model \
  --env_type pusht --n_episodes 20 --output_dir outputs/eval_pusht
```

### Serve Policies & System 2 VLM

```bash
# Single-chip Zenoh PolicyServer (engine: auto | ttml | megakernel):
source scripts/tt_env.sh 1chip 0
TT_LEROBOT_ENGINE=auto .venv/bin/tt-lerobot-policy-server \
  --config_path=examples/remote_inference/pi05_megakernel_server.yaml

# System 2 VLM OpenAI Server (1-chip on Chip 2, or 2-chip TP on Chips 2,3):
source scripts/tt_env.sh 2chip 2,3
.venv/bin/tt-lerobot-vlm-server --model Qwen/Qwen3-VL-4B-Instruct --num_chips 2 --port 8000

# All 4 chips together (3x Zenoh PolicyServer + 1x VLM Server):
.venv/bin/tt-lerobot-cluster --config examples/remote_inference/quietbox2_4chip_cluster.yaml
```

### Score Datasets (`Robometer-4B` / `TOPReward`)

```bash
.venv/bin/tt-lerobot-score \
  --model_type robometer --model_path lerobot/Robometer-4B \
  --repo_id lerobot/svla_so101_pickplace --root /path/to/local_dataset \
  --image_key observation.images.up --num_chips 4 --overwrite
```

### Run Tests

```bash
# Pure CPU unit tests (no Blackhole hardware required):
.venv/bin/pytest -m "not tt" -v

# Single-chip Blackhole tests:
source scripts/tt_env.sh 1chip 0
.venv/bin/pytest tests/test_act_parity.py tests/test_diffusion_parity.py tests/test_pi0_parity.py -v -s

# Multi-chip QuietBox 2 tests:
.venv/bin/pytest tests/test_fsdp_and_mem_eff.py tests/test_4chip_multi_robot_serving.py tests/test_2chip_tp_vlm_plus_sys1.py -v -s
```

---

## Documentation

- Engineering plan: [`PLAN.md`](PLAN.md)
- Detailed benchmarks and milestone log: [`PROGRESS.md`](PROGRESS.md)
- Host environment and KMD guardrails: [`docs/porting/ENV.md`](docs/porting/ENV.md)
- Architectural decisions (ADRs): [`docs/porting/DECISIONS.md`](docs/porting/DECISIONS.md)
