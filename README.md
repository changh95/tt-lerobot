# tt-lerobot

Tenstorrent Blackhole backend for Hugging Face [LeRobot](https://github.com/huggingface/lerobot) (v0.7+).
Built on `tt-metal` (`ttnn`) and `tt-train` (`ttml`).
Exports native LeRobot checkpoints that load in unmodified `lerobot` tools.

---

## Feature Completeness vs Upstream LeRobot v0.7.1

Pure CPU/IO tools (`lerobot-calibrate`, `lerobot-teleoperate`, `lerobot-find-port`, `lerobot-find-cameras`, `lerobot-setup-motors`, `lerobot-dataset-viz`, `lerobot-edit-dataset`, `lerobot-replay`, `lerobot-env-server`) run unmodified on CPU.
The matrix below tracks all neural compute features accelerated on Tenstorrent Blackhole.

### 1. Compute CLIs

| Upstream CLI | Blackhole CLI | Upstream Interface Match | Status |
| :--- | :--- | :--- | :---: |
| `lerobot-train` | `tt-lerobot-train` | Exact `TrainPipelineConfig` (`--policy.type`, `--dataset.*`, `--ema.*`, `--env.*`, `--resume=true`) | Done |
| `lerobot-eval` | `tt-lerobot-eval` | Exact `EvalPipelineConfig` (`--policy.path`, `--env.*`, `--eval.*`, `--eval.recording`, temporal ensemble) | Done |
| `lerobot-policy-server` | `tt-lerobot-policy-server` | Exact `ServerConfig` (`--config_path`, Zenoh + RTC + 53 ms megakernel) | Done |
| `lerobot-rollout` | `tt-lerobot-rollout` | Exact `RolloutConfig` (local Blackhole `sync`/`rtc` + remote Zenoh + `SimRobot` + interactive) | Done |
| `lerobot-record` | `tt-lerobot-record` | Exact `RecordConfig` (teleop recording + LeRobotDataset v3) | Done |
| `lerobot-annotate` | `lerobot-annotate` + `tt-lerobot-vlm-server` | Exact OpenAI HTTP (`/v1/chat/completions`, 1-chip & 2-chip TP) | Done |
| `lerobot-score` | `tt-lerobot-score` | Native `scores/<name>.parquet` (1-chip & 4-chip episode-parallel) | Done |
| `lerobot-info` | `tt-lerobot-info` | Exact Markdown system + zero-UMD Blackhole hardware report | Done |
| *(Multi-chip ops)* | `tt-lerobot-cluster` | Multi-robot Zenoh + 1-chip/2-chip TP VLM orchestrator (4 chips) | Done |
| *(RL post-training)* | `tt-lerobot-grpo` | Clipped GRPO + KL anchor (`sim` or 2-chip Blackhole `Robometer-4B` reward) | Done |

### 2. Training Pipeline Features (`lerobot-train`)

| Feature | Status | Notes |
| :--- | :---: | :--- |
| 1-chip & 4-chip DDP (`1×4` ring) | Done | `max_shard_diff = 0.0` across all policies |
| 4-chip FSDP + Activation Checkpointing | Done | Full 2.41B PaliGemma-2B + Gemma-300M unfreeze (`3.97×` sharded, `307 ms/step`) |
| VLM LoRA (`ttml.modules.LoraModel`) | Done | Merges into native `model.safetensors` on export |
| On-device Blackhole `SigLIP` (`ttnn`) | Done | 1-chip & 4-chip data-parallel (cached and online) |
| `StreamingLeRobotDataset` (`--dataset.streaming`) | Done | Zero full-dataset download |
| Episode filtering (`--dataset.episodes`, `--dataset.exclude_episodes`) | Done | Exact upstream episode split support |
| Image transforms (`--dataset.image_transforms.enable=true`) | Done | Standard torchvision augmentation pipeline |
| Validation split & eval loss (`--dataset.eval_split`, `--eval_steps`) | Done | Periodic validation loss with EMA swap |
| In-training sim eval (`--env_eval_freq`, `best_model/`) | Done | Automatic closed-loop eval and best checkpoint tracking |
| EMA weights (`--ema.type=constant\|warmup\|power`) | Done | Float32 host shadow with exact checkpoint resume |
| RABC sample weighting (`--sample_weighting.score_name`) | Done | Matches upstream `(loss * weight).mean()` |
| Gradient accumulation (`--accelerator.gradient_accumulation.steps`) | Done | Zero extra Blackhole DRAM |
| Resumable checkpoints (DDP & 4-chip FSDP) | Done | Bit-exact weights, sharded AdamW moments, EMA, RNG (`step3_diff = 0.0`) |
| Hugging Face Hub push (`--save_checkpoint_to_hub`) | Done | Uploads native `pretrained_model/` |
| JSONL / Trackio / WandB logging | Done | Structured step metrics |

### 3. Policies

| Policy | Train (`ttml`) | Inference (`ttml` / `ttnn`) | 4-Chip DDP / FSDP | Parity & Sim Verified |
| :--- | :---: | :---: | :---: | :---: |
| **`SmolVLA`** (`smolvla`) | Done | Done (`134.9 ms`) | Done (DDP) | Done (PushT + Interactive Rollout) |
| **`π0.5`** (`pi05`) | Done | Done (`53.5 ms` megakernel / `255.6 ms` `ttml` + RTC) | Done (DDP + 2.41B FSDP) | Done (LIBERO Spatial `30–40%` from `pi05_base`) |
| **`π0`** (`pi0`) | Done | Done | Done (DDP) | Done (`grad PCC 0.99996`, `tt-lerobot-train-pi0`) |
| **`ACT`** (`act`) | Done (+ trainable ResNet) | Done | Done (DDP) | Done (PushT `35.0%` / `0.811` max reward) |
| **`DiffusionPolicy`** (`diffusion`) | Done (1D U-Net + DDPM/DDIM) | Done | Done (DDP) | Done (`grad PCC 0.9999`, PushT DDIM) |
| **`VQ-BeT`** (`vqbet`) | Done (RVQ + 8L Causal GPT) | Done | Done (DDP) | Done (`out/grad PCC 0.99997`, E2E PushT) |
| **`Multitask DiT`** (`multi_task_dit`) | Done (RoPE + AdaLN Diffusion & Flow) | Done | Done (DDP) | Done (`pred/sample PCC 0.99999`) |
| **`FineART-VLA` (Joint S2+S1)** (`tt-lerobot-train-joint`) | Done (Text CE + Flow + KI) | — | Done (DDP + FSDP) | Done (`logits/v PCC 0.99999`) |
| **`Robometer-4B` & `TOPReward`** (Rewards) | — | Done (`14.9×` / `10.0×` vs CPU) | Done (4-chip episode-parallel) | Done (Closed-loop RABC & 2-chip GRPO) |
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
3. Verify your host and Blackhole devices:
   ```bash
   .venv/bin/tt-lerobot-info
   ```
4. Source the environment wrapper before every Blackhole command:
   ```bash
   source scripts/tt_env.sh 1chip 0      # Single chip (0, 1, 2, or 3)
   source scripts/tt_env.sh 2chip 2,3    # 2-chip TP on one p300c board
   source scripts/tt_env.sh 4chip        # All 4 chips (1x4 DDP / FSDP)
   ```

---

## How to Run

### Train Policies (Upstream-Identical `tt-lerobot-train`)

```bash
# ACT on PushT (4-chip DDP + EMA + image transforms + inline eval):
source scripts/tt_env.sh 4chip
.venv/bin/tt-lerobot-train \
  --policy.type=act --policy.push_to_hub=false \
  --dataset.repo_id=lerobot/pusht --dataset.eval_split=0.05 \
  --dataset.image_transforms.enable=true \
  --ema.type=constant --ema.decay=0.99 \
  --env.type=pusht --env_eval_freq=1000 --eval.n_episodes=10 \
  --parallelism.dp_replicate=4 --batch_size=32 --steps=4000 \
  --output_dir=outputs/act_pusht_4chip

# 3.3B pi0.5 on LIBERO Spatial (4-chip DDP + VLM LoRA, or --parallelism.dp_shard=4 for 2.41B FSDP):
source scripts/tt_env.sh 4chip
.venv/bin/tt-lerobot-train \
  --policy.path=lerobot/pi05_base --policy.push_to_hub=false \
  --dataset.repo_id=lerobot/libero_spatial_image \
  --rename_map='{"observation.images.wrist_image":"observation.images.image2"}' \
  --peft.method_type=LORA --peft.r=8 --peft.lora_alpha=16 \
  --parallelism.dp_replicate=4 --batch_size=4 --accelerator.gradient_accumulation.steps=2 \
  --steps=400 --output_dir=outputs/pi05_libero_4chip

# Resume any DDP or FSDP run from a checkpoint:
.venv/bin/tt-lerobot-train \
  --config_path=outputs/act_pusht_4chip/checkpoints/001000/pretrained_model/train_config.json \
  --resume=true --steps=4000
```

Supported `--policy.type` values: `act`, `diffusion`, `smolvla`, `pi0`, `pi05`, `vqbet`, `multi_task_dit`.
Dedicated fast-cache / specialized trainers are also available: `tt-lerobot-train-smolvla`, `tt-lerobot-train-pi05`, `tt-lerobot-train-pi0`, `tt-lerobot-train-act`, `tt-lerobot-train-diffusion`, `tt-lerobot-train-joint`.

### Evaluate & Roll Out

```bash
source scripts/tt_env.sh 1chip 0

# Simulation evaluation (exact upstream flags; auto-selects 53.5 ms megakernel for pi05):
MUJOCO_GL=egl .venv/bin/tt-lerobot-eval \
  --policy.path=outputs/pi05_libero_4chip/pretrained_model \
  --env.type=libero --env.task=libero_spatial --env.task_ids=[0] \
  --eval.n_episodes=10 --eval.batch_size=1 \
  --output_dir=outputs/eval_libero

# Local single-process Blackhole rollout (SimRobot or real SO-101 / BiSO-101):
SDL_VIDEODRIVER=dummy .venv/bin/tt-lerobot-rollout \
  --robot.type=sim --robot.env.type=pusht \
  --policy.path=outputs/act_pusht_4chip/pretrained_model \
  --inference.type=sync --fps=10 --duration=30
```

### Serve Policies & System 2 VLM

```bash
# Single-chip Zenoh PolicyServer (TT_LEROBOT_ENGINE: auto | ttml | megakernel):
source scripts/tt_env.sh 1chip 0
TT_LEROBOT_ENGINE=auto .venv/bin/tt-lerobot-policy-server \
  --config_path=examples/remote_inference/pi05_megakernel_server.yaml

# 2-chip TP System 2 VLM Server (58.7 tok/s on Chips 2,3):
source scripts/tt_env.sh 2chip 2,3
.venv/bin/tt-lerobot-vlm-server --model Qwen/Qwen3-VL-4B-Instruct --num_chips 2 --port 8000

# Full 4-chip cluster (2x PolicyServer on Chips 0,1 + 2-chip TP VLM on Chips 2,3):
.venv/bin/tt-lerobot-cluster --config examples/remote_inference/quietbox2_2chip_tp_vlm_plus_sys1.yaml
```

### Score Datasets & Run GRPO RL Post-Training

```bash
# Score dataset with 4-chip Blackhole Robometer-4B:
.venv/bin/tt-lerobot-score \
  --model_type robometer --model_path lerobot/Robometer-4B \
  --repo_id lerobot/svla_so101_pickplace --root /path/to/local_dataset \
  --image_key observation.images.up --num_chips 4 --overwrite

# 2-chip Blackhole GRPO post-training (Chip 0 Policy + Chip 1 Robometer-4B reward):
source scripts/tt_env.sh 1chip 0
SDL_VIDEODRIVER=dummy .venv/bin/tt-lerobot-grpo \
  --checkpoint_path outputs/act_pusht_4chip/pretrained_model \
  --reward_source robometer --robometer_chip 1 --output_dir outputs/grpo_act
```

### Run Tests

```bash
# Pure CPU unit tests (no Blackhole hardware required):
.venv/bin/pytest -m "not tt" -v

# Single-chip Blackhole parity & CLI tests:
.venv/bin/pytest tests/test_act_parity.py tests/test_diffusion_parity.py tests/test_vqbet_parity.py tests/test_dit_parity.py tests/test_upstream_clis.py -v -s

# Multi-chip QuietBox 2 tests (4-chip FSDP resume, 4-chip cluster, 2-chip TP VLM):
.venv/bin/pytest tests/test_unified_train_and_fsdp_resume.py tests/test_fsdp_and_mem_eff.py tests/test_4chip_multi_robot_serving.py tests/test_2chip_tp_vlm_plus_sys1.py -v -s
```

---

## Documentation

- Engineering plan: [`PLAN.md`](PLAN.md)
- Detailed benchmarks and milestone log: [`PROGRESS.md`](PROGRESS.md)
- Host environment and KMD guardrails: [`docs/porting/ENV.md`](docs/porting/ENV.md)
- Architectural decisions (ADRs): [`docs/porting/DECISIONS.md`](docs/porting/DECISIONS.md)
