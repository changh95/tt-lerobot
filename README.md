# tt-lerobot

Tenstorrent Blackhole backend for Hugging Face [LeRobot](https://github.com/huggingface/lerobot) (v0.7.1).
Built on `tt-metal` (`ttnn`) and `tt-train` (`ttml`).
Exports native LeRobot checkpoints that load in unmodified `lerobot` tools.

---

## Feature Completeness vs Upstream LeRobot v0.7.1

Audited directly against installed `lerobot==0.7.1` (31 registered policies, 4 reward models, 23 console CLIs).

**Coverage summary:**
- **Policies**: **7 / 31 Done**, **1 / 31 Partial**, **23 / 31 Not Ported**
- **Reward models**: **2 / 4 Inference Done** (`0 / 4` training)
- **Compute CLIs**: **6 / 10 Done**, **2 / 10 Partial**, **2 / 10 Not Ported** (+ 13 pure-CPU/IO CLIs run unmodified; + 2 Blackhole-only CLIs)

### 1. Policies (31 Registered in LeRobot v0.7.1)

| Category | Policy (`--policy.type`) | Train (`ttml`) | Inference (`ttml`/`ttnn`) | 4-Chip DDP / FSDP | Status & Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Imitation** | `act` | Done | Done | DDP | Done — PushT sim `35.0%` (`0.811` max reward, trainable ResNet) |
| **Imitation** | `diffusion` | Done | Done | DDP | Done — 1D U-Net + DDPM/DDIM (`grad PCC 0.9999`, PushT DDIM) |
| **Imitation** | `vqbet` | Done | Done | DDP | Done — RVQ + 8L Causal GPT (`PCC 0.99997`, E2E PushT) |
| **Imitation** | `multi_task_dit` | Done | Done | DDP | Done — RoPE + AdaLN Diffusion & Flow (`sample PCC 0.99999`) |
| **VLA** | `smolvla` | Done | Done (`134.9 ms`) | DDP | Done — VLM LoRA + Blackhole SigLIP + PushT & interactive rollout |
| **VLA** | `pi0` | Done | Done | DDP | Done — `grad PCC 0.99996`, `tt-lerobot-train` & `tt-lerobot-train-pi0` |
| **VLA** | `pi05` | Done | Done (`53.5 ms` MK / `255.6 ms` `ttml`) | DDP + 2.41B FSDP | Done — LIBERO Spatial `30–40%` from `pi05_base`; `RTC trained` |
| **VLA** | `fineart_vla` | Partial | Not Ported | DDP + FSDP | Partial — `tt-lerobot-train-joint` runs CE+Flow+KI (`PCC 0.99999`), not wired to upstream `FineARTVLAConfig` recipes |
| **VLA (14)** | `pi0_fast`, `groot`, `xvla`, `vla_jepa`, `eo1`, `evo1`, `dm05`, `g05`, `wall_x`, `wall_oss_05`, `lingbot_vla_v2`, `molmoact2`, `nat_vla`, `praxis` | Not Ported | Not Ported | — | Not Ported (CPU only) |
| **World / Video Action (7)** | `cosmos3_edge`, `cosmos3_nano`, `flux3`, `fastwam`, `lawam`, `longwam`, `lingbot_va` | Not Ported | Not Ported | — | Not Ported (CPU only) |
| **RL / Control (2)** | `tdmpc`, `gaussian_actor` | Not Ported | Not Ported | — | Out of scope (classic RL covered by `changh95/tt_rsl_rl`) |

### 2. Reward Models & System 2 VLM

| Model | Inference (`ttnn`) | Training | Multi-Chip | Status & Notes |
| :--- | :---: | :---: | :---: | :--- |
| `robometer` (`Robometer-4B`) | Done (`14.9×` vs CPU) | Not Ported | 4-chip episode-parallel | Inference Done (`tt-lerobot-score`, RABC, 2-chip GRPO) |
| `topreward` (`TOPReward`) | Done (`10.0×` vs CPU) | — (zero-shot) | 4-chip episode-parallel | Inference Done (`tt-lerobot-score`) |
| `sarm` | Not Ported | Not Ported | — | Not Ported |
| `reward_classifier` | Not Ported | Not Ported | — | Not Ported |
| `Qwen3-VL-4B-Instruct` *(VLM Planner / Annotate)* | Done (`46.9` 1c / `58.7 tok/s` 2c TP) | — | `1×2` TP `FABRIC_1D` | Done (`tt-lerobot-vlm-server` OpenAI HTTP) |

### 3. Console CLIs (23 Upstream + 2 Blackhole Extras)

13 pure-CPU/IO upstream CLIs run unmodified on CPU: `lerobot-calibrate`, `lerobot-teleoperate`, `lerobot-find-port`, `lerobot-find-cameras`, `lerobot-find-joint-limits`, `lerobot-setup-motors`, `lerobot-setup-can`, `lerobot-dataset-viz`, `lerobot-edit-dataset`, `lerobot-imgtransform-viz`, `lerobot-build-mp4-sidecar`, `lerobot-replay`, `lerobot-env-server`.

| Upstream CLI | Blackhole CLI | Status | Notes |
| :--- | :--- | :---: | :--- |
| `lerobot-train` | `tt-lerobot-train` | Partial | Exact `TrainPipelineConfig` for 7/31 policies; no `--reward_model`, `dcp`, `context_parallel`, or HF Jobs |
| `lerobot-eval` | `tt-lerobot-eval` | Done | Exact `EvalPipelineConfig` + `--eval.recording` + temporal ensemble (7 ported policies) |
| `lerobot-policy-server` | `tt-lerobot-policy-server` | Done | Exact `ServerConfig` (Zenoh + `RTC trained` + 53.5 ms `pi05` megakernel) |
| `lerobot-rollout` | `tt-lerobot-rollout` | Done | Exact `RolloutConfig` (local Blackhole `sync`/`rtc` + remote Zenoh + `SimRobot` + interactive) |
| `lerobot-record` | `tt-lerobot-record` | Done | Exact `RecordConfig` pass-through (teleop + LeRobotDataset v3) |
| `lerobot-annotate` | `lerobot-annotate` + `tt-lerobot-vlm-server` | Done | OpenAI HTTP (`/v1/chat/completions`, 1-chip & 2-chip TP) |
| `lerobot-score` | `tt-lerobot-score` | Partial | `robometer` & `topreward` (1-chip & 4-chip) Done; `sarm` & `reward_classifier` Not Ported |
| `lerobot-info` | `tt-lerobot-info` | Done | Exact Markdown report + zero-UMD Blackhole hardware diagnostics |
| `lerobot-train-tokenizer` | — | Not Ported | Runs on CPU (FAST tokenizer) |
| `lerobot-convert-dcp` | — | Not Ported | Not needed (`tt-lerobot` saves portable `safetensors` directly under DDP & FSDP) |
| *(Blackhole extra)* | `tt-lerobot-cluster` | Done | 4-chip orchestrator (PolicyServers + 1-chip / 2-chip TP VLM) |
| *(Blackhole extra)* | `tt-lerobot-grpo` | Partial | Clipped GRPO + KL anchor (`sim` or 2-chip Blackhole `Robometer-4B` reward); `act` only |

### 4. Training, Serving & RL Features

| Feature Area | Status | Details |
| :--- | :---: | :--- |
| 1-chip & 4-chip DDP (`--parallelism.dp_replicate=4`) | Done | `max_shard_diff = 0.0` across all 7 ported policies |
| 4-chip FSDP + Activation Checkpointing (`--parallelism.dp_shard=4`) | Partial | Verified on `pi05` (full 2.41B unfreeze, `307 ms/step`) & `joint_vla`; not wired to other 6 policies |
| VLM LoRA (`--peft.method_type=LORA`) | Partial | Done for `smolvla`, `pi0`, `pi05`; non-LoRA PEFT methods not ported |
| On-device Blackhole `SigLIP` (`ttnn`) | Done | 1-chip & 4-chip data-parallel (`smolvla`, `pi0`, `pi05`) |
| Dataset features (`streaming`, `episodes`, `exclude_episodes`, `eval_split`, `image_transforms`) | Done | All verified in `tt-lerobot-train` |
| EMA (`constant`/`warmup`/`power`), RABC (`sample_weighting`), grad accum, Hub push, JSONL/Trackio | Done | All verified in `tt-lerobot-train` |
| Resumable checkpoints (DDP & 4-chip FSDP `safetensors`) | Done | Bit-exact weights, sharded AdamW moments, EMA, RNG (`step3_diff = 0.0`) |
| Inline sim eval & `best_model/` (`--env_eval_freq`) | Done | Verified in `tt-lerobot-train` |
| Optimizers & LR schedulers | Partial | `AdamW` + cosine warmup Done; `sgd`, `multi_adam`, `praxis_adamw`, `xvla-adamw`, `diffuser`/`wsd` schedulers fall back to AdamW/cosine |
| Real-Time Chunking (`RTC`) | Partial | `mode="trained"` Done (`pi05` train + `ttml` inference); `mode="guided"` (inference-time gradient guidance) Not Ported |
| Parallelism (`context_parallel`, `cfg_parallel`) & `dcp` format | Not Ported | Not implemented on Blackhole |
| Reward model training (`--reward_model.*`) | Not Ported | Inference only |
| Online RL (`lerobot.rl` SAC / HIL-SERL actor-learner) | Not Ported | Out of scope (classic RL covered by `changh95/tt_rsl_rl`) |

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

### Train Policies (`tt-lerobot-train`)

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
Dedicated fast-cache / specialized trainers: `tt-lerobot-train-smolvla`, `tt-lerobot-train-pi05`, `tt-lerobot-train-pi0`, `tt-lerobot-train-act`, `tt-lerobot-train-diffusion`, `tt-lerobot-train-joint`.

### Evaluate & Roll Out

```bash
source scripts/tt_env.sh 1chip 0

# Simulation evaluation (auto-selects 53.5 ms megakernel for pi05):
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
