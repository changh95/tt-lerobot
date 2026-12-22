# tt-lerobot

Tenstorrent Blackhole backend for Hugging Face [LeRobot](https://github.com/huggingface/lerobot) (v0.7.1).
Built on `tt-metal` (`ttnn`) and `tt-train` (`ttml`).
Exports native LeRobot checkpoints that load in unmodified `lerobot` tools.

---

## Feature Completeness vs Upstream LeRobot v0.7.1

Audited directly against installed `lerobot==0.7.1` (31 registered policies, 4 reward models, 23 console CLIs).

**Coverage summary:**
- **Training / Serving / Reward / RL infrastructure**: **Core Done** (all 6 optimizers, all 7 LR schedulers, universal 4-chip DDP/FSDP & LoRA, both RTC `trained` & `guided` VJP, 4/4 reward models, Blackhole SAC & multi-policy Flow-GRPO)
- **Policies**: **8 / 31 Done**, **1 / 31 Partial**, **22 / 31 Not Ported**
- **Reward models**: **4 / 4 Inference Done**, **2 / 2 Trainable Done** (`robometer` & `topreward` are inference-only upstream)
- **Compute CLIs**: **7 / 10 Done**, **1 / 10 Partial**, **2 / 10 Not Ported / N/A** (+ 13 pure-CPU/IO CLIs run unmodified; + 2 Blackhole extras)

### 1. Training, Serving & RL Features

| Feature Area | Status | Details |
| :--- | :---: | :--- |
| 1-chip & 4-chip DDP (`--parallelism.dp_replicate=4`) | Done | `max_shard_diff = 0.0` across all 7 `tt-lerobot-train` policies |
| 4-chip FSDP + Activation Checkpointing (`--parallelism.dp_shard=4`) | Done | Universal `apply_fsdp_to_model` across all 7 policies (verified on 2.41B `pi05` & 60-module `act`) |
| LoRA (`--peft.method_type=LORA`) | Done | Universal `ttml.modules.LoraModel` across all 7 policies with lossless merged export |
| All 6 upstream Optimizers (`adamw`, `adam`, `praxis_adamw`, `sgd`, `xvla-adamw`, `multi_adam`) | Done | Native Blackhole `ttml.optimizers.AdamW` / `SGD` + C++ `param_groups` |
| All 7 upstream LR Schedulers (`cosine_decay`, `cosine_annealing`, `constant`, `wsd`, `diffuser`, `vqbet`, `frozen_warmup_constant`) | Done | Bit-exact (`< 1e-9`) wrapper over upstream schedulers + exact checkpoint resume |
| On-device Blackhole `SigLIP` (`ttnn`) | Done | 1-chip & 4-chip data-parallel (`smolvla`, `pi0`, `pi05`) |
| Dataset features (`streaming`, `episodes`, `exclude_episodes`, `eval_split`, `image_transforms`) | Done | All verified in `tt-lerobot-train` |
| EMA (`constant`/`warmup`/`power`), RABC, grad accum, inline sim eval + `best_model/`, Hub push, JSONL/Trackio | Done | All verified in `tt-lerobot-train` |
| Resumable checkpoints (DDP & 4-chip FSDP `safetensors`) | Done | Bit-exact weights, sharded AdamW/SGD states, EMA, LR scheduler, RNG (`step3_diff = 0.0`) |
| Real-Time Chunking (`RTC`: `mode="trained"` & `mode="guided"`) | Done | `trained` (`pi05`) + on-device Blackhole `ttml` VJP `guided` (`smolvla` `0.99996` PCC, `pi0`, `pi05` `0.9982` PCC) |
| Reward model training (`--reward_model.type=sarm\|reward_classifier`) | Done | 2/2 upstream trainable reward models supported in `tt-lerobot-train` |
| RL: Blackhole `SAC` (`GaussianActorPolicy`) & Multi-Policy `GRPO` | Partial | `TTSACTrainer` (`0.99998` PCC) & 5-policy `tt-lerobot-grpo` Done; gRPC HIL-SERL `actor`/`learner` daemon not wrapped |
| `dcp` checkpoint format, HF Jobs (`--job.target`), `context_parallel` / `cfg_parallel` | Not Ported | `tt-lerobot` saves portable `safetensors` under FSDP; `cp`/`cfg_parallel`/`compile` are placeholders in upstream v0.7.1 |

### 2. Policies (31 Registered in LeRobot v0.7.1)

| Category | Policy (`--policy.type`) | Train (`ttml`) | Inference (`ttml`/`ttnn`) | 4-Chip DDP / FSDP | Status & Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Imitation** | `act` | Done | Done | DDP + FSDP | Done — PushT `35.0%` (`0.811` max reward, trainable ResNet, 4-chip FSDP verified) |
| **Imitation** | `diffusion` | Done | Done | DDP + FSDP | Done — 1D U-Net + DDPM/DDIM (`grad PCC 0.9999`, PushT DDIM + Flow-GRPO) |
| **Imitation** | `vqbet` | Done | Done | DDP + FSDP | Done — RVQ + 8L Causal GPT (`PCC 0.99997`, E2E PushT) |
| **Imitation** | `multi_task_dit` | Done | Done | DDP + FSDP | Done — RoPE + AdaLN Diffusion & Flow (`sample PCC 0.99999`) |
| **VLA** | `smolvla` | Done | Done (`134.9 ms`) | DDP + FSDP | Done — VLM LoRA + SigLIP + `RTC guided` (`0.99996` PCC) + Flow-GRPO |
| **VLA** | `pi0` | Done | Done | DDP + FSDP | Done — `grad PCC 0.99996`, `RTC guided`, `tt-lerobot-train` & `tt-lerobot-train-pi0` |
| **VLA** | `pi05` | Done | Done (`53.5 ms` MK / `255.6 ms` `ttml`) | DDP + 2.41B FSDP | Done — LIBERO Spatial `30–40%`; `RTC trained` & `guided` (`0.9982` PCC) |
| **RL** | `gaussian_actor` | Done | Done | 1-chip SAC | Done — `TTSACTrainer` + `attach_tt_inference` (`0.99998` PCC, TD `14.0→1.46`) |
| **VLA** | `fineart_vla` | Partial | Not Ported | DDP + FSDP | Partial — `tt-lerobot-train-joint` runs CE+Flow+KI (`PCC 0.99999`), not wired to upstream `FineARTVLAConfig` recipes |
| **VLA (14)** | `pi0_fast`, `groot`, `xvla`, `vla_jepa`, `eo1`, `evo1`, `dm05`, `g05`, `wall_x`, `wall_oss_05`, `lingbot_vla_v2`, `molmoact2`, `nat_vla`, `praxis` | Not Ported | Not Ported | — | Not Ported (CPU only) |
| **World / Video Action (7)** | `cosmos3_edge`, `cosmos3_nano`, `flux3`, `fastwam`, `lawam`, `longwam`, `lingbot_va` | Not Ported | Not Ported | — | Not Ported (CPU only) |
| **RL (1)** | `tdmpc` | Not Ported | Not Ported | — | Not Ported (classic RL covered by `changh95/tt_rsl_rl`) |

### 3. Reward Models (4 / 4) & System 2 VLM

| Model | Inference (`ttnn`/`ttml`) | Training (`ttml`) | Multi-Chip | Status & Notes |
| :--- | :---: | :---: | :---: | :--- |
| `robometer` (`Robometer-4B`) | Done (`14.9×` vs CPU) | — *(inference-only upstream)* | 4-chip episode-parallel | Done (`tt-lerobot-score`, RABC, 2-chip GRPO) |
| `topreward` (`TOPReward`) | Done (`10.0×` vs CPU) | — *(zero-shot)* | 4-chip episode-parallel | Done (`tt-lerobot-score`) |
| `sarm` (`SARMRewardModel`) | Done (`0.999999` PCC) | Done (`0.9999` head PCC) | 1-chip & 4-chip | Done (`tt-lerobot-train --reward_model.type=sarm`, `tt-lerobot-score --model_type sarm`) |
| `reward_classifier` (`Classifier`) | Done (`0.99999` PCC) | Done (BCE & CE `0.99999` PCC) | 1-chip & 4-chip | Done (`tt-lerobot-train --reward_model.type=reward_classifier`, `attach_tt_classifier`) |
| `Qwen3-VL-4B-Instruct` *(System 2 VLM)* | Done (`46.9` 1c / `58.7 tok/s` 2c TP) | — | `1×2` TP `FABRIC_1D` | Done (`tt-lerobot-vlm-server` OpenAI HTTP) |

### 4. Console CLIs (23 Upstream + 2 Blackhole Extras)

13 pure-CPU/IO upstream CLIs run unmodified on CPU: `lerobot-calibrate`, `lerobot-teleoperate`, `lerobot-find-port`, `lerobot-find-cameras`, `lerobot-find-joint-limits`, `lerobot-setup-motors`, `lerobot-setup-can`, `lerobot-dataset-viz`, `lerobot-edit-dataset`, `lerobot-imgtransform-viz`, `lerobot-build-mp4-sidecar`, `lerobot-replay`, `lerobot-env-server`.

| Upstream CLI | Blackhole CLI | Status | Notes |
| :--- | :--- | :---: | :--- |
| `lerobot-train` | `tt-lerobot-train` | Partial | Exact `TrainPipelineConfig` for 7/31 policies + 2/2 trainable reward models; 22 remaining policies & HF Jobs Not Ported |
| `lerobot-eval` | `tt-lerobot-eval` | Done | Exact `EvalPipelineConfig` + `--eval.recording` + temporal ensemble |
| `lerobot-policy-server` | `tt-lerobot-policy-server` | Done | Exact `ServerConfig` (Zenoh + `RTC trained/guided` + 53.5 ms `pi05` megakernel) |
| `lerobot-rollout` | `tt-lerobot-rollout` | Done | Exact `RolloutConfig` (local Blackhole `sync`/`rtc` + remote Zenoh + `SimRobot` + interactive) |
| `lerobot-record` | `tt-lerobot-record` | Done | Exact `RecordConfig` pass-through (teleop + LeRobotDataset v3) |
| `lerobot-annotate` | `lerobot-annotate` + `tt-lerobot-vlm-server` | Done | OpenAI HTTP (`/v1/chat/completions`, 1-chip & 2-chip TP) |
| `lerobot-score` | `tt-lerobot-score` | Done | 3/3 frame-scoring reward models (`robometer`, `topreward`, `sarm`, 1-chip & 4-chip) |
| `lerobot-info` | `tt-lerobot-info` | Done | Exact Markdown report + zero-UMD Blackhole hardware diagnostics |
| `lerobot-train-tokenizer` | — | Not Ported | Runs on CPU (FAST tokenizer) |
| `lerobot-convert-dcp` | — | N/A | Not needed (`tt-lerobot` saves portable `safetensors` directly under DDP & FSDP) |
| *(Blackhole extra)* | `tt-lerobot-cluster` | Done | 4-chip orchestrator (PolicyServers + 1-chip / 2-chip TP VLM) |
| *(Blackhole extra)* | `tt-lerobot-grpo` | Done | Multi-policy GRPO / Flow-GRPO (`act`, `diffusion`, `smolvla`, `pi0`, `pi05`) with `sim` or 2-chip `Robometer-4B` reward |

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

### Train Policies & Reward Models (`tt-lerobot-train`)

```bash
# ACT on PushT (4-chip DDP or --parallelism.dp_shard=4 for FSDP + EMA + inline eval):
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

# Custom optimizer + scheduler (any of 6 upstream optimizers & 7 schedulers):
source scripts/tt_env.sh 1chip 0
.venv/bin/tt-lerobot-train \
  --policy.type=act --policy.push_to_hub=false --use_policy_training_preset=false \
  --optimizer.type=sgd --optimizer.lr=1e-3 --optimizer.momentum=0.9 \
  --scheduler.type=warmup_stable_decay --scheduler.num_warmup_steps=100 --scheduler.num_decay_steps=200 \
  --dataset.repo_id=lerobot/pusht --steps=1000 --batch_size=16 --output_dir=outputs/act_sgd_wsd

# Resume any DDP or FSDP run from a checkpoint:
.venv/bin/tt-lerobot-train \
  --config_path=outputs/act_pusht_4chip/checkpoints/001000/pretrained_model/train_config.json \
  --resume=true --steps=4000
```

Supported `--policy.type` values: `act`, `diffusion`, `smolvla`, `pi0`, `pi05`, `vqbet`, `multi_task_dit`.
Supported `--reward_model.type` values: `sarm`, `reward_classifier`.

### Evaluate & Roll Out

```bash
source scripts/tt_env.sh 1chip 0

# Simulation evaluation (auto-selects 53.5 ms megakernel for pi05):
MUJOCO_GL=egl .venv/bin/tt-lerobot-eval \
  --policy.path=outputs/pi05_libero_4chip/pretrained_model \
  --env.type=libero --env.task=libero_spatial --env.task_ids=[0] \
  --eval.n_episodes=10 --eval.batch_size=1 \
  --output_dir=outputs/eval_libero

# Local single-process Blackhole rollout (SimRobot or real SO-101 / BiSO-101; sync or rtc):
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

### Score Datasets & Run RL (`GRPO` / `SAC`)

```bash
# Score dataset with 4-chip Blackhole Robometer-4B, TOPReward, or SARM:
.venv/bin/tt-lerobot-score \
  --model_type robometer --model_path lerobot/Robometer-4B \
  --repo_id lerobot/svla_so101_pickplace --root /path/to/local_dataset \
  --image_key observation.images.up --num_chips 4 --overwrite

# Multi-policy Blackhole GRPO / Flow-GRPO (act, diffusion, smolvla, pi0, pi05; sim or Chip 1 Robometer-4B):
source scripts/tt_env.sh 1chip 0
SDL_VIDEODRIVER=dummy .venv/bin/tt-lerobot-grpo \
  --checkpoint_path outputs/act_pusht_4chip/pretrained_model \
  --reward_source robometer --robometer_chip 1 --output_dir outputs/grpo_act
```

### Run Tests

```bash
# Pure CPU unit tests (no Blackhole hardware required):
.venv/bin/pytest -m "not tt" -v

# Training / Serving / Reward / RL Blackhole parity tests:
.venv/bin/pytest tests/test_tsr1_train_parity.py tests/test_tsr2_rtc_guided_parity.py tests/test_tsr3_reward_training.py tests/test_tsr4_rl_sac_and_flow_grpo.py -v -s

# Policy parity & multi-chip QuietBox 2 tests:
.venv/bin/pytest tests/test_act_parity.py tests/test_diffusion_parity.py tests/test_vqbet_parity.py tests/test_dit_parity.py tests/test_unified_train_and_fsdp_resume.py -v -s
```

---

## Documentation

- Engineering plan: [`PLAN.md`](PLAN.md)
- Detailed benchmarks and milestone log: [`PROGRESS.md`](PROGRESS.md)
- Host environment and KMD guardrails: [`docs/porting/ENV.md`](docs/porting/ENV.md)
- Architectural decisions (ADRs): [`docs/porting/DECISIONS.md`](docs/porting/DECISIONS.md)
