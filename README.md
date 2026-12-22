# tt-lerobot

Production **Tenstorrent Blackhole** training, serving, planning, reward-scoring, and evaluation backend for **Hugging Face [LeRobot](https://github.com/huggingface/lerobot) (v0.7+)** — built directly on Tenstorrent's active native stack (**`tt-metal` / `ttnn`** and **`tt-train` / `ttml`**; no `tt-xla` or `tt-blacksmith`).

> Complements [`changh95/tt_rsl_rl`](https://github.com/changh95/tt_rsl_rl) (parallel-sim PPO/SAC/distillation RL on Blackhole) by accelerating **dataset-driven VLA & Transformer policy training (`SmolVLA`, 3.3B `π0.5`, `ACT`), Zenoh remote serving (`PolicyServer` + `RTC` + 53 ms `π0.5` megakernel), dual-chip System 2 VLM planning (`Qwen3-VL-4B-Instruct`), reward scoring (`Robometer-4B` / `TOPReward` → `RABC`), and closed-loop simulation evaluation**.

Every exported checkpoint is 100% native Hugging Face LeRobot format (`save_pretrained` + processor JSONs) and loads directly in unmodified `SmolVLAPolicy.from_pretrained`, `PI05Policy.from_pretrained`, `ACTPolicy.from_pretrained`, `lerobot-eval`, and `lerobot-rollout`.

---

## Architecture on QuietBox 2 (4× Blackhole)

```
┌────────────────────────────────────────────────────────────────────────────┐
│                   Tenstorrent QuietBox 2 (4× Blackhole p300c)              │
├────────────────────────────────────────────────────────────────────────────┤
│  TRAINING (1-chip or 4-chip 1×4 Ring DDP via tt-train / ttml)              │
│   • tt-lerobot-train       : SmolVLA (~450M) + VLM LoRA + 4-chip ttnn SigLIP│
│   • tt-lerobot-train-pi05  : π0.5 (~3.3B) + PaliGemma LoRA + RTC(trained)  │
│   • tt-lerobot-train-act   : ACTPolicy (CVAE + Transformer, >2,380 samp/s) │
│   • Production features    : RABC, grad_accum, exact AdamW resume, JSONL   │
├────────────────────────────────────────────────────────────────────────────┤
│  DUAL-CHIP SYSTEM 1 + SYSTEM 2 INTERACTIVE DEPLOYMENT                      │
│   • Chip 0 (System 1) : tt-lerobot-policy-server (Zenoh)                   │
│       – SmolVLA 134.9 ms | π0.5 RTC 255.6 ms | π0.5 Megakernel 53.5 ms     │
│   • Chip 2 (System 2) : tt-lerobot-vlm-server (OpenAI HTTP, 46.9 tok/s)    │
│       – Qwen3-VL-4B-Instruct for unmodified VlmPlanner & lerobot-annotate  │
│   • Client            : Unmodified `lerobot-rollout --interactive=true`    │
├────────────────────────────────────────────────────────────────────────────┤
│  DATA CURATION & EVALUATION (1-chip or 4-chip Episode-Parallel)            │
│   • tt-lerobot-score  : Robometer-4B (14.9×) & TOPReward (10.0×) → RABC    │
│   • tt-lerobot-eval   : Unmodified `lerobot-eval` on Blackhole + MP4 video │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## Verified Hardware Benchmarks (QuietBox 2, `2× p300c` = 4× Blackhole)

### 1. Training Throughput & Multi-Chip DDP Scaling (`ttml` BF16 + Stochastic Rounding)

| Policy | Mode | Chips | Global BS | Trainable / Device Params | Device Step | Device Throughput | Wall Throughput | DDP Scaling | 4-Chip `max_diff` |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **ACT** (`ResNet18`) | Full CVAE + Transformer (`PushT`) | 1 | 16 | 40.4M / 40.4M | 13.9 ms | **1,154.5 samples/s** | 823.5 samples/s | 1.00× | — |
| **ACT** (`ResNet18`) | Full CVAE + Transformer (`PushT`, `1×4` DDP) | 4 | 64 | 40.4M / 40.4M | 26.9 ms | **2,381.6 samples/s** | 2,120.8 samples/s | **2.58× wall** | **`0.000000`** |
| **ACT** (Dilated `ResNet50` `6×6`) | Full CVAE + Transformer (`PushT`, `1×4` DDP) | 4 | 64 | 41.2M / 41.2M | 30.2 ms | **2,122.0 samples/s** | 1,201.4 samples/s | — | **`0.000000`** |
| **SmolVLA** (`so101`, 3 cams) | Action Expert (`1×1`) | 1 | 4 | 99.9M / 257.2M | 81.1 ms | **49.3 samples/s** | 46.4 samples/s | 1.00× | — |
| **SmolVLA** (`so101`, 3 cams) | Action Expert (`1×4` DDP) | 4 | 16 | 99.9M / 257.2M | 95.6 ms | **167.4 samples/s** | 140.5 samples/s | **3.39× (84.8%)** | **`0.000000`** |
| **SmolVLA** (`so101`, 3 cams) | VLM LoRA (`r=8`) + Expert (`1×4` DDP) | 4 | 16 | 100.3M / 257.6M | 107.4 ms | **148.9 samples/s** | 127.3 samples/s | — | **`0.000000`** |
| **SmolVLA** (`PushT`, 1 cam) | Action Expert (`1×4` DDP) | 4 | 16 | 99.9M / 257.2M | 71.0 ms | **225.4 samples/s** | 150.7 samples/s | — | **`0.000000`** |
| **3.3B `π0.5`** (`so101`, 3 cams) | Gemma-300M `AdaRMS` Expert (`1×1`) | 1 | 2 | 430.1M / 2.41B | 249.9 ms | **8.00 samples/s** | 7.29 samples/s | 1.00× | — |
| **3.3B `π0.5`** (`so101`, 3 cams) | Gemma-300M `AdaRMS` Expert (`1×4` DDP) | 4 | 8 | 430.1M / 2.41B | 280.8 ms | **28.49 samples/s** | 20.93 samples/s | **3.56× (89.0%)** | **`0.000000`** |
| **3.3B `π0.5`** (`so101`, `grad_accum=2`) | Gemma-300M `AdaRMS` Expert (`1×4` DDP, `eff_bs=8`) | 4 | 8 | 430.1M / 2.41B | 248.0 ms | **32.25 samples/s** | 22.57 samples/s | — | **`0.000000`** |
| **3.3B `π0.5`** (`so101`, LoRA + `RTC`) | PaliGemma-2B LoRA (`r=8`) + Expert + `RTC(delay=8)` | 4 | 4 | 431.1M / 2.41B | 332.2 ms | **12.04 samples/s** | 10.52 samples/s | — | **`0.000000`** |

- **On-Device Blackhole `SigLIP` Vision Acceleration in Trainers**:
  - 4-chip `--cache_vision`: SmolVLA `PushT` 256 samples in **`3.8 s` (`67.6 samples/s`)**; `π0.5` SO-101 64 samples (3 cams, 27L SO400M) in **`4.8 s` (`13.3 samples/s`, ~21× vs CPU)**.
  - 1-chip Online Uncached (`cache_vision=False`): SmolVLA `BS=4` **`211.8 ms/step`** (~15× vs CPU vision); 3.3B `π0.5` `BS=2` **`349.7 ms/step`** (~10× vs CPU vision).

### 2. Single-Chip Inference, Zenoh Serving, VLM Planning, & Reward Models

| Workload | Backend / Engine | Measured Latency / Throughput | Accuracy vs PyTorch FP32 | Speedup vs CPU |
| :--- | :--- | :--- | :--- | :---: |
| **3.3B `π0.5` (`chunk`)** | `TT_LEROBOT_ENGINE=megakernel` ([`changh95/tt-pi-0.5`](https://github.com/changh95/tt-pi-0.5)) | **`53.55 ms`** (`sample_actions`) / **`55.3–56.4 ms`** (`predict_action_chunk`, **17.8–18.7 Hz**) | **`PCC = 0.999954`**, `MAE = 0.0061` | **14.2×** vs pre-Track-3 |
| **3.3B `π0.5` (`chunk` / `rtc_trained`)** | Built-in `ttnn` SigLIP-SO400M + `ttml` KV-cached Euler | **`255.6 ms`** (`chunk`) / **`265.4 ms`** (`rtc_trained delay=4`) | **`PCC = 0.999930`** (`chunk`), **`0.999272`** (`rtc`) | **2.97×** vs CPU vision |
| **SmolVLA (`chunk`)** | Built-in `ttnn` SigLIP + `ttml` KV-cached Euler | **`119.6 ms`** (`sample_actions`) / **`134.9 ms`** e2e | **`PCC = 0.999907`** | **3.31×** vs CPU vision |
| **SigLIP Vision Encoders** | `SigLIPVisionTTNN` (`512×512` SmolVLA / `224×224` SO400M) | **`18.2 ms`** (SmolVLA) / **`20.3 ms`** (`π0.5` SO400M) | **`PCC = 0.999714`** / **`0.999931`** | **14.3×** / **25.8×** |
| **System 2 VLM (`Qwen3-VL-4B`)** | `tt-lerobot-vlm-server` (traced decode, Chip 2) | **`12.6 ms`** ViT, **`76.5 ms`** prefill, **`46.9 tok/s`** decode | Unmodified `VlmPlanner` + `lerobot-annotate` (`33.4 s`/ep) | — |
| **Dual-Chip Interactive Rollout** | Chip 0 `PolicyServer` + Chip 2 `VLM` + unmodified `lerobot-rollout` | **`9.99 Hz` exact cadence** (`0/115` over-budget, `/vqa` `2.4 s`, `/autosteer` `1.2 s`) | 97/97 live Zenoh actions dispatched | — |
| **`Robometer-4B` (`tt-lerobot-score`)** | `ttnn` Qwen3-VL Prefill (1-chip / 4-chip episode-parallel) | **`16.61 fps`** (1-chip) → **`47.78 fps`** (4-chip, `2.88×` scaling) | **`PCC = 0.999859`**, `MAE = 0.0047` (1c vs 4c `max_diff=0.0`) | **14.9×** (1c) / **~43×** (4c) |
| **Zero-Shot `TOPReward`** | `ttnn` Qwen3-VL Prefill (BF16 + HiFi4) | **`0.867 s`** (5 video prefixes) | **`MAE = 0.0886 nats`** | **10.0×** |

### 3. Closed-Loop Simulation Verification (`gym_pusht/PushT-v0` on Blackhole)

Trained **`ACTPolicy`** (dilated `ResNet50` `6×6` spatial grid) from scratch on all `25,650` `lerobot/pusht` frames across **4 Blackhole chips** (`8,000` steps, `batch_size=64`, `l1_loss: 0.927 → 0.101`, `max_shard_diff = 0.0`), then evaluated closed-loop on **Blackhole Chip 0** via `tt-lerobot-eval` (`20` full 300-step episodes in **`18.39 s`**, `0.92 s/ep`):
- **`pc_success = 15.0%`** (`3/20` full `≥ 95%` IoU completions, episodes `0, 13, 16` reaching `1.000` reward)
- **`30%` (`6/20`)** of episodes exceeding `≥ 0.90` reward (`avg_max_reward = 0.580`, up to `0.624` at `n_action_steps=32`)

![Blackhole-trained ACT PushT Episode 0 full completion](docs/assets/act_pusht_ep0_success.png)

---

## Installation & Environment Setup

### 1. Prerequisites
- Tenstorrent Blackhole host (QuietBox 2 `2× p300c`, or single-chip `p150` / isolated `p300c` ASIC) with `TT-KMD` installed and Ubuntu 24.04 (Python 3.12).
- `tt-metal` built with `--build-tt-train` (handled automatically by `scripts/phase0_setup.sh`).

### 2. One-Shot Build & Virtual Environment Setup
```bash
git clone https://github.com/changh95/tt-lerobot.git
cd tt-lerobot

# Builds tt-metal + tt-train, creates unified Python 3.12 .venv with LeRobot v0.7+,
# PyTorch CPU, editable ttnn + ttml, Zenoh, gym-pusht, and installs tt-lerobot CLIs:
bash scripts/phase0_setup.sh
```

### 3. Optional: Enable the 53 ms `π0.5` Megakernel
```bash
# Clone beside tt-lerobot (auto-discovered at ../tt-pi-0.5, or override via TT_PI05_REPO):
git clone https://github.com/changh95/tt-pi-0.5.git ../tt-pi-0.5
```

### 4. Mandatory Environment Wrapper (`scripts/tt_env.sh`)
Always source `scripts/tt_env.sh` before invoking any Blackhole CLI or test:
```bash
# Single isolated Blackhole chip (0, 1, 2, or 3) — sets p150 MGD & KMD 2.9.0 guardrails:
source scripts/tt_env.sh 1chip 0

# All 4 QuietBox 2 chips (1×4 line-ring DDP fabric):
source scripts/tt_env.sh 4chip
```
See [`docs/porting/ENV.md`](docs/porting/ENV.md) for Linux 7.0 / `TT-KMD 2.9.0` details (`TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0`).

---

## Quickstart Tutorials (Copy-Paste Ready)

### 1. Train `SmolVLA` on 4 Blackhole Chips (SO-101 or PushT)
```bash
source scripts/tt_env.sh 4chip

# 4-chip DDP VLM LoRA + Action Expert fine-tuning with 4-chip Blackhole ttnn SigLIP:
.venv/bin/tt-lerobot-train \
  --dataset.repo_id lerobot/svla_so101_pickplace \
  --policy.path lerobot/smolvla_base \
  --rename_map '{"observation.images.up": "observation.images.camera1", "observation.images.side": "observation.images.camera2"}' \
  --empty_cameras 1 \
  --chips 4 --batch_size 16 --grad_accum_steps 1 --steps 500 \
  --lora_rank 8 --cache_vision --max_cached_samples 1024 \
  --save_freq 250 --output_dir outputs/smolvla_so101_4chip_lora
```
Resume any interrupted run with exact weights + `ttml` AdamW moments + LR schedule + RNG:
```bash
.venv/bin/tt-lerobot-train ... --steps 1000 \
  --resume_from outputs/smolvla_so101_4chip_lora/checkpoint_step_000250
```

### 2. Train 3.3B `π0.5` with PaliGemma-2B LoRA + Training-Time `RTC` on 4 Chips
```bash
source scripts/tt_env.sh 4chip

.venv/bin/tt-lerobot-train-pi05 \
  --dataset.repo_id lerobot/svla_so101_pickplace \
  --policy.path lerobot/pi05_base \
  --rename_map '{"observation.images.up": "observation.images.base_0_rgb", "observation.images.side": "observation.images.left_wrist_0_rgb"}' \
  --empty_cameras 1 \
  --chips 4 --batch_size 4 --grad_accum_steps 2 --steps 500 \
  --lora_rank 8 --rtc_training_max_delay 8 \
  --cache_vision --max_cached_samples 512 \
  --save_freq 250 --output_dir outputs/pi05_so101_4chip_lora_rtc
```

### 3. Train `ACTPolicy` on 4 Chips + Closed-Loop PushT Sim Evaluation
```bash
# Train ACT across all 25,650 PushT frames on 4 Blackhole chips:
source scripts/tt_env.sh 4chip
.venv/bin/tt-lerobot-train-act \
  --dataset.repo_id lerobot/pusht \
  --vision_backbone resnet50 --replace_final_stride_with_dilation \
  --chips 4 --batch_size 64 --steps 8000 \
  --chunk_size 32 --n_action_steps 16 \
  --lr 2e-4 --min_lr 1e-5 --warmup_steps 200 --kl_weight 1.0 --dropout 0.05 \
  --cache_vision --max_cached_samples 0 --num_workers 8 \
  --output_dir outputs/act_pusht_r50_4chip

# Evaluate closed-loop on Blackhole Chip 0 with MP4 rollout videos:
source scripts/tt_env.sh 1chip 0
SDL_VIDEODRIVER=dummy .venv/bin/tt-lerobot-eval \
  --policy_path outputs/act_pusht_r50_4chip/pretrained_model \
  --env_type pusht --n_episodes 20 --max_episode_steps 300 \
  --max_episodes_rendered 4 --output_dir outputs/eval_act_pusht_r50
```

### 4. Closed-Loop Reward Scoring (`Robometer-4B` / `TOPReward`) → `RABC` Weighted Training
```bash
# Score episodes across all 4 QuietBox 2 chips in parallel (writes native scores/robometer.parquet):
.venv/bin/tt-lerobot-score \
  --model_type robometer --model_path lerobot/Robometer-4B \
  --repo_id lerobot/svla_so101_pickplace --root /path/to/local_dataset \
  --image_key observation.images.up --num_chips 4 --overwrite

# Train with RA-BC weighting directly from those Robometer-4B scores:
source scripts/tt_env.sh 4chip
.venv/bin/tt-lerobot-train \
  --dataset.repo_id lerobot/svla_so101_pickplace --dataset.root /path/to/local_dataset \
  --rabc_score_name robometer --chips 4 --batch_size 16 --steps 500 \
  --output_dir outputs/smolvla_so101_rabc
```

### 5. Serve Policies Over Zenoh (Including 53 ms `π0.5` Megakernel)
```bash
source scripts/tt_env.sh 1chip 0

# Option A: SmolVLA (134.9 ms e2e)
.venv/bin/tt-lerobot-policy-server --config_path=examples/remote_inference/smolvla_so101_server.yaml

# Option B: 3.3B π0.5 with RTC(trained) (255.6 ms / 265.4 ms e2e)
.venv/bin/tt-lerobot-policy-server --config_path=examples/remote_inference/pi05_so101_rtc_server.yaml

# Option C: 3.3B π0.5 via changh95/tt-pi-0.5 Megakernel (53.5 ms, 18.7 Hz!)
TT_LEROBOT_ENGINE=megakernel .venv/bin/tt-lerobot-policy-server \
  --config_path=examples/remote_inference/pi05_megakernel_server.yaml
```

### 6. Dual-Chip Interactive Rollout (`lerobot-rollout --interactive=true`)
Run **System 1 (Chip 0)** and **System 2 (Chip 2)** simultaneously on QuietBox 2, and connect **unmodified upstream `lerobot-rollout`** (either with `SimRobot` PushT or a real SO-101 arm!):
```bash
# Terminal 1 — System 1 PolicyServer on Chip 0:
source scripts/tt_env.sh 1chip 0
.venv/bin/tt-lerobot-policy-server --config_path=examples/remote_inference/smolvla_pusht_server.yaml

# Terminal 2 — System 2 Qwen3-VL-4B OpenAI Server on Chip 2 (46.9 tok/s):
source scripts/tt_env.sh 1chip 2
.venv/bin/tt-lerobot-vlm-server --host 127.0.0.1 --port 8000

# Terminal 3 — Unmodified LeRobot interactive rollout (/start, /vqa, /subtask, /autosteer, /stop):
SDL_VIDEODRIVER=dummy .venv/bin/lerobot-rollout \
  --strategy.type=base --robot.type=sim --robot.env.type=pusht \
  --fps=10 --interactive=true --play_sounds=false \
  --rename_map='{"observation.images.image": "observation.images.camera1"}' \
  --inference.type=remote --inference.endpoint=tcp/127.0.0.1:7447 \
  --inference.deployment=smolvla-pusht-bh --inference.semantics=pusht-position-v1 \
  --planner.backend=openai --planner.api_base=http://127.0.0.1:8000/v1 \
  --planner.model_id=Qwen/Qwen3-VL-4B-Instruct --planner.api_key=EMPTY --planner.auto_serve=false
```
> For a **real SO-101 follower arm**, swap `--robot.type=sim --robot.env.type=pusht` with `--robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.cameras="..."` and serve `examples/remote_inference/pi05_so101_rtc_server.yaml` (or `pi05_megakernel_server.yaml`) on Chip 0.

Unmodified `lerobot-annotate` also targets Chip 2 directly:
```bash
.venv/bin/lerobot-annotate \
  --dataset.repo_id=lerobot/svla_so101_pickplace --episodes=[0] \
  --vlm.backend=openai --vlm.api_base=http://127.0.0.1:8000/v1 \
  --vlm.model_id=Qwen/Qwen3-VL-4B-Instruct --vlm.api_key=EMPTY --vlm.auto_serve=false
```

---

## CLI Reference

| CLI Entry Point | Purpose |
| :--- | :--- |
| `tt-lerobot-train` / `tt-lerobot-train-smolvla` | 1-chip & 4-chip DDP SmolVLA fine-tuning (+ LoRA, Blackhole SigLIP, RABC, resume, JSONL/Trackio/WandB) |
| `tt-lerobot-train-pi05` | 1-chip & 4-chip DDP 3.3B `π0.5` fine-tuning (+ PaliGemma LoRA, `RTC`, Blackhole SigLIP-SO400M, RABC, resume) |
| `tt-lerobot-train-act` | 1-chip & 4-chip DDP `ACTPolicy` training (+ dilated ResNet50, RABC, resume, JSONL/Trackio/WandB) |
| `tt-lerobot-policy-server` | Blackhole Zenoh `PolicyServer` (`SmolVLA`, `π0.5` `chunk`/`rtc_trained`, `ACT`, & 53 ms `π0.5` megakernel) |
| `tt-lerobot-vlm-server` | Native Blackhole `Qwen3-VL-4B-Instruct` OpenAI HTTP server (`VlmPlanner` + `lerobot-annotate`) |
| `tt-lerobot-score` | 1-chip & 4-chip episode-parallel `Robometer-4B` & zero-shot `TOPReward` dataset scorer |
| `tt-lerobot-eval` | Blackhole wrapper around unmodified `lerobot.scripts.lerobot_eval.eval_policy_all` + MP4 videos |

---

## Hardware Verification Suite

All 12 test modules have been executed and verified directly on QuietBox 2 hardware:

```bash
# Single-chip tests (run with Chip 0 isolated):
source scripts/tt_env.sh 1chip 0
.venv/bin/pytest tests/test_ops_parity.py -v -s
.venv/bin/pytest tests/test_smolvla_parity.py -v -s
.venv/bin/pytest tests/test_pi05_parity.py -v -s
.venv/bin/pytest tests/test_act_parity.py -v -s
.venv/bin/pytest tests/test_remote_policy_server.py -v -s
.venv/bin/pytest tests/test_pi05_megakernel_live.py -v -s
.venv/bin/pytest tests/test_siglip_and_eval.py -v -s

# Multi-process / Multi-chip tests (spawn isolated chip subprocesses internally):
.venv/bin/pytest tests/test_vlm_and_system2_system1.py -v -s
.venv/bin/pytest tests/test_robometer_parity.py -v -s
.venv/bin/pytest tests/test_rabc_and_resume.py -v -s
.venv/bin/pytest tests/test_interactive_rollout_dual_chip.py -v -s
```

---

## Documentation & Tracking
- Master plan: [`PLAN.md`](PLAN.md)
- Detailed milestone log & raw hardware results: [`PROGRESS.md`](PROGRESS.md)
- Architectural decisions (ADRs): [`docs/porting/DECISIONS.md`](docs/porting/DECISIONS.md)
- Host environment & KMD guardrails: [`docs/porting/ENV.md`](docs/porting/ENV.md)
- Numerical parity tolerances: [`docs/porting/TOLERANCES.md`](docs/porting/TOLERANCES.md)
