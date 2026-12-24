# tt-lerobot

Tenstorrent Blackhole backend for Hugging Face [LeRobot](https://github.com/huggingface/lerobot) (v0.7.1).
Built on `tt-metal` (`ttnn` persistent `generic_op` megakernels) and `tt-train` (`ttml`).
Exports native LeRobot checkpoints and publishes modular persistent megakernel packages to Hugging Face.

---

## Feature Completeness vs Upstream LeRobot v0.7.1

Audited directly against installed `lerobot==0.7.1` (31 registered policies, 4 reward models, 23 console CLIs).

**Coverage summary:**
- **Training / Serving / Reward / RL infrastructure**: **Core Done** (all 6 optimizers, all 7 LR schedulers, universal 4-chip DDP/FSDP & LoRA, both RTC `trained` & `guided` VJP, 4/4 reward models, Blackhole SAC & multi-policy Flow-GRPO)
- **Policies**: **19 / 31 Done in `tt-lerobot`** (**8** `ttml` Train+Infer + **11** new modular persistent `ttnn.generic_op` megakernels; **13** total persistent megakernel HF packages built here) + **3 / 31** standalone Blackhole packages ([`changh95/xvla-base-p150`](https://huggingface.co/changh95/xvla-base-p150), [`changh95/vla-jepa-base-p150`](https://huggingface.co/changh95/vla-jepa-base-p150), [`changh95/GR00T-N1.7-3B-p150`](https://huggingface.co/changh95/GR00T-N1.7-3B-p150)) = **22 / 31 Blackhole-verified** (**1 / 31 Partial**, **8 / 31 Not Ported**)
- **Reward models**: **4 / 4 Inference Done**, **2 / 2 Trainable Done** (`robometer` & `topreward` are inference-only upstream)
- **Compute CLIs**: **7 / 10 Done**, **1 / 10 Partial**, **2 / 10 Not Ported / N/A** (+ 13 pure-CPU/IO CLIs run unmodified; + 2 Blackhole extras)

---

### 1. Modular Persistent Megakernel Catalog (13 VLA & World/Video Action Models on HF)

All 13 packages separate **compiled preset geometry** (`CompiledPreset`: worker grid, cameras, prompt/action buckets) from **runtime parameters** (`RuntimeRequest`: fixed-address buffers, `num_steps`, `dt`, `CTRL_BUF`), replay from sealed **Metal traces** (`PersistentBufferRegistry.seal()`), run 100% on-device (including Blackhole Wan2.2 2D/3D VAE encoders for all WAM models), and are verified closed-loop in MuJoCo LIBERO on 1 Blackhole chip (`11 × 10` scalable grid) — **246 / 260 (`94.6%`) combined**. All 13 models are curated in the [Robotics Hugging Face Collection](https://huggingface.co/collections/changh95/robotics-6ab25a56189fd0c363cb8b7d).

| Policy | Family | Hugging Face Package | Persistent `generic_op` Stages | Closed-Loop LIBERO Result | Device / True E2E Latency |
| :--- | :---: | :--- | :--- | :---: | :---: |
| `smolvla` | VLA | [`changh95/smolvla-base-p150`](https://huggingface.co/changh95/smolvla-base-p150) | `SMOL_VISION`, `SMOL_PREFIX`, `SMOL_EXPERT` | **18/20 (`90.0%`)** Spatial | **`11.45 ms`** / `13.89 ms` E2E (`307.8 GB/s`) |
| `lawam` | WAM | [`changh95/lawam-base-p150`](https://huggingface.co/changh95/lawam-base-p150) | `Vision`, `Prefix`, `DINOv3`, `LAMDec`, `DiTPrep`, `DiTLoop` | **20/20 (`100.0%`)** Spatial | **`16.84 ms`** / `17.89 ms` E2E (`336.5 GB/s`) |
| `g05` | VLA | [`changh95/g05-base-p150`](https://huggingface.co/changh95/g05-base-p150) | `G05_VISION`, `G05_PREFIX` (GatedDeltaNet), `G05_EXPERT` | **19/20 (`95.0%`)** Spatial | **`26.55 ms`** / `28.45 ms` E2E (`362.3 GB/s`) |
| `pi0` | VLA | [`changh95/pi0-base-p150`](https://huggingface.co/changh95/pi0-base-p150) | `VISION`, `PREFIX`, `PI0_EXPERT` | **17/20 (`85.0%`)** Spatial | **`28.16 ms`** (`27.03` s32) / `29.12 ms` E2E (`330–360 GB/s`) |
| `evo1` | VLA | [`changh95/evo1-base-p150`](https://huggingface.co/changh95/evo1-base-p150) | `EVO_VISION`, `EVO_PREFIX`, `EVO_EXPERT` | **20/20 (`100.0%`)** Spatial | **`35.83 ms`** (`22.12 ms` @ N=10) / `38.54 ms` E2E |
| `molmoact2` | VLA | [`changh95/molmoact2-base-p150`](https://huggingface.co/changh95/molmoact2-base-p150) | `MOLMO_VISION`, `MOLMO_PREFIX`, `MOLMO_EXPERT` | **19/20 (`95.0%`)** Spatial | **`50.07 ms`** / `52.54 ms` E2E (`274.6 GB/s`) |
| `dm05` | VLA | [`changh95/dm05-base-p150`](https://huggingface.co/changh95/dm05-base-p150) | `DM05_VISION`, `DM05_PREFIX`, `DM05_EXPERT` | **20/20 (`100.0%`)** Spatial | **`58.97 ms`** / `61.36 ms` E2E (`351.3 GB/s`) |
| `fastwam` | WAM | [`changh95/fastwam-base-p150`](https://huggingface.co/changh95/fastwam-base-p150) | `VAE_ENC` (`5.26 ms`), `VIDEO_PREFILL`, `ACTION_LOOP` | **17/20 (`85.0%`)** Spatial | **`61.73 ms`** / `62.92 ms` E2E (`1.97 ms/act`) |
| `cosmos3_edge` | WAM | [`changh95/cosmos3-edge-base-p150`](https://huggingface.co/changh95/cosmos3-edge-base-p150) | `C3E_VAE_ENC` (`4.17 ms`), `C3E_PREFIX`, `C3E_GEN_DENOISE` | **19/20 (`95.0%`)** Spatial | **`170.34 ms`** (`59.1` @ N=10) / `173.09 ms` E2E (`391–405 GB/s`) |
| `pi0_fast` | VLA | [`changh95/pi0-fast-base-p150`](https://huggingface.co/changh95/pi0-fast-base-p150) | `VISION`, `PREFIX`, `FAST_DECODE` (on-device `lm_head`) | **19/20 (`95.0%`)** Spatial | **`188.47 ms`** (`4.93 ms/tok`, `428.7 GB/s`) / `190.26 ms` E2E |
| `longwam` | WAM | [`changh95/longwam-base-p150`](https://huggingface.co/changh95/longwam-base-p150) | `LW_VAE_ENC` (`T=13`, `40.7 ms`), `CLEAN_PREFILL`, `IMAGINE`, `ACTION_LOOP` | **19/20 (`95.0%`)** Spatial | **`279.11 ms`** (`165.9` v0) / `286.85 ms` E2E |
| `lingbot_va` | WAM | [`changh95/lingbot-va-base-p150`](https://huggingface.co/changh95/lingbot-va-base-p150) | `LVA_VAE_ENC` (`35.3 ms`), `VIDEO_LOOP`, `ACTION_LOOP`, `VID/ACT_COMMIT` | **20/20 (`100.0%`)** LIBERO-10 | **`340–404.5 ms`** / `411.69 ms` E2E (`25.7 ms/act`) |
| `cosmos3_nano` | WAM | [`changh95/cosmos3-nano-base-p150`](https://huggingface.co/changh95/cosmos3-nano-base-p150) | `C3N_VAE_ENC` (`4.26 ms`), `C3N_PREFIX`, `C3N_GEN_DENOISE` (16.45B MoT) | **19/20 (`95.0%`)** Spatial | **`713.62 ms`** (`235.0` @ N=10) / `716.67 ms` E2E (`177 TF`) |

Companion standalone Blackhole packages published previously: [`changh95/pi05-base-p150`](https://huggingface.co/changh95/pi05-base-p150) (`pi05`), [`changh95/xvla-base-p150`](https://huggingface.co/changh95/xvla-base-p150) (`xvla`), [`changh95/vla-jepa-base-p150`](https://huggingface.co/changh95/vla-jepa-base-p150) (`vla_jepa`), [`changh95/GR00T-N1.7-3B-p150`](https://huggingface.co/changh95/GR00T-N1.7-3B-p150) (`groot`).

---

### 2. All 31 Policies Registered in LeRobot v0.7.1

| Category | Policy (`--policy.type`) | Train (`ttml`) | Inference (Blackhole) | Multi-Chip | Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Imitation (4/4)** | `act`, `diffusion`, `vqbet`, `multi_task_dit` | Done | Done (`ttml`) | 4-chip DDP + FSDP | Done |
| **VLA — Train + Megakernel (3)** | `smolvla`, `pi0`, `pi05` | Done | Done (`11.5 / 28.2 / 49.3 ms` MK + `ttml` RTC) | 4-chip DDP + FSDP | Done |
| **VLA — Persistent Megakernel (5)** | `pi0_fast`, `evo1`, `dm05`, `g05`, `molmoact2` | Not Ported | Done (`ttnn.generic_op`, LIBERO `95–100%`) | 1-chip `11×10` | Done (Inference) |
| **VLA — Standalone HF Package (3)** | `xvla`, `vla_jepa`, `groot` | Not Ported | Done (standalone `changh95/*-p150`) | 1-chip `p150` | External Package |
| **WAM — Persistent Megakernel (6/7)** | `lawam`, `lingbot_va`, `cosmos3_edge`, `fastwam`, `longwam`, `cosmos3_nano` | Not Ported | Done (`ttnn.generic_op`, LIBERO `85–100%`) | 1-chip `11×10` | Done (Inference) |
| **RL (1/2)** | `gaussian_actor` | Done (`TTSACTrainer`) | Done (`ttml`) | 1-chip SAC | Done |
| **VLA (1)** | `fineart_vla` | Partial (`tt-lerobot-train-joint`) | Not Ported | 4-chip DDP + FSDP | Partial |
| **Remaining (8)** | `eo1`, `wall_x`, `wall_oss_05`, `lingbot_vla_v2`, `nat_vla`, `praxis`, `flux3`, `tdmpc` | Not Ported | Not Ported | — | Not Ported (no official LIBERO checkpoint / classic RL in `tt_rsl_rl`) |

---

### 3. Training, Serving, Reward Models & RL Features

| Feature Area | Status | Details |
| :--- | :---: | :--- |
| 1-chip & 4-chip DDP / FSDP + Activation Checkpointing | Done | Universal `apply_fsdp_to_model` across all 7 `tt-lerobot-train` policies (`max_shard_diff = 0.0`, 2.41B `pi05` unfreeze) |
| Universal LoRA (`--peft.method_type=LORA`) | Done | `ttml.modules.LoraModel` across all 7 `tt-lerobot-train` policies with merged export |
| All 6 upstream Optimizers & all 7 LR Schedulers | Done | Native `ttml.optimizers.AdamW` / `SGD` + C++ `param_groups`, `< 1e-9` exact upstream LR schedules |
| Dataset, EMA, RABC, Grad Accum, Inline Eval, Hub Push, DDP/FSDP Resume | Done | Bit-exact DDP & 4-chip FSDP resume (`step3_diff = 0.0`) |
| Real-Time Chunking (`RTC`: `mode="trained"` & `mode="guided"`) | Done | `trained` (`pi05`) + on-device Blackhole `ttml` VJP `guided` (`smolvla` `0.99996`, `pi0`, `pi05` `0.9982`) |
| Reward Models (`4/4` Inference, `2/2` Trainable) | Done | `robometer` (`14.9×`), `topreward` (`10.0×`), `sarm` (Train+Infer `0.999999`), `reward_classifier` (Train+Infer `0.99999`) |
| System 2 VLM (`Qwen3-VL-4B-Instruct`) & 4-Chip Cluster | Done | `46.9 tok/s` 1c / `58.7 tok/s` 2c TP (`tt-lerobot-vlm-server`, `tt-lerobot-cluster`) |
| RL: Blackhole `SAC` & Multi-Policy `GRPO` | Partial | `TTSACTrainer` (`0.99998`) & 5-policy `tt-lerobot-grpo` Done; gRPC HIL-SERL daemon not wrapped |
| Console CLIs (10 compute + 13 pure-CPU + 2 extras) | Done / Partial | `eval`, `policy-server`, `rollout`, `record`, `vlm-server`, `score`, `info`, `cluster`, `grpo` Done; `train` covers 7 policies + 2 rewards |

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
2. Verify your host and Blackhole devices:
   ```bash
   .venv/bin/tt-lerobot-info
   ```
3. Source the environment wrapper before every Blackhole command:
   ```bash
   source scripts/tt_env.sh 1chip 0      # Single chip (0, 1, 2, or 3)
   source scripts/tt_env.sh 2chip 2,3    # 2-chip TP on one p300c board
   source scripts/tt_env.sh 4chip        # All 4 chips (1x4 DDP / FSDP)
   ```

---

## How to Run

### Run a Modular Persistent Megakernel Server

```bash
source scripts/tt_env.sh 1chip 0
export PI05_DISPATCH=tensix

# Example: SmolVLA (11.5 ms), LaWAM (16.8 ms), G0.5 (26.6 ms), Pi-0 (28.2 ms), MolmoAct2 (50.1 ms), Cosmos3-Edge, etc.:
.venv/bin/python -m tt_lerobot.megakernel.smolvla.server --weights lerobot/smolvla_libero --port 20000
curl -s http://127.0.0.1:20000/health
curl -s http://127.0.0.1:20000/info
```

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
```

### Evaluate, Roll Out, Serve, Score & Run GRPO

```bash
# Simulation evaluation (exact upstream flags):
source scripts/tt_env.sh 1chip 0
MUJOCO_GL=egl .venv/bin/tt-lerobot-eval \
  --policy.path=outputs/pi05_libero_4chip/pretrained_model \
  --env.type=libero --env.task=libero_spatial --env.task_ids=[0] \
  --eval.n_episodes=10 --eval.batch_size=1 --output_dir=outputs/eval_libero

# Local Blackhole rollout (SimRobot or SO-101):
SDL_VIDEODRIVER=dummy .venv/bin/tt-lerobot-rollout \
  --robot.type=sim --robot.env.type=pusht \
  --policy.path=outputs/act_pusht_4chip/pretrained_model \
  --inference.type=sync --fps=10 --duration=30

# 4-chip cluster (2x PolicyServer on Chips 0,1 + 2-chip TP VLM on Chips 2,3):
.venv/bin/tt-lerobot-cluster --config examples/remote_inference/quietbox2_2chip_tp_vlm_plus_sys1.yaml

# 4-chip dataset reward scoring (robometer | topreward | sarm):
.venv/bin/tt-lerobot-score \
  --model_type robometer --model_path lerobot/Robometer-4B \
  --repo_id lerobot/svla_so101_pickplace --root /path/to/local_dataset \
  --image_key observation.images.up --num_chips 4 --overwrite

# Multi-policy GRPO / Flow-GRPO (Chip 0 Policy + Chip 1 Robometer-4B):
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
```

---

## Documentation

- Engineering plan: [`PLAN.md`](PLAN.md)
- Detailed benchmarks and milestone log: [`PROGRESS.md`](PROGRESS.md)
- Host environment and KMD guardrails: [`docs/porting/ENV.md`](docs/porting/ENV.md)
- Architectural decisions (ADRs): [`docs/porting/DECISIONS.md`](docs/porting/DECISIONS.md)
