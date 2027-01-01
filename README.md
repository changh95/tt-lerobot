# tt-lerobot

Tenstorrent Blackhole backend for Hugging Face [LeRobot](https://github.com/huggingface/lerobot) (v0.7.1), built on `tt-metal` (`ttnn` persistent megakernels) and `tt-train` (`ttml`).
Exports native LeRobot checkpoints and publishes modular persistent megakernel packages & OCI containers in the [Hugging Face Robotics Collection](https://huggingface.co/collections/changh95/robotics-6ab25a56189fd0c363cb8b7d).

---

## Feature Completeness

Audited against upstream `lerobot==0.7.1` (31 registered policies, 4 reward models, 23 console CLIs).

### Policies (28 / 31 LeRobot v0.7.1 + standalone `rdt2`)

| Category | Policies (`--policy.type`) | Train (`ttml`) | Inference (Blackhole) | Multi-Chip | OCI Container | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Imitation (4/4)** | `act`, `diffusion`, `vqbet`, `multi_task_dit` | Done | Done (`ttml`) | 4-chip DDP + FSDP | — | Done |
| **RL / Model-Based RL (2/2)** | `gaussian_actor` (SAC), `tdmpc` | Done | Done (`ttml`) | 1-chip | — | Done |
| **VLA — Train + Megakernel (8)** | `smolvla`, `pi0`, `pi05`*, `fineart_vla`, `xvla`, `vla_jepa`, `g05`, `groot` | Done (DDP, FSDP, LoRA) | Done (`ttnn.generic_op` + `ttml`) | 4-chip Train / 1-chip MK | Done (`p150`) | Done |
| **VLA — Megakernel (8 + `rdt2`)** | `nat_vla`, `evo1`, `molmoact2`, `wall_oss_05`, `dm05`, `eo1`, `lingbot_vla_v2`, `pi0_fast`, `rdt2` | Not Ported | Done (`ttnn.generic_op`) | 1-chip | Done (`p150`) | Done (Inference) |
| **WAM — Megakernel (6/7)** | `lawam`, `fastwam`, `cosmos3_edge`, `longwam`, `lingbot_va`, `cosmos3_nano` | Not Ported | Done (`ttnn.generic_op`) | 1-chip + `1×2`/`1×4` Fabric TP** | Done (`p150`, `p300x2`) | Done (Inference) |
| **Not Ported (3/31)** | `flux3`, `praxis`, `wall_x` | Not Ported | Not Ported | — | — | Gated HF (`flux3`, `praxis`) / legacy (`wall_x`) |

\* `pi05` persistent megakernel lives in companion repo [`changh95/tt-pi-0.5`](https://github.com/changh95/tt-pi-0.5).  
\*\* Multi-chip `1×2` (`p300c`) and `1×4` (`p300x2`) Fabric TP megakernels & OCI containers cover `cosmos3_nano`, `lingbot_va`, and `longwam`.

### Infrastructure, Rewards, RL & CLIs

| Feature Area | Status | Details |
| :--- | :---: | :--- |
| **Distributed Training (DDP / FSDP / AC)** | Done | 1-chip & 4-chip DDP/FSDP + activation checkpointing across all 13 `tt-lerobot-train` policies |
| **LoRA (`--peft.method_type=LORA`)** | Done | Native `ttml.modules.LoraModel` injection and merged checkpoint export |
| **Optimizers & LR Schedulers** | Done | All 6 upstream optimizers and all 7 upstream LR schedulers |
| **Training Pipeline Features** | Done | EMA, RABC sample weighting, gradient accumulation, eval split, inline sim eval, Hub push, DDP/FSDP resume |
| **Real-Time Chunking (RTC)** | Done | `mode="trained"` (`pi05`) and on-device VJP `mode="guided"` (`smolvla`, `pi0`, `pi05`) |
| **Reward Models (4/4)** | Done | Inference for `robometer`, `topreward`, `sarm`, `reward_classifier`; `ttml` training for `sarm` & `reward_classifier` |
| **System 2 VLM & Multi-Chip Cluster** | Done | `Qwen3-VL-4B-Instruct` OpenAI server (1-chip & 2-chip TP) and 4-chip `tt-lerobot-cluster` orchestrator |
| **Reinforcement Learning** | Done | Blackhole `SAC`, `TD-MPC`, multi-policy `GRPO` / Flow-GRPO, and gRPC distributed `HIL-SERL` (`tt-lerobot-rl-learner`, `tt-lerobot-rl-actor`) |
| **Console CLIs** | Done | `tt-lerobot-train`, `eval`, `policy-server`, `rollout`, `record`, `vlm-server`, `score`, `info`, `rl-learner`, `rl-actor`, `cluster`, `grpo` |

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

### Serve a Persistent Megakernel (Direct Python or OCI Container)

```bash
# Direct FastAPI server on Chip 0:
source scripts/tt_env.sh 1chip 0
export PI05_DISPATCH=tensix
.venv/bin/python -m tt_lerobot.megakernel.smolvla.server --weights lerobot/smolvla_libero --port 20000

# Or via tt-model-manager (all 26 megakernel repos ship schema-5.1 OCI containers):
tt-model serve changh95/smolvla-base-p150

curl -s http://127.0.0.1:20000/health
curl -s http://127.0.0.1:20000/info
```

### Train Policies & Reward Models (`tt-lerobot-train`)

```bash
# ACT on PushT (4-chip DDP, or --parallelism.dp_shard=4 for FSDP):
source scripts/tt_env.sh 4chip
.venv/bin/tt-lerobot-train \
  --policy.type=act --policy.push_to_hub=false \
  --dataset.repo_id=lerobot/pusht --dataset.eval_split=0.05 \
  --dataset.image_transforms.enable=true \
  --ema.type=constant --ema.decay=0.99 \
  --env.type=pusht --env_eval_freq=1000 --eval.n_episodes=10 \
  --parallelism.dp_replicate=4 --batch_size=32 --steps=4000 \
  --output_dir=outputs/act_pusht_4chip

# VLA fine-tuning with LoRA or 4-chip FSDP (pi05, fineart_vla, xvla, vla_jepa, g05, groot, ...):
source scripts/tt_env.sh 4chip
.venv/bin/tt-lerobot-train \
  --policy.path=lerobot/pi05_base --policy.push_to_hub=false \
  --dataset.repo_id=lerobot/libero_spatial_image \
  --rename_map='{"observation.images.wrist_image":"observation.images.image2"}' \
  --peft.method_type=LORA --peft.r=8 --peft.lora_alpha=16 \
  --parallelism.dp_shard=4 --batch_size=4 --accelerator.gradient_accumulation.steps=2 \
  --steps=400 --output_dir=outputs/pi05_libero_4chip
```

### Evaluate, Roll Out, Cluster, Score & RL

```bash
# Simulation evaluation:
source scripts/tt_env.sh 1chip 0
MUJOCO_GL=egl .venv/bin/tt-lerobot-eval \
  --policy.path=outputs/pi05_libero_4chip/pretrained_model \
  --env.type=libero --env.task=libero_spatial --env.task_ids=[0] \
  --eval.n_episodes=10 --eval.batch_size=1 --output_dir=outputs/eval_libero

# Local Blackhole rollout:
SDL_VIDEODRIVER=dummy .venv/bin/tt-lerobot-rollout \
  --robot.type=sim --robot.env.type=pusht \
  --policy.path=outputs/act_pusht_4chip/pretrained_model \
  --inference.type=sync --fps=10 --duration=30

# 4-chip cluster (PolicyServer + 2-chip TP VLM):
.venv/bin/tt-lerobot-cluster --config examples/remote_inference/quietbox2_2chip_tp_vlm_plus_sys1.yaml

# 4-chip reward scoring (robometer | topreward | sarm):
.venv/bin/tt-lerobot-score \
  --model_type robometer --model_path lerobot/Robometer-4B \
  --repo_id lerobot/svla_so101_pickplace --root /path/to/local_dataset \
  --image_key observation.images.up --num_chips 4 --overwrite

# Multi-policy GRPO / Flow-GRPO:
source scripts/tt_env.sh 1chip 0
SDL_VIDEODRIVER=dummy .venv/bin/tt-lerobot-grpo \
  --checkpoint_path outputs/act_pusht_4chip/pretrained_model \
  --reward_source robometer --robometer_chip 1 --output_dir outputs/grpo_act

# Distributed gRPC HIL-SERL (Learner on Blackhole + Actor):
source scripts/tt_env.sh 1chip 0
.venv/bin/tt-lerobot-rl-learner --host 127.0.0.1 --port 50051 --online_steps 500
.venv/bin/tt-lerobot-rl-actor --learner_host 127.0.0.1 --learner_port 50051 --num_episodes 20
```

### Run Tests

```bash
# Pure CPU unit tests (no Blackhole hardware required):
.venv/bin/pytest -m "not tt" -v

# Blackhole hardware parity & FSDP tests:
.venv/bin/pytest tests/test_track4_ttml.py -v -s
```

---

## Documentation

- Engineering plan: [`PLAN.md`](PLAN.md)
- Detailed benchmarks and milestone log: [`PROGRESS.md`](PROGRESS.md)
- Host environment and KMD guardrails: [`docs/porting/ENV.md`](docs/porting/ENV.md)
- Architectural decisions (ADRs): [`docs/porting/DECISIONS.md`](docs/porting/DECISIONS.md)
