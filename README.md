# tt-lerobot

Bringing **Hugging Face [LeRobot](https://github.com/huggingface/lerobot) (v0.7+)** to **Tenstorrent Blackhole** using Tenstorrent's active native stack (**`tt-metal` / `ttnn`**, **`tt-train` / `ttml`**, and **`vLLM TT Plugin` / `tt-inference-server`** — no `tt-xla` or `tt-blacksmith`).

> Complements [`changh95/tt_rsl_rl`](https://github.com/changh95/tt_rsl_rl) (which covers parallel-sim PPO/SAC/Distillation RL on Blackhole) by targeting **dataset-driven VLA & Transformer/DiT policy training (`lerobot-train`), Zenoh remote serving (`lerobot-policy-server` + `RTC`), VLM planning/annotation, and reward models (`Robometer-4B`)**.

## Target Hardware
- **Primary Host**: Tenstorrent QuietBox 2 (`2× p300c` = 4 Blackhole chips, `P300_X2` 2×2 ring mesh), AMD Ryzen 7 9700X, 249 GiB RAM, Ubuntu 24.04.4 LTS (Python 3.12).
- **Single-Chip Compatibility**: Single-chip paths target Blackhole P150 / isolated P300c ASIC.

## Documentation & Tracking
- Master plan: [`PLAN.md`](PLAN.md)
- Live progress log: [`PROGRESS.md`](PROGRESS.md)
- Architectural decisions (ADRs): [`docs/porting/DECISIONS.md`](docs/porting/DECISIONS.md)
- Host environment & guardrails: [`docs/porting/ENV.md`](docs/porting/ENV.md)

## Roadmap

| Priority | Track | Stack | Status |
| :--- | :--- | :--- | :--- |
| **1** | **`lerobot-train` on Blackhole** — VLA LoRA & Action Expert fine-tuning (**`SmolVLA` & `π0.5`**, 1-chip & 4-chip DDP + Training-Time `RTC`) | `tt-train` (`ttml`) + unmodified `lerobot` | **Done** (`phase-3-done`: `SmolVLA` + `π0.5` 3.3B 4-chip DDP) |
| **2** | **`lerobot-policy-server` (Zenoh) + `RTC (trained)`** | `ttnn` SigLIP + `ttml` KV-cached Euler + Zenoh (`PolicyServer`) | **Done** (`priority-2-done` + `track-3-done`: `134.9 ms` SmolVLA, `255.6 ms` 3.3B `π0.5`, live Zenoh `chunk` & `rtc_trained` PASS) |
| **3** | **Dual-Chip System 2 (VLM Planner) + System 1 (VLA) & `lerobot-annotate`** | Native Blackhole `ttnn` (`Qwen3-VL-4B`, `46.9 tok/s`) + `ttml` Zenoh | **Done** (`priority-3-done`: `VlmPlanner`, `lerobot-annotate`, & simultaneous Chip 2 + Chip 0 PASS) |
| **4** | **`Robometer-4B` (`lerobot-score`) + `TOPReward` Reward Models** | Native Blackhole `ttnn` (`Qwen3-VL-4B` prefill, 1-chip & 4-chip) | **Done** (`priority-4-done`: `Robometer-4B` `0.99986` PCC / `14.9×`, `TOPReward` `0.089` nats / `10.0×`, 4-chip `47.8 fps` PASS) |
| **5** | **Inference & Eval Deepening** — On-device Blackhole `SigLIP`, `tt-pi-0.5` adapter, sim eval | `ttnn` (`SigLIP` `25.8×`) + `tt-lerobot-eval` (`lerobot-eval`) | **Done** (`track-3-done`: `SigLIP` `0.99993` PCC / `3×` e2e speedup, `tt-pi-0.5` adapter, & `PushT-v0` closed-loop eval PASS) |
