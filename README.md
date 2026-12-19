# tt-lerobot

Bringing **Hugging Face [LeRobot](https://github.com/huggingface/lerobot) (v0.7+)** to **Tenstorrent Blackhole** hardware using the active native Tenstorrent stack (`tt-metal` / `ttnn`, `tt-train` / `ttml`, and `vLLM TT Plugin` / `tt-inference-server` — **no** `tt-xla` or `tt-blacksmith`).

## Target Hardware
- **Primary Development Host**: Tenstorrent QuietBox 2 (`2× p300c` dual-ASIC boards = 4 Blackhole chips, 2×2 ring mesh `P300_X2`), AMD Ryzen 7 9700X, 249 GiB RAM, Ubuntu 24.04.4 LTS (Python 3.12).
- **Single-Chip Compatibility**: All single-chip paths also target Blackhole P150 / single P300 ASIC.

## Active Roadmap
See [`PLAN.md`](PLAN.md) for the detailed engineering plan and [`PROGRESS.md`](PROGRESS.md) for the live execution log.

| Priority | Track | Stack | Status |
| :--- | :--- | :--- | :--- |
| **1 (Active)** | **`lerobot-train` on Blackhole** (`ACT` / DiT / VLA Action Expert & LoRA fine-tuning, 1-chip & 4-chip DDP/FSDP) | `tt-train` (`ttml`) + `LeRobotDataset` v3 | Phase 0 (Environment & Build) |
| **2** | **`lerobot-policy-server` (Zenoh) + `RTC (trained)`** | `ttnn` + Zenoh + `lerobot_policy_*` plugin | Planned |
| **3** | **4-Chip System 2 (VLM Planner) + System 1 (VLA) & `lerobot-annotate`** | `vLLM TT Plugin` (`Qwen3.6-27B` / `Qwen3-VL`) + `ttnn` | Planned |
| **4** | **`Robometer-4B` (`lerobot-score`) Reward Model** | `ttnn` (`Qwen3-VL-4B` prefill) | Planned |
