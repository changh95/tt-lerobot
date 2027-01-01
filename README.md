# tt-lerobot

Tenstorrent Blackhole backend for Hugging Face [LeRobot](https://github.com/huggingface/lerobot) (v0.7.1).
Built on `tt-metal` (`ttnn` persistent `generic_op` megakernels) and `tt-train` (`ttml`).
Exports native LeRobot checkpoints and publishes modular persistent megakernel packages to Hugging Face.

---

## Feature Completeness vs Upstream LeRobot v0.7.1

Audited directly against installed `lerobot==0.7.1` (31 registered policies, 4 reward models, 23 console CLIs).

**Coverage summary:**
- **Training / Serving / Reward / RL infrastructure**: **Core Done** (all 6 optimizers, all 7 LR schedulers, universal 4-chip DDP/FSDP & LoRA, both RTC `trained` & `guided` VJP, 4/4 reward models, Blackhole SAC, TD-MPC, multi-policy Flow-GRPO, & gRPC distributed HIL-SERL `tt-lerobot-rl-learner` / `tt-lerobot-rl-actor`)
- **Policies**: **28 / 31 LeRobot v0.7.1 policies Blackhole-verified** (+ bonus standalone `rdt2` = **29 total**):
  - **14** `ttml` Train+Infer (`act`, `diffusion`, `vqbet`, `multi_task_dit`, `smolvla`, `pi0`, `pi05`, `fineart_vla`, `xvla`, `vla_jepa`, `g05`, `groot`, `tdmpc` in unified `tt-lerobot-train` + `gaussian_actor` SAC/HIL-SERL)
  - **22** modular persistent `ttnn.generic_op` megakernels in `tt_lerobot/megakernel/` + **`pi05`** (`28.43 ms`, **20/20 = 100%** LIBERO-Spatial) in [`changh95/tt-pi-0.5`](https://github.com/changh95/tt-pi-0.5) = **23** persistent megakernel policies (all **26 / 26** single-chip & `1×4` Fabric TP HF repos published as live-smoke-tested schema-5.1 OCI containers!)
  - Only **3 / 31** remain unported: gated `flux3` & `praxis` (HTTP 403) and legacy `wall_x` (superseded by `wall_oss_05`)
- **Reward models**: **4 / 4 Inference Done**, **2 / 2 Trainable Done** (`robometer` & `topreward` are inference-only upstream)
- **Compute CLIs**: **9 / 10 Done** (`train`, `eval`, `policy-server`, `rollout`, `record`, `vlm-server`, `score`, `info`, `rl-learner` / `rl-actor`), **1 / 10 N/A** (+ 13 pure-CPU/IO CLIs run unmodified; + 2 Blackhole extras `cluster`, `grpo`)

---

### 1. Modular Persistent Megakernel Catalog (22 In-Tree VLA & WAM Packages + `pi05`)

All 22 packages in `tt_lerobot/megakernel/` separate **compiled preset geometry** (`CompiledPreset`: `11×10` scalable Tensix grid, cameras, prompt/action buckets) from **runtime parameters** (`RuntimeRequest`: fixed-address buffers, `num_steps`, `dt`, `CTRL_BUF`), replay from sealed **Metal traces** (`PersistentBufferRegistry.seal()`), satisfy the `< 128 KiB` 5-RISC ELF ring gate, and run 100% on-device (including Blackhole Wan2.2 2D/3D VAE encoders for all WAMs). Across the **18** in-tree LIBERO-verified models (+ `pi05` in `tt-pi-0.5`), closed-loop MuJoCo LIBERO achieves **338 / 360 (`93.9%`)** in-tree (**358 / 380 = `94.2%`** incl. `pi05`). Every published package (**26 / 26** — `23` single-chip `p150` + `3` multi-chip `p300x2`) ships live Blackhole video demos and live-silicon smoke-tested **schema-5.1 OCI containers (`image/`)** in the [Robotics Hugging Face Collection](https://huggingface.co/collections/changh95/robotics-6ab25a56189fd0c363cb8b7d).

| Policy | Family | Package / HF Repo | Persistent `generic_op` Stages | Verified Accuracy / Parity | Device / True E2E Latency |
| :--- | :---: | :--- | :--- | :---: | :---: |
| `smolvla` | VLA | [`changh95/smolvla-base-p150`](https://huggingface.co/changh95/smolvla-base-p150) | `SMOL_VISION`, `SMOL_PREFIX`, `SMOL_EXPERT` | **18/20 (`90.0%`)** Spatial | **`11.45 ms`** / `13.89 ms` E2E (`307.8 GB/s`) |
| `vla_jepa` | VLA | [`changh95/vla-jepa-base-p150`](https://huggingface.co/changh95/vla-jepa-base-p150) | `VISION`, `PREFIX`, `EXPERT` (bfp8 + OCI) | **20/20 (`100.0%`)** Spatial | **`13.09 ms`** / `14.67 ms` E2E (`228.7 GB/s`) |
| `lawam` | WAM | [`changh95/lawam-base-p150`](https://huggingface.co/changh95/lawam-base-p150) | `Vision`, `Prefix`, `DINOv3`, `LAMDec`, `DiTPrep`, `DiTLoop` | **20/20 (`100.0%`)** Spatial | **`16.84 ms`** / `17.89 ms` E2E (`336.5 GB/s`) |
| `groot` | VLA | [`changh95/GR00T-N1.7-3B-p150`](https://huggingface.co/changh95/GR00T-N1.7-3B-p150) (`groot_n17`) | `GR00T_VISION`, `GR00T_PREFIX`, `GR00T_ADAPTER`, `GR00T_DIT` (OCI) | **19/20 (`95.0%`)** Spatial · 12/12 DROID | **`23.97 ms`** / `25.17 ms` E2E (`39.7 Hz`, DROID `26.72 ms`) |
| `g05` | VLA | [`changh95/g05-base-p150`](https://huggingface.co/changh95/g05-base-p150) | `G05_VISION`, `G05_PREFIX` (GatedDeltaNet), `G05_EXPERT` | **19/20 (`95.0%`)** Spatial | **`26.55 ms`** / `28.45 ms` E2E (`362.3 GB/s`) |
| `pi0` | VLA | [`changh95/pi0-base-p150`](https://huggingface.co/changh95/pi0-base-p150) | `VISION`, `PREFIX`, `PI0_EXPERT` | **17/20 (`85.0%`)** Spatial | **`28.16 ms`** (`27.03` s32) / `29.12 ms` E2E (`330–360 GB/s`) |
| `nat_vla` | VLA | [`changh95/nat-vla-base-p150`](https://huggingface.co/changh95/nat-vla-base-p150) | `NAT_VISION`, `NAT_PREFIX` (LFM2), `NAT_DECODE` (25.6k NAT, OCI) | **13/20 (`65.0%`)** Spatial (`70/70` tok, `PCC 1.0000`) | **`28.26 ms`** (`35.4 Hz`, `1.55 ms/tok`, `379.2 GB/s`) |
| `rdt2`\* | VLA | [`changh95/rdt2-base-p150`](https://huggingface.co/changh95/rdt2-base-p150) | `RDT2_VISION`, `RDT2_PREFIX`, `RDT2_EXPERT` (4.75B, OCI) | **9/16 (`56.3%`)** RoboTwin 2.0 (`PCC 0.999796`) | **`31.73 ms`** (`31.5 Hz`, `322×` CPU) |
| `evo1` | VLA | [`changh95/evo1-base-p150`](https://huggingface.co/changh95/evo1-base-p150) | `EVO_VISION`, `EVO_PREFIX`, `EVO_EXPERT` | **20/20 (`100.0%`)** Spatial | **`35.83 ms`** (`22.12 ms` @ N=10) / `38.54 ms` E2E |
| `fineart_vla` | VLA | [`changh95/fineart-vla-base-p150`](https://huggingface.co/changh95/fineart-vla-base-p150) | `VISION`, `PREFIX`, `FINEART_EXPERT`, `SUBTASK_DECODE` (257k) | **FineART demo** (Sys2 `255/255` · Sys1 `0.9997`) | **Sys1 `44.82 ms`** (`196.6×`) / **Sys2 `6.10 ms/tok`** (`437.3 GB/s`) |
| `molmoact2` | VLA | [`changh95/molmoact2-base-p150`](https://huggingface.co/changh95/molmoact2-base-p150) | `MOLMO_VISION`, `MOLMO_PREFIX`, `MOLMO_EXPERT` | **19/20 (`95.0%`)** Spatial | **`50.07 ms`** / `52.54 ms` E2E (`274.6 GB/s`) |
| `wall_oss_05` | VLA | [`changh95/wall-oss-0.5-base-p150`](https://huggingface.co/changh95/wall-oss-0.5-base-p150) | `W05_VISION`, `W05_PREFIX`, `W05_EXPERT` (4.1B 36L MoT) | **X2Real demo** (`PCC 0.999362`, 730 fr) | **`55.01 ms`** @ N=10 (`314.7 GB/s` Exp, `63.7×` CPU) |
| `dm05` | VLA | [`changh95/dm05-base-p150`](https://huggingface.co/changh95/dm05-base-p150) | `DM05_VISION`, `DM05_PREFIX`, `DM05_EXPERT` | **20/20 (`100.0%`)** Spatial | **`58.97 ms`** / `61.36 ms` E2E (`351.3 GB/s`) |
| `fastwam` | WAM | [`changh95/fastwam-base-p150`](https://huggingface.co/changh95/fastwam-base-p150) | `VAE_ENC` (`5.26 ms`), `VIDEO_PREFILL`, `ACTION_LOOP` | **17/20 (`85.0%`)** Spatial | **`61.73 ms`** / `62.92 ms` E2E (`1.97 ms/act`) |
| `xvla` | VLA | [`changh95/xvla-base-p150`](https://huggingface.co/changh95/xvla-base-p150) | `XVLA_VISION` (DaViT), `XVLA_PREFIX` (BART), `XVLA_ACTION_LOOP` (OCI) | **20/20 (`100.0%`)** Spatial | **`75.93–79.67 ms`** (`34.2 ms` @ N=1) |
| `eo1` | VLA | [`changh95/eo1-base-p150`](https://huggingface.co/changh95/eo1-base-p150) | `EO1_VISION`, `EO1_PREFIX`, `EO1_DENOISE_LOOP` (shared 3.01 GB) | **BridgeDataV2 demo** (`PCC 0.999988`, `8.18 mm` GT) | **`118.61 ms`** @ N=10 (`8.47 ms/step`, `355.9 GB/s`, `68.8×` CPU) |
| `lingbot_vla_v2` | VLA | [`changh95/lingbot-vla-v2-base-p150`](https://huggingface.co/changh95/lingbot-vla-v2-base-p150) | `LBV2_VISION`, `LBV2_PREFIX`, `LBV2_EXPERT` (6.38B 36L Sparse-MoE) | **20/20 (`100.0%`)** Spatial · 15/15 RoboTwin | **`141.48 ms`** / `142.57 ms` E2E (`58.7–70.1×` CPU) |
| `cosmos3_edge` | WAM | [`changh95/cosmos3-edge-base-p150`](https://huggingface.co/changh95/cosmos3-edge-base-p150) | `C3E_VAE_ENC` (`4.17 ms`), `C3E_PREFIX`, `C3E_GEN_DENOISE` | **19/20 (`95.0%`)** Spatial | **`170.34 ms`** (`59.1` @ N=10) / `173.09 ms` E2E (`391–405 GB/s`) |
| `pi0_fast` | VLA | [`changh95/pi0-fast-base-p150`](https://huggingface.co/changh95/pi0-fast-base-p150) | `VISION`, `PREFIX`, `FAST_DECODE` (on-device `lm_head`) | **19/20 (`95.0%`)** Spatial | **`188.47 ms`** (`4.93 ms/tok`, `428.7 GB/s`) / `190.26 ms` E2E |
| `longwam` | WAM | [`changh95/longwam-base-p150`](https://huggingface.co/changh95/longwam-base-p150) | `LW_VAE_ENC` (`T=13`, `40.7 ms`), `CLEAN_PREFILL`, `IMAGINE`, `ACTION_LOOP` | **19/20 (`95.0%`)** Spatial | **`279.11 ms`** (`165.9` v0) / `286.85 ms` E2E |
| `lingbot_va` | WAM | [`changh95/lingbot-va-base-p150`](https://huggingface.co/changh95/lingbot-va-base-p150) | `LVA_VAE_ENC` (`35.3 ms`), `VIDEO_LOOP`, `ACTION_LOOP`, `VID/ACT_COMMIT` | **20/20 (`100.0%`)** LIBERO-10 | **`340–404.5 ms`** / `411.69 ms` E2E (`25.7 ms/act`) |
| `cosmos3_nano` | WAM | [`changh95/cosmos3-nano-base-p150`](https://huggingface.co/changh95/cosmos3-nano-base-p150) | `C3N_VAE_ENC` (`4.26 ms`), `C3N_PREFIX`, `C3N_GEN_DENOISE` (16.45B MoT) | **19/20 (`95.0%`)** Spatial | **`713.62 ms`** (`235.0` @ N=10) / `716.67 ms` E2E (`177 TF`) |

\*`rdt2` (`RDT2-FM` 4.75B stereo bimanual VLA) is an additional in-tree persistent megakernel beyond LeRobot v0.7.1's 31 registered choices.
Companion **`pi05`** persistent megakernel ([`changh95/tt-pi-0.5`](https://github.com/changh95/tt-pi-0.5) / [`changh95/pi05-base-p150`](https://huggingface.co/changh95/pi05-base-p150) + OCI container, digest `f92adcc094d034c6`): **`28.43 ms`** `c2_l32_s32` / **`29.30 ms`** `c2_l64_s64` (`28.80 ms` E2E), **20/20 (`100.0%`)** LIBERO-Spatial!

### 1b. Multi-Chip Fabric TP World Action Models (`fabric_tp`: `116.6 GB/s` `1×2` · `330.5 GB/s` `1×4` `p300x2`)

Reusable in-kernel L1-to-L1 Blackhole Fabric AllReduce library (`tt_lerobot/megakernel/fabric_tp/`, digest `b0098676ad66fd1a`) reaches **`116.63 GB/s`** bidirectional on `1×2` (`FABRIC_1D`, `40.5 µs/AR`) and **`330.46 GB/s`** aggregate Ethernet wire BW on `1×4` (`FABRIC_2D_TORUS_X`, `77.1–114.2 µs/AR`, `0.0` diff across 50 Metal trace replays), scaling our 3 largest World Action Models across QuietBox 2 (`2× p300c`):

| Multi-Chip TP Package / HF Repo | 1-Chip (`1×1`) | 2-Chip (`1×2` `p300c`) | **4-Chip (`1×4` `p300x2`)** | DRAM / Chip (`1c → 2c → 4c`) | 4-Chip Closed-Loop LIBERO |
| :--- | :---: | :---: | :---: | :---: | :---: |
| [`cosmos3-nano-base-p300x2`](https://huggingface.co/changh95/cosmos3-nano-base-p300x2) (16.45B MoT) | `713.6 ms` (`235` N10) | `470.6 ms` (`157` N10) | **`386.96 ms`** dev / `390.1 ms` E2E (`130.6` N10, **`1.84×`**) | `14.8 → 8.06 → 4.65 GiB` | **20/20 (`100.0%`)** Spatial |
| [`lingbot-va-base-p300x2`](https://huggingface.co/changh95/lingbot-va-base-p300x2) (5B + 3D VAE) | `404.5 ms` (`340` kv14) | `273.6 ms` (`235` kv14) | **`238.27 ms`** dev / `249.5 ms` E2E (`204.0` kv14, **`15.6 ms/act`**) | `6.7 → 3.55 → 2.23 GiB` | **19/20 (`95.0%`)** LIBERO-10 |
| [`longwam-base-p300x2`](https://huggingface.co/changh95/longwam-base-p300x2) (5B + 3D VAE) | `279.1 ms` (`166` v0) | `213.3 ms` (`133` v0) | **`202.30 ms`** dev / `211.0 ms` E2E (`128.1` v0, **`1.37×`**) | `7.14 → 3.88 → 2.35 GiB` | **19/20 (`95.0%`)** Spatial |

### 1c. Multi-Simulator Closed-Loop Benchmarks (Beyond LIBERO-Spatial: 5 Simulators, 14 Showcases)

Beyond MuJoCo LIBERO-Spatial & LIBERO-10 (`345/360 = 95.8%`), our Blackhole megakernels & `ttml` policies are verified closed-loop across **5 additional diverse simulator suites** on QuietBox 2 (MuJoCo EGL + SAPIEN 2.2/3.0 on AMD Radeon Vulkan, zero CUDA GPU):

| Simulator | Model / HF Repo | Checkpoint | Parity PCC (vs FP32) | Closed-Loop Success | Blackhole Device Latency |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **RoboTwin 2.0** *(SAPIEN 3 dual-arm)* | [`smolvla-base-p150`](https://huggingface.co/changh95/smolvla-base-p150) | `lerobot/smolvla_robotwin` | `0.999961` | **13/16 (`81.3%`)** (8 tasks) | **`15.37 ms`** (`58.4×` CPU) |
| **RoboTwin 2.0** *(SAPIEN 3 dual-arm)* | [`g05-base-p150`](https://huggingface.co/changh95/g05-base-p150) | `lerobot/g05_robotwin20` | `0.999982` | **12/16 (`75.0%`)** (8 tasks) | **`29.61 ms`** (`128.9×` CPU) |
| **RoboTwin 2.0** *(SAPIEN 3 dual-arm)* | [`lingbot-vla-v2-base-p150`](https://huggingface.co/changh95/lingbot-vla-v2-base-p150) | `lerobot/lingbot_vla_v2_robotwin` | `0.999995` | **12/16 (`75.0%`)** (8 tasks) | **`147.18 ms`** (`68.1×` CPU) |
| **RoboTwin 2.0** *(SAPIEN 3 dual-arm)* | [`rdt2-base-p150`](https://huggingface.co/changh95/rdt2-base-p150) | `zaleni/RDT2-RoboTwin-Full` | `0.999796` | **9/16 (`56.3%`)** (4 tasks; `open_microwave` 4/4) | **`31.73 ms`** (`31.5 Hz`, `322×` CPU) |
| **SimplerEnv** *(SAPIEN 2.2 WidowX)* | [`eo1-base-p150`](https://huggingface.co/changh95/eo1-base-p150) | `IPEC-COMMUNITY/eo1-qwen25_vl-bridge` | `0.999964` | **13/20 (`65.0%`)** (4/4 tasks) | **`118.90 ms`** |
| **SimplerEnv** *(SAPIEN 2.2 WidowX)* | [`xvla-base-p150`](https://huggingface.co/changh95/xvla-base-p150) | `lerobot/xvla-widowx` | `0.999950` | **12/20 (`60.0%`)** (`table_1: 80%`) | **`63.62 ms`** |
| **SimplerEnv** *(SAPIEN 2.2 WidowX)* | [`vla-jepa-base-p150`](https://huggingface.co/changh95/vla-jepa-base-p150) | `lerobot/VLA-JEPA-SimplerEnv` | `0.999514` | **11/20 (`55.0%`)** (4/4 tasks) | **`11.38 ms` (`88 Hz`)** |
| **RoboCasa365** *(MuJoCo kitchen)* | [`pi05-base-p150`](https://huggingface.co/changh95/pi05-base-p150) | `lerobot/pi05_robocasa` | `0.998599` | **9/20 (`45.0%`)** (6 tasks) | **`39.81 ms` (`25.1 Hz`)** |
| **RoboCasa365** *(MuJoCo kitchen)* | [`smolvla-base-p150`](https://huggingface.co/changh95/smolvla-base-p150) | `lerobot/smolvla_robocasa` | `0.999938` | **6/20 (`30.0%`)** (5 tasks) | **`15.40 ms` (`64.9 Hz`)** |
| **Meta-World MT50** *(MuJoCo)* | [`pi05-base-p150`](https://huggingface.co/changh95/pi05-base-p150) | `tiantianx/pi05_metaworld` | `0.997965` | **15/20 (`75.0%`)** (9/10 tasks) | **`25.28 ms` (`39.6 Hz`)** |
| **Meta-World MT50** *(MuJoCo)* | [`smolvla-base-p150`](https://huggingface.co/changh95/smolvla-base-p150) | `lerobot/smolvla_metaworld` | `0.999758` | **12/20 (`60.0%`)** (7/10 tasks) | **`10.58 ms` (`94.6 Hz`)** |
| **ALOHA Sim** *(MuJoCo ViperX)* | [`pi0-base-p150`](https://huggingface.co/changh95/pi0-base-p150) / `smolvla` / `ACT (ttml)` | `pi0_aloha` / `smolvla_aloha` / `act_aloha` | `0.9971–0.9999` | **8/20** (`pi0`) · **13/20** (`ACT`) · **4/30** (`smolvla`) | **`10.57–34.58 ms`** |

---

### 2. All 31 Policies Registered in LeRobot v0.7.1

| Category | Policy (`--policy.type`) | Train (`ttml`) | Inference (Blackhole) | Multi-Chip | Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Imitation (4/4)** | `act`, `diffusion`, `vqbet`, `multi_task_dit` | Done | Done (`ttml`) | 4-chip DDP + FSDP | Done |
| **RL / Model-Based RL (2/2)** | `gaussian_actor` (`SAC`), `tdmpc` (`3,685 samp/s`, `28.2 ms` CEM `4.56×`) | Done | Done (`ttml` / CEM-MPPI) | 1-chip | Done |
| **VLA — Train + Megakernel (8)** | `smolvla`, `pi0`, `pi05`, `fineart_vla`, `xvla`, `vla_jepa`, `g05`, `groot` | Done (`tt-lerobot-train`, LoRA + 4-chip FSDP) | Done (`11.45–75.9 ms` MK + `ttml` RTC) | 4-chip DDP + FSDP | Done |
| **VLA — Persistent Megakernel (8)** | `nat_vla`, `evo1`, `molmoact2`, `wall_oss_05`, `dm05`, `eo1`, `lingbot_vla_v2`, `pi0_fast` | Not Ported | Done (`ttnn.generic_op`, `28.3–188.5 ms`) | 1-chip `11×10` | Done (Inference) |
| **WAM — Persistent Megakernel (6/7)** | `lawam`, `fastwam`, `cosmos3_edge`, `longwam`, `lingbot_va`, `cosmos3_nano` | Not Ported | Done (`ttnn.generic_op`, LIBERO `85–100%`) | 1-chip `11×10` + `1×2` & `1×4` Fabric TP | Done (Inference) |
| **Not Ported (3/31)** | `flux3`, `praxis`, `wall_x` | Not Ported | Not Ported | — | Gated HF (`HTTP 403`: `flux3`, `praxis`) / legacy (`wall_x`, superseded by `wall_oss_05`) |

---

### 3. Training, Serving, Reward Models & RL Features

| Feature Area | Status | Details |
| :--- | :---: | :--- |
| 1-chip & 4-chip DDP / FSDP + Activation Checkpointing | Done | Universal `apply_fsdp_to_model` across `tt-lerobot-train` policies (`max_shard_diff = 0.0`, 2.41B `pi05` unfreeze) |
| Universal LoRA (`--peft.method_type=LORA`) | Done | `ttml.modules.LoraModel` across `tt-lerobot-train` policies with merged export |
| All 6 upstream Optimizers & all 7 LR Schedulers | Done | Native `ttml.optimizers.AdamW` / `SGD` + C++ `param_groups`, `< 1e-9` exact upstream LR schedules |
| Dataset, EMA, RABC, Grad Accum, Inline Eval, Hub Push, DDP/FSDP Resume | Done | Bit-exact DDP & 4-chip FSDP resume (`step3_diff = 0.0`) |
| Real-Time Chunking (`RTC`: `mode="trained"` & `mode="guided"`) | Done | `trained` (`pi05`) + on-device Blackhole `ttml` VJP `guided` (`smolvla` `0.99996`, `pi0`, `pi05` `0.9982`) |
| Reward Models (`4/4` Inference, `2/2` Trainable) | Done | `robometer` (`14.9×`), `topreward` (`10.0×`), `sarm` (Train+Infer `0.999999`), `reward_classifier` (Train+Infer `0.99999`) |
| System 2 VLM (`Qwen3-VL-4B-Instruct`) & 4-Chip Cluster | Done | `46.9 tok/s` 1c / `58.7 tok/s` 2c TP (`tt-lerobot-vlm-server`, `tt-lerobot-cluster`) |
| RL: Blackhole `SAC`, `TD-MPC`, `GRPO` & gRPC `HIL-SERL` | Done | `TTSACTrainer` (`0.99998`), `TDMPCTTML` (`3,685 samp/s`, `28.2 ms` CEM), 5-policy `tt-lerobot-grpo`, & wire-compatible gRPC `tt-lerobot-rl-learner` / `tt-lerobot-rl-actor` |
| Console CLIs (10 compute + 13 pure-CPU + 2 extras) | Done | `train` (13 policies + 2 rewards), `eval`, `policy-server`, `rollout`, `record`, `vlm-server`, `score`, `info`, `rl-learner`, `rl-actor`, `cluster`, `grpo` |

![Blackhole-trained pi0.5 LIBERO Spatial closed-loop rollout via 28.4 ms megakernel](docs/assets/pi05_libero_spatial_success.png)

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
