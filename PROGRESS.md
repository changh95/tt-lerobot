# Progress Log

---

## 2027-01-01 (Part 2) — 100% Training Feature Completeness (`tt-lerobot-train` 13 → 27 + SAC = 28 / 28 Ported Policies)

Expanded native Blackhole `ttml` training (`1-chip`, `LoRA`, `4-chip DDP/FSDP`, `lossless LeRobot checkpoint export`) across **all 14 remaining unported VLAs and WAMs**, achieving **28 / 28** ported LeRobot v0.7.1 policies with **both** `Train (ttml): Done` and `Inference: Done`:

- **Shared `ttml` Ops Added**:
  - `tt_lerobot/ops/norms.py`: `StandardRMSNorm` (ones-initialized Llama/Qwen/LFM2/Wan/Cosmos3/MolmoAct2 RMSNorm), `AffineLayerNorm`, `NonAffineLayerNorm`.
  - `tt_lerobot/ops/rope.py`: `build_interleaved_j_matrix`, `complex_freqs_to_interleaved_cos_sin`, `apply_interleaved_rope` (exact BF16 zero-error block-diagonal `[[0, 1], [-1, 0]]` linear op with native `ttml` autograd for all Wan2.2 WAMs).
- **Wave 1 — 5 VLAs (`tests/test_wave1_vlas_ttml.py`, 5/5 PASS on Blackhole Chip 0)**:
  - `pi0_fast` (`tt_lerobot/models/pi0_fast_ttml.py`): 18L PaliGemma-2B AR decoder + `lm_head` + `masked_cross_entropy_loss`.
  - `dm05` (`tt_lerobot/models/dm05_ttml.py`): Gemma3 Action Expert w/ per-layer time modulators, QK-RMSNorm, `query_pre_attn_scalar`, sliding/full RoPE, `GeGLUMLP(Tanh)`.
  - `evo1` (`tt_lerobot/models/evo1_ttml.py`): Multi-embodiment `CategorySpecificMLP` + cross-attn `BasicTransformerBlock` + `_FlattenSeqFn` + `seq_pool_proj`.
  - `molmoact2` (`tt_lerobot/models/molmoact2_ttml.py`): 9-chunk AdaLN-Zero `ActionExpertBlock` + QK-norm RoPE self-attn + projected VLM KV cross-attn + `SwiGLUMLP`.
  - `eo1` (`tt_lerobot/models/eo1_ttml.py`): Shared Qwen2.5-VL decoder + `action_in_proj` + `action_time_mlp` + `action_out_layers` + optional `lm_head`.
- **Wave 2 — 3 Specialized VLAs (`tests/test_wave2_spec_vlas_ttml.py`, 3/3 PASS on Blackhole Chip 0)**:
  - `nat_vla` (`tt_lerobot/models/nat_vla_ttml.py`): 16L LFM2-350M Hybrid with 100% on-device exact causal depthwise `L=3` `_Lfm2ShortConvTTML` + FullAttn GQA + `lm_head`.
  - `wall_oss_05` (`tt_lerobot/models/wall_oss_05_ttml.py`): Hard-routed 2-Expert MoT (`Expert 0 = VLM`, `Expert 1 = Action`) with `_FusedSwiGLUMLP` + joint RoPE attention + `action_proj_back`.
  - `lingbot_vla_v2` (`tt_lerobot/models/lingbot_vla_v2_ttml.py`): 32-Expert top-4 Sparse-MoE (`_Qwen2TokenMoeBlockTTML` + topology-agnostic `_SparseTopKRouterFn` analytical Jacobian backward + dynamic active-expert skipping + `shared_expert` + `_SigmoidFunction` gate).
- **Wave 3 — 6 WAMs (`tests/test_wave3_wams_ttml.py`, 6/6 PASS on Blackhole Chip 0)**:
  - `lawam` (`tt_lerobot/models/lawam_ttml.py`): `ConditionalFlowMatchingHead` with `AlternateVLDiT`/`DiT`, multi-embodiment encoders/decoder, per-block continuous-time positional embeddings.
  - `cosmos3_nano` & `cosmos3_edge` (`tt_lerobot/models/cosmos3_ttml.py`): 2-pathway Understanding + Generation `Cosmos3MoTTTML` covering **both** Qwen3-VL SwiGLU MoT (`cosmos3_nano`) and Nemotron3 **`ReLU²`** MoT + `k_norm_und_for_gen` (`cosmos3_edge`), plus full VFM heads (`vae2llm`/`llm2vae`/domain-aware `action2llm`/`llm2action`).
  - `fastwam` (`tt_lerobot/models/fastwam_ttml.py`): Wan2.2 `ActionDiT` & coupled Video+Action `MoT` (`WanLayerNorm`, 6-chunk `modulation`, full-width `WanRMSNorm` QK-norm, interleaved RoPE, `GELU(tanh)` FFN).
  - `longwam` (`tt_lerobot/models/longwam_ttml.py`): `LongWAMDiT` Video + Action Expert `_mixed_block` causal joint attention + `scale_shift_table` + `attn2` cross-attention.
  - `lingbot_va` (`tt_lerobot/models/lingbot_va_ttml.py`): Dual-stream Wan2.2 `WanTransformer3DModel` video + action flow-matching DiT with 3D mesh RoPE.
- **Unified Trainer & 4-Chip FSDP Live Verification**:
  - Wired all 14 new policies into `tt_lerobot/train/unified_train.py` (`SUPPORTED_TT_POLICIES` `13 → 27`), `tt_lerobot/models/model_utils.py` (`_DEFAULT_LORA_SPECS`), and `tests/test_cpu_unit.py`.
  - Verified live **4-chip FSDP (`1×4`, `TT_VISIBLE_DEVICES=0,1,2,3`, `bh_1_4_line_ring.textproto`)** sharding, forward/backward, `ttml.sync_gradients`, AdamW step, and lossless unsharded export across Wave 1 (`eo1`), Wave 2 (`nat_vla`, `wall_oss_05`, `lingbot_vla_v2`), and Wave 3 (`lawam`, `cosmos3_edge`, `longwam`) in `tests/test_waves_fsdp_4chip.py` (**3/3 PASS in 12.18s**).

---

## 2027-01-01 — Full OCI Containerization (26/26 HF Repos), Closed-Loop `rdt2` + `nat-vla` Conversions, & Track 4 Training/HIL-SERL Expansion

### Track 1 — All 26 / 26 Hugging Face Megakernel Repos Published as Live-Verified Schema-5.1 OCI Containers
- Built shared Blackhole base image `tt-model/tt-lerobot-base:v1` (`tt-metal 668c290` + 9 pure-header LLK compatibility shims) and built, offline zero-UMD checked, live Blackhole silicon HTTP smoke-tested, exported (`image/`, `tt_kernel_manifest.json`, `build_info.json`, `tt-model.yaml`, `smoke_result.json`), and pushed **all 21 remaining repos** (`18` single-chip `p150` + `3` multi-chip `1×4` Fabric TP4 `p300x2`), completing **26 / 26 OCI-containerized HF repos**:
  - **18 single-chip `p150` newly containerized**: `smolvla` (`12.35 ms`), `lawam` (`17.28 ms`), `g05` (`26.74 ms`), `nat-vla` (`28.57 ms`), `pi0` (`32.43 ms`), `evo1` (`39.02 ms`), `fineart-vla` (`45.36 ms`), `molmoact2` (`51.17 ms`), `wall-oss-0.5` (`57.16 ms`), `cosmos3-edge` (`60.50 ms`), `dm05` (`60.64 ms`), `fastwam` (`64.00 ms`), `eo1` (`123.56 ms`), `lingbot-vla-v2` (`141.58 ms`), `cosmos3-nano` (`221.72 ms`), `longwam` (`284.05 ms`), `lingbot-va` (`298.16 ms`), `pi0-fast` (`489.29 ms`).
  - **3 multi-chip `1×4` Fabric TP4 `p300x2` newly containerized** (with dual-ABI `FABRIC_2D_TORUS_X` routing in `tt_lerobot/megakernel/fabric_tp/kernels/fabric_tp.hpp` + `call_setup_fabric_connection` in `fabric_tp/mesh.py`): `cosmos3-nano-base-p300x2` (`137.95 ms`), `longwam-base-p300x2` (`206.54 ms`), `lingbot-va-base-p300x2` (`764.93 ms` full first-chunk `reset=True`).
  - Added `make_lazy_asgi_app(...)` in `tt_lerobot/megakernel/common.py` and standalone container compatibility fallbacks (`pi0_fast/runner.py`, `g05/{config,weights}.py`, `nat_vla/_nat_tokenizer.py`, `lingbot_va*/model.py`, and new `server.py` for all 3 TP4 packages).

### Track 2 — Real Closed-Loop Blackhole Demos for `rdt2` (RoboTwin 2.0) & `nat-vla` (LIBERO-Spatial)
- **`changh95/rdt2-base-p150` (`zaleni/RDT2-RoboTwin-Full`, Chip 0)**: Added backwards-compatible variable `action_dim`/`state_dim <= 32` & 3-camera panorama support in `tt_lerobot/megakernel/rdt2/` (zero C++ kernel edits), verified **`PCC = 0.999796`** (`0.0` determinism diff, **`322.05×`** vs CPU FP32), achieved **9 / 16 (`56.25%`)** real closed-loop RoboTwin 2.0 success across 4 tasks (`open_microwave` **4/4**, `turn_switch` **3/4**, `click_bell` **1/4**, `click_alarmclock` **1/4**) at **`31.73 ms` (`31.5 Hz`)**, and published crisp `640×552` H.264 `demo/robotwin2/` + unified `## Demos` README to HF.
- **`changh95/nat-vla-base-p150` (`changh95/nat-vla-450m-libero-spatial`, Chip 1)**: Fine-tuned all 16 LFM2-350M layers + tied embeddings (`313.8M` params, 4,500 steps × `B=32`) directly on Blackhole Chip 1 over all 10 tasks of `lerobot/libero_spatial_image`, published [`changh95/nat-vla-450m-libero-spatial`](https://huggingface.co/changh95/nat-vla-450m-libero-spatial), verified **`70/70 (100.0%)`** exact 14-token FP32 parity (**`PCC = 1.000000`**), achieved **13 / 20 (`65.0%`)** real closed-loop LIBERO-Spatial success across **9 / 10** tasks (`T2, T3, T5, T7` at **100%**) at **`28.26 ms` (`35.4 Hz`)**, and published `demo/libero_spatial/` + unified `## Demos` README to HF.

### Track 4 — `tt-lerobot-train` Expanded (`8 → 13` Policies, 4-Chip FSDP/LoRA) & gRPC HIL-SERL
- **Track 4A (`fineart_vla`)**: Wired officially into `tt-lerobot-train --policy.type=fineart_vla` (`JointTextActionVLATTML` + Knowledge Insulation + System 2 Text CE + System 1 Flow + LoRA + 4-chip FSDP). Real cached `lerobot/FineART-VLA-subtask-midtrained` on Chip 2: **Sys1 `PCC = 0.999572`**, **Sys2 Logits `PCC = 0.999871`**.
- **Track 4B (`xvla`, `vla_jepa`, `g05`, `groot`)**: Added `tt_lerobot/models/{xvla,vla_jepa,g05,groot}_ttml.py` + `vla_sdpa_any` (`tt_lerobot/ops/attention.py`, supporting non-32-aligned `head_dim=48` with exact autograd). Verified forward & backward gradient parity, LoRA, lossless export, **4-chip FSDP (`test_track4_4chip_fsdp_all_5_policies` PASS)**, and real HF pretrained checkpoints on live Blackhole silicon:
  - `lerobot/xvla-libero` (24L): **`PCC = 0.999986`**
  - `lerobot/VLA-JEPA-LIBERO` (16L `DiT-B`): **`PCC = 0.999988`**
  - `lerobot/g05_libero` (24L Qwen3.5 gated QK-norm + partial RoPE + AdaRMS): **`PCC = 0.999974`**
  - `nvidia/gr00t17-lerobot-libero_spatial-640` (32L `AlternateVLDiT` + 4L adapter, `hd=48`): **`PCC = 0.999787`** (`hd=48` bwd grad `PCC = 0.996696`)
- **Track 4C (gRPC Distributed HIL-SERL)**: Added `tt_lerobot/rl/hil_serl.py` + `tt-lerobot-rl-learner` & `tt-lerobot-rl-actor` CLIs (`pyproject.toml`), wire-compatible with `lerobot.rl.learner_service.LearnerService` (`Ready`, `StreamParameters`, `SendTransitions`, `SendInteractions`) atop `TTSACTrainer`, verified end-to-end over live localhost gRPC loopback on Blackhole silicon.

---

## 2026-12-26 (Part 2) — Multi-Simulator Closed-Loop Expansion (5 Non-LIBERO Simulators, 14 Showcases, 8 HF Repos Updated)
- **RoboTwin 2.0 (SAPIEN 3 Dual-Arm AgileX on AMD Radeon Vulkan, Chip 3)**:
  - `smolvla` (`lerobot/smolvla_robotwin`): **13/16 (`81.3%`)**, **`15.37 ms`** (`58.4×` vs CPU), `PCC = 0.999961`.
  - `g05` (`lerobot/g05_robotwin20`): **12/16 (`75.0%`)**, **`29.61 ms`** (`128.9×` vs CPU), `PCC = 0.999982`.
  - `lingbot_vla_v2` (`lerobot/lingbot_vla_v2_robotwin`): **12/16 (`75.0%`)**, **`147.18 ms`** (`68.1×` vs CPU), `PCC = 0.999995`.
- **SimplerEnv Real-to-Sim Bridge WidowX (SAPIEN 2.2 on AMD Radeon Vulkan, Chip 2)**:
  - `eo1` (`IPEC-COMMUNITY/eo1-qwen25_vl-bridge`): **13/20 (`65.0%`)** across all 4/4 tasks, **`118.90 ms`**, `PCC = 0.999964` (upgraded `eo1-base-p150` to real closed-loop!).
  - `xvla` (`lerobot/xvla-widowx`): **12/20 (`60.0%`)** (`table_1: 80%`), **`63.62 ms`**, `PCC = 0.999950`.
  - `vla_jepa` (`lerobot/VLA-JEPA-SimplerEnv`): **11/20 (`55.0%`)** across 4/4 tasks, **`11.38 ms` (`88 Hz`)**, `PCC = 0.999514`.
- **RoboCasa365 Photorealistic MuJoCo Kitchen (3-cam PandaOmron, Chip 0)**:
  - `pi05` (`lerobot/pi05_robocasa`): **9/20 (`45.0%`)** across 6 distinct kitchen tasks, **`39.81 ms` (`25.1 Hz`)**, `PCC = 0.998599`.
  - `smolvla` (`lerobot/smolvla_robocasa`): **6/20 (`30.0%`)** across 5 distinct kitchen tasks, **`15.40 ms` (`64.9 Hz`)**, `PCC = 0.999938`.
- **Meta-World MT50 & ALOHA Sim (`gym-aloha`, MuJoCo EGL, Chip 1)**:
  - `pi05` MT50 (`tiantianx/pi05_metaworld`): **15/20 (`75.0%`)**, 9/10 iconic tasks (`basketball`, `soccer`, `hammer`, `door`, `window`, `coffee`, `faucet`, `drawer`, `button`), **`25.28 ms` (`39.6 Hz`)**, `PCC = 0.997965`.
  - `smolvla` MT50 (`lerobot/smolvla_metaworld`): **12/20 (`60.0%`)**, 7/10 tasks, **`10.58 ms` (`94.6 Hz`)**, `PCC = 0.999758`.
  - ALOHA Sim ViperX: `pi0` (`8/20 = 40%`, `24.38 ms` `41 Hz`), `smolvla` (`4/30`, `10.57 ms` `94.6 Hz`), `ACT ttml` TransferCube (`13/20 = 65%`, `34.58 ms`) & Insertion (`3/20`, `40.79 ms`).
- Published all 12 megakernel multi-simulator showcases to 8 HF repos (`eo1`, `lingbot-vla-v2`, `g05`, `xvla`, `vla-jepa`, `pi05`, `smolvla`, `pi0`) under `demo/{robotwin2,simplerenv,robocasa,metaworld,aloha_sim}/`.

---

## 2026-12-26 — All 7 Remaining HF Benchmark Video Demos + All 5 Existing OCI Container Rebuilds Live-Verified & Published

### 7 Live Blackhole Video Demos Added to Hugging Face (All H.264 `yuv420p` `.mp4` + 2×2 Posters + `manifest.json`)
1. **`GR00T-N1.7-3B`** (`changh95/GR00T-N1.7-3B-p150`, `nvidia/gr00t17-lerobot-libero_spatial-640`): Added `libero_sim` layout (`kernels_libero/`) and verified **19/20 (`95.0%`) Closed-Loop LIBERO-Spatial** at **`23.97 ms`** device / **`25.17 ms` E2E (`39.7 Hz`)** (`PCC(all132) = 0.999976`, DROID `27.01 ms` / `PCC = 0.999641` preserved).
2. **`LingBot-VLA v2`** (`changh95/lingbot-vla-v2-base-p150`, `openroboto-ai/lingbot-vla-v2-6b-libero`): Added sharded LIBERO loader and verified **20/20 (`100.0%`) Closed-Loop LIBERO-Spatial** at **`141.48 ms`** device / **`142.57 ms` E2E (`58.7×` vs CPU FP32)** (`PCC(7D) = 0.999948`, `PCC(55D) = 0.999963`).
3. **`FineART-VLA`** (`changh95/fineart-vla-base-p150`, `lerobot/FineART`, `arXiv:2609.36416`): Live Blackhole Sys2 + Sys1 across 4 real ALOHA 3-cam episodes (`384` Sys1 + `24` Sys2 calls) — Sys2 **`6.10 ms/tok @ 437.3 GB/s` (`113×`)** with **`24/24` exact text / `255/255 (100%)` exact tokens** vs FP32; Sys1 **`44.82 ms` (`196.6×`)**, `PCC_14 = 0.999654`, GT `MAE = 0.0523 rad`.
4. **`EO-1`** (`changh95/eo1-base-p150`, `IPEC-COMMUNITY/bridge_orig_lerobot`): Live Blackhole across 4 real BridgeDataV2 WidowX tasks (`148/148` frames) — **`118.61 ms` (`68.8×` vs CPU FP32)**, `PCC_unnorm = 0.999988` (`0.323 mm` diff vs FP32), zero-shot GT XYZ `MAE = 8.18 mm`.
5. **`NAT-VLA`** (`changh95/nat-vla-base-p150`, `HuggingFaceVLA/libero`): Live Blackhole across 4 real LIBERO-Spatial trajectories (`470` frames) — **`28.21 ms` (`28.9×` vs CPU)**, median `PCC = 0.999993`, `1,849/2,212` exact 14-token NAT discrete matches.
6. **`Wall-OSS-0.5`** (`changh95/wall-oss-0.5-base-p150`, `x-square-robot/X2Real-Dataset`): Live Blackhole across 4 real dual-arm X2Real tasks (`730` frames) — **`55.01 ms` (`63.7×` vs CPU FP32)**, mean `PCC = 0.999362`.
7. **`RDT2-FM`** (`changh95/rdt2-base-p150`, `robotics-diffusion-transformer/BimanualUR5eExample`, `arXiv:2602.03310`): Live Blackhole across 4 real UR5e stereo bimanual episodes (`600` frames) — **`30.19 ms` (`b416`, `2.37×`) / `30.75 ms` (`b512`, `2.61×`)**, mean `PCC = 0.999989`, live `b512` **30/30 hang-free**.

### All 5 Existing `tt-model-manager` OCI Containers Rebuilt, Live-Silicon Smoke-Tested & Published (`image/` Replaced)
1. **`changh95/pi05-base-p150`** (`tt-model/pi05-base-p150:e2879c072a3e`, `2.9 GB`): Preserves `tt-metal-eth16` dual `eth`/`tensix` profiles, ships `pi05-megakernel-opt-v2` (`f92adcc094d034c6`), **32/32** `verify:` PASS, live Chip 0 container smoke **`31.45 ms`** inference (`det = 0.0`).
2. **`changh95/GR00T-N1.7-3B-p150`** (`tt-model/gr00t-n1.7-3b-p150:24d61617e780`, `929 MB`): Ships 4-stage `groot_n17` (`ade40533df8aedb1`), **8/8** `verify:` PASS, live Chip 0 container smoke **`27.39 ms`** device / `33.25 ms` server (`PCC = 0.999580`).
3. **`changh95/rdt2-base-p150`** (`tt-model/rdt2-base-p150:ba6372e6a82f`, `929 MB`): Ships 3-stage `rdt2` (`bfcaea64e9168fe9`), **15/15** RISC-V offline verified, live Chip 3 container smoke `b416` **`32.40 ms`** / `b512` **`32.85 ms`**.
4. **`changh95/vla-jepa-base-p150`** (`tt-model/vla-jepa-base-p150:845ad55cdf1d`, `976 MB`): Ships `11×10` 8-bank `bfp8` `vla_jepa` (`473984a637acb8ae`), live Chip 1 container smoke `N=4` **`13.82 ms`** / `N=1` **`11.74 ms`**.
5. **`changh95/xvla-base-p150`** (`tt-model/xvla-base-p150:aeefd575a2cb`, `975 MB`): Ships `11×10` `xvla` (`aefe824828e8982c`) + clean header-only `XIPify()` HI20/LO12 SFPU relocation fix for `tt-metal 668c290`, live Chip 1 container smoke `N=10` **`75.93 ms`** / `N=1` **`34.24 ms`**.

---

## 2026-12-25 — Full Policy Coverage & Multi-Chip Fabric TP Sprint (Tracks 1, 2 [TP=2 & TP=4], 3, & 5: 28/31 LeRobot Policies + 22 In-Tree Persistent Megakernels)

### Track 1A — `pi05` Megakernel Backport (`changh95/tt-pi-0.5`, digest `f92adcc094d034c6`)
- Backported single-chip `11×10` persistent megakernel optimizations to `tt-pi-0.5` (`lerobot/pi05_libero_finetuned`):
  - **`c2_l32_s32`**: `48.84 ms` → **`28.43 ms`** device (`28.80 ms` E2E; Vision `6.34 ms`, Prefix `12.27 ms`, Expert `9.82 ms @ 338.1 GB/s`).
  - **`c2_l64_s64`**: `52.74 ms` → **`29.30 ms`** device; **`c2_l224_s64`**: `54.62 ms` → **`30.34 ms`**; **`c1_l32_s32`**: `37.14 ms` → **`23.83 ms`**.
  - **Closed-loop LIBERO-Spatial**: **20/20 (`100.0%`)**, `29.47 ms` median device / `31.25 ms` true E2E across 210 calls; real LIBERO FP32 parity `pcc7@10 mean = 0.999401` (`min = 0.999079`); all 5-RISC ELF rings `75.3–96.4 KiB` (`< 128 KiB` gate).

### Track 3 — Standalone Persistent Megakernels Integrated & Optimized (4 Models)
1. **Track 3A — `xvla`** (`tt_lerobot/megakernel/xvla/`, `changh95/xvla-base-p150`, digest `aefe824828e8982c`):
   - 3-stage persistent `XVLA_VISION` (Florence-2 DaViT, `28.91 ms`) + `XVLA_PREFIX` (12L BART, `1.22 ms`) + `XVLA_ACTION_LOOP` (24L SoftPromptedTransformer `N=10`, `49.53 ms`): **`5,056 ms` hybrid → `79.67 ms`** (`63.5×`, `82.76 ms` E2E, `75.37 ms` at `l32`), `PCC_20d = 0.999990`, **20/20 (`100.0%`)** LIBERO-Spatial, all ELF rings `52.1–77.5 KiB`.
2. **Track 3B — `vla_jepa`** (`tt_lerobot/megakernel/vla_jepa/`, `changh95/vla-jepa-base-p150`, digest `473984a637acb8ae`):
   - 3-stage 8-bank `bfp8` `VISION` (`4.04 ms`) + `PREFIX` (`6.55 ms @ 228.7 GB/s`) + `EXPERT` (`2.82 ms @ 175.8 GB/s` @ `N=4`): **`22.50 ms` bf16 → `13.09 ms`** device / **`14.67 ms` E2E** (`c2_b224_n4`), `PCC = 0.9994–0.9996`, **20/20 (`100.0%`)** LIBERO-Spatial, all ELF rings `61.9–80.6 KiB`.
3. **Track 3C — `groot` (`groot_n17`)** (`tt_lerobot/megakernel/groot_n17/`, `changh95/GR00T-N1.7-3B-p150`, digest `ade40533df8aedb1`):
   - 4-stage unified Metal trace `GR00T_VISION` (`9.24 ms`) + `GR00T_PREFIX` (`4.89 ms`) + `GR00T_ADAPTER` (`1.81 ms`) + `GR00T_DIT` (`10.94 ms @ 354.7 GB/s`): **`57.0 ms` → `26.72 ms`** device / **`29.99 ms` E2E (`33.3 Hz`)**, `PCC = 0.999978` (physical `0.999641`), **12/12 DROID multi-obs PASS** (`min phys PCC = 0.99854`), all ELF rings `68.6–87.2 KiB`.
4. **Track 3D — `rdt2`** *(bonus 4.75B stereo bimanual VLA)* (`tt_lerobot/megakernel/rdt2/`, `changh95/rdt2-base-p150`, digest `bfcaea64e9168fe9`):
   - 3-stage `RDT2_VISION` (`14.51 ms`) + `RDT2_PREFIX` (`12.42–13.00 ms`, uniform `rpb=2`) + `RDT2_EXPERT` (`4.34–4.42 ms` @ `N=5`): **`71.6–80.2 ms` → `30.45–31.03 ms`** (`2.35–2.58×`, `32.38 ms` E2E), **`b512` 30/30 stress with ZERO hangs**, `PCC = 0.999995`, bit-exact determinism, all ELF rings `82.9–102.9 KiB`.

### Track 5 — All 6 Remaining Ungated LeRobot v0.7.1 Policies
1. **Track 5A — `fineart_vla`** (`tt_lerobot/megakernel/fineart_vla/`, digest `360c443d762d0d76`):
   - Unified 4-stage hierarchical System 1 + System 2 megakernel on 1 chip: System 1 **`44.89 ms`** (3-cam `c3_l32_s64`, `min PCC_14 = 0.999495`), System 2 **`6.10 ms/tok @ 437.6 GB/s`** with full 257,152-vocab on-device `bfp8` `lm_head`, **5/5 (`50/50 = 100%`) exact subtask tokens**, all ELF rings `80.5–89.1 KiB`.
2. **Track 5B — `tdmpc`** (`tt_lerobot/models/tdmpc_ttml.py`, `tests/test_tdmpc_parity.py` 4/4 PASS):
   - Native Blackhole `ttml` Train + Vectorized CEM/MPPI Inference wired into `tt-lerobot-train --policy.type=tdmpc` (`SUPPORTED_TT_POLICIES` = 8) & `attach_tt_inference`: keypoints & image fwd PCC `0.99998–1.00000`, grad PCC `0.99979–0.999995`, `0.0` round-trip diff; PushT keypoints 1,500-step `BS=256` **`3,685 samples/s`** (`18,425 transitions/s`, loss `4.344 → 0.052`); 563-trajectory CEM **`28.21 ms`** bf16 (`38.34 ms` fp32, **`4.56×`** vs CPU `161.71 ms`, `estimate_value PCC = 0.999991`, `cem_mean PCC = 0.999647`), closed-loop PushT eval verified.
3. **Track 5C — `nat_vla`** (`tt_lerobot/megakernel/nat_vla/`, digest `915bd15eaaf284e6`):
   - 3-stage `NAT_VISION` (12L SigLIP2, `3.05 ms`) + `NAT_PREFIX` (16L LFM2-350M Hybrid 10 ShortConv + 6 FullAttn, `3.55 ms`) + `NAT_DECODE` (14 NAT tokens in `21.63 ms = 1.55 ms/tok @ 379.2 GB/s`): **`28.20 ms`** b128 (`27.52 ms` b64, **`28.9×`** VLM / `18.1×` E2E vs CPU), **69/70 exact FP32 tokens** (`min action PCC = 0.999951`), all ELF rings `49.8–54.3 KiB`.
4. **Track 5D — `eo1`** (`tt_lerobot/megakernel/eo1/`, digest `5dad4f853b31704d`):
   - 3.8B unified Qwen2.5-VL-3B sharing ONE 3.01 GB 36L backbone arena across Prefix & Denoise: **`118.75 ms`** @ `N=10` (`8.47 ms/step @ 355.7 GB/s`, **`76.9×`** vs CPU fp32 / `21.4×` vs bf16), 5/5 obs PASS (`PCC 0.9983–0.9997`), bit-exact cross-bucket invariance, all ELF rings `73.2–98.3 KiB`.
5. **Track 5E — `wall_oss_05`** (`tt_lerobot/megakernel/wall_oss_05/`, digest `4cfe351d481005d5`):
   - 4.1B 36L Hard-Routed 2-Expert MoT with zero-padding 64-tile ViT: **`55.36 ms`** @ `N=10` (`56.53 ms` E2E, Expert `13.86 ms @ 314.7 GB/s`, **`63.3×`** vs CPU), **16/16 PASS** (`PCC 0.9983–0.9998`), all ELF rings `67.0–106.3 KiB`.
6. **Track 5F — `lingbot_vla_v2`** (`tt_lerobot/megakernel/lingbot_vla_v2/`, digest `f8d000a3b952a7b2`):
   - 6.38B 36L Qwen3-VL-4B + 32-expert top-4 Sparse-MoE AdaRMS Expert with dynamic active-expert DRAM skipping: **`144.69 ms`** @ `N=10` (`145.62 ms` E2E, **`70.1×`** vs CPU `10,208.5 ms`), **15/15 PASS** (`min canon PCC = 0.999893`, `min raw14d PCC = 0.999378`), all ELF rings `59.3–99.7 KiB`.

### Track 2 — Multi-Chip Persistent Fabric TP World Action Models (`1×2` `p300c` & `1×4` `p300x2` Verified!)
- **`fabric_tp`** (`tt_lerobot/megakernel/fabric_tp/`, digest `b0098676ad66fd1a`): Reusable in-kernel L1-to-L1 Blackhole Fabric AllReduce library hitting **`116.63 GB/s`** bidirectional on `1×2` (`FABRIC_1D`, `40.46 µs/AR`) and **`330.46 GB/s`** aggregate ETH wire BW on `1×4` (`FABRIC_2D_TORUS_X`, `77.13–114.23 µs/AR`, `0.0` diff across 50 sealed Metal trace replays).
- **Track 2A & 2D — `cosmos3_nano_tp`** (`68a094ec89402037`): `713.6 → 470.6 ms` (`TP=2`, `8.06 GiB/chip`, 19/20) → **`386.96 ms` dev / `390.12 ms` E2E (`TP=4`, `130.6 ms` @ `N=10`, `4.65 GiB/chip`, `1.84×`, `20/20 = 100.0%` LIBERO-Spatial)**.
- **Track 2B & 2D — `lingbot_va_tp`** (`8026d694d193541e`): `404.5 → 273.6 ms` (`TP=2`, `3.55 GiB/chip`, 19/20) → **`238.27 ms` dev / `249.45 ms` E2E (`TP=4`, `15.59 ms/act`, `204.0 ms` `kv=14`, `2.23 GiB/chip`, `19/20 = 95.0%` LIBERO-10)**.
- **Track 2C & 2D — `longwam_tp`** (`887e23c234cedc3c`): `279.1 → 213.3 ms` (`TP=2`, `3.88 GiB/chip`, 19/20) → **`202.30 ms` dev / `210.97 ms` E2E (`TP=4`, `128.1 ms` v0, Dual-Pair H-Halo 3D VAE `25.28 ms`, `2.35 GiB/chip`, `19/20 = 95.0%` LIBERO-Spatial)**.

### Pure-CPU Integration & Zero-UMD Verification
- Wired all **22** single-chip persistent megakernels + **4** multi-chip TP packages into `tt_lerobot/megakernel/registry.py` (`MEGAKERNEL_CATALOG`, `MULTICHIP_TP_CATALOG`), `tt_lerobot/serve/megakernel_adapter.py` (`MEGAKERNEL_POLICY_SPECS`, `TTUniversalMegakernelPolicy`), and `tests/test_cpu_unit.py` (strict Zero-UMD import verified across all 26 megakernel/TP packages + serving/CLI stack).

---

## 2026-12-24 — Single-Chip Persistent Megakernel Optimization Pass (`megakernel-opt-v2`, `9e4b524`, 1.8×–4.6× E2E, 246/260 LIBERO)

### Completed (All 13 Original Persistent Megakernels Optimized on `11×10` Scalable Grid)
Single-chip Blackhole kernel optimization pass (8-bank `bfp8` arenas, zero-global-barrier continuous depth-4 `trid` streaming, on-device Blackhole Wan2.2 2D/3D VAE encoders, `< 128 KiB` 5-RISC ELF ring gates) lifting combined 20-episode closed-loop LIBERO accuracy from `244/260 (93.8%)` → **`246/260 (94.6%)`**:
1. **`smolvla`** (`e94fccfeb5081e42`): `28.70 → 11.45 ms` (`13.89 ms` E2E, Expert `307.8 GB/s`), **18/20 (`90.0%`)** Spatial.
2. **`lawam`** (`9e5335d39a386179`): `34.34 → 16.84 ms` (`17.89 ms` E2E, DiT `336.5 GB/s`), **20/20 (`100.0%`)** Spatial.
3. **`g05`** (`ee9ba9416e86cc9e`): `56.18 → 26.55 ms` (`28.45 ms` E2E, Expert `362.3 GB/s`), **19/20 (`95.0%`)** Spatial.
4. **`pi0`** (`522bb464a74b57ac`): `54.08 → 28.16 ms` (`27.03` s32, `29.12 ms` E2E, Expert `330–360 GB/s`), **17/20 (`85.0%`)** Spatial.
5. **`evo1`** (`cb9a9bb3f9016a56`): `97.72 → 35.83 ms` (`22.12 ms` @ `N=10`, K_POOL `~395 GB/s`), **20/20 (`100.0%`)** Spatial.
6. **`molmoact2`** (`d970f30e26c5017f`): `118.59 → 50.07 ms` (`52.54 ms` E2E, Expert `274.6 GB/s`), **19/20 (`95.0%`)** Spatial.
7. **`dm05`** (`bee8054413d6d5f6`): `159.39 → 58.97 ms` (`61.36 ms` E2E, Expert `351.3 GB/s`), **20/20 (`100.0%`)** Spatial.
8. **`fastwam`** (`eb06570a8d4b115b`): `158.56 → 61.73 ms` (VAE `48.1 → 5.26 ms` `9.14×`, Act `286.5 GB/s`), **17/20 (`85.0%`)** Spatial.
9. **`cosmos3_edge`** (`59cc107f90cdd2b4`): E2E `498 → 173.1 ms` (`170.34 ms` dev, BH VAE `4.17 ms` `28.9×`, `391–405 GB/s`), **19/20 (`95.0%`)** Spatial.
10. **`pi0_fast`** (`84862d19eaed0f1a`): `334.30 → 188.47 ms` (`4.93 ms/tok @ 428.7 GB/s`, on-device `lm_head`), **19/20 (`95.0%`)** Spatial.
11. **`longwam`** (`855bac08798b2c46`): `937.06 → 279.11 ms` (3D VAE `476.9 → 40.7 ms` `11.71×`), **19/20 (`95.0%`)** Spatial.
12. **`lingbot_va`** (`e362cd34f21ef957`): E2E `1,770 → 381.9–411.7 ms` (BH 3D VAE `35.3 ms` `33.8×`), **20/20 (`100.0%`)** LIBERO-10.
13. **`cosmos3_nano`** (`67249baf824d7848`): E2E `1,476 → 716.7 ms` (`713.62 ms` dev, BH VAE `4.26 ms`, `320.2 GB/s` & `177 TF`), **19/20 (`95.0%`)** Spatial.

---

## 2026-12-22 — Modular Persistent Megakernel Catalog (`megakernel-catalog-v1`, 13 VLA & World/Video Action Models Published to HF)

### Completed (4-Chip Parallel Build & Real MuJoCo LIBERO Closed-Loop Verification)
Built 13 self-contained modular persistent `ttnn.generic_op` megakernel packages under `tt_lerobot/megakernel/` with strict `CompiledPreset` vs `RuntimeRequest` separation, sealed `PersistentBufferRegistry` Metal trace replay, standalone FastAPI servers, and live 20-episode MuJoCo LIBERO closed-loop demos (**244 / 260 = 93.8% combined success rate**), all published to Hugging Face under `changh95/*-p150`:
1. **`pi0`** (`changh95/pi0-base-p150`, digest `7111a7ce24a0e4ff`): `VISION` + `PREFIX` + `PI0_EXPERT` -> **16/20 (`80.0%`)** LIBERO-Spatial, **`55.41 ms`** median.
2. **`smolvla`** (`changh95/smolvla-base-p150`, digest `9676a983657a2a23`): `SMOL_VISION` + `SMOL_PREFIX` + `SMOL_EXPERT` -> **17/20 (`85.0%`)** LIBERO-Spatial, **`28.70 ms`** median (`4.7×` faster than `ttml`).
3. **`pi0_fast`** (`changh95/pi0-fast-base-p150`, digest `683782a3262073a2`): `VISION` + `PREFIX` + `FAST_DECODE` (18L Gemma-2B KV-cache 1-token decode at **`7.77 ms/tok` / 129 tok/s**) -> **19/20 (`95.0%`)** LIBERO-Spatial, **`309.75 ms`** median.
4. **`lawam`** *(WAM)* (`changh95/lawam-base-p150`, digest `780385b36c013974`): 6 persistent stages (`Qwen3-VL-2B` + `DINOv3` + `LAMDecoder` + 16L `AlternateVLDiT`) -> **19/20 (`95.0%`)** LIBERO-Spatial, **`34.76 ms`** median.
5. **`evo1`** (`changh95/evo1-base-p150`, digest `d756862a5452c604`): 24L InternViT + 14L Qwen2.5 + 8L DiT -> **20/20 (`100.0%`)** LIBERO-Spatial, **`100.21 ms`** (`N=32`) / **`58.34 ms`** (`N=10`).
6. **`dm05`** (`changh95/dm05-base-p150`, digest `50e168460c7325cc`): 27L SigLIP-448 + 34L Gemma3-4B + 34L Gemma3-1B Expert -> **20/20 (`100.0%`)** LIBERO-Spatial, **`159.29 ms`** median.
7. **`g05`** (`changh95/g05-base-p150`, digest `16192e0981edae26`): 24L Qwen3.5 ViT + 18L GatedDeltaNet (SFPU `triangle_solve_tile`) / 6L Full-Attn Hybrid VLM + 24L Flow Expert -> **20/20 (`100.0%`)** LIBERO-Spatial, **`56.24 ms`** median (`±0.03 ms` jitter).
8. **`molmoact2`** (`changh95/molmoact2-base-p150`, digest `3c77fdc0d96bcedc`): 25L SigLIP-378 + 36L Qwen3-4B + 36L AdaLN-Zero DiT -> **20/20 (`100.0%`)** LIBERO-Spatial, **`123.10 ms`** median.
9. **`lingbot_va`** *(WAM)* (`changh95/lingbot-va-base-p150`, digest `b42d6ad7695f45c4`): 4 persistent stages sharing 4.50 GB 30L Wan2.2-5B Video-Action DiT + FIFO KV cache -> **20/20 (`100.0%`)** LIBERO-10 (Long), **`565.29 ms / 16-act chunk`** (`35.33 ms/act`).
10. **`cosmos3_edge`** *(WAM)* (`changh95/cosmos3-edge-base-p150`, digest `110da54c1faeb67e`): 28L Nemotron-3 Dense VL MoT + on-device FP32 UniPC-2 solver -> **19/20 (`95.0%`)** (`10/10` @ `N=10`), **`362.39 ms`** (`N=30`) / **`120.88 ms`** (`N=10`).
11. **`fastwam`** *(WAM)* (`changh95/fastwam-base-p150`, digest `54dde063eb191088`): On-device Wan2.2 VAE Encoder + 30L Video Prefill + 30L ActionDiT -> **17/20 (`85.0%`)** LIBERO-Spatial, **`158.93 ms`** (`4.97 ms/act`).
12. **`longwam`** *(WAM)* (`changh95/longwam-base-p150`, digest `eaa14cc9a338e765`): 3D Causal `T=13` Wan2.2 VAE + Clean Prefill + Future Video Imagination + 30L ActionExpert -> **18/20 (`90.0%`)** LIBERO-Spatial, **`937.74 ms`** median.
13. **`cosmos3_nano`** *(WAM)* (`changh95/cosmos3-nano-base-p150`, digest `b444b8cf232ac8d5`): 16.45B 72L Qwen3-VL MoT packed into `14.82 GiB` on 1 chip + on-device FP32 UniPC-2 -> **19/20 (`95.0%`)** LIBERO-Spatial, **`1271.57 ms`** (`N=30`) / **`443.89 ms`** (`N=10`).

---

## 2026-12-22 — Training / Serving / Reward / RL Parity Sprint (`tsr-parity-v1`, TSR-1 → TSR-4)

### Completed
- **TSR-1 (`b687ed8`) — All 6 Optimizers, All 7 LR Schedulers, Universal 4-Chip FSDP & LoRA**:
  - `tt_lerobot/train/optim_factory.py`: native Blackhole `ttml.optimizers.AdamW` / `SGD` + C++ `param_groups` covering all 6 upstream optimizers (`adamw`, `adam`, `praxis_adamw`, `sgd`, `xvla-adamw`, `multi_adam`) and `TTUpstreamLRScheduler` matching all 7 upstream schedulers bit-identically (`< 1e-9` CPU unit test).
  - `tt_lerobot/models/model_utils.py`: topology-agnostic FSDP unshard + LoRA merge (`read_param_any_topology`, `get_linear_merged`), `apply_fsdp_to_model`, and `inject_lora_to_model` wired across all 7 `tt-lerobot-train` policies.
  - Verified `tests/test_tsr1_train_parity.py` **3/3 PASS**: SGD (`momentum=0.9`) + `warmup_stable_decay` + `--resume=true` PASS; universal LoRA on ACT + merged reload PASS; 4-chip FSDP on ACT (60 sharded submodules) + unsharded export PASS.
- **TSR-2 (`20b0936`) — On-Device Blackhole `RTC mode="guided"` (VJP Pseudoinverse Guidance)**:
  - `tt_lerobot/serve/rtc_guided.py`: exact Blackhole `ttml` VJP through frozen-weight KV-cached Action Experts (`SmolVLA`, `PI0`, `PI05`), routing `engine="auto"` cleanly to `ttml` whenever RTC (`trained` or `guided`) is active.
  - Verified `tests/test_tsr2_rtc_guided_parity.py` **2/2 PASS**: SmolVLA **`0.999961` PCC** (`267 ms`, `2.34×` prefix MSE reduction), 3.3B `π0.5` **`0.998167` PCC** (`527 ms`). Also surfaced upstream `lerobot==0.7.1`'s `RTCProcessor.denoise_step` line-order bug (`requires_grad_(True)` called after `original_denoise_step_partial(x_t)`).
- **TSR-3 (`0e38b59`) — Blackhole `SARM` & `RewardClassifier` (4/4 Reward Models + `--reward_model` Training)**:
  - `tt_lerobot/rewards/sarm_ttml.py` (`SARMTTML`, `attach_tt_sarm`) & `tt_lerobot/rewards/classifier_ttml.py` (`RewardClassifierTTML`, `attach_tt_classifier`), wired into `tt-lerobot-train --reward_model.*` and `tt-lerobot-score --model_type sarm`.
  - Verified `tests/test_tsr3_reward_training.py` **3/3 PASS**: 4-stage `SARM` (`loss rel 0.19%`, `stage_head = 0.999987`, `sub_head = 0.999942`, `inf_progress_pcc = 0.999999`, 4-step loss `1.539 → 0.766`); binary & 4-class `RewardClassifier` (`grad PCC 0.99990–0.99999`, `inf_pcc = 0.99999`).
- **TSR-4 (`1a943c2`) — Blackhole `SAC` (`GaussianActorPolicy`) & Multi-Policy Flow-GRPO**:
  - `tt_lerobot/rl/sac_ttml.py` (`TTSACTrainer`, `TTGaussianActor`, `TTCriticEnsemble`, `attach_tt_gaussian_actor`) + `run_flow_or_diffusion_grpo_posttraining` across `act`, `diffusion`, `smolvla`, `pi0`, `pi05`.
  - Verified `tests/test_tsr4_rl_sac_and_flow_grpo.py` **3/3 PASS**: Blackhole SAC (`critic_loss_rel = 0.032%`, `critic_grad = 0.9954`, `actor_grad = 0.99998`, 8-step TD loss `14.0 → 1.461`, `inf_mean_pcc = 0.999979`); PushT Flow-GRPO PASS on both `DiffusionPolicy` (`20.1 s`) and `SmolVLAPolicy` (`16.0 s`).

---

## 2026-12-22 — Feature-Complete v1 (`feature-complete-v1`, FC-1 → FC-4): 1:1 Upstream LeRobot v0.7.1 Interface & Policy Parity

### Completed
- **FC-1 (`350ade4`) — Upstream-Identical `tt-lerobot-train` (`TrainPipelineConfig`) & Bit-Exact 4-Chip FSDP Resume**:
  - Unified `@parser.wrap() TrainPipelineConfig` entry point supporting `--policy.type=act|diffusion|smolvla|pi0|pi05|vqbet|multi_task_dit`, `--dataset.exclude_episodes`, `--dataset.eval_split`, `--dataset.image_transforms.enable=true`, `--ema.type=constant|warmup|power`, `--env.type=... --env_eval_freq=...` (`best_model/`), `--save_checkpoint_to_hub`, and exact `--config_path=.../pretrained_model/train_config.json --resume=true`.
  - Upgraded `save_training_state` / `load_training_state` in `tt_lerobot/train/train_utils.py` via `ttml.fsdp._get_placements` to compose/redistribute sharded weights + sharded AdamW moments across 4-chip FSDP.
  - Verified `tests/test_unified_train_and_fsdp_resume.py` **2/2 PASS**: upstream CLI ACT full-feature run + `--resume=true` PASS; 4-chip FSDP save/resume **bit-exact (`step3_diff = 0.0`, `step4_diff = 0.0`, `ema_updates = 4`)**.
- **FC-2 (`66c8b95`) — Upstream-Identical CLIs (`eval`, `rollout`, `record`, `info`) + `pi0`/`joint-vla`/`grpo` CLIs + 2-Chip TP Cluster**:
  - Upgraded `tt-lerobot-eval` to accept unmodified upstream `EvalPipelineConfig` (`--policy.path`, `--env.*`, `--eval.recording=true`, `--policy.temporal_ensemble_coeff`) while preserving legacy CLI compatibility.
  - Added `tt-lerobot-rollout` (local Blackhole `sync`/`rtc` + remote Zenoh), `tt-lerobot-record` (`RecordConfig`), zero-UMD `tt-lerobot-info`, `tt-lerobot-train-pi0`, `tt-lerobot-train-joint` (consuming real `lerobot-annotate` text columns + actions), `tt-lerobot-grpo` (sim or 2-chip isolated Blackhole `Robometer-4B` reward worker), and multi-chip `chips: [2, 3]` 2-chip TP support in `tt-lerobot-cluster`.
  - Verified `tests/test_upstream_clis.py` **3/3 PASS**: upstream `tt-lerobot-eval` with temporal ensemble & recording (`0.37 s`), local Blackhole `tt-lerobot-rollout --robot.type=sim --robot.env.type=pusht`, and live 2-chip Blackhole `Chip 0 ACT GRPO + Chip 1 Robometer-4B` closed RLHF loop (`6.69 s`, `group_rewards = [0.6455, 0.6252]`).
- **FC-3 (`c5d1dfe`) — Native Blackhole `VQBeTPolicy` (`vqbet`) & `MultiTaskDiTPolicy` (`multi_task_dit`)**:
  - Implemented `VQBeTTTML` (causal GPT + hybrid `VQBeTRgbEncoder`/`VQBeTHead` + Phase-1 RVQ) & `TTVQBeTInferenceEngine`: **`gpt_out_pcc = 0.999972`**, **`grad PCC = 0.999967–0.999978`**, **`inf_pcc = 0.999974`**, E2E `tt-lerobot-train --policy.type=vqbet` on `lerobot/pusht` PASS.
  - Implemented `MultiTaskDiTTTML` (RoPE + AdaLN-Zero `DiffusionTransformer` supporting both Diffusion & Flow Matching) & `TTMultiTaskDiTInferenceEngine`: Diffusion **`pred_pcc = 0.999978`, `sample_pcc = 0.999996`**, Flow Matching **`pred_pcc = 0.999982`, `sample_pcc = 0.999999`**, **`grad PCC = 0.999920–0.999988`** (`tests/test_vqbet_parity.py` + `tests/test_dit_parity.py` **4/4 PASS**).
- **FC-4 — CI, Docs, & Release**:
  - Added `.github/workflows/ci.yml` (CPU unit tests + syntax check), synced `PLAN.md`, added ADRs 0006–0011 in `docs/porting/DECISIONS.md`, and finalized the ASD-STE100 `README.md` Feature Completeness Matrix (100% Done across all tracked CLIs, training features, and policies).

---

## 2026-12-19 — Project Bootstrap, `tt_rsl_rl` Audit & Phase 0 Preparation

### Completed
- **Repository & Documentation Structure**:
  - Initialized `tt-lerobot` with [`PLAN.md`](PLAN.md), [`PROGRESS.md`](PROGRESS.md), [`README.md`](README.md), [`docs/porting/DECISIONS.md`](docs/porting/DECISIONS.md), and [`docs/porting/ENV.md`](docs/porting/ENV.md) following [`changh95/tt_rsl_rl`](https://github.com/changh95/tt_rsl_rl)'s ADR & phase-gated porting discipline.
  - Defined explicit scope separation from `changh95/tt_rsl_rl` (no classic PPO/SAC/locomotion duplication; focus on VLA/Transformer/DiT training, Zenoh remote serving + RTC, VLM planner/annotation, and `Robometer-4B`).
- **Owner Decisions Locked**:
  - **ADR-0001**: Primary `lerobot-train` backend = **`tt-train` (`ttml`)** (excluding abandoned `tt-xla` / `tt-blacksmith`).
  - **ADR-0002**: First targets = **VLA LoRA & Action Expert fine-tuning** directly (**Target 1A: `SmolVLA` ~450M** → **Target 1B: `π0.5` ~3.3B**, connecting into `changh95/tt-pi-0.5` 53 ms megakernel).
- **Host & Source-Level Audits**:
  - Verified QuietBox 2 hardware: 4× Blackhole (`2× p300c`, `/dev/tenstorrent/0..3`), `TT-KMD 2.9.0`, `Ubuntu 24.04.4 LTS` (`Linux 7.0.0-38-generic`), `Python 3.12.3`, 16 threads, 249 GiB RAM, 3.3 TiB NVMe.
  - Audited `/home/ttuser/experiments/tt-metal` (`fc953f683af`, 2026-12-16):
    - Verified `tt-train` is Blackhole-only and provides `ttml.autograd.Function`, `LoraModel`, `ttml.fsdp`, `SFTTrainer`, `GRPOTrainer`, `mse_loss`/`cross_entropy_loss`, `rmsnorm`/`layernorm`, `swiglu`/`gelu`, `rope`, `conv3d`, `AdamW`/`Muon`.
    - Verified `scaled_dot_product_attention_composite` in `tt-train/sources/ttml/ops/scaled_dot_product_attention.cpp` **already supports arbitrary 4D masks, GQA, unequal `S_q != S_k` (SmolVLA cross-attention), and selective K/V grad skip (frozen VLM / `π0.5` knowledge insulation)**.
    - Located QuietBox 2 mesh graph descriptors: `p150_mesh_graph_descriptor.textproto` (1-chip), `bh_1_2_line_line.textproto` (2-chip), `bh_qb_1_4_ring_ring.textproto` & `p300_x2_mesh_graph_descriptor.textproto` (4-chip).
  - Audited upstream LeRobot v0.7 `modeling_smolvla.py`, `smolvlm_with_expert.py`, and `modeling_pi05.py` to map exact op requirements.
- **Phase 0 Scripts Prepared**:
  - Added `scripts/tt_env.sh` (QuietBox 2 KMD 2.9.0 / Linux 7.0 / MGD topology selector) and `scripts/phase0_setup.sh` (submodules, Ubuntu 24.04 deps, `--build-tt-train`, Python 3.12 venv, LeRobot install).

- **GitHub Push**: Configured `gh auth setup-git` and pushed initial `PLAN.md`, `PROGRESS.md`, `docs/porting/{DECISIONS,ENV}.md`, and Phase 0 scripts to [`https://github.com/changh95/tt-lerobot`](https://github.com/changh95/tt-lerobot).
- **Venv Conflict Prevention**: Audited `tt-metal/tt_metal/python_env/requirements-dev.txt` (`numpy<2`, `datasets<3`, `transformers==5.12.1`) vs LeRobot v0.7 (`numpy>=2`, `datasets>=4.8`, `transformers>=5.22`) and confirmed `_ttml` uses `nanobind STABLE_ABI`. Updated `scripts/phase0_setup.sh` to create a clean dedicated Python 3.12.3 `.venv` with `torch==2.11.0+cpu`, `lerobot[dataset,training,smolvla,pi]`, and `--no-deps` editable `ttnn` + `ttml.pth`/`_ttml.pth`.

### Status
- **All 5 Roadmap Tracks Complete on QuietBox 2 (`phase-3-done`, `priority-2-done`, `priority-3-done`, `priority-4-done`, `track-3-done`)**:
  1. `lerobot-train`: 1-chip & 4-chip DDP fine-tuning for SmolVLA + 3.3B `π0.5` (+ VLM LoRA + Training-Time `RTC`).
  2. `lerobot-policy-server` (Zenoh): KV-cached Blackhole inference (`134.9 ms` SmolVLA, `255.6 ms` 3.3B `π0.5`) + `RTC (trained)` + `changh95/tt-pi-0.5` megakernel adapter.
  3. Dual-Chip System 2 + System 1 & `lerobot-annotate`: Blackhole `Qwen3-VL-4B-Instruct` (`46.9 tok/s`) OpenAI server running simultaneously on Chip 2 alongside Zenoh `PolicyServer` on Chip 0.
  4. `Robometer-4B` & Zero-Shot `TOPReward`: Native Blackhole `ttnn` prefill (`14.9×` & `10.0×` single-chip speedup) + 4-chip episode-parallel `tt-lerobot-score` (`47.78 frames/s`).
  5. Inference & Eval Deepening: On-device Blackhole `ttnn` SigLIP (`14.3×` SmolVLA, `25.8×` `π0.5` SO400M), `tt-pi-0.5` megakernel adapter, and closed-loop `tt-lerobot-eval` (`gym_pusht/PushT-v0`).

## 2026-12-22 — Tracks 1 → 2 → 3 Complete (Full Production, Scalability, & Next-Gen Policy Suite)

### Track 1 — Sim Success Proof, LIBERO Exit Gate 3, & Serving Ergonomics
- **1A — `ACT` Hybrid Trainable ResNet Backbone (`--train_backbone`, `--preload_images`)**:
  - `tests/test_act_parity.py` 2/2 PASS: `layer4.1.conv2` `0.999818`, `layer2.0.conv1` `0.999560`, `conv1` `0.998537` grad PCC vs pure PyTorch FP32 `ACTPolicy`.
  - 4-chip PushT (`4,000` steps, `BS=32`, `349.9 samples/s` device, `l1: 0.844 → 0.138`, `max_shard_diff = 0.0`) → closed-loop 20-ep Blackhole PushT eval jumped **7×** over frozen ResNet18: **`pc_success = 35.0%` (`7/20`), `60%` (`12/20`) `≥ 0.90` reward, `avg_max_reward = 0.811`, `avg_sum_reward = 99.3`**.
- **1B — LIBERO Spatial 3.3B `π0.5` 4-Chip Fine-Tuning → 53 ms Megakernel Sim Eval (`PLAN.md` Exit Gate 3)**:
  - Installed `hf-libero` + `mujoco 3.3.7` + `robosuite 1.4.0` cleanly with `MUJOCO_GL=egl`.
  - Fine-tuned from `lerobot/pi05_base` (0% zero-shot) on `lerobot/libero_spatial_image` task 0 (`24` episodes / `2,380` frames) across 4 Blackhole chips (`400` steps, `eff_bs=8`, `lora_rank=8`, `22.70 samples/s` device, `loss: 0.627 → 0.174` in `210.1 s`, `max_shard_diff = 0.0`, `export_verified = True`).
  - Closed-loop MuJoCo `libero_spatial` task 0 eval via `tt-lerobot-eval --engine auto` (auto-selected 53.5 ms `changh95/tt-pi-0.5` **`megakernel`**): **`30.0%` (`3/10`)** across 10 episodes (**`40.0%` (`2/5`)** first 5 eps, **`6.3 s/episode`**, `100%` JIT hits), filmstrip saved to `docs/assets/pi05_libero_spatial_success.png`.
- **1C — `--engine auto` & `megakernel` + `RTC` Ergonomics**:
  - Added `is_pi05_megakernel_available()` & `resolve_effective_engine()` in `tt_pi05_adapter.py`, wired across `engines.py`, `policy_server.py`, and `eval_cli.py` with fail-fast actionable diagnostics when `megakernel` is explicitly requested with `rtc_trained`.

### Track 2 — Multi-Chip Scalability & Production Ops
- **2A — 4-Chip `ttml.fsdp` + `RunnerType.MemoryEfficient` (`tests/test_fsdp_and_mem_eff.py`, 2/2 PASS)**:
  - `memory_efficient_runner` gradient parity vs default runner: **`out_pcc = 1.0`, `loss_diff = 0.0`, `min_grad_pcc = 1.0000`**.
  - Full 18L PaliGemma-2B + 18L Gemma-300M AdaRMS **ALL UNFROZEN (`2,412,092,448` trainable params)** on 4 Blackhole chips via `ttml.fsdp.fully_shard` (`108` wrapped submodules, **`3.972×` sharding → `607.2M` params/chip**) + `memory_efficient_runner` + AdamW: **`307.2 ms/step`**, loss dropping cleanly, exact unshard→reshard roundtrip (`2,412,092,448`).
- **2B — 4-Chip Simultaneous Multi-Robot Cluster (`tt-lerobot-cluster`, `tests/test_4chip_multi_robot_serving.py`, 1/1 PASS)**:
  - Simultaneously launched Chips 0/1/2 (`arm-0`, `arm-1`, `arm-2` Zenoh PolicyServers) + Chip 3 (`Qwen3-VL-4B-Instruct` VLM Server): all 4 READY in **`14.0 s`**, queried concurrently from 4 threads with zero contention (`20.0 s` total test).
- **2C — `--streaming` (`StreamingLeRobotDataset`) & Zero-UMD CPU CI**:
  - Unified `build_lerobot_dataset` / `make_infinite_dataloader` across all 4 trainers (live verified on Chip 0 ACT PushT at `279.4 samples/s` wall).
  - Lazy `__getattr__` in `serve/__init__.py`, `train/__init__.py`, `models/__init__.py` + `tests/conftest.py` → `pytest -m "not tt" -v`: **6/6 PASS in `3.15 s` with ZERO UMD initialization**.

### Track 3 — Next-Gen Policies, Joint System 2+1 VLA, RL GRPO, & 2-Chip TP VLM
- **3A — `DiffusionPolicy` (`1D U-Net` + `DDPM`/`DDIM`) & `PI0Policy` (`π0`)**:
  - `DiffusionUnet1dTTML` (`tests/test_diffusion_parity.py` PASS): `pred_pcc = 0.999925`, `grad PCC = 0.99976–0.99998`, hybrid `DiffusionRgbEncoder` `0.999910`, export `0.999991`. 4-chip PushT training (`1,200` steps, `BS=32`, `198.6 samples/s` device, `loss: 1.024 → 0.057`, `max_shard_diff = 0.0`) + closed-loop 10-ep `TTDiffusionInferenceEngine` DDIM eval (`44.8 env steps/s`).
  - `PI0FlowMatchingTTML` (`tests/test_pi0_parity.py` PASS): `loss rel = 0.135%`, `grad PCC = 0.999958–0.999986`, plus `TTPI0InferenceEngine`.
- **3B — Joint System 2 + System 1 Text+Action VLA (`JointTextActionVLATTML`, `tests/test_joint_text_action_vla.py`, 2/2 PASS)**:
  - Single fused pass computing `flow_matching` MSE + native `ttml.ops.loss.cross_entropy_loss` text CE: `v_pcc = 0.999995`, `logits_pcc = 0.999983`, `grad PCC = 0.99994–1.00000`, Knowledge Insulation `0.0` VLM leak.
  - 4-chip DDP simultaneous convergence: `flow: 0.2905 → 0.0383`, `text: 6.4609 → 0.0717`, `max_shard_diff = 0.0`.
- **3C — VLA RL Post-Training (`GRPO`, `tt_lerobot/rl/grpo_vla.py`, `tests/test_vla_grpo.py`, 2/2 PASS)**:
  - Differentiable clipped GRPO surrogate + KL-to-SFT-reference anchor in `ttml.autograd.Function`: **`grad PCC = 0.999974`** vs PyTorch FP32.
  - Live closed-loop PushT GRPO on Blackhole Chip 0 (`G=4` stochastic rollouts, 2 iterations in `3.54 s`): reward improved `mean 0.881 → 0.907` (`max 0.896 → 0.974`), exported native LeRobot checkpoint.
- **3D — 2-Chip TP System 2 VLM (`--num_chips 2`, `FABRIC_1D`) + Asymmetric Multi-Board Serving (`tests/test_2chip_tp_vlm_plus_sys1.py`, 1/1 PASS)**:
  - Board A (Chips 2–3, `1×2` TP `P300` `FABRIC_1D`) `Qwen3-VL-4B-Instruct` VLM Server: **`57.8–58.7 tok/s` decode (`77.4 ms` prefill, `303.5 ms` total multimodal VQA)** running simultaneously alongside Board B (Chip 0) System 1 Zenoh PolicyServer with zero contention!

## 2026-12-22 — Milestone 6 Complete (`milestone-6-production-docs`: Production `README.md`, Quickstarts, & Final Release)

### Completed
- Rewrote `README.md` with full QuietBox 2 architecture diagram, verified training/inference/VLM/reward/sim-eval benchmark tables, copy-paste quickstarts for all 7 CLIs (`tt-lerobot-train`, `tt-lerobot-train-pi05`, `tt-lerobot-train-act`, `tt-lerobot-policy-server`, `tt-lerobot-vlm-server`, `tt-lerobot-score`, `tt-lerobot-eval`), SO-101 & PushT interactive rollout tutorials, and complete hardware verification suite reference.
- Embedded 4-frame PushT Episode 0 completion visual (`docs/assets/act_pusht_ep0_success.png`) from Blackhole-trained dilated-ResNet50 ACT closed-loop evaluation.
- All 6 production-completion milestones (`milestone-1-trainer-siglip` through `milestone-6-production-docs`) hardware-verified on QuietBox 2, committed, tagged, and pushed to `origin/main`.

## 2026-12-22 — Milestone 5 Complete (`milestone-5-act-pusht`: Native Blackhole `ACTPolicy` + 4-Chip PushT Training & Closed-Loop Sim Success)

### Completed
- **Native Blackhole `ACTPolicy` Implementation (`tt_lerobot/models/act_ttml.py`)**:
  - Full 1:1 `ttml` mirror of unmodified upstream `lerobot.policies.act.modeling_act.ACT`: CVAE Encoder (`4L`, `[CLS, state, actions]`, `action_is_pad` mask, reparameterization trick, exact KL divergence loss), Transformer Encoder (`4L`, learnable 1D + 2D sinusoidal positional embeddings added to Q/K), Transformer Decoder (`1L` DETR object queries with self- & cross-attention + final LayerNorm + `action_head`), and `masked_l1_loss + kl_weight * mean_kld`.
  - Full 1:1 bidirectional weight load/export (`load_from_act_policy` / `export_to_act_policy`) across 1-chip and 4-chip replicated meshes.
  - Added `TTACTInferenceEngine` to `tt_lerobot/serve/engines.py` (`attach_tt_inference(policy)`), automatically accelerating `ACTPolicy` in `tt-lerobot-eval` and `tt-lerobot-policy-server`.
- **Gate A — Full Forward/Backward/Export Parity (`tests/test_act_parity.py`) — PASS in 24.3 s on Chip 0**:
  - Forward loss vs unmodified PyTorch FP32 `ACTPolicy`: `l1` `0.96852` vs `0.96875` (**`0.023%` rel diff**), `kld` `8.692` vs `8.750` (`0.67%`), `total` `87.89` vs `88.50` (`0.70%`).
  - Backward gradient PCC across all 9 depth-sampled layers (Action Head → Decoder → Encoder → Image 1×1 Conv → Latent → CVAE Encoder): **`0.999066 – 0.999982`**.
  - Eval inference PCC: **`0.999880`**; exported PyTorch reload PCC: **`0.999996`**.
- **End-to-End ACT Trainer & CLI (`tt-lerobot-train-act`, `tt_lerobot/train/act_trainer.py`)**:
  - Supports 1-chip & 4-chip `1×4` DDP, `--cache_vision` (all 25,650 PushT frames cached in `37.0 s` / `233 MB` RAM for `resnet18`), `--vision_backbone resnet50 --replace_final_stride_with_dilation` (`6×6 = 36` spatial tokens), RABC, `grad_accum_steps`, `save_freq`, exact AdamW `resume_from`, and JSONL/Trackio/WandB logging.
- **Verified Hardware Benchmarks & Closed-Loop `PushT-v0` Success (`tt-lerobot-eval` on Blackhole Chip 0)**:
  - **1-Chip `ResNet18` (`BS=16`)**: `13.86 ms/step` = **`1,154.5 samples/s` device** (`823.5 samples/s` wall).
  - **4-Chip DDP `ResNet18` (`BS=64`, 5,000 steps in `152.4 s`)**: `26.87 ms/step` = **`2,381.6 samples/s` device** (`2,120.8 samples/s` wall, `2.58×` wall scaling, `max_shard_diff = 0.0`, `l1: 0.887 → 0.143`).
  - **4-Chip DDP Dilated `ResNet50` (`6×6` grid, `BS=64`, 8,000 steps = 512,000 samples across all 25,650 PushT frames)**: `30.16 ms/step` = **`2,122.0 samples/s` device** (`1,201.4 samples/s` wall, `l1: 0.927 → 0.101`, `max_shard_diff = 0.0`, unmodified `ACTPolicy.from_pretrained` verified).
  - **Closed-Loop Blackhole `gym_pusht/PushT-v0` Eval (20 full 300-step episodes in `18.39 s` = `0.92 s/ep`)**:
    - **`pc_success = 15.0%`** (`3/20` exact `>= 95%` IoU completions, episodes `0, 13, 16` hitting `1.000` reward, Episode 0 completed in 220 steps), **`6/20` (`30%`) episodes >= `0.90` reward**, **`avg_max_reward = 0.580`** (up to **`0.624`** on `n_action_steps=32`).

## 2026-12-22 — Milestone 4 Complete (`milestone-4-interactive-rollout`: Unmodified `lerobot-rollout --interactive=true` Dual-Chip E2E)

### Completed
- **SmolVLA Feature Schema Sync (`tt_lerobot/train/smolvla_trainer.py`)**:
  - Synced exported `policy_cfg.input_features` / `output_features` to `ds_meta.features` (via `dataset_to_policy_features` + `rename_map`), matching `pi05_trainer.py` so every SmolVLA checkpoint passes unmodified `PolicyRunner` and `lerobot-rollout` contract admission out of the box (refreshed `outputs/smolvla_pusht_4chip/pretrained_model` on 4 Blackhole chips: `256` PushT samples cached in `3.8 s` (`67.6 samples/s`), **`225.4 samples/s`** 4-chip DDP throughput, `max_shard_diff = 0.0`).
  - Added ready-to-run `examples/remote_inference/smolvla_pusht_server.yaml`.
- **Unmodified `lerobot-rollout --interactive=true` Dual-Chip Hardware Verification (`tests/test_interactive_rollout_dual_chip.py`) — PASS in 31.5 s**:
  - **Simultaneous Blackhole Chip 0 (System 1 `tt-lerobot-policy-server` Zenoh SmolVLA) + Blackhole Chip 2 (System 2 `tt-lerobot-vlm-server` `Qwen3-VL-4B-Instruct` OpenAI HTTP)** driving unmodified `lerobot-rollout --strategy.type=base --robot.type=sim --robot.env.type=pusht --interactive=true`.
  - Exercised live `/help` → `/start` → `/vqa` (`2.4 s`, accurately identified green T-shaped block & gray T-shaped target) → `/subtask` → `/autosteer` (`1.2 s`, live Chip 2 closed-vocabulary subtask replanning) → `/stop`.
  - Measured **`9.99 Hz` exact cadence** (`116 ticks`, **`0/115` over-budget**, `97` live Zenoh Blackhole actions sent, `98.5 ms` average pacing headroom).

## 2026-12-22 — Milestone 3 Complete (`milestone-3-rabc-resume`: Closed-Loop Blackhole `Robometer-4B` → `RABC`, `grad_accum`, Exact AdamW Resume, & JSONL/Trackio/WandB Logging)

### Completed
- **Shared Production Trainer Utilities (`tt_lerobot/train/train_utils.py`)**:
  - **RABC Sample Weighting (`build_rabc_weighter`, `apply_sample_weights_to_loss_mask`)**: wraps unmodified upstream `lerobot.rewards.RABCWeights`, auto-selecting `*.progress` (e.g. `robometer.progress`) from native `scores/<name>.parquet` and folding per-sample weights into `loss_mask` to match upstream `(per_sample_loss * sample_weights).mean()` identically across 1-chip and 4-chip DDP (`< 1e-5` exact match).
  - **Exact Resumable Checkpointing (`save_training_state`, `load_training_state`)**: persists trainable weights (`param::*`), `ttml.optimizers.AdamW` first/second moments (`exp_avg::*`, `exp_avg_sq::*`) & optimizer step counter, global step, and NumPy/PyTorch RNGs to `training_state.safetensors` + `training_state.json` (anonymous-RAM KMD 2.9.0 safe, supporting both 1-chip and 4-chip replicated meshes).
  - **Structured Logging (`MetricsLogger`)**: streams per-step metrics to `metrics.jsonl` (`--log_jsonl`) with optional `trackio` (`--trackio_project`) and `wandb` (`--wandb_project`) sinks.
- **Wired Across Both `tt-lerobot-train` (`smolvla_trainer.py`) and `tt-lerobot-train-pi05` (`pi05_trainer.py`)**:
  - Added `--dataset.root`, `--rabc_score_name`, `--rabc_signal`, `--rabc_kappa`, `--grad_accum_steps` (zero extra Blackhole DRAM via per-microbatch `reset_graph()`), `--save_freq`, `--resume_from`, `--log_jsonl`, `--trackio_project`, and `--wandb_project`.
- **End-to-End Hardware Verification (`tests/test_rabc_and_resume.py` + 4-Chip `π0.5` Smoke) — 2/2 PASS**:
  - **Full Closed Blackhole Loop (`SmolVLA`, Chip 0)**: `tt-lerobot-score` (`Robometer-4B` on `lerobot/svla_so101_pickplace` Ep 0) → `tt-lerobot-train --rabc_score_name robometer --grad_accum_steps 2 --save_freq 6 --steps 12` → `--resume_from checkpoint_step_000006`: **`step7_diff = 0.000000`** (bit-exact first resumed forward!), **`max_traj_diff = 0.002930`** across all 6 resumed steps, 12/12 `metrics.jsonl` rows verified with `rabc_mean_weight` & `effective_batch_size=8`.
  - **4-Chip DDP `π0.5` (`grad_accum=2`, `eff_bs=8`, `save_freq=2` → `--resume_from`)**: **`32.25 samples/s` device throughput**, resumed steps 3–4 mean loss `0.25261` vs uninterrupted `0.25249`, **`max_shard_diff = 0.000000`**.

## 2026-12-22 — Milestone 2 Complete (`milestone-2-pi05-megakernel`: Live `changh95/tt-pi-0.5` 53 ms Megakernel in LeRobot + Zenoh)

### Completed
- **Real `changh95/tt-pi-0.5` Backend (`TTPI05RepoBackend` in `tt_lerobot/serve/tt_pi05_adapter.py`)**:
  - Auto-discovers local `changh95/tt-pi-0.5` checkout (`TT_PI05_REPO`, sibling `../tt-pi-0.5`, or `~/experiments/tt-pi-0.5`), safely extending Python `models.__path__` without colliding with `tt-metal/models` and defaulting `PI05_DISPATCH=tensix` (`11×10` grid for QuietBox 2 `p300c`).
  - Zero-copy in-memory `_InMemoryPI0WeightLoader` extracts weights directly from an already-loaded LeRobot `PI05Policy` (fixing `transformers >= 5.22` `vision_tower.vision_model.*` flattening) — works seamlessly on both HF `lerobot/pi05_base` and Blackhole-trained LoRA-merged checkpoints with zero duplicate 14 GB disk reads.
  - Transparently drops LeRobot `empty_cameras` masked slots (mathematically equivalent under openpi attention) and manages the `open_pi05_device` 64 KiB worker-L1 cut lifecycle across `tt-lerobot-policy-server` (`TT_LEROBOT_ENGINE=megakernel`) and `tt-lerobot-eval` (`--engine=megakernel`).
- **End-to-End Hardware Verification (`tests/test_pi05_megakernel_live.py`) — 2/2 PASS on QuietBox 2 Chip 0**:
  - **Direct Real SO-101 Parity (`outputs/pi05_so101_4chip_lora_rtc/pretrained_model` on `lerobot/svla_so101_pickplace`)**: **`PCC = 0.999954`**, **`MAE = 0.006138`**, **`53.55 ms` raw `sample_actions` (`56.44 ms` median / `55.33 ms` min full `predict_action_chunk`, `17.7–18.7 Hz`, `4.77×` faster than Blackhole `ttml` `255.6 ms` and `14.2×` faster than pre-Track-3 `760 ms`)**.
  - **Live Zenoh CLI Subprocess (`TT_LEROBOT_ENGINE=megakernel tt-lerobot-policy-server`)**: served unmodified LeRobot `RemoteClient` + `RemoteInferenceEngine` (`ExecutionMode.CHUNK`) with `480×640` dual RGB cameras — **`first_chunk = 135.8 ms`**, **15/15 finite SO-101 joint actions dispatched in `638.9 ms`**.

## 2026-12-22 — Milestone 1 Complete (`milestone-1-trainer-siglip`: 1-Chip & 4-Chip Data-Parallel Blackhole `SigLIP` in Trainers)

### Completed
- **Multi-Chip Data-Parallel `SigLIPVisionTTNN` (`tt_lerobot/models/siglip_ttnn.py`)**:
  - Upgraded `SigLIPVisionTTNN` for automatic `1×N` mesh replication (`ReplicateTensorToMesh` weights) and `dim=0` data-parallel batch sharding (`ShardTensorToMesh` → `ConcatMeshToTensor`, handling non-divisible batch padding and `local_bsz` pixel-shuffle in `SmolVLMConnector`).
  - Added explicit `.deallocate()` on `SigLIPVisionTTNN` and `_SigLIPEncoderLayerTTNN` so `--cache_vision` frees Blackhole DRAM immediately before uploading `ttml` training weights.
- **On-Device Vision Acceleration in Both Trainers (`smolvla_trainer.py`, `pi05_trainer.py`)**:
  - Added `use_tt_vision: bool = True` (`--no_tt_vision` CLI flag) to both `tt-lerobot-train` and `tt-lerobot-train-pi05`.
  - Accelerates BOTH `--cache_vision` (batched across all 1 or 4 Blackhole chips in parallel) AND online uncached full-dataset training (`cache_vision=False`, monkey-patching `embed_image` on the same open `ttml` mesh device with clean `finally` restore + deallocation).
- **Verified Hardware Benchmarks (QuietBox 2)**:
  - **4-Chip `--cache_vision` SmolVLA (`lerobot/pusht`, 256 samples × 3 cams)**: **`8.4 s` (`30.5 samples/s`, ~30× faster than CPU)**, followed seamlessly by 4-chip DDP training (`166.0 samples/s`, `max_shard_diff = 0.0`).
  - **4-Chip `--cache_vision` `π0.5` (`lerobot/svla_so101_pickplace`, 64 samples × 3 cams)**: **`4.8 s` (`13.3 samples/s`, ~21× faster than CPU)**, followed seamlessly by 4-chip DDP training (`27.8 samples/s`, `max_shard_diff = 0.0`).
  - **1-Chip Online Uncached Training (`cache_vision=False`, zero pre-caching)**:
    - SmolVLA (`BS=4`, 12 `512×512` frames/step): `wall = 211.8 ms/step` (`18.9 samples/s`, ~15× faster than CPU vision).
    - 3.3B `π0.5` (`BS=2`, 6 `224×224` SO400M frames/step): `wall = 349.7 ms/step` (`5.7 samples/s`, ~10× faster than CPU vision).

## 2026-12-21 — Track 3 Complete (`track-3-done`: On-Device Blackhole `SigLIP`, `tt-pi-0.5` Adapter, & Closed-Loop `lerobot-eval`)

### Completed
- **On-Device Blackhole `ttnn` SigLIP Vision Encoders (`tt_lerobot/models/siglip_ttnn.py`)**:
  - Runs on the **same open Blackhole mesh device** already used by `ttml` (`ttml.autograd.AutoContext.get_instance().get_device()`), eliminating host CPU vision bottlenecks with zero second device handle.
  - Ports BOTH:
    - **SmolVLA SigLIP (`512×512`, `patch=16`, 1024 patches, 12L `H=768, I=3072, heads=12`) + on-device 4×4 pixel-shuffle `SmolVLMConnector` (`12288 -> 960`)**: **`PCC = 0.999714`**, **`18.2 ms` vs `259.8 ms` CPU (`14.3×` speedup)**.
    - **`π0.5` SigLIP-SO400M (`224×224`, `patch=14`, 256 patches, 27L `H=1152, I=4304->4320, heads=16, head_dim=72->96` with exact `scale=1/sqrt(72)`) + `PaliGemmaMultiModalProjector` (`1152 -> 2048`)**: **`PCC = 0.999931`**, **`20.3 ms` vs `522.5 ms` CPU (`25.8×` speedup)**.
  - Wired into `TTSmolVLAInferenceEngine` and `TTPI05InferenceEngine` (`tt_lerobot/serve/engines.py`, default `use_tt_vision=True`), slashing end-to-end 10-step Blackhole inference latency:
    - **SmolVLA (`2× 512×512` + 16L VLM + 10-step Expert)**: `446.9 ms` → **`134.9 ms`** (`119.6 ms` raw `sample_actions`, **`3.31×` faster e2e**, `Action PCC = 0.999907`).
    - **3.3B `π0.5` (`2× 224×224` + 18L PaliGemma-2B + 10-step AdaRMS Expert)**: `760.0 ms` → **`255.6 ms`** (`chunk`, **`2.97×` faster e2e**, `PCC = 0.999930`); `763.3 ms` → **`265.4 ms`** (`rtc_trained delay=4`, **`2.88×` faster e2e**, `PCC = 0.999272`).
  - Re-verified `tests/test_remote_policy_server.py` (2/2 PASS, including live Zenoh `PolicyServer` for both SmolVLA and `π0.5` `RTC_TRAINED`).
- **`changh95/tt-pi-0.5` Pluggable Megakernel Adapter (`tt_lerobot/serve/tt_pi05_adapter.py`)**:
  - Defines `PI05MegakernelBackend` protocol, `resolve_pi05_megakernel_backend` (`TT_PI05_BACKEND="pkg.mod:Class"`), and `TTPI05MegakernelAdapter` wired into `attach_tt_inference(..., engine="megakernel")` and `tt-lerobot-policy-server` (`TT_LEROBOT_ENGINE=megakernel`, example YAML `examples/remote_inference/pi05_megakernel_server.yaml`).
  - Extracts LeRobot `RTC mode="trained"` hard-prefix tensors (`hard_prefix`, `hard_prefix_mask`) for megakernels advertising `supports_rtc_trained=True` and supports seamless fallback to `TTPI05InferenceEngine` otherwise.
- **Closed-Loop Blackhole Simulation Evaluation (`tt-lerobot-eval`, `tt_lerobot/eval/eval_cli.py`)**:
  - Drop-in Blackhole wrapper around unmodified `lerobot.scripts.lerobot_eval.eval_policy_all`, supporting any LeRobot gym suite (`pusht`, `aloha`, `libero`, `metaworld`, ...), MP4 rollout recording, and `eval_info.json`.
  - Fixed `tt_lerobot/train/pi05_trainer.py` import (`lerobot.utils.feature_utils.dataset_to_policy_features`).
  - **100% Blackhole Train → Blackhole Inference → Simulation Eval Closed Loop**:
    - Trained `SmolVLA` on `lerobot/pusht` across **4 Blackhole chips** (`100 steps`, `batch_size=16`, `12.03 s` wall, **`167.4 samples/s`**, `loss: 0.852 → 0.443`, `max_shard_diff = 0.0`, exported to `outputs/smolvla_pusht_4chip/pretrained_model`).
    - Evaluated that checkpoint via unmodified `eval_policy_all` on Blackhole Chip 0 (`ttnn` SigLIP + `ttml` VLM/Expert) inside headless `gym_pusht/PushT-v0`: **2 episodes × 100 steps completed in `1.16 s` (`0.58 s/episode`, `172.7 env steps/s`)**, writing `eval_info.json` and valid MP4 video (`11.6 KB`).
- **Verification (`tests/test_siglip_and_eval.py`)**: **3/3 PASS in 146.7 s on QuietBox 2**.

## 2026-12-21 — Priority 4 Complete (`priority-4-done`: Blackhole `Robometer-4B`, Zero-Shot `TOPReward`, & 4-Chip `tt-lerobot-score`)

### Completed
- **Shared Blackhole `ttnn` Qwen3-VL Prefill Engine (`tt_lerobot/rewards/qwen3_vl_prefill.py`)**:
  - Converts any fine-tuned HF `Qwen3VLForConditionalGeneration` checkpoint (including `lerobot/Robometer-4B`'s resized vocab `151,674` padded to `151,936`) with isolated per-model `TT_CACHE_PATH` and race-free `.cache_ready` `fcntl` locking (`LOCK_EX` on first build, concurrent `LOCK_SH` across 4-chip workers).
  - Supports multi-image (`pixel_values` + `image_grid_thw`) AND video (`pixel_values_videos` + `video_grid_thw`, decomposed into per-frame temporal slices), full-sequence hidden-state extraction (`get_last_token=-1` + final RMSNorm), and three precision tiers (`bf16` full BF16 + HiFi4 across ViT & LM, `accuracy` BF16 Attn + BFP8 MLP, `performance`).
  - **Root-Cause Fix for `tt-metal` ViT Padding Leakage (`install_vit_window_mask_wrapper`)**: Discovered `tt-metal`'s `DropInVisionTransformer.forward_single_user` pads each image from `unpadded_seq_len` up to a multiple of `2048` with zeros and runs unmasked non-causal `scaled_dot_product_attention`, causing real patches to attend to padded zeros (`ViT PCC = 0.808`). Supplying `cu_window_seqlens = [0, unpadded_seq_len, padded_seq_len]` on-device isolates real patches at zero extra memory cost, jumping ViT PCC from `0.808` → `0.97+` (applied to BOTH `Qwen3VLPrefillEngine` and `Qwen3VLBlackholeEngine`).
- **Native Blackhole Reward Model Backends & Multi-Chip CLI**:
  - `tt_lerobot/rewards/robometer_ttnn.py` (`TTRobometerEngine`, `attach_tt_robometer`): hooks directly into unmodified `RobometerRewardModel._compute_rbm_logits`.
  - `tt_lerobot/rewards/topreward_ttnn.py` (`TTTOPRewardEngine`, `attach_tt_topreward`): hooks directly into unmodified `TOPRewardModel.compute_log_probability` (full BF16 + HiFi4 ViT & LM + exact BF16 `lm_head` on `hidden[-2:-1]`).
  - `tt_lerobot/rewards/score_cli.py` (`tt-lerobot-score`): 1-chip and 4-chip episode-parallel CLI (`--num_chips 4`, isolated Chips `0..3` via `scripts/tt_env.sh 1chip <id>` + `OMP_NUM_THREADS=4`) writing native LeRobot `scores/<name>.parquet` + `scores/<name>_info.json` via `add_scores`.
- **End-to-End Hardware Verification (`tests/test_robometer_parity.py`) — 3/3 PASS on QuietBox 2**:
  - **`Robometer-4B` (`lerobot/Robometer-4B`, Chip 0, 4 real `svla_so101_pickplace` prefixes × 4 `480×640` frames)**:
    - `progress`: **`PCC = 0.999859`**, **`MAE = 0.004706`** (`pt=[0.217, 0.232, 0.726, 0.796]` vs `tt=[0.224, 0.230, 0.726, 0.787]`).
    - `success_probability`: **`PCC = 0.999842`**, **`MAE = 0.007654`** (`0.0005` → `0.8470`).
    - Speed: **`2.12 s`** Blackhole vs `31.65 s` PyTorch CPU (**`14.92×` single-chip speedup**).
  - **Zero-Shot `TOPReward` (`Qwen/Qwen3-VL-4B-Instruct`, Chip 0, 5 real video prefixes)**:
    - `add_chat_template=True`: **`MAE = 0.0886 nats`** (exact `-0.1269` at episode completion).
    - `add_chat_template=False`: **`MAE = 0.3500 nats`**, **`PCC = 0.8555`**.
    - Speed: **`0.867 s`** Blackhole vs `8.680 s` PyTorch CPU (**`10.01×` single-chip speedup**).
  - **4-Chip Episode-Parallel `tt-lerobot-score` (Chips `0, 1, 2, 3`, 4 real episodes / `982` frames / `96` prefixes)**:
    - 1-chip compute `59.12 s` (`16.61 frames/s`) → 4-chip compute **`20.55 s` (`47.78 frames/s`, `2.88×` multi-chip compute scaling, ~`43×` faster than CPU)**; total wall time `145.51 s` → `121.66 s`.
    - Native `list_scores` / `load_scores_info` / `load_episode_scores` verified with **bit-identical 1-chip vs 4-chip parity** (`1c_vs_4c_max_diff = 0.000000` on all 4 episodes).

## 2026-12-21 — Priority 3 Complete (`priority-3-done`: Blackhole `Qwen3-VL-4B` OpenAI Server, `lerobot-annotate`, & Simultaneous Dual-Chip System 2 + System 1)

### Completed
- **Native Blackhole `Qwen3-VL-4B-Instruct` Multimodal Engine (`tt_lerobot/vlm/qwen3_vl_engine.py`)**:
  - Wraps `tt-metal`'s `models/demos/qwen3_vl` (`DropInVisionTransformer` + DeepStack visual embeddings + 36-layer `Transformer` + paged-attention `Generator` with `enable_trace=True` and on-device sampling) on a single isolated Blackhole chip (`P150` / `p300c` ASIC).
  - Handles single-image, multi-image (isolated per-image ViT encoding), high-res contact sheets (`1120×672`), and text-only OpenAI chat messages, with a `transformers >= 5.22` compatibility shim on `fast_pos_embed_interpolate` and clean host top-p sampling for the prefill token.
  - **Measured single-chip Blackhole performance (Chip 2, warm JIT)**: **`12.6 ms` Vision Transformer (`224×224`)**, **`76.5 ms` prefill**, **`46.9 tok/s` traced decode** (`~0.5–1.6 s` end-to-end VQA / subtask planning).
- **OpenAI-Compatible Server CLI (`tt-lerobot-vlm-server`, `tt_lerobot/vlm/openai_server.py`)**:
  - Serves `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions` (`fastapi` + `uvicorn`) directly compatible with unmodified `lerobot-annotate` and `lerobot.rollout.planner.VlmPlanner`.
  - Fixed `tt_lerobot/serve/policy_server.py` (`from __future__ import annotations` broke `draccus` `@parser.wrap()` dataclass resolution on CLI launch).
- **End-to-End Hardware Verification (`tests/test_vlm_and_system2_system1.py`) — 3/3 PASS in 77.2 s on QuietBox 2**:
  - **Unmodified `VlmPlanner` (Chip 2)** on real `lerobot/svla_so101_pickplace` camera frames (`640×480`):
    - `QueryKind.VQA` (`1509.1 ms`): accurately grounded the SO-101 robot arm, transparent box with orange frame, and pink LEGO brick on the table.
    - `QueryKind.NEXT_SUBTASK` with closed vocabulary (`1336.5 ms` turn 1, `1633.3 ms` multi-image turn 2 with history): emitted valid JSON matching closed vocabulary (`'pick up the pink lego brick'`, `previous command: in progress`).
  - **Unmodified `lerobot-annotate` CLI (Chip 2)** on Episode 0 (`303 frames`, `10.1 s`):
    - Full `plan` + `interjections` + `vqa` + `StagingValidator` + `LanguageColumnsWriter` completed in **`33.4 s`** (`rc=0`), writing **`303/303`** `language_persistent` rows and **`4`** `language_events` timestamps.
  - **Simultaneous Dual-Chip System 2 (Chip 2 VLM) + System 1 (Chip 0 Zenoh PolicyServer)**:
    - Two independent Blackhole server processes (`TT_VISIBLE_DEVICES=2` running `tt-lerobot-vlm-server` `Qwen3-VL-4B-Instruct`, and `TT_VISIBLE_DEVICES=0` running `tt-lerobot-policy-server` `SmolVLA` over Zenoh) ran **simultaneously** with parallel threads (`Sys1 Chip 0 = 380.6 ms -> 10 SO-101 actions` dispatched while `Sys2 Chip 2` replanned concurrently, zero device conflicts).

## 2026-12-19 — Priority 2 Complete (`priority-2-done`: Blackhole Zenoh `tt-lerobot-policy-server` + `RTC trained`)

### Completed
- **KV-Cached Blackhole Inference Engines (`tt_lerobot/serve/engines.py`)**:
  - Added `compute_vlm_kv_cache` + `denoise_step` (under `ttml.common.utils.no_grad()`) to both `SmolVLAFlowMatchingTTML` and `PI05FlowMatchingTTML`.
  - Implemented `TTSmolVLAInferenceEngine`, `TTPI05InferenceEngine`, and `attach_tt_inference(policy)` — replaces `policy.model.sample_actions` on unmodified upstream `SmolVLAPolicy` / `PI05Policy` with Blackhole KV-cached Euler denoising (including forward-only `RTC mode="trained"` hard-prefix conditioning for `π0.5`).
- **Zenoh Remote Policy Server (`tt-lerobot-policy-server`, `tt_lerobot/serve/policy_server.py`)**:
  - Drop-in Blackhole-accelerated `lerobot-policy-server` wiring `attach_tt_inference` directly into unmodified `lerobot.inference.PolicyRunner`, `SessionWorker`, `PolicyServer`, and `ZenohTransport` (`eclipse-zenoh 1.10.2`, `msgpack 1.2.4`).
  - Added ready-to-run configs `examples/remote_inference/smolvla_so101_server.yaml` and `examples/remote_inference/pi05_so101_rtc_server.yaml`.
  - Fixed `pi05_trainer.py` to sync `policy_cfg.input_features` / `output_features` to the fine-tuned dataset schema (`dataset_to_policy_features` + `rename_map`) so exported checkpoints pass unmodified `PolicyRunner` admission out of the box.
- **End-to-End Verification (`tests/test_remote_policy_server.py`) — 2/2 PASS on Blackhole Chip 0**:
  - **SmolVLA** (Phase 2 4-chip Blackhole-trained checkpoint `outputs/smolvla_so101_4chip_lora/pretrained_model`):
    - 10-step KV-cached Blackhole inference parity vs PyTorch: **`PCC = 0.999918`** (`446.9 ms` e2e incl. CPU SigLIP).
    - Live Zenoh `PolicyServer` ↔ unmodified `RemoteClient` + `RemoteInferenceEngine` (`ExecutionMode.CHUNK`): **10/10 finite SO-101 actions dispatched**.
  - **3.3B `π0.5`** (Phase 3 4-chip Blackhole-trained LoRA + `RTC` checkpoint `outputs/pi05_so101_4chip_lora_rtc/pretrained_model`):
    - 10-step KV-cached Blackhole inference parity vs PyTorch:
      - `mode=chunk`: **`PCC = 0.999922`** (`760.0 ms` e2e incl. CPU SigLIP on 2 cameras).
      - `mode=rtc_trained (delay=4)`: **`PCC = 0.999189`** (`763.3 ms` e2e).
    - Live Zenoh `PolicyServer` (`supported_modes=[chunk, rtc_trained]`, `training_max_delay=8`) ↔ unmodified `RemoteClient` + `RemoteInferenceEngine` (`ExecutionMode.RTC_TRAINED`): **20/20 finite SO-101 actions dispatched continuously over Zenoh**.

## 2026-12-19 — Phase 3 Complete (`phase-3-done`: Full 3.3B `π0.5` 1-Chip & 4-Chip DDP + VLM LoRA + Training-Time `RTC`)

### Completed
- **Full 18-Layer `π0.5` TTML Implementation (`tt_lerobot/models/pi05_ttml.py`)**:
  - Exact layer-for-layer mirror of upstream `PI05Pytorch` + `PaliGemmaWithExpertModel` (18 PaliGemma-2B layers `width=2048, mlp=16384` + 18 Gemma-300M `AdaRMS` Action Expert layers `width=1024, mlp=4096`, `GQA 8/1`, `head_dim=256`, `GeGLU`, final `AdaRMSNorm`, native HF half-split RoPE via `apply_hf_rope`).
  - Supports frozen PaliGemma-2B (`ttml.common.utils.no_grad()` zero-VLM-activation path), `precomputed_vlm_kv` fast path, PaliGemma-2B LoRA (`inject_vlm_lora`, 72 adapters), `knowledge_insulation` K/V detach, and training-time Real-Time Chunking (`rtc_training_max_delay > 0`, per-token `adarms_cond [B, 1, 50, 1024]`).
  - Explicit `np.array(..., copy=True)` anonymous-RAM upload prevents Linux 7.0 / KMD 2.9.0 `MAP_PRIVATE` livelock even on 14.47 GB `lerobot/pi05_base` safetensors checkpoints.
- **End-to-End `π0.5` Trainer & CLI (`tt-lerobot-train-pi05`, `tt_lerobot/train/pi05_trainer.py`)**:
  - Auto-computes missing `q01`/`q99` quantile stats for datasets lacking them so `π0.5`'s `QUANTILES` normalizer works out of the box on any `LeRobotDataset` v3.
  - Full 1-chip & 4-chip `1×4` ring DDP (`ttml.sync_gradients`) + native LeRobot checkpoint export & unmodified `PI05Policy.from_pretrained` verification.
- **Gate 3a — Full 18-Layer `π0.5` Parity Suite (`tests/test_pi05_parity.py`) — 3/3 PASS**:
  - Standard `π0.5` (`rtc_delay=0`): `pt_loss=1.609464`, `tt_loss=1.625000` (`rel=0.96%`); all 8 depth-sampled layers (`action_out_proj`, `expert_norm.dense`, `expert.17` MLP & AdaRMS, `expert.8`, `expert.0`, `time_mlp_in`, `action_in_proj`) gradient PCC **`0.999875 – 1.000000`**.
  - Training-Time `RTC` `π0.5` (`rtc_delay=8`, per-token `AdaRMS`): `pt_loss=1.658930`, `tt_loss=1.671875` (`rel=0.78%`); all 8 gradient PCCs **`0.999882 – 1.000000`**.
  - PaliGemma-2B LoRA (`r=8`, 72 adapters) + 18L `AdaRMS` Expert 10-step train + merged export to unmodified `PI05Policy`: `steady_step=176.2 ms`, `loss: 1.6406 → 0.6680`, merged export `exported_pt=0.662229` (`rel=0.87%`).
- **Gate 3b — Real Pretrained 3.3B `lerobot/pi05_base` Fine-Tuning on `lerobot/svla_so101_pickplace` (100 steps, 3 cameras / 1,018 tokens/sample)**:

| Mode | Chips | Global BS | Trainable / Device Params | Loss (`init → final`) | Device Step | Device Throughput | Wall Throughput | DDP Scaling | 4-Chip `max_diff` | Native Export & `from_pretrained` |
| :--- | :---: | :---: | ---: | :---: | ---: | ---: | ---: | :---: | :---: | :---: |
| Gemma-300M `AdaRMS` Expert (`1×1`) | 1 | 2 | 430.1M / 2.41B | `0.334 → 0.124` | 249.9 ms | **8.00 samples/s** | 7.29 samples/s | 1.00× | — | **PASS** |
| Gemma-300M `AdaRMS` Expert (`1×4` DDP) | 4 | 8 | 430.1M / 2.41B | `0.312 → 0.087` | 280.8 ms | **28.49 samples/s** | 20.93 samples/s | **3.56× (89.0%)** | **`0.000000`** | **PASS** |
| PaliGemma-2B LoRA (`r=8`) + `AdaRMS` Expert + `RTC(delay=8)` (`1×4` DDP) | 4 | 4 | 431.1M / 2.41B | `0.356 → 0.115` | 332.2 ms | **12.04 samples/s** | 10.52 samples/s | — | **`0.000000`** | **PASS** (LoRA merged + `RTC`) |

## 2026-12-19 — Phase 2 Complete (`phase-2-done`: SmolVLA Full 16-Layer 1-Chip & 4-Chip DDP)

### Completed
- **Full 16-Layer SmolVLA TTML Implementation (`tt_lerobot/models/smolvla_ttml.py`)**:
  - Exact layer-for-layer mirror of upstream `SmolVLMWithExpertModel` + `VLAFlowMatching` (16 VLM Llama layers `960/2560`, 16 Action Expert layers `720/2048` with alternating joint self-attn & cross-attn, `GQA 15/5`, `head_dim=64`, native HF half-split RoPE, `state_proj`, `action_in_proj`, `action_out_proj`, `action_time_mlp`).
  - Supports both `train_expert_only` (upstream default) and VLM LoRA (`inject_vlm_lora` via `ttml.modules.LoraModel`), plus bidirectional 1:1 weight load/export (`load_from_smolvla_policy` / `export_to_smolvla_policy` with LoRA weight merging and multi-chip replicated tensor gather).
- **End-to-End `LeRobotDataset` Trainer & CLI (`tt-lerobot-train`, `tt_lerobot/train/smolvla_trainer.py`)**:
  - Integrates unmodified `LeRobotDataset` v3, `make_policy`, `make_pre_post_processors` (including upstream `rename_stats` + `normalizer_processor` overrides for `--rename_map` & `--empty_cameras`), cosine LR with warmup, `clip_grad_norm`, `AdamW(stochastic_rounding=True)`, optional `--cache_vision` frozen SigLIP prefix caching, 1-chip & 4-chip `1×4` ring DDP (`ttml.sync_gradients`), and native LeRobot checkpoint saving + `SmolVLAPolicy.from_pretrained` reload verification.
- **Gate 2a — Full 16-Layer Parity Suite (`tests/test_smolvla_parity.py`) — 2/2 PASS**:
  - `test_smolvla_16layer_full_forward_backward_parity` vs unmodified PyTorch FP32 `SmolVLAPolicy`:
    - Forward loss: `pt=1.877699`, `tt=1.882812` (`rel=0.27%`)
    - Backward gradient PCC across full 16-layer depth: `action_out_proj=0.999943`, `expert.15.mlp.down_proj=0.999919`, `expert.15.cross_attn.q_proj=0.999840`, `expert.8.self_attn.q_proj=0.999877`, `expert.0.self_attn.q_proj=0.999878`, `action_time_mlp_in=0.999878`, `action_in_proj=0.999812`, `state_proj=0.999824` (gradients flowing through all 16 frozen VLM layers!).
  - `test_smolvla_vlm_lora_train_and_export_roundtrip`: 25 steps VLM LoRA (`r=8`, 64 adapters) + Expert (`steady_step=60.2 ms`, `loss: 1.4297 -> 0.5938`, merged export to unmodified `SmolVLAPolicy`: `exported_pt=0.589553`, `rel=0.71%`).
- **Gate 2b — Real Pretrained `lerobot/smolvla_base` Fine-Tuning on `lerobot/svla_so101_pickplace` (200 steps, 2 cameras + 1 empty camera)**:

| Mode | Chips | Global BS | Trainable / Total Params | Loss (init → final, step 200) | Device Step | Device Throughput | Wall Throughput | DDP Scaling | 4-Chip `max_diff` | Native Export & `from_pretrained` |
| :--- | :---: | :---: | ---: | :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| Action Expert | 1 | 4 | 99.88M / 257.20M | `0.750 → 0.208` (`0.160`) | 81.1 ms | **49.3 samples/s** | 46.4 samples/s | 1.00× | — | **PASS** |
| Action Expert (`1×4` DDP) | 4 | 16 | 99.88M / 257.20M | `0.722 → 0.163` (`0.158`) | 95.6 ms | **167.4 samples/s** | 140.5 samples/s | **3.39× (84.8%)** | **0.000000** | **PASS** |
| VLM LoRA (`r=8`) + Expert (`1×4` DDP) | 4 | 16 | 100.29M / 257.61M | `0.722 → 0.163` (`0.158`) | 107.4 ms | **148.9 samples/s** | 127.3 samples/s | — | **0.000000** | **PASS** (LoRA merged) |

## 2026-12-19 — Phase 1 Complete (`phase-1-done`)

### Completed
- **Package Scaffold & Robotics Ops (`tt_lerobot/ops/`)**:
  - Created editable package `tt-lerobot` (`pyproject.toml`) and `docs/porting/TOLERANCES.md`.
  - Implemented `masked_mse_loss` (Flow-Matching + `action_is_pad` / RTC prefix mask), `masked_l1_loss` (custom `ttml.autograd.Function`), `GemmaRMSNorm` (`1 + w`), `AdaRMSNorm` + `gated_residual` (`PiGemmaRMSNorm` shared & per-token cond), `SwiGLUMLP`, `GeGLUMLP` (`GeluVariant.Tanh`), `vla_sdpa`, `apply_hf_rope` / `build_hf_rope_cos_sin`, `pad_dim_to_multiple` / `unpad_dim`, and `load_safetensors_anon_ram` (Linux 7.0 / KMD 2.9.0 safe loader).
- **Hardware Findings (Blackhole Chip 0)**:
  - Verified SmolVLA's non-32-multiple `expert_hidden_size=720` works natively in `ttml` `LinearLayer` / `SwiGLUMLP` / `RMSNorm` with zero manual padding.
  - Discovered `ttml.ops.rope` (`rotary_embedding_llama` with `fp32_dest_acc_en=True`) rejects `head_dim > 128` (`π0.5` `head_dim=256`); resolved via native HF half-split `apply_hf_rope` (`ADR-0005`), eliminating Q/K checkpoint permutation too.
- **Gate 1 Parity Suite (`tests/test_ops_parity.py`) — 10/10 PASS in 13.02 s**:
  - `masked_mse_loss` (`chunk=50, A=32`): `loss_rel=0.00193`, `grad_pcc=0.999996`, `grad_rel_l2=0.00765`
  - `masked_l1_loss`: `loss_rel=0.00103`, `grad_pcc=1.000000`, `grad_rel_l2=0.00574`
  - `GemmaRMSNorm` (`D=1024`): `out=0.999996`, `dx=0.999993`, `dw=0.999991`
  - `AdaRMSNorm` + `gated_residual` (`per_token=False/True`, `D=1024, S=50`): `out=0.999990`, `dx=0.999984`, `dcond=0.999989`, `dW=0.999989`, `db=0.999990`
  - `SwiGLUMLP` (`H=720, I=2048`): `out=0.999984`, `dx=0.999980`, `dWg=0.999982`, `dWd=0.999981`
  - `GeGLUMLP` (`H=1024, I=4096`): `out=0.999983`, `dx=0.999977`, `dWg=0.999977`, `dWd=0.999980`
  - `SmolVLA` Cross-Attn + RoPE (`S_q=50, S_k=96, GQA=15/5, D=64`): `out=0.999989`, `dx=0.999972`, `dWq=0.999972`, `dWk=0.999971`, `dWv=0.999986`, `dWo=0.999987`
  - **`π0.5` Full Joint Expert Layer** (`D=256, GQA=8/1, AdaRMS, GeGLU, knowledge_insulation`): `out=0.999938`, `dx=0.999849`, `dcond=0.999887`, `dWq=0.999794`, `dWd=0.999915`
  - 10-step `AdamW` trajectory vs PyTorch BF16: `0.5273 -> 0.0179` (`0.68%` rel diff vs PyTorch `0.0178`)

## 2026-12-19 — Phase 0 Complete (`phase-0-done`)

### Completed
- **Build (`scripts/phase0_setup.sh`)**: Built `/home/ttuser/experiments/tt-metal` (`fc953f683af`) with `--build-tt-train --enable-ccache --release` against Ubuntu 24.04 system Python `3.12.3` in **16.3 min** (exit code `0`).
- **Unified Python 3.12.3 Environment (`.venv`)**:
  - Verified `numpy 2.5.5`, `torch 2.11.0+cpu`, `lerobot 0.7.1`, `ttnn` (editable `--no-deps`), and `ttml` (`_ttml.abi3.so` via `.pth`) coexist cleanly in one process with zero dependency conflicts.
- **Gate 0b Hardware Smoke Tests (`tests/test_phase0_smoke.py`)**:
  - **1-chip (`p150_mesh_graph_descriptor.textproto`, chip 0)**:
    - NumPy 2.5.5 ↔ `ttml` BF16 round-trip verified (`max_abs_err=0.01411`).
    - 30-step `TinyMLP` (`RMSNorm` + `SiLU` + `mse_loss` + `AdamW`) converged cleanly (`loss: 1.703125 -> 0.197266`, 9.34 s incl. cold JIT).
  - **4-chip DDP (`bh_1_4_line_ring.textproto`, `FABRIC_2D_TORUS_X`, all 4 `p300c` chips)**:
    - Discovered `bh_qb_1_4_ring_ring.textproto` expects 4 Ethernet links (for 4× p150) and fails on 2× p300c (`Expected 4 eth links`); switched `scripts/tt_env.sh 4chip` to `bh_1_4_line_ring.textproto` (`channels { count: 2 }`).
    - 20-step `1×4` DDP training (`ttml.sync_gradients` + `AdamW`) converged cleanly (`mean_loss: 1.738281 -> 0.282227`, 9.84 s incl. cold CCL JIT) with **bit-identical parameters across all 4 chips** (`max_diff=0.0`).

### Next Steps (Phase 1)
1. Scaffold `tt_lerobot` package (`pyproject.toml`, `tt_lerobot/ops/`, `docs/porting/TOLERANCES.md`).
2. Implement missing robotics ops via `ttml` / `ttml.autograd.Function`: masked Flow-Matching MSE, sinusoidal timestep embedding + `action_time_mlp`, `GeGLU`, and `π0.5` `adaRMS` + gated residual.
3. Build and run `tests/test_ops_parity.py` verifying forward PCC & backward gradient L2 parity vs PyTorch for SmolVLA (`GQA 15/5, head_dim=64`, unequal `S_q != S_k` cross-attn) and `π0.5` (`GQA 8/1, head_dim=256`, joint block-causal mask, `knowledge_insulation` detached K/V) + single Expert Transformer layer.
