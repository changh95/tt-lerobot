// SPDX-License-Identifier: Apache-2.0
//
// LingBot-VA 30-layer Wan2.2 Video-Action DiT persistent megakernel definitions.
// Instantiated via compile-time #defines into 4 specialized persistent ttnn.generic_op stages:
//   - LVA_VIDEO_LOOP   : MT=8, B_CFG=2, ACTION_MODE=0, KV_COMMIT=0
//   - LVA_ACTION_LOOP  : MT=1, B_CFG=1, ACTION_MODE=1, KV_COMMIT=0
//   - LVA_VIDEO_COMMIT : MT=8, B_CFG=2, ACTION_MODE=0, KV_COMMIT=1
//   - LVA_ACTION_COMMIT: MT=2, B_CFG=2, ACTION_MODE=1, KV_COMMIT=1
//
// Dynamic per-chunk / per-step runtime parameters (num_steps, active_kv_tiles, kv_write_slot,
// is_first_chunk, guidance_scale, step_deltas[]) are loaded at boot from fixed-address CTRL_BUF
// so ONE Metal trace per stage replays across ALL rollout chunks & runtime step schedules!
#pragma once
#include <cstdint>
#include "lva_common.hpp"

#ifndef LVA_NCOL
#define LVA_NCOL 11
#endif
#ifndef LVA_MT
#define LVA_MT 8
#endif
#ifndef LVA_B_CFG
#define LVA_B_CFG 2
#endif
#ifndef LVA_ACTION_MODE
#define LVA_ACTION_MODE 0
#endif
#ifndef LVA_KV_COMMIT
#define LVA_KV_COMMIT 0
#endif

namespace lvd {

constexpr uint32_t NCOL = LVA_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "LingBot-VA runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;
constexpr uint32_t HUB_LIN = HUB_Y * NCOL + HUB_X;
constexpr uint32_t HUB1_LIN = HUB_LIN - 1;  // core (NCOL-2, 9): Dual-NoC odd-q K-block hub on NoC-0!

// Compile-time stage geometry
constexpr uint32_t MT = LVA_MT;                // total row tiles: 8 (vid B=2), 1 (act B=1), 2 (act B=2)
constexpr uint32_t B_CFG = LVA_B_CFG;          // 2 or 1
constexpr uint32_t MT_S = MT / B_CFG;          // row tiles per CFG batch: 4 (vid) or 1 (act)
constexpr uint32_t ACTION_MODE = LVA_ACTION_MODE;
constexpr uint32_t KV_COMMIT = LVA_KV_COMMIT;
constexpr uint32_t KIN_T = ACTION_MODE ? 1 : 6; // patch dim 192 (6 tiles) or action dim 32 (1 tile)

// Wan2.2-5B DiT exact tile constants
constexpr uint32_t D_T = 96;          // 3072 / 32 (owners: cores 0..95)
constexpr uint32_t N_HEADS = 24;      // 24 attention heads
constexpr uint32_t HD_T = 4;          // 128 / 32
constexpr uint32_t F_T = 448;         // 14336 / 32
constexpr uint32_t N_LAYERS = 30;     // 30 transformer blocks
constexpr uint32_t K_BLOCK = 16;      // K-block multicast width (16 K-tiles)
constexpr uint32_t ACT_SLOTS = 3;     // 3-slot pipelined CB_ACT + 3 Hub staging slots!
constexpr uint32_t W_SLOTS = 4;       // depth-4 trid weight prefetch ring slots
constexpr uint32_t N_KB_D = 6;        // 96 / 16
constexpr uint32_t N_KB_F = 28;       // 448 / 16
constexpr uint32_t N_REDUCERS = 8;    // cores 96..103 (each sums 12 owners; 8 * 12 = 96)
constexpr uint32_t RED_BASE = 96;
constexpr uint32_t OWN_PER_RED = 12;
constexpr uint32_t LVEC_N = 15;       // bf16 bias/norm tiles per (layer, owner core)
constexpr uint32_t KV_CHUNK = 8;      // streaming KV FlashAttention chunk size (8 key tiles)
constexpr uint32_t KV8_SLOT_T = 2 * KV_CHUNK * HD_T;  // 32 K + 32 V bfp8 tiles = 64 tiles (zero kv_mask!)
constexpr uint32_t MAX_KV_TILES = 80;
constexpr uint32_t TXT_KV_TILES = 2;  // 64 exact pad-collapsed text slots
constexpr uint32_t TXT_SLOT_T = 2 * TXT_KV_TILES * HD_T + TXT_KV_TILES;  // 8 K + 8 V + 2 MSK = 18 tiles

// Attention worker counts:
//   Video (ACTION_MODE=0): 96 cores = 24 disjoint 4-core head rects (h=0..23, rl=0..3, loops cfg=0..1)
//   Action K_ATTN1:        96 cores = B_CFG * 24 heads * ACT_SPLITS (4 splits for B=1, 2 splits for B=2!)
//   Action K_ATTN2:        B_CFG * 24 cores (24 for B=1, 48 for B=2)
constexpr uint32_t ACT_SPLITS = ACTION_MODE ? (4u / B_CFG) : 1u;
constexpr uint32_t ATTN1_CORES = ACTION_MODE ? (B_CFG * N_HEADS * ACT_SPLITS) : (N_HEADS * MT_S);
constexpr uint32_t ATTN2_CORES = ACTION_MODE ? (B_CFG * N_HEADS) : (N_HEADS * MT_S);
constexpr uint32_t ATTN_CFG_LOOP = ACTION_MODE ? 1 : B_CFG;
constexpr uint32_t SPLIT_TILES = HD_T + 2;  // 4 O_acc + 1 m_acc + 1 l_acc = 6 fp32 tiles

// ------------------------------------------------------------------ CTRL_BUF layout (80 uint32 = 320 B)
constexpr uint32_t CTRL_BYTES = 320;
constexpr uint32_t CTRL_WORDS = 80;
constexpr uint32_t CTRL_NUM_STEPS = 0;        // 1..50
constexpr uint32_t CTRL_DO_PRED_KV = 1;       // 0 or 1 (extra clean t=0 KV pass after video denoising)
constexpr uint32_t CTRL_IS_FIRST = 2;         // 0 or 1 (frame_st_id == 0 conditioning)
constexpr uint32_t CTRL_ACTIVE_KV = 3;        // active self-attn KV tiles during denoising/commit
constexpr uint32_t CTRL_WRITE_SLOT = 4;       // write KV tile slot during denoising/commit
constexpr uint32_t CTRL_PRED_ACTIVE_KV = 5;   // active KV tiles during pred-KV pass
constexpr uint32_t CTRL_PRED_WRITE_SLOT = 6;  // write KV slot during pred-KV pass
constexpr uint32_t CTRL_G_POS_BITS = 7;       // f32_bits(guidance_scale) or 1.0
constexpr uint32_t CTRL_G_NEG_BITS = 8;       // f32_bits(1.0 - guidance_scale) or 0.0
constexpr uint32_t CTRL_DELTA0 = 10;          // 10..61: f32_bits(sigma_{s+1} - sigma_s) per step
constexpr uint32_t CTRL_KV_BITS0 = 62;        // 62..66: 5 uint32 = 80 x 2-bit KV tile codes (0=skip,1=all,2=act)
constexpr uint32_t CTRL_PRED_KV_BITS0 = 67;   // 67..71: 5 uint32 = 80 x 2-bit pred-KV tile codes

// ------------------------------------------------------------------ op sequence per pass
// op 0: K_IN (patch_emb / action_emb -> CB_XRES + 2-level LN stats -> Hub mcast [mu, rstd])
// layers 0..29 (13 ops/layer = 390 ops):
//   +0: K_NORM1    -> CB_XLOC (modulated norm1)
//   +1: K_QKV1     -> K-outer QKV1 + write V_cache + save Q/K in CB_QK + 2-level RMS stats -> Hub mcast [rstd_Q, rstd_K]
//   +2: K_QK_ROPE  -> apply RMSNorm + peer exchange (d <-> d^2) + 3D RoPE -> Q_BUF & K_cache
//   +3: K_ATTN1    -> online streaming KV FlashAttention -> direct scatter to owner CB_XLOC
//   +4: K_O1       -> K-outer O1 + gated residual CB_XRES += o1 * gate_msa + 2-level LN stats -> Hub mcast [mu, rstd]
//   +5: K_NORM2    -> CB_XLOC (plain norm2; affine folded into W_q2/b_q2)
//   +6: K_Q2       -> K-outer folded Q2 + save Q2 in CB_QK + 2-level RMS stats -> Hub mcast [rstd_Q2]
//   +7: K_Q2_NORM  -> apply RMSNorm(Q2) -> Q_BUF
//   +8: K_ATTN2    -> single-pass pad-collapsed text Cross-Attention -> direct scatter to owner CB_XLOC
//   +9: K_O2       -> K-outer O2 + ungated residual CB_XRES += o2 + 2-level LN stats -> Hub mcast [mu, rstd]
//  +10: K_NORM3    -> CB_XLOC (modulated norm3)
//  +11: K_FF1      -> K-outer FF1 (96->448) + Horner GELU-tanh -> local CB_FF
//  +12: K_FF2      -> 28 K-blocks FF2 (448->96) + gated residual CB_XRES += ff2 * c_gate_msa + 2-level LN stats -> Hub mcast
// op 391: K_NORM_OUT -> modulated norm_out -> CB_XLOC (skipped if KV_COMMIT or pred-KV pass)
// op 392: K_OUT      -> K-outer proj_out + CFG + FlowMatch Euler step -> XT / OUT (skipped if KV_COMMIT or pred-KV pass)
constexpr uint32_t OPS_PER_LAYER = 13;
constexpr uint32_t OP_L0 = 1;
constexpr uint32_t OP_NORM_OUT = OP_L0 + N_LAYERS * OPS_PER_LAYER;  // 391
constexpr uint32_t OP_OUT = OP_NORM_OUT + 1;                        // 392
constexpr uint32_t N_OPS_FULL = OP_OUT + 1;                         // 393
constexpr uint32_t N_OPS_KVONLY = OP_NORM_OUT;                      // 391

constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_IN = 1;
constexpr uint32_t K_NORM = 2;       // sub_mode: 0=norm1, 1=norm2(plain), 2=norm3, 3=norm_out
constexpr uint32_t K_QKV1 = 3;
constexpr uint32_t K_QK_ROPE = 4;
constexpr uint32_t K_ATTN1 = 5;
constexpr uint32_t K_O1 = 6;
constexpr uint32_t K_Q2 = 7;
constexpr uint32_t K_Q2_NORM = 8;
constexpr uint32_t K_ATTN2 = 9;
constexpr uint32_t K_O2 = 10;
constexpr uint32_t K_FF1 = 11;
constexpr uint32_t K_FF2 = 12;
constexpr uint32_t K_OUT = 13;
constexpr uint32_t K_REDUCE_L1 = 14;  // cores 96..103: sum 12 owner stat tiles -> Hub
constexpr uint32_t K_HUB_STAT = 15;   // Hub 109: sum 8 reducer tiles -> [mu, rstd] / [rstd_Q, rstd_K] / [rstd_Q2]

// Norm sub-modes
constexpr uint32_t NORM_1 = 0;
constexpr uint32_t NORM_2_PLAIN = 1;
constexpr uint32_t NORM_3 = 2;
constexpr uint32_t NORM_OUT = 3;

// Hub stat modes (passed in OD_ARG0 for K_HUB_STAT)
constexpr uint32_t STAT_LN = 0;       // outputs [mu(MT), rstd(MT)] -> 2*MT tiles
constexpr uint32_t STAT_RMS2 = 1;     // outputs [rstd_Q(MT), rstd_K(MT)] -> 2*MT tiles
constexpr uint32_t STAT_RMS1 = 2;     // outputs [rstd_Q2(MT)] -> MT tiles

// ------------------------------------------------------------------ circular buffers (0..30)
// Strictly single-producer AND single-consumer!
// NCRISC -> TRISC UNPACK:
constexpr uint32_t CB_W8 = 0;       // bfp8 weights (2 * K_BLOCK = 32 tiles double-buffered!)
constexpr uint32_t CB_W16 = 1;      // bf16 weights (W_IN, W_OUT)
constexpr uint32_t CB_S16 = 2;      // bf16 side (biases, norm weights, MOD tile, RoPE cos/sin, ACT_MASK)
constexpr uint32_t CB_S32 = 3;      // fp32 UnpackToDestFp32 (x_cur in K_OUT)
constexpr uint32_t CB_X32 = 4;      // fp32 FPU operand (x_cur in K_IN)
constexpr uint32_t CB_STAT = 5;     // fp32 FPU operand (Reducer 12*MT or Hub 8*MT stat tiles)
constexpr uint32_t CB_Q = 6;        // bf16 attn Q (4 tiles)
constexpr uint32_t CB_KV = 7;       // bf16 attn K|V|MSK (2*72 tiles for ATTN1, 18 tiles for ATTN2)
constexpr uint32_t CB_PEER = 8;     // bf16 peer-exchanged Q_norm, K_norm in K_QK_ROPE
// TRISC PACK -> TRISC UNPACK:
constexpr uint32_t CB_PART = 9;     // fp32 UnpackToDestFp32 K-outer accumulator ping-pong
constexpr uint32_t CB_TMP = 10;     // fp32 UnpackToDestFp32 temp matmul output [0..MT-1]
constexpr uint32_t CB_SS = 11;      // bf16 attn scores / P (8 tiles), ALSO local Q_norm/K_norm in K_QK_ROPE (2*MT)
constexpr uint32_t CB_M = 12;       // bf16 attn chunk row max (1 tile)
constexpr uint32_t CB_OACC = 13;    // fp32 UnpackToDestFp32 online FlashAttn O_acc (2*4 tiles)
constexpr uint32_t CB_OCUR = 14;    // fp32 UnpackToDestFp32 online FlashAttn O_cur (4 tiles)
constexpr uint32_t CB_MACC = 15;    // fp32 UnpackToDestFp32 online FlashAttn m_acc (2 tiles)
constexpr uint32_t CB_LACC = 16;    // fp32 UnpackToDestFp32 online FlashAttn l_acc (2 tiles)
constexpr uint32_t CB_MCUR = 17;    // fp32 UnpackToDestFp32 online FlashAttn m_cur/l_cur/alpha/beta (4 tiles)
// Static CBs:
constexpr uint32_t CB_CONST = 18;   // bf16 [CST_N=25] NCRISC -> UNPACK
constexpr uint32_t CB_SYNC = 19;    // raw sync words (1024 B)
constexpr uint32_t CB_OPD = 20;     // raw op descriptors NCRISC -> UNPACK (2 * 256 B)
constexpr uint32_t CB_ARENA = 21;   // raw contiguous L1 arena (432 KB for MT=8, 256 KB for MT<=2)
constexpr uint32_t CB_ACT = 22;     // bf16 [2 * K_BLOCK * MT] double-buffered K-block multicast landing
constexpr uint32_t CB_XRES = 23;    // fp32 [2 * MT] UnpackToDestFp32 permanent L1 residual (PACK -> UNPACK)
constexpr uint32_t CB_XLOC = 24;    // bf16 [MT] local column n of x_norm / attn_out (PACK -> BRISC)
constexpr uint32_t CB_FF = 25;      // bf16 [5 * MT] local FFN.1 columns (PACK -> BRISC); aliased by CB_QK!
constexpr uint32_t CB_QK = 26;      // fp32 [2 * MT] UnpackToDestFp32 (aliased to CB_FF! Holds Q,K or Q2!)
constexpr uint32_t CB_STAT_MC = 27; // fp32 [2 * MT] UnpackToDestFp32 Hub-multicast [mu, rstd] / [rstd_Q, rstd_K]
// TRISC PACK -> BRISC:
constexpr uint32_t CB_O16 = 28;     // bf16 out
constexpr uint32_t CB_O32 = 29;     // fp32 out
// TRISC PACK -> TRISC UNPACK (non-UnpackToDestFp32 fp32 FPU operand for LN/RMS stat reductions!):
constexpr uint32_t CB_SUM = 30;
constexpr uint32_t CB_O8 = 31;      // bfp8 out (K_cache, V_cache writes!)
constexpr uint32_t CB_KV8 = CB_W8;  // alias CB_W8 (bfp8, T8) for K_ATTN1 streaming KV!
constexpr uint32_t N_CBS = 32;

constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_LAYER = 1;
constexpr uint32_t OD_STEP = 2;
constexpr uint32_t OD_ARG0 = 3;
constexpr uint32_t OD_ARG1 = 4;
constexpr uint32_t OD_ARG2 = 5;
constexpr uint32_t OD_ARG3 = 6;
constexpr uint32_t OD_A = 7;
constexpr uint32_t OA_W = 0;
constexpr uint32_t OA_S16 = 1;
constexpr uint32_t OA_S32 = 2;
constexpr uint32_t OA_X32 = 3;
constexpr uint32_t OA_STAT = 4;
constexpr uint32_t OA_Q = 5;
constexpr uint32_t OA_KV = 6;
constexpr uint32_t OA_PEER = 7;
constexpr uint32_t OA_PART = 8;
constexpr uint32_t OA_TMP = 9;
constexpr uint32_t OA_SS = 10;
constexpr uint32_t OA_M = 11;
constexpr uint32_t OA_OACC = 12;
constexpr uint32_t OA_OCUR = 13;
constexpr uint32_t OA_MACC = 14;
constexpr uint32_t OA_LACC = 15;
constexpr uint32_t OA_MCUR = 16;
constexpr uint32_t OA_O16 = 17;
constexpr uint32_t OA_O32 = 18;
constexpr uint32_t OA_O8 = 19;
constexpr uint32_t OA_N = 20;
constexpr uint32_t OD_KVB = OD_A + OA_N;  // 5 words (27..31): 2-bit KV tile codes for K_ATTN1
constexpr uint32_t OD_N = OD_KVB + 5;     // 32 (128 B <= 256 B OPD_BYTES)

// ------------------------------------------------------------------ sync words (16B stride for words 0..23)
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_GO = 0;
constexpr uint32_t S_ARR = 1;
constexpr uint32_t S_NCDONE = 2;
constexpr uint32_t S_OPK = 3;
constexpr uint32_t S_STAT = 4;       // reducer: 12 owner arrivals; hub: 8 reducer arrivals
constexpr uint32_t S_PEER = 5;       // K_QK_ROPE: 1 peer arrival
constexpr uint32_t S_KB_PROD0 = 6;   // hub: even K-block (slot 0) 16 producer arrivals
constexpr uint32_t S_KB_PROD1 = 7;   // hub: odd K-block (slot 1) 16 producer arrivals
constexpr uint32_t S_KB_READY0 = 8;  // hub0 (NoC-1) -> all: even K-block (slot 0) ready seq
constexpr uint32_t S_KB_DONE0 = 9;   // hub0: even K-block (slot 0) consumer-done arrivals
constexpr uint32_t S_H0_FREE = 10;   // hub0 -> producers: hub0 staging slot free seq
constexpr uint32_t S_SRC_GO = 11;
constexpr uint32_t S_SRC_KBR = 12;
constexpr uint32_t S_SRC_KBF = 13;
constexpr uint32_t S_CTRL_RDY = 14;  // NCRISC -> BRISC: CTRL loaded
constexpr uint32_t S_KB_DONE1 = 15;  // slot 1 consumer-done arrivals (sent to next owner Hub)
constexpr uint32_t S_KV_FREE = 16;   // 4-row video KV all-gather slot 0 free
constexpr uint32_t S_KV_GO = 17;     // 4-row video KV all-gather slot 1 free
constexpr uint32_t S_KV_RDY0 = 18;   // 18..19: 4-row video KV all-gather slot 0/1 ready
constexpr uint32_t S_KB_PROD2 = 20;  // hub: staging slot 2 (m % 3 == 2) 16 producer arrivals
constexpr uint32_t S_KB_DONE2 = 21;  // slot 2 consumer-done arrivals (sent to next owner Hub)
constexpr uint32_t S_SRC_KV = 22;    // local scratch
constexpr uint32_t S_SPLIT_RDY = 23; // action Split-K: leader counts non-leader split arrivals
constexpr uint32_t S_KB_READY1 = 24; // hub1 (NoC-0) -> all: odd K-block (slot 1) ready seq
constexpr uint32_t S_H1_FREE = 25;   // hub1 -> producers: hub1 staging slot free seq
constexpr uint32_t S_N_WORDS = 26;
constexpr uint32_t S_SHARE_OFF = S_N_WORDS * STRIDE;               // 416 B: Op + Lay (<= 128 B)
constexpr uint32_t S_CTRL_OFF = (S_SHARE_OFF + 128u + 63u) & ~63u; // 576 B (64B-aligned for BH DRAM!): 320 B -> 896 B!
constexpr uint32_t SYNC_ALLOC = 1024;
static_assert((S_CTRL_OFF % 64u) == 0u && (S_CTRL_OFF + CTRL_BYTES) <= SYNC_ALLOC, "S_CTRL_OFF must be 64B-aligned!");

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_EPS = 0;       // f32_bits(1e-6)
constexpr uint32_t CT_INV_D = 1;     // f32_bits(1.0 / 3072.0)
constexpr uint32_t CT_ARENA = 2;
constexpr uint32_t CT_ACC = 3;

// ------------------------------------------------------------------ per-core runtime args
constexpr uint32_t R_X = 0;
constexpr uint32_t R_Y = 1;
constexpr uint32_t R_LIN = 2;
constexpr uint32_t R_HUBX = 3;
constexpr uint32_t R_HUBY = 4;
constexpr uint32_t R_GX0 = 5;
constexpr uint32_t R_GY0 = 6;
constexpr uint32_t R_GX1 = 7;
constexpr uint32_t R_GY1 = 8;
constexpr uint32_t R_NOCY0 = 9;  // 9..18
constexpr uint32_t R_N = 19;

// ------------------------------------------------------------------ common runtime args
constexpr uint32_t C_CTRL = 0;       // uint32 ROW_MAJOR [64] dynamic control block
constexpr uint32_t C_NOISE = 1;      // fp32 [MT_S*32, K_IN*32] initial input (noise / commit input)
constexpr uint32_t C_XT = 2;         // fp32 [MT_S*32, K_IN*32] running denoising state
constexpr uint32_t C_OUT = 3;        // fp32 [MT_S*32, K_IN*32] final denoised output
constexpr uint32_t C_Q_BUF = 4;      // bf16 [B_CFG * N_HEADS * MT_S * 32, 128] head-first Q scratch
constexpr uint32_t C_K_CACHE = 5;    // bf16 [30 * 2 * 24 * MAX_KV_TILES * 32, 128] head-first K cache
constexpr uint32_t C_V_CACHE = 6;    // bf16 [30 * 2 * 24 * MAX_KV_TILES * 32, 128] head-first V cache
constexpr uint32_t C_KV_MASK = 7;    // bf16 [32, MAX_KV_TILES * 32] self-attn key mask
constexpr uint32_t C_K_TXT = 8;      // bf16 [30 * 2 * 24 * TXT_KV_TILES * 32, 128] precomputed text K
constexpr uint32_t C_V_TXT = 9;      // bf16 [30 * 2 * 24 * TXT_KV_TILES * 32, 128] precomputed text V
constexpr uint32_t C_TXT_MASK = 10;  // bf16 [2 * 32, TXT_KV_TILES * 32] pos & neg exact pad-collapse mask
constexpr uint32_t C_COS = 11;       // bf16 [MT_S * 32, 128] 3D RoPE cos ([even|odd])
constexpr uint32_t C_SIN = 12;       // bf16 [MT_S * 32, 128] 3D RoPE sin_signed ([-sin | +sin])
constexpr uint32_t C_MOD_TAB = 13;   // bf16 [MAX_S * 31 * 96 * 32, 32] compact 1-tile modulation table
constexpr uint32_t C_ACT_MASK = 14;  // bf16 [32, 32] action output mask (used when ACTION_MODE==1)
constexpr uint32_t C_LVEC = 15;      // bf16 [30 * 96 * 15 * 32, 32] per-layer bias & norm vectors
constexpr uint32_t C_WIN = 16;       // bf16 8-bank arena (96 items x K_IN tiles)
constexpr uint32_t C_BIN = 17;       // bf16 [96 * 32, 32] input embedding bias
constexpr uint32_t C_WOUT = 18;      // bf16 8-bank arena (K_IN * 6 items x 16 tiles)
constexpr uint32_t C_BOUT = 19;      // bf16 [K_IN * 32, 32] output projection bias
constexpr uint32_t C_CONST = 20;     // bf16 [CST_N * 32, 32] static constant tiles
constexpr uint32_t C_WL0 = 21;       // 21..50: 30 Wan DiT layer bfp8 8-bank arenas
constexpr uint32_t C_NOCX0 = 51;     // 51..51+NCOL-1
constexpr uint32_t C_N = 51 + NCOL;

// Direct 8-bank bfp8 region offsets inside each WL[l] arena (every item = K_BLOCK=16 bfp8 tiles)
constexpr uint32_t KB_ITEM_BYTES = K_BLOCK * lva::T8;  // 17,408 B
constexpr uint32_t bank_reg_bytes(uint32_t n_items) {
    return lva::ceil_div(n_items, lva::N_BANKS) * KB_ITEM_BYTES;
}
constexpr uint32_t OFF_QKV1 = 0;
constexpr uint32_t OFF_O1 = OFF_QKV1 + bank_reg_bytes(N_KB_D * 3 * D_T);  // 1728 items
constexpr uint32_t OFF_Q2 = OFF_O1 + bank_reg_bytes(N_KB_D * D_T);        // 576 items
constexpr uint32_t OFF_O2 = OFF_Q2 + bank_reg_bytes(N_KB_D * D_T);        // 576 items
constexpr uint32_t OFF_FF1 = OFF_O2 + bank_reg_bytes(N_KB_D * D_T);       // 576 items
constexpr uint32_t OFF_FF2 = OFF_FF1 + bank_reg_bytes(N_KB_D * F_T);      // 2688 items

FORCE_INLINE uint32_t kv_page(uint32_t l, uint32_t cfg, uint32_t h, uint32_t kt, uint32_t d) {
    return ((((l * 2 + cfg) * N_HEADS + h) * MAX_KV_TILES + kt) * HD_T) + d;
}
FORCE_INLINE uint32_t txt_kv_page(uint32_t l, uint32_t cfg, uint32_t h, uint32_t kt, uint32_t d) {
    return ((((l * 2 + cfg) * N_HEADS + h) * TXT_KV_TILES + kt) * HD_T) + d;
}
FORCE_INLINE uint32_t qbuf_page(uint32_t cfg, uint32_t h, uint32_t r_local, uint32_t d) {
    return (((cfg * N_HEADS + h) * MT_S + r_local) * HD_T) + d;
}
FORCE_INLINE uint32_t mod_page(uint32_t step, uint32_t layer_idx, uint32_t n) {
    return ((step * (N_LAYERS + 1) + layer_idx) * D_T) + n;
}
FORCE_INLINE uint32_t lvec_page(uint32_t l, uint32_t n, uint32_t idx) {
    return ((l * D_T + n) * LVEC_N) + idx;
}
FORCE_INLINE uint32_t ff1_ncols(uint32_t n) { return (n < (F_T - 4 * D_T)) ? 5u : 4u; }

FORCE_INLINE uint32_t kv_code(const uint32_t* kv_bits, uint32_t kt) {
    return (kv_bits[kt >> 4] >> ((kt & 15u) << 1)) & 3u;
}

// 24 disjoint 4-core rectangles on 11x10 / 12x10 grid for Video 4-row KV multicast!
//   Heads  0..10: vertical 1x4 columns x=h,      y=0..3 (rl=y)
//   Heads 11..21: vertical 1x4 columns x=h-11,   y=4..7 (rl=y-4)
//   Head  22    : horizontal 4x1 strip x=0..3,   y=8    (rl=x)
//   Head  23    : horizontal 4x1 strip x=4..7,   y=8    (rl=x-4)
struct AttnHead {
    bool active;
    uint32_t h, rl;
    uint32_t x0, y0, x1, y1;  // logical rect bounds (leader is (x0, y0)!)
};

FORCE_INLINE AttnHead make_attn_head(uint32_t x, uint32_t y) {
    AttnHead a{};
    if (x < 11 && y < 4) {
        a = {true, x, y, x, 0, x, 3};
    } else if (x < 11 && y < 8) {
        a = {true, 11u + x, y - 4u, x, 4, x, 7};
    } else if (y == 8 && x < 4) {
        a = {true, 22u, x, 0, 8, 3, 8};
    } else if (y == 8 && x < 8) {
        a = {true, 23u, x - 4u, 4, 8, 7, 8};
    }
    return a;
}

struct Op {
    uint32_t kind, layer, sub_mode;
};

struct Lay {
    uint32_t w, s16, s32, x32, stat, q, kv, peer;
    uint32_t part, tmp, ss, m, oacc, ocur, macc, lacc, mcur, o16, o32, o8;
    uint32_t end;
};

constexpr uint32_t RED_STAT_OFF = 0;
constexpr uint32_t RED_O32_OFF = OWN_PER_RED * lva::T32;        // 48 KB (1 compact tile per owner!)
constexpr uint32_t HUB_STAT_OFF = 0;
constexpr uint32_t HUB_SUM_OFF = N_REDUCERS * lva::T32;         // 32 KB (1 transposed P^T tile on Hub!)
constexpr uint32_t HUB_O32_OFF = (N_REDUCERS + 1u) * lva::T32;  // 36 KB (output [mu, rstd] tiles on Hub!)

#if !defined(COMPILE_FOR_TRISC)
LVA_OS Op describe(uint32_t op) {
    Op o{};
    if (op == 0) {
        o.kind = K_IN;
    } else if (op < OP_NORM_OUT) {
        o.layer = (op - OP_L0) / OPS_PER_LAYER;
        const uint32_t sub = (op - OP_L0) % OPS_PER_LAYER;
        switch (sub) {
            case 0: o.kind = K_NORM; o.sub_mode = NORM_1; break;
            case 1: o.kind = K_QKV1; break;
            case 2: o.kind = K_QK_ROPE; break;
            case 3: o.kind = K_ATTN1; break;
            case 4: o.kind = K_O1; break;
            case 5: o.kind = K_NORM; o.sub_mode = NORM_2_PLAIN; break;
            case 6: o.kind = K_Q2; break;
            case 7: o.kind = K_Q2_NORM; break;
            case 8: o.kind = K_ATTN2; break;
            case 9: o.kind = K_O2; break;
            case 10: o.kind = K_NORM; o.sub_mode = NORM_3; break;
            case 11: o.kind = K_FF1; break;
            case 12: o.kind = K_FF2; break;
            default: o.kind = K_NOP; break;
        }
    } else if (op == OP_NORM_OUT) {
        o.kind = K_NORM;
        o.layer = N_LAYERS;
        o.sub_mode = NORM_OUT;
    } else {
        o.kind = K_OUT;
        o.layer = N_LAYERS;
    }
    return o;
}

// Note: on stat-reducing ops (K_IN, K_QKV1, K_O1, K_Q2, K_O2, K_FF2), reducers (96..103) and Hub (109)
// are DISJOINT from owners (0..95) and use RED_*/HUB_* offsets defined above.

LVA_OS Lay layout(const Op& o) {
    Lay y{};
    uint32_t a = 0;
    auto take = [&](uint32_t bytes) {
        const uint32_t r = a;
        a += (bytes + 63u) & ~63u;
        return r;
    };
    switch (o.kind) {
        case K_IN: {
            constexpr uint32_t x32_t = (MT_S * KIN_T > 2 * MT_S) ? (MT_S * KIN_T) : (2 * MT_S);
            y.x32 = take(x32_t * lva::T32);
            y.w = take(KIN_T * lva::T16);
            y.s16 = take(1 * lva::T16);
            y.o32 = take(MT * lva::T32);
            break;
        }
        case K_NORM:
            y.s16 = take(1 * lva::T16);  // 1 packed MOD tile (unused for NORM_2_PLAIN)
            break;
        case K_QKV1:
            y.w = take(W_SLOTS * K_BLOCK * lva::T8);
            y.s16 = take(3 * lva::T16);
            y.part = take((MT <= 2 ? 2 * MT : 2 * 3 * MT) * lva::T32);  // double-buffered CB_PART (MT=8) & CB_SUM
            y.o8 = take(MT * lva::T8);             // bfp8 V -> DRAM V_cache!
            y.o32 = take(MT * lva::T32);           // packed [sum(Q^2), sum(K^2)] -> reducer
            break;
        case K_QK_ROPE:
            y.s16 = take((2 + 2 * MT_S) * lva::T16);  // w_q, w_k, cos[MT_S], sin[MT_S]
            y.ss = take(2 * MT * lva::T16);           // local Q_norm, K_norm (bf16!)
            y.peer = take(2 * MT * lva::T16);         // peer Q_norm, K_norm (bf16!)
            y.o16 = take(2 * MT * lva::T16);          // Phase 1 peer send (2*MT) & Phase 2 rotated Q (MT)
            y.o8 = take(MT * lva::T8);                // Phase 2 rotated K (MT bfp8 -> DRAM K_cache!)
            break;
        case K_ATTN1:
            y.q = take(HD_T * lva::T16);
            y.kv = take(2 * KV8_SLOT_T * lva::T8);    // 2 * 64 * 1088 = 136 KB bfp8!
            y.ss = take(KV_CHUNK * lva::T16);         // 16 KB
            y.m = take(1 * lva::T16);                 // 2 KB
            y.oacc = take(2 * HD_T * lva::T32);       // 32 KB (O_cur fused directly into O_acc!)
            y.macc = take(2 * lva::T32);              // 8 KB
            y.lacc = take(2 * lva::T32);              // 8 KB
            y.mcur = take(4 * lva::T32);              // 16 KB ([m_cur] / [alpha, beta])
            y.o8 = take(HD_T * lva::T8);              // 4.25 KB bfp8 attn out -> owner CB_XLOC!
            if constexpr (ACTION_MODE != 0 && ACT_SPLITS > 1) {
                y.o32 = take(SPLIT_TILES * lva::T32);                    // 24 KB non-leader split out
                y.s32 = take((ACT_SPLITS - 1) * SPLIT_TILES * lva::T32); // 72 KB (B=1) / 24 KB (B=2) leader merge in
            }
            break;
        case K_O1:
        case K_O2:
        case K_FF2:
            y.w = take(W_SLOTS * K_BLOCK * lva::T8);
            y.s16 = take(2 * lva::T16);               // bias + optional MOD tile
            y.tmp = take(MT * lva::T32);              // temp matmul output [0..MT-1]
            y.part = take(2 * MT * lva::T32);         // CB_SUM [x_new(MT), x_new^2(MT)] fused directly in Step 2!
            y.o32 = take(MT * lva::T32);              // packed [sum(x), sum(x^2)] -> reducer
            break;
        case K_Q2:
            y.w = take(W_SLOTS * K_BLOCK * lva::T8);
            y.s16 = take(1 * lva::T16);               // b_q2_folded
            y.o32 = take(MT * lva::T32);              // packed [sum(Q2^2)] -> reducer
            break;
        case K_Q2_NORM:
            y.s16 = take(1 * lva::T16);               // w_norm_q2_scaled
            y.o16 = take(MT * lva::T16);
            break;
        case K_ATTN2:
            y.q = take(HD_T * lva::T16);
            y.kv = take(TXT_SLOT_T * lva::T16);       // 18 * 2 KB = 36 KB
            y.ss = take(TXT_KV_TILES * lva::T16);     // 4 KB
            y.m = take(1 * lva::T16);                 // 2 KB
            y.ocur = take(HD_T * lva::T32);           // 16 KB
            y.mcur = take(2 * lva::T32);              // 8 KB (l_cur)
            y.o8 = take(HD_T * lva::T8);              // 4.25 KB bfp8 attn out -> owner CB_XLOC!
            break;
        case K_FF1:
            y.w = take(W_SLOTS * K_BLOCK * lva::T8);
            y.s16 = take(5 * lva::T16);               // up to 5 bias tiles
            y.part = take((MT == 1 ? 1u : 2 * 5 * MT) * lva::T32);  // double-buffered 5 cols x MT fp32 (unused for MT=1)
            break;
        case K_OUT:
            y.w = take(2 * K_BLOCK * lva::T16);
            y.s16 = take(2 * lva::T16);               // bias + ACT_MASK
            y.s32 = take(MT_S * lva::T32);            // x_cur
            y.tmp = take(MT * lva::T32);              // v_pred
            y.o32 = take(MT_S * lva::T32);            // x_next
            break;
        default: break;
    }
    y.end = a;
    return y;
}
#endif

}  // namespace lvd
