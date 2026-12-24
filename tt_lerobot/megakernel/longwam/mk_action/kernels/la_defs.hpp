// SPDX-License-Identifier: Apache-2.0
//
// Stage 4 (LW_ACTION_LOOP) persistent megakernel — Zero-Barrier 3-Band Disjoint Linked Multi-Hub
// + 1-Hop Transposed Stats + 128-tile Continuous Depth-4 trid Weight Ring + 72-Core (Band, Head) bfp8 SDPA:
//   - Band 0 (y=0..2): wid 0..31  | Band 1 (y=3..5): wid 32..63 | Band 2 (y=6..8): wid 64..95 | Row 9: HUB0/1/2
//   - ALL 3 Bands are 100% disjoint -> HUB0, HUB1, HUB2 run CONCURRENT linked=true mcast_round!
//   - M_T = 3 (80 action tokens) with rt_dim=3 matmuls (ZERO weight re-unpacks!) + shared 384 KB CB_ACT!
//   - Compact 1-row L1 VEC (38.9 KB) + step_mod (11.5 KB) via CST_E0 broadcast (192x less DRAM!)
#pragma once
#include <cstdint>
#include "../../lw_common.hpp"

#ifndef LW_NCOL
#define LW_NCOL 11
#endif

namespace la {

constexpr uint32_t NCOL = LW_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "LW_ACTION_LOOP runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
// Row 9 dedicated Hubs (completely disjoint from compute Bands 0..2 = rows 0..8!)
constexpr uint32_t HUB0_LIN = 9 * NCOL + (NCOL - 1);  // 109 (or 119): Band 0 + NORM + Q_rms + XN
constexpr uint32_t HUB1_LIN = HUB0_LIN - 1;           // 108: Band 1 + K_rms
constexpr uint32_t HUB2_LIN = HUB0_LIN - 2;           // 107: Band 2 (CTX kg=2)
constexpr uint32_t WID_HUB0 = 96;
constexpr uint32_t WID_HUB1 = 97;
constexpr uint32_t WID_HUB2 = 98;
constexpr uint32_t WID_IDLE = 0xFF;

constexpr uint32_t A_L       = 30;
constexpr uint32_t A_MT      = 3;    // ceil(80 / 32) = 3 row tiles (96 rows, valid 0..79)
constexpr uint32_t A_D       = 32;   // hidden 1024 in tiles
constexpr uint32_t A_H       = 24;   // 24 heads
constexpr uint32_t A_HD      = 4;    // head_dim 128 in tiles
constexpr uint32_t A_ATT     = 96;   // 24 * 4 = 3072 in tiles
constexpr uint32_t A_F       = 128;  // ffn 4096 in tiles
constexpr uint32_t KV_VID    = 20;   // 13 clean + 7 future video KV tiles
constexpr uint32_t KV_MIX    = 23;   // 20 video + 3 action KV tiles
constexpr uint32_t KV_CTX    = 5;    // 129 context tokens = 5 tiles
constexpr uint32_t MAX_STEPS = 16;

// Continuous weight ring geometry: 8 slots x 16 tiles = 128 bfp8 tiles (139,264 B)
constexpr uint32_t WP_TILES     = 16;
constexpr uint32_t WP_BYTES     = WP_TILES * lw::T8;        // 17,408 B
constexpr uint32_t W_RING_PAGES = 8;
constexpr uint32_t W_RING_TILES = W_RING_PAGES * WP_TILES;  // 128 tiles = 139,264 B
constexpr uint32_t W_TRID_DEPTH = 4;                        // depth-4 trid (trids 1..4)

// Compact 1-row (64 B = 32 bf16) VEC slots per layer (20 slots/layer on wid 0..95)
constexpr uint32_t VS_SA_QKV_B = 0;   // 0..3: Q/K/V bias (4: wid 0..23 Q, 32..55 K, 64..87 V)
constexpr uint32_t VS_SA_NW    = 4;   // 4..7: SA norm_q (0..23) / norm_k (32..55)
constexpr uint32_t VS_SA_O_B   = 8;   // 8: SA O bias (1, wid<32)
constexpr uint32_t VS_N2_W     = 9;   // 9: norm2 weight (1, wid<32)
constexpr uint32_t VS_N2_B     = 10;  // 10: norm2 bias (1, wid<32)
constexpr uint32_t VS_CA_Q_B   = 11;  // 11: CA Q bias (1, all wid<96: h=wid%24, d=wid/24)
constexpr uint32_t VS_CA_NQ    = 12;  // 12..15: CA norm_q weight (4, wid<24)
constexpr uint32_t VS_CA_O_B   = 16;  // 16: CA O bias (1, wid<32)
constexpr uint32_t VS_FF0_B    = 17;  // 17..18: FF0 bias (2, wid<64)
constexpr uint32_t VS_FF2_B    = 19;  // 19: FF2 bias (1, wid<32)
constexpr uint32_t VS_PER_L    = 20;
constexpr uint32_t VS_ENC_B    = A_L * VS_PER_L;      // slot 600
constexpr uint32_t VS_HEAD_B   = A_L * VS_PER_L + 1;  // slot 601
constexpr uint32_t VEC_SLOTS   = 608;
constexpr uint32_t VEC_BYTES   = VEC_SLOTS * 64;      // 38,912 B
constexpr uint32_t SM_SLOTS    = A_L * 6;             // 180 vectors/step on wid 0..31
constexpr uint32_t SM_BYTES    = SM_SLOTS * 64;       // 11,520 B
constexpr uint32_t VECL1_BYTES = 51200;

// ------------------------------------------------------------------ Circular Buffers (0..26 < 32!)
// Dynamic CBs (0..16) aliased onto CB_BIG (476 KB = 487,424 B):
constexpr uint32_t CB_W16    = 0;   // bf16 (BRISC->TRISC0: enc/head weights)
constexpr uint32_t CB_S16    = 1;   // bf16 (BRISC->TRISC0: zero-init row-0 staging for CST_E0!)
constexpr uint32_t CB_PART   = 2;   // fp32 UnpackToDestFp32 (BRISC->TRISC0: O_PROJ / FF2 partials)
constexpr uint32_t CB_STAT   = 3;   // fp32 Default (BRISC->TRISC0: Hub stats & CA_Q peer sq FPU reduce!)
constexpr uint32_t CB_MR     = 4;   // fp32 UnpackToDestFp32 (BRISC->TRISC0: [mu,rstd] / rstd)
constexpr uint32_t CB_K      = 5;   // bfp8 (BRISC->TRISC0: up to 92 K tiles)
constexpr uint32_t CB_V      = 6;   // bfp8 (BRISC->TRISC0: up to 92 V tiles)
constexpr uint32_t CB_Q_PEER = 7;   // bf16 (BRISC->TRISC0: 9 Q_raw peer tiles in 96-core CA_Q)
constexpr uint32_t CB_O16    = 8;   // bf16 (TRISC2->BRISC)
constexpr uint32_t CB_O8     = 9;   // bfp8 (TRISC2->BRISC: K_a / V_a direct into B_K/B_V + 80*T8!)
constexpr uint32_t CB_O32    = 10;  // fp32 (TRISC2->BRISC)
constexpr uint32_t CB_Q      = 11;  // bf16 (TRISC2->TRISC0 or BRISC->TRISC0: Q[4] or Q[12])
constexpr uint32_t CB_SC     = 12;  // bf16 (TRISC2->TRISC0: scores/P[23] & SA/CA Q/K raw)
constexpr uint32_t CB_M      = 13;  // bf16 (TRISC2->TRISC0: SDPA row max)
constexpr uint32_t CB_MF     = 14;  // fp32 UnpackToDestFp32 (TRISC2->TRISC0: max/inv_l)
constexpr uint32_t CB_PF     = 15;  // fp32 Default (TRISC2->TRISC0: P_unnorm[23] & A_NORM [x,x^2] & CA/SA sq)
constexpr uint32_t CB_BIG    = 16;  // raw 487,424 B container!
// Static permanent CBs (17..26):
constexpr uint32_t CB_W8     = 17;  // bfp8 [128] continuous depth-4 weight streaming ring (139,264 B!)
constexpr uint32_t CB_XRES   = 18;  // fp32 [3] permanent residual slice on wid 0..31 (UnpackToDestFp32)
constexpr uint32_t CB_XT     = 19;  // fp32 [3] permanent Euler x_t on wid 0 (UnpackToDestFp32)
constexpr uint32_t CB_ACT    = 20;  // bf16 [102] (A_ENC / A_HEAD, aliased onto 204 KB CB_ACT container!)
constexpr uint32_t CB_ROPE   = 21;  // bf16 [12] 1D Action RoPE (3 rows x [cos0, cos1, sin0, sin1])
constexpr uint32_t CB_MSK    = 22;  // bf16 [4]  [0]=clean(12), [1]=fut(19), [2]=act(22), [3]=ctx(4)
constexpr uint32_t CB_CONST  = 23;  // bf16 [4]  constants
constexpr uint32_t CB_CTRL   = 24;  // raw [128 B] boot control [num_steps, deltas[0..15]]
constexpr uint32_t CB_VECL1  = 25;  // raw [51,200 B] compact VEC (0..38912) + step_mod (38912..50432)
constexpr uint32_t CB_SYNC   = 26;  // raw [1024 B] sync words + wid_xy table (256 B) + ctrl (128 B)
constexpr uint32_t CB_ACT8   = 27;  // bfp8 [192] SHARED Band-local activation (XN 96t / CTX 96t / H 192t = 204 KB!)
constexpr uint32_t N_CBS     = 28;

constexpr uint32_t BIG_BYTES  = 7 * 69632;  // 487,424 B (476 KB, exact multiple of T8, T16, T32!)
constexpr uint32_t CTRL_BYTES = 128;
constexpr uint32_t STRIDE     = 16;
constexpr uint32_t WIDXY_OFF     = 32 * STRIDE;  // 512..768
constexpr uint32_t CTRL_SYNC_OFF = 768;          // 768..896
constexpr uint32_t SYNC_BYTES    = 1024;

// ------------------------------------------------------------------ Worker offsets inside CB_BIG (487,424 B)
constexpr uint32_t B_S16     = 0;       // 8 * 2048  =  16,384 (PERMANENTLY zeroed rows 1..31!)
constexpr uint32_t B_MR_Q    = 16384;   // 6 * 4096  =  24,576 (Band 0 [mu(0..2), rstd(3..5)] & Q_rstd(0..2))
constexpr uint32_t B_MR_K    = 40960;   // 3 * 4096  =  12,288 (Band 1 K_rstd(0..2))
constexpr uint32_t B_O32     = 53248;   // 6 * 4096  =  24,576
constexpr uint32_t B_O16     = 77824;   // 12 * 2048 =  24,576
constexpr uint32_t B_Q       = 102400;  // 12 * 2048 =  24,576 (4t for 1-row SA SDPA, 12t for 3-row CA SDPA)
constexpr uint32_t B_SC      = 126976;  // 23 * 2048 =  47,104 (SA Q/K raw[12], CA Q raw[0..2], SDPA SC[23])
constexpr uint32_t B_Q_PEER  = 133120;  // 9 * 2048  =  18,432 (B_SC + 3*T16: CA_Q peer raw[1..3], disjoint from B_SC[0..2]!)
constexpr uint32_t B_M       = 174080;  // 1 * 2048  =   2,048
constexpr uint32_t B_MF      = 176128;  // 1 * 4096  =   4,096
constexpr uint32_t B_PF      = 180224;  // 23 * 4096 =  94,208 (SDPA PF[23], A_NORM [x,x^2][6], SA/CA sq[3])
constexpr uint32_t B_PART    = 180224;  // 6 * 4096  =  24,576 (O_PROJ/FF2 partials; popped BEFORE packing B_PF!)
constexpr uint32_t B_CA_SQP  = 192512;  // 9 * 4096  =  36,864 (B_PF + 3*T32: CA_Q peer sq[1..3], disjoint from B_PF[0..2]!)
constexpr uint32_t B_NOISE   = 180224;  // 3 * 4096  =  12,288
constexpr uint32_t B_K       = 274432;  // 92 * 1088 = 100,096 (bfp8 K: 80 video + 12 action!)
constexpr uint32_t B_W16     = 274432;  // 32 * 2048 =  65,536 (enc/head weights)
constexpr uint32_t B_V       = 374528;  // 92 * 1088 = 100,096 (bfp8 V: 80 video + 12 action -> 474,624 <= 487,424!)

// Hub (HUB0/HUB1) offsets inside CB_BIG:
constexpr uint32_t B_H_NORM  = 0;       // 6 * 4096 = 24,576 (transposed [sum_x(0..2), sum_x2(3..5)])
constexpr uint32_t B_H_CAQ   = 24576;   // 3 * 4096 = 12,288 (transposed [sum_sq(0..2)], rows 24..31 = 0!)
constexpr uint32_t B_H_SAQ   = 36864;   // 3 * 4096 = 12,288 (transposed [sum_sq(0..2)], rows 24..31 = 0!)
constexpr uint32_t B_H_O32   = 49152;   // 6 * 4096 = 24,576 (Hub output [mu,rstd] / [rstd] -> 73,728)

// ------------------------------------------------------------------ Sync words (at CB_SYNC base, 0..31)
constexpr uint32_t S_GO       = 0;
constexpr uint32_t S_ARR      = 1;
constexpr uint32_t S_BOOT     = 2;
constexpr uint32_t S_SRC_GO   = 3;
constexpr uint32_t S_SRC_MR   = 4;
constexpr uint32_t S_SRC_BC   = 5;
constexpr uint32_t S_STAT     = 6;
constexpr uint32_t S_MR_Q     = 7;
constexpr uint32_t S_MR_K     = 8;
constexpr uint32_t S_KV_ARR   = 9;
constexpr uint32_t S_CAQ_ARR  = 10;
constexpr uint32_t S_PART     = 11;
constexpr uint32_t S_GATH     = 12;
constexpr uint32_t S_XN_RDY   = 13;
constexpr uint32_t S_XN01_RDY = 14;
constexpr uint32_t S_ACT_RDY  = 15;
constexpr uint32_t S_H_RDY    = 16;
constexpr uint32_t S_XT_RDY   = 17;

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_EPS   = 0;
constexpr uint32_t CT_INV_D = 1;
constexpr uint32_t CT_INV_A = 2;
constexpr uint32_t CT_ACC   = 3;

// ------------------------------------------------------------------ Per-core runtime args
constexpr uint32_t R_X       = 0;
constexpr uint32_t R_Y       = 1;
constexpr uint32_t R_LIN     = 2;
constexpr uint32_t R_WID     = 3;   // 0..95 worker, 96..98 HUB0..2, 0xFF spare
constexpr uint32_t R_GX0     = 4;
constexpr uint32_t R_GY0     = 5;
constexpr uint32_t R_GX1     = 6;
constexpr uint32_t R_GY1     = 7;
constexpr uint32_t R_W_OFF   = 8;
constexpr uint32_t R_W_PAGES = 9;
constexpr uint32_t R_NOCY0   = 10;  // 10..19: physical NoC Y for logical rows 0..9
constexpr uint32_t R_N       = 20;

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_CTRL    = 0;
constexpr uint32_t C_NOISE   = 1;
constexpr uint32_t C_OUT     = 2;
constexpr uint32_t C_KV_ALL  = 3;   // bfp8 [30*20*32, 3072] Video self-attn K cache
constexpr uint32_t C_VV_ALL  = 4;   // bfp8 [30*20*32, 3072] Video self-attn V cache
constexpr uint32_t C_KAC_ALL = 5;   // bfp8 [30*5*32, 3072]  Action cross-attn K cache
constexpr uint32_t C_VAC_ALL = 6;   // bfp8 [30*5*32, 3072]  Action cross-attn V cache
constexpr uint32_t C_STEPMOD = 7;   // compact 1-row [16*32, 180*32] bf16 ROW_MAJOR
constexpr uint32_t C_VEC     = 8;   // compact 1-row [96, 608*32] bf16 ROW_MAJOR
constexpr uint32_t C_WENC    = 9;
constexpr uint32_t C_WHEAD   = 10;
constexpr uint32_t C_ROPE    = 11;
constexpr uint32_t C_MSK     = 12;
constexpr uint32_t C_CONST   = 13;
constexpr uint32_t C_WIDXY   = 14;
constexpr uint32_t C_WE_ALL  = 15;  // unified 8-bank bfp8 weight arena (869 MB)
constexpr uint32_t N_COMMON  = 16;

}  // namespace la
