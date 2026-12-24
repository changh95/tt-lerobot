// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (FASTWAM_ACTION_LOOP) persistent megakernel — 3-Band Disjoint Linked Multi-Hub + 1-Hop 256B Transposed Stats
// + 128-tile Continuous Depth-4 trid Weight Ring + Distributed L1 bfp8 KV Cache:
//   - Band 0 (y=0..2): wid 0..31  | Band 1 (y=3..5): wid 32..63 | Band 2 (y=6..8): wid 64..95 | Row 9: HUB0/1/2
//   - ALL 3 Bands are 100% disjoint -> HUB0, HUB1, HUB2 run CONCURRENT linked=true mcast_round with ZERO overlap!
//   - 1-hop 256B transposed stat gather in A_NORM & CA_Q (32x less Hub inbound, 2 FPU MMs instead of 64!)
//   - 128-tile CB_W8 ring (8 pages x 16 tiles) prefetches 100% of SA_QKV weights during FF2 + NORM1!
#pragma once
#include <cstdint>
#include "../../fw_common.hpp"

#ifndef FW_NCOL
#define FW_NCOL 11
#endif

namespace fa {

constexpr uint32_t NCOL = FW_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "FASTWAM_ACTION_LOOP runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
// Row 9 dedicated Hubs (completely disjoint from compute Bands 0..2 = rows 0..8!):
constexpr uint32_t HUB0_LIN = 9 * NCOL + (NCOL - 1);  // 109 (or 119): Band 0 + NORM + Q_rms + XN
constexpr uint32_t HUB1_LIN = HUB0_LIN - 1;           // 108: Band 1 + K_rms
constexpr uint32_t HUB2_LIN = HUB0_LIN - 2;           // 107: Band 2 (CTX kg=2)
// Special worker IDs (wid in 0..95 for workers; >= 96 for hubs/spares)
constexpr uint32_t WID_HUB0 = 96;
constexpr uint32_t WID_HUB1 = 97;
constexpr uint32_t WID_HUB2 = 98;
constexpr uint32_t WID_IDLE = 0xFF;

constexpr uint32_t A_L = 30;
constexpr uint32_t A_D = 32;       // hidden 1024 in tiles
constexpr uint32_t A_H = 24;       // 24 heads
constexpr uint32_t A_HD = 4;       // head_dim 128 in tiles
constexpr uint32_t A_ATT = 96;     // 24 * 4 = 3072 in tiles
constexpr uint32_t A_F = 128;      // ffn 4096 in tiles
constexpr uint32_t MAX_STEPS = 16;

// Continuous weight ring geometry: 8 slots x 16 tiles = 128 bfp8 tiles (139,264 B, prefetches ALL of SA_QKV!)
constexpr uint32_t WP_TILES = 16;
constexpr uint32_t WP_BYTES = WP_TILES * fw::T8;     // 17,408 B
constexpr uint32_t W_RING_PAGES = 8;
constexpr uint32_t W_RING_TILES = W_RING_PAGES * WP_TILES;  // 128 tiles = 139,264 B
constexpr uint32_t W_TRID_DEPTH = 4;                        // depth-4 trid (trids 1..4)

// Compact 1-row (64 B = 32 bf16) VEC slots per layer (20 slots/layer on wid 0..95)
constexpr uint32_t VS_SA_QKV_B = 0;   // 0..3: Q/K/V bias (4: wid 0..23 Q, 32..55 K, 64..87 V)
constexpr uint32_t VS_SA_NW    = 4;   // 4..7: SA norm_q (0..23) / norm_k (32..55)
constexpr uint32_t VS_SA_O_B   = 8;   // 8: SA O bias (1, wid<32)
constexpr uint32_t VS_N3_W     = 9;   // 9: norm3 weight (1, wid<32)
constexpr uint32_t VS_N3_B     = 10;  // 10: norm3 bias (1, wid<32)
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

// ------------------------------------------------------------------ Circular Buffers (0..28 < 32!)
constexpr uint32_t CB_W16    = 0;   // bf16 (BRISC->TRISC0)
constexpr uint32_t CB_S16    = 1;   // bf16 (BRISC->TRISC0: zero-init row-0 staging for CST_E0!)
constexpr uint32_t CB_PART   = 2;   // fp32 UnpackToDestFp32 (BRISC->TRISC0: O_PROJ / FF2 partials)
constexpr uint32_t CB_STAT   = 3;   // fp32 Default (BRISC->TRISC0: Hub stats & CA_Q peer sq FPU reduce!)
constexpr uint32_t CB_MR     = 4;   // fp32 UnpackToDestFp32 (BRISC->TRISC0: [mu,rstd] / rstd)
constexpr uint32_t CB_K      = 5;   // bfp8 (BRISC->TRISC0: 20 K tiles)
constexpr uint32_t CB_V      = 6;   // bfp8 (BRISC->TRISC0: 20 V tiles)
constexpr uint32_t CB_Q_PEER = 7;   // bf16 (BRISC->TRISC0: 3 Q_raw peer tiles in 96-core CA_Q)
constexpr uint32_t CB_O16    = 8;   // bf16 (TRISC2->BRISC)
constexpr uint32_t CB_O8     = 9;   // bfp8 (TRISC2->BRISC: K_a / V_a)
constexpr uint32_t CB_O32    = 10;  // fp32 (TRISC2->BRISC)
constexpr uint32_t CB_KV_L1  = 11;  // bfp8 (TRISC2->L1: permanent 576-tile L1 KV cache packed at boot!)
constexpr uint32_t CB_Q      = 12;  // bf16 (TRISC2->TRISC0: normalized Q[4])
constexpr uint32_t CB_SC     = 13;  // bf16 (TRISC2->TRISC0: scores/P[5] & SA Q/K raw[4])
constexpr uint32_t CB_M      = 14;  // bf16 (TRISC2->TRISC0: row max / CA_Q raw[0])
constexpr uint32_t CB_MF     = 15;  // fp32 UnpackToDestFp32 (TRISC2->TRISC0: max/inv_l)
constexpr uint32_t CB_PF     = 16;  // fp32 Default (TRISC2->TRISC0: SDPA P_unnorm[5] & A_NORM [x,x^2] & CA_Q sq[0]!)
constexpr uint32_t CB_BIG    = 17;  // raw 765,952 B container!
// Static permanent CBs (18..28):
constexpr uint32_t CB_W8     = 18;  // bfp8 [128] continuous depth-4 weight streaming ring (139,264 B!)
constexpr uint32_t CB_XRES   = 19;  // fp32 [1] permanent residual slice on wid 0..31 (UnpackToDestFp32)
constexpr uint32_t CB_XT     = 20;  // fp32 [1] permanent Euler x_t on wid 0 (UnpackToDestFp32)
constexpr uint32_t CB_XN     = 21;  // bf16 [32] HUB0-multicast normalized x [32, 1024] (64 KB)
constexpr uint32_t CB_ACT    = 22;  // bf16 [64] Band-local slice: CTX[32] (64 KB) or H[64] (128 KB)!
constexpr uint32_t CB_ROPE   = 23;  // bf16 [4] 1D Action RoPE
constexpr uint32_t CB_MSK    = 24;  // bf16 [2] masks
constexpr uint32_t CB_CONST  = 25;  // bf16 [4] constants
constexpr uint32_t CB_CTRL   = 26;  // raw [128 B] boot control [num_steps, deltas[0..15]]
constexpr uint32_t CB_VECL1  = 27;  // raw [51,200 B] compact VEC (0..38912) + step_mod (38912..50432)
constexpr uint32_t CB_SYNC   = 28;  // raw [1024 B] sync words + wid_xy table (256 B)
constexpr uint32_t N_CBS     = 29;

constexpr uint32_t BIG_BYTES  = 11 * 69632;  // 765,952 B
constexpr uint32_t CTRL_BYTES = 128;
constexpr uint32_t STRIDE     = 16;
constexpr uint32_t WIDXY_OFF  = 32 * STRIDE;  // 512..768: uint8 wid_x[0..98], wid_y[0..98] (96..98 = HUB0/1/2!)
constexpr uint32_t CTRL_SYNC_OFF = 768;       // 768..896
constexpr uint32_t SYNC_BYTES = 1024;

// ------------------------------------------------------------------ Offsets inside CB_BIG (765,952 B)
constexpr uint32_t B_S16     = 0;       // 8 * 2048 = 16,384 (PERMANENTLY zeroed rows 1..31!)
constexpr uint32_t B_MR_Q    = 16384;   // 2 * 4096 =  8,192 (Band 0 [mu,rstd] + Q_rstd)
constexpr uint32_t B_MR_K    = 24576;   // 1 * 4096 =  4,096 (Band 1 K_rstd)
constexpr uint32_t B_O32     = 28672;   // 2 * 4096 =  8,192
constexpr uint32_t B_O16     = 36864;   // 4 * 2048 =  8,192 (also B_O8 = 4*1088)
constexpr uint32_t B_K       = 45056;   // 20 * 1088 = 21,760
constexpr uint32_t B_V       = 66816;   // 20 * 1088 = 21,760
constexpr uint32_t B_Q       = 88576;   // 4 * 2048 =  8,192
constexpr uint32_t B_SC      = 96768;   // 5 * 2048 = 10,240
constexpr uint32_t B_M       = 107008;  // 1 * 2048 =  2,048
constexpr uint32_t B_MF      = 109056;  // 1 * 4096 =  4,096
constexpr uint32_t B_PF      = 113152;  // 5 * 4096 = 20,480 (also A_NORM [x,x^2] 2t & CA_Q sq[0] 1t!)
constexpr uint32_t B_PART    = 113152;  // 2 * 4096 =  8,192 (O_PROJ/FF2 partials; popped BEFORE packing B_PF!)
constexpr uint32_t B_CA_SQP  = 117248;  // 3 * 4096 = 12,288 (CA_Q peer sq[1..3] in CB_STAT, disjoint from B_PF[0]!)
constexpr uint32_t B_Q_PEER  = 88576;   // 3 * 2048 =  6,144 (CA_Q peer Q_raw[1..3])
constexpr uint32_t B_W16     = 45056;   // 32 * 2048 = 65,536
constexpr uint32_t B_NOISE   = 110592;  // 1 * 4096 =  4,096
constexpr uint32_t B_KV_L1   = 139264;  // 576 * 1088 = 626,688 (139,264 + 626,688 == BIG_BYTES!)
constexpr uint32_t KV_L_TILES = 72;
constexpr uint32_t KV_L_BYTES = KV_L_TILES * fw::T8;

// Hub (HUB0/1) offsets inside CB_BIG (zero KV cache!):
//   B_H_NORM  : 2 fp32 tiles (0..8192)     -> A_NORM compact transposed [sum_x, sum_x2] (32 rows!)
//   B_H_CAQ   : 1 fp32 tile  (8192..12288) -> CA_Q compact transposed [sum_sq] (rows 0..23; 24..31 zeroed ONCE at boot!)
//   B_H_SAQ   : 24 fp32 tiles (12288..110592) -> SA_Q / SA_K 24-tile sq gather
//   B_H_O32   : 2 fp32 tiles (110592..118784) -> Hub output [mu, rstd] / [rstd]
constexpr uint32_t B_H_NORM  = 0;
constexpr uint32_t B_H_CAQ   = 8192;
constexpr uint32_t B_H_SAQ   = 12288;
constexpr uint32_t B_H_O32   = 110592;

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
constexpr uint32_t S_XN01_RDY = 14;  // Bands 0+1 CB_XN ready flag (A_NORM(2))
constexpr uint32_t S_ACT_RDY  = 15;  // per-band disjoint CTX ready flag
constexpr uint32_t S_H_RDY    = 16;  // per-band disjoint H ready flag (A_FF0)
constexpr uint32_t S_XT_RDY   = 17;

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_EPS    = 0;
constexpr uint32_t CT_INV_D  = 1;
constexpr uint32_t CT_INV_A  = 2;
constexpr uint32_t CT_ACC    = 3;

// ------------------------------------------------------------------ Per-core runtime args
constexpr uint32_t R_X       = 0;
constexpr uint32_t R_Y       = 1;
constexpr uint32_t R_LIN     = 2;
constexpr uint32_t R_WID     = 3;   // 0..95 worker, 96..98 HUB0..2, 0xFF spare!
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
constexpr uint32_t C_KV_ALL  = 3;
constexpr uint32_t C_VV_ALL  = 4;
constexpr uint32_t C_KAC_ALL = 5;
constexpr uint32_t C_VAC_ALL = 6;
constexpr uint32_t C_STEPMOD = 7;
constexpr uint32_t C_VEC     = 8;
constexpr uint32_t C_WENC    = 9;
constexpr uint32_t C_WHEAD   = 10;
constexpr uint32_t C_ROPE    = 11;
constexpr uint32_t C_MSK     = 12;
constexpr uint32_t C_CONST   = 13;
constexpr uint32_t C_WIDXY   = 14;  // 256-byte wid -> (noc_x, noc_y) lookup table!
constexpr uint32_t C_WE_ALL  = 15;
constexpr uint32_t N_COMMON  = 16;

}  // namespace fa
