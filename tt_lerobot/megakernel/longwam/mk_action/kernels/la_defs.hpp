// SPDX-License-Identifier: Apache-2.0
//
// Stage 4 (LW_ACTION_LOOP) persistent megakernel on 11x10 = 110 Blackhole cores:
//   30-layer Long-WAM ActionExpert (80 action tokens -> M_T = 3 tiles) x runtime num_steps (1..16) Euler loop!
//   - Permanent L1-resident residual CB_XRES (3 fp32 tiles) on cores 0..31 (ZERO DRAM activation traffic!)
//   - Unified 1088 KB L1 arena holding Hub-multicast XN/CTX/H + per-op scratch (zero overlap!)
//   - Direct 8-bank bfp8 weight reads (869 MB) + 23-tile mixed self-attn (13 clean + 7 future + 3 action)
//   - Runtime num_steps & non-uniform flow_shift deltas read from fixed-address CTRL_BUF -> ONE Metal trace!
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
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;
constexpr uint32_t HUB_LIN = HUB_Y * NCOL + HUB_X;   // 109 (or 119 on 12x10)
constexpr uint32_t HUB2_LIN = HUB_LIN - 1;           // 108 (parallel K-RMSNorm hub during A_SA_ALL)

constexpr uint32_t A_L = 30;
constexpr uint32_t A_MT = 3;        // ceil(80 / 32) = 3 row tiles (96 rows, valid 0..79)
constexpr uint32_t A_D = 32;        // hidden 1024 in tiles
constexpr uint32_t A_H = 24;        // 24 heads
constexpr uint32_t A_HD = 4;        // head_dim 128 in tiles
constexpr uint32_t A_ATT = 96;      // 24 * 4 = 3072 in tiles
constexpr uint32_t A_F = 128;       // ffn 4096 in tiles
constexpr uint32_t KV_VID = 20;     // 13 clean + 7 future video KV tiles
constexpr uint32_t KV_MIX = 23;     // 20 video + 3 action KV tiles
constexpr uint32_t KV_CTX = 5;      // 129 context tokens = 5 tiles
constexpr uint32_t MAX_STEPS = 16;

// ------------------------------------------------------------------ Op kinds
constexpr uint32_t OP_DONE = 0;
constexpr uint32_t OP_NOP = 0xFF;
constexpr uint32_t A_ENC = 1;
constexpr uint32_t A_NORM = 2;
constexpr uint32_t A_SA_ALL = 3;
constexpr uint32_t A_O_PROJ = 4;
constexpr uint32_t A_CA_ALL = 5;
constexpr uint32_t A_FF0 = 6;
constexpr uint32_t A_FF2 = 7;
constexpr uint32_t A_HEAD = 8;

constexpr uint32_t SA_ROLE_Q = 0;
constexpr uint32_t SA_ROLE_K = 1;
constexpr uint32_t SA_ROLE_V = 2;
constexpr uint32_t SA_ROLE_HQ = 3;
constexpr uint32_t SA_ROLE_HK = 4;

// Per-layer bfp8 8-bank weight arena region byte offsets (uniform across all 30 layers!)
constexpr uint32_t OFF_SA_QKV = 0;
constexpr uint32_t OFF_SA_O   = OFF_SA_QKV + 9 * 128 * lw::T8;
constexpr uint32_t OFF_CA_Q   = OFF_SA_O   + 12 * 32 * lw::T8;
constexpr uint32_t OFF_CA_O   = OFF_CA_Q   + 3 * 128 * lw::T8;
constexpr uint32_t OFF_FF0    = OFF_CA_O   + 12 * 32 * lw::T8;
constexpr uint32_t OFF_FF2    = OFF_FF0    + 8 * 64 * lw::T8;

// Per-layer VEC tile offsets (stride = 960 tiles/layer)
constexpr uint32_t VL_SA_QKV_B = 0;
constexpr uint32_t VL_SA_NQ    = 288;
constexpr uint32_t VL_SA_NK    = 384;
constexpr uint32_t VL_SA_O_B   = 480;
constexpr uint32_t VL_N2_W     = 512;
constexpr uint32_t VL_N2_B     = 544;
constexpr uint32_t VL_CA_Q_B   = 576;
constexpr uint32_t VL_CA_NQ    = 672;
constexpr uint32_t VL_CA_O_B   = 768;
constexpr uint32_t VL_FF0_B    = 800;
constexpr uint32_t VL_FF2_B    = 928;
constexpr uint32_t VL_STRIDE   = 960;

// ------------------------------------------------------------------ Circular Buffers (0..24)
// Dynamic CBs (0..17) aliased onto ONE unified 1088 KB CB_ARENA (1,114,112 B = 16 * 69,632 B):
constexpr uint32_t CB_ACT = 0;      // bf16 Hub-multicast activation region at arena offset 0 (XN / CTX / H)
constexpr uint32_t CB_W8 = 1;       // bfp8 weights
constexpr uint32_t CB_W16 = 2;      // bf16 weights (enc / head)
constexpr uint32_t CB_S16 = 3;      // bf16 side (bias / gate / norm_w / mod)
constexpr uint32_t CB_PART = 4;     // fp32 split-K partials (UnpackToDestFp32)
constexpr uint32_t CB_O16 = 5;      // bf16 output
constexpr uint32_t CB_O32 = 6;      // fp32 output
constexpr uint32_t CB_STAT = 7;     // fp32 Hub stats gather (FPU operand)
constexpr uint32_t CB_TOT = 8;      // fp32 Hub reduced stats (FPU operand)
constexpr uint32_t CB_MR = 9;       // fp32 [mu, rstd] / [rstd] broadcast (UnpackToDestFp32)
constexpr uint32_t CB_Q = 10;       // bf16 Q (12 tiles = 3 rows x 4 hd)
constexpr uint32_t CB_K = 11;       // bf16 K (up to 92 tiles = 23 rows x 4 hd)
constexpr uint32_t CB_V = 12;       // bf16 V (up to 92 tiles = 23 rows x 4 hd)
constexpr uint32_t CB_SC = 13;      // bf16 attn scores / P (up to 23 tiles)
constexpr uint32_t CB_M = 14;       // bf16 attn row max (1 tile)
constexpr uint32_t CB_MF = 15;      // fp32 attn row max / inv_l (UnpackToDestFp32)
constexpr uint32_t CB_PF = 16;      // fp32 attn P_unnorm (FPU operand, up to 23 tiles)
constexpr uint32_t CB_ARENA = 17;   // raw 1,114,112 B contiguous L1 arena!
// Static permanent L1-resident CBs (18..24):
constexpr uint32_t CB_XRES = 18;    // fp32 [3] permanent residual slice on cores 0..31 (UnpackToDestFp32)
constexpr uint32_t CB_XT = 19;      // fp32 [3] permanent Euler x_t on core 0 (UnpackToDestFp32)
constexpr uint32_t CB_ROPE = 20;    // bf16 [12] 1D Action RoPE (3 rows x [cos0, cos1, sin0, sin1])
constexpr uint32_t CB_MSK = 21;     // bf16 [4] [0]=clean(12), [1]=fut(19), [2]=act(22), [3]=ctx(4)
constexpr uint32_t CB_CONST = 22;   // bf16 [4] resident constants
constexpr uint32_t CB_OPD = 23;     // raw [64 B] x 4 slots NCRISC -> TRISC
constexpr uint32_t CB_SYNC = 24;    // raw [1024 B] sync words + core_xy (256 B) + CTRL (128 B)
constexpr uint32_t N_CBS = 25;

constexpr uint32_t ARENA_BYTES = 1114112;  // 1088 KB = 1024*1088 = 544*2048 = 272*4096!
constexpr uint32_t OPD_BYTES = 64;
constexpr uint32_t STRIDE = 16;
constexpr uint32_t COREXY_OFF = 32 * STRIDE;       // 512..768
constexpr uint32_t CTRL_OFF = COREXY_OFF + 256;    // 768..896 (128 B)
constexpr uint32_t SYNC_BYTES = 1024;

// Arena sub-offsets inside CB_ARENA (1,114,112 B):
// Shared Hub-multicast activation sizes starting at 0:
constexpr uint32_t XN_BYTES = A_MT * A_D * lw::T16;     // 96 * 2048 = 196,608
constexpr uint32_t CTX_BYTES = A_MT * A_ATT * lw::T16;  // 288 * 2048 = 589,824
constexpr uint32_t H_BYTES = A_MT * A_F * lw::T16;      // 384 * 2048 = 786,432

// 1) A_ENC / A_HEAD:
constexpr uint32_t EH_W = XN_BYTES;                 // 196,608 (+32*2048 = 262,144)
constexpr uint32_t EH_S16 = EH_W + 32 * lw::T16;    // 262,144 (+2048 = 264,192)
constexpr uint32_t EH_O16 = 266240;                 // (+3*2048 = 272,384)
constexpr uint32_t EH_O32 = 274432;                 // (+3*4096 = 286,720)

// 2) A_NORM:
constexpr uint32_t AN_HUB_STAT = XN_BYTES;                      // 196,608 (+192*4096 = 983,040)
constexpr uint32_t AN_HUB_TOT = AN_HUB_STAT + A_D * A_MT * 2 * lw::T32; // 983,040 (+24,576 = 1,007,616)
constexpr uint32_t AN_HUB_O32 = AN_HUB_TOT + A_MT * 2 * lw::T32;// 1,007,616 (+24,576 = 1,032,192 <= 1,114,112!)
constexpr uint32_t AN_S16 = XN_BYTES;                           // 196,608 (+4096 = 200,704)
constexpr uint32_t AN_O32 = 200704;                             // (+6*4096 = 225,280)
constexpr uint32_t AN_MR = 225280;                              // (+6*4096 = 249,856)
constexpr uint32_t AN_O16 = 249856;                             // (+3*2048 = 256,000)

// 3) A_SA_ALL & A_CA_ALL:
constexpr uint32_t AA_W8 = XN_BYTES;                            // 196,608 (+128*1088 = 335,872)
constexpr uint32_t AA_S16 = 335872;                             // (+8*2048 = 352,256)
constexpr uint32_t AA_Q = 352256;                               // (+12*2048 = 376,832)
constexpr uint32_t AA_K = 376832;                               // (+92*2048 = 565,248)
constexpr uint32_t AA_V = 565248;                               // (+92*2048 = 753,664)
constexpr uint32_t AA_SC = 753664;                              // (+23*2048 = 800,768)
constexpr uint32_t AA_M = 800768;                               // (+2048 = 802,816)
constexpr uint32_t AA_MF = 806912;                              // (+4096 = 811,008)
constexpr uint32_t AA_PF = 811008;                              // (+23*4096 = 905,216)
constexpr uint32_t AA_MR = 905216;                              // (+3*4096 = 917,504)
constexpr uint32_t AA_O32 = 917504;                             // (+3*4096 = 929,792)
constexpr uint32_t AA_O16 = 929792;                             // (+12*2048 = 954,368 <= 1,114,112!)
constexpr uint32_t AA_H_STAT = CTX_BYTES;                       // 589,824 (+72*4096 = 884,736)
constexpr uint32_t AA_H_TOT = AA_H_STAT + A_H * A_MT * lw::T32; // 884,736 (+12,288 = 897,024)
constexpr uint32_t AA_H_O32 = AA_H_TOT + A_MT * lw::T32;        // 897,024 (+12,288 = 909,312 <= 1,114,112!)

// 4) A_O_PROJ (3x32 split-K; CTX sits at 0..589,824):
constexpr uint32_t AO_W8 = CTX_BYTES;                           // 589,824 (+32*1088 = 624,640)
constexpr uint32_t AO_PART = 626688;                            // (+6*4096 = 651,264)
constexpr uint32_t AO_S16 = 651264;                             // (+2*2048 = 655,360)
constexpr uint32_t AO_O32 = 655360;                             // (+3*4096 = 667,648)

// 5) A_FF0 (64 cores; XN sits at 0..196,608; Hub gathers H at 0..786,432):
constexpr uint32_t AF0_W8 = XN_BYTES;                           // 196,608 (+64*1088 = 266,240)
constexpr uint32_t AF0_S16 = 266240;                            // (+2*2048 = 270,336)
constexpr uint32_t AF0_O16 = 270336;                            // (+6*2048 = 282,624)

// 6) A_FF2 (2x32 split-K; H sits at 0..786,432):
constexpr uint32_t AF2_W8 = H_BYTES;                            // 786,432 (+64*1088 = 856,064)
constexpr uint32_t AF2_PART = 856064;                           // (+3*4096 = 868,352)
constexpr uint32_t AF2_S16 = 868352;                            // (+2*2048 = 872,448)
constexpr uint32_t AF2_O32 = 872448;                            // (+3*4096 = 884,736 <= 1,114,112!)

// ------------------------------------------------------------------ Sync words (at CB_SYNC base, 0..31)
constexpr uint32_t S_GO = 0;
constexpr uint32_t S_ARR = 1;
constexpr uint32_t S_NCDONE = 2;
constexpr uint32_t S_BRDONE = 3;
constexpr uint32_t S_SRC_GO = 4;
constexpr uint32_t S_STAT = 5;
constexpr uint32_t S_MR = 6;
constexpr uint32_t S_KV_ARR = 7;
constexpr uint32_t S_PART = 8;
constexpr uint32_t S_GATH = 9;
constexpr uint32_t S_BCAST = 10;

// TRISC OPD word indices (16 uint32 = 64 B):
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_ARG0 = 1;
constexpr uint32_t OD_ARG1 = 2;
constexpr uint32_t OD_ARG2 = 3;
constexpr uint32_t OD_BASE = 4;
constexpr uint32_t OD_N = 5;

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_EPS = 0;       // f32_bits(1e-6)
constexpr uint32_t CT_INV_D = 1;     // f32_bits(1.0 / 1024.0)
constexpr uint32_t CT_INV_A = 2;     // f32_bits(1.0 / 3072.0)
constexpr uint32_t CT_ACC = 3;

// ------------------------------------------------------------------ Per-core runtime args
constexpr uint32_t R_X = 0;
constexpr uint32_t R_Y = 1;
constexpr uint32_t R_LIN = 2;
constexpr uint32_t R_HUBX = 3;
constexpr uint32_t R_HUBY = 4;
constexpr uint32_t R_HUB2X = 5;
constexpr uint32_t R_HUB2Y = 6;
constexpr uint32_t R_GX0 = 7;
constexpr uint32_t R_GY0 = 8;
constexpr uint32_t R_GX1 = 9;
constexpr uint32_t R_GY1 = 10;
constexpr uint32_t R_N = 11;

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_CTRL = 0;        // uint32 ROW_MAJOR [32] (128B: [num_steps, delta0..15])
constexpr uint32_t C_NOISE = 1;       // fp32 [96, 32] input noise
constexpr uint32_t C_OUT = 2;         // fp32 [96, 32] output denoised actions
constexpr uint32_t C_KV_ALL = 3;      // bf16 [30*20*32, 3072] Video self-attn K cache
constexpr uint32_t C_VV_ALL = 4;      // bf16 [30*20*32, 3072] Video self-attn V cache
constexpr uint32_t C_KAC_ALL = 5;     // bf16 [30*5*32, 3072] Action cross-attn K cache
constexpr uint32_t C_VAC_ALL = 6;     // bf16 [30*5*32, 3072] Action cross-attn V cache
constexpr uint32_t C_STEPMOD = 7;     // bf16 [16*30*6*32, 32] TILE_LAYOUT runtime step_mod
constexpr uint32_t C_VEC = 8;         // bf16 [30*VL_STRIDE + 33, 32] biases + norm_w
constexpr uint32_t C_WENC = 9;        // bf16 [32, 1024] action_encoder weight (32 tiles)
constexpr uint32_t C_WHEAD = 10;      // bf16 [1024, 32] action_head weight (32 tiles)
constexpr uint32_t C_ROPE = 11;       // bf16 [12*32, 32] 1D Action RoPE
constexpr uint32_t C_MSK = 12;        // bf16 [4*32, 32] [0]=clean(12), [1]=fut(19), [2]=act(22), [3]=ctx(4)
constexpr uint32_t C_CONST = 13;      // bf16 [4*32, 32] constants
constexpr uint32_t C_COREXY = 14;     // 256-byte core_xy table
constexpr uint32_t C_WE0 = 15;        // 15..44: 30 layer bfp8 8-bank weight arenas!
constexpr uint32_t N_COMMON = 45;

}  // namespace la
