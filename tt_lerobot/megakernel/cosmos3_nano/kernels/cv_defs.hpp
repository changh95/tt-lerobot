// SPDX-License-Identifier: Apache-2.0
//
// Stage 0 (C3N_VAE_ENC) persistent megakernel for Cosmos3-Nano (192x320 -> 10x20x48 -> 50x192 fp32):
//   - Frozen 1-frame 2D-Collapsed Wan2.2 Causal VAE Encoder (conv_in + 4 ResidualDownBlocks +
//     MidBlock w/ 1-head 12x20 (240-tok) Self-Attention + norm_out + conv_out)
//   - Fused QuantConv[:48] + (mu - mean)/std + 2x2 patchify + masked fp32 splice directly into X_VID[0..1, 0..5]!
//   - Row-Aligned TILE_LAYOUT + Associative FPU Shift + 8-Bank Parallel bfp8 Mcast + Pure-FPU AvgDown3D
#pragma once
#include <cstdint>
#include "c3n_common.hpp"

#ifndef C3N_NCOL
#define C3N_NCOL 11
#endif

namespace cv {

constexpr uint32_t NCOL = C3N_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "C3N_VAE_ENC runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ Op kinds
constexpr uint32_t OP_DONE = 0;
constexpr uint32_t OP_CONV = 1;         // 3x3 s1p1, 3x3 s2p01, or 1x1 conv (Row-Aligned TILE_LAYOUT)
constexpr uint32_t OP_RMS = 2;          // WanRMS_norm(C) + optional SiLU (TILE_LAYOUT -> TILE_LAYOUT)
constexpr uint32_t OP_AVGDOWN = 3;      // Pure-FPU exact T=1 AvgDown3D + add to main (TILE_LAYOUT)
constexpr uint32_t OP_MID_ATTN = 4;     // Single-head 12x20 (240-tok) SDPA (TILE_LAYOUT BQKV -> BMOUT)
constexpr uint32_t OP_QUANT_PATCH = 5;  // Fused crop(10x20) + quant_conv[:48] + (mu-mean)/std + 2x2 patchify -> X_VID fp32

// Conv flags (bitmask in op.flags)
constexpr uint32_t CF_3X3_S1 = 0;       // 3x3 stride=1 pad=1
constexpr uint32_t CF_3X3_S2 = 1;       // 3x3 stride=2 pad=(0,1,0,1)
constexpr uint32_t CF_1X1 = 2;          // 1x1 stride=1 pad=0
constexpr uint32_t CF_MODE_MASK = 3;
constexpr uint32_t CF_ADD_RES = 4;      // fuse + res_buf in fp32 DST

// Buffer IDs (indices into common runtime args C_BUF0 .. C_BUF7)
constexpr uint32_t BUF_PIX = 0;   // [480*32, 32]   TILE_LAYOUT bf16 (96x160 patchified input, 480 tiles)
constexpr uint32_t BUF_B0 = 1;    // [480*32, 160]  TILE_LAYOUT bf16 scratch (2400 tiles = 4.92 MB)
constexpr uint32_t BUF_B1 = 2;    // [480*32, 160]  TILE_LAYOUT bf16 scratch
constexpr uint32_t BUF_B2 = 3;    // [480*32, 160]  TILE_LAYOUT bf16 scratch
constexpr uint32_t BUF_B3 = 4;    // [480*32, 160]  TILE_LAYOUT bf16 scratch
constexpr uint32_t BUF_QKV = 5;   // [12*32, 1920]  TILE_LAYOUT bf16 (MidBlock Q|K|V, 12 rows of 20 valid + 12 zero)
constexpr uint32_t BUF_MOUT = 6;  // [12*32, 640]   TILE_LAYOUT bf16 (MidBlock attn out)
constexpr uint32_t BUF_XVID = 7;  // [8*32, 192]    TILE_LAYOUT fp32 (Stage 2 gen_shared.x_vid! rows 0..49 spliced!)

// Extended VAE constant tiles in CB_CONST (22 bf16 tiles = 44 KB):
constexpr uint32_t VC_ONES    = 0;
constexpr uint32_t VC_IDENT   = 1;
constexpr uint32_t VC_ZERO    = 2;
constexpr uint32_t VC_E0      = 3;
constexpr uint32_t VC_S_DN    = 4;   // [r, r-1] = 1 for r=1..31
constexpr uint32_t VC_S_UP    = 5;   // [r, r+1] = 1 for r=0..30
constexpr uint32_t VC_E_0_31  = 6;   // [0, 31] = 1
constexpr uint32_t VC_E_31_0  = 7;   // [31, 0] = 1
constexpr uint32_t VC_D_EV0   = 8;   // [r, 2r] = 1 for r=0..15
constexpr uint32_t VC_D_EV1   = 9;   // [16+r, 2r] = 1 for r=0..15
constexpr uint32_t VC_D_OD0   = 10;  // [r, 2r+1] = 1 for r=0..15 (also right-mul EXP_LO!)
constexpr uint32_t VC_D_OD1   = 11;  // [16+r, 2r+1] = 1 for r=0..15 (also right-mul EXP_HI!)
constexpr uint32_t VC_D2_A    = 12;  // [r, 2r+2] = 1 for r=0..14
constexpr uint32_t VC_D2_B    = 13;  // [15, 0] = 1, [16+r, 2r+2] = 1 for r=0..14
constexpr uint32_t VC_AVG0    = 14;  // [r, 2r] = [r, 2r+1] = 0.25 for r=0..15
constexpr uint32_t VC_AVG1    = 15;  // [16+r, 2r] = [16+r, 2r+1] = 0.25 for r=0..15
constexpr uint32_t VC_M16     = 16;  // rows 0..15 = 1, 16..31 = 0 (W=80, rem=16)
constexpr uint32_t VC_M8      = 17;  // rows 0..7  = 1, 8..31  = 0 (W=40, rem=8)
constexpr uint32_t VC_M20     = 18;  // rows 0..19 = 1, 20..31 = 0 (W=20, rem=20)
constexpr uint32_t VC_MSK20   = 19;  // cols 0..19 = 0, 20..31 = -1e4 (MidAttn 12x20)
constexpr uint32_t VC_M18     = 20;  // rows 0..17 = 1, 18..31 = 0 (X_VID mt=1 cond frame 0 mask)
constexpr uint32_t VC_INV_M18 = 21;  // rows 0..17 = 0, 18..31 = 1 (X_VID mt=1 noisy preserve mask)
constexpr uint32_t VC_N       = 22;

// Op descriptor record (stored in DRAM op-table, 16 uint32 words = 64 bytes per op)
struct VaeOp {
    uint32_t kind;
    uint32_t flags;     // conv flags, or silu flag (OP_RMS), or factor_t (OP_AVGDOWN)
    uint32_t src_buf;
    uint32_t dst_buf;
    uint32_t res_buf;   // residual/x_copy buffer
    uint32_t h_in;
    uint32_t w_in_t;    // ceil(w_in / 32): 5, 3, 2, 1
    uint32_t c_in_t;    // C_in in tiles (1, 3, 5, 10, 20)
    uint32_t h_out;
    uint32_t w_out_t;   // ceil(w_out / 32): 5, 3, 2, 1
    uint32_t c_out_t;   // C_out in tiles (3, 5, 6, 10, 20, 60)
    uint32_t c_blk;     // output tiles per work item (1, 2, 6)
    uint32_t w_off;     // per-bank byte offset in 8-bank bfp8 W_ARENA (or VEC tile offset for OP_QUANT_PATCH W16!)
    uint32_t vec_off;   // tile offset in VEC buffer (bias or gamma row-bcast tiles)
    uint32_t aux0;      // OP_CONV: pad_mask const idx; OP_RMS: f32_bits(1/C); OP_AVGDOWN: factor_s
    uint32_t aux1;      // OP_CONV: chunk_t per bank; OP_RMS: f32_bits(1e-12/C)
};
static_assert(sizeof(VaeOp) == 64, "VaeOp must be 64 bytes");
constexpr uint32_t MAX_OPS = 64;

// ------------------------------------------------------------------ Circular Buffers (0..22 < 32)
// Strictly single-producer, single-consumer per CB across the entire persistent program!
constexpr uint32_t CB_IN0   = 0;   // bf16 (P=NCRISC, C=TRISC0)
constexpr uint32_t CB_W     = 1;   // bfp8 (P=NCRISC, C=TRISC0)
constexpr uint32_t CB_BIAS  = 2;   // bf16 (P=NCRISC, C=TRISC0)
constexpr uint32_t CB_RES   = 3;   // bf16 (P=NCRISC, C=TRISC0)
constexpr uint32_t CB_OUT   = 4;   // bf16 (P=TRISC2, C=BRISC)
constexpr uint32_t CB_GAM   = 5;   // bf16 (P=NCRISC, C=TRISC0) — RMS gamma & OP_QUANT_PATCH bf16 W
constexpr uint32_t CB_SQ    = 6;   // fp32 (P=TRISC2, C=TRISC0)
constexpr uint32_t CB_RSTD  = 7;   // fp32 UnpackToDestFp32 (P=TRISC2, C=TRISC0)
constexpr uint32_t CB_ACC   = 8;   // fp32 (P=TRISC2, C=TRISC0)
constexpr uint32_t CB_Q     = 9;   // bf16 (P=NCRISC, C=TRISC0)
constexpr uint32_t CB_K     = 10;  // bf16 (P=NCRISC, C=TRISC0)
constexpr uint32_t CB_V     = 11;  // bf16 (P=NCRISC, C=TRISC0)
constexpr uint32_t CB_SC    = 12;  // bf16 (P=TRISC2, C=TRISC0)
constexpr uint32_t CB_M     = 13;  // bf16 (P=TRISC2, C=TRISC0)
constexpr uint32_t CB_MF    = 14;  // fp32 UnpackToDestFp32 (P=TRISC2, C=TRISC0)
constexpr uint32_t CB_PF    = 15;  // fp32 (P=TRISC2, C=TRISC0)
constexpr uint32_t CB_OUT32 = 16;  // fp32 (P=TRISC2, C=BRISC) — OP_QUANT_PATCH output
constexpr uint32_t CB_XOLD  = 17;  // fp32 UnpackToDestFp32 (P=NCRISC, C=TRISC0) — OP_QUANT_PATCH X_VID[1]
constexpr uint32_t CB_ARENA = 18;  // 974,848 B (14 * 69,632 = multiple of T8, T16, T32!)
// Static CBs (never re-pointed):
constexpr uint32_t CB_CONST  = 19; // bf16 [22] resident constants (44 KB)
constexpr uint32_t CB_OPD    = 20; // raw [256 B] x 4 slots NCRISC -> TRISC
constexpr uint32_t CB_ROWRDY = 21; // raw [16 B] x 4 slots 4-row ring token NCRISC -> TRISC
constexpr uint32_t CB_SYNC   = 22; // raw [5120 B] sync words + local VaeOp[64] table

constexpr uint32_t ARENA_BYTES = 14 * 69632;  // 974,848 B
constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t STRIDE = 16;
constexpr uint32_t OPTAB_OFF = 64 * STRIDE;  // 1024
constexpr uint32_t SYNC_BYTES = OPTAB_OFF + MAX_OPS * sizeof(VaeOp);  // 5120 B

// ------------------------------------------------------------------ Arena layouts (all <= 974,848 B)
// 1) OP_CONV:
constexpr uint32_t CV_W    = 0;       // 360 * 1088 = 391,680 (align -> 393,216)
constexpr uint32_t CV_IN0  = 393216;  // 160 * 2048 = 327,680 (-> 720,896)
constexpr uint32_t CV_ACC  = 720896;  // 24  * 4096 =  98,304 (-> 819,200)
constexpr uint32_t CV_BIAS = 819200;  // 6   * 2048 =  12,288 (-> 831,488)
constexpr uint32_t CV_RES  = 831488;  // 28  * 2048 =  57,344 (-> 888,832)
constexpr uint32_t CV_OUT  = 888832;  // 28  * 2048 =  57,344 (-> 946,176 <= 974,848)

// 2) OP_RMS:
constexpr uint32_t RM_GAM  = 0;       // 20 * 2048 = 40,960
constexpr uint32_t RM_IN0  = 40960;   // 40 * 2048 = 81,920 (-> 122,880)
constexpr uint32_t RM_SQ   = 122880;  // 1  * 4096 =  4,096 (-> 126,976)
constexpr uint32_t RM_RSTD = 126976;  // 1  * 4096 =  4,096 (-> 131,072)
constexpr uint32_t RM_OUT  = 131072;  // 40 * 2048 = 81,920 (-> 212,992)

// 3) OP_AVGDOWN:
constexpr uint32_t AD_IN0  = 0;       // 8 * 2048 = 16,384
constexpr uint32_t AD_RES  = 16384;   // 4 * 2048 =  8,192
constexpr uint32_t AD_AVG  = 24576;   // 1 * 2048 =  2,048
constexpr uint32_t AD_OUT  = 26624;   // 4 * 2048 =  8,192

// 4) OP_MID_ATTN (12 rows x 20 D-tiles):
constexpr uint32_t MA_ROWS = 12;
constexpr uint32_t MA_Q    = 0;                           // 20  * 2048 =  40,960
constexpr uint32_t MA_K    = MA_Q  + 20 * c3n::T16;       // 40  * 2048 =  81,920 (-> 122,880)
constexpr uint32_t MA_SC   = MA_K  + 40 * c3n::T16;       // 12  * 2048 =  24,576 (-> 147,456)
constexpr uint32_t MA_M    = MA_SC + MA_ROWS * c3n::T16;  // 1   * 2048 =   2,048 (-> 149,504)
constexpr uint32_t MA_MF   = MA_M  + 1  * c3n::T16;       // 1   * 4096 =   4,096 (-> 153,600)
constexpr uint32_t MA_PF   = MA_MF + 1  * c3n::T32;       // 12  * 4096 =  49,152 (-> 202,752)
constexpr uint32_t MA_V    = MA_PF + MA_ROWS * c3n::T32;  // 240 * 2048 = 491,520 (-> 694,272)
constexpr uint32_t MA_OUT  = MA_V  + MA_ROWS * 20 * c3n::T16;  // 20 * 2048 = 40,960 (-> 735,232 <= 974,848)

// 5) OP_QUANT_PATCH (mt in 0..1, ct in 0..5 -> 12 work items, bf16 HiFi4 -> fp32 X_VID splice!):
constexpr uint32_t QP_W     = 0;       // 12 * 2048 = 24,576
constexpr uint32_t QP_IN0   = 24576;   // 12 * 2048 = 24,576 (-> 49,152)
constexpr uint32_t QP_BIAS  = 49152;   // 1  * 2048 =  2,048 (-> 51,200)
constexpr uint32_t QP_XOLD  = 53248;   // 1  * 4096 =  4,096 (-> 57,344)
constexpr uint32_t QP_OUT32 = 57344;   // 1  * 4096 =  4,096 (-> 61,440)
constexpr uint32_t QP_SCR   = 61440;   // 24 * 2048 = 49,152 (-> 110,592 <= 974,848)

// TRISC OPD word indices:
constexpr uint32_t OD_KIND  = 0;
constexpr uint32_t OD_FLAGS = 1;
constexpr uint32_t OD_CIN_T = 2;
constexpr uint32_t OD_CBLK  = 3;
constexpr uint32_t OD_WINT  = 4;
constexpr uint32_t OD_WOUTT = 5;
constexpr uint32_t OD_HIN   = 6;
constexpr uint32_t OD_OY0   = 7;
constexpr uint32_t OD_NWORK = 8;
constexpr uint32_t OD_AUX0  = 9;
constexpr uint32_t OD_AUX1  = 10;
constexpr uint32_t OD_ABASE = 11;
constexpr uint32_t OD_N     = 12;

// ------------------------------------------------------------------ Sync words (at CB_SYNC base)
constexpr uint32_t S_GO     = 0;   // hub -> all: barrier release
constexpr uint32_t S_ARR    = 1;   // all -> hub: arrival counter
constexpr uint32_t S_NCDONE = 2;   // NCRISC -> BRISC: current op finished
constexpr uint32_t S_BRDONE = 3;   // BRISC -> NCRISC: barrier done
constexpr uint32_t S_SRC_GO = 4;   // hub mcast source word
constexpr uint32_t S_SRC_WM = 5;   // weight mcast source word
constexpr uint32_t S_WM0    = 8;   // 8..15: 8 per-bank weight mcast completion flags

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_NOPS = 0;
constexpr uint32_t CT_ACC  = 1;

// ------------------------------------------------------------------ Per-core runtime args
constexpr uint32_t R_X     = 0;
constexpr uint32_t R_Y     = 1;
constexpr uint32_t R_LIN   = 2;
constexpr uint32_t R_HUBX  = 3;
constexpr uint32_t R_HUBY  = 4;
constexpr uint32_t R_GX0   = 5;
constexpr uint32_t R_GY0   = 6;
constexpr uint32_t R_GX1   = 7;
constexpr uint32_t R_GY1   = 8;
constexpr uint32_t R_NOCY0 = 9;    // 9..18: physical NoC Y for logical rows 0..9
constexpr uint32_t R_N     = 19;

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_BUF0   = 0;   // 0..7: BUF_PIX, B0, B1, B2, B3, QKV, MOUT, XVID
constexpr uint32_t C_WARENA = 8;   // 8-bank striped bfp8 weight arena
constexpr uint32_t C_VEC    = 9;   // bias + gamma + OP_QUANT_PATCH bf16 weights (bf16 TILE_LAYOUT)
constexpr uint32_t C_CONST  = 10;  // 22 constant tiles (bf16 TILE_LAYOUT)
constexpr uint32_t C_OPTAB  = 11;  // VaeOp[MAX_OPS] table (ROW_MAJOR uint32)
constexpr uint32_t N_COMMON = 12;

}  // namespace cv
