// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (FASTWAM_VAE_ENC) persistent megakernel — Row-Aligned TILE_LAYOUT + Associative FPU Shift
// + 8-Bank Parallel bfp8 Weight Multicast + 4-Row Rolling L1 Ring + Pure-FPU AvgDown3D:
//   Wan2.2 2D-Collapsed Causal VAE Encoder (conv_in + 4 ResidualDownBlocks + MidBlock w/ 1-head
//   392-token Self-Attention + norm_out + conv_out) + Fused QuantConv/Std/Patchify -> [128, 3072] TILE_LAYOUT.
#pragma once
#include <cstdint>
#include "../../fw_common.hpp"

#ifndef FW_NCOL
#define FW_NCOL 11
#endif

namespace fv {

constexpr uint32_t NCOL = FW_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "FASTWAM_VAE_ENC runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ Op kinds
constexpr uint32_t OP_DONE = 0;
constexpr uint32_t OP_CONV = 1;      // 3x3 s1p1, 3x3 s2p01, or 1x1 conv (Row-Aligned TILE_LAYOUT!)
constexpr uint32_t OP_RMS = 2;       // WanRMS_norm(C) + optional SiLU (TILE_LAYOUT -> TILE_LAYOUT)
constexpr uint32_t OP_AVGDOWN = 3;   // Pure-FPU exact T=1 AvgDown3D + add to main (TILE_LAYOUT)
constexpr uint32_t OP_MID_ATTN = 4;  // Single-head 14x28 (392-tok) SDPA (TILE_LAYOUT BQKV -> BOUT)
constexpr uint32_t OP_PATCH = 5;     // Fused 2x2 patchify(14x28x96->98x384) + Linear(384->3072) -> VTOK

// Conv flags (bitmask in op.flags)
constexpr uint32_t CF_3X3_S1 = 0;     // 3x3 stride=1 pad=1
constexpr uint32_t CF_3X3_S2 = 1;     // 3x3 stride=2 pad=(0,1,0,1)
constexpr uint32_t CF_1X1 = 2;        // 1x1 stride=1 pad=0
constexpr uint32_t CF_MODE_MASK = 3;
constexpr uint32_t CF_ADD_RES = 4;    // fuse + res_buf in fp32 DST

// Buffer IDs (indices into common runtime args C_BUF0 .. C_BUF7)
constexpr uint32_t BUF_PIX = 0;   // [784*32, 32]   TILE_LAYOUT bf16 (112x224 patchified input)
constexpr uint32_t BUF_B0 = 1;    // [784*32, 160]  TILE_LAYOUT bf16 scratch (3920 tiles = 8.03 MB)
constexpr uint32_t BUF_B1 = 2;    // [784*32, 160]  TILE_LAYOUT bf16 scratch
constexpr uint32_t BUF_B2 = 3;    // [784*32, 160]  TILE_LAYOUT bf16 scratch
constexpr uint32_t BUF_B3 = 4;    // [784*32, 160]  TILE_LAYOUT bf16 scratch
constexpr uint32_t BUF_QKV = 5;   // [14*32, 1920]  TILE_LAYOUT bf16 (MidBlock Q|K|V, 14 rows of 28 valid + 4 zero)
constexpr uint32_t BUF_MOUT = 6;  // [14*32, 640]   TILE_LAYOUT bf16 (MidBlock attn out)
constexpr uint32_t BUF_VTOK = 7;  // [4*32, 3072]   TILE_LAYOUT bf16 (output video_tokens for Stage 2!)

// Extended VAE constant tiles in CB_CONST (20 bf16 tiles = 40 KB):
//   0..3 match fw::CST_ONES, CST_IDENT, CST_ZERO, CST_E0!
constexpr uint32_t VC_ONES   = 0;
constexpr uint32_t VC_IDENT  = 1;
constexpr uint32_t VC_ZERO   = 2;
constexpr uint32_t VC_E0     = 3;
constexpr uint32_t VC_S_DN   = 4;   // [r, r-1] = 1 for r=1..31
constexpr uint32_t VC_S_UP   = 5;   // [r, r+1] = 1 for r=0..30
constexpr uint32_t VC_E_0_31 = 6;   // [0, 31] = 1
constexpr uint32_t VC_E_31_0 = 7;   // [31, 0] = 1
constexpr uint32_t VC_D_EV0  = 8;   // [r, 2r] = 1 for r=0..15
constexpr uint32_t VC_D_EV1  = 9;   // [16+r, 2r] = 1 for r=0..15
constexpr uint32_t VC_D_OD0  = 10;  // [r, 2r+1] = 1 for r=0..15 (also right-mul EXP_LO!)
constexpr uint32_t VC_D_OD1  = 11;  // [16+r, 2r+1] = 1 for r=0..15 (also right-mul EXP_HI!)
constexpr uint32_t VC_D2_A   = 12;  // [r, 2r+2] = 1 for r=0..14
constexpr uint32_t VC_D2_B   = 13;  // [15, 0] = 1, [16+r, 2r+2] = 1 for r=0..14
constexpr uint32_t VC_AVG0   = 14;  // [r, 2r] = [r, 2r+1] = 0.25 for r=0..15
constexpr uint32_t VC_AVG1   = 15;  // [16+r, 2r] = [16+r, 2r+1] = 0.25 for r=0..15
constexpr uint32_t VC_M16    = 16;  // rows 0..15 = 1, 16..31 = 0 (W=112)
constexpr uint32_t VC_M24    = 17;  // rows 0..23 = 1, 24..31 = 0 (W=56)
constexpr uint32_t VC_M28    = 18;  // rows 0..27 = 1, 28..31 = 0 (W=28)
constexpr uint32_t VC_MSK28  = 19;  // cols 0..27 = 0, 28..31 = -1e9 (MidAttn 14x28)
constexpr uint32_t VC_N      = 20;

// Op descriptor record (stored in DRAM op-table, 16 uint32 words = 64 bytes per op)
struct VaeOp {
    uint32_t kind;
    uint32_t flags;     // conv flags, or silu flag (OP_RMS), or factor_t (OP_AVGDOWN)
    uint32_t src_buf;
    uint32_t dst_buf;
    uint32_t res_buf;   // residual/x_copy buffer
    uint32_t h_in;
    uint32_t w_in_t;    // ceil(w_in / 32): 7, 4, 2, 1
    uint32_t c_in_t;    // C_in in tiles (1, 3, 5, 10, 20)
    uint32_t h_out;
    uint32_t w_out_t;   // ceil(w_out / 32): 7, 4, 2, 1
    uint32_t c_out_t;   // C_out in tiles (3, 5, 10, 20, 60, 96)
    uint32_t c_blk;     // output tiles per work item (1, 2, 4, 6)
    uint32_t w_off;     // per-bank byte offset in 8-bank bfp8 W_ARENA
    uint32_t vec_off;   // tile offset in VEC buffer (bias or gamma row-bcast tiles)
    uint32_t aux0;      // OP_CONV: pad_mask const idx (0 or VC_M16..VC_M28); OP_RMS: f32_bits(1/C); OP_AVGDOWN: factor_s
    uint32_t aux1;      // OP_CONV: chunk_t per bank (ceil(w_tiles_cg/8)); OP_RMS: f32_bits(1e-12/C)
};
static_assert(sizeof(VaeOp) == 64, "VaeOp must be 64 bytes");
constexpr uint32_t MAX_OPS = 64;

// ------------------------------------------------------------------ Circular Buffers (0..22)
// Dynamic CBs (0..17) are aliased onto ONE contiguous 952 KB L1 arena (CB_ARENA = 18)!
constexpr uint32_t CB_IN0 = 0;      // bf16 input tiles
constexpr uint32_t CB_W = 1;        // bfp8 weights (up to 360 tiles = 391,680 B)
constexpr uint32_t CB_BIAS = 2;     // bf16 bias tiles (or avg tile in OP_AVGDOWN)
constexpr uint32_t CB_RES = 3;      // bf16 residual tiles
constexpr uint32_t CB_OUT = 4;      // bf16 output tiles
constexpr uint32_t CB_GAM = 5;      // bf16 RMSNorm gamma tiles
constexpr uint32_t CB_SQ = 6;       // fp32 RMSNorm sum-of-squares (Default FPU operand)
constexpr uint32_t CB_RSTD = 7;     // fp32 RMSNorm rstd (UnpackToDestFp32)
constexpr uint32_t CB_ACC = 8;      // fp32 Associative shift staging A_0/A_m1/A_p1 (Default FPU operand!)
// MidAttn dynamic CBs:
constexpr uint32_t CB_Q = 9;        // bf16 [20]
constexpr uint32_t CB_K = 10;       // bf16 [40] (double-buffered 20+20)
constexpr uint32_t CB_V = 11;       // bf16 [280] (14 * 20)
constexpr uint32_t CB_SC = 12;      // bf16 [14]
constexpr uint32_t CB_M = 13;       // bf16 [1]
constexpr uint32_t CB_MF = 14;      // fp32 [1] (UnpackToDestFp32)
constexpr uint32_t CB_PF = 15;      // fp32 [14] (Default FPU operand)
// Shared L1 Arena:
constexpr uint32_t CB_ARENA = 16;   // 974,848 B (952 KB = 14 * 69632 = 896*T8 = 476*T16 = 238*T32)
// Static CBs (never re-pointed):
constexpr uint32_t CB_CONST = 17;   // bf16 [20] resident constants (40 KB)
constexpr uint32_t CB_OPD = 18;     // raw [256 B] x 4 slots NCRISC -> TRISC
constexpr uint32_t CB_ROWRDY = 19;  // raw [16 B] x 4 slots 4-row ring token NCRISC -> TRISC
constexpr uint32_t CB_SYNC = 20;    // raw [6144 B] sync words + local VaeOp[64] table
constexpr uint32_t N_CBS = 21;

constexpr uint32_t ARENA_BYTES = 14 * 69632;  // 974,848 B (exact multiple of T8, T16, T32!)
constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t STRIDE = 16;
constexpr uint32_t OPTAB_OFF = 64 * STRIDE;  // 1024
constexpr uint32_t SYNC_BYTES = OPTAB_OFF + MAX_OPS * sizeof(VaeOp);  // 5120 B

// ------------------------------------------------------------------ Arena layouts (all <= 974,848 B!)
// 1) OP_CONV:
//    W    : 360 * 1088 = 391,680 (align -> 393,216)
//    IN0  : 160 * 2048 = 327,680 (393,216 .. 720,896)
//    ACC  : 24  * 4096 =  98,304 (720,896 .. 819,200)
//    BIAS : 6   * 2048 =  12,288 (819,200 .. 831,488)
//    RES  : 28  * 2048 =  57,344 (831,488 .. 888,832)
//    OUT  : 28  * 2048 =  57,344 (888,832 .. 946,176 <= 974,848!)
constexpr uint32_t CV_W    = 0;
constexpr uint32_t CV_IN0  = 393216;
constexpr uint32_t CV_ACC  = 720896;
constexpr uint32_t CV_BIAS = 819200;
constexpr uint32_t CV_RES  = 831488;
constexpr uint32_t CV_OUT  = 888832;

// 2) OP_RMS:
//    GAM  : 20 * 2048 = 40,960 (0 .. 40,960)
//    IN0  : 40 * 2048 = 81,920 (40,960 .. 122,880)  (double-buffered 2 tiles)
//    SQ   : 1  * 4096 =  4,096 (122,880 .. 126,976)
//    RSTD : 1  * 4096 =  4,096 (126,976 .. 131,072)
//    OUT  : 40 * 2048 = 81,920 (131,072 .. 212,992) (double-buffered 2 tiles)
constexpr uint32_t RM_GAM  = 0;
constexpr uint32_t RM_IN0  = 40960;
constexpr uint32_t RM_SQ   = 122880;
constexpr uint32_t RM_RSTD = 126976;
constexpr uint32_t RM_OUT  = 131072;

// 3) OP_AVGDOWN:
//    IN0  : 8 * 2048 = 16,384 (double-buffered 4+4)
//    RES  : 4 * 2048 =  8,192 (double-buffered 2+2)
//    BIAS : 1 * 2048 =  2,048 (avg scratch for ft==2)
//    OUT  : 4 * 2048 =  8,192 (double-buffered 2+2)
constexpr uint32_t AD_IN0  = 0;
constexpr uint32_t AD_RES  = 16384;
constexpr uint32_t AD_AVG  = 24576;
constexpr uint32_t AD_OUT  = 26624;

// 4) OP_MID_ATTN (14 rows x 20 D-tiles):
constexpr uint32_t MA_Q   = 0;                        // 20 * 2048 = 40,960
constexpr uint32_t MA_K   = MA_Q  + 20 * fw::T16;     // 40,960 (+81,920 = 122,880, double-buf 40t!)
constexpr uint32_t MA_SC  = MA_K  + 40 * fw::T16;     // 122,880 (+28,672 = 151,552)
constexpr uint32_t MA_M   = MA_SC + 14 * fw::T16;     // 151,552 (+2,048 = 153,600)
constexpr uint32_t MA_MF  = MA_M  + 1  * fw::T16;     // 153,600 (+4,096 = 157,696)
constexpr uint32_t MA_PF  = MA_MF + 1  * fw::T32;     // 157,696 (+57,344 = 215,040)
constexpr uint32_t MA_V   = MA_PF + 14 * fw::T32;     // 215,040 (+573,440 = 788,480)
constexpr uint32_t MA_OUT = MA_V  + 280 * fw::T16;    // 788,480 (+40,960 = 829,440 <= 974,848!)

// 5) OP_PATCH:
constexpr uint32_t PT_W    = 0;                       // 48 * 1088 = 52,224 (align -> 53,248)
constexpr uint32_t PT_IN0  = 53248;                   // 12 * 2048 = 24,576 (-> 77,824)
constexpr uint32_t PT_BIAS = 77824;                   // 4  * 2048 =  8,192 (-> 86,016)
constexpr uint32_t PT_OUT  = 86016;                   // 4  * 2048 =  8,192 (-> 94,208)
constexpr uint32_t PT_SCR  = 94208;                   // 18 * 2048 = 36,864 (-> 131,072)

// TRISC OPD word indices:
constexpr uint32_t OD_KIND  = 0;
constexpr uint32_t OD_FLAGS = 1;
constexpr uint32_t OD_CIN_T = 2;
constexpr uint32_t OD_CBLK  = 3;
constexpr uint32_t OD_WINT  = 4;   // w_in_t
constexpr uint32_t OD_WOUTT = 5;   // w_out_t
constexpr uint32_t OD_HIN   = 6;   // h_in
constexpr uint32_t OD_OY0   = 7;   // starting output row (OP_CONV) or starting item (OP_AVGDOWN)
constexpr uint32_t OD_NWORK = 8;   // number of rows (OP_CONV) or tiles/items
constexpr uint32_t OD_AUX0  = 9;   // pad_mask (OP_CONV) / invc (OP_RMS) / factor_s (OP_AVGDOWN)
constexpr uint32_t OD_AUX1  = 10;  // w_tiles_padded (OP_CONV) / eps (OP_RMS) / h_out (OP_AVGDOWN)
constexpr uint32_t OD_ABASE = 11;  // cbase(CB_ARENA)
constexpr uint32_t OD_N     = 12;

// ------------------------------------------------------------------ Sync words (at CB_SYNC base)
constexpr uint32_t S_GO     = 0;   // hub -> all: barrier release
constexpr uint32_t S_ARR    = 1;   // all -> hub: arrival counter
constexpr uint32_t S_NCDONE = 2;   // NCRISC -> BRISC: current op finished
constexpr uint32_t S_BRDONE = 3;   // BRISC -> NCRISC: barrier done
constexpr uint32_t S_SRC_GO = 4;   // hub mcast source word
constexpr uint32_t S_SRC_WM = 5;   // weight mcast source word
constexpr uint32_t S_WM0    = 8;   // 8..15: 8 per-bank weight mcast completion flags!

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
constexpr uint32_t C_BUF0   = 0;   // 0..7: BUF_PIX, B0, B1, B2, B3, QKV, MOUT, VTOK
constexpr uint32_t C_WARENA = 8;   // 8-bank striped bfp8 weight arena
constexpr uint32_t C_VEC    = 9;   // bias + gamma row-bcast tiles (bf16 TILE_LAYOUT)
constexpr uint32_t C_CONST  = 10;  // 20 constant tiles (bf16 TILE_LAYOUT)
constexpr uint32_t C_OPTAB  = 11;  // VaeOp[MAX_OPS] table (ROW_MAJOR uint32)
constexpr uint32_t N_COMMON = 12;

}  // namespace fv
