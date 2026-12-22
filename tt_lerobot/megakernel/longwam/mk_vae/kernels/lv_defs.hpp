// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (LW_VAE_ENC) persistent megakernel:
//   Exact 3D Causal T=13 Wan2.2 VAE Encoder (conv_in + 4 ResidualDownBlocks w/ 3D Causal Conv3d,
//   2D Spatial Downsample, 3x1x1 Temporal Downsample, AvgDown3D + MidBlock w/ 4-frame 1-head
//   392-tok Self-Attention + norm_out + conv_out) + Fused QuantConv/Std/Patchify -> [416, 3072] TILE_LAYOUT.
#pragma once
#include <cstdint>
#include "../../lw_common.hpp"

#ifndef LW_NCOL
#define LW_NCOL 11
#endif

namespace lv {

constexpr uint32_t NCOL = LW_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "LW_VAE_ENC runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ Op kinds
constexpr uint32_t OP_DONE = 0;
constexpr uint32_t OP_CONV = 1;      // 3x3x3 causal (27t), 3x3 t-slice (9t), 3x3 s2 (9t), 1x1 (1t), 3x1x1 time_s2 (3t)
constexpr uint32_t OP_RMS = 2;       // WanRMS_norm(C) + optional SiLU over T*H*W pixels
constexpr uint32_t OP_AVGDOWN = 3;   // Exact 3D AvgDown3D (T=13->13, 13->7, 7->4, 4->4) + add to main
constexpr uint32_t OP_MID_ATTN = 4;  // 4 frames x 13 Q-row tiles = 52 items, 1-head 392-tok SDPA
constexpr uint32_t OP_PATCH4 = 5;    // Fused 2x2 patchify(4x14x28x96 -> 392x384) + Linear(384->3072) -> [416, 3072]

// Conv mode (bits 0..2 of op.flags)
constexpr uint32_t CF_3X3X3 = 0;     // 27-tap causal 3x3x3 s1 pad_t=(2,0) pad_hw=1
constexpr uint32_t CF_3X3_TSLICE = 1;// 9-tap spatial 3x3 s1 pad_hw=1 at temporal offset op.t_shift (-2,-1,0)
constexpr uint32_t CF_3X3_S2 = 2;    // 9-tap spatial 3x3 s2 pad=(0,1,0,1) per frame
constexpr uint32_t CF_1X1 = 3;       // 1-tap 1x1 per pixel
constexpr uint32_t CF_TIME_S2 = 4;   // 3-tap 3x1x1 temporal stride-2 (out[0]=in[0], out[k]=conv(2k-2..2k))
constexpr uint32_t CF_MODE_MASK = 7;

// Conv modifier flags (bits 3..7)
constexpr uint32_t CF_ADD_RES = 8;     // fuse + res_buf in fp32 DST
constexpr uint32_t CF_NO_BIAS = 16;    // skip bias add (for intermediate dt slices of c_in_t==20 conv3d!)
constexpr uint32_t CF_OUT_TILE = 32;   // write output as TILE_LAYOUT (per-frame 13-tile padded for mid_attn qkv!)
constexpr uint32_t CF_IN_TILE = 64;    // read input as TILE_LAYOUT (per-frame 13-tile padded for mid_attn proj!)
constexpr uint32_t CF_W8 = 128;        // weights stored in bfp8 C_WARENA8 (1088 B/tile) instead of bf16 C_WARENA!

// Buffer IDs (indices into common runtime args C_BUF0 .. C_BUF8)
constexpr uint32_t BUF_PIX = 0;   // [13*25088, 32]   ROW_MAJOR bf16 (input patchified 13 frames)
constexpr uint32_t BUF_B0 = 1;    // [13*25088, 160]  ROW_MAJOR bf16 scratch (~104 MB)
constexpr uint32_t BUF_B1 = 2;    // [13*25088, 160]  ROW_MAJOR bf16 scratch
constexpr uint32_t BUF_B2 = 3;    // [13*25088, 160]  ROW_MAJOR bf16 scratch
constexpr uint32_t BUF_B3 = 4;    // [13*25088, 160]  ROW_MAJOR bf16 scratch
constexpr uint32_t BUF_B4 = 5;    // [7*1568, 640]    ROW_MAJOR bf16 scratch (14 MB for 640-ch 3-slice acc)
constexpr uint32_t BUF_QKV = 6;   // [4*13*32, 1920]  TILE_LAYOUT bf16 (MidBlock Q|K|V for 4 frames)
constexpr uint32_t BUF_MOUT = 7;  // [4*13*32, 640]   TILE_LAYOUT bf16 (MidBlock attn out for 4 frames)
constexpr uint32_t BUF_VTOK = 8;  // [13*32, 3072]    TILE_LAYOUT bf16 (output 392 clean tokens for Stage 2!)

// Op descriptor record (stored in DRAM op-table, 32 uint32 words = 128 bytes per op — exact 64B Blackhole DRAM alignment!)
struct VaeOp {
    uint32_t kind;
    uint32_t flags;
    uint32_t src_buf;
    uint32_t dst_buf;
    uint32_t res_buf;
    uint32_t t_in;
    uint32_t h_in;
    uint32_t w_in;
    uint32_t c_in_t;
    uint32_t t_out;
    uint32_t h_out;
    uint32_t w_out;
    uint32_t c_out_t;
    uint32_t c_blk;
    uint32_t w_off;
    uint32_t vec_off;
    uint32_t inv_c;     // f32_bits(1.0 / C_in) for OP_RMS, or factor_s for OP_AVGDOWN
    uint32_t eps;       // f32_bits(1e-12 / C_in) for OP_RMS
    int32_t t_shift;    // temporal offset (-2, -1, 0) for CF_3X3_TSLICE
    uint32_t aux0;      // factor_t for OP_AVGDOWN
    uint32_t pad[12];
};
static_assert(sizeof(VaeOp) == 128, "VaeOp must be 128 bytes (exact 64B Blackhole DRAM alignment)");
constexpr uint32_t MAX_OPS = 144;

// ------------------------------------------------------------------ Circular Buffers (0..19)
constexpr uint32_t CB_IN0 = 0;     // bf16 [40]  double-buffered 1-tap input (<= 20 tiles * 2 = 80 KB)
constexpr uint32_t CB_W = 1;       // bf16 [360] cg-resident weights (720 KB); aliased for MidAttn!
constexpr uint32_t CB_BIAS = 2;    // bf16 [5]   output bias tiles (10 KB)
constexpr uint32_t CB_RES = 3;     // bf16 [5]   residual add tiles (10 KB)
constexpr uint32_t CB_OUT = 4;     // bf16 [20]  TRISC -> BRISC output tiles (40 KB)
constexpr uint32_t CB_GAM = 5;     // bf16 [20]  RMSNorm gamma tiles (40 KB)
constexpr uint32_t CB_SQ = 6;      // fp32 [1]   RMSNorm sum-of-squares tile (4 KB, FPU operand)
constexpr uint32_t CB_RSTD = 7;    // fp32 [1]   RMSNorm rstd broadcast tile (4 KB, UnpackToDestFp32)
// MidAttn dynamic CBs (re-pointed into CB_W backing L1 during OP_MID_ATTN):
constexpr uint32_t CB_Q = 8;
constexpr uint32_t CB_K = 9;
constexpr uint32_t CB_V = 10;
constexpr uint32_t CB_SC = 11;
constexpr uint32_t CB_M = 12;
constexpr uint32_t CB_MF = 13;
constexpr uint32_t CB_PF = 14;
constexpr uint32_t CB_MSK = 15;
// Static CBs:
constexpr uint32_t CB_CONST = 16;  // bf16 [4]   resident constants (8 KB)
constexpr uint32_t CB_OPD = 17;    // raw [256 B] op descriptor NCRISC -> TRISC (4 slots)
constexpr uint32_t CB_SCR = 18;    // raw [128 KB] NCRISC (0..96 KB) + BRISC (96..128 KB) staging
constexpr uint32_t CB_SYNC = 19;   // raw [20480 B] sync words + local VaeOp[144] table
constexpr uint32_t CB_W8 = 20;     // bfp8 [768] aliased onto CB_W (835,584 B = 12 * 69,632 B)!
constexpr uint32_t N_CBS = 21;

constexpr uint32_t W_CAP_BYTES = 835584;   // 816 KB = 768*1088 = 408*2048 = 204*4096!
constexpr uint32_t W_CAP = 408;            // bf16 tile capacity
constexpr uint32_t W_CAP8 = 768;           // bfp8 tile capacity
constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t SCR_BYTES = 131072;     // 128 KB
constexpr uint32_t BRISC_SCR_OFF = 98304;  // 96 KB -> 32 KB private to BRISC
constexpr uint32_t STRIDE = 16;
constexpr uint32_t OPTAB_OFF = 64 * STRIDE;  // 1024 B
constexpr uint32_t SYNC_BYTES = 20480;       // 1024 + 144*128 = 19456 <= 20480

// MidAttn sub-buffer byte offsets inside CB_W's 720 KB (737280 B) backing L1:
constexpr uint32_t MA_Q = 0;                       // 20 * 2048 = 40960
constexpr uint32_t MA_K = MA_Q + 20 * lw::T16;     // 40960
constexpr uint32_t MA_SC = MA_K + 20 * lw::T16;    // 81920
constexpr uint32_t MA_M = MA_SC + 13 * lw::T16;    // 108544
constexpr uint32_t MA_MF = MA_M + 1 * lw::T16;     // 110592
constexpr uint32_t MA_PF = MA_MF + 1 * lw::T32;    // 114688
constexpr uint32_t MA_MSK = MA_PF + 13 * lw::T32;  // 167936
constexpr uint32_t MA_V = MA_MSK + 1 * lw::T16;    // 169984 (+260*2048 = 702464 <= 737280!)

// TRISC OPD word indices:
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_FLAGS = 1;
constexpr uint32_t OD_CIN_T = 2;
constexpr uint32_t OD_CBLK = 3;
constexpr uint32_t OD_NTAPS = 4;
constexpr uint32_t OD_NWORK = 5;
constexpr uint32_t OD_INVC = 6;
constexpr uint32_t OD_EPS = 7;
constexpr uint32_t OD_WBASE = 8;
constexpr uint32_t OD_N = 9;

// ------------------------------------------------------------------ Sync words (at CB_SYNC base)
constexpr uint32_t S_GO = 0;
constexpr uint32_t S_ARR = 1;
constexpr uint32_t S_NCDONE = 2;
constexpr uint32_t S_BRDONE = 3;
constexpr uint32_t S_SRC_GO = 4;

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_NOPS = 0;
constexpr uint32_t CT_ACC = 1;

// ------------------------------------------------------------------ Per-core runtime args
constexpr uint32_t R_X = 0;
constexpr uint32_t R_Y = 1;
constexpr uint32_t R_LIN = 2;
constexpr uint32_t R_HUBX = 3;
constexpr uint32_t R_HUBY = 4;
constexpr uint32_t R_GX0 = 5;
constexpr uint32_t R_GY0 = 6;
constexpr uint32_t R_GX1 = 7;
constexpr uint32_t R_GY1 = 8;
constexpr uint32_t R_N = 9;

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_BUF0 = 0;     // 0..8: BUF_PIX, B0, B1, B2, B3, B4, QKV, MOUT, VTOK
constexpr uint32_t C_WARENA = 9;   // 8-bank striped bf16 weight arena
constexpr uint32_t C_WARENA8 = 10; // 8-bank striped bfp8 weight arena
constexpr uint32_t C_VEC = 11;     // bias + gamma row-bcast tiles (bf16 TILE_LAYOUT)
constexpr uint32_t C_MSK = 12;     // 1-tile MidAttn col mask (bf16 TILE_LAYOUT)
constexpr uint32_t C_CONST = 13;   // 4 constant tiles (bf16 TILE_LAYOUT)
constexpr uint32_t C_OPTAB = 14;   // VaeOp[NOPS] table (ROW_MAJOR uint32)
constexpr uint32_t N_COMMON = 15;

}  // namespace lv
