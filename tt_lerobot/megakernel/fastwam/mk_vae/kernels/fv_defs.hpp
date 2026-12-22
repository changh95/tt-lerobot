// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (FASTWAM_VAE_ENC) persistent megakernel:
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
constexpr uint32_t OP_CONV = 1;      // 3x3 s1p1, 3x3 s2p01, or 1x1 conv
constexpr uint32_t OP_RMS = 2;       // WanRMS_norm(C) + optional SiLU (ROW_MAJOR -> ROW_MAJOR)
constexpr uint32_t OP_AVGDOWN = 3;   // AvgDown3D (T=1 exact) + add to main (ROW_MAJOR -> ROW_MAJOR)
constexpr uint32_t OP_MID_ATTN = 4;  // Single-head 392-tok SDPA (TILE_LAYOUT BQKV -> BOUT)
constexpr uint32_t OP_PATCH = 5;     // Fused 2x2 patchify(96->384) + Linear(384->3072) -> TILE_LAYOUT VTOK

// Conv flags (bitmask in op.flags)
constexpr uint32_t CF_3X3_S1 = 0;     // 3x3 stride=1 pad=1
constexpr uint32_t CF_3X3_S2 = 1;     // 3x3 stride=2 pad=(0,1,0,1)
constexpr uint32_t CF_1X1 = 2;        // 1x1 stride=1 pad=0
constexpr uint32_t CF_MODE_MASK = 3;
constexpr uint32_t CF_ADD_RES = 4;    // fuse + res_buf in fp32 DST
constexpr uint32_t CF_OUT_TILE = 8;   // write output as TILE_LAYOUT instead of ROW_MAJOR
constexpr uint32_t CF_IN_TILE = 16;   // read input as TILE_LAYOUT (1x1 only, for mid_attn.proj)

// Buffer IDs (indices into common runtime args C_BUF0 .. C_BUF7)
constexpr uint32_t BUF_PIX = 0;   // [25088, 32]   ROW_MAJOR bf16 (input patchified image)
constexpr uint32_t BUF_B0 = 1;    // [25088, 160]  ROW_MAJOR bf16 scratch (8 MB, reused at smaller H,W, larger C)
constexpr uint32_t BUF_B1 = 2;    // [25088, 160]  ROW_MAJOR bf16 scratch
constexpr uint32_t BUF_B2 = 3;    // [25088, 160]  ROW_MAJOR bf16 scratch
constexpr uint32_t BUF_B3 = 4;    // [25088, 160]  ROW_MAJOR bf16 scratch
constexpr uint32_t BUF_QKV = 5;   // [416, 1920]   TILE_LAYOUT bf16 (MidBlock Q|K|V)
constexpr uint32_t BUF_MOUT = 6;  // [416, 640]    TILE_LAYOUT bf16 (MidBlock attn out)
constexpr uint32_t BUF_VTOK = 7;  // [128, 3072]   TILE_LAYOUT bf16 (output video_tokens for Stage 2!)

// Op descriptor record (stored in DRAM op-table, 16 uint32 words = 64 bytes per op)
struct VaeOp {
    uint32_t kind;
    uint32_t flags;     // conv mode/flags, or silu flag (OP_RMS), or factor_t (OP_AVGDOWN)
    uint32_t src_buf;
    uint32_t dst_buf;
    uint32_t res_buf;   // residual/x_copy buffer
    uint32_t h_in;
    uint32_t w_in;
    uint32_t c_in_t;    // C_in in tiles (1, 3, 5, 10, 20)
    uint32_t h_out;
    uint32_t w_out;
    uint32_t c_out_t;   // C_out in tiles (3, 5, 10, 20, 60, 96)
    uint32_t c_blk;     // output tiles per work item (<= 5)
    uint32_t w_off;     // byte offset in 8-bank W_ARENA (for OP_CONV / OP_PATCH)
    uint32_t vec_off;   // tile offset in VEC buffer (bias or gamma row-bcast tiles)
    uint32_t inv_c;     // f32_bits(1.0 / C_in) for OP_RMS, or factor_s for OP_AVGDOWN
    uint32_t eps;       // f32_bits(1e-12 / C_in) for OP_RMS
};
static_assert(sizeof(VaeOp) == 64, "VaeOp must be 64 bytes");
constexpr uint32_t MAX_OPS = 64;

// ------------------------------------------------------------------ Circular Buffers (0..19)
// MidAttn CBs (CB_Q..CB_MSK) are re-pointed inside CB_W's 720 KB region during OP_MID_ATTN (never overlap!).
constexpr uint32_t CB_IN0 = 0;     // bf16 [40]  double-buffered 1-tap input (<= 20 tiles * 2 = 80 KB)
constexpr uint32_t CB_W = 1;       // bf16 [360] cg-resident weights (720 KB); reused as L1 arena for MidAttn!
constexpr uint32_t CB_BIAS = 2;    // bf16 [5]   output bias tiles (10 KB)
constexpr uint32_t CB_RES = 3;     // bf16 [5]   residual add tiles (10 KB)
constexpr uint32_t CB_OUT = 4;     // bf16 [20]  TRISC -> BRISC output tiles (40 KB)
constexpr uint32_t CB_GAM = 5;     // bf16 [20]  RMSNorm gamma tiles (40 KB)
constexpr uint32_t CB_SQ = 6;      // fp32 [1]   RMSNorm sum-of-squares tile (4 KB, FPU operand)
constexpr uint32_t CB_RSTD = 7;    // fp32 [1]   RMSNorm rstd broadcast tile (4 KB, UnpackToDestFp32)
// MidAttn dynamic CBs (re-pointed into CB_W backing L1 during OP_MID_ATTN):
constexpr uint32_t CB_Q = 8;       // bf16 [20]
constexpr uint32_t CB_K = 9;       // bf16 [20]
constexpr uint32_t CB_V = 10;      // bf16 [20]
constexpr uint32_t CB_SC = 11;     // bf16 [13]
constexpr uint32_t CB_M = 12;      // bf16 [1]
constexpr uint32_t CB_MF = 13;     // fp32 [1]   UnpackToDestFp32
constexpr uint32_t CB_PF = 14;     // fp32 [13]  FPU operand
constexpr uint32_t CB_MSK = 15;    // bf16 [1]
// Static CBs:
constexpr uint32_t CB_CONST = 16;  // bf16 [4]   resident constants (8 KB)
constexpr uint32_t CB_OPD = 17;    // raw [256 B] op descriptor NCRISC -> TRISC (4 slots)
constexpr uint32_t CB_SCR = 18;    // raw [128 KB] NCRISC (0..96 KB) + BRISC (96..128 KB) staging
constexpr uint32_t CB_SYNC = 19;   // raw [5120 B] sync words + local VaeOp[64] table
constexpr uint32_t N_CBS = 20;

constexpr uint32_t W_CAP = 360;            // 720 KB
constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t SCR_BYTES = 131072;     // 128 KB
constexpr uint32_t BRISC_SCR_OFF = 98304;  // 96 KB -> 32 KB private to BRISC
constexpr uint32_t STRIDE = 16;
constexpr uint32_t OPTAB_OFF = 64 * STRIDE;
constexpr uint32_t SYNC_BYTES = OPTAB_OFF + MAX_OPS * sizeof(VaeOp);  // 5120 B

// MidAttn sub-buffer byte offsets inside CB_W's 720 KB (737280 B) backing L1:
constexpr uint32_t MA_Q = 0;                       // 20 * 2048 = 40960
constexpr uint32_t MA_K = MA_Q + 20 * fw::T16;     // 40960 (+40960 = 81920)
constexpr uint32_t MA_SC = MA_K + 20 * fw::T16;    // 81920 (+26624 = 108544)
constexpr uint32_t MA_M = MA_SC + 13 * fw::T16;    // 108544 (+2048 = 110592)
constexpr uint32_t MA_MF = MA_M + 1 * fw::T16;     // 110592 (+4096 = 114688)
constexpr uint32_t MA_PF = MA_MF + 1 * fw::T32;    // 114688 (+53248 = 167936)
constexpr uint32_t MA_MSK = MA_PF + 13 * fw::T32;  // 167936 (+2048 = 169984)
constexpr uint32_t MA_V = MA_MSK + 1 * fw::T16;    // 169984 (+260*2048 = 702464 <= 737280!)

// TRISC OPD word indices:
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_FLAGS = 1;
constexpr uint32_t OD_CIN_T = 2;
constexpr uint32_t OD_CBLK = 3;
constexpr uint32_t OD_NTAPS = 4;
constexpr uint32_t OD_NWORK = 5;   // how many mt items this core runs in this op
constexpr uint32_t OD_INVC = 6;
constexpr uint32_t OD_EPS = 7;
constexpr uint32_t OD_WBASE = 8;   // cbase(CB_W) passed to TRISC for MidAttn cb_point
constexpr uint32_t OD_N = 9;

// ------------------------------------------------------------------ Sync words (at CB_SYNC base)
constexpr uint32_t S_GO = 0;       // hub -> all: barrier release
constexpr uint32_t S_ARR = 1;      // all -> hub: arrival counter
constexpr uint32_t S_NCDONE = 2;   // NCRISC -> BRISC: current op finished
constexpr uint32_t S_BRDONE = 3;   // BRISC -> NCRISC: barrier done
constexpr uint32_t S_SRC_GO = 4;   // hub mcast source word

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
constexpr uint32_t C_BUF0 = 0;     // 0..7: BUF_PIX, B0, B1, B2, B3, QKV, MOUT, VTOK
constexpr uint32_t C_WARENA = 8;   // 8-bank striped bf16 weight arena
constexpr uint32_t C_VEC = 9;      // bias + gamma row-bcast tiles (bf16 TILE_LAYOUT)
constexpr uint32_t C_MSK = 10;     // 1-tile MidAttn col mask (bf16 TILE_LAYOUT)
constexpr uint32_t C_CONST = 11;   // 4 constant tiles (bf16 TILE_LAYOUT)
constexpr uint32_t C_OPTAB = 12;   // VaeOp[MAX_OPS] table (ROW_MAJOR uint32)
constexpr uint32_t N_COMMON = 13;

}  // namespace fv
