// SPDX-License-Identifier: Apache-2.0
//
// Stage 0 (C3E_VAE_ENC) persistent megakernel — Row-Aligned TILE_LAYOUT + Associative FPU Shift
// + 8-Bank Parallel bfp8 Weight Multicast + 4-Row Rolling L1 Ring + Pure-FPU AvgDown3D
// + Fused QuantConv/Std + Direct In-Place Merge into x_vid[0..49] for Cosmos3-Edge (192x320 -> 10x20x48)!
#pragma once
#include <cstdint>
#include "c3e_common.hpp"

#ifndef C3E_NCOL
#define C3E_NCOL 11
#endif

namespace cv {

constexpr uint32_t NCOL = C3E_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "C3E_VAE_ENC runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ Op kinds
constexpr uint32_t OP_DONE       = 0;
constexpr uint32_t OP_CONV       = 1;
constexpr uint32_t OP_RMS        = 2;
constexpr uint32_t OP_AVGDOWN    = 3;
constexpr uint32_t OP_MID_ATTN   = 4;  // Single-head 12x20 (240-tok) SDPA
constexpr uint32_t OP_QUANT      = 5;  // Fused quant_conv(96->48) + standardize -> BUF_LAT [10*32, 64] fp32
constexpr uint32_t OP_PATCH_XVID = 6;  // Pack 50 clean 2x2 patches from BUF_LAT into BUF_XVID[0..49] in-place

constexpr uint32_t CF_3X3_S1   = 0;
constexpr uint32_t CF_3X3_S2   = 1;
constexpr uint32_t CF_1X1      = 2;
constexpr uint32_t CF_MODE_MASK = 3;
constexpr uint32_t CF_ADD_RES  = 4;

// Buffer IDs (indices into common runtime args C_BUF0 .. C_BUF8)
constexpr uint32_t BUF_PIX  = 0;  // [480*32, 32]   bf16 (96x160 patchified input)
constexpr uint32_t BUF_B0   = 1;  // [480*32, 160]  bf16 scratch (2400 tiles = 4.92 MB)
constexpr uint32_t BUF_B1   = 2;
constexpr uint32_t BUF_B2   = 3;
constexpr uint32_t BUF_B3   = 4;
constexpr uint32_t BUF_QKV  = 5;  // [12*32, 1920]  bf16
constexpr uint32_t BUF_MOUT = 6;  // [12*32, 640]   bf16
constexpr uint32_t BUF_LAT  = 7;  // [10*32, 64]    fp32 (normalized [1, 48, 1, 10, 20])
constexpr uint32_t BUF_XVID = 8;  // [8*32, 192]    fp32 (gen_shared.x_vid)

// Extended VAE constant tiles in CB_CONST (20 bf16 tiles = 40 KB)
constexpr uint32_t VC_ONES   = 0;
constexpr uint32_t VC_IDENT  = 1;
constexpr uint32_t VC_ZERO   = 2;
constexpr uint32_t VC_E0     = 3;
constexpr uint32_t VC_S_DN   = 4;
constexpr uint32_t VC_S_UP   = 5;
constexpr uint32_t VC_E_0_31 = 6;
constexpr uint32_t VC_E_31_0 = 7;
constexpr uint32_t VC_D_EV0  = 8;
constexpr uint32_t VC_D_EV1  = 9;
constexpr uint32_t VC_D_OD0  = 10;
constexpr uint32_t VC_D_OD1  = 11;
constexpr uint32_t VC_D2_A   = 12;
constexpr uint32_t VC_D2_B   = 13;
constexpr uint32_t VC_AVG0   = 14;
constexpr uint32_t VC_AVG1   = 15;
constexpr uint32_t VC_M16    = 16;  // rows 0..15 = 1 (W=80)
constexpr uint32_t VC_M8     = 17;  // rows 0..7  = 1 (W=40)
constexpr uint32_t VC_M20    = 18;  // rows 0..19 = 1 (W=20)
constexpr uint32_t VC_MSK20  = 19;  // cols 0..19 = 0, 20..31 = -1e4 (MidAttn 12x20)
constexpr uint32_t VC_N      = 20;

struct VaeOp {
    uint32_t kind;
    uint32_t flags;
    uint32_t src_buf;
    uint32_t dst_buf;
    uint32_t res_buf;
    uint32_t h_in;
    uint32_t w_in_t;
    uint32_t c_in_t;
    uint32_t h_out;
    uint32_t w_out_t;
    uint32_t c_out_t;
    uint32_t c_blk;
    uint32_t w_off;
    uint32_t vec_off;
    uint32_t aux0;
    uint32_t aux1;
};
static_assert(sizeof(VaeOp) == 64, "VaeOp must be 64 bytes");
constexpr uint32_t MAX_OPS = 64;

// ------------------------------------------------------------------ Circular Buffers (0..21)
constexpr uint32_t CB_IN0    = 0;
constexpr uint32_t CB_W      = 1;
constexpr uint32_t CB_BIAS   = 2;
constexpr uint32_t CB_RES    = 3;
constexpr uint32_t CB_OUT    = 4;
constexpr uint32_t CB_GAM    = 5;
constexpr uint32_t CB_SQ     = 6;
constexpr uint32_t CB_RSTD   = 7;   // UnpackToDestFp32
constexpr uint32_t CB_ACC    = 8;
constexpr uint32_t CB_Q      = 9;
constexpr uint32_t CB_K      = 10;
constexpr uint32_t CB_V      = 11;
constexpr uint32_t CB_SC     = 12;
constexpr uint32_t CB_M      = 13;
constexpr uint32_t CB_MF     = 14;  // UnpackToDestFp32
constexpr uint32_t CB_PF     = 15;
constexpr uint32_t CB_OUT32  = 16;  // fp32 output for OP_QUANT
constexpr uint32_t CB_ARENA  = 17;  // 974,848 B
constexpr uint32_t CB_CONST  = 18;  // bf16 [20]
constexpr uint32_t CB_OPD    = 19;  // raw [256 B] x 4
constexpr uint32_t CB_ROWRDY = 20;  // raw [16 B] x 4
constexpr uint32_t CB_SYNC   = 21;  // raw [5120 B]

constexpr uint32_t ARENA_BYTES = 14 * 69632;  // 974,848 B
constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t STRIDE = 16;
constexpr uint32_t OPTAB_OFF = 64 * STRIDE;
constexpr uint32_t SYNC_BYTES = OPTAB_OFF + MAX_OPS * sizeof(VaeOp);

// ------------------------------------------------------------------ Arena layouts (all <= 974,848 B!)
constexpr uint32_t CV_W    = 0;       // <= 360 * 1088 = 391,680
constexpr uint32_t CV_IN0  = 393216;  // <= 160 * 2048 = 327,680
constexpr uint32_t CV_ACC  = 720896;  // <= 24  * 4096 =  98,304
constexpr uint32_t CV_BIAS = 819200;  // <= 6   * 2048 =  12,288
constexpr uint32_t CV_RES  = 831488;  // <= 28  * 2048 =  57,344
constexpr uint32_t CV_OUT  = 888832;  // <= 28  * 2048 =  57,344

constexpr uint32_t RM_GAM  = 0;
constexpr uint32_t RM_IN0  = 40960;
constexpr uint32_t RM_SQ   = 122880;
constexpr uint32_t RM_RSTD = 126976;
constexpr uint32_t RM_OUT  = 131072;

constexpr uint32_t AD_IN0  = 0;
constexpr uint32_t AD_RES  = 16384;
constexpr uint32_t AD_AVG  = 24576;
constexpr uint32_t AD_OUT  = 26624;

// MidAttn (12 rows x 20 D-tiles):
constexpr uint32_t MA_H   = 12;
constexpr uint32_t MA_Q   = 0;                        // 20 * 2048 = 40,960
constexpr uint32_t MA_K   = MA_Q  + 20 * c3e::T16;    // 40,960 (+81,920 = 122,880)
constexpr uint32_t MA_SC  = MA_K  + 40 * c3e::T16;    // 122,880 (+24,576 = 147,456)
constexpr uint32_t MA_M   = MA_SC + 12 * c3e::T16;    // 147,456 (+2,048 = 149,504)
constexpr uint32_t MA_MF  = MA_M  + 1  * c3e::T16;    // 149,504 (+4,096 = 153,600)
constexpr uint32_t MA_PF  = MA_MF + 1  * c3e::T32;    // 153,600 (+49,152 = 202,752)
constexpr uint32_t MA_V   = MA_PF + 12 * c3e::T32;    // 202,752 (+491,520 = 694,272)
constexpr uint32_t MA_OUT = MA_V  + 240 * c3e::T16;   // 694,272 (+40,960 = 735,232 <= 974,848!)

// OP_QUANT (3 bf16 in + 6 bf16 w + 2 bf16 bias + 2 fp32 out):
constexpr uint32_t QN_IN0   = 0;      // 3 * 2048 = 6,144
constexpr uint32_t QN_W     = 8192;   // 6 * 2048 = 12,288
constexpr uint32_t QN_BIAS  = 20480;  // 2 * 2048 = 4,096
constexpr uint32_t QN_OUT32 = 24576;  // 2 * 4096 = 8,192

// OP_PATCH_XVID (20 fp32 lat tiles = 81,920 B + 6 fp32 xvid tiles = 24,576 B):
constexpr uint32_t PX_LAT  = 0;       // 20 * 4096 = 81,920
constexpr uint32_t PX_XVID = 81920;   // 6  * 4096 = 24,576

// TRISC OPD word indices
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

// Sync words
constexpr uint32_t S_GO     = 0;
constexpr uint32_t S_ARR    = 1;
constexpr uint32_t S_NCDONE = 2;
constexpr uint32_t S_BRDONE = 3;
constexpr uint32_t S_SRC_GO = 4;
constexpr uint32_t S_SRC_WM = 5;
constexpr uint32_t S_WM0    = 8;  // 8..15

constexpr uint32_t CT_NOPS = 0;
constexpr uint32_t CT_ACC  = 1;

constexpr uint32_t R_X     = 0;
constexpr uint32_t R_Y     = 1;
constexpr uint32_t R_LIN   = 2;
constexpr uint32_t R_HUBX  = 3;
constexpr uint32_t R_HUBY  = 4;
constexpr uint32_t R_GX0   = 5;
constexpr uint32_t R_GY0   = 6;
constexpr uint32_t R_GX1   = 7;
constexpr uint32_t R_GY1   = 8;
constexpr uint32_t R_NOCY0 = 9;

constexpr uint32_t C_BUF0   = 0;   // 0..8: PIX, B0, B1, B2, B3, QKV, MOUT, LAT, XVID
constexpr uint32_t C_WARENA = 9;
constexpr uint32_t C_VEC    = 10;
constexpr uint32_t C_CONST  = 11;
constexpr uint32_t C_OPTAB  = 12;

}  // namespace cv
