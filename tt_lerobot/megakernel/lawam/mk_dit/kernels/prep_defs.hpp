// SPDX-License-Identifier: Apache-2.0
//
// LaWAM DIT_PREP megakernel: enc_vlm (2048->768 + LN) + 4 VLM cross K/V + 4 Image cross K/V.
// Runs ONCE per call on all gx x 10 cores (feeder y=0 multicasts weights down rows 1..9).
// Writes head-contiguous kv_vlm and kv_img buffers directly consumed by mk_dit_loop.
#pragma once
#include <cstdint>

namespace dpx {

constexpr uint32_t VLM_T = 64;    // 2048 in tiles
constexpr uint32_t VIS_T = 24;    // 768 in tiles
constexpr uint32_t KV_T = 64;     // [K(32) | V(32)] = 16 heads x 2 d-tiles x 2
constexpr uint32_t NHEAD = 16;
constexpr uint32_t HD_T = 2;
constexpr uint32_t N_VLM_BLK = 4; // blocks 0, 4, 8, 12
constexpr uint32_t N_IMG_BLK = 4; // blocks 2, 6, 10, 14
constexpr uint32_t GY = 10;       // 10 grid rows
constexpr uint32_t IMG_M = 16;    // 512 image tokens (256 h_t + 256 h_t1_pred)
constexpr uint32_t C_MAX = 12;
constexpr uint32_t NY_MAX = 3;    // VIS_T / C <= 3
constexpr uint32_t NKV_MAX = 6;   // KV_T / C <= 6
constexpr uint32_t KV_SB = 3;     // sub-block size for 2-row Image K/V (3 * 2 = 6 DST slots)
constexpr uint32_t PAGE_TILES = 8;
constexpr uint32_t OUT_CAP = 8;

// ---------------------------------------------------------------- circular buffers
constexpr uint32_t CB_W = 0;      // bf16 weight ring
constexpr uint32_t CB_HVLM = 1;   // bf16 [64] h_vlm row tile
constexpr uint32_t CB_CV = 2;     // bf16 [48] cond_vlm [24] (Phase A) or 2 image row tiles [2*24] (Phase B)
constexpr uint32_t CB_X = 3;      // fp32 [3] enc_vlm pre-LN output (UnpackToDestFp32)
constexpr uint32_t CB_STAT = 4;   // fp32 [12] row stats landing
constexpr uint32_t CB_SUM = 5;    // fp32 [2] S0 | Q0
constexpr uint32_t CB_STO = 6;    // fp32 [1] partial stats
constexpr uint32_t CB_TOT = 7;    // fp32 [1] total stats
constexpr uint32_t CB_MU = 8;     // fp32 [2] mu(0), rstd(1) (UnpackToDestFp32)
constexpr uint32_t CB_LN = 9;     // fp32 [6] enc_vlm LN gamma(0..2) | beta(3..5) (UnpackToDestFp32)
constexpr uint32_t CB_OUT = 10;   // bf16 [OUT_CAP] TRISC -> BRISC
constexpr uint32_t CB_CONST = 11; // bf16 [N_CONST] constants
constexpr uint32_t CB_SYNC = 12;  // raw sync words

constexpr uint32_t C_IDENT = 0;
constexpr uint32_t C_E0 = 1;
constexpr uint32_t C_L0 = 2;
constexpr uint32_t C_L1 = 3;
constexpr uint32_t C_B0 = 4;      // 1/768 in row 0
constexpr uint32_t C_B1 = 5;      // 1/768 in row 8
constexpr uint32_t N_CONST = 6;

// ---------------------------------------------------------------- sync words
constexpr uint32_t SYNC_STRIDE = 16;
constexpr uint32_t W_WVAL = 0;
constexpr uint32_t W_CRED = 1;    // 1 + y, y < 10 -> 1..10
constexpr uint32_t W_ST = 12;     // 12..23
constexpr uint32_t W_CV = 24;     // 24..35
constexpr uint32_t W_SRC = 36;    // 36..39
constexpr uint32_t SRC_ST = 0;
constexpr uint32_t SRC_CV = 1;
constexpr uint32_t W_SRCV = 40;   // 40..47
constexpr uint32_t N_SRCV = 8;
constexpr uint32_t N_SYNC = 48;
constexpr uint32_t SYNC_BYTES = 1024;

// ---------------------------------------------------------------- roles
constexpr uint32_t R_FEED = 1;
constexpr uint32_t R_HUB = 2;

// ---------------------------------------------------------------- per-core runtime args
constexpr uint32_t A_ROLE = 0;
constexpr uint32_t A_X = 1;
constexpr uint32_t A_Y = 2;
constexpr uint32_t A_Y0 = 3;      // cond_vlm slice (VIS_T = 24)
constexpr uint32_t A_NY = 4;
constexpr uint32_t A_KV0 = 5;     // K|V slice (KV_T = 64)
constexpr uint32_t A_NKV = 6;
constexpr uint32_t A_FX = 7;
constexpr uint32_t A_FY = 8;
constexpr uint32_t A_COLY0 = 9;
constexpr uint32_t A_COLY1 = 10;
constexpr uint32_t A_ROWX0 = 11;
constexpr uint32_t A_ROWX1 = 12;
constexpr uint32_t A_NOCY = 13;   // NoC y of this row
constexpr uint32_t A_P0 = 14;     // column's first page in weight arena
constexpr uint32_t A_NP = 15;     // total pages for this column
constexpr uint32_t A_PAD = 16;    // trailing pad tiles
constexpr uint32_t N_RT_ARGS = 17;

// ---------------------------------------------------------------- common runtime args
constexpr uint32_t C_ALL_X0 = 0;
constexpr uint32_t C_ALL_Y0 = 1;
constexpr uint32_t C_ALL_X1 = 2;
constexpr uint32_t C_ALL_Y1 = 3;
constexpr uint32_t C_N_ALL = 4;
constexpr uint32_t C_HUB_X = 5;
constexpr uint32_t C_HUB_Y = 6;
constexpr uint32_t C_VLM_M = 7;   // S_b // 32 (7..10)
constexpr uint32_t C_EPS = 8;     // 1e-5
constexpr uint32_t C_ARENA = 9;   // single weight arena (enc_vlm | 4 VLM K/V | 4 IMG K/V)
constexpr uint32_t C_CONST = 10;
constexpr uint32_t C_LN = 11;     // fp32 [48, 32] gamma(0..23) | beta(24..47)
constexpr uint32_t C_HVLM = 12;   // bf16 [S_b, 2048]
constexpr uint32_t C_HT = 13;     // bf16 [256, 768]
constexpr uint32_t C_HT1 = 14;    // bf16 [256, 768]
constexpr uint32_t C_KVVLM = 15;  // bf16 [4*16*2*vlm_m*2, 1024] tile pages (row-major page = 2 KB tile)
constexpr uint32_t C_KVIMG = 16;  // bf16 [4*16*2*16*2, 1024] tile pages
constexpr uint32_t N_COMMON_ARGS = 17;

// ---------------------------------------------------------------- compile-time args
constexpr uint32_t CT_C = 0;
constexpr uint32_t CT_SLOTS = 1;
constexpr uint32_t CT_ACC0 = 2;

}  // namespace dpx
