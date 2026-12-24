// SPDX-License-Identifier: Apache-2.0
//
// LaWAM DINOV3 megakernel: 11-layer DINOv3 ViT-B/16 (layers 0..10 for n=-2) + final affine-free LN -> h_t [256, 768].
// Permuted token layout: rows 0..255 = 256 patches (bands 0..7), rows 256..260 = cls + 4 registers (band 8),
// rows 261..287 = masked padding. 1 row tile per band (NB = 9 grid rows 0..8), 12 disjoint attention rectangles.
#pragma once
#include <cstdint>

namespace dvx {

// ---------------------------------------------------------------- model (tiles)
constexpr uint32_t D_T = 24;      // hidden 768
constexpr uint32_t F_T = 96;      // MLP 3072
constexpr uint32_t HD_T = 2;      // head dim 64
constexpr uint32_t NHEAD = 12;    // heads
constexpr uint32_t NHU = 36;      // q(0..11) | k(12..23) | v(24..35)
constexpr uint32_t N_BLOCKS = 11; // layers 0..10 (latent_layer_to_use = -2)
constexpr uint32_t PE_T = 24;     // patch K (3*16*16 = 768)
constexpr uint32_t M = 9;         // 9 row tiles (288 rows: 256 patches + 5 prefix + 27 pad)
constexpr uint32_t PATCH_M = 8;   // bands 0..7 write h_t [256, 768]
constexpr uint32_t C_MAX = 12;
constexpr uint32_t NX_MAX = 3;
constexpr uint32_t NF_MAX = 9;
constexpr uint32_t NH_MAX = 4;
constexpr uint32_t FB = 3;
constexpr uint32_t FB_BLKS = 3;
constexpr uint32_t PAGE_TILES = 8;
constexpr uint32_t OUT_CAP = 6;   // >= max(NX_MAX=3, HD_T=2)
constexpr uint32_t FO_CAP = 3;    // FB
constexpr uint32_t INF_CAP = 128; // bfp8 [128] = 139,264 B = 4 * lcm(1088, 2048) (>= F_T=96!)
constexpr uint32_t INA_CAP = 68;  // bf16 [68] = 139,264 B (CB_INA / CB_PIX view of CB_INF!)

// ---------------------------------------------------------------- circular buffers
constexpr uint32_t CB_W = 0;      // bf16 weight ring
constexpr uint32_t CB_INX = 1;    // bf16 [24] LN input x of the band
constexpr uint32_t CB_INF = 2;    // bf16 [96] fc1 output; aliased by CB_INA (0..23) and CB_PIX (0..23)
constexpr uint32_t CB_INA = 3;    // bf16 view of CB_INF
constexpr uint32_t CB_PIX = 4;    // bf16 view of CB_INF
constexpr uint32_t CB_X = 5;      // fp32 [3] residual slice (UnpackToDestFp32)
constexpr uint32_t CB_STAT = 6;   // fp32 [12] row partial stats landing (FPU operand)
constexpr uint32_t CB_SUM = 7;    // fp32 [2] S0 | Q0 (FPU operand)
constexpr uint32_t CB_STO = 8;    // fp32 [1] this core's packed partial
constexpr uint32_t CB_TOT = 9;    // fp32 [1] row total (FPU operand)
constexpr uint32_t CB_MU = 10;    // fp32 [4] mu(0), E2(1), rstd(2), std(3) (FPU operand)
constexpr uint32_t CB_MU32 = 11;  // fp32 view of CB_MU (UnpackToDestFp32)
constexpr uint32_t CB_EXT = 12;   // bf16 [1] [-mu | std]
constexpr uint32_t CB_TAB = 13;   // fp32 [4] cos0, cos1, sinS0, sinS1 (UnpackToDestFp32)
constexpr uint32_t CB_OUT = 14;   // bf16 [OUT_CAP] TRISC -> BRISC
constexpr uint32_t CB_FO = 15;    // bf16 [FO_CAP] fc1 block output
constexpr uint32_t CB_CONST = 16; // bf16 [N_CONST] constants
constexpr uint32_t CB_KK = 17;    // bf16 [18] K of head (9 * 2)
constexpr uint32_t CB_VV = 18;    // bf16 [18] V of head (9 * 2)
constexpr uint32_t CB_AQ = 19;    // bf16 [4] q double-buffered (2 per item)
constexpr uint32_t CB_A32 = 20;   // fp32 [18] scores / P (0..8 = S, 9..17 = P)
constexpr uint32_t CB_AP = 21;    // fp32 view of CB_A32 (FPU operand)
constexpr uint32_t CB_PB = 22;    // fp32 view of CB_A32 (UnpackToDestFp32): posb [3]
constexpr uint32_t CB_S16 = 23;   // bf16 [9] scores for max
constexpr uint32_t CB_M = 24;     // bf16 [1] row max
constexpr uint32_t CB_MF = 25;    // fp32 [1] row max broadcast (UnpackToDestFp32)
constexpr uint32_t CB_SYNC = 26;  // raw sync words

constexpr uint32_t A32_P = 9;
constexpr uint32_t MU_MU = 0;
constexpr uint32_t MU_E2 = 1;
constexpr uint32_t MU_RS = 2;
constexpr uint32_t MU_SD = 3;
constexpr uint32_t N_MU = 4;

// constants (CB_CONST)
constexpr uint32_t C_ONES = 0;
constexpr uint32_t C_IDENT = 1;
constexpr uint32_t C_E0 = 2;      // ones in col 0
constexpr uint32_t C_L0 = 3;      // ones in cols 0..7
constexpr uint32_t C_L1 = 4;      // ones in cols 8..15
constexpr uint32_t C_B0 = 5;      // 1/768 in row 0
constexpr uint32_t C_B1 = 6;      // 1/768 in row 8
constexpr uint32_t C_DM = 7;      // -1 at (0, 0)
constexpr uint32_t C_DS = 8;      // +1 at (0, 1)
constexpr uint32_t C_MASK8 = 9;   // key tile 8 mask: 0 in cols 0..4, -1e9 in cols 5..31
constexpr uint32_t N_CONST = 10;

// ---------------------------------------------------------------- sync words
constexpr uint32_t SYNC_STRIDE = 16;
constexpr uint32_t W_GO = 0;
constexpr uint32_t W_QKV = 1;
constexpr uint32_t W_QCNT = 2;
constexpr uint32_t W_WVAL = 3;
constexpr uint32_t W_CRED = 4;    // 4 + y, y < 9 -> 4..12
constexpr uint32_t W_KVK = 14;
constexpr uint32_t W_KVV = 15;
constexpr uint32_t W_ST = 16;     // 16..27
constexpr uint32_t W_IX = 28;     // 28..39
constexpr uint32_t W_IF = 40;     // 40..51
constexpr uint32_t W_IA = 52;     // 52..63 (12 heads)
constexpr uint32_t W_SRC = 64;    // 64..71
constexpr uint32_t SRC_ST = 0;
constexpr uint32_t SRC_IX = 1;
constexpr uint32_t SRC_IF = 2;
constexpr uint32_t SRC_IA = 3;
constexpr uint32_t SRC_QKV = 4;
constexpr uint32_t SRC_KV = 5;    // 5, 6
constexpr uint32_t W_SRCV = 72;   // 72..79
constexpr uint32_t N_SRCV = 8;
constexpr uint32_t W_DBG = 80;    // 80..83
constexpr uint32_t W_ST_DONE = 84;
constexpr uint32_t W_IX_DONE = 85;
constexpr uint32_t W_IA_DONE = 86;
constexpr uint32_t W_IF_DONE = 87;
constexpr uint32_t W_SRCU = 88;
constexpr uint32_t N_SYNC = 92;
constexpr uint32_t SYNC_BYTES = 1536;

// ---------------------------------------------------------------- roles
constexpr uint32_t R_BAND = 1;
constexpr uint32_t R_FEED = 2;
constexpr uint32_t R_HUB = 4;
constexpr uint32_t R_KVR = 8;

// ---------------------------------------------------------------- per-core runtime args
constexpr uint32_t A_IDX = 0;
constexpr uint32_t A_ROLE = 1;
constexpr uint32_t A_X = 2;
constexpr uint32_t A_Y = 3;
constexpr uint32_t A_H0 = 4;
constexpr uint32_t A_NH = 5;
constexpr uint32_t A_N0 = 6;
constexpr uint32_t A_NX = 7;
constexpr uint32_t A_F0 = 8;
constexpr uint32_t A_NF = 9;
constexpr uint32_t A_BPAD = 10;
constexpr uint32_t A_NIT = 11;
constexpr uint32_t A_IT0 = 12;    // 12..13: item = h * 16 + r
constexpr uint32_t A_IT1 = 13;
constexpr uint32_t A_HEAD = 14;   // head h of this core's attention rectangle
constexpr uint32_t A_RX0 = 15;    // rectangle NoC min/max & core count
constexpr uint32_t A_RY0 = 16;
constexpr uint32_t A_RX1 = 17;
constexpr uint32_t A_RY1 = 18;
constexpr uint32_t A_RN = 19;
constexpr uint32_t A_FX = 20;
constexpr uint32_t A_FY = 21;
constexpr uint32_t A_COLY0 = 22;
constexpr uint32_t A_COLY1 = 23;
constexpr uint32_t A_ROWX0 = 24;
constexpr uint32_t A_ROWX1 = 25;
constexpr uint32_t A_NOCY0 = 26;  // 26..34 (9 band rows 0..8)
constexpr uint32_t A_P0B = 35;
constexpr uint32_t A_NPB = 36;
constexpr uint32_t A_P0E = 37;
constexpr uint32_t A_NPE = 38;
constexpr uint32_t N_RT_ARGS = 39;

// ---------------------------------------------------------------- common runtime args
constexpr uint32_t C_ALL_X0 = 0;
constexpr uint32_t C_ALL_Y0 = 1;
constexpr uint32_t C_ALL_X1 = 2;
constexpr uint32_t C_ALL_Y1 = 3;
constexpr uint32_t C_N_ALL = 4;
constexpr uint32_t C_HUB_X = 5;
constexpr uint32_t C_HUB_Y = 6;
constexpr uint32_t C_NL = 7;
constexpr uint32_t C_EPS = 8;
constexpr uint32_t C_STAGE = 9;
constexpr uint32_t C_PIX = 10;    // bf16 [288, 768] TILE
constexpr uint32_t C_POSB = 11;   // fp32 [288, 768] TILE
constexpr uint32_t C_ROPE = 12;   // fp32 [288, 128] TILE
constexpr uint32_t C_CONST = 13;  // bf16 constants
constexpr uint32_t C_HT = 14;     // bf16 [256, 768] TILE output h_t
constexpr uint32_t C_NBAND = 15;
constexpr uint32_t C_PARENA = 16;
constexpr uint32_t C_BARENA0 = 17;  // 17..27 (11 block arenas)
constexpr uint32_t N_COMMON_ARGS = 28;

// ---------------------------------------------------------------- compile-time args
constexpr uint32_t CT_C = 0;
constexpr uint32_t CT_SLOTS = 1;
constexpr uint32_t CT_ACC0 = 2;

}  // namespace dvx
