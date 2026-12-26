// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (LBV2_VISION) persistent megakernel constants:
//   24-layer Qwen3-VL-4B Vision Tower (D=1024, F=4096, 16 heads, HD=64, 256x256 -> 256 patches/cam)
//   + 3 DeepStack mergers (after blocks 5, 11, 17 -> out=2560, MN_T=80)
//   + Final PatchMerger (after block 23 -> out=2560, MN_T=80).
//   Supports cams=2 (cameras 0+1, out_row0=0) and cams=1 (camera 2, pix_row0=16, out_row0=4)
//   writing directly into unified [192, 2560] img / deep0..2 bf16 TILE tensors!
#pragma once
#include <cstdint>

namespace lvx {

// ---------------------------------------------------------------- model (tiles)
constexpr uint32_t D_T = 32;        // hidden 1024
constexpr uint32_t F_T = 128;       // MLP 4096
constexpr uint32_t HD_T = 2;        // head dim 64
constexpr uint32_t NHEAD = 16;      // heads
constexpr uint32_t NHU = 48;        // q(0..15) | k(16..31) | v(32..47)
constexpr uint32_t N_BLOCKS = 24;
constexpr uint32_t PE_T = 24;       // folded single-frame patch K (768)
constexpr uint32_t RB = 2;          // row tiles per band (cams=2)
constexpr uint32_t NB = 8;          // bands (grid rows 0..7)
constexpr uint32_t MT = 16;         // row tiles (cams=2)
constexpr uint32_t CAM_T = 8;       // row tiles per camera (256 patches)
constexpr uint32_t N_MRG = 4;       // 3 deepstack (5, 11, 17) + final (23)
constexpr uint32_t MK_T = 128;      // merger K (4096)
constexpr uint32_t MN_T = 80;       // merger fc2 N (2560 = 80 tiles!)
constexpr uint32_t MM_T = 4;        // merged row tiles (cams=2: 128 tokens)
constexpr uint32_t C_MAX = 12;      // max grid columns
constexpr uint32_t NX_MAX = 3;      // max proj / fc2 col tiles per column
constexpr uint32_t NF_MAX = 12;     // max fc1 / merger-fc1 f tiles per column
constexpr uint32_t NH_MAX = 6;      // max qkv head units per column
constexpr uint32_t NM_MAX = 8;      // max merger-fc2 col tiles per column (80/11 -> max 8!)
constexpr uint32_t FB = 3;          // f tiles per fc1 DST block
constexpr uint32_t FB_BLKS = 4;     // fc1 blocks per op
constexpr uint32_t MFB = 6;         // f tiles per merger-fc1 DST block
constexpr uint32_t MFB_BLKS = 2;    // merger-fc1 blocks per op
constexpr uint32_t PAGE_TILES = 8;  // one weight page = 8 bfp8 tiles
constexpr uint32_t RB_1 = 1;        // cams=1: row tiles per band
constexpr uint32_t MT_1 = 8;        // cams=1: row tiles
constexpr uint32_t MM_T_1 = 2;      // cams=1: merged row tiles (64 tokens)
constexpr uint32_t INF_CAP = 384;   // 384 bfp8 = 417,792 B = 204 bf16
constexpr uint32_t INA_CAP = 204;   // 204 bf16 = 417,792 B
constexpr uint32_t MRG_F_OFF = 256; // merger f at [256..383] bfp8 (disjoint from CB_INA[0..127]!)
constexpr uint32_t FO_CAP = 6;      // CB_FO capacity

// ---------------------------------------------------------------- circular buffers
constexpr uint32_t CB_W = 0;
constexpr uint32_t CB_INX = 1;
constexpr uint32_t CB_INF = 2;
constexpr uint32_t CB_INA = 3;
constexpr uint32_t CB_PIX = 4;
constexpr uint32_t CB_X = 5;
constexpr uint32_t CB_STAT = 6;
constexpr uint32_t CB_SUM = 7;
constexpr uint32_t CB_STO = 8;
constexpr uint32_t CB_TOT = 9;
constexpr uint32_t CB_MU = 10;
constexpr uint32_t CB_MU32 = 11;
constexpr uint32_t CB_EXT = 12;
constexpr uint32_t CB_N = 13;
constexpr uint32_t CB_TAB = 14;
constexpr uint32_t CB_OUT = 15;
constexpr uint32_t CB_FO = 16;
constexpr uint32_t CB_CONST = 17;
constexpr uint32_t CB_KK = 18;
constexpr uint32_t CB_VV = 19;
constexpr uint32_t CB_AQ = 20;
constexpr uint32_t CB_A32 = 21;
constexpr uint32_t CB_AP = 22;
constexpr uint32_t CB_S16 = 23;
constexpr uint32_t CB_M = 24;
constexpr uint32_t CB_MF = 25;
constexpr uint32_t CB_SYNC = 26;
constexpr uint32_t CB_O32 = 27;
constexpr uint32_t CB_PB = 28;
constexpr uint32_t OUT_CAP = 12;    // >= NM_MAX (8) & >= 2*3 (6)!
constexpr uint32_t A32_P = 8;
constexpr uint32_t MU_MU = 0;
constexpr uint32_t MU_RS = 4;
constexpr uint32_t MU_SD = 6;
constexpr uint32_t MU_NM = 8;
constexpr uint32_t N_MU = 12;

// constants (CB_CONST tile index)
constexpr uint32_t C_ONES = 0;
constexpr uint32_t C_IDENT = 1;
constexpr uint32_t C_E0 = 2;
constexpr uint32_t C_L0 = 3;
constexpr uint32_t C_B0 = 7;
constexpr uint32_t C_DM = 11;
constexpr uint32_t C_DS = 12;
constexpr uint32_t C_G4 = 13;
constexpr uint32_t C_SEL = 14;
constexpr uint32_t N_CONST = 30;

// ---------------------------------------------------------------- sync words
constexpr uint32_t SYNC_STRIDE = 16;
constexpr uint32_t W_GO = 0;
constexpr uint32_t W_QKV = 1;
constexpr uint32_t W_QCNT = 2;
constexpr uint32_t W_WVAL = 3;
constexpr uint32_t W_CRED = 4;
constexpr uint32_t W_MRG = 12;
constexpr uint32_t W_MCNT = 13;
constexpr uint32_t W_KVK = 14;
constexpr uint32_t W_KVV = 15;
constexpr uint32_t W_ST = 16;
constexpr uint32_t W_IX = 28;
constexpr uint32_t W_IF = 40;
constexpr uint32_t W_IA = 52;
constexpr uint32_t W_SRC = 84;
constexpr uint32_t SRC_ST = 0;
constexpr uint32_t SRC_IX = 1;
constexpr uint32_t SRC_IF = 2;
constexpr uint32_t SRC_IA = 3;
constexpr uint32_t SRC_QKV = 4;
constexpr uint32_t SRC_MRG = 5;
constexpr uint32_t SRC_KV = 6;
constexpr uint32_t W_DBG = 92;
constexpr uint32_t W_SRCV = 96;
constexpr uint32_t N_SRCV = 8;
constexpr uint32_t W_MX = 104;
constexpr uint32_t W_SRCX = 116;
constexpr uint32_t W_IA_DONE = 117;
constexpr uint32_t W_ST_DONE = 118;
constexpr uint32_t W_IX_DONE = 119;
constexpr uint32_t W_IF_DONE = 120;
constexpr uint32_t W_SRCU = 121;
constexpr uint32_t W_MX_DONE = 122;
constexpr uint32_t N_SYNC = 124;
constexpr uint32_t SYNC_BYTES = 2048;

// ---------------------------------------------------------------- roles
constexpr uint32_t R_BAND = 1;
constexpr uint32_t R_FEED = 2;
constexpr uint32_t R_HUB = 4;
constexpr uint32_t R_MRG = 8;
constexpr uint32_t R_KVR = 16;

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
constexpr uint32_t A_M0 = 10;
constexpr uint32_t A_NM = 11;
constexpr uint32_t A_BPAD = 12;
constexpr uint32_t A_MPAD = 13;
constexpr uint32_t A_NIT = 14;
constexpr uint32_t A_IT0 = 15;
constexpr uint32_t A_PAIR = 18;
constexpr uint32_t A_SX0 = 19;
constexpr uint32_t A_SY0 = 20;
constexpr uint32_t A_SX1 = 21;
constexpr uint32_t A_SY1 = 22;
constexpr uint32_t A_SN = 23;
constexpr uint32_t A_FX = 24;
constexpr uint32_t A_FY = 25;
constexpr uint32_t A_COLY0 = 26;
constexpr uint32_t A_COLY1 = 27;
constexpr uint32_t A_ROWX0 = 28;
constexpr uint32_t A_ROWX1 = 29;
constexpr uint32_t A_NOCY0 = 30;
constexpr uint32_t A_P0B = 38;
constexpr uint32_t A_NPB = 39;
constexpr uint32_t A_P0M = 40;
constexpr uint32_t A_NPM = 41;
constexpr uint32_t A_P0E = 42;
constexpr uint32_t A_NPE = 43;
constexpr uint32_t A_STRY0 = 44;
constexpr uint32_t N_RT_ARGS = 48;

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
constexpr uint32_t C_PIX = 10;
constexpr uint32_t C_POSB = 11;
constexpr uint32_t C_ROPE = 12;
constexpr uint32_t C_CONST = 13;
constexpr uint32_t C_MSTAGE = 14;
constexpr uint32_t C_IMG = 15;
constexpr uint32_t C_DEEP0 = 16;   // 16..18 deepstack outputs
constexpr uint32_t C_NBAND = 19;
constexpr uint32_t C_PIX_ROW0 = 20;  // input patch row tile offset (0 for cam 0+1, 16 for cam 2)
constexpr uint32_t C_OUT_ROW0 = 21;  // output merged row tile offset (0 for cam 0+1, 4 for cam 2)
constexpr uint32_t C_PARENA = 22;
constexpr uint32_t C_BARENA0 = 23;   // 23..46: 24 block arenas
constexpr uint32_t C_MARENA0 = 47;   // 47..50: 4 merger arenas
constexpr uint32_t N_COMMON_ARGS = 51;

// ---------------------------------------------------------------- compile-time args
constexpr uint32_t CT_C = 0;
constexpr uint32_t CT_SLOTS = 1;
constexpr uint32_t CT_ACC0 = 2;

#ifdef LV_CAM1
constexpr uint32_t RBK = RB_1;
constexpr uint32_t MTK = MT_1;
constexpr uint32_t MMK = MM_T_1;
#else
constexpr uint32_t RBK = RB;
constexpr uint32_t MTK = MT;
constexpr uint32_t MMK = MM_T;
#endif
static_assert(RB * F_T <= INF_CAP && RB * FB <= FO_CAP && MFB == FO_CAP && NM_MAX <= OUT_CAP, "vision invariants");

}  // namespace lvx
