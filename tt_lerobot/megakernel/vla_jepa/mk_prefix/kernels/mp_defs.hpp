// SPDX-License-Identifier: Apache-2.0
//
// VLA-JEPA PREFIX megakernel: Qwen3-VL-2B 28-layer LM -> cond [32, 2048] bf16 (pre-final-norm, last 32 rows).
// Upgraded to 8-bank WIDTH_SHARDED bfloat8_b arenas, 54-slot ring, contention-free Row-Hub unicast+relay,
// bfp8 CB_INF/CB_FO, HiFi2/LoFi matmuls with ct_dim=2/4, and layer-27 last-row-tile-only execution.
#pragma once
#include <cstdint>

namespace mpx {

// ---------------------------------------------------------------- model (tiles)
constexpr uint32_t D_T = 64;     // hidden 2048
constexpr uint32_t F_T = 192;    // MLP 6144
constexpr uint32_t HD_T = 4;     // head dim 128
constexpr uint32_t NQH = 16;     // q heads
constexpr uint32_t NKVH = 8;     // kv heads
constexpr uint32_t NHH = 32;     // q | k | v heads (q 0..15, k 16..23, v 24..31)
constexpr uint32_t N_LAYERS = 28;
constexpr uint32_t N_DEEP = 3;   // deepstack adds after layers 0, 1, 2
constexpr uint32_t IMG_T = 4;    // merged image row tiles (128 rows = 2 cameras x 64)
constexpr uint32_t M_MAX = 10;   // row tiles of largest bucket (320)
constexpr uint32_t C_MAX = 12;   // grid columns (12x10 ETH / 11x10 WORKER)
constexpr uint32_t NX_MAX = 6;   // o / down column tiles per column
constexpr uint32_t NF_MAX = 18;  // gate/up f tiles per column
constexpr uint32_t NH_MAX = 3;   // qkv heads per column
constexpr uint32_t GU_BLK = 3;
constexpr uint32_t PAGE_TILES = 8;
constexpr uint32_t GAM_PER_LAYER = 136;  // g1(64) | g2(64) | gq(4) | gk(4)
constexpr uint32_t GAM_G1 = 0;
constexpr uint32_t GAM_G2 = 64;
constexpr uint32_t GAM_GQ = 128;
constexpr uint32_t GAM_GK = 132;

// ---------------------------------------------------------------- circular buffers
constexpr uint32_t CB_W = 0;
constexpr uint32_t CB_INX = 1;
constexpr uint32_t CB_INA = 2;
constexpr uint32_t CB_DP = 3;
constexpr uint32_t CB_INF = 4;
constexpr uint32_t CB_AKV = 5;
constexpr uint32_t CB_A32 = 6;
constexpr uint32_t CB_AP = 7;
constexpr uint32_t CB_X = 8;
constexpr uint32_t CB_STAT = 9;
constexpr uint32_t CB_STO = 10;
constexpr uint32_t CB_SQ = 11;
constexpr uint32_t CB_ACC = 12;
constexpr uint32_t CB_OUT = 13;
constexpr uint32_t CB_G = 14;
constexpr uint32_t CB_TAB = 15;
constexpr uint32_t CB_CONST = 16;
constexpr uint32_t CB_M = 17;
constexpr uint32_t CB_MF = 18;
constexpr uint32_t CB_SYNC = 19;
constexpr uint32_t CB_O32 = 20;
constexpr uint32_t CB_S16 = 21;
constexpr uint32_t CB_RS = 22;
constexpr uint32_t CB_KK = 23;
constexpr uint32_t CB_VV = 24;
constexpr uint32_t CB_FO = 25;
constexpr uint32_t GU_BLKS = 6;
constexpr uint32_t STAGE_PAGE = 8192;

constexpr uint32_t OUT_CAP = 8;
constexpr uint32_t INF_CAP = 256;   // 256 bfp8 tiles = 278,528 B (exact lcm of 1088, 2048, 4096!)
constexpr uint32_t AKV_CAP = 136;   // 136 bf16 tiles = 278,528 B
constexpr uint32_t A32_CAP = 68;    // 68 fp32 tiles = 278,528 B (>= AP_P + M_MAX = 68!)
constexpr uint32_t KV_TILES = 40;
constexpr uint32_t AKV_Q = 80;
constexpr uint32_t AKV_MSK = 84;
constexpr uint32_t A32_S = 48;
constexpr uint32_t AP_P = 58;
constexpr uint32_t DP_TEXT = 0;
constexpr uint32_t DP_P = 8;
constexpr uint32_t DP_IMG = 12;
constexpr uint32_t C_ONES = 0;
constexpr uint32_t C_IDENT = 1;
constexpr uint32_t N_CONST = 2;
constexpr uint32_t IMG_BANDS = 5;   // rows 4..67 & 70..133 sit strictly inside row tiles 0..4!
constexpr uint32_t ATT_CHUNK = 6;

// ---------------------------------------------------------------- sync words
constexpr uint32_t SYNC_STRIDE = 16;
constexpr uint32_t W_GO = 0;
constexpr uint32_t W_QKV = 1;
constexpr uint32_t W_QCNT = 2;
constexpr uint32_t W_WVAL = 3;
constexpr uint32_t W_CRED = 4;
constexpr uint32_t W_ST = 16;
constexpr uint32_t W_IX = 28;
constexpr uint32_t W_IF = 40;
constexpr uint32_t W_IA = 52;
constexpr uint32_t W_SRC = 68;
constexpr uint32_t SRC_ST = 0;
constexpr uint32_t SRC_IX = 1;
constexpr uint32_t SRC_IF = 2;
constexpr uint32_t SRC_IA = 3;
constexpr uint32_t SRC_QKV = 4;
constexpr uint32_t SRC_WV = 5;
constexpr uint32_t W_DBG = 76;
constexpr uint32_t W_SRCV = 80;
constexpr uint32_t N_SRCV = 8;
constexpr uint32_t W_KVK = 88;
constexpr uint32_t W_KVV = 89;
constexpr uint32_t W_SRCKV = 90;
constexpr uint32_t W_GCNT = 92;
constexpr uint32_t W_ST_DONE = 93;
constexpr uint32_t W_IX_DONE = 94;
constexpr uint32_t W_IA_DONE = 95;
constexpr uint32_t W_IF_DONE = 96;
constexpr uint32_t W_SRCU = 97;
constexpr uint32_t N_SYNC = 100;
constexpr uint32_t SYNC_PROF = 1664;
constexpr uint32_t PROF_WORDS = 256;
constexpr uint32_t SYNC_BYTES = 2688;

// ---------------------------------------------------------------- roles
constexpr uint32_t R_BAND = 1;
constexpr uint32_t R_FEED = 2;
constexpr uint32_t R_HUB = 4;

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
constexpr uint32_t A_LPAD = 10;
constexpr uint32_t A_NIT = 11;
constexpr uint32_t A_IT0 = 12;
constexpr uint32_t A_IT1 = 13;
constexpr uint32_t A_FX = 14;
constexpr uint32_t A_FY = 15;
constexpr uint32_t A_COLY0 = 16;
constexpr uint32_t A_COLY1 = 17;
constexpr uint32_t A_ROWX0 = 18;
constexpr uint32_t A_ROWX1 = 19;
constexpr uint32_t A_NOCY0 = 20;  // 20..29
constexpr uint32_t A_NP = 30;
constexpr uint32_t A_P0 = 31;
constexpr uint32_t A_IT27 = 32;   // layer-27 item (h * 16 + (M - 1)) + 1, 0 = none
constexpr uint32_t A_GRP = 33;
constexpr uint32_t A_KVR = 34;
constexpr uint32_t A_GX0 = 35;
constexpr uint32_t A_GY0 = 36;
constexpr uint32_t A_GX1 = 37;
constexpr uint32_t A_GY1 = 38;
constexpr uint32_t A_GN = 39;
constexpr uint32_t A_V0 = 40;
constexpr uint32_t A_NV = 41;
constexpr uint32_t A_GCNT = 42;
constexpr uint32_t A_SKIP27 = 43; // o + gate/up + down weight tiles skipped on non-final bands at layer 27
constexpr uint32_t N_RT_ARGS = 44;

// ---------------------------------------------------------------- common runtime args
constexpr uint32_t C_ALL_X0 = 0;
constexpr uint32_t C_ALL_Y0 = 1;
constexpr uint32_t C_ALL_X1 = 2;
constexpr uint32_t C_ALL_Y1 = 3;
constexpr uint32_t C_N_ALL = 4;
constexpr uint32_t C_HUB_X = 5;
constexpr uint32_t C_HUB_Y = 6;
constexpr uint32_t C_NL = 7;
constexpr uint32_t C_DUMP = 8;
constexpr uint32_t C_EPS = 9;
constexpr uint32_t C_INV_D = 10;
constexpr uint32_t C_INV_HD = 11;
constexpr uint32_t C_STAGE = 12;
constexpr uint32_t C_TEXT = 13;
constexpr uint32_t C_IMG = 14;
constexpr uint32_t C_DEEP0 = 15;  // 15..17
constexpr uint32_t C_PLACE = 18;
constexpr uint32_t C_MASK = 19;
constexpr uint32_t C_ROPE = 20;
constexpr uint32_t C_GAM = 21;
constexpr uint32_t C_CONST = 22;
constexpr uint32_t C_COND = 23;   // bf16 [32, 2048] TILE output (last 32 rows of layer 27, pre-final-norm)
constexpr uint32_t C_XDUMP = 24;
constexpr uint32_t C_PROF = 25;
constexpr uint32_t C_NBAND = 26;
constexpr uint32_t C_ARENA0 = 27; // 27..54: 28 layer weight arenas
constexpr uint32_t C_RECT0 = 55;  // 55..94: 8 kv group rectangles x 5
constexpr uint32_t N_COMMON_ARGS = 95;

// ---------------------------------------------------------------- compile-time args
constexpr uint32_t CT_M = 0;
constexpr uint32_t CT_C = 1;
constexpr uint32_t CT_SLOTS = 2;
constexpr uint32_t CT_ACC0 = 3;

}  // namespace mpx
