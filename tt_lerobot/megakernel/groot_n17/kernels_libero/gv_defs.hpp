// SPDX-License-Identifier: Apache-2.0
//
// GR00T-N1.7 Stage 1 (GR00T_VISION, libero_sim) megakernel constants shared by all 3 RISCs and host geometry.
// Runs 24-layer Qwen3-VL-2B Vision Tower + 3 DeepStack mergers + Final Merger on
// 2 images x 256 patches = 512 patches (16 row tiles = 8 bands x 2) -> 128 merged tokens (4 row tiles) in ONE pass!
#pragma once
#include <cstdint>

namespace gvx {

// ---------------------------------------------------------------- model (tiles)
constexpr uint32_t D_T = 32;      // hidden 1024
constexpr uint32_t F_T = 128;     // MLP 4096
constexpr uint32_t F_CHUNKS = 2;  // 2 chunks of 64 f-tiles for L1-resident K-chunked FC1->FC2
constexpr uint32_t F_CHUNK = 64;  // 64 f-tiles per chunk
constexpr uint32_t HD_T = 2;      // head dim 64
constexpr uint32_t NHEAD = 16;    // heads
constexpr uint32_t NHU = 48;      // q(0..15) | k(16..31) | v(32..47)
constexpr uint32_t N_BLOCKS = 24;
constexpr uint32_t PE_T = 24;     // folded single-frame patch K (768 = 24 tiles)
constexpr uint32_t N_IMG = 2;     // 2 cameras x 1 frame (LIBERO: agentview + wrist)
constexpr uint32_t IMG_T = 8;     // 256 patches / 32 = 8 row tiles per image
constexpr uint32_t MT = 16;       // 2 x 8 = 16 total patch row tiles
constexpr uint32_t NB = 8;        // 8 active band rows (y = 0..7, uniform 2 tiles/band; y=8..9 att-only)
constexpr uint32_t RB = 2;        // 2 row tiles per band
constexpr uint32_t N_MRG = 4;     // 3 deepstack (after blocks 5, 11, 17) + 1 final (after block 23)
constexpr uint32_t MK_T = 128;    // merger K (4096)
constexpr uint32_t MN_T = 64;     // merger fc2 N (2048)
constexpr uint32_t MM_T = 4;      // 128 merged tokens / 32 = 4 merged row tiles (y=0..3 write DRAM)
constexpr uint32_t MRB = 1;       // 1 merged row tile per band
constexpr uint32_t C_MAX = 12;    // max grid cols
constexpr uint32_t NX_MAX = 3;    // max proj / fc2 col tiles per column
constexpr uint32_t NFC_MAX = 6;   // max fc1 f-tiles per column per 64-tile chunk
constexpr uint32_t NF_MAX = 12;   // max merger-fc1 f-tiles per column
constexpr uint32_t NH_MAX = 6;    // max qkv head units per column
constexpr uint32_t NM_MAX = 6;    // max merger-fc2 col tiles per column
constexpr uint32_t MAX_KV_PEERS = 3;  // 32 pairs on 110 cores -> 3 or 4 cores/pair -> <= 3 unicast peers
constexpr uint32_t PAGE_TILES = 8;

// ---------------------------------------------------------------- circular buffers
constexpr uint32_t CB_W = 0;       // bfp8 weight ring (NCRISC -> TRISC)
constexpr uint32_t CB_INX = 1;     // bfp8 [288] LN input x (k*RB + r)
constexpr uint32_t CB_INA = 2;     // bfp8 [288] alias of CB_INX: attention out (r*D_T + k)
constexpr uint32_t CB_PIX = 3;     // bf16 [153] alias of CB_INX: pix (k*RB + r, k < 24) / mrg r=0 [0..127]
constexpr uint32_t CB_INF = 4;     // bfp8 [384] fc1 chunk / mrg_f / att bfp8 KK/VV/QQ
constexpr uint32_t CB_AKV = 5;     // bf16 [204] alias of CB_INF
constexpr uint32_t CB_S16 = 6;     // bf16 [204] alias of CB_INF: att scores bf16 at [24..31]
constexpr uint32_t CB_A32 = 7;     // fp32 [102] alias of CB_INF (u32)
constexpr uint32_t CB_AP = 8;      // bf16 [204] alias of CB_INF (FPU): att probs P bf16 at [36..43]
constexpr uint32_t CB_X = 9;       // fp32 [12]  double-buffered fp32 residual x[j*RB + r] (u32)
constexpr uint32_t CB_O32 = 10;    // fp32 [102] alias of CB_INF (u32): qkv c0[0..1], c1[2..3]
constexpr uint32_t CB_PB = 11;     // fp32 [102] alias of CB_INF (u32): pos + patch_bias
constexpr uint32_t CB_O32F = 27;   // fp32 [102] alias of CB_INF (FPU): stats_block, stats_merger, mrg_produce
constexpr uint32_t CB_XDUMP = 28;  // fp32 [102] alias of CB_INF (debug xdump)
constexpr uint32_t CB_TAB = 12;    // bf16 [8]   band RoPE tables r*4 + {cos0, cos1, sinS0, sinS1}
constexpr uint32_t CB_STAT = 13;   // fp32 [12]  row-gathered partial stats (FPU)
constexpr uint32_t CB_TOT = 14;    // fp32 [1]   row sum of CB_STAT (FPU)
constexpr uint32_t CB_BAR = 15;    // bf16 [1]   TRISC -> BRISC row_barrier token
constexpr uint32_t CB_STO = 16;    // fp32 [1]   packed 4-col partial stats tile
constexpr uint32_t CB_MU = 17;     // fp32 [4]   FPU view of mu[0..1] / rstd[2..3]
constexpr uint32_t CB_MU32 = 18;   // fp32 [4]   alias of CB_MU (u32)
constexpr uint32_t CB_LN = 19;     // bf16 [9]   compact BroadcastType::ROW block LN weights & biases
constexpr uint32_t CB_OUT8 = 20;   // bfp8 [32]  alias of CB_OUT: bfp8 QKV staging output
constexpr uint32_t CB_OUT = 21;    // bf16 [17]  TRISC -> BRISC outputs
constexpr uint32_t CB_FO = 22;     // bfp8 [4]   double-buffered 2-tile outputs (2 x FO_CAP)
constexpr uint32_t CB_CONST = 23;  // bf16 [19]  constant tiles
constexpr uint32_t CB_M = 24;      // bf16 [2]   att row max
constexpr uint32_t CB_SYNC = 26;   // raw sync words

constexpr uint32_t INX_CAP = 288;   // 288 bfp8 = 313,344 B = 153 bf16
constexpr uint32_t PIX_CAP = 153;   // 153 bf16 = 313,344 B
constexpr uint32_t INF_CAP = 384;   // 384 bfp8 = 417,792 B = 204 bf16 = 102 fp32
constexpr uint32_t AKV_CAP = 204;   // 204 bf16 = 417,792 B
constexpr uint32_t A32_CAP = 102;   // 102 fp32 = 417,792 B
constexpr uint32_t AKV_KK = 0;      // bfp8 [0..15]  (d*8 + j)
constexpr uint32_t AKV_VV = 16;     // bfp8 [16..31] (j*2 + d)
constexpr uint32_t AKV_QQ = 32;     // bfp8 [32..37] (<= 3 items x 2 = 6 tiles -> end 41,344 B)
constexpr uint32_t S16_OFF = 24;    // bf16 [24..31] (bytes 49,152..65,536 -> zero overlap with bfp8 [0..37]!)
constexpr uint32_t A32_S = 36;
constexpr uint32_t AP_P = 36;       // bf16 [36..43] (100% disjoint from S16 [24..31]!)
constexpr uint32_t LN_TILES = 9;    // 24 blocks * 2 LNs * 3 cols * 2 (w,b) = 288 vecs = 9 compact bf16 tiles
constexpr uint32_t OUT_CAP = 17;    // 17 bf16 = 34,816 B = 32 bfp8
constexpr uint32_t OUT8_CAP = 32;   // 32 bfp8 = 34,816 B
constexpr uint32_t FO_CAP = 2;      // exact RB = 2 / HD_T = 2 / MRB * 2 = 2
constexpr uint32_t ATT_CHUNK = 4;   // 8 key tiles = 2 exact chunks of 4 (safe inside 8-tile fp32 DST!)

// constants (CB_CONST tile index)
constexpr uint32_t C_ONES = 0;
constexpr uint32_t C_IDENT = 1;
constexpr uint32_t C_E0 = 2;
constexpr uint32_t C_DM = 3;
constexpr uint32_t C_DS = 4;
constexpr uint32_t C_G4 = 5;
constexpr uint32_t C_L0 = 6;    // 6..9: ones in col q (q = 0..3 = 2*r + {0=S, 1=Q})
constexpr uint32_t C_B0 = 10;   // 10..13: 1/1024 in row q (q = 0..3)
constexpr uint32_t C_SEL = 14;  // 14..17: 4 merge selection tiles
constexpr uint32_t C_ZERO = 18; // all 0.0
constexpr uint32_t N_CONST = 19;

// ---------------------------------------------------------------- sync words (16B stride)
constexpr uint32_t SYNC_STRIDE = 16;
constexpr uint32_t W_QKV = 0;      // hub -> all: QKV barrier (l + 1)
constexpr uint32_t W_QCNT = 1;     // hub: QKV arrivals (nband)
constexpr uint32_t W_WVAL = 2;     // receiver: valid weight pages
constexpr uint32_t W_CRED = 3;     // 3..10: feeder credits per band y=0..7
constexpr uint32_t W_MRG = 13;     // hub -> all: merger stage barrier
constexpr uint32_t W_MCNT = 14;    // hub: merger arrivals (nband)
constexpr uint32_t W_KVK = 15;     // att K landed
constexpr uint32_t W_KVV = 16;     // att V landed
constexpr uint32_t W_ST = 20;      // 20..31: STAT slot x
constexpr uint32_t W_IX = 32;      // 32..43: INX slot x
constexpr uint32_t W_IF = 44;      // 44..55: INF slot x
constexpr uint32_t W_MX = 56;      // 56..67: merger input/f gather slot x
constexpr uint32_t W_IA = 68;      // 68..99: 2*16 = 32 attention output flags (r*16 + h)
constexpr uint32_t W_ST_DONE = 100;
constexpr uint32_t W_IX_DONE = 101;
constexpr uint32_t W_IF_DONE = 102;
constexpr uint32_t W_IA_DONE = 103;
constexpr uint32_t W_MX_DONE = 104;
constexpr uint32_t W_SRCU = 105;
constexpr uint32_t W_SRC = 106;    // 106..115: multicast flag source words
constexpr uint32_t SRC_ST = 0;
constexpr uint32_t SRC_IX = 1;
constexpr uint32_t SRC_IF = 2;
constexpr uint32_t SRC_IA = 3;
constexpr uint32_t SRC_QKV = 4;
constexpr uint32_t SRC_MRG = 5;
constexpr uint32_t SRC_MX = 6;
constexpr uint32_t SRC_BAR = 7;
constexpr uint32_t W_SRCV = 116;   // 116..123: feeder W_WVAL source ring (8)
constexpr uint32_t N_SRCV = 8;
constexpr uint32_t W_BAR = 128;    // 128..139: per-col row barrier arrivals
constexpr uint32_t W_BAR_DONE = 140;
constexpr uint32_t N_SYNC = 160;
constexpr uint32_t SYNC_BYTES = 2560;

// ---------------------------------------------------------------- roles
constexpr uint32_t R_BAND = 1;
constexpr uint32_t R_FEED = 2;
constexpr uint32_t R_HUB = 4;
constexpr uint32_t R_KVR = 8;      // reads its pair from DRAM & unicasts to nkvp peers

// ---------------------------------------------------------------- per-core runtime args
constexpr uint32_t A_IDX = 0;
constexpr uint32_t A_ROLE = 1;
constexpr uint32_t A_X = 2;
constexpr uint32_t A_Y = 3;
constexpr uint32_t A_ROW0 = 4;    // first global patch row tile of this band (2*y for y<8)
constexpr uint32_t A_NR = 5;      // patch row tiles of this band (2 for y<8)
constexpr uint32_t A_MR0 = 6;     // merged row tile of this band (y for y<4, 0 for y=4..7)
constexpr uint32_t A_NMR = 7;     // 1 for y<8
constexpr uint32_t A_H0 = 8;      // qkv head units [h0, h0+nh)
constexpr uint32_t A_NH = 9;
constexpr uint32_t A_N0 = 10;     // proj / fc2 col tiles [n0, n0+nx)
constexpr uint32_t A_NX = 11;
constexpr uint32_t A_FC0 = 12;    // per-64-chunk fc1 offset & count
constexpr uint32_t A_NFC = 13;
constexpr uint32_t A_MF0 = 14;    // merger fc1 col tiles [mf0, mf0+mnf)
constexpr uint32_t A_MNF = 15;
constexpr uint32_t A_M0 = 16;     // merger fc2 col tiles [m0, m0+nm)
constexpr uint32_t A_NM = 17;
constexpr uint32_t A_PPAD = 18;
constexpr uint32_t A_BPAD = 19;
constexpr uint32_t A_MPAD = 20;
// Attention schedule: 32 (image, head) pairs across 110 cores (1 reader + 2..3 peers, 2..3 items/core)
constexpr uint32_t A_P0 = 21;     // pair = img*16 + head (0..31)
constexpr uint32_t A_T0 = 22;     // first local q-tile in pair (0..7)
constexpr uint32_t A_N0I = 23;    // count of q-tiles in pair (2 or 3)
constexpr uint32_t A_NKVP = 24;   // R_KVR: number of unicast peers (2 or 3)
constexpr uint32_t A_KVPX0 = 25;  // 25..27: peer NoC x
constexpr uint32_t A_KVPY0 = 28;  // 28..30: peer NoC y
constexpr uint32_t A_FX = 31;
constexpr uint32_t A_FY = 32;
constexpr uint32_t A_COLY0 = 33;
constexpr uint32_t A_COLY1 = 34;
constexpr uint32_t A_ROWX0 = 35;
constexpr uint32_t A_ROWX1 = 36;
constexpr uint32_t A_NOCY0 = 37;  // 37..44: NoC y of bands 0..7
constexpr uint32_t A_P0E = 45;    // patch arena page0, np
constexpr uint32_t A_NPE = 46;
constexpr uint32_t A_P0B = 47;    // block arena page0, np
constexpr uint32_t A_NPB = 48;
constexpr uint32_t A_P0M = 49;    // merger arena page0, np
constexpr uint32_t A_NPM = 50;
constexpr uint32_t A_V0 = 51;     // V units [v0, v0+nv) in 32..47
constexpr uint32_t A_NV = 52;
constexpr uint32_t N_RT_ARGS = 53;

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
constexpr uint32_t C_STAGE = 10;    // QKV DRAM staging
constexpr uint32_t C_PIX = 11;      // [512, 768] bf16 TILE
constexpr uint32_t C_POSB = 12;     // [512, 1024] fp32 TILE
constexpr uint32_t C_ROPE = 13;     // [256, 128] bf16 TILE (1 image, shared by both!)
constexpr uint32_t C_CONST = 14;    // [19*32, 32] bf16 TILE
constexpr uint32_t C_MSTAGE = 15;   // [128, 4096] bf16 TILE merged input staging
constexpr uint32_t C_MFSTAGE = 16;  // [128, 4096] bfp8 TILE merger fc1 output staging
constexpr uint32_t C_IMG = 17;      // [128, 2048] bf16 TILE final merger output
constexpr uint32_t C_DEEP0 = 18;    // 18..20 deepstack outputs [128, 2048] bf16 TILE
constexpr uint32_t C_XDUMP = 21;    // [512, 1024] fp32 TILE debug dump
constexpr uint32_t C_PARENA = 22;
constexpr uint32_t C_BARENA0 = 23;  // 23..46: 24 block arenas
constexpr uint32_t C_MARENA0 = 47;  // 47..50: 4 merger arenas
constexpr uint32_t C_LN = 51;       // [C * 9 * 32, 32] bf16 compact block LN table
constexpr uint32_t C_NBAND = 52;    // active band core count (C * NB = 88)
constexpr uint32_t N_COMMON_ARGS = 53;

// ---------------------------------------------------------------- compile-time args
constexpr uint32_t CT_C = 0;
constexpr uint32_t CT_SLOTS = 1;
constexpr uint32_t CT_ACC0 = 2;

}  // namespace gvx
