// SPDX-License-Identifier: Apache-2.0
//
// GR00T-N1.7 Stage 2B (GR00T_ADAPTER) megakernel constants shared by all 3 RISCs and host geometry.py.
// Runs in ONE persistent program:
//   1. vlln (LayerNorm 2048, eps=1e-5, affine) on backbone_features [512, 2048]
//   2. 4x VLSelfAttentionBlock (dim=2048, 32x64 heads, bias=True, vl_mask, FF 8192 gelu_tanh, LN eps=1e-5 affine)
//   3. Static gather (448 image / 64 text) + 16x Cross-Attn K/V Hoist (8 image + 8 text) directly into
//      [d, key] K and [key, d] V layouts for Stage 3 GR00T_DIT!
#pragma once
#include <cstdint>

namespace gax {

// ---------------------------------------------------------------- model (tiles)
constexpr uint32_t D_T = 64;          // hidden 2048
constexpr uint32_t F_T = 256;         // VL-SA FF 8192
constexpr uint32_t F_CHUNKS = 2;      // 2 chunks of 128 f-tiles (256 bfp8 = 278 KB!)
constexpr uint32_t F_CHUNK = 128;     // f-tiles per chunk
constexpr uint32_t HD_T = 2;          // head dim 64
constexpr uint32_t NHEAD = 32;        // 32 heads
constexpr uint32_t NHU = 96;          // q(0..31) | k(32..63) | v(64..95)
constexpr uint32_t N_BLOCKS = 4;      // 4 VL-SA blocks
constexpr uint32_t MT = 16;           // S_pad = 512 = 16 row tiles
constexpr uint32_t NB = 8;            // 8 active band rows (y = 0..7)
constexpr uint32_t RB = 2;            // 2 row tiles per band
constexpr uint32_t C_MAX = 12;        // max grid cols
constexpr uint32_t NX_MAX = 6;        // max O / FF2 col tiles per col
constexpr uint32_t NFC_MAX = 12;      // max FF1 f-tiles per col per 128-tile chunk
constexpr uint32_t NH_MAX = 9;        // max QKV head units per col
constexpr uint32_t NKVC_MAX = 12;     // max Cross-KV output col tiles per col (128 / 11 -> 12/11)
constexpr uint32_t MAX_ATT_IT = 6;    // max VL-SA attention items per core (16 / 3 -> 6)
constexpr uint32_t MAX_KV_PEERS = 3;  // max unicast KV partners per reader core (4 cores/head -> 3 peers)
constexpr uint32_t N_IMG_CROSS = 8;   // DiT image cross blocks (2, 6, 10, 14, 18, 22, 26, 30)
constexpr uint32_t N_TXT_CROSS = 8;   // DiT text cross blocks  (0, 4, 8, 12, 16, 20, 24, 28)
constexpr uint32_t IMG_M = 14;        // 448 image tokens = 14 row tiles (y=0..6 x 2)
constexpr uint32_t TXT_M = 2;         // 64 text tokens = 2 row tiles
constexpr uint32_t TXT_SRC_N = 6;     // 6 distinct VL tiles touched by text gather: {0, 3, 7, 10, 14, 15}
constexpr uint32_t PAGE_TILES = 8;
constexpr uint32_t ATT_CHUNK = 8;     // 16 key tiles = 2 exact chunks of 8!
constexpr uint32_t STAGE_PAGE = 2176; // HD_T * 1088 (bfp8 C_STAGE -> 1.88x faster DRAM & KV unicasts!)

// Cross-KV DRAM page layouts (consumed directly by Stage 3 GR00T_DIT!)
constexpr uint32_t KV_IMG_HEAD_T = 2 * IMG_M * HD_T;   // 56 tiles/head: K[d=0..1,j=0..13] (28) | V[j=0..13,d=0..1] (28)
constexpr uint32_t KV_IMG_BLK_T = NHEAD * KV_IMG_HEAD_T;  // 1792 tiles/block
constexpr uint32_t KV_TXT_HEAD_T = 2 * TXT_M * HD_T;   // 8 tiles/head: K[d=0..1,j=0..1] (4) | V[j=0..1,d=0..1] (4)
constexpr uint32_t KV_TXT_BLK_T = NHEAD * KV_TXT_HEAD_T;  // 256 tiles/block

// ---------------------------------------------------------------- circular buffers (strict single consumer!)
constexpr uint32_t CB_W = 0;       // bfp8 weight ring (NCRISC -> TRISC)
constexpr uint32_t CB_INX = 1;     // bfp8 [128] LN input / gathered cross input (k*RB + r) = 139,264 B
constexpr uint32_t CB_INA = 2;     // bfp8 [128] alias of CB_INX: att out (r*D_T + k)
constexpr uint32_t CB_GATH = 3;    // bf16 [68]  alias of CB_INX: gather P + VL source tiles ([0..51])
constexpr uint32_t CB_O32 = 4;     // fp32 [34]  alias of CB_INX: debug xdump [j*RB + r]
constexpr uint32_t CB_INF = 5;     // bfp8 [256] FF1 chunk output (f*RB + r) / bfp8 att KK/VV/QQ = 278,528 B
constexpr uint32_t CB_AKV = 6;     // bf16 [136] alias of CB_INF
constexpr uint32_t CB_S16 = 7;     // bf16 [136] alias of CB_INF: scores bf16 [42..57]
constexpr uint32_t CB_AP = 8;      // bf16 [136] alias of CB_INF (FPU): probs P bf16 [58..73]
constexpr uint32_t CB_A32 = 9;     // fp32 [68]  alias of CB_INF (u32)
constexpr uint32_t CB_X = 10;      // fp32 [24]  double-buffered residual x[j*RB + r] (u32)
constexpr uint32_t CB_STAT = 11;   // fp32 [12]  row-gathered partial stats (FPU, 4 cols: S0,Q0,S1,Q1)
constexpr uint32_t CB_TOT = 12;    // fp32 [1]   row sum of CB_STAT (FPU)
constexpr uint32_t CB_STO = 13;    // fp32 [1]   packed 4-col partial stats tile
constexpr uint32_t CB_O32F = 14;   // fp32 [4]   FPU scratch for stats (S0,Q0,S1,Q1 / std0,std1)
constexpr uint32_t CB_MU = 15;     // fp32 [4]   FPU view of mu[0..1], rstd[2..3]
constexpr uint32_t CB_MU32 = 16;   // fp32 [4]   alias of CB_MU (u32)
constexpr uint32_t CB_EXT = 17;    // bf16 [2]   LN-fold extra K tile [-mu_r | std_r] for r=0,1
constexpr uint32_t CB_OUT = 18;    // bf16 [17]  TRISC -> BRISC outputs (34,816 B = 32 bfp8)
constexpr uint32_t CB_OUT8 = 22;   // bfp8 [32]  alias of CB_OUT: bfp8 x_out, gather, qkv, att_out!
constexpr uint32_t CB_FO = 19;     // bfp8 [8]   double-buffered FF1 / Cross-KV output (2 x 4 tiles)
constexpr uint32_t CB_CONST = 20;  // bf16 [14]  constant tiles
constexpr uint32_t CB_VLLN = 21;   // fp32 [12]  vlln weight[0..5] & bias[6..11] (u32)
constexpr uint32_t CB_MSK = 23;    // bf16 [16]  resident vl_mask [32, 512]
constexpr uint32_t CB_M = 24;      // bf16 [1]   att row max
constexpr uint32_t CB_BAR = 26;    // bf16 [1]   TRISC -> BRISC row_barrier token (sole consumer: BRISC!)
constexpr uint32_t CB_SYNC = 27;   // raw sync words

constexpr uint32_t INX_CAP = 128;   // 128 bfp8 = 139,264 B = 68 bf16 = 34 fp32 (exact lcm of 1088, 2048, 4096!)
constexpr uint32_t GATH_CAP = 68;   // 68 bf16 = 139,264 B (CB_GATH uses [0..51]!)
constexpr uint32_t INF_CAP = 256;   // 256 bfp8 = 278,528 B = 136 bf16 = 68 fp32
constexpr uint32_t AKV_CAP = 136;   // 136 bf16 = 278,528 B
constexpr uint32_t A32_CAP = 68;    // 68 fp32  = 278,528 B
constexpr uint32_t AKV_KK = 0;      // bfp8 [0..31]   (d*16 + j) -> 34,816 B
constexpr uint32_t AKV_VV = 32;     // bfp8 [32..63]  (j*2 + d)  -> 34,816 B
constexpr uint32_t AKV_QQ = 64;     // bfp8 [64..75]  batched all-Q (<= 6 items x 2 = 12 tiles) -> end 82,688 B!
constexpr uint32_t S16_OFF = 42;    // bf16 [42..57]  (42*2048 = 86,016 > 82,688 -> zero overlap!)
constexpr uint32_t AP_P = 58;       // bf16 [58..73]  (100% disjoint from S16 [42..57]!)
constexpr uint32_t A32_S = 40;
constexpr uint32_t OUT_CAP = 17;    // 17 bf16 = 34,816 B
constexpr uint32_t OUT8_CAP = 32;   // 32 bfp8 = 34,816 B
constexpr uint32_t FO_CAP = 4;      // 2 f-tiles x RB=2 rows = 4 bfp8 tiles
// Gather layout inside CB_GATH (bf16 [0..67]):
//   Image gather: P[r*2 + m] at [0..3], VL[(r*2 + m)*NX_MAX + j] at [16..39]
//   Text gather:  P[r*6 + m] at [0..11], VL[m*NX_MAX + j] at [16..51]
constexpr uint32_t GATH_P = 0;
constexpr uint32_t GATH_VL = 16;

// constants (CB_CONST tile index)
constexpr uint32_t C_ONES = 0;
constexpr uint32_t C_IDENT = 1;
constexpr uint32_t C_E0 = 2;
constexpr uint32_t C_DM = 3;   // -1 in col 0
constexpr uint32_t C_DS = 4;   // +1 in col 1
constexpr uint32_t C_L0 = 5;   // 5..8: ones in col q (q = 0..3 = 2*r + {0=S, 1=Q})
constexpr uint32_t C_B0 = 9;   // 9..12: 1/2048 in row q (q = 0..3)
constexpr uint32_t C_ZERO = 13;
constexpr uint32_t N_CONST = 14;

// ---------------------------------------------------------------- sync words (16B stride)
constexpr uint32_t SYNC_STRIDE = 16;
constexpr uint32_t W_QKV = 0;      // hub -> all: QKV barrier (l + 1)
constexpr uint32_t W_QCNT = 1;     // hub: QKV arrivals
constexpr uint32_t W_VL = 2;       // hub -> all: VL output barrier (1)
constexpr uint32_t W_VLCNT = 3;    // hub: VL output arrivals
constexpr uint32_t W_WVAL = 4;     // receiver: valid weight pages
constexpr uint32_t W_CRED = 5;     // 5..12: feeder credits per band y=0..7
constexpr uint32_t W_KVK = 14;     // att K landed
constexpr uint32_t W_KVV = 15;     // att V landed
constexpr uint32_t W_ST = 16;      // 16..27: STAT slot x
constexpr uint32_t W_IX = 28;      // 28..39: INX slot x
constexpr uint32_t W_IF = 40;      // 40..51: INF slot x
constexpr uint32_t W_IA = 52;      // 52..115: RB*NHEAD = 64 att output flags (lr*32 + h)
constexpr uint32_t W_BAR = 116;    // 116..127: per-col row barrier arrivals
constexpr uint32_t W_ST_DONE = 128;
constexpr uint32_t W_IX_DONE = 129;
constexpr uint32_t W_IF_DONE = 130;
constexpr uint32_t W_IA_DONE = 131;
constexpr uint32_t W_BAR_DONE = 132;
constexpr uint32_t W_SRCU = 133;
constexpr uint32_t W_SRC = 136;    // 136..143: multicast flag source words
constexpr uint32_t SRC_ST = 0;
constexpr uint32_t SRC_IX = 1;
constexpr uint32_t SRC_IF = 2;
constexpr uint32_t SRC_IA = 3;
constexpr uint32_t SRC_QKV = 4;
constexpr uint32_t SRC_VL = 5;
constexpr uint32_t SRC_BAR = 6;
constexpr uint32_t W_SRCV = 144;   // 144..151: feeder W_WVAL source ring (8)
constexpr uint32_t N_SRCV = 8;
constexpr uint32_t N_SYNC = 160;
constexpr uint32_t SYNC_BYTES = 2560;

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
constexpr uint32_t A_H0 = 4;       // VL-SA QKV head units [h0, h0+nh) in 0..95
constexpr uint32_t A_NH = 5;
constexpr uint32_t A_N0 = 6;       // O / FF2 col tiles [n0, n0+nx)
constexpr uint32_t A_NX = 7;
constexpr uint32_t A_FC0 = 8;      // FF1 chunk f-tiles [fc0, fc0+nfc)
constexpr uint32_t A_NFC = 9;
constexpr uint32_t A_KV0 = 10;     // Cross-KV output col tiles [kv0, kv0+nkv) in 0..127
constexpr uint32_t A_NKV = 11;
constexpr uint32_t A_BPAD = 12;    // VL-SA block weight pad tiles
constexpr uint32_t A_KPAD = 13;    // Cross-KV block weight pad tiles
constexpr uint32_t A_AHEAD = 14;   // VL-SA attention head (0..31)
constexpr uint32_t A_AT0 = 15;     // first query row tile (0..15)
constexpr uint32_t A_ANIT = 16;    // number of query row tiles (4..6)
constexpr uint32_t A_NKVP = 17;    // R_KVR: number of unicast peers (2 or 3)
constexpr uint32_t A_KVPX0 = 18;   // 18..20: peer NoC x
constexpr uint32_t A_KVPY0 = 21;   // 21..23: peer NoC y
constexpr uint32_t A_IV0_R0 = 24;  // image gather VL tile0 for r=0 (y<7)
constexpr uint32_t A_IV0_R1 = 25;  // image gather VL tile0 for r=1 (y<7)
constexpr uint32_t A_FX = 26;
constexpr uint32_t A_FY = 27;
constexpr uint32_t A_COLY0 = 28;
constexpr uint32_t A_COLY1 = 29;
constexpr uint32_t A_ROWX0 = 30;
constexpr uint32_t A_ROWX1 = 31;
constexpr uint32_t A_NOCY0 = 32;   // 32..39: NoC y of bands 0..7
constexpr uint32_t A_P0B = 40;     // VL-SA block arena page0, np
constexpr uint32_t A_NPB = 41;
constexpr uint32_t A_P0K = 42;     // Cross-KV arena page0, np
constexpr uint32_t A_NPK = 43;
constexpr uint32_t N_RT_ARGS = 44;

// ---------------------------------------------------------------- common runtime args
constexpr uint32_t C_ALL_X0 = 0;
constexpr uint32_t C_ALL_Y0 = 1;
constexpr uint32_t C_ALL_X1 = 2;
constexpr uint32_t C_ALL_Y1 = 3;
constexpr uint32_t C_N_ALL = 4;
constexpr uint32_t C_HUB_X = 5;
constexpr uint32_t C_HUB_Y = 6;
constexpr uint32_t C_NL = 7;       // 0..4 VL-SA blocks (4 = full + cross-KV hoist!)
constexpr uint32_t C_DUMP = 8;
constexpr uint32_t C_EPS = 9;
constexpr uint32_t C_NBAND = 10;
constexpr uint32_t C_STAGE = 11;   // QKV staging
constexpr uint32_t C_IN_BF = 12;   // [512, 2048] bf16 TILE backbone_features
constexpr uint32_t C_VL = 13;      // [512, 2048] bf16 TILE VL-SA output
constexpr uint32_t C_VLMASK = 14;  // [32, 512] bf16 TILE key-valid row mask
constexpr uint32_t C_VLLN = 15;    // [128*32, 32] fp32 TILE (weight[0..63] | bias[64..127])
constexpr uint32_t C_CONST = 16;   // [13*32, 32] bf16 TILE
constexpr uint32_t C_IMGP = 17;    // [14*32, 64] bf16 TILE image gather local matrices
constexpr uint32_t C_TXTP = 18;    // [2*32, 192] bf16 TILE text gather local matrices (6 VL tiles)
constexpr uint32_t C_KV_IMG = 19;  // [8*1792*32, 32] bf16 TILE hoisted image Cross-K/V
constexpr uint32_t C_KV_TXT = 20;  // [8*256*32, 32] bf16 TILE hoisted text Cross-K/V
constexpr uint32_t C_XDUMP = 21;   // [512, 2048] fp32 TILE debug dump
constexpr uint32_t C_TXTSRC0 = 22; // 22..27: 6 VL source tile indices {0, 3, 7, 10, 14, 15}
constexpr uint32_t C_BARENA0 = 28; // 28..31: 4 VL-SA block arenas
constexpr uint32_t C_IARENA0 = 32; // 32..39: 8 image cross-KV arenas
constexpr uint32_t C_TARENA0 = 40; // 40..47: 8 text cross-KV arenas
constexpr uint32_t N_COMMON_ARGS = 48;

// ---------------------------------------------------------------- compile-time args
constexpr uint32_t CT_C = 0;
constexpr uint32_t CT_SLOTS = 1;
constexpr uint32_t CT_ACC0 = 2;

}  // namespace gax
