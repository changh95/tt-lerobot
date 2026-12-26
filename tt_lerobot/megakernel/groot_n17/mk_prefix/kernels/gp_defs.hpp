// SPDX-License-Identifier: Apache-2.0
//
// GR00T-N1.7 Stage 2A (GR00T_PREFIX) megakernel constants shared by all 3 RISCs and host geometry.py.
// Runs 16-layer Qwen3-VL-2B LM (S_pad=512 = 16 row tiles = 8 bands x 2 row tiles/band, interleaved mRoPE,
// DeepStack adds after layers 0, 1, 2, NO final RMSNorm) outputting backbone_features [512, 2048] bf16.
#pragma once
#include <cstdint>

namespace gpx {

// ---------------------------------------------------------------- model (tiles)
constexpr uint32_t D_T = 64;       // hidden 2048
constexpr uint32_t F_T = 192;      // MLP 6144
constexpr uint32_t HD_T = 4;       // head dim 128
constexpr uint32_t NQH = 16;       // Q heads
constexpr uint32_t NKVH = 8;       // KV heads
constexpr uint32_t NHH = 32;       // q(0..15) | k(16..23) | v(24..31)
constexpr uint32_t N_LAYERS = 16;
constexpr uint32_t N_DEEP = 3;     // DeepStack residual adds after layers 0, 1, 2
constexpr uint32_t MT = 16;        // S_pad = 512 = 16 row tiles
constexpr uint32_t NB = 8;         // 8 active band rows (y = 0..7)
constexpr uint32_t RB = 2;         // 2 consecutive row tiles per band (row0 = 2*y, row1 = 2*y + 1)
constexpr uint32_t C_MAX = 12;     // max grid columns (11 scalable / 12 ETH)
constexpr uint32_t NX_MAX = 6;     // max O / Down col tiles per column
constexpr uint32_t NF_MAX = 18;    // max Gate+Up f-tiles per column
constexpr uint32_t NH_MAX = 3;     // max Q/K heads per column
constexpr uint32_t NV_MAX = 4;     // max V col-tiles per column (nh=3 cols get nv=0 -> balanced QKV!)
constexpr uint32_t MAX_IT = 4;     // max attention items per core (32 items / 10 cores = max 4)
constexpr uint32_t GU_BLK = 3;     // f-tiles per CB_FO flush (3 * RB = 6 bfp8 tiles)
constexpr uint32_t GU_BLKS = 6;    // max CB_FO flushes per column (6 * 3 = 18 >= NF_MAX)
constexpr uint32_t PAGE_TILES = 8;
constexpr uint32_t ATT_CHUNK = 8;  // 16 key tiles = max 2 chunks of 8!
constexpr uint32_t GAM_PER_LAYER = 20;   // compact per-col rows: g1(6) | g2(6) | gq(4) | gk(4)
constexpr uint32_t GAM_TILES = 10;       // 16 layers * 20 = 320 rows = EXACTLY 10 bf16 tiles (0 DRAM reads!)
constexpr uint32_t GAM_G1 = 0;
constexpr uint32_t GAM_G2 = 6;
constexpr uint32_t GAM_GQ = 12;
constexpr uint32_t GAM_GK = 16;

// ---------------------------------------------------------------- circular buffers (strict single consumer!)
constexpr uint32_t CB_W = 0;       // bfp8 weight ring (NCRISC -> TRISC)
constexpr uint32_t CB_INX = 1;     // bf16 [128] RMSNorm-scaled x (k*RB + r)
constexpr uint32_t CB_INA = 2;     // bf16 [128] alias of CB_INX: att out (r*D_T + k)
constexpr uint32_t CB_DP = 3;      // bf16 [128] alias of CB_INX: text[0..11], P[12..15], img/deep[16..39]
constexpr uint32_t CB_O32 = 4;     // fp32 [64]  alias of CB_INX: debug xdump [j*RB + r]
constexpr uint32_t CB_INF = 5;     // bfp8 [384] Gate+Up output (f*RB + r) = 417,792 B
constexpr uint32_t CB_AKV = 6;     // bf16 [204] alias of CB_INF: KK[0..63] ([d,j]), VV[64..127] ([j,d])
constexpr uint32_t CB_S16 = 7;     // bf16 [204] alias of CB_INF: scores bf16 at [128..143]
constexpr uint32_t CB_A32 = 8;     // fp32 [102] alias of CB_INF (u32): scores fp32 at [72..87] (bf16 [144..175])
constexpr uint32_t CB_AP = 9;      // bf16 [204] alias of CB_INF (FPU): probs P bf16 at [128..143]
constexpr uint32_t CB_X = 10;      // fp32 [12]  residual x[j*RB + r] (u32)
constexpr uint32_t CB_STAT = 11;   // fp32 [12]  row-gathered partial sum-sq tiles (FPU)
constexpr uint32_t CB_STO = 12;    // fp32 [1]   packed 2-col partial sum-sq tile (col 0 = r0, col 1 = r1)
constexpr uint32_t CB_SQ = 13;     // fp32 [2]   per-row sum-sq / CB_STAT reduction scratch (FPU)
constexpr uint32_t CB_ACC = 14;    // fp32 [8]   Q/K pre-norm [r*4 + c] (u32)
constexpr uint32_t CB_OUT = 15;    // bf16 [17]  TRISC -> BRISC outputs (34,816 B = 32 bfp8)
constexpr uint32_t CB_OUT8 = 26;   // bfp8 [32]  alias of CB_OUT: bfp8 norm_out, qkv_out & att_out!
constexpr uint32_t CB_GAM = 16;    // bf16 [10]  L1-resident compact BroadcastType::ROW gamma table (all 16 layers!)
constexpr uint32_t CB_TAB = 17;    // fp32 [16]  band mRoPE tables [r*8 + 0..7] (u32)
constexpr uint32_t CB_CONST = 18;  // bf16 [8]   constant tiles
constexpr uint32_t CB_M = 19;      // bf16 [1]   att row max
constexpr uint32_t CB_BAR = 21;    // bf16 [1]   TRISC -> BRISC row_barrier token (sole consumer: BRISC!)
constexpr uint32_t CB_SYNC = 22;   // raw sync words
constexpr uint32_t CB_RS = 23;     // fp32 [2]   rstd[0..1] (u32)
constexpr uint32_t CB_FO = 24;     // bfp8 [12]  double-buffered Gate+Up output (2 x 6 tiles)

constexpr uint32_t INX_CAP = 128;   // 128 bfp8 = 139,264 B = 68 bf16 = 34 fp32 (exact lcm of 1088, 2048, 4096!)
constexpr uint32_t DP_CAP = 68;     // 68 bf16 = 139,264 B (CB_DP uses [0..39]!)
constexpr uint32_t INF_CAP = 384;   // 384 bfp8 = 417,792 B (exact lcm of 1088, 2048, 4096!)
constexpr uint32_t AKV_CAP = 204;   // 204 bf16 = 417,792 B
constexpr uint32_t A32_CAP = 102;   // 102 fp32 = 417,792 B
constexpr uint32_t AKV_KK = 0;      // bfp8 [0..63]   (d*16 + j) -> 69,632 B
constexpr uint32_t AKV_VV = 64;     // bfp8 [64..127] (j*4 + d)  -> 69,632 B
constexpr uint32_t AKV_QQ = 128;    // bfp8 [128..143] batched all-Q (<= 4 items x 4 = 16 tiles) -> end 156,672 B!
constexpr uint32_t S16_OFF = 78;    // bf16 [78..93]  (78*2048 = 159,744 > 156,672 -> zero overlap!)
constexpr uint32_t AP_P = 94;       // bf16 [94..109] (100% disjoint from S16 [78..93]!)
constexpr uint32_t A32_S = 72;      // fp32 [72..87]
constexpr uint32_t DP_TEXT = 0;     // [0..11]: r*NX_MAX + j
constexpr uint32_t DP_P = 12;       // [12..15]: r*2 + {0, 1}
constexpr uint32_t DP_IMG = 16;     // [16..39]: (r*2 + m)*NX_MAX + j
constexpr uint32_t OUT_CAP = 17;    // 17 bf16 = 34,816 B
constexpr uint32_t OUT8_CAP = 32;   // 32 bfp8 = 34,816 B
constexpr uint32_t FO_CAP = 6;      // GU_BLK * RB
constexpr uint32_t STAGE_PAGE = 4352;  // HD_T * 1088 (bfp8 C_STAGE -> 1.88x faster DRAM & KV mcast!)

// constants (CB_CONST tile index)
constexpr uint32_t C_ONES = 0;   // all 1.0
constexpr uint32_t C_IDENT = 1;  // 32x32 identity
constexpr uint32_t C_L0 = 2;     // col 0 = 1.0 (sum-sq row 0 -> col 0)
constexpr uint32_t C_L1 = 3;     // col 1 = 1.0 (sum-sq row 1 -> col 1)
constexpr uint32_t C_B0 = 4;     // row 0 = 1/2048 (broadcast col 0 * 1/2048)
constexpr uint32_t C_B1 = 5;     // row 1 = 1/2048 (broadcast col 1 * 1/2048)
constexpr uint32_t C_ZERO = 6;   // all 0.0
constexpr uint32_t C_CAUSAL = 7; // strictly upper-triangular (r < c) = -1e9, else 0.0
constexpr uint32_t N_CONST = 8;

// ---------------------------------------------------------------- sync words (16B stride)
constexpr uint32_t SYNC_STRIDE = 16;
constexpr uint32_t W_QKV = 0;      // hub -> all: QKV barrier (l + 1)
constexpr uint32_t W_QCNT = 1;     // hub: QKV arrivals
constexpr uint32_t W_WVAL = 2;     // receiver: valid weight pages
constexpr uint32_t W_CRED = 3;     // 3..10: feeder credits for bands y=0..7
constexpr uint32_t W_KVK = 12;     // group K landed
constexpr uint32_t W_KVV = 13;     // group V landed
constexpr uint32_t W_ST = 16;      // 16..27: STAT slot x
constexpr uint32_t W_IX = 28;      // 28..39: INX slot x
constexpr uint32_t W_IF = 40;      // 40..51: INF slot x
constexpr uint32_t W_IA = 52;      // 52..83: RB * NQH = 32 att output flags (lr*16 + h)
constexpr uint32_t W_BAR = 84;     // 84..95: per-col row barrier arrivals
constexpr uint32_t W_ST_DONE = 96;
constexpr uint32_t W_IX_DONE = 97;
constexpr uint32_t W_IF_DONE = 98;
constexpr uint32_t W_IA_DONE = 99;
constexpr uint32_t W_BAR_DONE = 100;
constexpr uint32_t W_SRCU = 101;
constexpr uint32_t W_SRC = 104;    // 104..111: multicast flag source words
constexpr uint32_t SRC_ST = 0;
constexpr uint32_t SRC_IX = 1;
constexpr uint32_t SRC_IF = 2;
constexpr uint32_t SRC_IA = 3;
constexpr uint32_t SRC_QKV = 4;
constexpr uint32_t SRC_KVK = 5;
constexpr uint32_t SRC_KVV = 6;
constexpr uint32_t SRC_BAR = 7;
constexpr uint32_t W_SRCV = 112;   // 112..119: feeder W_WVAL source ring (8)
constexpr uint32_t N_SRCV = 8;
constexpr uint32_t N_SYNC = 128;
constexpr uint32_t SYNC_BYTES = 2048;  // N_SYNC * SYNC_STRIDE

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
constexpr uint32_t A_H0 = 4;      // Q/K heads [h0, h0+nh) in 0..23
constexpr uint32_t A_NH = 5;
constexpr uint32_t A_V0 = 6;      // V col-tiles [v0, v0+nv) in 0..31
constexpr uint32_t A_NV = 7;
constexpr uint32_t A_N0 = 8;      // O / Down col-tiles [n0, n0+nx)
constexpr uint32_t A_NX = 9;
constexpr uint32_t A_F0 = 10;     // Gate+Up f-tiles [f0, f0+nf)
constexpr uint32_t A_NF = 11;
constexpr uint32_t A_LPAD = 12;
constexpr uint32_t A_NIT = 13;    // attention items count (0..4)
constexpr uint32_t A_IT0 = 14;    // 14..17: h*16 + r
constexpr uint32_t A_GRP = 18;    // KV group 0..7
constexpr uint32_t A_GX0 = 19;    // KV group rect NoC coords + count
constexpr uint32_t A_GY0 = 20;
constexpr uint32_t A_GX1 = 21;
constexpr uint32_t A_GY1 = 22;
constexpr uint32_t A_GN = 23;
constexpr uint32_t A_T0_R0 = 24;  // local image tile0 for row0 = 2*y
constexpr uint32_t A_T0_R1 = 25;  // local image tile0 for row1 = 2*y + 1
constexpr uint32_t A_FX = 26;
constexpr uint32_t A_FY = 27;
constexpr uint32_t A_COLY0 = 28;
constexpr uint32_t A_COLY1 = 29;
constexpr uint32_t A_ROWX0 = 30;
constexpr uint32_t A_ROWX1 = 31;
constexpr uint32_t A_NOCY0 = 32;  // 32..39: NoC y of bands 0..7
constexpr uint32_t A_NP = 40;
constexpr uint32_t A_P0 = 41;
constexpr uint32_t N_RT_ARGS = 42;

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
constexpr uint32_t C_INV_HD = 10;
constexpr uint32_t C_NBAND = 11;
constexpr uint32_t C_STAGE = 12;
constexpr uint32_t C_TEXT = 13;    // [512, 2048] bf16 TILE
constexpr uint32_t C_IMG = 14;     // [448, 2048] bf16 TILE
constexpr uint32_t C_DEEP0 = 15;   // 15..17: [448, 2048] bf16 TILE
constexpr uint32_t C_PLACE = 18;   // [512, 64] bf16 TILE
constexpr uint32_t C_MASK = 19;    // [512, 512] bf16 TILE
constexpr uint32_t C_ROPE = 20;    // [512, 256] fp32 TILE
constexpr uint32_t C_GAM = 21;     // [16*136*32, 32] fp32 TILE
constexpr uint32_t C_CONST = 22;   // [6*32, 32] bf16 TILE
constexpr uint32_t C_OUT_BF = 23;  // [512, 2048] bf16 TILE backbone_features
constexpr uint32_t C_XDUMP = 24;   // [512, 2048] fp32 TILE debug dump
constexpr uint32_t C_ARENA0 = 25;  // 25..40: 16 layer arenas
constexpr uint32_t N_COMMON_ARGS = 41;

// ---------------------------------------------------------------- compile-time args
constexpr uint32_t CT_C = 0;
constexpr uint32_t CT_SLOTS = 1;
constexpr uint32_t CT_ACC0 = 2;

}  // namespace gpx
