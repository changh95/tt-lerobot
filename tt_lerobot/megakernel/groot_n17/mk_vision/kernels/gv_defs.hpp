// SPDX-License-Identifier: Apache-2.0
//
// GR00T-N1.7 Stage 1 (GR00T_VISION) megakernel constants shared by all 3 RISCs and host geometry.py.
// Runs the complete 24-layer Qwen3-VL-2B Vision Tower + 3 DeepStack mergers + Final Merger on
// 4 images x 448 patches = 1792 patches (56 row tiles) -> 448 merged tokens (14 row tiles) in ONE pass!
#pragma once
#include <cstdint>

namespace gvx {

// ---------------------------------------------------------------- model (tiles)
constexpr uint32_t D_T = 32;      // hidden 1024
constexpr uint32_t F_T = 128;     // MLP 4096
constexpr uint32_t F_CHUNKS = 2;  // 2 chunks of 64 f-tiles for L1-resident K-chunked FC1->FC2 (2x fewer barriers & residual passes!)
constexpr uint32_t F_CHUNK = 64;  // 64 f-tiles per chunk (6/5 per col across 11 cols!)
constexpr uint32_t HD_T = 2;      // head dim 64
constexpr uint32_t NHEAD = 16;    // heads
constexpr uint32_t NHU = 48;      // q(0..15) | k(16..31) | v(32..47)
constexpr uint32_t N_BLOCKS = 24;
constexpr uint32_t PE_T = 24;     // folded single-frame patch K (768 = 24 tiles)
constexpr uint32_t N_IMG = 4;     // 2 cameras x 2 frames
constexpr uint32_t IMG_T = 14;    // 448 patches / 32 = 14 row tiles per image
constexpr uint32_t MT = 56;       // 4 x 14 = 56 total patch row tiles
constexpr uint32_t NB = 10;       // ALL 10 grid rows active (y=0..5: 6 tiles, y=6..9: 5 tiles -> 36+20=56!)
constexpr uint32_t RB = 6;        // max row tiles per band (3 pairs of 2)
constexpr uint32_t N_MRG = 4;     // 3 deepstack (after blocks 5, 11, 17) + 1 final (after block 23)
constexpr uint32_t MK_T = 128;    // merger K (4096)
constexpr uint32_t MN_T = 64;     // merger fc2 N (2048)
constexpr uint32_t MM_T = 14;     // 448 merged tokens / 32 = 14 merged row tiles (y=0..3: 2, y=4..9: 1)
constexpr uint32_t MRB = 2;       // max merged row tiles per band
constexpr uint32_t C_MAX = 12;    // max grid cols (11 on scalable Tensix, 12 on ETH)
constexpr uint32_t NX_MAX = 3;    // max proj / fc2 col tiles per column
constexpr uint32_t NFC_MAX = 6;   // max fc1 f-tiles per column per 64-tile chunk
constexpr uint32_t NF_MAX = 12;   // max merger-fc1 f-tiles per column
constexpr uint32_t NH_MAX = 6;    // max qkv head units per column
constexpr uint32_t NM_MAX = 6;    // max merger-fc2 col tiles per column
constexpr uint32_t PAGE_TILES = 8;

// ---------------------------------------------------------------- circular buffers
constexpr uint32_t CB_W = 0;       // bfp8 weight ring (NCRISC -> TRISC)
constexpr uint32_t CB_INX = 1;     // bf16 [192] LN input x (k-major: k*RB + r); also mrg r=0 input [0..127]
constexpr uint32_t CB_INA = 2;     // bf16 [192] alias of CB_INX: attention out (r*D_T + k)
constexpr uint32_t CB_PIX = 3;     // bf16 [192] alias of CB_INX: pix (k*RB + r, k < 24)
constexpr uint32_t CB_INF = 4;     // bfp8 [256] fc1 chunk (f*RB + r, 192 tiles) / mrg_f (256 tiles)
constexpr uint32_t CB_AKV = 5;     // bf16 [136] alias of CB_INF: KK[0..27], VV[28..55], mrg r=1[0..127]
constexpr uint32_t CB_S16 = 6;     // bf16 [136] alias of CB_INF: att scores bf16 at [58..71]
constexpr uint32_t CB_A32 = 7;     // fp32 [68]  alias of CB_INF (u32): att scores fp32 at [36..49]
constexpr uint32_t CB_AP = 8;      // bf16 [136] alias of CB_INF (FPU): att probs P bf16 at [58..71] (reuses S16!)
constexpr uint32_t CB_X = 9;       // fp32 [18] residual x[j*RB + r] (UnpackToDestFp32)
constexpr uint32_t CB_O32 = 10;    // fp32 [102] alias of CB_INF (u32): qkv c0[0..5], c1[6..11]
constexpr uint32_t CB_PB = 11;     // fp32 [102] alias of CB_INF (u32): pos + patch_bias (BRISC -> TRISC)
constexpr uint32_t CB_O32F = 27;   // fp32 [102] alias of CB_INF (FPU): stats_block, stats_merger, mrg_produce
constexpr uint32_t CB_XDUMP = 28;  // fp32 [102] alias of CB_INF (debug xdump, sole consumer: BRISC!)
constexpr uint32_t CB_TAB = 12;    // bf16 [24] band RoPE tables r*4 + {cos0, cos1, sinS0, sinS1} (2x faster unpack, -48KB L1!)
constexpr uint32_t CB_STAT = 13;   // fp32 [12] row-gathered partial stats (FPU)
constexpr uint32_t CB_TOT = 14;    // fp32 [1]  row sum of CB_STAT (FPU)
constexpr uint32_t CB_BAR = 15;    // bf16 [1]  TRISC -> BRISC row_barrier token (sole consumer: BRISC!)
constexpr uint32_t CB_STO = 16;    // fp32 [1]  packed 12-col partial stats tile
constexpr uint32_t CB_MU = 17;     // fp32 [12] FPU view of mu[0..5] / rstd[6..11]
constexpr uint32_t CB_MU32 = 18;   // fp32 [12] alias of CB_MU (u32)
constexpr uint32_t CB_LN = 19;     // bf16 [9]  compact BroadcastType::ROW block LN weights & biases (288 vecs!)
constexpr uint32_t CB_OUT8 = 20;   // bfp8 [32] alias of CB_OUT: bfp8 QKV staging output (34,816 B = 17 bf16)
constexpr uint32_t CB_OUT = 21;    // bf16 [17] TRISC -> BRISC outputs (full OUT_CAP pushes)
constexpr uint32_t CB_FO = 22;     // bfp8 [12] TRISC -> BRISC fc1/mrg_fc1 outputs (2x6 double-buf)
constexpr uint32_t CB_CONST = 23;  // bf16 [35] constant tiles
constexpr uint32_t CB_M = 24;      // bf16 [2]  att row max (2-item batch!)
constexpr uint32_t CB_SYNC = 26;   // raw sync words

constexpr uint32_t INX_CAP = 288;   // 288 bfp8 = 313,344 B = 153 bf16 (exact lcm of 1088, 2048!)
constexpr uint32_t PIX_CAP = 153;   // 153 bf16 = 313,344 B (CB_PIX 144 tiles & mrg r=0 128 tiles!)
constexpr uint32_t INF_CAP = 384;   // 384 bfp8 = 417,792 B = 204 bf16 = 102 fp32 (exact lcm of 1088, 2048, 4096!)
constexpr uint32_t AKV_CAP = 204;   // 204 bf16 = 417,792 B
constexpr uint32_t A32_CAP = 102;   // 102 fp32 = 417,792 B
constexpr uint32_t AKV_KK = 0;      // bfp8 [0..27]
constexpr uint32_t AKV_VV = 28;     // bfp8 [28..55]
constexpr uint32_t AKV_QQ = 56;     // bfp8 [56..75] batched all-Q tiles (up to 10 items = 20 tiles!)
constexpr uint32_t S16_OFF = 58;    // bf16 [58..71] (bytes 118,784..147,456 -> zero overlap with bfp8 [0..75]!)
constexpr uint32_t A32_S = 36;      // [36..49]
constexpr uint32_t AP_P = 72;       // bf16 [72..85] (100% disjoint from S16 [58..71] inside AKV_CAP=204!)
constexpr uint32_t LN_TILES = 9;    // 24 blocks * 2 LNs * 3 cols * 2 (w,b) = 288 vecs = 9 compact bf16 tiles!
constexpr uint32_t OUT_CAP = 17;    // 17 bf16 = 34,816 B = 32 bfp8
constexpr uint32_t OUT8_CAP = 32;   // 32 bfp8 = 34,816 B
constexpr uint32_t FO_CAP = 6;
constexpr uint32_t ATT_CHUNK = 7;   // 14 key tiles = 2 exact chunks of 7!

// constants (CB_CONST tile index)
constexpr uint32_t C_ONES = 0;
constexpr uint32_t C_IDENT = 1;
constexpr uint32_t C_E0 = 2;
constexpr uint32_t C_DM = 3;
constexpr uint32_t C_DS = 4;
constexpr uint32_t C_G4 = 5;
constexpr uint32_t C_L0 = 6;    // 6..17: ones in col q (q = 0..11 = 2*r + {0=S, 1=Q})
constexpr uint32_t C_B0 = 18;   // 18..29: 1/1024 in row q (q = 0..11)
constexpr uint32_t C_SEL = 30;  // 30..33: 4 merge selection tiles (rows 0..7 <- 4*m + p)
constexpr uint32_t C_ZERO = 34; // all 0.0 (for add_tiles_bcast_rows CB_LN)
constexpr uint32_t N_CONST = 35;

// ---------------------------------------------------------------- sync words (16B stride)
constexpr uint32_t SYNC_STRIDE = 16;
constexpr uint32_t W_QKV = 0;      // hub -> all: QKV barrier (l + 1)
constexpr uint32_t W_QCNT = 1;     // hub: QKV arrivals
constexpr uint32_t W_WVAL = 2;     // receiver: valid weight pages
constexpr uint32_t W_CRED = 3;     // 3..12: feeder credits per band y=0..9
constexpr uint32_t W_MRG = 13;     // hub -> all: merger stage barrier
constexpr uint32_t W_MCNT = 14;    // hub: merger arrivals
constexpr uint32_t W_KVK0 = 15;    // att chunk 0 K landed
constexpr uint32_t W_KVV0 = 16;    // att chunk 0 V landed
constexpr uint32_t W_KVK1 = 17;    // att chunk 1 K landed (helper core c2)
constexpr uint32_t W_KVV1 = 18;    // att chunk 1 V landed (helper core c2)
constexpr uint32_t W_KVFREE = 19;  // c2 -> c1: safe to unicast chunk 1 KV
constexpr uint32_t W_ST = 20;      // 20..31: STAT slot x
constexpr uint32_t W_IX = 32;      // 32..43: INX slot x
constexpr uint32_t W_IF = 44;      // 44..55: INF slot x
constexpr uint32_t W_MX = 56;      // 56..67: merger input/f gather slot x
constexpr uint32_t W_IA = 68;      // 68..163: 6*16 = 96 attention output flags (r*16 + h)
constexpr uint32_t W_ST_DONE = 164;
constexpr uint32_t W_IX_DONE = 165;
constexpr uint32_t W_IF_DONE = 166;
constexpr uint32_t W_IA_DONE = 167;
constexpr uint32_t W_MX_DONE = 168;
constexpr uint32_t W_SRCU = 169;
constexpr uint32_t W_SRC = 170;    // 170..179: multicast flag source words
constexpr uint32_t SRC_ST = 0;
constexpr uint32_t SRC_IX = 1;
constexpr uint32_t SRC_IF = 2;
constexpr uint32_t SRC_IA = 3;
constexpr uint32_t SRC_QKV = 4;
constexpr uint32_t SRC_MRG = 5;
constexpr uint32_t SRC_MX = 6;
constexpr uint32_t SRC_KV0 = 7;
constexpr uint32_t SRC_KV1 = 8;
constexpr uint32_t SRC_BAR = 9;
constexpr uint32_t W_SRCV = 180;   // 180..187: feeder W_WVAL source ring (8)
constexpr uint32_t N_SRCV = 8;
constexpr uint32_t W_BAR = 192;    // 192..203: per-col row barrier arrivals
constexpr uint32_t W_BAR_DONE = 204;
constexpr uint32_t W_KVFREE2 = 205;  // c4 -> c2: safe to unicast chunk 1 KV to 2nd helper
constexpr uint32_t N_SYNC = 224;
constexpr uint32_t SYNC_BYTES = 3584;  // N_SYNC * SYNC_STRIDE

// ---------------------------------------------------------------- roles
constexpr uint32_t R_BAND = 1;
constexpr uint32_t R_FEED = 2;
constexpr uint32_t R_HUB = 4;
constexpr uint32_t R_KVR = 8;      // reads its pair from DRAM & unicasts to partner(s)
constexpr uint32_t R_KVWAIT = 16;  // c2 in 5-core group: wait W_KVFREE before unicasting to c3
constexpr uint32_t R_KVWAIT2 = 32; // c2 in 5-core group: wait W_KVFREE2 before unicasting to c4
constexpr uint32_t R_FREE2 = 64;   // c4 in 5-core group: send W_KVFREE2 instead of W_KVFREE to c2

// ---------------------------------------------------------------- per-core runtime args
constexpr uint32_t A_IDX = 0;
constexpr uint32_t A_ROLE = 1;
constexpr uint32_t A_X = 2;
constexpr uint32_t A_Y = 3;
constexpr uint32_t A_ROW0 = 4;    // first global patch row tile of this band (0..55)
constexpr uint32_t A_NR = 5;      // patch row tiles of this band (6 or 5)
constexpr uint32_t A_MR0 = 6;     // first merged row tile of this band (0..13)
constexpr uint32_t A_NMR = 7;     // merged row tiles of this band (2 for y<4, 1 for y>=4)
constexpr uint32_t A_H0 = 8;      // qkv head units [h0, h0+nh)
constexpr uint32_t A_NH = 9;
constexpr uint32_t A_N0 = 10;     // proj / fc2 col tiles [n0, n0+nx)
constexpr uint32_t A_NX = 11;
constexpr uint32_t A_FC0 = 12;    // per-32-chunk fc1 offset & count (3 for x<10, 2 for x==10)
constexpr uint32_t A_NFC = 13;
constexpr uint32_t A_MF0 = 14;    // merger fc1 col tiles [mf0, mf0+mnf)
constexpr uint32_t A_MNF = 15;
constexpr uint32_t A_M0 = 16;     // merger fc2 col tiles [m0, m0+nm)
constexpr uint32_t A_NM = 17;
constexpr uint32_t A_PPAD = 18;
constexpr uint32_t A_BPAD = 19;
constexpr uint32_t A_MPAD = 20;
// Attention schedule: up to 2 chunks (chunk 0 on every core, chunk 1 only on 18 c2 helper cores)
constexpr uint32_t A_P0 = 21;     // pair0 = img*16 + head (0..63)
constexpr uint32_t A_T0 = 22;     // first local q-tile in pair0 (0..13)
constexpr uint32_t A_N0I = 23;    // count of q-tiles in pair0 (5..9)
constexpr uint32_t A_P1 = 24;     // pair1 (0..63)
constexpr uint32_t A_T1 = 25;     // first local q-tile in pair1
constexpr uint32_t A_N1I = 26;    // count of q-tiles in pair1 (0 or 5)
constexpr uint32_t A_DSTX = 27;   // R_KVR: unicast partner NoC x, y; c2: c1's NoC x, y (for W_KVFREE!)
constexpr uint32_t A_DSTY = 28;
constexpr uint32_t A_FX = 29;
constexpr uint32_t A_FY = 30;
constexpr uint32_t A_COLY0 = 31;
constexpr uint32_t A_COLY1 = 32;
constexpr uint32_t A_ROWX0 = 33;
constexpr uint32_t A_ROWX1 = 34;
constexpr uint32_t A_NOCY0 = 35;  // 35..44: NoC y of rows 0..9
constexpr uint32_t A_P0E = 45;    // patch arena page0, np
constexpr uint32_t A_NPE = 46;
constexpr uint32_t A_P0B = 47;    // block arena page0, np
constexpr uint32_t A_NPB = 48;
constexpr uint32_t A_P0M = 49;    // merger arena page0, np
constexpr uint32_t A_NPM = 50;
constexpr uint32_t A_DSTX2 = 51;  // c2 in 5-core group: 2nd helper c4 NoC x, y
constexpr uint32_t A_DSTY2 = 52;
constexpr uint32_t A_V0 = 53;     // V units [v0, v0+nv) in 32..47 (exact minimax QKV split!)
constexpr uint32_t A_NV = 54;
constexpr uint32_t N_RT_ARGS = 55;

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
constexpr uint32_t C_PIX = 11;      // [1792, 768] bf16 TILE
constexpr uint32_t C_POSB = 12;     // [1792, 1024] fp32 TILE
constexpr uint32_t C_ROPE = 13;     // [448, 128] fp32 TILE (1 image, shared by all 4!)
constexpr uint32_t C_CONST = 14;    // [34*32, 32] bf16 TILE
constexpr uint32_t C_MSTAGE = 15;   // [448, 4096] bf16 TILE merged input staging
constexpr uint32_t C_MFSTAGE = 16;  // [448, 4096] bfp8 TILE merger fc1 output staging
constexpr uint32_t C_IMG = 17;      // [448, 2048] bf16 TILE final merger output
constexpr uint32_t C_DEEP0 = 18;    // 18..20 deepstack outputs [448, 2048] bf16 TILE
constexpr uint32_t C_XDUMP = 21;    // [1792, 1024] fp32 TILE debug dump
constexpr uint32_t C_PARENA = 22;
constexpr uint32_t C_BARENA0 = 23;  // 23..46: 24 block arenas
constexpr uint32_t C_MARENA0 = 47;  // 47..50: 4 merger arenas
constexpr uint32_t C_LN = 51;       // [C * 9 * 32, 32] bf16 compact block LN table
constexpr uint32_t N_COMMON_ARGS = 52;

// ---------------------------------------------------------------- compile-time args
constexpr uint32_t CT_C = 0;
constexpr uint32_t CT_SLOTS = 1;
constexpr uint32_t CT_ACC0 = 2;

}  // namespace gvx
