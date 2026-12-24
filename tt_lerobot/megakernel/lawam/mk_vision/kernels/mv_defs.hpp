// SPDX-License-Identifier: Apache-2.0
//
// VLA-JEPA VISION megakernel: constants shared by the three RISC kernels AND the host (geometry.py parses every
// `constexpr uint32_t NAME = <int>;` line of this file; one definition per line, integer literals only).
//
// One persistent program runs the whole Qwen3-VL-2B vision tower of one call (2 cameras x 256 patches = 16 row
// tiles): x0 = pix @ Wp + (pos + b), 24 x (LN1 -> qkv + bias + 2-D RoPE -> per-camera attention -> proj + bias +
// residual -> LN2 -> fc1 + bias + GELU-tanh -> fc2 + bias + residual), the deepstack mergers after blocks 5 / 11 / 17
// and the final merger after block 23, written straight into the shared bf16 img / deep0..2 buffers the PREFIX reads.
//
// Core map (geometry.py): band b = grid row b < 8 holds row tiles 2b, 2b + 1 (camera b / 4); column x of the C grid
// columns owns a slice of every op's N. Weights: the column's feeder (x, 0) streams the column's pages from DRAM and
// multicasts them down rows 1..7 (the PREFIX engine's NCRISC, mk_prefix/kernels/mp_ncrisc.cpp). LayerNorms are folded
// into the consumers: the producer ships bf16(x) and a packed fp32 partial-statistics tile; the consumer's matmul runs
// on W' = diag(gamma) W with one extra K tile [-mu | std] @ [colsum(W') ; beta W + b] and scales by rstd. Attention
// items (camera, head, q row tile) run in 32 per-(camera, head) column strips after a per-block QKV barrier; q / k /
// v are staged in DRAM, K / V read once per strip and multicast. The mergers run on bands 0..3 (merged row tile T on
// band T) from a DRAM staging of the normalised, 2x2-merged input.
#pragma once
#include <cstdint>

namespace mvx {

// ---------------------------------------------------------------- model (tiles)
constexpr uint32_t D_T = 32;     // hidden 1024
constexpr uint32_t F_T = 128;    // MLP 4096
constexpr uint32_t HD_T = 2;     // head dim 64
constexpr uint32_t NHEAD = 16;   // heads
constexpr uint32_t NHU = 48;     // q | k | v head units of the fused qkv (q 0..15, k 16..31, v 32..47)
constexpr uint32_t N_BLOCKS = 24;
constexpr uint32_t PE_T = 24;    // patch K (768)
constexpr uint32_t RB = 2;       // row tiles per band
constexpr uint32_t NB = 8;       // bands (grid rows 0..7)
constexpr uint32_t MT = 16;      // row tiles (2 cameras x 8)
constexpr uint32_t CAM_T = 8;    // row tiles per camera (256 patches)
constexpr uint32_t N_MRG = 4;    // mergers: deepstack 0..2 (after blocks 5 / 11 / 17), final (after block 23)
constexpr uint32_t MK_T = 128;   // merger K (4096)
constexpr uint32_t MN_T = 64;    // merger fc2 N (2048)
constexpr uint32_t MM_T = 4;     // merged row tiles (128 tokens)
constexpr uint32_t C_MAX = 12;   // grid columns (ETH 12 x 10; WORKER 11 x 10)
constexpr uint32_t NX_MAX = 3;   // proj / fc2 column tiles per column
constexpr uint32_t NF_MAX = 12;  // fc1 / merger-fc1 f tiles per column
constexpr uint32_t NH_MAX = 6;   // qkv head units per column
constexpr uint32_t NM_MAX = 6;   // merger fc2 column tiles per column
constexpr uint32_t FB = 3;       // f tiles per fc1 DST block (x 2 row tiles + the rstd slot)
constexpr uint32_t FB_BLKS = 4;  // fc1 blocks per op (padded pushes)
constexpr uint32_t MFB = 6;      // f tiles per merger-fc1 DST block (1 row tile)
constexpr uint32_t MFB_BLKS = 2; // merger-fc1 blocks per op (padded pushes)
constexpr uint32_t PAGE_TILES = 8;  // one weight page = 8 bf16 tiles = 16 KB
// 1-camera program (MV_CAM1, round 5 / Opt): band b = grid row b < 8 holds row tile b only (camera 0, 256 patches);
// merged row tiles 0..1 (64 tokens) on merger bands 0..1; 16 attention strips. Every op is per patch row except the
// attention (per camera), so camera 0's outputs equal the 2-camera program's camera-0 outputs bit for bit.
constexpr uint32_t RB_1 = 1;     // row tiles per band
constexpr uint32_t MT_1 = 8;     // row tiles (1 camera)
constexpr uint32_t MM_T_1 = 2;   // merged row tiles (64 tokens)
constexpr uint32_t INF_CAP = 384; // CB_INF (bfp8, 384*1088 = 417,792 B = 12 * lcm(1088, 2048)!)
constexpr uint32_t INA_CAP = 204; // CB_INA / CB_PIX (bf16 view of CB_INF: 204*2048 = 417,792 B!)
constexpr uint32_t MRG_F_OFF = 256; // merger f (128 bfp8 tiles at 256..383, disjoint from CB_INA[0..127]!)
constexpr uint32_t FO_CAP = 6;    // CB_FO capacity (= RB * FB = MFB; every push is the full capacity)

// ---------------------------------------------------------------- circular buffers
constexpr uint32_t CB_W = 0;      // bf16 weight ring (NCRISC -> TRISC), pages of PAGE_TILES
constexpr uint32_t CB_INX = 1;    // bf16 [64] LN input x of the band, k-major (tile k * 2 + r); row gather
constexpr uint32_t CB_INF = 2;    // bf16 [256] fc1 output of the band, k-major (f * 2 + r); row gather. Merger
                                  // bands: merged input at 0..127, merger f at 128..255 (1 row tile)
constexpr uint32_t CB_INA = 3;    // bf16 view of CB_INF's memory: attention output of the band, r-major (r * 32 + k)
constexpr uint32_t CB_PIX = 4;    // bf16 view of CB_INF's memory: pix of the band, k-major (k * 2 + r), k < 24
constexpr uint32_t CB_X = 5;      // fp32 [6] residual x[r][j] at r * 3 + j (UnpackToDestFp32)
constexpr uint32_t CB_STAT = 6;   // fp32 [C_MAX] landing: the row's partial-statistics tiles (FPU operand)
constexpr uint32_t CB_SUM = 7;    // fp32 [4] S0 | Q0 | S1 | Q1 (sum x, sum x^2 over the slice; FPU operand)
constexpr uint32_t CB_STO = 8;    // fp32 [1] this core's packed partial (to the row)
constexpr uint32_t CB_TOT = 9;    // fp32 [1] the row total (FPU operand)
constexpr uint32_t CB_MU = 10;    // fp32 [12] statistics products (FPU operand view), see MU_*
constexpr uint32_t CB_MU32 = 11;  // fp32 view of CB_MU's memory (UnpackToDestFp32)
constexpr uint32_t CB_EXT = 12;   // bf16 [2] the LN-fold extra K tile of row tile r: col 0 = -mu, col 1 = std
constexpr uint32_t CB_N = 13;     // bf16 [6] merger producer: normalised x n[r][j] at r * 3 + j (FPU operand)
constexpr uint32_t CB_TAB = 14;   // fp32 [8] rope tables of the band: r * 4 + {cos0, cos1, sinS0, sinS1} (u32)
constexpr uint32_t CB_OUT = 15;   // bf16 out (TRISC -> BRISC), pushed in full-capacity cycles of OUT_CAP
constexpr uint32_t CB_FO = 16;    // bf16 fc1 output blocks (2 * FB tiles per push) / merger-fc1 blocks (MFB)
constexpr uint32_t CB_CONST = 17; // bf16 constants (C_*)
constexpr uint32_t CB_KK = 18;    // bf16 [16] attention K of the strip's (camera, head): tile j * 2 + d
constexpr uint32_t CB_VV = 19;    // bf16 [16] attention V (same layout); both multicast by the strip's KV reader
constexpr uint32_t CB_AQ = 20;    // bf16 [4] the items' q (double-buffered: 2 tiles per item)
constexpr uint32_t CB_A32 = 21;   // fp32 [16] scores S at 0..7 (u32)
constexpr uint32_t CB_AP = 22;    // fp32 view of CB_A32's memory (FPU operand): P at 8..15
constexpr uint32_t CB_S16 = 23;   // bf16 [8] scores (max operand)
constexpr uint32_t CB_M = 24;     // bf16 [1] row max (column vector)
constexpr uint32_t CB_MF = 25;    // fp32 [1] row max broadcast (u32)
constexpr uint32_t CB_SYNC = 26;  // raw: sync words
constexpr uint32_t CB_O32 = 27;   // fp32 [6] debug dump of x
constexpr uint32_t CB_PB = 28;    // fp32 view of CB_A32's memory (u32): pos + b of the band at r * 3 + j (patch embed;
                                  // its own id: every CB id has exactly one producer RISC)
constexpr uint32_t OUT_CAP = 12;  // CB_OUT tiles (every push is OUT_CAP tiles, the first n used)
constexpr uint32_t A32_P = 8;     // P at CB_AP tiles 8..15
constexpr uint32_t MU_MU = 0;     // CB_MU tiles: mu_r at 0 + 2r, E2_r at 1 + 2r (broadcast over the columns)
constexpr uint32_t MU_RS = 4;     // rstd_r at 4 + r
constexpr uint32_t MU_SD = 6;     // std_r at 6 + r
constexpr uint32_t MU_NM = 8;     // merger normalisation: mu'_r at 8 + 2r, rstd'_r at 9 + 2r
constexpr uint32_t N_MU = 12;

// constants (CB_CONST tile index)
constexpr uint32_t C_ONES = 0;    // all ones (row sums of P)
constexpr uint32_t C_IDENT = 1;   // identity (sum of the partial-statistics tiles on the FPU)
constexpr uint32_t C_E0 = 2;      // ones in column 0: in0 of a bias-only extra K tile
constexpr uint32_t C_L0 = 3;      // 3..6: ones in columns 8q .. 8q + 7 (packs S0 | Q0 | S1 | Q1 into one tile)
constexpr uint32_t C_B0 = 7;      // 7..10: 1/1024 in row 8q (selects + scales column 8q, broadcast over the columns)
constexpr uint32_t C_DM = 11;     // -1 at (0, 0): mu @ DM -> -mu in column 0
constexpr uint32_t C_DS = 12;     // 1 at (0, 1): std @ DS -> std in column 1
constexpr uint32_t C_G4 = 13;     // block-diagonal ones(4, 4) / 4 (deepstack: merged-token means)
constexpr uint32_t C_SEL = 14;    // 14..29: 2x2-merge selection A[p][h][i] at 14 + (p * 2 + h) * 2 + i
constexpr uint32_t N_CONST = 30;

// ---------------------------------------------------------------- sync words (CB_SYNC, SYNC_STRIDE bytes apart)
constexpr uint32_t SYNC_STRIDE = 16;
constexpr uint32_t W_GO = 0;      // boot go
constexpr uint32_t W_QKV = 1;     // every core: blocks whose q / k / v are all in DRAM (hub multicast)
constexpr uint32_t W_QCNT = 2;    // hub: QKV-done arrivals (cumulative)
constexpr uint32_t W_WVAL = 3;    // receiver: weight pages valid in its ring (feeder multicast, cumulative)
constexpr uint32_t W_CRED = 4;    // feeder: 4 + y = pages receiver (x, y) has room for (cumulative), y < 8
constexpr uint32_t W_MRG = 12;    // every core: mergers whose merged input is in DRAM (hub multicast)
constexpr uint32_t W_MCNT = 13;   // hub: merged-input arrivals (cumulative)
constexpr uint32_t W_KVK = 14;    // K of the strip landed (block + 1)
constexpr uint32_t W_KVV = 15;    // V landed (block + 1)
constexpr uint32_t W_ST = 16;     // 16 + x: STAT slot x landed (LN index + 1)
constexpr uint32_t W_IX = 28;     // 28 + x: CB_INX slice of column x landed (LN index + 1)
constexpr uint32_t W_IF = 40;     // 40 + x: CB_INF slice of column x landed (generation: geometry.fgen_*)
constexpr uint32_t W_IA = 52;     // 52 + r * 16 + h: CB_INA head h of row tile r landed (block + 1)
constexpr uint32_t W_SRC = 84;    // 84..91: local source words of the flag multicasts
constexpr uint32_t SRC_ST = 0;
constexpr uint32_t SRC_IX = 1;
constexpr uint32_t SRC_IF = 2;
constexpr uint32_t SRC_IA = 3;
constexpr uint32_t SRC_QKV = 4;
constexpr uint32_t SRC_MRG = 5;
constexpr uint32_t SRC_KV = 6;    // 6, 7: the KV reader's K / V words
constexpr uint32_t W_DBG = 92;    // 92..95: debug (last blocking step of the BRISC)
constexpr uint32_t W_SRCV = 96;   // 96..103: the feeder's source words of the W_WVAL multicasts (ring of 8)
constexpr uint32_t N_SRCV = 8;
constexpr uint32_t W_MX = 104;    // 104 + x: merged-input slice of column x landed in the merger row (merger + 1;
                                  // MV_MRGX: each merger-band core reads 1 / C of its merged row and multicasts it)
constexpr uint32_t W_SRCX = 116;  // the local source word of those flags
constexpr uint32_t W_IA_DONE = 117; // row-hub -> row: CB_INA generation
constexpr uint32_t W_ST_DONE = 118; // row-hub -> row: CB_STAT generation
constexpr uint32_t W_IX_DONE = 119; // row-hub -> row: CB_INX generation
constexpr uint32_t W_IF_DONE = 120; // row-hub -> row: CB_INF generation
constexpr uint32_t W_SRCU = 121;    // unicast flag source word
constexpr uint32_t W_MX_DONE = 122; // row-hub -> row: MV_MRGX merged input generation
constexpr uint32_t N_SYNC = 124;
constexpr uint32_t SYNC_PROF = 2048;  // byte offset of the MV_PROF time-stamp words (BRISC 0..127, NCRISC 128..191,
                                      // TRISC 192..255)
constexpr uint32_t PROF_WORDS = 256;
constexpr uint32_t SYNC_BYTES = 3072; // CB_SYNC size: N_SYNC x SYNC_STRIDE (padded) + the profile words

// ---------------------------------------------------------------- roles (per-core runtime arg A_ROLE bits)
constexpr uint32_t R_BAND = 1;    // computes row tiles 2y, 2y + 1 (y < 8)
constexpr uint32_t R_FEED = 2;    // weight feeder of its column (band 0)
constexpr uint32_t R_HUB = 4;     // the QKV / merger barriers
constexpr uint32_t R_MRG = 8;     // merger band (y < 4): merged row tile y
constexpr uint32_t R_KVR = 16;    // KV reader of its strip

// ---------------------------------------------------------------- per-core runtime args
constexpr uint32_t A_IDX = 0;
constexpr uint32_t A_ROLE = 1;
constexpr uint32_t A_X = 2;
constexpr uint32_t A_Y = 3;
constexpr uint32_t A_H0 = 4;      // first qkv head unit of the column
constexpr uint32_t A_NH = 5;
constexpr uint32_t A_N0 = 6;      // first proj / fc2 column tile
constexpr uint32_t A_NX = 7;
constexpr uint32_t A_F0 = 8;      // first fc1 / merger-fc1 f tile
constexpr uint32_t A_NF = 9;
constexpr uint32_t A_M0 = 10;     // first merger-fc2 column tile
constexpr uint32_t A_NM = 11;
constexpr uint32_t A_BPAD = 12;   // pad tiles at the end of each block's column stream
constexpr uint32_t A_MPAD = 13;   // pad tiles at the end of each merger's column stream
constexpr uint32_t A_NIT = 14;    // attention items of this core (<= 3)
constexpr uint32_t A_IT0 = 15;    // 15..17: item = (camera * 16 + head) * 16 + q row tile (global, 0..15)
constexpr uint32_t A_PAIR = 18;   // the strip's (camera * 16 + head)
constexpr uint32_t A_SX0 = 19;    // the strip (NoC min / max corners) and its core count
constexpr uint32_t A_SY0 = 20;
constexpr uint32_t A_SX1 = 21;
constexpr uint32_t A_SY1 = 22;
constexpr uint32_t A_SN = 23;
constexpr uint32_t A_FX = 24;     // NoC x / y of the column feeder
constexpr uint32_t A_FY = 25;
constexpr uint32_t A_COLY0 = 26;  // feeder: NoC y of rows 1 / 7 of its column (multicast rectangle)
constexpr uint32_t A_COLY1 = 27;
constexpr uint32_t A_ROWX0 = 28;  // NoC x of logical columns 0 / C - 1 (row rectangles)
constexpr uint32_t A_ROWX1 = 29;
constexpr uint32_t A_NOCY0 = 30;  // 30 .. 37: NoC y of logical rows 0 .. 7
constexpr uint32_t A_P0B = 38;    // first page of this column in a block arena
constexpr uint32_t A_NPB = 39;    // pages of this column per block
constexpr uint32_t A_P0M = 40;    // first page of this column in a merger arena
constexpr uint32_t A_NPM = 41;    // pages of this column per merger
constexpr uint32_t A_P0E = 42;    // first page of this column in the patch arena
constexpr uint32_t A_NPE = 43;    // pages of this column in the patch arena
constexpr uint32_t A_STRY0 = 44;  // 44..47: NoC y of the sn-1 non-reader cores in this strip (unicast kv_read!)
constexpr uint32_t N_RT_ARGS = 48;

// ---------------------------------------------------------------- common runtime args
constexpr uint32_t C_ALL_X0 = 0;  // whole-grid rectangle (NoC)
constexpr uint32_t C_ALL_Y0 = 1;
constexpr uint32_t C_ALL_X1 = 2;
constexpr uint32_t C_ALL_Y1 = 3;
constexpr uint32_t C_N_ALL = 4;
constexpr uint32_t C_HUB_X = 5;
constexpr uint32_t C_HUB_Y = 6;
constexpr uint32_t C_NL = 7;      // blocks run (24 = the whole tower + every merger; fewer = debug: x dumped)
constexpr uint32_t C_DUMP = 8;    // 1: dump x (fp32) after the last block run
constexpr uint32_t C_EPS = 9;     // fp32 bits of the LN eps
constexpr uint32_t C_STAGE = 10;  // q / k / v staging (bf16 tiles, 4 KB pages)
constexpr uint32_t C_PIX = 11;    // pix (bf16 [512, 768] TILE)
constexpr uint32_t C_POSB = 12;   // pos + patch bias (fp32 [512, 1024] TILE)
constexpr uint32_t C_ROPE = 13;   // fp32 [256, 128] TILE: cos | signed sin (camera-local rows)
constexpr uint32_t C_CONST = 14;  // bf16 constants
constexpr uint32_t C_MSTAGE = 15; // merged-input staging (bf16 [128, 4096] TILE)
constexpr uint32_t C_IMG = 16;    // final merger output (bf16 [128, 2048] TILE)
constexpr uint32_t C_DEEP0 = 17;  // 17..19 deepstack outputs
constexpr uint32_t C_XDUMP = 20;  // fp32 [512, 1024] TILE debug dump
constexpr uint32_t C_PROF = 21;   // uint32 profile records (one 1 KB page per core)
constexpr uint32_t C_NBAND = 22;  // band cores (C x 8): QKV / merger barrier arrivals
constexpr uint32_t C_PARENA = 23; // patch arena
constexpr uint32_t C_BARENA0 = 24;  // 24 .. 47: block weight arenas
constexpr uint32_t C_MARENA0 = 48;  // 48 .. 51: merger arenas (deepstack 0..2, final)
constexpr uint32_t N_COMMON_ARGS = 52;

// ---------------------------------------------------------------- compile-time args
constexpr uint32_t CT_C = 0;      // grid columns
constexpr uint32_t CT_SLOTS = 1;  // weight ring pages
constexpr uint32_t CT_ACC0 = 2;   // TensorAccessorArgs (DRAM interleaved; page size given per use)

// the program's row geometry (kernels): the 2-camera map, or the 1-camera map with MV_CAM1
#ifdef MV_CAM1
constexpr uint32_t RBK = RB_1;
constexpr uint32_t MTK = MT_1;
constexpr uint32_t MMK = MM_T_1;
#else
constexpr uint32_t RBK = RB;
constexpr uint32_t MTK = MT;
constexpr uint32_t MMK = MM_T;
#endif
static_assert(RB * F_T <= INF_CAP && RB * FB <= FO_CAP && MFB == FO_CAP, "full-capacity pushes");

}  // namespace mvx
