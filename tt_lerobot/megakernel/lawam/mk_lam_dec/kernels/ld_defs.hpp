// SPDX-License-Identifier: Apache-2.0
//
// LaWAM LAM_DECODER megakernel: VLMToLAMQFormer (on idle row-8 core) + 12L AdaLN LAMDecoderV2 + last_ln -> h_t1_pred.
// 256 patch tokens = M = 8 row tiles (bands y = 0..7, 1 row tile/band), D = 1024 (32 tiles), F = 4096 (128 tiles),
// 16 heads (head_dim 64), 16 disjoint attention rectangles tiling the grid.
#pragma once
#include <cstdint>

namespace ldx {

// ---------------------------------------------------------------- model (tiles)
constexpr uint32_t D_T = 32;       // context_dim 1024
constexpr uint32_t F_T = 128;      // ffn_dim 4096
constexpr uint32_t IN_T = 24;      // input/output vision dim 768
constexpr uint32_t HD_T = 2;       // head_dim 64
constexpr uint32_t NHEAD = 16;     // heads
constexpr uint32_t NHU = 48;       // q(0..15) | k(16..31) | v(32..47)
constexpr uint32_t N_BLOCKS = 12;  // 12 AdaLN layers
constexpr uint32_t M = 8;          // 8 row tiles (256 tokens)
constexpr uint32_t C_MAX = 12;
constexpr uint32_t NX_MAX = 3;     // D_T=32 / C>=11 -> <= 3
constexpr uint32_t NY_MAX = 3;     // IN_T=24 / C>=11 -> <= 3
constexpr uint32_t NF_MAX = 12;    // F_T=128 / C>=11 -> <= 12
constexpr uint32_t NH_MAX = 5;     // NHU=48 / C>=11 -> <= 5
constexpr uint32_t FB = 4;         // fc1 block size (1 row tile => 4 DST slots!)
constexpr uint32_t FB_BLKS = 3;    // 3 * 4 = 12 >= NF_MAX
constexpr uint32_t PAGE_TILES = 8;
constexpr uint32_t OUT_CAP = 6;
constexpr uint32_t FO_CAP = 4;
constexpr uint32_t INF_CAP = 128;  // bfp8 [128] = 139,264 B = 4 * lcm(1088, 2048) (CB_INF = F_T!)
constexpr uint32_t INA_CAP = 68;   // bf16 [68] = 139,264 B (CB_INA=32, CB_HT=24, QFormer h_act=64!)

// QFormer weight pages in C_QFW (bf16 TILE layout):
//   0..63   : W_k' [2048, 32] (64 tiles)
//   64      : X_k  [32, 32]   (row 0 = colsum, row 1 = bias')
//   65..128 : W_v' [2048, 32] (64 tiles)
//   129     : X_v  [32, 32]
//   130..137: Q_MASK[0..7] (row 0 cols 4h..4h+3 = q_const_h * 0.5)
//   138..145: M_HEAD[0..7] (diag 1 at 4h..4h+3)
//   146     : W_out [32, 32]
//   147     : q_plus_bout (row 0 = query + out_proj.bias)
//   148     : gamma_ffn (row 0 = ffns.0.0.weight, broadcast to all rows? stored in row 0, bcast via E0)
//   149     : beta_ffn  (row 0 = ffns.0.0.bias)
//   150..153: W_ff1 [32, 128] (4 tiles)
//   154..157: b_ff1 [1, 128]  (row 0 of 4 tiles)
//   158..161: W_ff2 [128, 32] (4 tiles)
//   162     : b_ff2 [1, 32]   (row 0)
//   163     : gamma_fin (row 0 = final_norm.weight)
//   164     : beta_fin  (row 0 = final_norm.bias)
//   165..196: W_act_in [32, 1024] (32 tiles)
//   197..228: b_act_in [1, 1024]  (row 0 of 32 tiles)
constexpr uint32_t QF_WK = 0;
constexpr uint32_t QF_XK = 64;
constexpr uint32_t QF_WV = 65;
constexpr uint32_t QF_XV = 129;
constexpr uint32_t QF_QM = 130;
constexpr uint32_t QF_MH = 138;
constexpr uint32_t QF_WOUT = 146;
constexpr uint32_t QF_QBOUT = 147;
constexpr uint32_t QF_GFFN = 148;
constexpr uint32_t QF_BFFN = 149;
constexpr uint32_t QF_WFF1 = 150;
constexpr uint32_t QF_BFF1 = 154;
constexpr uint32_t QF_WFF2 = 158;
constexpr uint32_t QF_BFF2 = 162;
constexpr uint32_t QF_GFIN = 163;
constexpr uint32_t QF_BFIN = 164;
constexpr uint32_t QF_WACT = 165;
constexpr uint32_t QF_BACT = 197;
constexpr uint32_t QF_NTILES = 229;

// ---------------------------------------------------------------- circular buffers
constexpr uint32_t CB_W = 0;       // bf16 weight ring
constexpr uint32_t CB_INX = 1;     // bf16 [32] modulated x / proj_out input
constexpr uint32_t CB_INF = 2;     // bf16 [128] ff1 output; aliased by CB_INA(32), CB_HT(24)
constexpr uint32_t CB_INA = 3;     // bf16 view of CB_INF
constexpr uint32_t CB_HT = 4;      // bf16 view of CB_INF
constexpr uint32_t CB_X = 5;       // fp32 [3] residual slice (UnpackToDestFp32)
constexpr uint32_t CB_STAT = 6;    // fp32 [12] row partial stats landing (FPU operand)
constexpr uint32_t CB_SUM = 7;     // fp32 [2] S0 | Q0 (FPU operand)
constexpr uint32_t CB_STO = 8;     // fp32 [1] this core's packed partial
constexpr uint32_t CB_TOT = 9;     // fp32 [1] row total (FPU operand)
constexpr uint32_t CB_MU = 10;     // fp32 [4] mu(0), E2(1), rstd(2), std(3) (FPU operand)
constexpr uint32_t CB_MU32 = 11;   // fp32 view of CB_MU (UnpackToDestFp32)
constexpr uint32_t CB_MOD = 12;    // fp32 [18] 6 * NX_MAX: sh_a, sc_a, gt_a, sh_m, sc_m, gt_m (UnpackToDestFp32)
constexpr uint32_t CB_C = 13;      // bf16 [32] silu(c) broadcast to 32 rows (FPU operand)
constexpr uint32_t CB_OUT = 14;    // bf16 [OUT_CAP] TRISC -> BRISC
constexpr uint32_t CB_FO = 15;     // bf16 [FO_CAP] ff1 block output
constexpr uint32_t CB_CONST = 16;  // bf16 [N_CONST] constants
constexpr uint32_t CB_KK = 17;     // bf16 [16] K of head (8 * 2); also QFormer K at [0]
constexpr uint32_t CB_VV = 18;     // bf16 [16] V of head (8 * 2); also QFormer V at [0]
constexpr uint32_t CB_AQ = 19;     // bf16 [4] q double-buffered (2 per item); also QFormer temp
constexpr uint32_t CB_A32 = 20;    // fp32 [16] scores / P (0..7 = S, 8..15 = P)
constexpr uint32_t CB_AP = 21;     // fp32 view of CB_A32 (FPU operand)
constexpr uint32_t CB_PB = 22;     // fp32 view of CB_A32 (UnpackToDestFp32): pos_embed [3] / last_ln [6]
constexpr uint32_t CB_S16 = 23;    // bf16 [8] scores for max
constexpr uint32_t CB_M = 24;      // bf16 [1] row max
constexpr uint32_t CB_MF = 25;     // fp32 [1] row max broadcast (UnpackToDestFp32)
constexpr uint32_t CB_SYNC = 26;   // raw sync words
constexpr uint32_t CB_QFW = 27;    // bf16 [32] QFormer streaming scratch (on R_QF core only)
constexpr uint32_t CB_WMOD = 28;   // bfp8 [32] per-row AdaLN mod weight ring (rows y=0..5 only)
constexpr uint32_t CB_MODO = 29;   // fp32 [3] TRISC -> BRISC AdaLN mod slice for column mcast
constexpr uint32_t MOD_SLOTS = 4;
constexpr uint32_t QFW_SLOT = 16;
constexpr uint32_t QFW_CAP = 32;   // 2 x QFW_SLOT double-buffered (always aligned to 0 or 16, never wraps!)

constexpr uint32_t A32_P = 8;
constexpr uint32_t MU_MU = 0;
constexpr uint32_t MU_E2 = 1;
constexpr uint32_t MU_RS = 2;
constexpr uint32_t MU_SD = 3;
constexpr uint32_t N_MU = 4;

// constants (CB_CONST)
constexpr uint32_t C_ONES = 0;
constexpr uint32_t C_IDENT = 1;
constexpr uint32_t C_E0 = 2;       // ones in col 0
constexpr uint32_t C_L0 = 3;       // ones in cols 0..7
constexpr uint32_t C_L1 = 4;       // ones in cols 8..15
constexpr uint32_t C_B0_1024 = 5;  // 1/1024 in row 0
constexpr uint32_t C_B1_1024 = 6;  // 1/1024 in row 8
constexpr uint32_t C_B0_768 = 7;   // 1/768 in row 0
constexpr uint32_t C_B1_768 = 8;   // 1/768 in row 8
constexpr uint32_t C_DM = 9;       // -1 at (0, 0)
constexpr uint32_t C_DS = 10;      // +1 at (0, 1)
constexpr uint32_t C_MASK_QF = 11; // 0 in cols 0..7, -1e9 in cols 8..31
constexpr uint32_t N_CONST = 12;

// ---------------------------------------------------------------- sync words
constexpr uint32_t SYNC_STRIDE = 16;
constexpr uint32_t W_GO = 0;
constexpr uint32_t W_QKV = 1;
constexpr uint32_t W_QCNT = 2;
constexpr uint32_t W_WVAL = 3;
constexpr uint32_t W_CRED = 4;     // 4 + y, y < 8 -> 4..11
constexpr uint32_t W_QF = 12;      // QFormer finished writing c_buf
constexpr uint32_t W_KVK = 14;
constexpr uint32_t W_KVV = 15;
constexpr uint32_t W_ST = 16;      // 16..27
constexpr uint32_t W_IX = 28;      // 28..39
constexpr uint32_t W_IF = 40;      // 40..51
constexpr uint32_t W_IA = 52;      // 52..67 (16 heads)
constexpr uint32_t W_SRC = 68;     // 68..75
constexpr uint32_t SRC_ST = 0;
constexpr uint32_t SRC_IX = 1;
constexpr uint32_t SRC_IF = 2;
constexpr uint32_t SRC_IA = 3;
constexpr uint32_t SRC_QKV = 4;
constexpr uint32_t SRC_KV = 5;     // 5, 6
constexpr uint32_t SRC_QF = 7;
constexpr uint32_t W_SRCV = 76;    // 76..83
constexpr uint32_t N_SRCV = 8;
constexpr uint32_t W_DBG = 84;     // 84..87
constexpr uint32_t W_MOD = 88;     // 88..93: column-hub y=0 gathers AdaLN mod p=0..5
constexpr uint32_t W_SRCMOD = 94;  // local source word for W_MOD_DONE mcast
constexpr uint32_t W_ST_DONE = 95;
constexpr uint32_t W_IX_DONE = 96;
constexpr uint32_t W_IA_DONE = 97;
constexpr uint32_t W_IF_DONE = 98;
constexpr uint32_t W_MOD_DONE = 99;
constexpr uint32_t W_SRCU = 100;
constexpr uint32_t N_SYNC = 104;
constexpr uint32_t SYNC_BYTES = 1792;

// ---------------------------------------------------------------- roles
constexpr uint32_t R_BAND = 1;
constexpr uint32_t R_FEED = 2;
constexpr uint32_t R_HUB = 4;
constexpr uint32_t R_KVR = 8;
constexpr uint32_t R_QF = 16;      // core (0, 8): runs VLMToLAMQFormer + action_in_proj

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
constexpr uint32_t A_Y0 = 10;      // proj_out slice (IN_T = 24)
constexpr uint32_t A_NY = 11;
constexpr uint32_t A_BPAD = 12;
constexpr uint32_t A_NIT = 13;
constexpr uint32_t A_IT0 = 14;     // 14..15: item = h * 16 + r
constexpr uint32_t A_IT1 = 15;
constexpr uint32_t A_HEAD = 16;
constexpr uint32_t A_RX0 = 17;
constexpr uint32_t A_RY0 = 18;
constexpr uint32_t A_RX1 = 19;
constexpr uint32_t A_RY1 = 20;
constexpr uint32_t A_RN = 21;
constexpr uint32_t A_FX = 22;
constexpr uint32_t A_FY = 23;
constexpr uint32_t A_COLY0 = 24;
constexpr uint32_t A_COLY1 = 25;
constexpr uint32_t A_ROWX0 = 26;
constexpr uint32_t A_ROWX1 = 27;
constexpr uint32_t A_NOCY0 = 28;   // 28..35 (8 band rows 0..7)
constexpr uint32_t A_P0B = 36;
constexpr uint32_t A_NPB = 37;
constexpr uint32_t A_P0I = 38;     // proj_in arena
constexpr uint32_t A_NPI = 39;
constexpr uint32_t A_P0O = 40;     // proj_out arena
constexpr uint32_t A_NPO = 41;
constexpr uint32_t A_P0M = 42;     // per-row (y=0..5) mod slice first page in mod arena
constexpr uint32_t A_NPM = 43;     // per-row mod slice pages per block (0 for y >= 6)
constexpr uint32_t A_MPAD = 44;    // per-row mod slice pad tiles
constexpr uint32_t N_RT_ARGS = 45;

// ---------------------------------------------------------------- common runtime args
constexpr uint32_t C_ALL_X0 = 0;
constexpr uint32_t C_ALL_Y0 = 1;
constexpr uint32_t C_ALL_X1 = 2;
constexpr uint32_t C_ALL_Y1 = 3;
constexpr uint32_t C_N_ALL = 4;
constexpr uint32_t C_HUB_X = 5;
constexpr uint32_t C_HUB_Y = 6;
constexpr uint32_t C_NL = 7;
constexpr uint32_t C_EPS_BLK = 8;  // 1e-6
constexpr uint32_t C_EPS_LN = 9;   // 1e-5 (last_ln & QFormer LN)
constexpr uint32_t C_VLM_M = 10;   // S_b // 32 (7..10)
constexpr uint32_t C_STAGE = 11;
constexpr uint32_t C_HT = 12;      // bf16 [256, 768] input h_t
constexpr uint32_t C_HVLM = 13;    // bf16 [S_b, 2048] input h_vlm
constexpr uint32_t C_ACTSEL = 14;  // bf16 [32, S_b] 0/1 act_placeholder selector
constexpr uint32_t C_POS = 15;     // fp32 [256, 1024] fixed 2D pos_embed
constexpr uint32_t C_CONST = 16;   // bf16 constants
constexpr uint32_t C_QFW = 17;     // bf16 QFormer weights [QF_NTILES * 32, 32]
constexpr uint32_t C_CBUF = 18;    // bf16 [32, 1024] staging for silu(c)
constexpr uint32_t C_LASTLN = 19;  // fp32 [48, 32] tiles: gamma(0..23) | beta(24..47)
constexpr uint32_t C_HT1 = 20;     // bf16 [256, 768] output h_t1_pred
constexpr uint32_t C_NBAND = 21;
constexpr uint32_t C_IARENA = 22;  // proj_in arena
constexpr uint32_t C_OARENA = 23;  // proj_out arena
constexpr uint32_t C_BARENA0 = 24; // 24..35 (12 shared block arenas: qkv+proj+fc1+fc2)
constexpr uint32_t C_MARENA0 = 36; // 36..47 (12 mod arenas: 6 AdaLN modulations parallelized across y=0..5)
constexpr uint32_t N_COMMON_ARGS = 48;

// ---------------------------------------------------------------- compile-time args
constexpr uint32_t CT_C = 0;
constexpr uint32_t CT_SLOTS = 1;
constexpr uint32_t CT_ACC0 = 2;

}  // namespace ldx
