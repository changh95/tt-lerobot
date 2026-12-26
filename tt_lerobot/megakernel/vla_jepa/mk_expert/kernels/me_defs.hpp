// SPDX-License-Identifier: Apache-2.0
//
// VLA-JEPA EXPERT megakernel: 16-layer DiT-B (inner=768, 12 heads x 64, RT=2 -> 64 tokens) x runtime N Euler steps
// on an 8x6 = 48 core grid (0.00% DRAM bank imbalance across all 8 Blackhole DRAM banks, bank = idx & 7).
//   - 1-hop direct 24 -> Hub 23 half-tile (2 KB, Faces 0&2) LN stats + HiFi2 + VectorMode::C Hub SFPU!
//   - Folded LN2 directly into FF0 (MK_LNF): x & stats ship simultaneously, FF0 matmuls overlap Hub stats!
//   - Fast degree-4 exp21 + VectorMode::R on r=0 att cores + hoisted SFPU inits + 64B DRAM ctrl_buf!
#pragma once
#include <cstdint>

namespace mex {

constexpr uint32_t GX = 8;
constexpr uint32_t GY = 6;
constexpr uint32_t NCORES = 48;
constexpr uint32_t DT = 24;        // inner 768 in tiles
constexpr uint32_t RT = 2;         // 64 DiT tokens = 2 row tiles
constexpr uint32_t NH = 12;        // heads
constexpr uint32_t HD_T = 2;       // head_dim 64
constexpr uint32_t FT = 96;        // ff 3072 in tiles
constexpr uint32_t KG_T = 48;      // 2 K-groups of 48 tiles each
constexpr uint32_t NBLK = 16;      // 16 DiT-B blocks (even=cross, odd=self)
constexpr uint32_t NCROSS = 8;
constexpr uint32_t COND_T = 64;    // cond 2048 in tiles
constexpr uint32_t HID_T = 32;     // state/decoder hidden 1024 in tiles
constexpr uint32_t PAGE_TILES = 8;
constexpr uint32_t MAX_STEPS = 16;

// ---------------------------------------------------------------- circular buffers (0..29)
constexpr uint32_t CB_W = 0;       // bfp8 weight ring (SLOTS pages)
constexpr uint32_t CB_XN = 1;      // bfp8 [48] x-hat / x landing (row-major r * DT + k)
constexpr uint32_t CB_O = 2;       // bfp8 [48] attn out (row-major r * DT + k) / h / s1 / d1 landing
constexpr uint32_t CB_FL = 3;      // bfp8 [128] K-group f landing (139,264 B); aliased by COND/A32/AP/S16
constexpr uint32_t CB_COND = 4;    // bf16 [68] view of CB_FL: cond [32, 2048] at 0..63
constexpr uint32_t CB_A32 = 5;     // fp32 [34] view of CB_FL (u32): att scores at 0..1
constexpr uint32_t CB_AP = 6;      // fp32 [34] view of CB_FL (FPU): softmax P at 2..3
constexpr uint32_t CB_S16 = 7;     // bf16 [68] view of CB_FL: att bf16 scores at 8..9
constexpr uint32_t CB_KV = 8;      // bf16 [32] L1-resident cross K/V: blk * 4 + kv * 2 + d
constexpr uint32_t CB_ST = 9;      // fp32 [24] 1-hop direct LN partial stats landing on Hub 23
constexpr uint32_t CB_CONST = 10;  // bf16 [N_CONST] shared constants
constexpr uint32_t CB_XR = 11;     // fp32 [2] owner residual slice x[0..1] (u32)
constexpr uint32_t CB_C0 = 12;     // fp32 [1] owner const0 (pos0 + state_token) (u32)
constexpr uint32_t CB_POS = 13;    // fp32 [2] owner [0]=pos0, [1]=future (u32)
constexpr uint32_t CB_MOD = 14;    // fp32 [4] owner double-buffered (1+scale, shift) or enc_b (u32)
constexpr uint32_t CB_SUM = 15;    // fp32 [4] owner [x0, x0^2, x1, x1^2] (FPU)
constexpr uint32_t CB_STO = 16;    // fp32 [1] owner packed partial stats [S0, Q0, S1, Q1] in cols 0,4,8,12 (Faces 0&2)
constexpr uint32_t CB_MR = 17;     // fp32 [4] [mu0, rstd0, mu1, rstd1] or LNF [rstd0, rstd1] (u32)
constexpr uint32_t CB_EXT = 18;    // bf16 [2] LNF [EXT0, EXT1] (FPU operand with bfp8 CB_W!)
constexpr uint32_t CB_PT = 19;     // fp32 [2] owner FF2 group-1 partial [r=0, r=1] (u32)
constexpr uint32_t CB_A = 20;      // fp32 [1] hub Euler state (u32)
constexpr uint32_t CB_QL = 21;     // bf16 [10] att [0..1]=q, [2..5]=k, [6..9]=v (owners: a_k at [0])
constexpr uint32_t CB_OUT16 = 22;  // bf16 [4] TRISC -> BRISC bf16 out
constexpr uint32_t CB_OUT32 = 23;  // fp32 [4] TRISC -> BRISC fp32 out
constexpr uint32_t CB_FO8 = 24;    // bfp8 [4] TRISC -> BRISC bfp8 out
constexpr uint32_t CB_M = 25;      // bf16 [1] att row max
constexpr uint32_t CB_MF = 26;     // fp32 [1] att row max bcast (u32)
constexpr uint32_t CB_STATE = 27;  // bf16 [1] state tile (LIBERO)
constexpr uint32_t CB_CTRL = 28;   // raw 64B: [num_steps, dt_bits]
constexpr uint32_t CB_SYNC = 29;   // raw sync words

constexpr uint32_t FL_CAP = 128;   // 128 * 1088 = 139,264 B = exact lcm(1088, 2048, 4096)
constexpr uint32_t COND_CAP = 68;  // 68 * 2048 = 139,264 B
constexpr uint32_t AP_CAP = 34;    // 34 * 4096 = 139,264 B
constexpr uint32_t S16_CAP = 68;   // 68 * 2048 = 139,264 B
constexpr uint32_t AP_P = 2;       // CB_AP tiles 2..3 (bytes 8..16 KB)
constexpr uint32_t S16_OFF = 8;    // CB_S16 tiles 8..9 (bytes 16..20 KB)
constexpr uint32_t QL_K0 = 2;
constexpr uint32_t QL_V0 = 6;
constexpr uint32_t CTRL_BYTES = 64;

// shared constants (CB_CONST)
constexpr uint32_t C_ONES = 0;
constexpr uint32_t C_IDENT = 1;
constexpr uint32_t C_E0 = 2;       // ones in col 0
constexpr uint32_t C_L0 = 3;       // ones in cols 0..3  (Face 0&2 ONLY!)
constexpr uint32_t C_L1 = 4;       // ones in cols 4..7  (Face 0&2 ONLY!)
constexpr uint32_t C_L2 = 5;       // ones in cols 8..11 (Face 0&2 ONLY!)
constexpr uint32_t C_L3 = 6;       // ones in cols 12..15 (Face 0&2 ONLY!)
constexpr uint32_t C_B0 = 7;       // 1/768 in row 0
constexpr uint32_t C_B1 = 8;       // 1/768 in row 4
constexpr uint32_t C_B2 = 9;       // 1/768 in row 8
constexpr uint32_t C_B3 = 10;      // 1/768 in row 12
constexpr uint32_t C_MASK0 = 11;   // self-attn additive mask on key tile 0
constexpr uint32_t C_ACTM = 12;    // 1.0 on rows 0..6 (all 32 cols)
constexpr uint32_t C_STM = 13;     // 1.0 on row 7 (all 32 cols)
constexpr uint32_t C_ACT_DT = 14;  // 1.0 on rows 0..6 x cols 0..6 (for Euler update)
constexpr uint32_t N_CONST = 15;

// ---------------------------------------------------------------- sync words (16 B apart)
constexpr uint32_t SYNC_STRIDE = 16;
constexpr uint32_t W_XN = 0;       // H_X -> all 48 cores: CB_XN gen
constexpr uint32_t W_XNO = 1;      // Hub -> 24 owners: CB_XN gen (cross block)
constexpr uint32_t W_XND1 = 2;     // H_X -> 32 D1 cores: CB_XN gen (output head)
constexpr uint32_t W_O = 3;        // Hub -> 24 owners: CB_O gen
constexpr uint32_t W_MR = 4;       // Hub -> 24 owners: CB_MR gen (AdaLN)
constexpr uint32_t W_MRA = 5;      // Hub -> all 48 cores: CB_MR/CB_LNE gen (folded LN2 for FF0!)
constexpr uint32_t W_F = 6;        // H_F0 / H_F1 -> group's 24 cores: CB_FL gen
constexpr uint32_t W_A = 7;        // Hub -> 24 owners: a_k landed in CB_QL[0]
constexpr uint32_t W_PT = 8;       // owner: FF2 group-1 partial gen
constexpr uint32_t W_KV = 9;       // 9..12: att core prologue cross K/V (4 senders)
constexpr uint32_t W_QL = 13;      // 13..16: att core per-sender q/k/v (2 cross or 4 self)
constexpr uint32_t W_STD = 18;     // 18..41: Hub 23 direct 24-owner stats deposits
constexpr uint32_t W_XND = 42;     // 42..65: H_X / Hub per-owner x_hat deposits (24)
constexpr uint32_t W_FD = 66;      // 66..89: H_F0 / H_F1 per-core f deposits (24)
constexpr uint32_t W_OD = 90;      // 90..121: Hub per-sender attn / h / s1 / d1 deposits (up to 32)
constexpr uint32_t W_SRC = 122;    // 122..133 local source words
constexpr uint32_t SRC_XN = 0;
constexpr uint32_t SRC_XNO = 1;
constexpr uint32_t SRC_XND1 = 2;
constexpr uint32_t SRC_O = 3;
constexpr uint32_t SRC_MR = 4;
constexpr uint32_t SRC_MRA = 5;
constexpr uint32_t SRC_F = 6;
constexpr uint32_t SRC_A = 7;
constexpr uint32_t SRC_U0 = 8;
constexpr uint32_t N_SYNC = 136;
constexpr uint32_t SYNC_BYTES = 2176;

// ---------------------------------------------------------------- roles
constexpr uint32_t R_OWN = 1;      // c < 24
constexpr uint32_t R_ATT = 2;      // c < 24 (0..11 r=0, 12..23 r=1)
constexpr uint32_t R_HUB = 4;      // c == 23 (7, 2)
constexpr uint32_t R_HX = 8;       // c == 47 (7, 5)
constexpr uint32_t R_D1 = 16;      // c < 32 (8x4 box (0,0)..(7,3))

// ---------------------------------------------------------------- per-core runtime args
constexpr uint32_t A_IDX = 0;
constexpr uint32_t A_ROLE = 1;
constexpr uint32_t A_BANK = 2;     // dedicated DRAM bank (idx & 7)
constexpr uint32_t A_ATT0_X = 3;   // NoC x/y of att core (h, r=0) for col n = idx % 24
constexpr uint32_t A_ATT0_Y = 4;
constexpr uint32_t A_ATT1_X = 5;   // NoC x/y of att core (h, r=1) for col n = idx % 24
constexpr uint32_t A_ATT1_Y = 6;
constexpr uint32_t A_OWN_X = 7;    // NoC x/y of paired owner n = idx - 24 (for bottom cores)
constexpr uint32_t A_OWN_Y = 8;
constexpr uint32_t A_CALL_P0 = 9;  // arena_call: first page in bank, pages, pad tiles
constexpr uint32_t A_CALL_NP = 10;
constexpr uint32_t A_CALL_PAD = 11;
constexpr uint32_t A_DIT_P0 = 12;  // arena_dit: first page in bank, pages per step, pad tiles
constexpr uint32_t A_DIT_NP = 13;
constexpr uint32_t A_DIT_PAD = 14;
constexpr uint32_t N_RT_ARGS = 15;

// ---------------------------------------------------------------- common runtime args
constexpr uint32_t C_ALL_X0 = 0;   // 8x6 box (0,0)..(7,5)
constexpr uint32_t C_ALL_Y0 = 1;
constexpr uint32_t C_ALL_X1 = 2;
constexpr uint32_t C_ALL_Y1 = 3;
constexpr uint32_t C_OWN_X0 = 4;   // 8x3 top box (0,0)..(7,2) = 24 owners & group 0
constexpr uint32_t C_OWN_Y0 = 5;
constexpr uint32_t C_OWN_X1 = 6;
constexpr uint32_t C_OWN_Y1 = 7;
constexpr uint32_t C_G1_X0 = 8;    // 8x3 bottom box (0,3)..(7,5) = 24 cores group 1
constexpr uint32_t C_G1_Y0 = 9;
constexpr uint32_t C_G1_X1 = 10;
constexpr uint32_t C_G1_Y1 = 11;
constexpr uint32_t C_D1_X0 = 12;   // 8x4 D1 box (0,0)..(7,3) = 32 cores
constexpr uint32_t C_D1_Y0 = 13;
constexpr uint32_t C_D1_X1 = 14;
constexpr uint32_t C_D1_Y1 = 15;
constexpr uint32_t C_HUB_X = 16;   // core 23 (7, 2)
constexpr uint32_t C_HUB_Y = 17;
constexpr uint32_t C_HX_X = 18;    // core 47 (7, 5)
constexpr uint32_t C_HX_Y = 19;
constexpr uint32_t C_HAS_STATE = 20;
constexpr uint32_t C_EPS_BLK = 21;
constexpr uint32_t C_EPS_OUT = 22;
constexpr uint32_t C_ARENA_CALL = 23;
constexpr uint32_t C_ARENA_DIT = 24;
constexpr uint32_t C_CONST = 25;
constexpr uint32_t C_POS = 26;     // fp32 [64, 768]: rows 0..31 = pos0, rows 32..63 = future
constexpr uint32_t C_STEPMOD = 27; // fp32 [MAX_STEPS * 17 * 2 * 32, 768]
constexpr uint32_t C_ENCB = 28;    // fp32 [MAX_STEPS * 32, 768]
constexpr uint32_t C_CTRL = 29;    // 64B uint32 [num_steps, dt_bits]
constexpr uint32_t C_COND = 30;    // bf16 [32, 2048]
constexpr uint32_t C_NOISE = 31;   // fp32 [32, 32]
constexpr uint32_t C_STATE = 32;   // bf16 [32, 32]
constexpr uint32_t C_OUT = 33;     // fp32 [32, 32]
constexpr uint32_t N_COMMON_ARGS = 34;

// ---------------------------------------------------------------- compile-time args
constexpr uint32_t CT_SLOTS = 0;
constexpr uint32_t CT_ACC0 = 1;

}  // namespace mex
