// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// pi0 expert megakernel (Stage 3: PI0_EXPERT): constants shared by the three RISC kernels AND by the host.
// geometry.py parses every `constexpr uint32_t NAME = <int>;` line of this file so host and kernels never disagree.
// Keep one definition per line, integer literals only.
#pragma once
#include <cstdint>

namespace mk {

// ---------------------------------------------------------------- model constants
constexpr uint32_t D_T = 32;        // expert width 1024 in tiles
constexpr uint32_t NH = 8;          // q heads
constexpr uint32_t GRID_ROWS = 10;  // worker grid rows (geometry.GRID[1]): a head column holds <= 10 units
constexpr uint32_t DH_T = 8;        // head_dim 256 in tiles
constexpr uint32_t MLP_T = 128;     // mlp_dim 4096 in tiles
constexpr uint32_t N_LAYERS = 18;
constexpr uint32_t N_STEPS = 16;    // max runtime denoising steps (1..16)
constexpr uint32_t N_GEN = 288;     // N_STEPS * N_LAYERS

// ---------------------------------------------------------------- circular buffers (ids 0..31)
// Every CB exists on every core of the program with the same size, so a CB's base address is identical on every
// core: remote writers address a peer's CB by their own local base.
constexpr uint32_t CB_IN0 = 0;     // bf16 64*RT: x / x_mid (32*RT tiles) + r (RT tiles at 32*RT) | ctx (64*RT)
constexpr uint32_t CB_W8 = 1;      // bfp8 ring: step-invariant folded qkv / up|gate weight pages (8 tiles per page)
constexpr uint32_t CB_W16 = 2;     // bf16 ring: o_proj / down pages; H0: W_fused_in(4), W_at2(128), W_out'(4), b_out(1)
constexpr uint32_t CB_WC = 3;      // bf16 ring: H0 per-step [b_fused_in[s](4), side(W_state,b_state,b_at2)(16)]
constexpr uint32_t CB_RTOK = 4;    // token: r has landed in CB_IN0 (BRISC -> TRISC)
constexpr uint32_t CB_QKVO = 5;    // bf16 2*RT: pair core output [r][2] (dh tiles j, j+4)
constexpr uint32_t CB_TAB = 6;     // bf16 4*RT: pair core RoPE tables [r][cos j, cos j+4, sin j, sin j+4]
constexpr uint32_t CB_Q = 7;       // bf16 8*RT: roped Q of the column's head [r][d]; H0 prologue: noise
constexpr uint32_t CB_KSV = 8;     // bf16 16*RT: suffix K [r][d] then suffix V [r][d]
constexpr uint32_t CB_KV = 9;      // bfp8 2*CHT*8: this unit's prefix K [i][d] then V [i][d]
constexpr uint32_t CB_MASK = 10;   // bf16 (ROWLOOP?RT:1)*CHT: 2D state/action mask tiles; H0 prologue: state_in (1 tile)
constexpr uint32_t CB_S = 11;      // bf16 CHT: scores, then P in place
constexpr uint32_t CB_M = 12;      // bf16 1: row max (column vector, col 0)
constexpr uint32_t CB_MF = 13;     // bf16 1: row max broadcast over columns (full tile)
constexpr uint32_t CB_L = 14;      // fp32 1: row sum of P, full tile (UnpackToDestFp32)
constexpr uint32_t CB_OP = 15;     // bf16 8: unnormalised O part [d]
constexpr uint32_t CB_PART = 16;   // bf16 8*(NCH-1): merger landing O parts [i][d]; H0: x_new/h_at row 0 (32 tiles)
constexpr uint32_t CB_PM = 17;     // bf16 NCH-1: merger landing m (full tiles)
constexpr uint32_t CB_PL = 18;     // fp32 NCH-1: merger landing l (UnpackToDestFp32)
constexpr uint32_t CB_D = 19;      // fp32 NCH: merge weights diag(s_i) (FPU operand)
constexpr uint32_t CB_CTXO = 20;   // bf16 8: merger output ctx[r, h] [d]
constexpr uint32_t CB_XRES = 21;   // fp32 RT: owner residual x[:, n] (UnpackToDestFp32); H0: Euler state x_t
constexpr uint32_t CB_XS = 22;     // bf16 RT: owner x / x_mid staging (sent to H0)
constexpr uint32_t CB_H = 23;      // bf16 2*RT: MLP core h [r][2]
constexpr uint32_t CB_HG = 24;     // bf16 16*RT: row h slice [r][16]; H0: x_new/h_at row 1 (32 tiles)
constexpr uint32_t CB_DP = 25;     // bf16 4*RT: down partial [n][r]
constexpr uint32_t CB_RED = 26;    // bf16 8*RT: owner reduce landing [kg][r] (FPU operand)
constexpr uint32_t CB_CONST = 27;  // bf16 6: ONES, ONES/1024, IDENT, ZERO, M_ROW0, M_ROWS1
constexpr uint32_t CB_SCR = 28;    // fp32 2: scratch (FPU operand)
constexpr uint32_t CB_SCR16 = 29;  // bf16 RT: H0 scratch (x_t bf16, r_f)
constexpr uint32_t CB_ROUT = 30;   // bf16 RT: H0 r output / final output staging
constexpr uint32_t CB_SYNC = 31;   // raw: sync words, SYNC_STRIDE bytes each
constexpr uint32_t N_CBS = 32;

constexpr uint32_t CONST_ONES = 0;
constexpr uint32_t CONST_MEAN = 1;    // 1/1024 in every element
constexpr uint32_t CONST_IDENT = 2;
constexpr uint32_t CONST_ZERO = 3;
constexpr uint32_t CONST_MROW0 = 4;   // row 0 = 1.0, rows 1..31 = 0.0 (selects state token in suffix row 0)
constexpr uint32_t CONST_MROWS1 = 5;  // row 0 = 0.0, rows 1..31 = 1.0 (selects action tokens in suffix rows 1..31)
constexpr uint32_t N_CONST = 6;

constexpr uint32_t PAGE_TILES = 8;
constexpr uint32_t W8_PAGES = 32;
constexpr uint32_t W16_PAGES = 2;
constexpr uint32_t WC_PAGES = 2;

// H0 per-step page counts:
//   W16 (step-invariant): W_fused_in (4) + W_out' (4) + b_out (1) = 9 pages
//   WC  (per-step s)    : b_fused_in[s] (4) = 4 pages
constexpr uint32_t H0_W16_PAGES = 9;
constexpr uint32_t H0_WC_PAGES = 4;

// ---------------------------------------------------------------- sync words (index into CB_SYNC, 16 B apart)
constexpr uint32_t SYNC_STRIDE = 16;
constexpr uint32_t S_X_FLAG = 0;
constexpr uint32_t S_R_FLAG = 1;
constexpr uint32_t S_XM_FLAG = 2;
constexpr uint32_t S_RP_FLAG = 3;
constexpr uint32_t S_CTX_FLAG = 4;
constexpr uint32_t S_Q_FLAG = 5;
constexpr uint32_t S_KV_FLAG = 6;
constexpr uint32_t S_H_FLAG = 7;
constexpr uint32_t S_X_ARR = 8;
constexpr uint32_t S_XM_ARR = 9;
constexpr uint32_t S_X_RDY = 10;
constexpr uint32_t S_XM_RDY = 11;
constexpr uint32_t S_CTX_ARR = 12;
constexpr uint32_t S_CTX_RDY = 13;
constexpr uint32_t S_Q_ARR = 14;
constexpr uint32_t S_Q_RDY = 15;
constexpr uint32_t S_KV_ARR = 16;
constexpr uint32_t S_KV_QDONE = 17;
constexpr uint32_t S_KV_RDY = 18;
constexpr uint32_t S_PART_ARR = 19;
constexpr uint32_t S_H_ARR = 20;
constexpr uint32_t S_H_RDY = 21;
constexpr uint32_t S_RED_ARR = 22;
constexpr uint32_t S_SRC0 = 24;
constexpr uint32_t S_DBG = 32;
constexpr uint32_t S_KVM_FLAG = 36;
constexpr uint32_t S_KVM_RDY = 37;
constexpr uint32_t S_PRT_FLAG = 38;
constexpr uint32_t S_HAT_RDY = 39;
constexpr uint32_t S_HAT_FLAG = 40;
constexpr uint32_t S_XN_ARR = 41;
constexpr uint32_t S_CTRL = 44;     // 44..47 (64B, 64B-aligned!): runtime [ngen, dt_bits] broadcast at boot from C_CTRL
constexpr uint32_t N_SYNC = 48;

// ---------------------------------------------------------------- role bits
constexpr uint32_t R_PAIR = 1;
constexpr uint32_t R_UNIT = 2;
constexpr uint32_t R_MERGER = 4;
constexpr uint32_t R_QLEAD = 8;
constexpr uint32_t R_KL = 16;
constexpr uint32_t R_OWNER = 32;
constexpr uint32_t R_MLP = 64;
constexpr uint32_t R_ROWLEAD = 128;
constexpr uint32_t R_H0 = 256;
constexpr uint32_t R_H1 = 512;
constexpr uint32_t R_XRECV = 1024;
constexpr uint32_t R_LASTCH = 2048;

constexpr uint32_t PK_Q = 0;
constexpr uint32_t PK_K = 1;
constexpr uint32_t PK_V = 2;

// ---------------------------------------------------------------- per-core runtime args (same on every RISC)
constexpr uint32_t A_ROLE = 0;
constexpr uint32_t A_PAIR_KIND = 1;
constexpr uint32_t A_PAIR_J = 2;
constexpr uint32_t A_HEAD = 3;
constexpr uint32_t A_PAIR_DX = 4;
constexpr uint32_t A_PAIR_DY = 5;
constexpr uint32_t A_PAIR_DT = 6;
constexpr uint32_t A_UNIT_R = 7;
constexpr uint32_t A_UNIT_KC = 8;
constexpr uint32_t A_UNIT_NPRE = 9;
constexpr uint32_t A_MERGER_X = 10;
constexpr uint32_t A_MERGER_Y = 11;
constexpr uint32_t A_QLEAD_X = 12;
constexpr uint32_t A_QLEAD_Y = 13;
constexpr uint32_t A_COL_X0 = 14;
constexpr uint32_t A_COL_Y0 = 15;
constexpr uint32_t A_COL_X1 = 16;
constexpr uint32_t A_COL_Y1 = 17;
constexpr uint32_t A_OWNER_N = 18;
constexpr uint32_t A_ROWL_X = 19;
constexpr uint32_t A_ROWL_Y = 20;
constexpr uint32_t A_ROW_X0 = 21;
constexpr uint32_t A_ROW_Y0 = 22;
constexpr uint32_t A_ROW_X1 = 23;
constexpr uint32_t A_ROW_Y1 = 24;
constexpr uint32_t A_MLP_KG = 25;
constexpr uint32_t A_MLP_NG = 26;
constexpr uint32_t A_OWNX0 = 27;
constexpr uint32_t A_OWNY0 = 31;
constexpr uint32_t A_BANK = 35;
constexpr uint32_t A_W8_OFF = 36;
constexpr uint32_t A_W8_PAGES = 37;
constexpr uint32_t A_W16_OFF = 38;
constexpr uint32_t A_W16_PAGES = 39;
constexpr uint32_t A_WC_OFF = 40;
constexpr uint32_t A_WC_PAGES = 41;
constexpr uint32_t A_UNIT_KT0 = 42;
constexpr uint32_t N_RT_ARGS = 43;
constexpr uint32_t A_KVM_LX = 43;
constexpr uint32_t A_KVM_LY = 44;
constexpr uint32_t A_KVM_X0 = 45;
constexpr uint32_t A_KVM_Y0 = 46;
constexpr uint32_t A_KVM_X1 = 47;
constexpr uint32_t A_KVM_Y1 = 48;

// ---------------------------------------------------------------- common runtime args
// Kept at N_COMMON_ARGS = 108 with C_K_ADDR = 70 / C_V_ADDR = 88 for exact binary compatibility with kernels_p2/.
constexpr uint32_t C_H0_X = 0;
constexpr uint32_t C_H0_Y = 1;
constexpr uint32_t C_H1_X = 2;
constexpr uint32_t C_H1_Y = 3;
constexpr uint32_t C_KL_X = 4;
constexpr uint32_t C_KL_Y = 5;
constexpr uint32_t C_RX_X0 = 6;
constexpr uint32_t C_RX_Y0 = 7;
constexpr uint32_t C_RX_X1 = 8;
constexpr uint32_t C_RX_Y1 = 9;
constexpr uint32_t C_RM_X0 = 10;
constexpr uint32_t C_RM_Y0 = 11;
constexpr uint32_t C_RM_X1 = 12;
constexpr uint32_t C_RM_Y1 = 13;
constexpr uint32_t C_RO_X0 = 14;
constexpr uint32_t C_RO_Y0 = 15;
constexpr uint32_t C_RO_X1 = 16;
constexpr uint32_t C_RO_Y1 = 17;
constexpr uint32_t C_RK_X0 = 18;
constexpr uint32_t C_RK_Y0 = 19;
constexpr uint32_t C_RK_X1 = 20;
constexpr uint32_t C_RK_Y1 = 21;
constexpr uint32_t C_RA_X0 = 22;
constexpr uint32_t C_RA_Y0 = 23;
constexpr uint32_t C_RA_X1 = 24;
constexpr uint32_t C_RA_Y1 = 25;
constexpr uint32_t C_N_RX = 26;
constexpr uint32_t C_N_XRDY = 27;
constexpr uint32_t C_N_CORES = 28;
constexpr uint32_t C_MASK = 29;
constexpr uint32_t C_COSQ = 30;
constexpr uint32_t C_SINQ = 31;
constexpr uint32_t C_COSK = 32;
constexpr uint32_t C_SINK = 33;
constexpr uint32_t C_NOISE = 34;
constexpr uint32_t C_OUT = 35;
constexpr uint32_t C_CONSTS = 36;
constexpr uint32_t C_DEBUG = 37;        // generations run: 18 * num_steps (runtime)
constexpr uint32_t C_W8_ADDR = 38;      // step-invariant shared w8 arena
constexpr uint32_t C_W16_ADDR = 39;     // step-invariant shared w16 arena
constexpr uint32_t C_H0_WC_ADDR = 40;   // H0 per-step [b_fused_in[s], side] arena
constexpr uint32_t C_STATE = 41;        // state_in [1, 32, 32] bf16 L1 (row 0 = normalized padded state)
constexpr uint32_t C_MASK_STRIDE = 42;  // column tiles per row tile of 2D exp_mask [1, 1, S, mask_width]
constexpr uint32_t C_OWNER_SIDE = 43;   // owner_side [1, 1, 32, 96*32] bf16 DRAM: per-owner [W_state, b_state, b_at2]
constexpr uint32_t C_CTRL = 44;         // ctrl_buf [1, 16] uint32 ROW_MAJOR DRAM: [ngen, dt_bits] (runtime, trace-safe!)
constexpr uint32_t C_K_ADDR = 70;       // 70..87: per-layer K caches
constexpr uint32_t C_V_ADDR = 88;       // 88..105: per-layer V caches
constexpr uint32_t C_DBGOUT = 106;      // debug output: residual x [S, 1024]
constexpr uint32_t C_DT_BITS = 107;     // Euler dt (-1 / num_steps) as fp32 bits (runtime)
constexpr uint32_t N_COMMON_ARGS = 108;

// ---------------------------------------------------------------- compile-time args (same list on every kernel)
constexpr uint32_t CT_RT = 0;        // suffix row tiles (2 for S=64, 1 for S=32)
constexpr uint32_t CT_PT = 1;        // prefix key tiles
constexpr uint32_t CT_CHT = 2;       // key tiles per chunk
constexpr uint32_t CT_NCH = 3;       // key chunks (units per (head, row))
constexpr uint32_t CT_EPS_BITS = 4;  // RMS eps as fp32 bits
constexpr uint32_t CT_ACC0 = 5;      // TensorAccessorArgs start (cache, mask, table, noise, out, consts, dbg, state)

}  // namespace mk
