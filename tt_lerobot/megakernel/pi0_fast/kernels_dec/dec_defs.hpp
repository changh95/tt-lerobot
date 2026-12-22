// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// pi0_fast Stage 3 (FAST_DECODE): persistent 1-token 18L Gemma-2B KV-cache decode megakernel on 11x10 / 12x10 grid.
// dec_geometry.py parses every `constexpr uint32_t NAME = <int>;` and `NCOL == 11 ? a : b` line.
#pragma once
#include <cstdint>

namespace dec {

#ifndef DEC_NCOL
#define DEC_NCOL 11
#endif
constexpr uint32_t NCOL = DEC_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "FAST_DECODE runs on an 11 x 10 or 12 x 10 grid");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL == 11 ? 110 : 120;
constexpr uint32_t HUB_X = NCOL == 11 ? 10 : 11;
constexpr uint32_t HUB_Y = 9;

// ---------------------------------------------------------------- model constants (Gemma-2B, tiles)
constexpr uint32_t D_T = 64;          // hidden 2048
constexpr uint32_t H_Q = 8;           // query heads
constexpr uint32_t H_KV = 1;          // KV heads (MQA)
constexpr uint32_t DH_T = 8;          // head_dim 256
constexpr uint32_t MLP_T = 512;       // intermediate 16384
constexpr uint32_t N_LAYERS = 18;     // Gemma-2B layers
constexpr uint32_t N_PRE_CH = 6;      // prefix attention chunks (rows y = 0..5)
constexpr uint32_t DEC_CH = 6;        // decode attention chunk (row y = 6)
constexpr uint32_t N_ATTN_CH = 7;     // total attention chunks merged by (h, 0)
constexpr uint32_t MAX_PRE_PER_CH = 6;
constexpr uint32_t MAX_DEC_PASS = 4;  // decode tiles per flash_part pass (<= 128 tokens = 1 pass, 129..256 = 2 passes)
constexpr uint32_t DPAGE_T = 16;      // tiles per weight streaming page
constexpr uint32_t W_SLOTS = 4;       // pages in weight ring (64 tiles)
constexpr uint32_t N_BANKS = 8;

constexpr uint32_t T16 = 2048;
constexpr uint32_t T8 = 1088;
constexpr uint32_t T32 = 4096;

// ---------------------------------------------------------------- circular buffers (0..31)
constexpr uint32_t CB_IN0 = 0;     // bf16 64: x_norm / ctx broadcast
constexpr uint32_t CB_HG = 1;      // bf16 64: row h slice (down in0)
constexpr uint32_t CB_W16 = 2;     // bf16 64: QKV weight ring (4 pages x 16)
constexpr uint32_t CB_W8 = 3;      // bfp8 64: O / UG / Down weight ring (4 pages x 16)
constexpr uint32_t CB_ROPE = 4;    // bf16 4: resident RoPE [cos0, sin0, cos1, sin1]
constexpr uint32_t CB_QKVO = 5;    // bf16 2: pair core output
constexpr uint32_t CB_Q = 6;       // bf16 8: head Q
constexpr uint32_t CB_KV8 = 7;     // bfp8 96: prefix chunk K (48) + V (48)
constexpr uint32_t CB_KV16 = 8;    // bf16 64: decode chunk K (32) + V (32)
constexpr uint32_t CB_MSK = 9;     // bf16 6: attention key mask
constexpr uint32_t CB_SS = 10;     // bf16 6: flash scores / P
constexpr uint32_t CB_M = 11;      // bf16 1: row max (and c=6 2-pass merged m_tot)
constexpr uint32_t CB_OP = 12;     // bf16 16: local flash O part (8 tiles per pass)
constexpr uint32_t CB_MLOC = 13;   // bf16 2: local flash m
constexpr uint32_t CB_LLOC = 14;   // fp32 2: local flash l (UnpackToDestFp32)
constexpr uint32_t CB_PART = 15;   // bf16 56: merger landing O parts [7][8]
constexpr uint32_t CB_PM = 16;     // bf16 7: merger landing m
constexpr uint32_t CB_PL = 17;     // fp32 7: merger landing l (UnpackToDestFp32)
constexpr uint32_t CB_SPILL = 18;  // fp32 8: merger weight spill (UnpackToDestFp32)
constexpr uint32_t CB_D = 19;      // fp32 8: merge weights diag(w) (FPU operand)
constexpr uint32_t CB_CTXO = 20;   // bf16 8: merger ctx output (and c=6 2-pass merged O_tot)
constexpr uint32_t CB_XRES = 21;   // fp32 2: owner residual ping-pong (UnpackToDestFp32)
constexpr uint32_t CB_XS = 22;     // bf16 2: owner staging / RoPE scratch
constexpr uint32_t CB_R = 23;      // fp32 1: owner RMS r (UnpackToDestFp32)
constexpr uint32_t CB_SCR = 24;    // fp32 2: x^2 FPU scratch
constexpr uint32_t CB_S_OUT = 25;  // fp32 1: owner s_m / col sum / c=6 2-pass l_tot
constexpr uint32_t CB_SUM = 26;    // fp32 8: col leader / HUB sum landing (UnpackToDestFp32)
constexpr uint32_t CB_H = 27;      // bf16 8: MLP core local h
constexpr uint32_t CB_DP = 28;     // fp32 2: Down partial staging
constexpr uint32_t CB_RED = 29;    // fp32 8: owner Down reduce landing (UnpackToDestFp32)
constexpr uint32_t CB_CONST = 30;  // bf16 3: ONES, IDENT, ZERO
constexpr uint32_t CB_SYNC = 31;   // raw 1024 B: sync words + ctrl staging
constexpr uint32_t CB_EMB = 32;    // bf16 1: boot token embed (NCRISC -> TRISC, strict SPSC)
constexpr uint32_t CB_M2 = 33;     // bf16 1: c=6 2-pass merged m_tot (TRISC -> BRISC, strict SPSC)
constexpr uint32_t N_CBS = 34;

constexpr uint32_t CONST_ONES = 0;
constexpr uint32_t CONST_IDENT = 1;
constexpr uint32_t CONST_ZERO = 2;
constexpr uint32_t N_CONSTS = 3;

// ---------------------------------------------------------------- sync words (16 B apart in CB_SYNC, 64 slots = 1024 B)
constexpr uint32_t DSTRIDE = 16;
constexpr uint32_t DS_GO = 0;        // global barrier go
constexpr uint32_t DS_ARR = 1;       // HUB global barrier arrivals
constexpr uint32_t DS_NCDONE = 2;    // local NCRISC phase done
constexpr uint32_t DS_SRC_GO = 3;    // HUB mcast source for barrier
constexpr uint32_t DS_SRC_F = 4;     // sender-local mcast flag source
constexpr uint32_t DS_COL_ARR = 5;   // col leader (x, 0): 8 owner s_m deposits
constexpr uint32_t DS_HUB_ARR = 6;   // HUB: 8 col-sum deposits
constexpr uint32_t DS_R_FLAG = 7;    // owners: r landed in CB_R
constexpr uint32_t DS_X_ARR = 8;     // HUB: 64 owner x_norm deposits
constexpr uint32_t DS_X_FLAG = 9;    // QKV / MLP cores: x_norm landed in CB_IN0
constexpr uint32_t DS_Q_ARR = 10;    // Q leader (h, 0): 4 pair Q deposits
constexpr uint32_t DS_Q_FLAG = 11;   // attn units: Q landed in CB_Q
constexpr uint32_t DS_KV_FLAG = 12;  // attn units: K/V/mask landed in CB_KV8/16 + CB_MSK
constexpr uint32_t DS_PART_ARR = 13; // merger (h, 0): 7 chunk part deposits
constexpr uint32_t DS_CTX_ARR = 14;  // HUB: 8 merger ctx deposits
constexpr uint32_t DS_CTX_FLAG = 15; // main cores: ctx landed in CB_IN0
constexpr uint32_t DS_H_ARR = 16;    // row leader (0, y): 8 MLP h deposits
constexpr uint32_t DS_H_FLAG = 17;   // row cores: h slice landed in CB_HG
constexpr uint32_t DS_RED_ARR = 18;  // owner: 8 Down partial deposits
constexpr uint32_t DS_CTRL_FLG = 19; // all cores: ctrl landed
constexpr uint32_t DS_CTRL = 24;     // 24..27 (64 B): [token_id, step, cur_pos, ptv, bos_row, ...]
constexpr uint32_t DS_DBG = 32;      // 32..35: debug words
constexpr uint32_t DS_WORDS = 64;

// ---------------------------------------------------------------- role bits
constexpr uint32_t DR_MAIN = 1;       // x in 0..7, y in 0..7 (owner, O_proj, MLP)
constexpr uint32_t DR_PAIR = 2;       // x in 0..9, y in 0..3 (QKV)
constexpr uint32_t DR_UNIT = 4;       // x in 0..7, y in 0..6 (Attention unit)
constexpr uint32_t DR_MERGER = 8;     // x in 0..7, y == 0 (Attention merger + Q leader + Col RMS leader)
constexpr uint32_t DR_KVLEAD = 16;    // x == 0, y in 0..6 (KV chunk row leader)
constexpr uint32_t DR_ROWLEAD = 32;   // x == 0, y in 0..7 (MLP row leader)
constexpr uint32_t DR_HUB = 64;       // (HUB_X, HUB_Y)

// ---------------------------------------------------------------- per-core runtime args
constexpr uint32_t DA_X = 0;
constexpr uint32_t DA_Y = 1;
constexpr uint32_t DA_ROLE = 2;
constexpr uint32_t DA_BANK16 = 3;   // QKV bank (0..7)
constexpr uint32_t DA_OFF16 = 4;    // QKV byte offset in bank
constexpr uint32_t DA_BANK8 = 5;    // O/UG/D bank (0..7)
constexpr uint32_t DA_OFF8 = 6;     // O/UG/D byte offset in bank
constexpr uint32_t DA_HUBX = 7;
constexpr uint32_t DA_HUBY = 8;
constexpr uint32_t DA_COL0X = 9;    // NoC x of (x, 0) (col leader / Q leader / merger)
constexpr uint32_t DA_COL0Y = 10;   // NoC y of (x, 0)
constexpr uint32_t DA_ROW0X = 11;   // NoC x of (0, y) (row leader / KV leader)
constexpr uint32_t DA_ROW0Y = 12;   // NoC y of (0, y)
constexpr uint32_t DA_NOCX = 13;    // this core's NoC x
constexpr uint32_t DA_NOCY0 = 14;   // 14..23: NoC y of rows 0..9 in this column
constexpr uint32_t DA_N_RT = 24;

// ---------------------------------------------------------------- common runtime args
constexpr uint32_t DC_ALL_X0 = 0;   // whole grid rect (0..NCOL-1, 0..9)
constexpr uint32_t DC_ALL_Y0 = 1;
constexpr uint32_t DC_ALL_X1 = 2;
constexpr uint32_t DC_ALL_Y1 = 3;
constexpr uint32_t DC_MAIN_X0 = 4;  // 64 main cores rect (0..7, 0..7)
constexpr uint32_t DC_MAIN_Y0 = 5;
constexpr uint32_t DC_MAIN_X1 = 6;
constexpr uint32_t DC_MAIN_Y1 = 7;
constexpr uint32_t DC_PAIR_X0 = 8;  // 40 pair cores rect (0..9, 0..3)
constexpr uint32_t DC_PAIR_Y0 = 9;
constexpr uint32_t DC_PAIR_X1 = 10;
constexpr uint32_t DC_PAIR_Y1 = 11;
constexpr uint32_t DC_ROW7_X0 = 12; // NoC x of col 0
constexpr uint32_t DC_ROW7_X1 = 13; // NoC x of col 7
constexpr uint32_t DC_CTRL = 14;
constexpr uint32_t DC_EMB = 15;
constexpr uint32_t DC_ROPE = 16;
constexpr uint32_t DC_VMASK = 17;
constexpr uint32_t DC_CMASK = 18;
constexpr uint32_t DC_CONST = 19;
constexpr uint32_t DC_OUT_HIDDEN = 20;
constexpr uint32_t DC_W16 = 21;     // 21..38 (18 per-layer QKV bf16 arenas)
constexpr uint32_t DC_W8 = 39;      // 39..56 (18 per-layer O/UG/Down bfp8 arenas)
constexpr uint32_t DC_PRE_K = 57;   // 57..74 (18 prefix K caches, bfp8)
constexpr uint32_t DC_PRE_V = 75;   // 75..92 (18 prefix V caches, bfp8)
constexpr uint32_t DC_DEC_K = 93;   // 93..110 (18 decode K caches, bf16)
constexpr uint32_t DC_DEC_V = 111;  // 111..128 (18 decode V caches, bf16)
constexpr uint32_t DC_N_COMMON = 129;

// ---------------------------------------------------------------- compile-time args
constexpr uint32_t DT_EPS = 0;        // fp32 bits of 1e-6
constexpr uint32_t DT_EMB_SCALE = 1;  // fp32 bits of sqrt(2048)
constexpr uint32_t DT_ACC = 2;        // TensorAccessorArgs for DRAM interleaved

}  // namespace dec
