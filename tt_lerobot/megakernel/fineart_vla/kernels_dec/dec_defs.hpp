// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// FineART-VLA Stage 3B (SUBTASK_DECODE):
//   - 1-Column-Per-DRAM-Bank 64-core topology (dynamic east_x via NOC_0 optimal workers -> works on Chip 2 east_x=5 & 0/1/3 east_x=6!)
//   - Zero-barrier continuous depth-8 trid bfp8 weight streaming across all 18 Gemma-2B layers
//   - 3-camera + long-prompt prefix attention (MAX_PRE_PER_CH=6 -> up to 36 prefix tile rows = 1,152 tokens!)
//   - Full 257,152-vocab on-device ct=4 lm_head (bfp8 via DEC_LM_BFP8=1 OR exact bf16 HiFi4 via DEC_LM_BFP8=0)
//   - On-device <loc>/FAST token suppression, greedy argmax, and early EOS stop inside ONE Metal trace!
#pragma once
#include <cstdint>

namespace dec {

#ifndef DEC_NCOL
#define DEC_NCOL 11
#endif
constexpr uint32_t NCOL = DEC_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "SUBTASK_DECODE runs on an 11 x 10 or 12 x 10 grid");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL == 11 ? 110 : 120;

// Dedicated hub cores in column NCOL-1 (disjoint from both west 0..3 & east east_x..east_x+3 on all chips!)
constexpr uint32_t H0_X = NCOL == 11 ? 10 : 11;
constexpr uint32_t H0_Y = 9;
constexpr uint32_t H1_X = NCOL == 11 ? 10 : 11;
constexpr uint32_t H1_Y = 8;
constexpr uint32_t KL_X = NCOL == 11 ? 10 : 11;
constexpr uint32_t KL_Y = 7;

// ---------------------------------------------------------------- model constants (Gemma-2B, tiles)
constexpr uint32_t D_T = 64;             // hidden 2048
constexpr uint32_t H_Q = 8;              // query heads
constexpr uint32_t H_KV = 1;             // KV heads (MQA)
constexpr uint32_t DH_T = 8;             // head_dim 256
constexpr uint32_t MLP_T = 512;          // intermediate 16384
constexpr uint32_t N_LAYERS = 18;        // Gemma-2B layers
constexpr uint32_t N_KGROUPS = 8;        // 8 rows (y=0..7) x 8 dedicated bank columns = 64 compute cores
constexpr uint32_t KG_H_TILES = 64;      // h tiles per row K-group (8 * 64 = 512)
constexpr uint32_t N_PRE_CH = 6;         // prefix attention chunks (rows y = 0..5)
constexpr uint32_t DEC_CH = 6;           // decode attention chunk (row y = 6)
constexpr uint32_t N_ATTN_CH = 7;        // total attention chunks merged by (ci, 0)
constexpr uint32_t MAX_PRE_PER_CH = 6;   // up to ptv=36 (1,152 prefix tokens -> 3 cams + 384 tok or 4 cams + 128 tok!)
constexpr uint32_t MAX_DEC_PASS = 2;     // <= 64 tokens = 1 pass, 65..128 tokens = 2 passes
constexpr uint32_t DPAGE_T = 16;         // tiles per bfp8 weight streaming page (16 * 1088 = 17,408 B)
constexpr uint32_t LM_PAGE_T = 8;        // tiles per bf16 lm_head page (8 * 2048 = 16,384 B exact NoC burst!)
constexpr uint32_t W8_RING_PAGES = 9;    // 9 pages = 144 bfp8 tiles = 156.7 KB/core (> depth-8 trid, keeps all 18 KV caches in L1!)
constexpr uint32_t W16_RING_PAGES = 9;   // 9 pages = 72 bf16 tiles = 147 KB/core (> depth-8 trid for bf16 lm_head)
constexpr uint32_t N_BANKS = 8;
constexpr uint32_t VOCAB_TILES = 8036;   // 257,152 / 32 = 8,036 exact tiles
constexpr uint32_t LM_CT = 4;            // 4 output tiles (128 vocab tokens) per lm_head group!
constexpr uint32_t OUT_TOK_WORDS = 272;  // [n_gen, t_start, t_tok0, t_end, tok_0..tok_255, pad...]

constexpr uint32_t T16 = 2048;
constexpr uint32_t T8 = 1088;
constexpr uint32_t T32 = 4096;

// Runtime execution mode flags in ctrl[6]
constexpr uint32_t MODE_INIT_LMHEAD = 1;   // run initial on-device 257k lm_head on PREFIX out_hidden -> tok_0
constexpr uint32_t MODE_LOOP_LMHEAD = 2;   // run on-device 257k lm_head + argmax after every 18L decode step
constexpr uint32_t MODE_STOP_ON_EOS = 4;   // break early when generated token == eos_token_id
constexpr uint32_t MODE_WRITE_HIDDEN = 8;  // write final r_final * x_final to DRAM out_hidden (single-step / temp>0)

// ---------------------------------------------------------------- circular buffers (0..33)
// Every CB capacity is an exact multiple of its push/pop count -> rd_ptr == wr_ptr == cbase ALWAYS!
constexpr uint32_t CB_IN0 = 0;      // bf16 64: raw x / x_mid / ctx / x_final broadcast
constexpr uint32_t CB_HG = 1;       // bf16 64: row h slice (Down in0)
constexpr uint32_t CB_W8 = 2;       // bfp8 160 (10p x 16): continuous depth-8 trid 18L (+ optional bfp8 lm_head)
constexpr uint32_t CB_W16 = 3;      // bf16 72 (9p x 8): continuous depth-8 trid bf16 HiFi4 257k lm_head
constexpr uint32_t CB_ROPE = 4;     // bf16 4: per-step RoPE [cos0, sin0, cos1, sin1]
constexpr uint32_t CB_QKVO = 5;     // bf16 2: pair core output
constexpr uint32_t CB_Q = 6;        // bf16 8: head Q
constexpr uint32_t CB_KSV = 7;      // bf16 16: KL landing K (8) + V (8)
constexpr uint32_t CB_KV8 = 8;      // bfp8 96 (2*6*8): prefix chunk K (48) + V (48)
constexpr uint32_t CB_KV16 = 9;     // bf16 32 (2*2*8): decode chunk K (16) + V (16)
constexpr uint32_t CB_MSK = 10;     // bf16 6: attention key mask
constexpr uint32_t CB_SS = 11;      // bf16 6: flash scores / P
constexpr uint32_t CB_M = 12;       // bf16 1: row max
constexpr uint32_t CB_M2 = 13;      // bf16 1: c=6 2-pass merged m_tot
constexpr uint32_t CB_OP = 14;      // bf16 16: local flash O part (8 tiles per pass)
constexpr uint32_t CB_MLOC = 15;    // bf16 2: local flash m
constexpr uint32_t CB_LLOC = 16;    // fp32 2: local flash l (UnpackToDestFp32)
constexpr uint32_t CB_PART = 17;    // bf16 48 (6*8): merger landing O parts for y=1..6
constexpr uint32_t CB_PM = 18;      // bf16 6: merger landing m for y=1..6
constexpr uint32_t CB_PL = 19;      // fp32 6: merger landing l for y=1..6 (UnpackToDestFp32)
constexpr uint32_t CB_SPILL = 20;   // fp32 7: merger weight spill (UnpackToDestFp32)
constexpr uint32_t CB_D = 21;       // fp32 7: merge weights (FPU operand)
constexpr uint32_t CB_CTXO = 22;    // bf16 8: merger ctx output (and c=6 2-pass merged O_tot)
constexpr uint32_t CB_XRES = 23;    // fp32 2: owner residual ping-pong (UnpackToDestFp32)
constexpr uint32_t CB_XS = 24;      // bf16 2: owner x / x_mid / out_hidden staging
constexpr uint32_t CB_H = 25;       // bf16 8: MLP core local h (8 tiles)
constexpr uint32_t CB_DP = 26;      // fp32 4: Down ct=4 partial staging (FULL fp32)
constexpr uint32_t CB_RED = 27;     // fp32 8: owner 8-way Down reduce landing (FULL fp32, UnpackToDestFp32)
constexpr uint32_t CB_CONST = 28;   // bf16 4: ONES, ONES/2048, IDENT, ZERO
constexpr uint32_t CB_SCR = 29;     // fp32 2: H0 RMS x^2 scratch
constexpr uint32_t CB_ROUT = 30;    // bf16 1: H0 r output & consumer r landing
constexpr uint32_t CB_S_OUT = 31;   // fp32 8 (2 x 4): double-buffered ct=4 lm_head fp32 logits + c=6 l_tot
constexpr uint32_t CB_EMB = 32;     // bf16 1: owner per-step token embed tile
constexpr uint32_t CB_SYNC = 33;    // raw 4096 B: sync words (1KB) + argmax (1KB) + out_tok (1.1KB)
constexpr uint32_t N_CBS = 34;

constexpr uint32_t CONST_ONES = 0;
constexpr uint32_t CONST_MEAN = 1;  // 1/2048 in every element
constexpr uint32_t CONST_IDENT = 2;
constexpr uint32_t CONST_ZERO = 3;
constexpr uint32_t N_CONSTS = 4;

// ---------------------------------------------------------------- sync words (16 B apart in CB_SYNC[0..1023])
constexpr uint32_t DSTRIDE = 16;
constexpr uint32_t DS_X_ARR = 1;
constexpr uint32_t DS_X_RDY = 2;
constexpr uint32_t DS_X_FLAG = 3;
constexpr uint32_t DS_R_FLAG = 4;
constexpr uint32_t DS_XM_ARR = 5;
constexpr uint32_t DS_XM_RDY = 6;
constexpr uint32_t DS_XM_FLAG = 7;
constexpr uint32_t DS_RP_FLAG = 8;
constexpr uint32_t DS_Q_ARR = 9;
constexpr uint32_t DS_Q_RDY = 10;
constexpr uint32_t DS_Q_FLAG = 11;
constexpr uint32_t DS_KV_ARR = 12;
constexpr uint32_t DS_DKV_RDY = 13;
constexpr uint32_t DS_DKV_FLAG = 14;
constexpr uint32_t DS_KV_FLAG = 15;
constexpr uint32_t DS_KV_RDY = 16;
constexpr uint32_t DS_PART_ARR = 17;
constexpr uint32_t DS_CTX_ARR = 18;
constexpr uint32_t DS_CTX_RDY = 19;
constexpr uint32_t DS_CTX_FLAG = 20;
constexpr uint32_t DS_H_ARR = 21;
constexpr uint32_t DS_H_RDY = 22;
constexpr uint32_t DS_H_FLAG = 23;
constexpr uint32_t DS_RED_ARR = 24;
constexpr uint32_t DS_LM_RDY = 25;
constexpr uint32_t DS_LM_FLAG = 26;
constexpr uint32_t DS_LM_ARR = 27;
constexpr uint32_t DS_TOK_FLG = 28;
constexpr uint32_t DS_SRC0 = 30;      // 30..37: sender-local mcast flag sources (8 slots)
constexpr uint32_t DS_CTRL = 40;      // 40..43 (64 B, 64B-aligned): ctrl_buf[0..15]
constexpr uint32_t DS_TOK_MSG = 44;   // 44 (16 B): [next_tok_id, done, step_next, 0]
constexpr uint32_t DS_DBG = 48;       // 48..51: debug words
constexpr uint32_t DS_WORDS = 64;

// Byte offsets inside CB_SYNC (total 4,096 B!)
constexpr uint32_t CB_SYNC_BYTES = 4096;
constexpr uint32_t DS_ARGMAX_OFF = 1024;   // 64 * 16 B = 1024 B: [max_ord_i32, best_tok_id_u32, 0, 0]
constexpr uint32_t DS_OUT_TOK_OFF = 2048;  // 272 * 4 B = 1088 B: out_tokens staging on H0

// ---------------------------------------------------------------- role bits
constexpr uint32_t DR_MAIN = 1;       // 64 compute cores (ci=0..7, y=0..7): Owner + O_proj + MLP + lm_head
constexpr uint32_t DR_PAIR = 2;       // 40 QKV pair cores (ci=0..7, y=0..4)
constexpr uint32_t DR_UNIT = 4;       // 56 Attention units (ci=0..7, y=0..6)
constexpr uint32_t DR_PREUNIT = 8;    // 48 Prefix attention units (ci=0..7, y=0..5)
constexpr uint32_t DR_DECUNIT = 16;   // 8 Decode attention units (ci=0..7, y=6)
constexpr uint32_t DR_MERGER = 32;    // 8 Mergers + Q-leaders (ci=0..7, y=0)
constexpr uint32_t DR_DKVLEAD = 64;   // (0, 6): decode KV row leader
constexpr uint32_t DR_ROWLEAD = 128;  // (0, y=0..7): MLP row AllGather leader
constexpr uint32_t DR_H0 = 256;       // (H0_X, H0_Y): x/x_mid + RMS r + argmax + EOS hub
constexpr uint32_t DR_H1 = 512;       // (H1_X, H1_Y): ctx hub
constexpr uint32_t DR_KL = 1024;      // (KL_X, KL_Y): decode K/V append hub

constexpr uint32_t PK_Q = 0;
constexpr uint32_t PK_K = 1;
constexpr uint32_t PK_V = 2;

// ---------------------------------------------------------------- per-core runtime args
constexpr uint32_t DA_CI = 0;          // compute column index (0..7)
constexpr uint32_t DA_Y = 1;           // row index (0..9)
constexpr uint32_t DA_ROLE = 2;
constexpr uint32_t DA_PKIND = 3;       // PK_Q / PK_K / PK_V
constexpr uint32_t DA_PJ = 4;          // pair j (0..3)
constexpr uint32_t DA_OWNER_M = 5;     // owner index (0..63 = ci * 8 + y)
constexpr uint32_t DA_LM_TILE0 = 6;    // starting vocab tile index (0..8035) owned by this core
constexpr uint32_t DA_LM_GROUPS = 7;   // number of ct=4 vocab groups (31 or 32) owned by this core
constexpr uint32_t DA_BANK = 8;        // dedicated DRAM bank (0..7, 1 column per bank!)
constexpr uint32_t DA_OFF8 = 9;        // byte offset in per-layer w8 arena
constexpr uint32_t DA_PAGES8 = 10;     // bfp8 pages/layer (108 for y=0..4, 100 for y=5..7)
constexpr uint32_t DA_OFF_LM = 11;     // byte offset in w_lm arena (bfp8 or bf16)
constexpr uint32_t DA_PAGES_LM = 12;   // pages for lm_head (16*groups if bfp8, 32*groups if bf16)
constexpr uint32_t DA_COL0X = 13;      // NoC x of (COLS[ci], 0)
constexpr uint32_t DA_COL0Y = 14;      // NoC y of (COLS[ci], 0)
constexpr uint32_t DA_ROW0X = 15;      // NoC x of (0, y)
constexpr uint32_t DA_ROW0Y = 16;      // NoC y of (0, y)
constexpr uint32_t DA_NOCX = 17;       // this core's NoC x
constexpr uint32_t DA_NOCY = 18;       // this core's NoC y
constexpr uint32_t DA_COL_Y0 = 19;     // NoC y range of (COLS[ci], 0..6)
constexpr uint32_t DA_COL_Y1 = 20;
constexpr uint32_t DA_NOCY0 = 21;      // 21..28: NoC y of rows 0..7 in THIS column (Down partial scatter)
constexpr uint32_t DA_N_RT = 29;

// ---------------------------------------------------------------- common runtime args
constexpr uint32_t DC_ALL_X0 = 0;      // whole grid (0..NCOL-1, 0..9)
constexpr uint32_t DC_ALL_Y0 = 1;
constexpr uint32_t DC_ALL_X1 = 2;
constexpr uint32_t DC_ALL_Y1 = 3;
constexpr uint32_t DC_PW_X0 = 4;       // 20 west pair cores (0..3, 0..4)
constexpr uint32_t DC_PW_Y0 = 5;
constexpr uint32_t DC_PW_X1 = 6;
constexpr uint32_t DC_PW_Y1 = 7;
constexpr uint32_t DC_PE_X0 = 8;       // 20 east pair cores (east_x..east_x+3, 0..4)
constexpr uint32_t DC_PE_Y0 = 9;
constexpr uint32_t DC_PE_X1 = 10;
constexpr uint32_t DC_PE_Y1 = 11;
constexpr uint32_t DC_MW_X0 = 12;      // 32 west main cores (0..3, 0..7)
constexpr uint32_t DC_MW_Y0 = 13;
constexpr uint32_t DC_MW_X1 = 14;
constexpr uint32_t DC_MW_Y1 = 15;
constexpr uint32_t DC_ME_X0 = 16;      // 32 east main cores (east_x..east_x+3, 0..7)
constexpr uint32_t DC_ME_Y0 = 17;
constexpr uint32_t DC_ME_X1 = 18;
constexpr uint32_t DC_ME_Y1 = 19;
constexpr uint32_t DC_RW_X0 = 20;      // row west x range (0..3)
constexpr uint32_t DC_RW_X1 = 21;
constexpr uint32_t DC_RE_X0 = 22;      // row east x range (east_x..east_x+3)
constexpr uint32_t DC_RE_X1 = 23;
constexpr uint32_t DC_DROW_Y = 24;     // NoC y of row 6
constexpr uint32_t DC_H0_X = 25;
constexpr uint32_t DC_H0_Y = 26;
constexpr uint32_t DC_H1_X = 27;
constexpr uint32_t DC_H1_Y = 28;
constexpr uint32_t DC_KL_X = 29;
constexpr uint32_t DC_KL_Y = 30;
constexpr uint32_t DC_DKVL_X = 31;     // (0, 6) NoC coords
constexpr uint32_t DC_DKVL_Y = 32;
constexpr uint32_t DC_CTRL = 33;
constexpr uint32_t DC_EMB = 34;
constexpr uint32_t DC_ROPE = 35;
constexpr uint32_t DC_VMASK = 36;
constexpr uint32_t DC_CMASK = 37;
constexpr uint32_t DC_CONST = 38;
constexpr uint32_t DC_OUT_HIDDEN = 39;
constexpr uint32_t DC_WLM = 40;        // 8-bank full 257,152-vocab lm_head arena (bfp8 or bf16)!
constexpr uint32_t DC_OUT_TOKENS = 41; // [1, 272] uint32 ROW_MAJOR out_tokens
constexpr uint32_t DC_W8 = 42;         // 42..59 (18 per-layer unified bfp8 arenas)
constexpr uint32_t DC_PRE_K = 60;      // 60..77 (18 prefix K caches, L1/DRAM bfp8)
constexpr uint32_t DC_PRE_V = 78;      // 78..95 (18 prefix V caches, L1/DRAM bfp8)
constexpr uint32_t DC_DEC_K = 96;      // 96..113 (18 decode K caches, DRAM bf16)
constexpr uint32_t DC_DEC_V = 114;     // 114..131 (18 decode V caches, DRAM bf16)
constexpr uint32_t DC_N_COMMON = 132;

// ---------------------------------------------------------------- compile-time args
constexpr uint32_t DT_EPS = 0;        // fp32 bits of 1e-6
constexpr uint32_t DT_EMB_SCALE = 1;  // fp32 bits of sqrt(2048)
constexpr uint32_t DT_ACC = 2;        // TensorAccessorArgs: DRAM interleaved, then pre_kv (L1/DRAM)

}  // namespace dec
