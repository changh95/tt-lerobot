// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// pi0_fast modular persistent megakernel: constants of the standalone PREFIX ENGINE
// (Stage 1 VISION: SigLIP-SO400M x 27 + projector; Stage 2 PREFIX: embedding + full 18L PaliGemma-2B prefill
// including Layer 17 o_proj + RMS2 + GeGLU + down + final RMSNorm -> out_hidden + 18 DRAM K/V caches).
// pe_geometry.py parses every `constexpr uint32_t NAME = <int>;` and `NAME = NCOL == 11 ? <int> : <int>;` line.
#pragma once
#include <cstdint>

namespace pe {

// ---------------------------------------------------------------- grid roles
#ifndef PE_NCOL
#define PE_NCOL 11
#endif
constexpr uint32_t NCOL = PE_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "the prefix engine runs on an 11 x 10 or 12 x 10 grid");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL == 11 ? 110 : 120;
constexpr uint32_t WF_Y = 8;
constexpr uint32_t IF_Y = 9;
constexpr uint32_t HUB_X = NCOL == 11 ? 10 : 11;
constexpr uint32_t HUB_Y = 9;

// ---------------------------------------------------------------- model constants (tiles)
constexpr uint32_t S_R = 8;
constexpr uint32_t S_D = 36;
constexpr uint32_t S_NQKV = 144;
constexpr uint32_t S_DCTX = 48;
constexpr uint32_t S_I = 136;
constexpr uint32_t S_KP = 19;
constexpr uint32_t S_L = 27;
constexpr uint32_t S_HEADS = 16;
constexpr uint32_t S_DH = 3;
constexpr uint32_t S_IMG = 8;
constexpr uint32_t V_D = 64;
constexpr uint32_t V_NQKV = 80;
constexpr uint32_t V_I = 512;
constexpr uint32_t V_L = 18;
constexpr uint32_t V_H = 8;
constexpr uint32_t V_DH = 8;
constexpr uint32_t V_PIECE = 16;
constexpr uint32_t S_PIECE = 12;
constexpr uint32_t S_PIECE_O = 16;
constexpr uint32_t S_PIECE_2 = 17;

// ---------------------------------------------------------------- op sequence
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_MM = 1;
constexpr uint32_t K_NORM = 2;
constexpr uint32_t K_ATTN = 3;
constexpr uint32_t K_EMBED = 4;

// op codes (what)
constexpr uint32_t W_PATCH = 1;
constexpr uint32_t W_SLN1 = 2;
constexpr uint32_t W_SQKV = 3;
constexpr uint32_t W_SATTN = 4;
constexpr uint32_t W_SO = 5;
constexpr uint32_t W_SLN2 = 6;
constexpr uint32_t W_SFC1 = 7;
constexpr uint32_t W_SFC2 = 8;
constexpr uint32_t W_POSTLN = 9;
constexpr uint32_t W_PROJ = 10;
constexpr uint32_t W_EMBED = 11;
constexpr uint32_t W_VRMS1 = 12;
constexpr uint32_t W_VQKV = 13;
constexpr uint32_t W_VATTN = 14;
constexpr uint32_t W_VO = 15;
constexpr uint32_t W_VRMS2 = 16;
constexpr uint32_t W_VGU = 17;
constexpr uint32_t W_VDOWN = 18;
constexpr uint32_t W_VFINAL = 19;

constexpr uint32_t OPS_PER_LAYER = 7;
constexpr uint32_t OP_S0 = 1;
constexpr uint32_t OP_POSTLN = 190;
constexpr uint32_t OP_PROJ = 191;
constexpr uint32_t OP_EMBED = 192;
constexpr uint32_t OP_V0 = 193;
constexpr uint32_t OP_VFINAL = 319;
constexpr uint32_t N_OPS = 320;  // full 18L (ops 193..318) + final RMSNorm (op 319)

// matmul modes
constexpr uint32_t MM_R = 0;
constexpr uint32_t MM_S = 1;

// epilogues
constexpr uint32_t E_NONE = 0;
constexpr uint32_t E_BIAS = 1;
constexpr uint32_t E_BIAS_GELU = 2;
constexpr uint32_t E_RES = 3;
constexpr uint32_t E_RES_BIAS = 4;
constexpr uint32_t E_ROPE = 5;
constexpr uint32_t E_GEGLU = 6;
constexpr uint32_t E_POS = 7;

// norm kinds
constexpr uint32_t N_RMS = 0;
constexpr uint32_t N_LN = 1;
constexpr uint32_t NCG_S = 6;
constexpr uint32_t NCG_V = 4;

// ---------------------------------------------------------------- circular buffers (standalone 0..30)
constexpr uint32_t P_IN0 = 0;
constexpr uint32_t P_IN08 = 1;
constexpr uint32_t P_W8 = 2;
constexpr uint32_t P_W16 = 3;
constexpr uint32_t P_S16 = 4;
constexpr uint32_t P_S32 = 5;
constexpr uint32_t P_PART = 6;
constexpr uint32_t P_O16 = 7;
constexpr uint32_t P_O8 = 8;
constexpr uint32_t P_O32 = 9;
constexpr uint32_t P_X32 = 10;
constexpr uint32_t P_SCR = 11;
constexpr uint32_t P_R = 12;
constexpr uint32_t P_Q = 13;
constexpr uint32_t P_KV8 = 14;
constexpr uint32_t P_KV16 = 15;
constexpr uint32_t P_MSK = 16;
constexpr uint32_t P_SS = 17;
constexpr uint32_t P_M = 18;
constexpr uint32_t P_MF = 19;
constexpr uint32_t P_L = 20;
constexpr uint32_t P_OP = 21;
constexpr uint32_t P_PM = 22;
constexpr uint32_t P_PL = 23;
constexpr uint32_t P_D = 24;
constexpr uint32_t P_CONST = 25;
constexpr uint32_t P_RM = 26;
constexpr uint32_t P_TOK = 27;
constexpr uint32_t P_SYNC = 28;
constexpr uint32_t P_OPD = 29;
constexpr uint32_t P_ARENA = 30;
constexpr uint32_t P_FIRST = 0;
constexpr uint32_t P_LAST = 30;

// ---------------------------------------------------------------- op descriptor (P_OPD page, uint32 words)
constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_WHAT = 1;
constexpr uint32_t OD_MODE = 2;
constexpr uint32_t OD_RPB = 3;
constexpr uint32_t OD_KT = 4;
constexpr uint32_t OD_PIECE = 5;
constexpr uint32_t OD_NP = 6;
constexpr uint32_t OD_P0 = 7;
constexpr uint32_t OD_EPI = 8;
constexpr uint32_t OD_FID = 9;
constexpr uint32_t OD_WBF16 = 10;
constexpr uint32_t OD_NKIND = 11;
constexpr uint32_t OD_NK = 12;
constexpr uint32_t OD_NITEMS = 13;
constexpr uint32_t OD_IT0 = 14;
constexpr uint32_t OD_WSLOTS = 15;
constexpr uint32_t OD_A = 16;
constexpr uint32_t OA_IN0 = 0;
constexpr uint32_t OA_W = 1;
constexpr uint32_t OA_S16 = 2;
constexpr uint32_t OA_S32 = 3;
constexpr uint32_t OA_O16 = 4;
constexpr uint32_t OA_O8 = 5;
constexpr uint32_t OA_O32 = 6;
constexpr uint32_t OA_PART = 7;
constexpr uint32_t OA_X32 = 8;
constexpr uint32_t OA_SCR = 9;
constexpr uint32_t OA_R = 10;
constexpr uint32_t OA_Q = 11;
constexpr uint32_t OA_KV = 12;
constexpr uint32_t OA_MSK = 13;
constexpr uint32_t OA_SS = 14;
constexpr uint32_t OA_M = 15;
constexpr uint32_t OA_OP = 16;
constexpr uint32_t OA_PM = 17;
constexpr uint32_t OA_PL = 18;
constexpr uint32_t OA_D = 19;
constexpr uint32_t OA_CST = 20;
constexpr uint32_t OA_RM = 21;
constexpr uint32_t OA_TOK = 22;
constexpr uint32_t OA_N = 23;
constexpr uint32_t OD_N = 39;

constexpr uint32_t PC_ONES = 0;
constexpr uint32_t PC_MEAN_V = 1;
constexpr uint32_t PC_MEAN_S = 2;
constexpr uint32_t PC_IDENT = 3;
constexpr uint32_t PC_ZERO = 4;
constexpr uint32_t PC_N = 5;

// ---------------------------------------------------------------- sync words (P_SYNC, 16 B apart)
constexpr uint32_t PSTRIDE = 16;
constexpr uint32_t PS_GO = 0;
constexpr uint32_t PS_ARR = 1;
constexpr uint32_t PS_NCDONE = 2;
constexpr uint32_t PS_OPK = 3;
constexpr uint32_t PS_W_VAL = 4;
constexpr uint32_t PS_NR = 5;
constexpr uint32_t PS_I_VAL = 6;
constexpr uint32_t PS_SRC_GO = 7;
constexpr uint32_t PS_SRC_W = 8;
constexpr uint32_t PS_SRC_I = 9;
constexpr uint32_t PS_DBG = 10;
constexpr uint32_t PS_W_RDY0 = 16;
constexpr uint32_t PS_I_RDY0 = 24;
constexpr uint32_t PS_SRC_KV = NCOL == 11 ? 35 : 73;
constexpr uint32_t PS_KV_VAL0 = NCOL == 11 ? 36 : 74;
constexpr uint32_t KVF_X0 = NCOL == 11 ? 7 : 8;
constexpr uint32_t PS_N = 40;
constexpr uint32_t PS_DIAG = 40;
constexpr uint32_t PS_TSTAMP = 44;
constexpr uint32_t PS_SHARE = 48;
constexpr uint32_t PS_IV0 = 64;
constexpr uint32_t PS_IV_N = 8;
constexpr uint32_t PS_KVX = 72;
constexpr uint32_t PS_WORDS = NCOL == 11 ? 73 : 78;

// ---------------------------------------------------------------- common runtime args (standalone from 0)
constexpr uint32_t PA_OPFIRST = 0;
constexpr uint32_t PA_DBGSTOP = 1;
constexpr uint32_t PA_REPS = 2;
constexpr uint32_t PA_TRISC_N = 3;
constexpr uint32_t PA_X_S = 3;
constexpr uint32_t PA_XN_S = 4;
constexpr uint32_t PA_QKV_S = 5;
constexpr uint32_t PA_CTX_S = 6;
constexpr uint32_t PA_H_S = 7;
constexpr uint32_t PA_X_V = 8;
constexpr uint32_t PA_XN_V = 9;
constexpr uint32_t PA_Q_V = 10;
constexpr uint32_t PA_CTX_V = 11;
constexpr uint32_t PA_H_V = 12;
constexpr uint32_t PA_IM2COL = 13;
constexpr uint32_t PA_TOK = 14;
constexpr uint32_t PA_EMB = 15;
constexpr uint32_t PA_VMASK = 16;
constexpr uint32_t PA_COSQ = 17;
constexpr uint32_t PA_SINQ = 18;
constexpr uint32_t PA_COSK = 19;
constexpr uint32_t PA_SINK = 20;
constexpr uint32_t PA_POS = 21;
constexpr uint32_t PA_SVEC = 22;
constexpr uint32_t PA_VVEC = 23;
constexpr uint32_t PA_GVEC = 24;
constexpr uint32_t PA_CONST = 25;
constexpr uint32_t PA_WPATCH = 26;
constexpr uint32_t PA_WPROJ = 27;
constexpr uint32_t PA_DIAG = 28;
constexpr uint32_t PA_TIMES = 29;
constexpr uint32_t PA_CTRL = 30;        // [16] uint32 ROW_MAJOR: ctrl[4] = bos_row to extract at W_VFINAL
constexpr uint32_t PA_OUT_HIDDEN = 31;  // [1, 2048] bf16 ROW_MAJOR: post-RMSNorm hidden state at bos_row
constexpr uint32_t PA_K_ADDR = 32;      // 32..49: 18 DRAM K cache addresses
constexpr uint32_t PA_V_ADDR = 50;      // 50..67: 18 DRAM V cache addresses
constexpr uint32_t PA_NOCX0 = 68;       // 68 .. 68 + NCOL - 1
constexpr uint32_t PA_BRISC_N = NCOL == 11 ? 79 : 80;
constexpr uint32_t PA_WS = NCOL == 11 ? 79 : 80;       // 27 SigLIP layer arenas
constexpr uint32_t PA_WV = NCOL == 11 ? 106 : 107;     // 18 VLM layer arenas (bfp8)
constexpr uint32_t PA_WV16 = NCOL == 11 ? 124 : 125;   // 18 VLM QKV layer arenas (bf16)
constexpr uint32_t PA_N = NCOL == 11 ? 142 : 143;

// ---------------------------------------------------------------- per-core runtime args (standalone from 0)
constexpr uint32_t PR_X = 0;
constexpr uint32_t PR_Y = 1;
constexpr uint32_t PR_LIN = 2;
constexpr uint32_t PR_WFX = 3;
constexpr uint32_t PR_WFY = 4;
constexpr uint32_t PR_IFX = 5;
constexpr uint32_t PR_IFY = 6;
constexpr uint32_t PR_HUBX = 7;
constexpr uint32_t PR_HUBY = 8;
constexpr uint32_t PR_COLX = 9;
constexpr uint32_t PR_COLY0 = 10;
constexpr uint32_t PR_ROWY = 11;
constexpr uint32_t PR_ROWX0 = 12;
constexpr uint32_t PR_ROWX1 = 13;
constexpr uint32_t PR_GX0 = 14;
constexpr uint32_t PR_GY0 = 15;
constexpr uint32_t PR_GX1 = 16;
constexpr uint32_t PR_GY1 = 17;
constexpr uint32_t PR_NOCY0 = 18;  // 18..27
constexpr uint32_t PR_N = 28;

// ---------------------------------------------------------------- compile-time args (standalone from 0)
constexpr uint32_t PT_MT = 0;
constexpr uint32_t PT_PT = 1;
constexpr uint32_t PT_RV = 2;
constexpr uint32_t PT_LT = 3;
constexpr uint32_t PT_NTOK = 4;
constexpr uint32_t PT_EPS_V = 5;
constexpr uint32_t PT_EPS_S = 6;
constexpr uint32_t PT_EMB_SCALE = 7;
constexpr uint32_t PT_ARENA = 8;
constexpr uint32_t PT_IMG = 9;
constexpr uint32_t PT_NCG = 10;
constexpr uint32_t PT_NNORM = 11;
constexpr uint32_t PT_ACC = 12;  // TensorAccessorArgs: DRAM interleaved, then KV cache
constexpr uint32_t PT_N = 12;

}  // namespace pe
