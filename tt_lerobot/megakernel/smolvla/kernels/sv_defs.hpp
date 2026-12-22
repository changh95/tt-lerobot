// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (SMOL_VISION) persistent megakernel: constants, op sequence, and L1 arena layouts.
// Runs 12L SigLIP-768 + PostLN + 4x4 Pixel-Shuffle + Linear Connector (12288 -> 960) over
// NUM_CAMERAS cameras in ONE persistent ttnn.generic_op program on 11x10 (or 12x10) Blackhole.
// Weights: PatchEmbed in bf16 (CB_W16); 12L SigLIP & Connector in bfp8 (CB_W8) for 2x DRAM/NoC BW.
#pragma once
#include <cstdint>
#include "smol_common.hpp"

#ifndef SMOL_NCOL
#define SMOL_NCOL 11
#endif

namespace sv {

constexpr uint32_t NCOL = SMOL_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "SMOL_VISION runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 8;
constexpr uint32_t IF_Y = 9;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ SigLIP-768 model constants (tiles)
constexpr uint32_t S_R = 8;
constexpr uint32_t S_M = 32;
constexpr uint32_t S_D = 24;
constexpr uint32_t S_NQKV = 72;
constexpr uint32_t S_I = 96;
constexpr uint32_t S_HEADS = 12;
constexpr uint32_t S_HD = 2;
constexpr uint32_t S_L = 12;
constexpr uint32_t NCG_S = 3;
constexpr uint32_t S_ATT_G = 8;
constexpr uint32_t S_SHUF_M = 2;
constexpr uint32_t S_SHUF_K = 384;
constexpr uint32_t V_D = 30;

constexpr uint32_t S_PIECE_PAT = 8;   // PatchEmbed (bf16): 24 / 8 = 3 pages/pair (32 KB)
constexpr uint32_t S_PIECE_24 = 12;   // SigLIP QKV/O/FC1 (bfp8): 24 / 12 = 2 pages/pair (26 KB)
constexpr uint32_t S_PIECE_96 = 16;   // SigLIP FC2 (bfp8): 96 / 16 = 6 pages/pair (34.8 KB)
constexpr uint32_t S_PIECE_CN = 16;   // Connector (bfp8): 384 / 16 = 24 K-blocks (34.8 KB)

// Per-layer bias vector offsets in SVEC (bf16 row-broadcast tiles): layer * SV_N + ...
constexpr uint32_t SV_BQKV = 0;
constexpr uint32_t SV_BO = 72;
constexpr uint32_t SV_BFC1 = 96;
constexpr uint32_t SV_BFC2 = 192;
constexpr uint32_t SV_N = 216;

// ------------------------------------------------------------------ op sequence (per camera)
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_MM = 1;
constexpr uint32_t K_NORM = 2;
constexpr uint32_t K_ATTN = 3;
constexpr uint32_t K_SHUF = 4;

constexpr uint32_t W_PATCH = 1;
constexpr uint32_t W_SLN1 = 2;
constexpr uint32_t W_SQKV = 3;
constexpr uint32_t W_SATTN = 4;
constexpr uint32_t W_SO = 5;
constexpr uint32_t W_SLN2 = 6;
constexpr uint32_t W_SFC1 = 7;
constexpr uint32_t W_SFC2 = 8;
constexpr uint32_t W_POSTLN = 9;
constexpr uint32_t W_PSHUF = 10;
constexpr uint32_t W_CONN = 11;

constexpr uint32_t OPS_PER_LAYER = 7;
constexpr uint32_t OP_S0 = 1;
constexpr uint32_t OP_POSTLN = OP_S0 + S_L * OPS_PER_LAYER;  // 85
constexpr uint32_t OP_PSHUF = OP_POSTLN + 1;                 // 86
constexpr uint32_t OP_CONN = OP_PSHUF + 1;                   // 87
constexpr uint32_t N_OPS_CAM = OP_CONN + 1;                  // 88

constexpr uint32_t MM_R = 0;
constexpr uint32_t MM_S = 1;

constexpr uint32_t E_POS = 1;
constexpr uint32_t E_BIAS = 2;
constexpr uint32_t E_BIAS_GELU = 3;
constexpr uint32_t E_RES_BIAS = 4;

// ------------------------------------------------------------------ circular buffers (0..22)
constexpr uint32_t CB_IN0 = 0;     // bf16 in0
constexpr uint32_t CB_W8 = 1;      // bfp8 weights (12L SigLIP + Connector)
constexpr uint32_t CB_W16 = 2;     // bf16 weights (PatchEmbed)
constexpr uint32_t CB_S16 = 3;     // bf16 side (pos / bias)
constexpr uint32_t CB_S32 = 4;     // fp32 side (residual, UnpackToDestFp32)
constexpr uint32_t CB_PART = 5;    // fp32 partials (MM_S, UnpackToDestFp32)
constexpr uint32_t CB_O16 = 6;     // bf16 out
constexpr uint32_t CB_O32 = 7;     // fp32 out
constexpr uint32_t CB_X32 = 8;     // fp32 norm input (FPU operand)
constexpr uint32_t CB_SCR = 9;     // fp32 norm scratch (FPU operand)
constexpr uint32_t CB_R = 10;      // fp32 norm stats exchange (FPU operand)
constexpr uint32_t CB_Q = 11;      // bf16 attn Q
constexpr uint32_t CB_KV = 12;     // bf16 attn K|V
constexpr uint32_t CB_SS = 13;     // bf16 attn scores / P
constexpr uint32_t CB_M = 14;      // bf16 row max
constexpr uint32_t CB_OP = 15;     // bf16 chunk O parts
constexpr uint32_t CB_PM = 16;     // bf16 chunk m parts
constexpr uint32_t CB_PL = 17;     // fp32 chunk l parts (UnpackToDestFp32)
constexpr uint32_t CB_D = 18;      // fp32 merge weights (FPU operand)
// Static CBs (never re-pointed):
constexpr uint32_t CB_CONST = 19;  // bf16 resident constants (CST_N = 3 tiles)
constexpr uint32_t CB_SYNC = 20;   // raw sync words
constexpr uint32_t CB_OPD = 21;    // raw op descriptors NCRISC -> TRISC
constexpr uint32_t CB_ARENA = 22;  // raw contiguous L1 arena
constexpr uint32_t N_CBS = 23;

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
constexpr uint32_t OD_WBF16 = 9;
constexpr uint32_t OD_WSLOTS = 10;
constexpr uint32_t OD_A = 11;
constexpr uint32_t OA_IN0 = 0;
constexpr uint32_t OA_W = 1;
constexpr uint32_t OA_S16 = 2;
constexpr uint32_t OA_S32 = 3;
constexpr uint32_t OA_PART = 4;
constexpr uint32_t OA_O16 = 5;
constexpr uint32_t OA_O32 = 6;
constexpr uint32_t OA_X32 = 7;
constexpr uint32_t OA_SCR = 8;
constexpr uint32_t OA_R = 9;
constexpr uint32_t OA_Q = 10;
constexpr uint32_t OA_KV = 11;
constexpr uint32_t OA_SS = 12;
constexpr uint32_t OA_M = 13;
constexpr uint32_t OA_OP = 14;
constexpr uint32_t OA_PM = 15;
constexpr uint32_t OA_PL = 16;
constexpr uint32_t OA_D = 17;
constexpr uint32_t OA_N = 18;
constexpr uint32_t OD_N = OD_A + OA_N;  // 29

// ------------------------------------------------------------------ sync words
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_GO = 0;
constexpr uint32_t S_ARR = 1;
constexpr uint32_t S_NCDONE = 2;
constexpr uint32_t S_OPK = 3;
constexpr uint32_t S_W_VAL = 4;
constexpr uint32_t S_I_VAL = 5;
constexpr uint32_t S_NR = 6;
constexpr uint32_t S_KVX = 7;
constexpr uint32_t S_SRC_GO = 8;
constexpr uint32_t S_SRC_W = 9;
constexpr uint32_t S_SRC_I = 10;
constexpr uint32_t S_W_RDY0 = 16;
constexpr uint32_t S_I_RDY0 = 24;
constexpr uint32_t S_IV0 = 36;
constexpr uint32_t S_SHARE = 48;
constexpr uint32_t S_WORDS = 64;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_NUM_CAMS = 0;
constexpr uint32_t CT_EPS_S = 1;
constexpr uint32_t CT_ARENA = 2;
constexpr uint32_t CT_ACC = 3;

// ------------------------------------------------------------------ per-core runtime args
constexpr uint32_t R_X = 0;
constexpr uint32_t R_Y = 1;
constexpr uint32_t R_LIN = 2;
constexpr uint32_t R_WFX = 3;
constexpr uint32_t R_WFY = 4;
constexpr uint32_t R_IFX = 5;
constexpr uint32_t R_IFY = 6;
constexpr uint32_t R_HUBX = 7;
constexpr uint32_t R_HUBY = 8;
constexpr uint32_t R_COLX = 9;
constexpr uint32_t R_ROWY = 10;
constexpr uint32_t R_ROWX0 = 11;
constexpr uint32_t R_ROWX1 = 12;
constexpr uint32_t R_GX0 = 13;
constexpr uint32_t R_GY0 = 14;
constexpr uint32_t R_GX1 = 15;
constexpr uint32_t R_GY1 = 16;
constexpr uint32_t R_NOCY0 = 17;
constexpr uint32_t R_N = 27;

// ------------------------------------------------------------------ common runtime args
constexpr uint32_t C_IM2COL = 0;
constexpr uint32_t C_X_S = 1;
constexpr uint32_t C_XN_S = 2;
constexpr uint32_t C_QKV_S = 3;
constexpr uint32_t C_CTX_S = 4;
constexpr uint32_t C_H_S = 5;
constexpr uint32_t C_SHUF_S = 6;
constexpr uint32_t C_X_V = 7;
constexpr uint32_t C_POS = 8;
constexpr uint32_t C_SVEC = 9;
constexpr uint32_t C_BCONN = 10;
constexpr uint32_t C_CONST = 11;
constexpr uint32_t C_WPATCH = 12;
constexpr uint32_t C_WCONN = 13;
constexpr uint32_t C_WS0 = 14;
constexpr uint32_t C_NOCX0 = 26;
constexpr uint32_t C_N = 26 + NCOL;

// Attention head mapping on NCOL x 10 grid (12 heads x 8 groups = 96 cores, each head = ONE 1D 8-core rectangle!):
//   h = 0..9 : row h, cols 0..7   -> (x = g, y = h)
//   h = 10   : col 8, rows 0..7   -> (x = 8, y = g)
//   h = 11   : col 9, rows 0..7   -> (x = 9, y = g)
FORCE_INLINE bool s_attn_map(uint32_t x, uint32_t y, uint32_t& h, uint32_t& g) {
    if (x < 8) {
        h = y;
        g = x;
        return true;
    }
    if ((x == 8 || x == 9) && y < 8) {
        h = 10 + (x - 8);
        g = y;
        return true;
    }
    return false;
}
constexpr uint32_t W_BUDGET = 229376;
constexpr uint32_t IN0_SLOTS = 4;

struct Op {
    uint32_t op, kind, what, layer;
    uint32_t mode, mt, nb, rpb, kt, np, piece, wbf16, epi;
    uint32_t items;
};

struct Lay {
    uint32_t in0, in0_bytes, w, w_slots, s16, s32, part, o16, o32;
    uint32_t x32, scr, r, q, kv, ss, m, op_, pm, pl, d;
    uint32_t stage, stage_bytes, end;
};

FORCE_INLINE uint32_t split_n(uint32_t total, uint32_t c) { return total / NCOL + (c < total % NCOL ? 1 : 0); }
FORCE_INLINE uint32_t split_0(uint32_t total, uint32_t c) {
    return c * (total / NCOL) + (c < total % NCOL ? c : total % NCOL);
}
FORCE_INLINE uint32_t mm_pairs(const Op& o, uint32_t x) { return split_n(o.np, x); }
FORCE_INLINE uint32_t mm_pair0(const Op& o, uint32_t x) { return split_0(o.np, x); }
FORCE_INLINE uint32_t mm_nq(const Op& o) { return o.kt / o.piece; }
FORCE_INLINE uint32_t mm_wtile(const Op& o) { return o.wbf16 ? smol::T16 : smol::T8; }
FORCE_INLINE uint32_t mm_page_tiles(const Op& o) { return 2 * o.piece; }
FORCE_INLINE uint32_t mm_page_bytes(const Op& o) { return mm_page_tiles(o) * mm_wtile(o); }
FORCE_INLINE uint32_t op_bank_bytes(const Op& o) {
    return smol::ceil_div(o.np * mm_nq(o), smol::N_BANKS) * mm_page_bytes(o);
}

#if !defined(COMPILE_FOR_TRISC)
SMOL_OS Op describe(uint32_t op) {
    Op o{};
    o.op = op;
    uint32_t what = 0, layer = 0;
    if (op == 0) {
        what = W_PATCH;
    } else if (op < OP_POSTLN) {
        layer = (op - OP_S0) / OPS_PER_LAYER;
        what = W_SLN1 + (op - OP_S0) % OPS_PER_LAYER;
    } else if (op == OP_POSTLN) {
        what = W_POSTLN;
    } else if (op == OP_PSHUF) {
        what = W_PSHUF;
    } else if (op == OP_CONN) {
        what = W_CONN;
    }
    o.what = what;
    o.layer = layer;
    auto mm = [&](uint32_t mode, uint32_t mt, uint32_t nb, uint32_t kt, uint32_t np, uint32_t piece, uint32_t wbf16,
                  uint32_t epi) {
        o.kind = K_MM;
        o.mode = mode;
        o.mt = mt;
        o.nb = nb;
        o.rpb = mt / nb;
        o.kt = kt;
        o.np = np;
        o.piece = piece;
        o.wbf16 = wbf16;
        o.epi = epi;
    };
    switch (what) {
        case W_PATCH: mm(MM_R, S_M, S_R, S_D, S_D / 2, S_PIECE_PAT, 1, E_POS); break;
        case W_SQKV: mm(MM_R, S_M, S_R, S_D, S_NQKV / 2, S_PIECE_24, 1, E_BIAS); break;
        case W_SO: mm(MM_R, S_M, S_R, S_D, S_D / 2, S_PIECE_24, 1, E_RES_BIAS); break;
        case W_SFC1: mm(MM_R, S_M, S_R, S_D, S_I / 2, S_PIECE_24, 1, E_BIAS_GELU); break;
        case W_SFC2: mm(MM_R, S_M, S_R, S_I, S_D / 2, S_PIECE_96, 1, E_RES_BIAS); break;
        case W_CONN: mm(MM_S, S_SHUF_M, S_SHUF_M, S_SHUF_K, V_D / 2, S_PIECE_CN, 1, E_BIAS); break;
        case W_SLN1:
        case W_SLN2:
        case W_POSTLN:
            o.kind = K_NORM;
            o.items = S_M * NCG_S;
            break;
        case W_SATTN:
            o.kind = K_ATTN;
            o.items = S_HEADS * S_ATT_G;
            break;
        case W_PSHUF:
            o.kind = K_SHUF;
            o.items = S_SHUF_M * S_SHUF_K;
            break;
        default: o.kind = K_NOP; break;
    }
    return o;
}

SMOL_OS uint32_t mm_arena_off(const Op& o) {
    if (o.what == W_PATCH || o.what == W_CONN) {
        return 0;
    }
    uint32_t off = 0;
    for (uint32_t w = W_SQKV; w < o.what; ++w) {
        if (w == W_SATTN || w == W_SLN2) {
            continue;
        }
        Op p = describe(o.op - (o.what - w));
        off += op_bank_bytes(p);
    }
    return off;
}

SMOL_OS Lay layout(const Op& o) {
    Lay y{};
    uint32_t a = 0;
    auto take = [&](uint32_t bytes) {
        const uint32_t r = a;
        a += (bytes + 63u) & ~63u;
        return r;
    };
    if (o.kind == K_MM) {
        const uint32_t rp = o.rpb;
        y.in0_bytes = (o.mode == MM_S ? IN0_SLOTS * rp * o.piece : rp * o.kt) * smol::T16;
        y.in0 = take(y.in0_bytes);
        y.w_slots = W_BUDGET / mm_page_bytes(o);
        if (y.w_slots > 6) {
            y.w_slots = 6;
        }
        if (y.w_slots < 2) {
            y.w_slots = 2;
        }
        y.w = take(y.w_slots * mm_page_bytes(o));
        y.s16 = take(16 * smol::T16);
        if (o.epi == E_RES_BIAS) {
            y.s32 = take(4 * rp * smol::T32);
        }
        if (o.what == W_SQKV || o.what == W_SFC1) {
            y.o16 = take(4 * rp * smol::T16);
        } else {
            y.o32 = take(4 * rp * smol::T32);
        }
        if (o.mode == MM_S) {
            y.part = take(3 * 2 * rp * smol::T32);
        }
        uint32_t st = mm_page_bytes(o);
        if (o.mode == MM_S && rp * o.piece * smol::T16 > st) {
            st = rp * o.piece * smol::T16;
        }
        y.stage = 0;
        y.stage_bytes = st;
        if (2 * st > a) {
            a = 2 * st;
        }
    } else if (o.kind == K_NORM) {
        y.x32 = take(8 * smol::T32);
        y.o16 = take(8 * smol::T16);
        y.scr = take(2 * smol::T32);
        y.r = take(2 * NCG_S * smol::T32);
        y.o32 = take(2 * smol::T32);
    } else if (o.kind == K_ATTN) {
        y.q = take(4 * S_HD * smol::T16);
        y.kv = take(2 * S_M * S_HD * smol::T16);
        y.ss = take(8 * smol::T16);
        y.m = take(smol::T16);
        y.op_ = take(2 * 4 * S_HD * smol::T16);
        y.pm = take(2 * 4 * smol::T16);
        y.pl = take(2 * 4 * smol::T32);
        y.d = take(4 * smol::T32);
        y.o16 = take(2 * S_HD * smol::T16);
    } else if (o.kind == K_SHUF) {
        y.stage = take(5 * smol::T16);
    }
    y.end = a;
    return y;
}
#endif

}  // namespace sv
