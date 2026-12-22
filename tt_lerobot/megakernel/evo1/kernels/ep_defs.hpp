// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (EVO_PREFIX) persistent megakernel: constants, op sequence, and L1 arena layouts.
// Runs Hybrid Vision+Token Embed + 14L Qwen2.5-0.5B Prefill (hidden=896, H_Q=14, H_KV=2, GQA=7:1,
// QKV biases, dynamic RoPE theta=1e6, SwiGLU MLP=4864) + final language_model.norm -> FUSED_OUT.
#pragma once
#include <cstdint>
#include "evo_common.hpp"

#ifndef EVO_NCOL
#define EVO_NCOL 11
#endif

namespace ep {

constexpr uint32_t NCOL = EVO_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "EVO_PREFIX runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 8;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ Qwen2.5-0.5B constants (tiles)
constexpr uint32_t P_D = 28;       // hidden 896
constexpr uint32_t P_HQ = 14;      // 14 Q heads
constexpr uint32_t P_HKV = 2;      // 2 KV heads (GQA 7:1)
constexpr uint32_t P_GQA = 7;
constexpr uint32_t P_HD = 2;       // head_dim 64
constexpr uint32_t P_NQ = 28;      // 14 * 2
constexpr uint32_t P_NKV = 4;      // 2 * 2
constexpr uint32_t P_NQKV = 36;    // [Q(28) | K(4) | V(4)] = 18 pairs
constexpr uint32_t P_I = 152;      // MLP 4864
constexpr uint32_t P_IH = 76;      // half MLP (2432 = 4 * 19) for split Down proj
constexpr uint32_t P_L = 14;       // 14 layers (0..13)
constexpr uint32_t NCG_P = 4;      // RMSNorm column groups: 28 / 4 = 7 tiles/group
constexpr uint32_t PIECE_28 = 7;   // 28 / 7 = 4
constexpr uint32_t PIECE_76 = 19;  // 76 / 19 = 4

// ------------------------------------------------------------------ op sequence
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_MM = 1;
constexpr uint32_t K_NORM = 2;
constexpr uint32_t K_ATTN = 3;
constexpr uint32_t K_EMBED = 4;

constexpr uint32_t W_EMBED = 1;
constexpr uint32_t W_PRMS1 = 2;
constexpr uint32_t W_PQKV = 3;
constexpr uint32_t W_PATTN = 4;
constexpr uint32_t W_PO = 5;
constexpr uint32_t W_PRMS2 = 6;
constexpr uint32_t W_PGU = 7;
constexpr uint32_t W_PDOWNA = 8;
constexpr uint32_t W_PDOWNB = 9;
constexpr uint32_t W_FINAL_RMS = 10;

// op 0: W_EMBED
// ops 1 + 8*l + {0..7} for l = 0..13 (112 ops)
// op 113: W_FINAL_RMS
constexpr uint32_t OPS_PER_LAYER = 8;
constexpr uint32_t OP_L0 = 1;
constexpr uint32_t OP_FINAL_RMS = OP_L0 + P_L * OPS_PER_LAYER;  // 113
constexpr uint32_t N_OPS = OP_FINAL_RMS + 1;                    // 114

// Epilogues
constexpr uint32_t E_NONE = 0;
constexpr uint32_t E_RES = 1;
constexpr uint32_t E_BIAS_ROPE = 2;
constexpr uint32_t E_SWIGLU = 3;

// ------------------------------------------------------------------ circular buffers (0..21)
constexpr uint32_t CB_IN0 = 0;     // bf16 in0
constexpr uint32_t CB_W = 1;       // bfp8 weights
constexpr uint32_t CB_S16 = 2;     // bf16 side (QKV bias + RoPE / final norm weight / embed tiles)
constexpr uint32_t CB_S32 = 3;     // fp32 side (residual, UnpackToDestFp32)
constexpr uint32_t CB_O16 = 4;     // bf16 out
constexpr uint32_t CB_O32 = 5;     // fp32 out
constexpr uint32_t CB_X32 = 6;     // fp32 norm input
constexpr uint32_t CB_SCR = 7;     // fp32 norm scratch
constexpr uint32_t CB_R = 8;       // fp32 norm stats exchange
constexpr uint32_t CB_Q = 9;       // bf16 attn Q
constexpr uint32_t CB_KV = 10;     // bf16 attn K|V
constexpr uint32_t CB_MSK = 11;    // bf16 attn mask
constexpr uint32_t CB_SS = 12;     // bf16 attn scores / P
constexpr uint32_t CB_M = 13;      // bf16 row max
constexpr uint32_t CB_PL = 14;     // fp32 chunk l (UnpackToDestFp32)
constexpr uint32_t CB_OP = 15;     // bf16 chunk O parts
constexpr uint32_t CB_PM = 16;     // bf16 chunk m parts
constexpr uint32_t CB_D = 17;      // fp32 merge weights
// Static CBs:
constexpr uint32_t CB_CONST = 18;  // bf16 resident constants (CST_N = 4)
constexpr uint32_t CB_SYNC = 19;
constexpr uint32_t CB_OPD = 20;
constexpr uint32_t CB_ARENA = 21;
constexpr uint32_t N_CBS = 22;

constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_WHAT = 1;
constexpr uint32_t OD_LAYER = 2;
constexpr uint32_t OD_RPB = 3;
constexpr uint32_t OD_KT = 4;
constexpr uint32_t OD_PIECE = 5;
constexpr uint32_t OD_NP = 6;
constexpr uint32_t OD_P0 = 7;
constexpr uint32_t OD_EPI = 8;
constexpr uint32_t OD_WSLOTS = 9;
constexpr uint32_t OD_ARG0 = 10;   // K_ATTN: nkt (= r + 1); K_NORM: is_final
constexpr uint32_t OD_ARG1 = 11;   // K_ATTN: nqh (4 or 3)
constexpr uint32_t OD_A = 12;
constexpr uint32_t OA_IN0 = 0;
constexpr uint32_t OA_W = 1;
constexpr uint32_t OA_S16 = 2;
constexpr uint32_t OA_S32 = 3;
constexpr uint32_t OA_O16 = 4;
constexpr uint32_t OA_O32 = 5;
constexpr uint32_t OA_X32 = 6;
constexpr uint32_t OA_SCR = 7;
constexpr uint32_t OA_R = 8;
constexpr uint32_t OA_Q = 9;
constexpr uint32_t OA_KV = 10;
constexpr uint32_t OA_MSK = 11;
constexpr uint32_t OA_SS = 12;
constexpr uint32_t OA_M = 13;
constexpr uint32_t OA_PL = 14;
constexpr uint32_t OA_OP = 15;
constexpr uint32_t OA_PM = 16;
constexpr uint32_t OA_D = 17;
constexpr uint32_t OA_N = 18;
constexpr uint32_t OD_N = OD_A + OA_N;  // 30

// ------------------------------------------------------------------ sync words
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_GO = 0;
constexpr uint32_t S_ARR = 1;
constexpr uint32_t S_NCDONE = 2;
constexpr uint32_t S_OPK = 3;
constexpr uint32_t S_W_VAL = 4;
constexpr uint32_t S_NR = 5;
constexpr uint32_t S_SRC_GO = 6;
constexpr uint32_t S_SRC_W = 7;
constexpr uint32_t S_SRC_I = 8;
constexpr uint32_t S_W_RDY0 = 16;  // 16..23 (up to 8 bands)
constexpr uint32_t S_IV0 = 24;     // 24..31 (up to 8 K pieces)
constexpr uint32_t S_SHARE = 44;   // 44..63
constexpr uint32_t S_WORDS = 64;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_PT = 0;       // total prefix row tiles (e.g. 18, 20, 23)
constexpr uint32_t CT_NB = 1;       // compute bands (<= 8)
constexpr uint32_t CT_RPB = 2;      // rows per band (<= 3)
constexpr uint32_t CT_MT = 3;       // NB * RPB
constexpr uint32_t CT_EPS_P = 4;    // fp32 bits of 1e-6
constexpr uint32_t CT_INV_PD = 5;   // fp32 bits of 1/896
constexpr uint32_t CT_ARENA = 6;
constexpr uint32_t CT_ACC = 7;

// ------------------------------------------------------------------ per-core runtime args
constexpr uint32_t R_X = 0;
constexpr uint32_t R_Y = 1;
constexpr uint32_t R_LIN = 2;
constexpr uint32_t R_WFX = 3;
constexpr uint32_t R_WFY = 4;
constexpr uint32_t R_HUBX = 5;
constexpr uint32_t R_HUBY = 6;
constexpr uint32_t R_COLX = 7;
constexpr uint32_t R_ROWX0 = 8;
constexpr uint32_t R_ROWX1 = 9;
constexpr uint32_t R_GX0 = 10;
constexpr uint32_t R_GY0 = 11;
constexpr uint32_t R_GX1 = 12;
constexpr uint32_t R_GY1 = 13;
constexpr uint32_t R_NOCY0 = 14;  // 14..23
constexpr uint32_t R_N = 24;

// ------------------------------------------------------------------ common runtime args
constexpr uint32_t C_VIS_OUT = 0;    // bf16 [NUM_CAMS*256, 896] TILE (Stage 1 output!)
constexpr uint32_t C_FUSED_OUT = 1;  // bf16 [(PT+1)*32, 896] TILE (Stage 2 output / Stage 3 context!)
constexpr uint32_t C_X_V = 2;        // fp32 [PT*32, 896] TILE
constexpr uint32_t C_XN_V = 3;       // bf16 [PT*32, 896] TILE
constexpr uint32_t C_Q_V = 4;        // bf16 [14 * PT * 32, 64] TILE
constexpr uint32_t C_K_V = 5;        // bf16 [PT*32, 128] TILE
constexpr uint32_t C_V_V = 6;        // bf16 [PT*32, 128] TILE
constexpr uint32_t C_CTX_V = 7;      // bf16 [PT*32, 896] TILE
constexpr uint32_t C_H_V = 8;        // bf16 [PT*32, 4864] TILE
constexpr uint32_t C_SRC_IDX = 9;    // uint32 [PT, 32] ROW_MAJOR (128 B/page!)
constexpr uint32_t C_EMB = 10;       // bf16 [151674, 896] ROW_MAJOR (1792 B/page!)
constexpr uint32_t C_MASK = 11;      // bf16 [PT*32, PT*32] TILE
constexpr uint32_t C_COS = 12;       // bf16 [PT*32, 64] TILE
constexpr uint32_t C_SIN = 13;       // bf16 [PT*32, 64] TILE
constexpr uint32_t C_BQKV = 14;      // bf16 [14 * 36 * 32, 32] TILE
constexpr uint32_t C_NORM_W = 15;    // bf16 [28 * 32, 32] TILE (final language_model.norm.weight)
constexpr uint32_t C_CONST = 16;     // bf16 [32, 128] TILE
constexpr uint32_t C_WP0 = 17;       // 17..30: 14 Qwen2 layer bfp8 8-bank arenas
constexpr uint32_t C_NOCX0 = 31;     // 31..31+NCOL-1
constexpr uint32_t C_N = 31 + NCOL;

constexpr uint32_t W_BUDGET = 229376;  // 224 KB

struct Op {
    uint32_t op, kind, what, layer;
    uint32_t mt, nb, rpb, kt, in0_stride, k_off, np, piece, epi;
    uint32_t items;
};

struct Lay {
    uint32_t in0, in0_bytes, w, w_slots, s16, s32, o16, o32;
    uint32_t x32, scr, r, q, kv, msk, ss, m, pl, op_, pm, d;
    uint32_t tok, vbuf, rm, stage, stage_bytes, end;
};

FORCE_INLINE uint32_t split_n(uint32_t total, uint32_t c) { return total / NCOL + (c < total % NCOL ? 1 : 0); }
FORCE_INLINE uint32_t split_0(uint32_t total, uint32_t c) {
    return c * (total / NCOL) + (c < total % NCOL ? c : total % NCOL);
}
FORCE_INLINE uint32_t mm_pairs(const Op& o, uint32_t x) { return split_n(o.np, x); }
FORCE_INLINE uint32_t mm_pair0(const Op& o, uint32_t x) { return split_0(o.np, x); }
FORCE_INLINE uint32_t mm_nq(const Op& o) { return o.kt / o.piece; }
FORCE_INLINE uint32_t mm_page_tiles(const Op& o) { return 2 * o.piece; }
FORCE_INLINE uint32_t mm_page_bytes(const Op& o) { return mm_page_tiles(o) * evo::T8; }
FORCE_INLINE uint32_t op_bank_bytes(const Op& o) {
    return evo::ceil_div(o.np * mm_nq(o), evo::N_BANKS) * mm_page_bytes(o);
}

#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t NB = get_compile_time_arg_val(CT_NB);
constexpr uint32_t RPB = get_compile_time_arg_val(CT_RPB);
constexpr uint32_t MT = get_compile_time_arg_val(CT_MT);

EVO_OS Op describe(uint32_t op) {
    Op o{};
    o.op = op;
    uint32_t what = 0, layer = 0;
    if (op == 0) {
        what = W_EMBED;
    } else if (op < OP_FINAL_RMS) {
        layer = (op - OP_L0) / OPS_PER_LAYER;
        what = W_PRMS1 + (op - OP_L0) % OPS_PER_LAYER;
    } else if (op == OP_FINAL_RMS) {
        what = W_FINAL_RMS;
    }
    o.what = what;
    o.layer = layer;
    auto mm = [&](uint32_t kt, uint32_t in0_stride, uint32_t k_off, uint32_t np, uint32_t piece, uint32_t epi) {
        o.kind = K_MM;
        o.mt = MT;
        o.nb = NB;
        o.rpb = RPB;
        o.kt = kt;
        o.in0_stride = in0_stride;
        o.k_off = k_off;
        o.np = np;
        o.piece = piece;
        o.epi = epi;
    };
    switch (what) {
        case W_EMBED:
            o.kind = K_EMBED;
            o.items = PT * NCG_P;
            break;
        case W_PRMS1:
        case W_PRMS2:
        case W_FINAL_RMS:
            o.kind = K_NORM;
            o.items = PT * NCG_P;
            break;
        case W_PQKV: mm(P_D, P_D, 0, P_NQKV / 2, PIECE_28, E_BIAS_ROPE); break;
        case W_PATTN:
            o.kind = K_ATTN;
            o.items = PT * 4;  // 2 KV heads x 2 Q-subgroups (4 + 3 heads) per row tile
            break;
        case W_PO: mm(P_D, P_D, 0, P_D / 2, PIECE_28, E_RES); break;
        case W_PGU: mm(P_D, P_D, 0, P_I, PIECE_28, E_SWIGLU); break;
        case W_PDOWNA: mm(P_IH, P_I, 0, P_D / 2, PIECE_76, E_RES); break;
        case W_PDOWNB: mm(P_IH, P_I, P_IH, P_D / 2, PIECE_76, E_RES); break;
        default: o.kind = K_NOP; break;
    }
    return o;
}

EVO_OS uint32_t mm_arena_off(const Op& o) {
    // Layer arena order: PQKV, PO, PGU, PDOWNA, PDOWNB
    uint32_t off = 0;
    const uint32_t base_op = OP_L0 + o.layer * OPS_PER_LAYER;
    const uint32_t subs[5] = {1, 3, 5, 6, 7};
    const uint32_t whats[5] = {W_PQKV, W_PO, W_PGU, W_PDOWNA, W_PDOWNB};
    for (uint32_t i = 0; i < 5; ++i) {
        if (whats[i] == o.what) {
            return off;
        }
        off += op_bank_bytes(describe(base_op + subs[i]));
    }
    return off;
}

EVO_OS Lay layout(const Op& o) {
    Lay y{};
    uint32_t a = 0;
    auto take = [&](uint32_t bytes) {
        const uint32_t r = a;
        a += (bytes + 63u) & ~63u;
        return r;
    };
    if (o.kind == K_MM) {
        const uint32_t rp = o.rpb;
        y.in0_bytes = rp * o.kt * evo::T16;
        y.in0 = take(y.in0_bytes);
        y.w_slots = W_BUDGET / mm_page_bytes(o);
        if (y.w_slots > 6) {
            y.w_slots = 6;
        }
        if (y.w_slots < 2) {
            y.w_slots = 2;
        }
        y.w = take(y.w_slots * mm_page_bytes(o));
        if (o.epi == E_BIAS_ROPE) {
            y.s16 = take(2 * (2 + 4 * rp) * evo::T16);  // 2 pairs in flight
        }
        if (o.epi == E_RES) {
            y.s32 = take(4 * rp * evo::T32);
        }
        if (o.what == W_PQKV || o.what == W_PGU) {
            y.o16 = take(4 * rp * evo::T16);
        } else {
            y.o32 = take(4 * rp * evo::T32);
        }
        y.stage = 0;
        y.stage_bytes = mm_page_bytes(o);
        if (2 * y.stage_bytes > a) {
            a = 2 * y.stage_bytes;
        }
    } else if (o.kind == K_NORM) {
        y.x32 = take(7 * evo::T32);
        y.o16 = take(7 * evo::T16);
        y.scr = take(2 * evo::T32);
        y.r = take(NCG_P * evo::T32);
        y.o32 = take(1 * evo::T32);
        if (o.what == W_FINAL_RMS) {
            y.s16 = take(7 * evo::T16);
        }
    } else if (o.kind == K_ATTN) {
        const uint32_t np = evo::ceil_div(PT, 6);
        y.q = take(4 * P_HD * evo::T16);
        y.kv = take(2 * PT * P_HD * evo::T16);
        y.msk = take(PT * evo::T16);
        y.ss = take(8 * evo::T16);
        y.m = take(evo::T16);
        y.pl = take(2 * np * evo::T32);
        y.op_ = take(2 * np * P_HD * evo::T16);
        y.pm = take(2 * np * evo::T16);
        y.d = take(np * evo::T32);
        y.o16 = take(2 * P_HD * evo::T16);
    } else if (o.kind == K_EMBED) {
        y.tok = take(128);
        y.vbuf = take(2 * 7 * evo::T16);
        y.rm = take(32 * 448);  // 32 rows * 224 bf16 = 14,336 B
        y.s16 = take(7 * evo::T16);
        y.o32 = take(7 * evo::T32);
    }
    y.end = a;
    return y;
}
#endif

}  // namespace ep
