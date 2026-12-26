// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (LBV2_PREFIX) persistent megakernel:
//   - On-device multimodal embed (vocab + 3-cam TILE IMG + 16 static align queries)
//   - 36L Qwen3-VL-4B causal LLM (H=2560, I=9728, H_Q=32, H_KV=8, HD=128, QK-RMSNorm, mRoPE)
//   - DeepStack injection after layers 0, 1, 2 (adding deep[0..2] onto exact visual token rows!)
//   - Writes 36 bfp8 (K_cache, V_cache) buffers directly for Stage 3 (LBV2_EXPERT)
#pragma once
#include <cstdint>
#include "lbv2_common.hpp"

#ifndef LBV2_NCOL
#define LBV2_NCOL 11
#endif

namespace lp {

constexpr uint32_t NCOL = LBV2_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "LBV2_PREFIX runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 9;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ Qwen3-VL-4B LLM constants (tiles)
constexpr uint32_t V_D = 80;
constexpr uint32_t V_HQ = 32;
constexpr uint32_t V_HKV = 8;
constexpr uint32_t V_GQA = 4;
constexpr uint32_t V_HD = 4;
constexpr uint32_t V_NQ = 128;
constexpr uint32_t V_NKV = 32;
constexpr uint32_t V_NQKV = 192;
constexpr uint32_t V_I = 304;
constexpr uint32_t V_L = 36;
constexpr uint32_t NCG_V = 4;
constexpr uint32_t V_NORM_K = 20;
constexpr uint32_t V_PIECE = 16;
constexpr uint32_t V_PIECE_DN = 19;  // 304 / 19 = 16 -> w_slots=6, 11-col in0_source

constexpr uint32_t VV_QNORM = 0;
constexpr uint32_t VV_KNORM = 4;
constexpr uint32_t VV_N = 8;

// ------------------------------------------------------------------ op sequence (251 ops)
//   op 0: W_EMBED
//   layers 0, 1, 2: 8 ops each (VRMS1, VQKV, VATTN, VO, VRMS2, VGU, VDOWN, DEEPSTACK) -> 24 ops (1..24)
//   layers 3..34:   7 ops each (VRMS1, VQKV, VATTN, VO, VRMS2, VGU, VDOWN)            -> 224 ops (25..248)
//   layer 35:       2 ops      (VRMS1, VQKV)                                          -> 2 ops (249..250)
//   Total = 251 ops!
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_MM = 1;
constexpr uint32_t K_NORM = 2;
constexpr uint32_t K_ATTN = 3;
constexpr uint32_t K_EMBED = 4;
constexpr uint32_t K_DEEPSTACK = 5;

constexpr uint32_t W_EMBED = 1;
constexpr uint32_t W_VRMS1 = 2;
constexpr uint32_t W_VQKV = 3;
constexpr uint32_t W_VATTN = 4;
constexpr uint32_t W_VO = 5;
constexpr uint32_t W_VRMS2 = 6;
constexpr uint32_t W_VGU = 7;
constexpr uint32_t W_VDOWN = 8;
constexpr uint32_t W_DEEPSTACK = 9;

constexpr uint32_t OPS_DS_LAYER = 8;
constexpr uint32_t OPS_STD_LAYER = 7;
constexpr uint32_t OP_L0 = 1;
constexpr uint32_t OP_L3 = OP_L0 + 3 * OPS_DS_LAYER;                // 25
constexpr uint32_t OP_L35 = OP_L3 + (V_L - 4) * OPS_STD_LAYER;      // 249
constexpr uint32_t N_OPS = OP_L35 + 2;                              // 251

constexpr uint32_t E_NONE = 0;
constexpr uint32_t E_RES = 1;
constexpr uint32_t E_SWIGLU = 2;
constexpr uint32_t E_QK_ROPE = 3;

// ------------------------------------------------------------------ circular buffers (0..23)
constexpr uint32_t CB_IN08 = 0;
constexpr uint32_t CB_W8 = 1;
constexpr uint32_t CB_O8 = 2;
constexpr uint32_t CB_S16 = 3;
constexpr uint32_t CB_RES16 = 4;
constexpr uint32_t CB_KV8 = 5;
constexpr uint32_t CB_O16 = 6;
constexpr uint32_t CB_O32 = 7;
constexpr uint32_t CB_X16 = 8;
constexpr uint32_t CB_SCR = 9;
constexpr uint32_t CB_R = 10;
constexpr uint32_t CB_Q = 11;
constexpr uint32_t CB_MSK = 12;
constexpr uint32_t CB_SS = 13;
constexpr uint32_t CB_M = 14;
constexpr uint32_t CB_PL = 15;
constexpr uint32_t CB_OP = 16;
constexpr uint32_t CB_D = 17;
constexpr uint32_t CB_D32 = 18;
constexpr uint32_t CB_CONST = 19;
constexpr uint32_t CB_SYNC = 20;
constexpr uint32_t CB_OPD = 21;
constexpr uint32_t CB_ARENA = 22;
constexpr uint32_t CB_STAT = 23;
constexpr uint32_t N_CBS = 24;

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
constexpr uint32_t OD_QKN = 10;
constexpr uint32_t OD_QK0 = 11;
constexpr uint32_t OD_VN = 12;
constexpr uint32_t OD_A = 13;
constexpr uint32_t OA_IN0 = 0;
constexpr uint32_t OA_W = 1;
constexpr uint32_t OA_S16 = 2;
constexpr uint32_t OA_S32 = 3;
constexpr uint32_t OA_O16 = 4;
constexpr uint32_t OA_O8 = 5;
constexpr uint32_t OA_O32 = 6;
constexpr uint32_t OA_X32 = 7;
constexpr uint32_t OA_SCR = 8;
constexpr uint32_t OA_R = 9;
constexpr uint32_t OA_Q = 10;
constexpr uint32_t OA_KV = 11;
constexpr uint32_t OA_MSK = 12;
constexpr uint32_t OA_SS = 13;
constexpr uint32_t OA_M = 14;
constexpr uint32_t OA_PL = 15;
constexpr uint32_t OA_OP = 16;
constexpr uint32_t OA_D = 17;
constexpr uint32_t OA_N = 18;
constexpr uint32_t OD_N = OD_A + OA_N;  // 31

// ------------------------------------------------------------------ sync words
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_GO = 0;
constexpr uint32_t S_ARR = 1;
constexpr uint32_t S_NCDONE = 2;
constexpr uint32_t S_OPK = 3;
constexpr uint32_t S_W_VAL = 4;
constexpr uint32_t S_NR = 5;
constexpr uint32_t S_KVX = 6;
constexpr uint32_t S_SRC_GO = 7;
constexpr uint32_t S_SRC_W = 8;
constexpr uint32_t S_SRC_I = 9;
constexpr uint32_t S_W_RDY0 = 16;
constexpr uint32_t S_IV0 = 28;
constexpr uint32_t S_SHARE = 48;
constexpr uint32_t S_WORDS = 64;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_PT = 0;
constexpr uint32_t CT_MAX_PT = 1;
constexpr uint32_t CT_NB = 2;
constexpr uint32_t CT_RPB = 3;
constexpr uint32_t CT_MT = 4;
constexpr uint32_t CT_P = 5;
constexpr uint32_t CT_EPS_V = 6;
constexpr uint32_t CT_INV_VD = 7;
constexpr uint32_t CT_INV_HD = 8;
constexpr uint32_t CT_ARENA = 9;
constexpr uint32_t CT_ACC = 10;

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
constexpr uint32_t R_NOCY0 = 14;
constexpr uint32_t R_N = 24;

// ------------------------------------------------------------------ common runtime args
constexpr uint32_t C_X_V = 0;
constexpr uint32_t C_XN_V = 1;
constexpr uint32_t C_Q_V = 2;
constexpr uint32_t C_CTX_V = 3;
constexpr uint32_t C_H_V = 4;
constexpr uint32_t C_K_ALL = 5;
constexpr uint32_t C_V_ALL = 6;
constexpr uint32_t C_TOK = 7;
constexpr uint32_t C_EMB = 8;
constexpr uint32_t C_ALIGN_Q = 9;
constexpr uint32_t C_IMG_TILE = 10;
constexpr uint32_t C_DEEP0 = 11;  // 11, 12, 13
constexpr uint32_t C_MASK = 14;
constexpr uint32_t C_COS = 15;
constexpr uint32_t C_SIN = 16;
constexpr uint32_t C_VVEC = 17;
constexpr uint32_t C_CONST = 18;
constexpr uint32_t C_WV_QKV0 = 19;  // 19..54 (36 layers)
constexpr uint32_t C_WV0 = 55;      // 55..89 (35 layers: 0..34)
constexpr uint32_t C_NOCX0 = 90;    // 90..90+NCOL-1
constexpr uint32_t C_N = 90 + NCOL;

constexpr uint32_t W_BUDGET = 262144;

struct Op {
    uint32_t op, kind, what, layer;
    uint32_t mt, nb, rpb, kt, np, piece, epi;
    uint32_t items;
};

struct Lay {
    uint32_t in0, in0_bytes, w, w_slots, s16, s32, o16, o8, o32;
    uint32_t x32, scr, r, q, kv, msk, ss, m, pl, op_, d;
    uint32_t tok, rm, vis_tmp, stage, stage_bytes, end;
};

FORCE_INLINE uint32_t split_n(uint32_t total, uint32_t c) { return total / NCOL + (c < total % NCOL ? 1 : 0); }
FORCE_INLINE uint32_t split_0(uint32_t total, uint32_t c) {
    return c * (total / NCOL) + (c < total % NCOL ? c : total % NCOL);
}

FORCE_INLINE uint32_t vqkv_qk_n(uint32_t x) { return split_n(V_HQ + V_HKV, x); }
FORCE_INLINE uint32_t vqkv_qk_0(uint32_t x) { return split_0(V_HQ + V_HKV, x); }
FORCE_INLINE uint32_t vqkv_v_n(uint32_t x) {
    if constexpr (NCOL == 11) {
        return (x < 7) ? 1u : ((x < 10) ? 2u : 3u);
    } else {
        return (x < 4) ? 0u : 2u;
    }
}
FORCE_INLINE uint32_t vqkv_v_0(uint32_t x) {
    if constexpr (NCOL == 11) {
        return (x < 7) ? x : ((x < 10) ? (7u + 2u * (x - 7u)) : 13u);
    } else {
        return (x < 4) ? 0u : (2u * (x - 4u));
    }
}
FORCE_INLINE uint32_t mm_pairs(const Op& o, uint32_t x) {
    return (o.what == W_VQKV) ? (2u * vqkv_qk_n(x) + vqkv_v_n(x)) : split_n(o.np, x);
}
FORCE_INLINE uint32_t mm_pair0(const Op& o, uint32_t x) {
    return (o.what == W_VQKV) ? (2u * vqkv_qk_0(x) + vqkv_v_0(x)) : split_0(o.np, x);
}
FORCE_INLINE uint32_t mm_nq(const Op& o) { return o.kt / o.piece; }
FORCE_INLINE uint32_t mm_page_tiles(const Op& o) { return 2 * o.piece; }
FORCE_INLINE uint32_t mm_page_bytes(const Op& o) { return mm_page_tiles(o) * lbv2::T8; }
FORCE_INLINE uint32_t op_bank_bytes(const Op& o) {
    return lbv2::ceil_div(o.np * mm_nq(o), lbv2::N_BANKS) * mm_page_bytes(o);
}

#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t MAX_PT = get_compile_time_arg_val(CT_MAX_PT);
constexpr uint32_t NB = get_compile_time_arg_val(CT_NB);
constexpr uint32_t RPB = get_compile_time_arg_val(CT_RPB);
constexpr uint32_t MT = get_compile_time_arg_val(CT_MT);
constexpr uint32_t P_TOK = get_compile_time_arg_val(CT_P);
constexpr uint32_t ATT_COLS = PT / 2;

FORCE_INLINE bool v_attn_map(uint32_t x, uint32_t y, uint32_t& c_idx, uint32_t& g) {
    if (y < V_HKV && x < ATT_COLS) {
        c_idx = x;
        g = y;
        return true;
    }
    return false;
}

LB_OS Op describe(uint32_t op) {
    Op o{};
    o.op = op;
    uint32_t what = 0, layer = 0;
    if (op == 0) {
        what = W_EMBED;
    } else if (op < OP_L3) {
        layer = (op - OP_L0) / OPS_DS_LAYER;
        what = W_VRMS1 + (op - OP_L0) % OPS_DS_LAYER;
    } else if (op < OP_L35) {
        layer = 3 + (op - OP_L3) / OPS_STD_LAYER;
        what = W_VRMS1 + (op - OP_L3) % OPS_STD_LAYER;
    } else {
        layer = V_L - 1;
        what = W_VRMS1 + (op - OP_L35);
    }
    o.what = what;
    o.layer = layer;
    auto mm = [&](uint32_t mt, uint32_t nb, uint32_t kt, uint32_t np, uint32_t piece, uint32_t epi) {
        o.kind = K_MM;
        o.mt = mt;
        o.nb = nb;
        o.rpb = mt / nb;
        o.kt = kt;
        o.np = np;
        o.piece = piece;
        o.epi = epi;
    };
    switch (what) {
        case W_EMBED:
            o.kind = K_EMBED;
            o.items = MT * 4;
            break;
        case W_DEEPSTACK:
            o.kind = K_DEEPSTACK;
            o.items = MT * 4;
            break;
        case W_VRMS1:
        case W_VRMS2:
            o.kind = K_NORM;
            o.items = MT * NCG_V;
            break;
        case W_VQKV: mm(MT, NB, V_D, V_NQKV / 2, V_PIECE, E_QK_ROPE); break;
        case W_VATTN:
            o.kind = K_ATTN;
            o.items = ATT_COLS * V_HKV;
            break;
        case W_VO: mm(MT, NB, V_NQ, V_D / 2, V_PIECE, E_RES); break;
        case W_VGU: mm(MT, NB, V_D, V_I, V_PIECE, E_SWIGLU); break;
        case W_VDOWN: mm(MT, NB, V_I, V_D / 2, V_PIECE_DN, E_RES); break;
        default: o.kind = K_NOP; break;
    }
    return o;
}

LB_OS uint32_t mm_arena_off(const Op& o) {
    if (o.what == W_VQKV || o.what == W_VO) {
        return 0;
    }
    const uint32_t base_op = (o.layer < 3) ? (OP_L0 + o.layer * OPS_DS_LAYER) : (OP_L3 + (o.layer - 3) * OPS_STD_LAYER);
    uint32_t off = op_bank_bytes(describe(base_op + 3));  // W_VO
    if (o.what == W_VDOWN) {
        off += op_bank_bytes(describe(base_op + 5));  // W_VGU
    }
    return off;
}

LB_OS Lay layout(const Op& o) {
    Lay y{};
    uint32_t a = 0;
    auto take = [&](uint32_t bytes) {
        const uint32_t r = a;
        a += (bytes + 63u) & ~63u;
        return r;
    };
    if (o.kind == K_MM) {
        const uint32_t rp = o.rpb;
        y.in0_bytes = rp * o.kt * lbv2::T8;
        y.in0 = take(y.in0_bytes);
        const uint32_t pb = mm_page_bytes(o);
        if (o.what == W_VDOWN) {
            y.w_slots = (rp <= 2) ? 6u : 5u;
        } else {
            y.w_slots = W_BUDGET / pb;
            if (y.w_slots > 6) y.w_slots = 6;
            if (y.w_slots < 2) y.w_slots = 2;
        }
        y.w = take(y.w_slots * pb);
        if (o.epi == E_RES) {
            y.s32 = take(4 * rp * lbv2::T16);
            y.o16 = take(4 * rp * lbv2::T16);
        } else if (o.epi == E_SWIGLU) {
            y.o8 = take(4 * rp * lbv2::T8);
        } else if (o.epi == E_QK_ROPE) {
            y.s16 = take((8 + 8 * rp) * lbv2::T16);
            y.q = take(V_HD * rp * lbv2::T16);
            y.d = take(8 * lbv2::T32);
            y.scr = take(rp * lbv2::T32);
            y.op_ = take(8 * lbv2::T16);
            y.o8 = take(8 * rp * lbv2::T8);
        }
        y.stage = 0;
        y.stage_bytes = pb;
        if (8 * pb > a) {
            a = 8 * pb;
        }
    } else if (o.kind == K_NORM) {
        y.x32 = take(V_NORM_K * lbv2::T16);
        y.scr = take(2 * lbv2::T32);
        y.r = take(NCG_V * lbv2::T32);
        y.d = take(1 * lbv2::T32);
        y.o8 = take(V_NORM_K * lbv2::T8);
    } else if (o.kind == K_ATTN) {
        constexpr uint32_t NP = lbv2::ceil_div(PT, 8);
        y.q = take(2 * V_GQA * V_HD * lbv2::T8);
        y.kv = take(2 * PT * V_HD * lbv2::T8);
        y.msk = take(2 * PT * lbv2::T16);
        y.ss = take(2 * 8 * lbv2::T16);
        y.m = take(NP * 2 * lbv2::T16);
        y.pl = take(NP * 2 * lbv2::T32);
        y.op_ = take(NP * 2 * V_HD * lbv2::T16);
        y.d = take(2 * NP * lbv2::T16);
        y.o8 = take(2 * 2 * V_HD * lbv2::T8);
    } else if (o.kind == K_EMBED || o.kind == K_DEEPSTACK) {
        y.tok = take(P_TOK * 4 > 64 ? P_TOK * 4 : 64);
        y.rm = take(32 * 1280);
        y.vis_tmp = take(2 * 20 * lbv2::T16);  // up to 2 vision tile rows x 20 tiles
        y.x32 = take(20 * lbv2::T16);          // x_v read buffer for K_DEEPSTACK
        y.s16 = take(20 * lbv2::T16);
        y.o16 = take(8 * lbv2::T16);
    }
    y.end = a;
    return y;
}
#endif

}  // namespace lp
