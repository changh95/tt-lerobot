// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (DM05_PREFIX) persistent megakernel v2.1:
//   - WF_Y = 9 -> NB=9, RPB=2 (99 active cores!) for PT=18; NB=7..8, RPB=3 for PT=20..24
//   - bf16 XN_V & CTX_V (preserves Gemma3-4B outlier precision -> PCC 0.999+!) + bfp8 H_V, K_ALL, V_ALL, all 34 arenas
//   - W_VDOWN in MM_R (ct=2, piece=32, nq=10 -> 2x fewer in0 unpacks & weight pages, ZERO MM_S!)
//   - Balanced fused W_VQKV (piece=20, nq=4, V pairs distributed across cols 0..7!)
//   - Fused W_VPOST_ATTN+RMS2 & W_VPOST_MLP+RMS1 (100 barriers eliminated!)
//   - 4-feeder contention-free 5x5 2D KV multicast in W_VATTN (ZERO atomics, 33.9x less KV DRAM!)
//   - Depth-8 trid weight streaming + ROW_MOP=true + k_steps + hoisted deg-4 GELU + fast rsqrt/recip
#pragma once
#include <cstdint>
#include "dm05_common.hpp"

#ifndef DM05_NCOL
#define DM05_NCOL 11
#endif

namespace dp {

constexpr uint32_t NCOL = DM05_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "DM05_PREFIX runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 9;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ Gemma3-4B VLM constants (tiles)
constexpr uint32_t V_D = 80;        // 2560 / 32
constexpr uint32_t V_HQ = 8;        // 8 Q heads
constexpr uint32_t V_HKV = 4;       // 4 KV heads (GQA 2:1)
constexpr uint32_t V_GQA = 2;
constexpr uint32_t V_HD = 8;        // head_dim 256 / 32
constexpr uint32_t V_NQ = 64;       // 8 * 8 (2048)
constexpr uint32_t V_NKV = 32;      // 4 * 8 (1024)
constexpr uint32_t V_NQKV = 128;    // [Q(64) | K(32) | V(32)] = 64 pairs
constexpr uint32_t V_I = 320;       // MLP 10240 / 32
constexpr uint32_t V_L = 34;        // 34 layers
constexpr uint32_t NCG_V = 4;       // RMSNorm column groups: 80 / 4 = 20 tiles/group
constexpr uint32_t V_NORM_K = 20;
constexpr uint32_t V_PIECE_20 = 20; // VQKV (80/20=4), VGU (80/20=4) -> 20% fewer pages & credits!
constexpr uint32_t V_PIECE_16 = 16; // VO (64/16=4)
constexpr uint32_t V_PIECE_DN = 32; // VDOWN (320/32=10 <= 11, ct=2!)

// Per-layer vector offsets in VVEC (bf16 row-broadcast tiles): layer * VV_N + ...
constexpr uint32_t VV_QNORM = 0;       // 8 tiles: (1 + q_norm.w) * 0.0625
constexpr uint32_t VV_KNORM = 8;       // 8 tiles: 1 + k_norm.w
constexpr uint32_t VV_POST_ATTN = 16;  // 80 tiles: 1 + post_attention_layernorm.w
constexpr uint32_t VV_POST_MLP = 96;   // 80 tiles: 1 + post_feedforward_layernorm.w
constexpr uint32_t VV_N = 176;

// Balanced column schedule for fused W_VQKV (32 quads of ct=4):
//   cols 0..7  (3 quads each = 24): Q_c[0..3], Q_c[4..7], V_{c//2}[(c&1)*4 + 0..3]
//   col  8     (2 quads)          : K0
//   col  9     (2 quads)          : K1
//   col  10    (4 quads on 11x10) : K2 + K3  [on 12x10: col 10=K2 (2), col 11=K3 (2)]
FORCE_INLINE constexpr uint32_t qkv_col_n(uint32_t x) {
    if (x < 8) return 3;
    if constexpr (NCOL == 11) {
        return (x == 10) ? 4u : 2u;
    } else {
        return 2u;
    }
}
FORCE_INLINE constexpr uint32_t qkv_col_p0(uint32_t x) {
    if (x <= 8) return x * 3;
    return 24 + (x - 8) * 2;
}
// For a column x, how many Q/K heads (1 or 2) and V pairs (0 or 2):
//   x < 8: 1 Q head (h = x), followed by 2 V pairs (v_pair = 2*x, 2*x+1 -> vh = x/2, vd = (x&1)*2 + {0,1})
//   x == 8: 1 K head (h = 8)
//   x == 9: 1 K head (h = 9)
//   x == 10 (NCOL==11): 2 K heads (h = 10, 11); (NCOL==12): x==10 -> K2, x==11 -> K3

FORCE_INLINE constexpr bool layer_is_full(uint32_t l) { return ((l + 1) % 6) == 0; }

// ------------------------------------------------------------------ 234-op dense schedule
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_MM = 1;
constexpr uint32_t K_NORM = 2;
constexpr uint32_t K_ATTN = 3;
constexpr uint32_t K_EMBED = 4;

constexpr uint32_t W_EMBED = 1;
constexpr uint32_t W_VRMS1 = 2;
constexpr uint32_t W_VQKV = 3;
constexpr uint32_t W_VATTN = 4;
constexpr uint32_t W_VO = 5;
constexpr uint32_t W_VPOST_ATTN_RMS2 = 6;
constexpr uint32_t W_VGU = 7;
constexpr uint32_t W_VDOWN = 8;
constexpr uint32_t W_VPOST_MLP_RMS1 = 9;

constexpr uint32_t OPS_PER_LAYER = 7;
constexpr uint32_t OP_L0 = 2;
constexpr uint32_t OP_L33 = OP_L0 + 33 * OPS_PER_LAYER;  // 233
constexpr uint32_t N_OPS = OP_L33 + 1;                   // 234

constexpr uint32_t E_NONE = 0;
constexpr uint32_t E_GEGLU = 1;
constexpr uint32_t E_QK_ROPE = 2;

// ------------------------------------------------------------------ circular buffers (0..27)
constexpr uint32_t CB_IN0 = 0;     // bf16 in0 (W_VQKV, W_VO, W_VGU -> exact Gemma3-4B outlier precision!)
constexpr uint32_t CB_IN08 = 1;    // bfp8 in0 (W_VDOWN reading bfp8 H_V!)
constexpr uint32_t CB_W8 = 2;      // bfp8 weights
constexpr uint32_t CB_W16 = 3;     // bf16 weights (optional for W_VQKV)
constexpr uint32_t CB_S16 = 4;     // bf16 side
constexpr uint32_t CB_S32 = 5;     // fp32 UnpackToDestFp32
constexpr uint32_t CB_O8 = 6;      // bfp8 out (K/V caches, H_V)
constexpr uint32_t CB_O16 = 7;     // bf16 out (Q_V, XN_V, CTX_V)
constexpr uint32_t CB_O32 = 8;     // fp32 out (X_V, TEMP_V)
constexpr uint32_t CB_X32 = 9;     // fp32 FPU operand
constexpr uint32_t CB_XNEW = 10;   // fp32 FPU operand (PACK -> UNPACK X_new in fused post-norm!)
constexpr uint32_t CB_SCR = 11;    // fp32 FPU operand
constexpr uint32_t CB_R = 12;      // fp32 FPU operand
constexpr uint32_t CB_Q = 13;      // bf16 attn Q
constexpr uint32_t CB_KV8 = 14;    // bfp8 attn K|V
constexpr uint32_t CB_MSK = 15;    // bf16 2D attn mask
constexpr uint32_t CB_SS = 16;     // bf16 attn scores / P
constexpr uint32_t CB_M = 17;      // bf16 attn row max
constexpr uint32_t CB_PL = 18;     // fp32 UnpackToDestFp32 attn l parts
constexpr uint32_t CB_OP = 19;     // bf16 attn O parts
constexpr uint32_t CB_D = 20;      // bf16 attn col-0 merge weights
constexpr uint32_t CB_SUM32 = 21;  // fp32 FPU operand (PACK -> UNPACK sum_sq in fused W_VQKV!)
constexpr uint32_t CB_HEAD = 22;   // bf16 PACK -> UNPACK head buffer in fused W_VQKV!
// Static CBs (never re-pointed):
constexpr uint32_t CB_CONST = 23;  // bf16 resident constants (CST_N_BASE = 3 tiles)
constexpr uint32_t CB_SYNC = 24;   // raw sync words
constexpr uint32_t CB_OPD = 25;    // raw op descriptors NCRISC -> TRISC
constexpr uint32_t CB_ARENA = 26;  // raw contiguous L1 arena
constexpr uint32_t CB_STAT = 27;   // fp32 PACK -> BRISC only (1 stats tile in K_NORM)
constexpr uint32_t N_CBS = 28;

constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_WHAT = 1;
constexpr uint32_t OD_LAYER = 2;
constexpr uint32_t OD_RPB = 3;
constexpr uint32_t OD_KT = 4;
constexpr uint32_t OD_PIECE = 5;
constexpr uint32_t OD_NP = 6;
constexpr uint32_t OD_P0 = 7;
constexpr uint32_t OD_CT = 8;
constexpr uint32_t OD_EPI = 9;
constexpr uint32_t OD_WBF16 = 10;
constexpr uint32_t OD_IN08 = 11;
constexpr uint32_t OD_WSLOTS = 12;
constexpr uint32_t OD_COLX = 13;
constexpr uint32_t OD_A = 14;
constexpr uint32_t OA_IN0 = 0;
constexpr uint32_t OA_W = 1;
constexpr uint32_t OA_S16 = 2;
constexpr uint32_t OA_S32 = 3;
constexpr uint32_t OA_O8 = 4;
constexpr uint32_t OA_O16 = 5;
constexpr uint32_t OA_O32 = 6;
constexpr uint32_t OA_X32 = 7;
constexpr uint32_t OA_XNEW = 8;
constexpr uint32_t OA_SCR = 9;
constexpr uint32_t OA_R = 10;
constexpr uint32_t OA_Q = 11;
constexpr uint32_t OA_KV = 12;
constexpr uint32_t OA_MSK = 13;
constexpr uint32_t OA_SS = 14;
constexpr uint32_t OA_M = 15;
constexpr uint32_t OA_PL = 16;
constexpr uint32_t OA_OP = 17;
constexpr uint32_t OA_D = 18;
constexpr uint32_t OA_HEAD = 19;
constexpr uint32_t OA_STAT = 20;
constexpr uint32_t OA_N = 21;
constexpr uint32_t OD_N = OD_A + OA_N;  // 35

// ------------------------------------------------------------------ sync words
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_GO = 0;
constexpr uint32_t S_ARR = 1;
constexpr uint32_t S_NCDONE = 2;
constexpr uint32_t S_OPK = 3;
constexpr uint32_t S_W_VAL = 4;
constexpr uint32_t S_NR0 = 5;
constexpr uint32_t S_NR1 = 6;
constexpr uint32_t S_SRC_GO = 7;
constexpr uint32_t S_SRC_W = 8;
constexpr uint32_t S_SRC_I = 9;
constexpr uint32_t S_SRC_KV = 10;
constexpr uint32_t S_KVF0 = 12;     // 12..15: 4 feeder mcast flags for W_VATTN (ZERO atomics!)
constexpr uint32_t S_W_RDY0 = 16;   // 16..24 (up to 9 bands!)
constexpr uint32_t S_IV0 = 26;      // 26..36 (up to 10 K pieces!)
constexpr uint32_t S_S16 = 38;      // W_VQKV row-mcast VVEC+cos+sin flag!
constexpr uint32_t S_SRC_S16 = 39;
constexpr uint32_t S_SHARE = 44;    // 44..95 (52 words for Op+Lay!)
constexpr uint32_t S_WORDS = 96;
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
constexpr uint32_t CT_EMB_BF16 = 9;
constexpr uint32_t CT_QKV_BF16 = 10;
constexpr uint32_t CT_ARENA = 11;
constexpr uint32_t CT_ACC = 12;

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
constexpr uint32_t C_X_V = 0;
constexpr uint32_t C_XN_V = 1;      // bf16 [MT*32, 2560]
constexpr uint32_t C_TEMP_V = 2;    // fp32 [MT*32, 2560]
constexpr uint32_t C_Q_V = 3;       // bf16 [8 * MT * 32, 256]
constexpr uint32_t C_CTX_V = 4;     // bf16 [MT*32, 2048]
constexpr uint32_t C_H_V = 5;       // bfp8 [MT*32, 10240]
constexpr uint32_t C_K_ALL = 6;     // bfp8 [34 * MAX_PT * 32, 1024]
constexpr uint32_t C_V_ALL = 7;     // bfp8 [34 * MAX_PT * 32, 1024]
constexpr uint32_t C_TOK = 8;
constexpr uint32_t C_EMB = 9;
constexpr uint32_t C_IMG_RM = 10;
constexpr uint32_t C_MASK = 11;
constexpr uint32_t C_COS_SL = 12;
constexpr uint32_t C_SIN_SL = 13;
constexpr uint32_t C_COS_FU = 14;
constexpr uint32_t C_SIN_FU = 15;
constexpr uint32_t C_VVEC = 16;
constexpr uint32_t C_CONST = 17;
constexpr uint32_t C_WV_QKV0 = 18;  // 18..51
constexpr uint32_t C_WV0 = 52;      // 52..84
constexpr uint32_t C_NOCX0 = 85;    // 85..85+NCOL-1
constexpr uint32_t C_N = 85 + NCOL;

constexpr uint32_t W_BUDGET = 262144;

struct Op {
    uint32_t op, kind, what, layer;
    uint32_t mt, nb, rpb, kt, np, ct, piece, wbf16, in0_8, epi;
    uint32_t items;
};

struct Lay {
    uint32_t in0, w, w_slots, s16, s32, o8, o16, o32;
    uint32_t x32, xnew, scr, r, q, kv, msk, ss, m, pl, op_, d, head, stat;
    uint32_t tok, rm, stage, end;
};

FORCE_INLINE uint32_t split_n(uint32_t total, uint32_t c) { return total / NCOL + (c < total % NCOL ? 1 : 0); }
FORCE_INLINE uint32_t split_0(uint32_t total, uint32_t c) {
    return c * (total / NCOL) + (c < total % NCOL ? c : total % NCOL);
}
FORCE_INLINE uint32_t mm_pairs(const Op& o, uint32_t x) {
    return (o.what == W_VQKV) ? qkv_col_n(x) : split_n(o.np, x);
}
FORCE_INLINE uint32_t mm_pair0(const Op& o, uint32_t x) {
    return (o.what == W_VQKV) ? qkv_col_p0(x) : split_0(o.np, x);
}
FORCE_INLINE uint32_t mm_nq(const Op& o) { return o.kt / o.piece; }
FORCE_INLINE uint32_t mm_wtile(const Op& o) { return o.wbf16 ? dm05::T16 : dm05::T8; }
FORCE_INLINE uint32_t mm_page_tiles(const Op& o) { return o.ct * o.piece; }
FORCE_INLINE uint32_t mm_page_bytes(const Op& o) { return mm_page_tiles(o) * mm_wtile(o); }
FORCE_INLINE uint32_t op_bank_bytes(const Op& o) {
    return dm05::ceil_div(o.np * mm_nq(o), dm05::N_BANKS) * mm_page_bytes(o);
}

#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t MAX_PT = get_compile_time_arg_val(CT_MAX_PT);
constexpr uint32_t NB = get_compile_time_arg_val(CT_NB);
constexpr uint32_t RPB = get_compile_time_arg_val(CT_RPB);
constexpr uint32_t MT = get_compile_time_arg_val(CT_MT);
constexpr uint32_t P_TOK = get_compile_time_arg_val(CT_P);
constexpr uint32_t QKV_BF16 = get_compile_time_arg_val(CT_QKV_BF16);

FORCE_INLINE bool v_attn_map(uint32_t x, uint32_t y, uint32_t& r, uint32_t& g) {
    if (x < 10 && y < 10) {
        const uint32_t gx = (x >= 5) ? 1u : 0u;
        const uint32_t gy = (y >= 5) ? 1u : 0u;
        g = gy * 2u + gx;
        r = (y - gy * 5u) * 5u + (x - gx * 5u);
        return r < PT;
    }
    return false;
}

DM_OS Op describe(uint32_t op) {
    Op o{};
    o.op = op;
    uint32_t what = 0, layer = 0;
    if (op == 0) {
        what = W_EMBED;
    } else if (op == 1) {
        what = W_VRMS1;
        layer = 0;
    } else if (op < OP_L33) {
        layer = (op - OP_L0) / OPS_PER_LAYER;
        what = W_VQKV + (op - OP_L0) % OPS_PER_LAYER;
    } else {
        layer = 33;
        what = W_VQKV;
    }
    o.what = what;
    o.layer = layer;
    auto mm = [&](uint32_t mt, uint32_t nb, uint32_t kt, uint32_t np, uint32_t ct, uint32_t piece, uint32_t wbf16,
                  uint32_t in0_8, uint32_t epi) {
        o.kind = K_MM;
        o.mt = mt;
        o.nb = nb;
        o.rpb = mt / nb;
        o.kt = kt;
        o.np = np;
        o.ct = ct;
        o.piece = piece;
        o.wbf16 = wbf16;
        o.in0_8 = in0_8;
        o.epi = epi;
    };
    switch (what) {
        case W_EMBED:
            o.kind = K_EMBED;
            o.items = MT * 4;
            break;
        case W_VRMS1:
        case W_VPOST_ATTN_RMS2:
        case W_VPOST_MLP_RMS1:
            o.kind = K_NORM;
            o.items = MT * NCG_V;
            break;
        case W_VQKV: mm(MT, NB, V_D, V_NQKV / 4, 4, V_PIECE_20, QKV_BF16, 0, E_QK_ROPE); break;
        case W_VATTN:
            o.kind = K_ATTN;
            o.items = PT * V_HKV;
            break;
        case W_VO: mm(MT, NB, V_NQ, V_D / 2, 2, V_PIECE_16, 0, 0, E_NONE); break;
        case W_VGU: mm(MT, NB, V_D, V_I / 2, 4, V_PIECE_16, 0, 0, E_GEGLU); break;
        case W_VDOWN: mm(MT, NB, V_I, V_D / 2, 2, V_PIECE_DN, 0, 1, E_NONE); break;
        default: o.kind = K_NOP; break;
    }
    return o;
}

DM_OS uint32_t mm_arena_off(const Op& o) {
    if (o.what == W_VQKV || o.what == W_VO) {
        return 0;
    }
    const uint32_t base_op = OP_L0 + o.layer * OPS_PER_LAYER;
    uint32_t off = op_bank_bytes(describe(base_op + 2));  // VO
    if (o.what == W_VDOWN) {
        off += op_bank_bytes(describe(base_op + 4));  // VGU
    }
    return off;
}

DM_OS Lay layout(const Op& o) {
    Lay y{};
    uint32_t a = 0;
    auto take = [&](uint32_t bytes) {
        const uint32_t r = a;
        a += (bytes + 63u) & ~63u;
        return r;
    };
    if (o.kind == K_MM) {
        const uint32_t rp = o.rpb;
        const uint32_t pb = mm_page_bytes(o);
        y.in0 = take(rp * o.kt * (o.in0_8 ? dm05::T8 : dm05::T16));
        if (o.what == W_VDOWN) {
            y.w_slots = (rp == 2) ? 3u : 2u;
        } else if (o.what == W_VGU) {
            y.w_slots = 5u;  // exact nq=5 resident slots (reused by sub-blocks at RPB=3!)
        } else if (o.what == W_VQKV) {
            y.w_slots = 4u;  // exact nq=4 resident slots (reused by sub-blocks at RPB=3!)
        } else {
            y.w_slots = W_BUDGET / pb;
            if (y.w_slots > 6) y.w_slots = 6;
            if (y.w_slots < 2) y.w_slots = 2;
        }
        y.w = take(y.w_slots * pb);
        if (o.what == W_VQKV) {
            y.head = take(V_HD * rp * dm05::T16);
            y.s16 = take((16 + 2 * rp * V_HD) * dm05::T16);
            y.d = take(2 * dm05::T32);
            y.scr = take(2 * dm05::T32);
            y.o16 = take(4 * rp * dm05::T16);
            y.o8 = take(16 * dm05::T8);  // wrap-safe for V (8 / 8+4) & K (2)
        } else if (o.what == W_VGU) {
            y.o8 = take(12 * dm05::T8);  // wrap-safe for both RPB=2 (4) and RPB=3 (4+2=6)
        } else {
            y.o16 = take(2 * o.ct * rp * dm05::T16);  // bf16 TEMP_V!
        }
        // Depth-8 trid staging on weight feeder row WF_Y = 9 (empty compute arena!)
        y.stage = 0;
        if (8 * pb > a) {
            a = 8 * pb;
        }
    } else if (o.kind == K_NORM) {
        const bool is_post = (o.what == W_VPOST_ATTN_RMS2 || o.what == W_VPOST_MLP_RMS1);
        y.x32 = take(V_NORM_K * (is_post ? dm05::T16 : dm05::T32));
        y.scr = take(2 * dm05::T32);
        y.r = take((is_post ? 2 : 1) * NCG_V * dm05::T32);
        y.stat = take(1 * dm05::T32);
        y.o16 = take(V_NORM_K * dm05::T16);
        if (is_post) {
            y.s16 = take(V_NORM_K * dm05::T16);
            y.s32 = take(V_NORM_K * dm05::T32);
            y.xnew = take(V_NORM_K * dm05::T32);
            y.o32 = take(8 * dm05::T32);
        }
    } else if (o.kind == K_ATTN) {
        // 1-pass 2-head (rt=2) non-chunked Attention (all PT<=24 K/V tiles already resident in L1!)
        y.q = take(V_GQA * V_HD * dm05::T16);
        y.kv = take(2 * PT * V_HD * dm05::T8);
        y.msk = take(PT * dm05::T16);
        y.ss = take(V_GQA * PT * dm05::T16);    // S[2, PT] bf16 (TRISC2->TRISC0)
        y.d = take(V_GQA * PT * dm05::T16);     // P[2, PT] bf16 (TRISC2->TRISC0, zero stall!)
        y.m = take(V_GQA * dm05::T16);          // m[2] / inv_l[2] bf16 (TRISC2->TRISC0)
        y.op_ = take(V_GQA * V_HD * dm05::T16); // O[2, 8] bf16 (TRISC2->TRISC0)
        y.o16 = take(V_GQA * V_HD * dm05::T16); // OUT[2, 8] bf16 (TRISC2->BRISC)
    } else if (o.kind == K_EMBED) {
        y.tok = take(P_TOK * 4 > 64 ? P_TOK * 4 : 64);
        y.rm = take(32 * 1280);
        y.s16 = take(21 * dm05::T16);
        y.o32 = take(8 * dm05::T32);
    }
    y.end = a;
    return y;
}
#endif

}  // namespace dp
