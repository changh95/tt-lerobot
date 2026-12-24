// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (SMOL_PREFIX) persistent megakernel: constants, op sequence, and L1 arena layouts.
//   - All 16 VLM layer arenas in bfp8_b (160 MB vs 301 MB bf16), depth-4 trid weight streaming
//   - Dense 117-op schedule (zero K_NOP barriers + fused W_CROSS_KV on 10 columns!)
//   - ct=1 on W_VO / W_VDOWN for 11-column load balance (max 3 cols vs 4 cols)
//   - 1D row KV multicast across query rows in W_VATTN (5x..8x fewer DRAM KV reads!)
//   - Fast interleaved Horner SiLU + setexp-poly exp + fused single-acquire attention
#pragma once
#include <cstdint>
#include "smol_common.hpp"

#ifndef SMOL_NCOL
#define SMOL_NCOL 11
#endif

namespace sp {

constexpr uint32_t NCOL = SMOL_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "SMOL_PREFIX runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 8;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ SmolVLM2 Llama model constants (tiles)
constexpr uint32_t V_D = 30;       // hidden 960
constexpr uint32_t V_HQ = 15;      // 15 Q heads
constexpr uint32_t V_HKV = 5;      // 5 KV heads (GQA 3:1)
constexpr uint32_t V_GQA = 3;
constexpr uint32_t V_HD = 2;       // head_dim 64
constexpr uint32_t V_NQ = 30;      // 15 * 2
constexpr uint32_t V_NKV = 10;     // 5 * 2
constexpr uint32_t V_NQKV = 50;    // [Q(30) | K(10) | V(10)] = 25 pairs
constexpr uint32_t V_I = 80;       // MLP 2560
constexpr uint32_t V_L = 16;       // 16 layers
constexpr uint32_t NCG_V = 3;      // RMSNorm column groups: 30 / 3 = 10 tiles/group
constexpr uint32_t V_PIECE_30 = 10;
constexpr uint32_t V_PIECE_80 = 16;
constexpr uint32_t V_PIECE_10 = 10;

// ------------------------------------------------------------------ op sequence (117 dense ops, ZERO K_NOP!)
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_MM = 1;
constexpr uint32_t K_NORM = 2;
constexpr uint32_t K_ATTN = 3;
constexpr uint32_t K_EMBED = 4;

constexpr uint32_t W_EMBED = 1;
constexpr uint32_t W_STATE = 2;
constexpr uint32_t W_VRMS1 = 3;
constexpr uint32_t W_VQKV = 4;
constexpr uint32_t W_VATTN = 5;
constexpr uint32_t W_VO = 6;
constexpr uint32_t W_VRMS2 = 7;
constexpr uint32_t W_VGU = 8;
constexpr uint32_t W_VDOWN = 9;
constexpr uint32_t W_CROSS_KV = 10;  // fused K (cols 0..4) + V (cols 5..9) on odd layers!

// Dense schedule:
//   op 0: W_EMBED, op 1: W_STATE
//   ops 2..106: 7 pairs of (even 7 ops + odd 8 ops = 15 ops/pair -> layers 0..13)
//   ops 107..113: layer 14 (even, 7 ops)
//   ops 114..116: layer 15 (RMS1, VQKV, CROSS_KV = 3 ops)
constexpr uint32_t OP_L0 = 2;
constexpr uint32_t OP_L14 = OP_L0 + 7 * 15;  // 107
constexpr uint32_t OP_L15 = OP_L14 + 7;      // 114
constexpr uint32_t N_OPS = OP_L15 + 3;       // 117

constexpr uint32_t E_NONE = 0;
constexpr uint32_t E_RES = 1;
constexpr uint32_t E_RES_LAST = 2;  // state proj: writes row PT - 1
constexpr uint32_t E_ROPE = 3;      // pairs 0..19 get split-half RoPE, pairs 20..24 do not
constexpr uint32_t E_SWIGLU = 4;    // [up, gate] -> silu(gate) * up

// ------------------------------------------------------------------ circular buffers (0..22)
constexpr uint32_t CB_IN0 = 0;
constexpr uint32_t CB_W8 = 1;      // bfp8 VLM layer weights
constexpr uint32_t CB_W16 = 2;     // bf16 state proj weights
constexpr uint32_t CB_S16 = 3;
constexpr uint32_t CB_S32 = 4;     // UnpackToDestFp32
constexpr uint32_t CB_O16 = 5;
constexpr uint32_t CB_O32 = 6;
constexpr uint32_t CB_X32 = 7;     // FPU operand
constexpr uint32_t CB_SCR = 8;     // FPU operand
constexpr uint32_t CB_R = 9;       // FPU operand
constexpr uint32_t CB_Q = 10;
constexpr uint32_t CB_KV = 11;
constexpr uint32_t CB_MSK = 12;
constexpr uint32_t CB_SS = 13;
constexpr uint32_t CB_M = 14;
constexpr uint32_t CB_PL = 15;     // UnpackToDestFp32
constexpr uint32_t CB_OP = 16;
constexpr uint32_t CB_PM = 17;
constexpr uint32_t CB_D = 18;      // FPU operand
// Static CBs:
constexpr uint32_t CB_CONST = 19;  // bf16 resident constants (CST_N = 3)
constexpr uint32_t CB_SYNC = 20;
constexpr uint32_t CB_OPD = 21;
constexpr uint32_t CB_ARENA = 22;
constexpr uint32_t CB_O8 = 23;     // bfp8 output (K/V caches, XN_V, CTX_V, H_V)
constexpr uint32_t CB_KV8 = 24;    // bfp8 K/V attention input (even layers)
constexpr uint32_t CB_IN08 = 25;   // bfp8 in0 (VQKV/VGU/VO/VDOWN)
constexpr uint32_t N_CBS = 26;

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
constexpr uint32_t OD_WBF16 = 9;
constexpr uint32_t OD_EPI = 10;
constexpr uint32_t OD_WSLOTS = 11;
constexpr uint32_t OD_IN08 = 12;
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
constexpr uint32_t OA_PM = 17;
constexpr uint32_t OA_D = 18;
constexpr uint32_t OA_N = 19;
constexpr uint32_t OD_N = OD_A + OA_N;  // 31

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
constexpr uint32_t S_KVX = 9;
constexpr uint32_t S_W_RDY0 = 16;  // 16..23
constexpr uint32_t S_IV0 = 24;     // 24..31 (up to 8 K pieces)
constexpr uint32_t S_SHARE = 48;   // 48..63
constexpr uint32_t S_WORDS = 64;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_IMG_T = 0;     // num_cameras * 2
constexpr uint32_t CT_LT = 1;        // prompt_bucket / 32
constexpr uint32_t CT_PT = 2;        // IMG_T + LT
constexpr uint32_t CT_NB = 3;        // bands (<= 8)
constexpr uint32_t CT_RPB = 4;       // rows per band (1 for PT <= 8)
constexpr uint32_t CT_MT = 5;        // NB * RPB
constexpr uint32_t CT_NTOK = 6;      // prompt_bucket
constexpr uint32_t CT_EPS_V = 7;     // fp32 bits of 1e-5
constexpr uint32_t CT_INV_VD = 8;    // fp32 bits of 1/960
constexpr uint32_t CT_EMB_SC = 9;    // fp32 bits of sqrt(960)
constexpr uint32_t CT_ARENA = 10;
constexpr uint32_t CT_ACC = 11;      // TensorAccessorArgs (DRAM interleaved)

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
constexpr uint32_t C_X_V = 0;      // fp32 [MT*32, 960]
constexpr uint32_t C_XN_V = 1;     // bf16 [MT*32, 960]
constexpr uint32_t C_Q_V = 2;      // bf16 [15 * MT * 32, 64]
constexpr uint32_t C_CTX_V = 3;    // bf16 [MT*32, 960]
constexpr uint32_t C_H_V = 4;      // bf16 [MT*32, 2560]
constexpr uint32_t C_K_TMP = 5;    // bf16 [PT*32, 320] (unprojected K for odd VLM layers)
constexpr uint32_t C_V_TMP = 6;    // bf16 [PT*32, 320] (unprojected V for odd VLM layers)
constexpr uint32_t C_TOK = 7;      // uint32 [1, NTOK] ROW_MAJOR
constexpr uint32_t C_EMB = 8;      // bf16 [49280, 960] ROW_MAJOR
constexpr uint32_t C_STATE = 9;    // bf16 [32, 64] TILE
constexpr uint32_t C_MASK = 10;    // bf16 [PT*32, PT*32] TILE
constexpr uint32_t C_COS = 11;     // bf16 [PT*32, 64] TILE
constexpr uint32_t C_SIN = 12;     // bf16 [PT*32, 64] TILE
constexpr uint32_t C_CONST = 13;   // bf16 [32, 96] TILE
constexpr uint32_t C_WSTATE = 14;  // bf16 8-bank arena
constexpr uint32_t C_WV0 = 15;     // 15..30: 16 VLM layer bfp8 8-bank arenas
constexpr uint32_t C_KC0 = 31;     // 31..46: 16 K_cache[l] bf16 [PT*32, 320] TILE
constexpr uint32_t C_VC0 = 47;     // 47..62: 16 V_cache[l] bf16 [PT*32, 320] TILE
constexpr uint32_t C_NOCX0 = 63;   // 63..63+NCOL-1
constexpr uint32_t C_N = 63 + NCOL;

constexpr uint32_t W_BUDGET = 262144;

struct Op {
    uint32_t op, kind, what, layer;
    uint32_t mt, nb, rpb, kt, np, ct, piece, wbf16, in0_8, epi;
    uint32_t items;
};

struct Lay {
    uint32_t in0, in0_bytes, w, w_slots, s16, s32, o16, o8, o32;
    uint32_t x32, scr, r, q, kv, msk, ss, m, pl, op_, pm, d;
    uint32_t tok, rm, stage, stage_bytes, end;
};

FORCE_INLINE uint32_t split_n(uint32_t total, uint32_t c) { return total / NCOL + (c < total % NCOL ? 1 : 0); }
FORCE_INLINE uint32_t split_0(uint32_t total, uint32_t c) {
    return c * (total / NCOL) + (c < total % NCOL ? c : total % NCOL);
}
FORCE_INLINE uint32_t mm_pairs(const Op& o, uint32_t x) { return split_n(o.np, x); }
FORCE_INLINE uint32_t mm_pair0(const Op& o, uint32_t x) { return split_0(o.np, x); }
FORCE_INLINE uint32_t mm_nq(const Op& o) { return o.kt / o.piece; }
FORCE_INLINE uint32_t mm_wtile(const Op& o) { return o.wbf16 ? smol::T16 : smol::T8; }
FORCE_INLINE uint32_t mm_page_tiles(const Op& o) { return o.ct * o.piece; }
FORCE_INLINE uint32_t mm_page_bytes(const Op& o) { return mm_page_tiles(o) * mm_wtile(o); }
FORCE_INLINE uint32_t op_bank_bytes(const Op& o) {
    return smol::ceil_div(o.np * mm_nq(o), smol::N_BANKS) * mm_page_bytes(o);
}

#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t IMG_T = get_compile_time_arg_val(CT_IMG_T);
constexpr uint32_t LT = get_compile_time_arg_val(CT_LT);
constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t NB = get_compile_time_arg_val(CT_NB);
constexpr uint32_t RPB = get_compile_time_arg_val(CT_RPB);
constexpr uint32_t MT = get_compile_time_arg_val(CT_MT);
constexpr uint32_t NTOK = get_compile_time_arg_val(CT_NTOK);

// 2D Attention mapping: x = r (0..PT-1), y = g (0..V_HKV-1) -> each KV head is ONE 1D horizontal row!
FORCE_INLINE bool v_attn_map(uint32_t x, uint32_t y, uint32_t& r, uint32_t& g) {
    if (x < PT && y < V_HKV) {
        r = x;
        g = y;
        return true;
    }
    return false;
}

SMOL_OS Op describe(uint32_t op) {
    Op o{};
    o.op = op;
    uint32_t what = 0, layer = 0;
    if (op == 0) {
        what = W_EMBED;
    } else if (op == 1) {
        what = W_STATE;
    } else if (op < OP_L14) {
        const uint32_t idx = op - OP_L0;
        const uint32_t pair = idx / 15;
        const uint32_t rem = idx % 15;
        if (rem < 7) {
            layer = 2 * pair;
            what = W_VRMS1 + rem;
        } else {
            layer = 2 * pair + 1;
            const uint32_t sub = rem - 7;
            what = (sub < 7) ? (W_VRMS1 + sub) : W_CROSS_KV;
        }
    } else if (op < OP_L15) {
        layer = 14;
        what = W_VRMS1 + (op - OP_L14);
    } else {
        layer = 15;
        const uint32_t sub = op - OP_L15;
        what = (sub == 0) ? W_VRMS1 : (sub == 1) ? W_VQKV : W_CROSS_KV;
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
            o.items = LT * 3;
            break;
        case W_STATE: mm(1, 1, 2, V_D / 2, 2, 2, 1, 0, E_RES_LAST); break;
        case W_VRMS1:
        case W_VRMS2:
            o.kind = K_NORM;
            o.items = MT * NCG_V;
            break;
        case W_VQKV: mm(MT, NB, V_D, V_NQKV / 2, 2, V_PIECE_30, 0, 1, E_ROPE); break;
        case W_VATTN:
            o.kind = K_ATTN;
            o.items = PT * V_HKV;
            break;
        case W_VO: mm(MT, NB, V_D, V_D, 1, V_PIECE_30, 0, 1, E_RES); break;
        case W_VGU: mm(MT, NB, V_D, V_I, 2, V_PIECE_30, 0, 1, E_SWIGLU); break;
        case W_VDOWN: mm(MT, NB, V_I, V_D, 1, V_PIECE_80, 0, 1, E_RES); break;
        case W_CROSS_KV: mm(MT, NB, V_NKV, V_NKV, 2, V_PIECE_10, 0, 0, E_NONE); break;
        default: o.kind = K_NOP; break;
    }
    return o;
}

SMOL_OS uint32_t layer_op0(uint32_t layer) {
    if (layer == 15) return OP_L15;
    if (layer == 14) return OP_L14;
    return OP_L0 + (layer >> 1) * 15 + ((layer & 1u) ? 7u : 0u);
}

SMOL_OS uint32_t mm_arena_off(const Op& o) {
    if (o.what == W_STATE || o.what == W_VQKV) {
        return 0;
    }
    uint32_t off = 0;
    const uint32_t base_op = layer_op0(o.layer);
    if (o.layer == 15) {
        return op_bank_bytes(describe(base_op + 1));  // after VQKV -> W_CROSS_KV
    }
    // l < 15: sub indices: 1=VQKV, 3=VO, 5=VGU, 6=VDOWN, 7=CROSS_KV
    const uint32_t subs[5] = {1, 3, 5, 6, 7};
    const uint32_t whats[5] = {W_VQKV, W_VO, W_VGU, W_VDOWN, W_CROSS_KV};
    for (uint32_t i = 0; i < 5; ++i) {
        if (whats[i] == o.what) {
            return off;
        }
        off += op_bank_bytes(describe(base_op + subs[i]));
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
        const uint32_t pb = mm_page_bytes(o);
        y.in0_bytes = rp * o.kt * (o.in0_8 ? smol::T8 : smol::T16);
        y.in0 = take(y.in0_bytes);
        y.w_slots = W_BUDGET / pb;
        if (y.w_slots > 6) y.w_slots = 6;
        if (y.w_slots < 2) y.w_slots = 2;
        y.w = take(y.w_slots * pb);
        if (o.epi == E_ROPE) {
            y.s16 = take(8 * rp * smol::T16);
        }
        if (o.epi == E_RES || o.epi == E_RES_LAST) {
            y.s32 = take(2 * o.ct * rp * smol::T32);
        }
        if (o.what == W_VQKV) {
            y.o16 = take(2 * o.ct * rp * smol::T16);
            if ((o.layer & 1u) == 0) {
                y.o8 = take(2 * o.ct * rp * smol::T8);
            }
        } else if (o.what == W_CROSS_KV || o.what == W_VGU) {
            y.o8 = take(2 * o.ct * rp * smol::T8);
        } else {
            y.o32 = take(2 * o.ct * rp * smol::T32);
        }
        // Depth-4 trid staging on weight feeder core (x, WF_Y)
        y.stage = 0;
        y.stage_bytes = pb;
        if (4 * pb > a) {
            a = 4 * pb;
        }
    } else if (o.kind == K_NORM) {
        y.x32 = take(10 * smol::T32);
        y.o8 = take(10 * smol::T8);
        y.scr = take(2 * smol::T32);
        y.r = take(NCG_V * smol::T32);
        y.o32 = take(1 * smol::T32);
    } else if (o.kind == K_ATTN) {
        const uint32_t kv_tb = (o.layer & 1u) ? smol::T16 : smol::T8;
        y.q = take(V_GQA * V_HD * smol::T16);
        y.kv = take(2 * PT * V_HD * kv_tb);
        y.msk = take(PT * smol::T16);
        y.ss = take(8 * smol::T16);
        y.m = take(smol::T16);
        y.pl = take(2 * smol::T32);
        const uint32_t np = smol::ceil_div(PT, 6);
        y.op_ = take(2 * np * V_HD * smol::T16);
        y.pm = take(2 * np * smol::T16);
        y.d = take(np * smol::T32);
        y.o8 = take(2 * V_HD * smol::T8);
    } else if (o.kind == K_EMBED) {
        y.tok = take(NTOK * 4 > 64 ? NTOK * 4 : 64);
        y.rm = take(32 * 640);
        y.s16 = take(10 * smol::T16);
        y.o32 = take(10 * smol::T32);
    }
    y.end = a;
    return y;
}
#endif

}  // namespace sp
