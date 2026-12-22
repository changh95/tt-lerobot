// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (C3N_PREFIX) persistent megakernel: constants, op sequence, and L1 arena layouts.
// Runs on-device Token Embedding + 36L Qwen3-VL Understanding Pathway:
//   - Pre-Norm RMSNorm (eps=1e-6), bfp8 8-bank QKV(ct=2) / O(ct=4,+res) / GU(ct=4,SwiGLU) / DOWN(ct=2,pc=48,+res)
//   - Fused QK-RMSNorm (q_norm*scale, k_norm) + 3D interleaved Split-Half M-RoPE (shared K_ALL for self + gen!)
//   - Single-chunk GQA 4:1 causal FlashAttn (PT <= 8) with fused P@V + l + recip(l) in DST
//   -> 36 consolidated (K_ALL, V_ALL) caches shared with Stage 2 (C3N_GEN_DENOISE)
#pragma once
#include <cstdint>
#include "c3n_common.hpp"

#ifndef C3N_NCOL
#define C3N_NCOL 11
#endif

namespace cp {

constexpr uint32_t NCOL = C3N_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "C3N_PREFIX runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 9;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ op sequence
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_MM = 1;
constexpr uint32_t K_NORM = 2;
constexpr uint32_t K_QK_ROPE = 3;
constexpr uint32_t K_ATTN = 4;
constexpr uint32_t K_EMBED = 5;

constexpr uint32_t W_EMBED = 1;
constexpr uint32_t W_RMS1 = 2;
constexpr uint32_t W_QKV = 3;
constexpr uint32_t W_QK_ROPE = 4;
constexpr uint32_t W_ATTN = 5;
constexpr uint32_t W_O = 6;
constexpr uint32_t W_RMS2 = 7;
constexpr uint32_t W_GU = 8;
constexpr uint32_t W_DOWN = 9;

// op 0: W_EMBED
// layers 0..34: 8 ops/layer (RMS1, QKV, QK_ROPE, ATTN, O, RMS2, GU, DOWN)
// layer 35: 3 ops (RMS1, QKV, QK_ROPE) -> writes final K_ALL[35], V_ALL[35]
constexpr uint32_t OPS_PER_LAYER = 8;
constexpr uint32_t OP_L0 = 1;
constexpr uint32_t OP_L35 = OP_L0 + (c3n::N_LAYERS - 1) * OPS_PER_LAYER;  // 281
constexpr uint32_t N_OPS = OP_L35 + 3;                                     // 284

constexpr uint32_t E_NONE = 0;
constexpr uint32_t E_SWIGLU = 1;  // [up0, gate0, up1, gate1] -> [up0*silu(gate0), up1*silu(gate1)]

// ------------------------------------------------------------------ circular buffers (0..19)
constexpr uint32_t CB_IN0 = 0;
constexpr uint32_t CB_W8 = 1;      // bfp8 weights
constexpr uint32_t CB_S16 = 2;     // bf16 side (embed tiles / QK norm+cos+sin)
constexpr uint32_t CB_S32 = 3;     // fp32 side (UnpackToDestFp32: streamed residual in W_O / W_DOWN)
constexpr uint32_t CB_O16 = 4;     // bf16 out
constexpr uint32_t CB_O32 = 5;     // fp32 out
constexpr uint32_t CB_X32 = 6;     // fp32 norm input (FPU operand)
constexpr uint32_t CB_SCR = 7;     // fp32 norm rstd scratch (FPU operand)
constexpr uint32_t CB_R = 8;       // fp32 norm stats exchange (FPU operand)
constexpr uint32_t CB_Q = 9;       // bf16 attn Q / QK_ROPE input
constexpr uint32_t CB_KV = 10;     // bf16 attn K|V
constexpr uint32_t CB_MSK = 11;    // bf16 2D attn mask
constexpr uint32_t CB_SS = 12;     // bf16 attn scores / P
constexpr uint32_t CB_M = 13;      // bf16 attn row max
constexpr uint32_t CB_D = 14;      // fp32 PACK-only sum_sq in K_QK_ROPE
// Static CBs (never re-pointed):
constexpr uint32_t CB_CONST = 15;  // bf16 resident constants (CST_N = 3 tiles)
constexpr uint32_t CB_SYNC = 16;   // raw sync words
constexpr uint32_t CB_OPD = 17;    // raw op descriptors NCRISC -> TRISC
constexpr uint32_t CB_ARENA = 18;  // raw contiguous L1 arena
constexpr uint32_t CB_STAT = 19;   // fp32 PACK -> BRISC only (1 stats tile in K_NORM)

constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_WHAT = 1;
constexpr uint32_t OD_LAYER = 2;
constexpr uint32_t OD_KT = 3;
constexpr uint32_t OD_PIECE = 4;
constexpr uint32_t OD_NP = 5;
constexpr uint32_t OD_P0 = 6;
constexpr uint32_t OD_EPI = 7;
constexpr uint32_t OD_RES = 8;
constexpr uint32_t OD_CT = 9;
constexpr uint32_t OD_WSLOTS = 10;
constexpr uint32_t OD_NITEMS = 11;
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
constexpr uint32_t OA_D = 14;
constexpr uint32_t OA_N = 15;
constexpr uint32_t OD_N = OD_A + OA_N;  // 27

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
constexpr uint32_t S_W_RDY0 = 16;   // 16..25 (up to 10 receiver rows)
constexpr uint32_t S_IV0 = 28;      // 28..39 (up to nq=12 K-pieces)
constexpr uint32_t S_SHARE = 44;    // 44..79 (576 B for Op + Lay)
constexpr uint32_t S_WORDS = 80;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_PT = 0;         // prompt row tiles (4, 6, 8)
constexpr uint32_t CT_MAX_PT = 1;     // max PT across buckets (stride inside K_ALL / V_ALL)
constexpr uint32_t CT_P = 2;          // PT * 32 (128, 192, 256)
constexpr uint32_t CT_EPS = 3;        // f32_bits(1e-6)
constexpr uint32_t CT_INV_D = 4;      // f32_bits(1.0 / 4096.0)
constexpr uint32_t CT_INV_HD = 5;     // f32_bits(1.0 / 128.0)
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
constexpr uint32_t C_X_U = 0;       // fp32 [PT*32, 4096] TILE
constexpr uint32_t C_XN_U = 1;      // bf16 [PT*32, 4096] TILE
constexpr uint32_t C_Q_U = 2;       // bf16 [32 * PT * 32, 128] TILE
constexpr uint32_t C_CTX_U = 3;     // bf16 [PT*32, 4096] TILE
constexpr uint32_t C_H_U = 4;       // bf16 [PT*32, 12288] TILE
constexpr uint32_t C_K_ALL = 5;     // bf16 [36 * MAX_PT * 32, 1024] TILE (QK-norm+RoPE K for self & gen!)
constexpr uint32_t C_V_ALL = 6;     // bf16 [36 * MAX_PT * 32, 1024] TILE (V for self & gen!)
constexpr uint32_t C_TOK = 7;       // uint32 [1, P] ROW_MAJOR
constexpr uint32_t C_EMB = 8;       // bf16 [151936, 4096] ROW_MAJOR
constexpr uint32_t C_MASK = 9;      // bf16 [PT*32, PT*32] TILE
constexpr uint32_t C_COS_P = 10;    // bf16 [PT*32, 128] TILE
constexpr uint32_t C_SIN_P = 11;    // bf16 [PT*32, 128] TILE
constexpr uint32_t C_PVEC = 12;     // bf16 [36 * 8 * 32, 32] TILE ([q_norm*scale(4), k_norm(4)]/layer)
constexpr uint32_t C_CONST = 13;    // bf16 [32, 3*32] TILE
constexpr uint32_t C_WU0 = 14;      // 14..49: 36 bfp8 8-bank arenas
constexpr uint32_t C_NOCX0 = 50;    // 50..50+NCOL-1
constexpr uint32_t C_N = 50 + NCOL;

constexpr uint32_t W_BUDGET = 229376;  // 224 KB weight CB budget (6 slots for 34 KB, 3 slots for 68 KB, 2 slots for 102 KB)

struct Op {
    uint32_t op, kind, what, layer;
    uint32_t nb, kt, np, piece, epi, res, ct;
    uint32_t items;
};

struct Lay {
    uint32_t in0, in0_bytes, w, w_slots, s16, s32, o16, o32;
    uint32_t x32, scr, r, q, kv, msk, ss, m, d;
    uint32_t tok, rm, stage, stage_bytes, end;
};

FORCE_INLINE uint32_t split_n(uint32_t total, uint32_t c) { return total / NCOL + (c < total % NCOL ? 1 : 0); }
FORCE_INLINE uint32_t split_0(uint32_t total, uint32_t c) {
    return c * (total / NCOL) + (c < total % NCOL ? c : total % NCOL);
}
FORCE_INLINE uint32_t mm_pairs(const Op& o, uint32_t x) { return split_n(o.np, x); }
FORCE_INLINE uint32_t mm_pair0(const Op& o, uint32_t x) { return split_0(o.np, x); }
FORCE_INLINE uint32_t mm_nq(const Op& o) { return o.kt / o.piece; }
FORCE_INLINE uint32_t mm_page_tiles(const Op& o) { return o.ct * o.piece; }
FORCE_INLINE uint32_t mm_page_bytes(const Op& o) { return mm_page_tiles(o) * c3n::T8; }
FORCE_INLINE uint32_t op_bank_bytes(const Op& o) {
    return c3n::ceil_div(o.np * mm_nq(o), c3n::N_BANKS) * mm_page_bytes(o);
}

#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t MAX_PT = get_compile_time_arg_val(CT_MAX_PT);
constexpr uint32_t P_TOK = get_compile_time_arg_val(CT_P);

C3_OS Op describe(uint32_t op) {
    Op o{};
    o.op = op;
    uint32_t what = 0, layer = 0;
    if (op == 0) {
        what = W_EMBED;
    } else if (op < OP_L35) {
        layer = (op - OP_L0) / OPS_PER_LAYER;
        what = W_RMS1 + (op - OP_L0) % OPS_PER_LAYER;
    } else {
        layer = c3n::N_LAYERS - 1;
        what = W_RMS1 + (op - OP_L35);
    }
    o.what = what;
    o.layer = layer;
    auto mm = [&](uint32_t kt, uint32_t np, uint32_t piece, uint32_t epi, uint32_t res, uint32_t ct) {
        o.kind = K_MM;
        o.nb = PT;
        o.kt = kt;
        o.np = np;
        o.piece = piece;
        o.epi = epi;
        o.res = res;
        o.ct = ct;
    };
    switch (what) {
        case W_EMBED:
            o.kind = K_EMBED;
            o.items = PT * c3n::NCG;  // PT * 8 (32, 48, 64 <= 110)
            break;
        case W_RMS1:
        case W_RMS2:
            o.kind = K_NORM;
            o.items = PT * c3n::NCG;  // PT * 8
            break;
        case W_QKV: mm(c3n::D_T, c3n::NQKV_T / 2, 16, E_NONE, 0, 2); break;
        case W_QK_ROPE:
            o.kind = K_QK_ROPE;
            o.items = PT * (c3n::H_Q + c3n::H_KV);  // PT * 40 (160, 240, 320)
            break;
        case W_ATTN:
            o.kind = K_ATTN;
            o.items = PT * c3n::H_KV;  // PT * 8 (32, 48, 64 <= 110)
            break;
        case W_O: mm(c3n::NQ_T, c3n::D_T / 4, 16, E_NONE, 1, 4); break;
        case W_GU: mm(c3n::D_T, c3n::I_T / 2, 16, E_SWIGLU, 0, 4); break;
        case W_DOWN: mm(c3n::I_T, c3n::D_T / 2, 48, E_NONE, 1, 2); break;
        default: o.kind = K_NOP; break;
    }
    return o;
}

C3_OS uint32_t mm_arena_off(const Op& o) {
    // Per-layer bfp8 arena holds [QKV, O, GU, DOWN] (layer 35 holds only [QKV])
    if (o.what == W_QKV) {
        return 0;
    }
    const uint32_t base_op = OP_L0 + o.layer * OPS_PER_LAYER;
    uint32_t off = op_bank_bytes(describe(base_op + 1));  // QKV
    if (o.what == W_O) return off;
    off += op_bank_bytes(describe(base_op + 4));          // O
    if (o.what == W_GU) return off;
    off += op_bank_bytes(describe(base_op + 6));          // GU
    return off;                                           // DOWN
}

C3_OS Lay layout(const Op& o) {
    Lay y{};
    uint32_t a = 0;
    auto take = [&](uint32_t bytes) {
        const uint32_t r = a;
        a += (bytes + 63u) & ~63u;
        return r;
    };
    if (o.kind == K_MM) {
        y.in0_bytes = o.kt * c3n::T16;
        y.in0 = take(y.in0_bytes);
        y.w_slots = W_BUDGET / mm_page_bytes(o);
        if (y.w_slots > 6) y.w_slots = 6;
        if (y.w_slots < 2) y.w_slots = 2;
        y.w = take(y.w_slots * mm_page_bytes(o));
        if (o.res) {
            y.s32 = take(2 * o.ct * c3n::T32);  // double-buffered streamed fp32 residual
            y.o32 = take(2 * o.ct * c3n::T32);
        } else {
            const uint32_t nout = (o.epi == E_SWIGLU) ? (o.ct / 2) : o.ct;
            y.o16 = take(2 * nout * c3n::T16);
        }
        const uint32_t st = mm_page_bytes(o);
        y.stage = 0;
        y.stage_bytes = st;
        if (2 * st > a) a = 2 * st;
    } else if (o.kind == K_NORM) {
        y.x32 = take(c3n::NORM_K * c3n::T32);
        y.scr = take(2 * c3n::T32);
        y.r = take(c3n::NCG * c3n::T32);
        y.d = take(1 * c3n::T32);  // CB_STAT (PACK -> BRISC)
        y.o16 = take(c3n::NORM_K * c3n::T16);
    } else if (o.kind == K_QK_ROPE) {
        y.q = take(c3n::HD_T * c3n::T16);
        y.s16 = take(3 * c3n::HD_T * c3n::T16);  // w[0..3], cos[4..7], sin[8..11]
        y.d = take(2 * c3n::T32);
        y.scr = take(2 * c3n::T32);
        y.o16 = take(4 * c3n::T16);
    } else if (o.kind == K_ATTN) {
        y.q = take(c3n::GQA * c3n::HD_T * c3n::T16);
        y.kv = take(2 * PT * c3n::HD_T * c3n::T16);
        y.msk = take(PT * c3n::T16);
        y.ss = take(PT * c3n::T16);
        y.m = take(c3n::T16);
        y.o16 = take(2 * c3n::HD_T * c3n::T16);
    } else if (o.kind == K_EMBED) {
        y.tok = take(P_TOK * 4 > 64 ? P_TOK * 4 : 64);
        y.rm = take(32 * 1024);  // 32 rows * 512 bf16 = 32 KB
        y.s16 = take(c3n::NORM_K * c3n::T16);
        y.o32 = take(8 * c3n::T32);
    }
    y.end = a;
    return y;
}
#endif

}  // namespace cp
