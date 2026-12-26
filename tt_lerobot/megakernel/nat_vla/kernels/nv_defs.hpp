// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (NAT_VISION) persistent megakernel:
//   Batched 12L SigLIP2-768 (256 patches/cam = 8 tiles/cam) + Affine PostLN +
//   2x2 Pixel-Unshuffle (64 tokens/cam = 2 tiles/cam, 3072 dims) +
//   Projector LayerNorm(3072, eps=1e-5) + Linear1(3072->2560) + Exact GELU + Linear2(2560->1024).
#pragma once
#include <cstdint>
#include "nat_common.hpp"

#ifndef NAT_NCOL
#define NAT_NCOL 11
#endif

namespace nv {

constexpr uint32_t NCOL = NAT_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "NAT_VISION runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 8;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ SigLIP2-768 + Projector constants (tiles)
constexpr uint32_t S_M = 8;        // 256 patches/cam
constexpr uint32_t S_D = 24;       // 768
constexpr uint32_t S_NQKV = 72;    // 2304 (36 pairs)
constexpr uint32_t S_I = 96;       // 3072 (48 pairs)
constexpr uint32_t S_HEADS = 12;
constexpr uint32_t S_HD = 2;       // 64
constexpr uint32_t S_L = 12;
constexpr uint32_t NCG_S = 3;      // 3 * 8 = 24 tiles (768)
constexpr uint32_t NCG_PROJ = 12;  // 12 * 8 = 96 tiles (3072)
constexpr uint32_t NNORM_S = (NCORES / NCG_S) * NCG_S;        // 108 (11x10) or 120 (12x10)
constexpr uint32_t NNORM_P = (NCORES / NCG_PROJ) * NCG_PROJ;  // 108 (11x10) or 120 (12x10)

constexpr uint32_t S_SHUF_M = 2;   // 64 tokens/cam
constexpr uint32_t S_SHUF_K = 96;  // 3072
constexpr uint32_t S_PROJ_H = 80;  // 2560 (40 pairs)
constexpr uint32_t V_D = 32;       // 1024 (16 pairs)

constexpr uint32_t PIECE_PAT = 8;    // 24 / 8 = 3
constexpr uint32_t PIECE_24 = 12;    // 24 / 12 = 2
constexpr uint32_t PIECE_96 = 16;    // 96 / 16 = 6
constexpr uint32_t PIECE_80 = 16;    // 80 / 16 = 5

// Per-layer bias offsets in SVEC (bf16 row-broadcast tiles): layer * SV_N + ...
constexpr uint32_t SV_BQKV = 0;
constexpr uint32_t SV_BO = 72;
constexpr uint32_t SV_BFC1 = 96;
constexpr uint32_t SV_BFC2 = 192;
constexpr uint32_t SV_N = 216;

// ------------------------------------------------------------------ op kinds & whats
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
constexpr uint32_t W_PROJ_LN = 11;
constexpr uint32_t W_PROJ1 = 12;
constexpr uint32_t W_PROJ2 = 13;

constexpr uint32_t OPS_PER_LAYER = 7;
constexpr uint32_t OP_S0 = 1;
constexpr uint32_t OP_POSTLN = OP_S0 + S_L * OPS_PER_LAYER;  // 85
constexpr uint32_t OP_PSHUF = OP_POSTLN + 1;                 // 86
constexpr uint32_t OP_PROJ_LN = OP_PSHUF + 1;                // 87
constexpr uint32_t OP_PROJ1 = OP_PROJ_LN + 1;                // 88
constexpr uint32_t OP_PROJ2 = OP_PROJ1 + 1;                  // 89
constexpr uint32_t N_OPS_GRP = OP_PROJ2 + 1;                 // 90

constexpr uint32_t E_POS = 1;
constexpr uint32_t E_BIAS = 2;
constexpr uint32_t E_BIAS_GELU_TANH = 3;
constexpr uint32_t E_RES_BIAS = 4;
constexpr uint32_t E_BIAS_GELU_EXACT = 5;

// ------------------------------------------------------------------ circular buffers (0..22)
// Group 1: STRICTLY NCRISC -> TRISC0
constexpr uint32_t CB_IN0 = 0;     // bf16 in0
constexpr uint32_t CB_W8 = 1;      // bfp8 weights
constexpr uint32_t CB_W16 = 2;     // bf16 weights (W_PATCH)
constexpr uint32_t CB_S16 = 3;     // bf16 side (pos / bias / post_ln gamma+beta)
constexpr uint32_t CB_S32 = 4;     // fp32 side (residual, UnpackToDestFp32)
constexpr uint32_t CB_IN08 = 5;    // bfp8 in0 (W_SQKV, W_SFC1, W_SFC2)
constexpr uint32_t CB_X32 = 6;     // fp32 norm input (FPU)
constexpr uint32_t CB_R = 7;       // fp32 norm stats exchange (FPU)
constexpr uint32_t CB_Q = 8;       // bf16 attn Q OR proj_ln bf16 input
constexpr uint32_t CB_KV = 9;      // bf16 attn K|V
// Group 2: STRICTLY TRISC2 -> BRISC
constexpr uint32_t CB_O16 = 10;    // bf16 out
constexpr uint32_t CB_O32 = 11;    // fp32 out
constexpr uint32_t CB_O8 = 12;     // bfp8 out
// Group 3: STRICTLY TRISC2 -> TRISC0
constexpr uint32_t CB_SCR = 13;    // fp32 norm scratch (FPU)
constexpr uint32_t CB_SS = 14;     // bf16 attn scores / P
constexpr uint32_t CB_M = 15;      // bf16 attn rowmax
constexpr uint32_t CB_PL = 16;     // fp32 attn inv-rowsum (UnpackToDestFp32)
// Group 4: Static CBs
constexpr uint32_t CB_CONST = 17;  // bf16 resident constants (CST_BASIC_N = 3)
constexpr uint32_t CB_SYNC = 18;   // raw sync words
constexpr uint32_t CB_OPD = 19;    // raw op descriptors NCRISC -> TRISC
constexpr uint32_t CB_ARENA = 20;  // raw contiguous L1 arena
constexpr uint32_t N_CBS = 21;

constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_WHAT = 1;
constexpr uint32_t OD_RPB = 2;
constexpr uint32_t OD_KT = 3;
constexpr uint32_t OD_PIECE = 4;
constexpr uint32_t OD_NP = 5;
constexpr uint32_t OD_NITEMS = 6;
constexpr uint32_t OD_EPI = 7;
constexpr uint32_t OD_WBF16 = 8;
constexpr uint32_t OD_IN08 = 9;
constexpr uint32_t OD_OUT8 = 10;
constexpr uint32_t OD_WSLOTS = 11;
constexpr uint32_t OD_ARG0 = 12;   // norm: ncg; attn: bat_cams
constexpr uint32_t OD_A = 13;
constexpr uint32_t OA_IN0 = 0;
constexpr uint32_t OA_W = 1;
constexpr uint32_t OA_S16 = 2;
constexpr uint32_t OA_S32 = 3;
constexpr uint32_t OA_X32 = 4;
constexpr uint32_t OA_R = 5;
constexpr uint32_t OA_Q = 6;
constexpr uint32_t OA_KV = 7;
constexpr uint32_t OA_O16 = 8;
constexpr uint32_t OA_O32 = 9;
constexpr uint32_t OA_O8 = 10;
constexpr uint32_t OA_SCR = 11;
constexpr uint32_t OA_SS = 12;
constexpr uint32_t OA_M = 13;
constexpr uint32_t OA_PL = 14;
constexpr uint32_t OA_N = 15;
constexpr uint32_t OD_N = OD_A + OA_N;  // 28

// ------------------------------------------------------------------ sync words
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_GO = 0;
constexpr uint32_t S_ARR = 1;
constexpr uint32_t S_NCDONE = 2;
constexpr uint32_t S_OPK = 3;
constexpr uint32_t S_W_VAL = 4;
constexpr uint32_t S_NR0 = 5;
constexpr uint32_t S_KVX = 6;
constexpr uint32_t S_SRC_GO = 7;
constexpr uint32_t S_SRC_W = 8;
constexpr uint32_t S_SRC_I = 9;
constexpr uint32_t S_W_RDY0 = 12;  // 12..19 (8 rows)
constexpr uint32_t S_IV0 = 24;     // 24..35 (up to 12 cols)
constexpr uint32_t S_SHARE = 40;   // 40..63 (384 B)
constexpr uint32_t S_WORDS = 64;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_NUM_CAMS = 0;
constexpr uint32_t CT_EPS_S = 1;
constexpr uint32_t CT_EPS_P = 2;
constexpr uint32_t CT_ARENA = 3;
constexpr uint32_t CT_ACC = 4;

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
constexpr uint32_t C_PATCH_IN = 0;
constexpr uint32_t C_VIS_OUT = 1;
constexpr uint32_t C_X_S = 2;
constexpr uint32_t C_XN_S = 3;
constexpr uint32_t C_XN_S8 = 4;
constexpr uint32_t C_QKV_S = 5;
constexpr uint32_t C_CTX_S = 6;
constexpr uint32_t C_H_S = 7;
constexpr uint32_t C_SHUF_S = 8;
constexpr uint32_t C_SHUF_N = 9;
constexpr uint32_t C_PROJ_H = 10;
constexpr uint32_t C_POS = 11;
constexpr uint32_t C_SVEC = 12;
constexpr uint32_t C_POSTLN = 13;  // [48, 32] bf16: 24 gamma + 24 beta tiles
constexpr uint32_t C_BPROJ1 = 14;
constexpr uint32_t C_BPROJ2 = 15;
constexpr uint32_t C_CONST = 16;
constexpr uint32_t C_WPATCH = 17;
constexpr uint32_t C_WPROJ = 18;
constexpr uint32_t C_WS0 = 19;     // 19..30 (12 SigLIP layer arenas)
constexpr uint32_t C_NOCX0 = 31;   // 31..31+NCOL-1
constexpr uint32_t C_N = 31 + NCOL;

// Attention head mapping: 12 heads x 8 query-row tiles = 96 cores (each head = 1D 8-core rectangle!)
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

struct Op {
    uint32_t op, kind, what, layer;
    uint32_t nb, rpb, kt, np, piece, wbf16, in0_8, out_8, epi;
    uint32_t items, ncg;
};

struct Lay {
    uint32_t in0, w, w_slots, s16, s32, x32, r, q, kv, o16, o32, o8, scr, ss, m, pl, stage, end;
};

FORCE_INLINE uint32_t split_n(uint32_t total, uint32_t c) { return total / NCOL + (c < total % NCOL ? 1 : 0); }
FORCE_INLINE uint32_t split_0(uint32_t total, uint32_t c) {
    return c * (total / NCOL) + (c < total % NCOL ? c : total % NCOL);
}
FORCE_INLINE uint32_t mm_pairs(const Op& o, uint32_t x) { return split_n(o.np, x); }
FORCE_INLINE uint32_t mm_pair0(const Op& o, uint32_t x) { return split_0(o.np, x); }
FORCE_INLINE uint32_t mm_nq(const Op& o) { return o.kt / o.piece; }
FORCE_INLINE uint32_t mm_page_tiles(const Op& o) { return 2 * o.piece; }
FORCE_INLINE uint32_t mm_wtile(const Op& o) { return o.wbf16 ? nat::T16 : nat::T8; }
FORCE_INLINE uint32_t mm_itile(const Op& o) { return o.in0_8 ? nat::T8 : nat::T16; }
FORCE_INLINE uint32_t mm_page_bytes(const Op& o) { return mm_page_tiles(o) * mm_wtile(o); }

// Exact max bank slots for column-staggered (x + j) % 8 packing
FORCE_INLINE uint32_t mm_bank_slots(uint32_t np, uint32_t nq) {
    uint32_t cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t cx = 0; cx < NCOL; ++cx) {
        const uint32_t pc = split_n(np, cx) * nq;
        const uint32_t full = pc >> 3, rem = pc & 7u;
        for (uint32_t b = 0; b < 8; ++b) {
            cnt[b] += full;
        }
        for (uint32_t r = 0; r < rem; ++r) {
            cnt[(cx + r) & 7u] += 1;
        }
    }
    uint32_t mx = 0;
    for (uint32_t b = 0; b < 8; ++b) {
        if (cnt[b] > mx) {
            mx = cnt[b];
        }
    }
    return mx;
}

FORCE_INLINE uint32_t mm_arena_off(const Op& o) {
    if (o.what == W_PATCH || o.what == W_SQKV || o.what == W_PROJ1) {
        return 0;
    }
    if (o.what == W_PROJ2) {
        return mm_bank_slots(S_PROJ_H / 2, S_SHUF_K / PIECE_96) * (2 * PIECE_96 * nat::T16);
    }
    const uint32_t wt = o.wbf16 ? nat::T16 : nat::T8;
    uint32_t off = mm_bank_slots(S_NQKV / 2, S_D / PIECE_24) * (2 * PIECE_24 * wt);
    if (o.what == W_SO) {
        return off;
    }
    off += mm_bank_slots(S_D / 2, S_D / PIECE_24) * (2 * PIECE_24 * wt);
    if (o.what == W_SFC1) {
        return off;
    }
    off += mm_bank_slots(S_I / 2, S_D / PIECE_24) * (2 * PIECE_24 * wt);
    return off;  // W_SFC2
}

FORCE_INLINE Op make_op(uint32_t op, uint32_t bat_cams) {
    Op o{};
    o.op = op;
    const uint32_t bat_mt = bat_cams * S_M;
    const uint32_t bat_shuf_mt = bat_cams * S_SHUF_M;
    if (op == 0) {
        o.kind = K_MM;
        o.what = W_PATCH;
        o.nb = 8;
        o.rpb = bat_cams;
        o.kt = S_D;
        o.np = S_D / 2;
        o.piece = PIECE_PAT;
        o.wbf16 = 1;
        o.epi = E_POS;
        return o;
    }
    if (op < OP_POSTLN) {
        const uint32_t rel = op - OP_S0;
        o.layer = rel / OPS_PER_LAYER;
        const uint32_t sub = rel % OPS_PER_LAYER;
        switch (sub) {
            case 0:
                o.kind = K_NORM;
                o.what = W_SLN1;
                o.items = bat_mt * NCG_S;
                o.ncg = NCG_S;
                o.out_8 = 0;
                break;
            case 1:
                o.kind = K_MM;
                o.what = W_SQKV;
                o.nb = 8;
                o.rpb = bat_cams;
                o.kt = S_D;
                o.np = S_NQKV / 2;
                o.piece = PIECE_24;
                o.wbf16 = 1;
                o.in0_8 = 0;
                o.epi = E_BIAS;
                break;
            case 2:
                o.kind = K_ATTN;
                o.what = W_SATTN;
                break;
            case 3:
                o.kind = K_MM;
                o.what = W_SO;
                o.nb = 8;
                o.rpb = bat_cams;
                o.kt = S_D;
                o.np = S_D / 2;
                o.piece = PIECE_24;
                o.wbf16 = 1;
                o.epi = E_RES_BIAS;
                break;
            case 4:
                o.kind = K_NORM;
                o.what = W_SLN2;
                o.items = bat_mt * NCG_S;
                o.ncg = NCG_S;
                o.out_8 = 0;
                break;
            case 5:
                o.kind = K_MM;
                o.what = W_SFC1;
                o.nb = 8;
                o.rpb = bat_cams;
                o.kt = S_D;
                o.np = S_I / 2;
                o.piece = PIECE_24;
                o.wbf16 = 1;
                o.in0_8 = 0;
                o.out_8 = 0;
                o.epi = E_BIAS_GELU_TANH;
                break;
            default:
                o.kind = K_MM;
                o.what = W_SFC2;
                o.nb = 8;
                o.rpb = bat_cams;
                o.kt = S_I;
                o.np = S_D / 2;
                o.piece = PIECE_96;
                o.wbf16 = 1;
                o.in0_8 = 0;
                o.epi = E_RES_BIAS;
                break;
        }
        return o;
    }
    if (op == OP_POSTLN) {
        o.kind = K_NORM;
        o.what = W_POSTLN;
        o.items = bat_mt * NCG_S;
        o.ncg = NCG_S;
        o.out_8 = 0;
        return o;
    }
    if (op == OP_PSHUF) {
        o.kind = K_SHUF;
        o.what = W_PSHUF;
        o.items = bat_shuf_mt * S_SHUF_K;
        return o;
    }
    if (op == OP_PROJ_LN) {
        o.kind = K_NORM;
        o.what = W_PROJ_LN;
        o.items = bat_shuf_mt * NCG_PROJ;
        o.ncg = NCG_PROJ;
        o.out_8 = 0;
        return o;
    }
    if (op == OP_PROJ1) {
        o.kind = K_MM;
        o.what = W_PROJ1;
        o.nb = bat_shuf_mt;
        o.rpb = 1;
        o.kt = S_SHUF_K;
        o.np = S_PROJ_H / 2;
        o.piece = PIECE_96;
        o.wbf16 = 1;
        o.epi = E_BIAS_GELU_EXACT;
        return o;
    }
    // OP_PROJ2
    o.kind = K_MM;
    o.what = W_PROJ2;
    o.nb = bat_shuf_mt;
    o.rpb = 1;
    o.kt = S_PROJ_H;
    o.np = V_D / 2;
    o.piece = PIECE_80;
    o.wbf16 = 1;
    o.epi = E_BIAS;
    return o;
}

FORCE_INLINE Lay layout_op(const Op& o, uint32_t arena_bytes) {
    Lay L{};
    uint32_t off = 0;
    auto alloc = [&](uint32_t bytes) -> uint32_t {
        const uint32_t a = off;
        off += (bytes + 63u) & ~63u;
        return a;
    };
    if (o.kind == K_MM) {
        const uint32_t rp = o.rpb;
        const uint32_t pb = mm_page_bytes(o);
        L.in0 = alloc(rp * o.kt * mm_itile(o));
        L.w_slots = 4;
        L.w = alloc(L.w_slots * pb);
        L.s16 = alloc((o.epi == E_POS ? 4 * rp : 4) * nat::T16);
        if (o.epi == E_RES_BIAS) {
            L.s32 = alloc(4 * rp * nat::T32);
        }
        if (o.out_8) {
            L.o8 = alloc(4 * rp * nat::T8);
        } else if (o.what == W_SQKV || o.what == W_SFC1 || o.what == W_PROJ1 || o.what == W_PROJ2) {
            L.o16 = alloc(4 * rp * nat::T16);
        } else {
            L.o32 = alloc(4 * rp * nat::T32);
        }
        // Staging on y == WF_Y uses entire arena from 0 (WF core does not compute!)
        L.stage = 0;
        L.end = (off > 8 * pb) ? off : 8 * pb;
    } else if (o.kind == K_NORM) {
        if (o.what == W_PROJ_LN) {
            L.q = alloc(8 * nat::T16);
        } else {
            L.x32 = alloc(8 * nat::T32);
        }
        if (o.what == W_POSTLN) {
            L.s16 = alloc(16 * nat::T16);
        }
        L.scr = alloc(2 * nat::T32);
        L.r = alloc(2 * o.ncg * nat::T32);
        L.o32 = alloc(2 * nat::T32);
        if (o.out_8) {
            L.o8 = alloc(8 * nat::T8);
        } else {
            L.o16 = alloc(8 * nat::T16);
        }
        L.end = off;
    } else if (o.kind == K_ATTN) {
        L.q = alloc(2 * S_HD * nat::T16);               // 2 slots x 2 tiles = 8 KB
        L.kv = alloc(2 * 2 * S_M * S_HD * nat::T16);    // 2 slots x 32 tiles = 128 KB
        L.ss = alloc(S_M * nat::T16);                   // 8 tiles = 16 KB
        L.m = alloc(1 * nat::T16);                      // 2 KB
        L.pl = alloc(1 * nat::T32);                     // 4 KB
        L.o16 = alloc(2 * S_HD * nat::T16);             // 2 slots x 2 tiles = 8 KB
        L.end = off;
    } else if (o.kind == K_SHUF) {
        L.stage = alloc(10 * nat::T16);  // 2 * (4 src + 1 dst)
        L.end = off;
    }
    (void)arena_bytes;
    return L;
}

}  // namespace nv
