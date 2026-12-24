// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (G05_VISION) persistent megakernel: constants, op sequence, and L1 arena layouts.
// Optimizations:
//   - PatchMerger FC1 + FC2 in bfp8 (50.3 -> 26.7 MB!) + fast degree-4 Horner GELU
//   - Vision block activations (XN8, Q/K/V, CTX, H, MH) in bfp8 (2x less DRAM/NoC traffic!)
//   - Depth-4 trid weight feeder + ROW_MOP=true + LoFi on bfp8 matmuls
//   - 2-way KV exchange in W_VATTN + [d, t] K layout single ROW_MOP ct=8 Q@K^T
//   - Batched 4-tile norm_write + double-buffered trid W_MSHUF!
#pragma once
#include <cstdint>
#include "g05_common.hpp"

#ifndef G05_NCOL
#define G05_NCOL 11
#endif

namespace gv {

constexpr uint32_t NCOL = G05_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "G05_VISION runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 8;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ Qwen3.5 Vision constants (tiles)
constexpr uint32_t V_PATCH_KT = 48;  // 1536 / 32
constexpr uint32_t V_CAM_MT = 8;     // 256 / 32 patches per camera
constexpr uint32_t V_D = 32;         // 1024 / 32
constexpr uint32_t V_HEADS = 16;
constexpr uint32_t V_HD = 2;         // 64 / 32
constexpr uint32_t V_NQKV = 96;      // 3072 / 32 (48 pairs: Q 0..15, K 16..31, V 32..47)
constexpr uint32_t V_I = 128;        // 4096 / 32
constexpr uint32_t V_L = 24;         // 24 blocks
constexpr uint32_t NCG_V = 4;        // LayerNorm col groups: 4 * 8 = 32 tiles
constexpr uint32_t V_SHUF_K = 128;   // 4096 / 32
constexpr uint32_t V_OUT_D = 64;     // 2048 / 32

constexpr uint32_t PIECE_PATCH = 16;  // 48 / 16 = 3 K-pieces
constexpr uint32_t PIECE_32 = 16;     // 32 / 16 = 2 K-pieces (overlaps DRAM read & FPU!)
constexpr uint32_t PIECE_128 = 16;    // 128 / 16 = 8 K-pieces (optimal trid pipeline overlap!)

// Per-layer bias offsets in VVEC (bf16 row-broadcast tiles): layer * VV_N + ...
constexpr uint32_t VV_BQKV = 0;       // 96 tiles
constexpr uint32_t VV_BO = 96;        // 32 tiles
constexpr uint32_t VV_BFC1 = 128;     // 128 tiles
constexpr uint32_t VV_BFC2 = 256;     // 32 tiles
constexpr uint32_t VV_N = 288;

// ------------------------------------------------------------------ op sequence
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_MM = 1;
constexpr uint32_t K_NORM = 2;
constexpr uint32_t K_ATTN = 3;
constexpr uint32_t K_SHUF = 4;

constexpr uint32_t W_PATCH = 1;
constexpr uint32_t W_VLN1 = 2;
constexpr uint32_t W_VQKV = 3;
constexpr uint32_t W_VATTN = 4;
constexpr uint32_t W_VO = 5;
constexpr uint32_t W_VLN2 = 6;
constexpr uint32_t W_VFC1 = 7;
constexpr uint32_t W_VFC2 = 8;
constexpr uint32_t W_MLN = 9;
constexpr uint32_t W_MSHUF = 10;
constexpr uint32_t W_MFC1 = 11;
constexpr uint32_t W_MFC2 = 12;

constexpr uint32_t OPS_PER_LAYER = 7;
constexpr uint32_t OP_L0 = 1;
constexpr uint32_t OP_MLN = OP_L0 + V_L * OPS_PER_LAYER;  // 169
constexpr uint32_t OP_MSHUF = OP_MLN + 1;                 // 170
constexpr uint32_t OP_MFC1 = OP_MSHUF + 1;                // 171
constexpr uint32_t OP_MFC2 = OP_MFC1 + 1;                 // 172
constexpr uint32_t N_OPS = OP_MFC2 + 1;                   // 173

constexpr uint32_t E_POS = 1;
constexpr uint32_t E_BIAS_ROPE = 2;       // bias + split-half axial RoPE on pairs 0..31 (Q, K)
constexpr uint32_t E_RES_BIAS = 3;        // fp32 residual + bias
constexpr uint32_t E_BIAS_GELU_TANH = 4;  // bias + fast deg-4 Horner GELU
constexpr uint32_t E_BIAS_GELU_EXACT = 5; // bias + fast deg-4 Horner GELU (merger.fc1)
constexpr uint32_t E_BIAS = 6;            // bias only (merger.fc2 -> VIS_OUT fp32)

// ------------------------------------------------------------------ circular buffers (0..22)
constexpr uint32_t CB_IN0 = 0;     // bf16 in0 (W_PATCH, W_MFC1)
constexpr uint32_t CB_W8 = 1;      // bfp8 weights
constexpr uint32_t CB_W16 = 2;     // bf16 W_PATCH weights
constexpr uint32_t CB_S16 = 3;     // bf16 side (pos / bias / RoPE)
constexpr uint32_t CB_S32 = 4;     // fp32 side (residual, UnpackToDestFp32)
constexpr uint32_t CB_O16 = 5;     // bf16 out (W_MLN)
constexpr uint32_t CB_O32 = 6;     // fp32 out
constexpr uint32_t CB_X32 = 7;     // fp32 norm input (FPU)
constexpr uint32_t CB_SCR = 8;     // fp32 norm scratch (FPU)
constexpr uint32_t CB_R = 9;       // fp32 norm stats exchange (FPU)
constexpr uint32_t CB_ROPE = 10;   // bf16 static boot-resident RoPE [4 * NUM_CAMS tiles]!
constexpr uint32_t CB_X16 = 11;    // bf16 residual & norm input (C_X_S in bf16 -> 2x less DRAM!)
constexpr uint32_t CB_SS = 12;     // bf16 attn scores / P
constexpr uint32_t CB_M = 13;      // bf16 row max
constexpr uint32_t CB_PL = 14;     // fp32 row sum (UnpackToDestFp32)
// Static CBs:
constexpr uint32_t CB_CONST = 15;  // bf16 resident constants (CST_BASIC_N = 3)
constexpr uint32_t CB_SYNC = 16;
constexpr uint32_t CB_OPD = 17;
constexpr uint32_t CB_ARENA = 18;
// bfp8 activation CBs:
constexpr uint32_t CB_IN08 = 19;   // bfp8 in0 (W_VQKV, W_VO, W_VFC1, W_VFC2, W_MFC2)
constexpr uint32_t CB_O8 = 20;     // bfp8 out (W_VLN1/2, W_VQKV, W_VATTN, W_VFC1, W_MFC1)
constexpr uint32_t CB_Q8 = 21;     // bfp8 attn Q
constexpr uint32_t CB_KV8 = 22;    // bfp8 attn K|V
constexpr uint32_t CB_BIAS = 23;   // bf16 static boot-resident compact 24L biases (23 tiles = 47 KB/core)!
constexpr uint32_t V_BIAS_TILES = 23;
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
constexpr uint32_t OD_WBF16 = 9;
constexpr uint32_t OD_WSLOTS = 10;
constexpr uint32_t OD_IN08 = 11;
constexpr uint32_t OD_OUT8 = 12;
constexpr uint32_t OD_A = 13;
constexpr uint32_t OA_IN0 = 0;
constexpr uint32_t OA_W = 1;
constexpr uint32_t OA_S16 = 2;
constexpr uint32_t OA_S32 = 3;
constexpr uint32_t OA_O16 = 4;
constexpr uint32_t OA_O32 = 5;
constexpr uint32_t OA_O8 = 6;
constexpr uint32_t OA_X32 = 7;
constexpr uint32_t OA_SCR = 8;
constexpr uint32_t OA_R = 9;
constexpr uint32_t OA_Q = 10;
constexpr uint32_t OA_KV = 11;
constexpr uint32_t OA_SS = 12;
constexpr uint32_t OA_M = 13;
constexpr uint32_t OA_PL = 14;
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
constexpr uint32_t S_KVX = 9;
constexpr uint32_t S_WF_PROD = 11;
constexpr uint32_t S_WF_CONS = 12;
constexpr uint32_t S_W_RDY0 = 16;  // 16..23 (up to 8 bands)
constexpr uint32_t S_IV0 = 24;     // 24..31 (up to 8 K pieces)
constexpr uint32_t S_SHARE = 48;   // 48..63
constexpr uint32_t S_WORDS = 64;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_NUM_CAMS = 0;
constexpr uint32_t CT_EPS_V = 1;
constexpr uint32_t CT_ARENA = 2;
constexpr uint32_t CT_ACC = 3;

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
constexpr uint32_t C_PATCHES = 0;  // bf16 [NUM_CAMS*256, 1536]
constexpr uint32_t C_X_S = 1;      // fp32 [NUM_CAMS*256, 1024]
constexpr uint32_t C_XN_S = 2;     // bf16 [NUM_CAMS*256, 1024] (W_MLN -> W_MSHUF)
constexpr uint32_t C_XN8_S = 3;    // bfp8 [NUM_CAMS*256, 1024] (W_VLN1/2 -> W_VQKV/VFC1)
constexpr uint32_t C_Q_S = 4;      // bfp8 [NUM_CAMS*16*256, 64]
constexpr uint32_t C_K_S = 5;      // bfp8 [NUM_CAMS*16*256, 64]
constexpr uint32_t C_V_S = 6;      // bfp8 [NUM_CAMS*16*256, 64]
constexpr uint32_t C_CTX_S = 7;    // bfp8 [NUM_CAMS*256, 1024]
constexpr uint32_t C_H_S = 8;      // bfp8 [NUM_CAMS*256, 4096]
constexpr uint32_t C_SHUF_S = 9;   // bf16 [NUM_CAMS*64, 4096]
constexpr uint32_t C_MH_S = 10;    // bfp8 [NUM_CAMS*64, 4096]
constexpr uint32_t C_VIS_OUT = 11; // fp32 [NUM_CAMS*64, 2048]
constexpr uint32_t C_POS = 12;     // bf16 [256, 1024]
constexpr uint32_t C_COS = 13;     // bf16 [256, 64]
constexpr uint32_t C_SIN = 14;     // bf16 [256, 64]
constexpr uint32_t C_VVEC = 15;    // bf16 [24 * 288 * 32, 32]
constexpr uint32_t C_BMFC1 = 16;   // bf16 [128 * 32, 32]
constexpr uint32_t C_BMFC2 = 17;   // bf16 [64 * 32, 32]
constexpr uint32_t C_CONST = 18;   // bf16 [32, 96]
constexpr uint32_t C_WPATCH = 19;  // bf16 8-bank arena
constexpr uint32_t C_WMFC1 = 20;   // bfp8 8-bank arena
constexpr uint32_t C_WMFC2 = 21;   // bfp8 8-bank arena
constexpr uint32_t C_WB0 = 22;     // 22..45: 24 vision block bfp8 8-bank arenas
constexpr uint32_t C_NOCX0 = 46;   // 46..46+NCOL-1
constexpr uint32_t C_N = 46 + NCOL;

constexpr uint32_t W_BUDGET = 280000;

struct Op {
    uint32_t op, kind, what, layer;
    uint32_t mt, nb, rpb, kt, np, piece, wbf16, in0_8, out_8, epi;
    uint32_t items;
};

struct Lay {
    uint32_t in0, in0_bytes, w, w_slots, s16, s32, o16, o32, o8;
    uint32_t x32, scr, r, q, kv, ss, m, pl;
    uint32_t stage, stage_bytes, end;
};

FORCE_INLINE uint32_t split_n(uint32_t total, uint32_t c) { return total / NCOL + (c < total % NCOL ? 1 : 0); }
FORCE_INLINE uint32_t split_0(uint32_t total, uint32_t c) {
    return c * (total / NCOL) + (c < total % NCOL ? c : total % NCOL);
}
FORCE_INLINE uint32_t mm_pairs(const Op& o, uint32_t x) { return split_n(o.np, x); }
FORCE_INLINE uint32_t mm_pair0(const Op& o, uint32_t x) { return split_0(o.np, x); }
FORCE_INLINE uint32_t mm_nq(const Op& o) { return o.kt / o.piece; }
FORCE_INLINE uint32_t mm_wtile(const Op& o) { return o.wbf16 ? g05::T16 : g05::T8; }
FORCE_INLINE uint32_t mm_itile(const Op& o) { return o.in0_8 ? g05::T8 : g05::T16; }
FORCE_INLINE uint32_t mm_page_tiles(const Op& o) { return 2 * o.piece; }
FORCE_INLINE uint32_t mm_page_bytes(const Op& o) { return mm_page_tiles(o) * mm_wtile(o); }
FORCE_INLINE uint32_t op_bank_bytes(const Op& o) {
    const uint32_t nq = mm_nq(o);
    uint32_t cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t x = 0; x < NCOL; ++x) {
        const uint32_t pc = mm_pairs(o, x) * nq;
        const uint32_t full = pc >> 3, rem = pc & 7u;
        for (uint32_t b = 0; b < 8; ++b) {
            cnt[b] += full;
        }
        for (uint32_t r = 0; r < rem; ++r) {
            cnt[(x + r) & 7u] += 1;
        }
    }
    uint32_t mx = 0;
    for (uint32_t b = 0; b < 8; ++b) {
        if (cnt[b] > mx) {
            mx = cnt[b];
        }
    }
    return mx * mm_page_bytes(o);
}

#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t NUM_CAMS = get_compile_time_arg_val(CT_NUM_CAMS);
constexpr uint32_t M_PATCH = NUM_CAMS * V_CAM_MT;   // 8*NUM_CAMS
constexpr uint32_t M_MERGE = NUM_CAMS * 2;          // 2*NUM_CAMS
constexpr uint32_t V_ATT_G = (NUM_CAMS <= 2) ? 3u : 2u;  // 3 cores/(cam,head) = 96 cores for c2!

FORCE_INLINE void v_attn_slice(uint32_t part, uint32_t& r0, uint32_t& nr) {
    if constexpr (V_ATT_G == 3) {
        r0 = (part == 0) ? 0u : (part == 1) ? 3u : 6u;
        nr = (part == 2) ? 2u : 3u;
    } else {
        r0 = part * 4u;
        nr = 4u;
    }
}

G05_OS Op describe(uint32_t op) {
    Op o{};
    o.op = op;
    uint32_t what = 0, layer = 0;
    if (op == 0) {
        what = W_PATCH;
    } else if (op < OP_MLN) {
        layer = (op - OP_L0) / OPS_PER_LAYER;
        what = W_VLN1 + (op - OP_L0) % OPS_PER_LAYER;
    } else if (op == OP_MLN) {
        what = W_MLN;
    } else if (op == OP_MSHUF) {
        what = W_MSHUF;
    } else if (op == OP_MFC1) {
        what = W_MFC1;
    } else if (op == OP_MFC2) {
        what = W_MFC2;
    }
    o.what = what;
    o.layer = layer;
    auto mm = [&](uint32_t mt, uint32_t nb, uint32_t kt, uint32_t np, uint32_t piece, uint32_t wbf16, uint32_t in0_8,
                  uint32_t out_8, uint32_t epi) {
        o.kind = K_MM;
        o.mt = mt;
        o.nb = nb;
        o.rpb = mt / nb;
        o.kt = kt;
        o.np = np;
        o.piece = piece;
        o.wbf16 = wbf16;
        o.in0_8 = in0_8;
        o.out_8 = out_8;
        o.epi = epi;
    };
    switch (what) {
        case W_PATCH: mm(M_PATCH, 8, V_PATCH_KT, V_D / 2, PIECE_PATCH, 1, 0, 0, E_POS); break;
        case W_VQKV: mm(M_PATCH, 8, V_D, V_NQKV / 2, PIECE_32, 0, 1, 1, E_BIAS_ROPE); break;
        case W_VO: mm(M_PATCH, 8, V_D, V_D / 2, PIECE_32, 0, 1, 0, E_RES_BIAS); break;
        case W_VFC1: mm(M_PATCH, 8, V_D, V_I / 2, PIECE_32, 0, 1, 1, E_BIAS_GELU_TANH); break;
        case W_VFC2: mm(M_PATCH, 8, V_I, V_D / 2, PIECE_128, 0, 1, 0, E_RES_BIAS); break;
        case W_MFC1: mm(M_MERGE, M_MERGE, V_SHUF_K, V_I / 2, PIECE_128, 0, 0, 1, E_BIAS_GELU_EXACT); break;
        case W_MFC2: mm(M_MERGE, M_MERGE, V_I, V_OUT_D / 2, PIECE_128, 0, 1, 0, E_BIAS); break;
        case W_VLN1:
        case W_VLN2:
            o.kind = K_NORM;
            o.out_8 = 1;
            o.items = M_PATCH * NCG_V;
            break;
        case W_MLN:
            o.kind = K_NORM;
            o.out_8 = 0;  // bf16 for exact uint32 row-copy in W_MSHUF!
            o.items = M_PATCH * NCG_V;
            break;
        case W_VATTN:
            o.kind = K_ATTN;
            o.items = NUM_CAMS * V_HEADS * V_ATT_G;  // 96 cores for c2 (3 cores/head: 3, 3, 2 rows!)
            break;
        case W_MSHUF:
            o.kind = K_SHUF;
            o.items = M_MERGE * V_SHUF_K;
            break;
        default: o.kind = K_NOP; break;
    }
    return o;
}

G05_OS uint32_t mm_arena_off(const Op& o) {
    if (o.what == W_PATCH || o.what == W_MFC1 || o.what == W_MFC2 || o.what == W_VQKV) {
        return 0;
    }
    uint32_t off = 0;
    const uint32_t base = OP_L0 + o.layer * OPS_PER_LAYER;
    const uint32_t subs[4] = {1, 3, 5, 6};  // VQKV, VO, VFC1, VFC2
    const uint32_t whats[4] = {W_VQKV, W_VO, W_VFC1, W_VFC2};
    for (uint32_t i = 0; i < 4; ++i) {
        if (whats[i] == o.what) {
            return off;
        }
        off += op_bank_bytes(describe(base + subs[i]));
    }
    return off;
}

G05_OS Lay layout(const Op& o) {
    Lay y{};
    uint32_t a = 0;
    auto take = [&](uint32_t bytes) {
        const uint32_t r = a;
        a += (bytes + 63u) & ~63u;
        return r;
    };
    if (o.kind == K_MM) {
        const uint32_t rp = o.rpb;
        y.in0_bytes = rp * o.kt * mm_itile(o);
        y.in0 = take(y.in0_bytes);
        y.w_slots = W_BUDGET / mm_page_bytes(o);
        if (y.w_slots > 6) {
            y.w_slots = 6;
        }
        if (y.w_slots < 2) {
            y.w_slots = 2;
        }
        y.w = take(y.w_slots * mm_page_bytes(o));
        const uint32_t s16_n = 16;  // holds all np*2 bias tiles (<=12) or E_POS (<=16)!
        y.s16 = take(s16_n * g05::T16);
        if (o.epi == E_RES_BIAS) {
            y.s32 = take(4 * rp * g05::T16);  // bf16 residual in CB_X16!
        }
        if (o.out_8) {
            y.o8 = take(4 * rp * g05::T8);
        } else if (o.what == W_MFC2) {
            y.o32 = take(4 * rp * g05::T32);
        } else {
            y.o16 = take(4 * rp * g05::T16);  // bf16 C_X_S output!
        }
        y.stage = 0;
        y.stage_bytes = mm_page_bytes(o);
        if (8 * y.stage_bytes > a) {
            a = 8 * y.stage_bytes;
        }
    } else if (o.kind == K_NORM) {
        y.x32 = take(8 * g05::T16);           // bf16 C_X_S input in CB_X16!
        if (o.out_8) {
            y.o8 = take(8 * g05::T8);
        } else {
            y.o16 = take(8 * g05::T16);
        }
        y.scr = take(2 * g05::T32);
        y.r = take(2 * NCG_V * g05::T32);
        y.o32 = take(2 * g05::T32);
    } else if (o.kind == K_ATTN) {
        y.q = take(4 * V_HD * g05::T8);
        y.kv = take(2 * V_CAM_MT * V_HD * g05::T8);
        y.ss = take(V_CAM_MT * g05::T16);
        y.m = take(g05::T16);
        y.pl = take(g05::T32);
        y.o8 = take(2 * V_HD * g05::T8);
    } else if (o.kind == K_SHUF) {
        y.stage = take(10 * g05::T16);  // double-buffered 2 x (4 src + 1 dst)
    }
    y.end = a;
    return y;
}
#endif

}  // namespace gv
