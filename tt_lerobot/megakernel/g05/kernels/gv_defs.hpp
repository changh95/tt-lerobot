// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (G05_VISION) persistent megakernel: constants, op sequence, and L1 arena layouts.
// Runs batched over NUM_CAMS cameras in ONE persistent ttnn.generic_op:
//   - PatchEmbed (1536 -> 1024, bf16) + folded PosEmbed
//   - 24L Qwen3.5 Vision Blocks (LayerNorm, QKV + bias + 2D axial RoPE, 1-pass FlashAttn N=8,
//     O + bias + res, LayerNorm, FC1 + bias + GELU-tanh, FC2 + bias + res; bfp8 block weights)
//   - Merger LayerNorm + 2x2 Spatial Merge Repack ([M*256, 1024] -> [M*64, 4096])
//   - Merger MLP (4096 -> 4096 + exact erf GELU -> 2048, bf16) -> VIS_OUT [NUM_CAMS*64, 2048] fp32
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
constexpr uint32_t PIECE_32 = 16;     // 32 / 16 = 2 K-pieces
constexpr uint32_t PIECE_128 = 16;    // 128 / 16 = 8 K-pieces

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
constexpr uint32_t E_BIAS_GELU_TANH = 4;  // bias + gelu_pytorch_tanh
constexpr uint32_t E_BIAS_GELU_EXACT = 5; // bias + exact erf GELU (merger.fc1)
constexpr uint32_t E_BIAS = 6;            // bias only (merger.fc2 -> VIS_OUT fp32)

// ------------------------------------------------------------------ circular buffers (0..20)
constexpr uint32_t CB_IN0 = 0;     // bf16 in0
constexpr uint32_t CB_W8 = 1;      // bfp8 block weights
constexpr uint32_t CB_W16 = 2;     // bf16 patch/merger weights
constexpr uint32_t CB_S16 = 3;     // bf16 side (pos / bias / RoPE)
constexpr uint32_t CB_S32 = 4;     // fp32 side (residual, UnpackToDestFp32)
constexpr uint32_t CB_O16 = 5;     // bf16 out
constexpr uint32_t CB_O32 = 6;     // fp32 out
constexpr uint32_t CB_X32 = 7;     // fp32 norm input (FPU)
constexpr uint32_t CB_SCR = 8;     // fp32 norm scratch (FPU)
constexpr uint32_t CB_R = 9;       // fp32 norm stats exchange (FPU)
constexpr uint32_t CB_Q = 10;      // bf16 attn Q
constexpr uint32_t CB_KV = 11;     // bf16 attn K|V
constexpr uint32_t CB_SS = 12;     // bf16 attn scores / P
constexpr uint32_t CB_M = 13;      // bf16 row max
constexpr uint32_t CB_PL = 14;     // fp32 row sum (UnpackToDestFp32)
// Static CBs:
constexpr uint32_t CB_CONST = 15;  // bf16 resident constants (CST_BASIC_N = 3)
constexpr uint32_t CB_SYNC = 16;
constexpr uint32_t CB_OPD = 17;
constexpr uint32_t CB_ARENA = 18;
constexpr uint32_t N_CBS = 19;

constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_WHAT = 1;
constexpr uint32_t OD_RPB = 2;
constexpr uint32_t OD_KT = 3;
constexpr uint32_t OD_PIECE = 4;
constexpr uint32_t OD_NP = 5;
constexpr uint32_t OD_P0 = 6;
constexpr uint32_t OD_EPI = 7;
constexpr uint32_t OD_WBF16 = 8;
constexpr uint32_t OD_WSLOTS = 9;
constexpr uint32_t OD_A = 10;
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
constexpr uint32_t OA_SS = 11;
constexpr uint32_t OA_M = 12;
constexpr uint32_t OA_PL = 13;
constexpr uint32_t OA_N = 14;
constexpr uint32_t OD_N = OD_A + OA_N;  // 24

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
constexpr uint32_t C_XN_S = 2;     // bf16 [NUM_CAMS*256, 1024]
constexpr uint32_t C_Q_S = 3;      // bf16 [NUM_CAMS*16*256, 64]
constexpr uint32_t C_K_S = 4;      // bf16 [NUM_CAMS*16*256, 64]
constexpr uint32_t C_V_S = 5;      // bf16 [NUM_CAMS*16*256, 64]
constexpr uint32_t C_CTX_S = 6;    // bf16 [NUM_CAMS*256, 1024]
constexpr uint32_t C_H_S = 7;      // bf16 [NUM_CAMS*256, 4096]
constexpr uint32_t C_SHUF_S = 8;   // bf16 [NUM_CAMS*64, 4096]
constexpr uint32_t C_MH_S = 9;     // bf16 [NUM_CAMS*64, 4096]
constexpr uint32_t C_VIS_OUT = 10; // fp32 [NUM_CAMS*64, 2048]
constexpr uint32_t C_POS = 11;     // bf16 [256, 1024]
constexpr uint32_t C_COS = 12;     // bf16 [256, 64]
constexpr uint32_t C_SIN = 13;     // bf16 [256, 64]
constexpr uint32_t C_VVEC = 14;    // bf16 [24 * 288 * 32, 32]
constexpr uint32_t C_BMFC1 = 15;   // bf16 [128 * 32, 32]
constexpr uint32_t C_BMFC2 = 16;   // bf16 [64 * 32, 32]
constexpr uint32_t C_CONST = 17;   // bf16 [32, 96]
constexpr uint32_t C_WPATCH = 18;  // bf16 8-bank arena
constexpr uint32_t C_WMFC1 = 19;   // bf16 8-bank arena
constexpr uint32_t C_WMFC2 = 20;   // bf16 8-bank arena
constexpr uint32_t C_WB0 = 21;     // 21..44: 24 vision block bfp8 8-bank arenas
constexpr uint32_t C_NOCX0 = 45;   // 45..45+NCOL-1
constexpr uint32_t C_N = 45 + NCOL;

constexpr uint32_t W_BUDGET = 262144;

struct Op {
    uint32_t op, kind, what, layer;
    uint32_t mt, nb, rpb, kt, np, piece, wbf16, epi;
    uint32_t items;
};

struct Lay {
    uint32_t in0, in0_bytes, w, w_slots, s16, s32, o16, o32;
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
FORCE_INLINE uint32_t mm_page_tiles(const Op& o) { return 2 * o.piece; }
FORCE_INLINE uint32_t mm_page_bytes(const Op& o) { return mm_page_tiles(o) * mm_wtile(o); }
FORCE_INLINE uint32_t op_bank_bytes(const Op& o) {
    return g05::ceil_div(o.np * mm_nq(o), g05::N_BANKS) * mm_page_bytes(o);
}

#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t NUM_CAMS = get_compile_time_arg_val(CT_NUM_CAMS);
constexpr uint32_t M_PATCH = NUM_CAMS * V_CAM_MT;   // 8*NUM_CAMS
constexpr uint32_t M_MERGE = NUM_CAMS * 2;          // 2*NUM_CAMS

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
    auto mm = [&](uint32_t mt, uint32_t nb, uint32_t kt, uint32_t np, uint32_t piece, uint32_t wbf16, uint32_t epi) {
        o.kind = K_MM;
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
        case W_PATCH: mm(M_PATCH, 8, V_PATCH_KT, V_D / 2, PIECE_PATCH, 1, E_POS); break;
        case W_VQKV: mm(M_PATCH, 8, V_D, V_NQKV / 2, PIECE_32, 0, E_BIAS_ROPE); break;
        case W_VO: mm(M_PATCH, 8, V_D, V_D / 2, PIECE_32, 0, E_RES_BIAS); break;
        case W_VFC1: mm(M_PATCH, 8, V_D, V_I / 2, PIECE_32, 0, E_BIAS_GELU_TANH); break;
        case W_VFC2: mm(M_PATCH, 8, V_I, V_D / 2, PIECE_128, 0, E_RES_BIAS); break;
        case W_MFC1: mm(M_MERGE, M_MERGE, V_SHUF_K, V_I / 2, PIECE_128, 1, E_BIAS_GELU_EXACT); break;
        case W_MFC2: mm(M_MERGE, M_MERGE, V_I, V_OUT_D / 2, PIECE_128, 1, E_BIAS); break;
        case W_VLN1:
        case W_VLN2:
        case W_MLN:
            o.kind = K_NORM;
            o.items = M_PATCH * NCG_V;
            break;
        case W_VATTN:
            o.kind = K_ATTN;
            o.items = NUM_CAMS * V_HEADS * 2;  // 2 cores per (cam, head), each does 4 query row tiles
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
        y.in0_bytes = rp * o.kt * g05::T16;
        y.in0 = take(y.in0_bytes);
        y.w_slots = W_BUDGET / mm_page_bytes(o);
        if (y.w_slots > 6) {
            y.w_slots = 6;
        }
        if (y.w_slots < 2) {
            y.w_slots = 2;
        }
        y.w = take(y.w_slots * mm_page_bytes(o));
        const uint32_t s16_n = (o.epi == E_BIAS_ROPE) ? (2 * (2 + 4 * rp)) : 16;
        y.s16 = take(s16_n * g05::T16);
        if (o.epi == E_RES_BIAS) {
            y.s32 = take(4 * rp * g05::T32);
        }
        if (o.what == W_VQKV || o.what == W_VFC1 || o.what == W_MFC1) {
            y.o16 = take(4 * rp * g05::T16);
        } else {
            y.o32 = take(4 * rp * g05::T32);
        }
        y.stage = 0;
        y.stage_bytes = mm_page_bytes(o);
        if (2 * y.stage_bytes > a) {
            a = 2 * y.stage_bytes;
        }
    } else if (o.kind == K_NORM) {
        y.x32 = take(8 * g05::T32);
        y.o16 = take(8 * g05::T16);
        y.scr = take(2 * g05::T32);
        y.r = take(2 * NCG_V * g05::T32);
        y.o32 = take(2 * g05::T32);
    } else if (o.kind == K_ATTN) {
        y.q = take(4 * V_HD * g05::T16);
        y.kv = take(2 * V_CAM_MT * V_HD * g05::T16);
        y.ss = take(V_CAM_MT * g05::T16);
        y.m = take(g05::T16);
        y.pl = take(g05::T32);
        y.o16 = take(2 * V_HD * g05::T16);
    } else if (o.kind == K_SHUF) {
        y.stage = take(5 * g05::T16);
    }
    y.end = a;
    return y;
}
#endif

}  // namespace gv
