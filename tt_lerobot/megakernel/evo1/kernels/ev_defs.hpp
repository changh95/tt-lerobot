// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (EVO_VISION) persistent megakernel: constants, op sequence, and L1 arena layouts.
// Runs 24L InternViT-300M (1025 tokens = 1024 patches + CLS at row 1024, hidden=1024, 16 heads,
// MLP=4096, LayerScale lambda_1/lambda_2 folded) + 2x2 Pixel-Shuffle + InternVLMultiModalProjector
// (LayerNorm(4096) -> 896 -> GELU -> 896) over NUM_CAMERAS cameras in ONE persistent ttnn.generic_op.
#pragma once
#include <cstdint>
#include "evo_common.hpp"

#ifndef EVO_NCOL
#define EVO_NCOL 11
#endif

namespace ev {

constexpr uint32_t NCOL = EVO_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "EVO_VISION runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 9;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ InternViT-300M + Projector constants (tiles)
constexpr uint32_t V_NB = 9;       // y = 0..8 compute bands (9 * 4 = 36 >= 33)
constexpr uint32_t V_RPB = 4;
constexpr uint32_t V_M = 33;       // valid row tiles (rows 0..1023 patches, row 1024 CLS, 1025..1055 masked)
constexpr uint32_t V_MT = 36;
constexpr uint32_t V_PK = 20;      // patch K padded 588 -> 640 (5 * 4)
constexpr uint32_t V_D = 32;       // hidden 1024
constexpr uint32_t V_NQKV = 96;    // 3 * 32
constexpr uint32_t V_I = 128;      // MLP 4096
constexpr uint32_t V_IH = 64;      // half MLP (2048) for split FC2
constexpr uint32_t V_HEADS = 16;
constexpr uint32_t V_HD = 2;       // head_dim 64
constexpr uint32_t V_L = 24;
constexpr uint32_t NCG_V = 2;      // Vision LN: 2 groups of 16 tiles (33 * 2 = 66 cores)
constexpr uint32_t V_ATT_G = 6;    // Vision Attn: 16 heads * 6 groups = 96 cores
constexpr uint32_t V_SHUF_M = 8;   // 256 tokens after 2x2 shuffle
constexpr uint32_t V_SHUF_K = 128; // 4096 channels
constexpr uint32_t NCG_P = 8;      // Projector LN: 8 groups of 16 tiles (8 * 8 = 64 cores)
constexpr uint32_t P_D = 28;       // Qwen2 hidden 896

// K pieces (all <= NCOL = 11):
constexpr uint32_t PIECE_PAT = 4;   // 20 / 4 = 5
constexpr uint32_t PIECE_32 = 16;   // 32 / 16 = 2 (34.8 KB pages -> 4x fewer weight multicasts!)
constexpr uint32_t PIECE_64 = 16;   // 64 / 16 = 4 (34.8 KB pages -> 2x fewer weight multicasts!)
constexpr uint32_t PIECE_128 = 16;  // 128 / 16 = 8
constexpr uint32_t PIECE_28 = 7;    // 28 / 7 = 4

// Per-layer bias offsets in VVEC (bf16 row-broadcast tiles): layer * VV_N + ...
constexpr uint32_t VV_BQKV = 0;     // 96
constexpr uint32_t VV_BO = 96;      // 32
constexpr uint32_t VV_BFC1 = 128;   // 128
constexpr uint32_t VV_BFC2 = 256;   // 32
constexpr uint32_t VV_N = 288;

// ------------------------------------------------------------------ op sequence (per camera)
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
constexpr uint32_t W_VFC2A = 8;
constexpr uint32_t W_VFC2B = 9;
constexpr uint32_t W_PSHUF = 10;
constexpr uint32_t W_PROJ_LN = 11;
constexpr uint32_t W_PROJ1 = 12;
constexpr uint32_t W_PROJ2 = 13;

constexpr uint32_t OPS_PER_LAYER = 8;
constexpr uint32_t OP_V0 = 1;
constexpr uint32_t OP_PSHUF = OP_V0 + V_L * OPS_PER_LAYER;  // 193
constexpr uint32_t OP_PROJL = OP_PSHUF + 1;                 // 194
constexpr uint32_t OP_PROJ1 = OP_PROJL + 1;                 // 195
constexpr uint32_t OP_PROJ2 = OP_PROJ1 + 1;                 // 196
constexpr uint32_t N_OPS_CAM = OP_PROJ2 + 1;                // 197

// Epilogues
constexpr uint32_t E_POS = 1;
constexpr uint32_t E_BIAS = 2;
constexpr uint32_t E_BIAS_GELU = 3;
constexpr uint32_t E_RES_BIAS = 4;
constexpr uint32_t E_RES = 5;

// ------------------------------------------------------------------ circular buffers (0..21)
constexpr uint32_t CB_IN0 = 0;     // bf16 in0
constexpr uint32_t CB_W8 = 1;      // bfp8 weights (24L InternViT)
constexpr uint32_t CB_W16 = 2;     // bf16 weights (PatchEmbed + Projector)
constexpr uint32_t CB_S16 = 3;     // bf16 side (pos / bias)
constexpr uint32_t CB_S32 = 4;     // fp32 side (residual, UnpackToDestFp32)
constexpr uint32_t CB_O16 = 5;     // bf16 out
constexpr uint32_t CB_O32 = 6;     // fp32 out
constexpr uint32_t CB_X32 = 7;     // fp32 norm input
constexpr uint32_t CB_SCR = 8;     // fp32 norm scratch
constexpr uint32_t CB_R = 9;       // fp32 norm stats exchange
constexpr uint32_t CB_Q = 10;      // bf16 attn Q
constexpr uint32_t CB_KV = 11;     // bf16 attn K|V
constexpr uint32_t CB_SS = 12;     // bf16 attn scores / P
constexpr uint32_t CB_M = 13;      // bf16 row max
constexpr uint32_t CB_OP = 14;     // bf16 chunk O parts
constexpr uint32_t CB_PM = 15;     // bf16 chunk m parts
constexpr uint32_t CB_PL = 16;     // fp32 chunk l parts (UnpackToDestFp32)
constexpr uint32_t CB_D = 17;      // fp32 merge weights
// Static CBs:
constexpr uint32_t CB_CONST = 18;  // bf16 resident constants (CST_N = 4 tiles)
constexpr uint32_t CB_SYNC = 19;   // raw sync words
constexpr uint32_t CB_OPD = 20;    // raw op descriptors NCRISC -> TRISC
constexpr uint32_t CB_ARENA = 21;  // raw contiguous L1 arena
constexpr uint32_t N_CBS = 22;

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
constexpr uint32_t OD_ARG0 = 10;   // K_NORM: ncg (2 or 8); K_ATTN: nr (6 or 3)
constexpr uint32_t OD_A = 11;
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
constexpr uint32_t OA_OP = 13;
constexpr uint32_t OA_PM = 14;
constexpr uint32_t OA_PL = 15;
constexpr uint32_t OA_D = 16;
constexpr uint32_t OA_N = 17;
constexpr uint32_t OD_N = OD_A + OA_N;  // 28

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
constexpr uint32_t S_W_RDY0 = 16;  // 16..24 (9 compute bands!)
constexpr uint32_t S_IV0 = 26;     // 26..37 (up to 12 K pieces)
constexpr uint32_t S_SHARE = 44;   // 44..63
constexpr uint32_t S_WORDS = 64;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_NUM_CAMS = 0;
constexpr uint32_t CT_EPS_V = 1;     // 1e-6
constexpr uint32_t CT_EPS_P = 2;     // 1e-5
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
constexpr uint32_t R_NOCY0 = 14;   // 14..23
constexpr uint32_t R_N = 24;

// ------------------------------------------------------------------ common runtime args
constexpr uint32_t C_IM2COL = 0;   // bf16 [NUM_CAMS * 33 * 32, 640]
constexpr uint32_t C_X_S = 1;      // fp32 [33 * 32, 1024]
constexpr uint32_t C_XN_S = 2;     // bf16 [33 * 32, 1024]
constexpr uint32_t C_QKV_S = 3;    // bf16 [33 * 32, 3072]
constexpr uint32_t C_CTX_S = 4;    // bf16 [33 * 32, 1024]
constexpr uint32_t C_H_S = 5;      // bf16 [33 * 32, 4096]
constexpr uint32_t C_SHUF_S = 6;   // fp32 [256, 4096]
constexpr uint32_t C_SHUF_N = 7;   // bf16 [256, 4096]
constexpr uint32_t C_P1_S = 8;     // bf16 [256, 896]
constexpr uint32_t C_VIS_OUT = 9;  // bf16 [NUM_CAMS * 256, 896]
constexpr uint32_t C_POS = 10;     // bf16 [33 * 32, 1024]
constexpr uint32_t C_VVEC = 11;    // bf16 [24 * 288 * 32, 32]
constexpr uint32_t C_BPROJ1 = 12;  // bf16 [28 * 32, 32]
constexpr uint32_t C_BPROJ2 = 13;  // bf16 [28 * 32, 32]
constexpr uint32_t C_CONST = 14;   // bf16 [32, 128] (4 tiles)
constexpr uint32_t C_WPATCH = 15;  // bf16 8-bank arena
constexpr uint32_t C_WPROJ1 = 16;  // bf16 8-bank arena
constexpr uint32_t C_WPROJ2 = 17;  // bf16 8-bank arena
constexpr uint32_t C_WV0 = 18;     // 18..41: 24 InternViT layer bfp8 8-bank arenas
constexpr uint32_t C_NOCX0 = 42;   // 42..42+NCOL-1
constexpr uint32_t C_N = 42 + NCOL;

constexpr uint32_t W_BUDGET = 229376;  // 224 KB

struct Op {
    uint32_t op, kind, what, layer;
    uint32_t mt, nb, rpb, kt, in0_stride, k_off, np, piece, wbf16, epi;
    uint32_t items;
};

struct Lay {
    uint32_t in0, in0_bytes, w, w_slots, s16, s32, o16, o32;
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
FORCE_INLINE uint32_t mm_wtile(const Op& o) { return o.wbf16 ? evo::T16 : evo::T8; }
FORCE_INLINE uint32_t mm_page_tiles(const Op& o) { return 2 * o.piece; }
FORCE_INLINE uint32_t mm_page_bytes(const Op& o) { return mm_page_tiles(o) * mm_wtile(o); }
FORCE_INLINE uint32_t op_bank_bytes(const Op& o) {
    return evo::ceil_div(o.np * mm_nq(o), evo::N_BANKS) * mm_page_bytes(o);
}

#if !defined(COMPILE_FOR_TRISC)
EVO_OS Op describe(uint32_t op) {
    Op o{};
    o.op = op;
    uint32_t what = 0, layer = 0;
    if (op == 0) {
        what = W_PATCH;
    } else if (op < OP_PSHUF) {
        layer = (op - OP_V0) / OPS_PER_LAYER;
        what = W_VLN1 + (op - OP_V0) % OPS_PER_LAYER;
    } else if (op == OP_PSHUF) {
        what = W_PSHUF;
    } else if (op == OP_PROJL) {
        what = W_PROJ_LN;
    } else if (op == OP_PROJ1) {
        what = W_PROJ1;
    } else if (op == OP_PROJ2) {
        what = W_PROJ2;
    }
    o.what = what;
    o.layer = layer;
    auto mm = [&](uint32_t mt, uint32_t nb, uint32_t kt, uint32_t in0_stride, uint32_t k_off, uint32_t np,
                  uint32_t piece, uint32_t wbf16, uint32_t epi) {
        o.kind = K_MM;
        o.mt = mt;
        o.nb = nb;
        o.rpb = mt / nb;
        o.kt = kt;
        o.in0_stride = in0_stride;
        o.k_off = k_off;
        o.np = np;
        o.piece = piece;
        o.wbf16 = wbf16;
        o.epi = epi;
    };
    switch (what) {
        case W_PATCH: mm(V_MT, V_NB, V_PK, V_PK, 0, V_D / 2, PIECE_PAT, 1, E_POS); break;
        case W_VQKV: mm(V_MT, V_NB, V_D, V_D, 0, V_NQKV / 2, PIECE_32, 0, E_BIAS); break;
        case W_VO: mm(V_MT, V_NB, V_D, V_D, 0, V_D / 2, PIECE_32, 0, E_RES_BIAS); break;
        case W_VFC1: mm(V_MT, V_NB, V_D, V_D, 0, V_I / 2, PIECE_32, 0, E_BIAS_GELU); break;
        case W_VFC2A: mm(V_MT, V_NB, V_IH, V_I, 0, V_D / 2, PIECE_64, 0, E_RES_BIAS); break;
        case W_VFC2B: mm(V_MT, V_NB, V_IH, V_I, V_IH, V_D / 2, PIECE_64, 0, E_RES); break;
        case W_PROJ1: mm(V_SHUF_M, V_SHUF_M, V_SHUF_K, V_SHUF_K, 0, P_D / 2, PIECE_128, 1, E_BIAS_GELU); break;
        case W_PROJ2: mm(V_SHUF_M, V_SHUF_M, P_D, P_D, 0, P_D / 2, PIECE_28, 1, E_BIAS); break;
        case W_VLN1:
        case W_VLN2:
            o.kind = K_NORM;
            o.items = V_M * NCG_V;  // 66
            break;
        case W_PROJ_LN:
            o.kind = K_NORM;
            o.items = V_SHUF_M * NCG_P;  // 64
            break;
        case W_VATTN:
            o.kind = K_ATTN;
            o.items = V_HEADS * V_ATT_G;  // 96
            break;
        case W_PSHUF:
            o.kind = K_SHUF;
            o.items = V_SHUF_M * V_SHUF_K;  // 1024
            break;
        default: o.kind = K_NOP; break;
    }
    return o;
}

EVO_OS uint32_t mm_arena_off(const Op& o) {
    if (o.what == W_PATCH || o.what == W_PROJ1 || o.what == W_PROJ2) {
        return 0;
    }
    // Layer arena order: VQKV, VO, VFC1, VFC2A, VFC2B
    uint32_t off = 0;
    const uint32_t base_op = OP_V0 + o.layer * OPS_PER_LAYER;
    const uint32_t subs[5] = {1, 3, 5, 6, 7};
    const uint32_t whats[5] = {W_VQKV, W_VO, W_VFC1, W_VFC2A, W_VFC2B};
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
        if (o.epi != E_RES) {
            y.s16 = take(16 * evo::T16);
        }
        if (o.epi == E_RES_BIAS || o.epi == E_RES) {
            y.s32 = take(4 * rp * evo::T32);
        }
        if (o.what == W_VQKV || o.what == W_VFC1 || o.what == W_PROJ1 || o.what == W_PROJ2) {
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
        const uint32_t ncg = (o.what == W_PROJ_LN) ? NCG_P : NCG_V;
        y.x32 = take(16 * evo::T32);
        y.o16 = take(16 * evo::T16);
        y.scr = take(2 * evo::T32);
        y.r = take(2 * ncg * evo::T32);
        y.o32 = take(2 * evo::T32);
    } else if (o.kind == K_ATTN) {
        y.q = take(6 * V_HD * evo::T16);
        y.kv = take(2 * V_M * V_HD * evo::T16);
        y.ss = take(7 * evo::T16);
        y.m = take(evo::T16);
        y.op_ = take(2 * 5 * V_HD * evo::T16);
        y.pm = take(2 * 5 * evo::T16);
        y.pl = take(2 * 5 * evo::T32);
        y.d = take(5 * evo::T32);
        y.o16 = take(2 * V_HD * evo::T16);
    } else if (o.kind == K_SHUF) {
        y.stage = take(3 * evo::T32);  // 2 fp32 source tiles + 1 fp32 dst tile
    }
    y.end = a;
    return y;
}
#endif

}  // namespace ev
