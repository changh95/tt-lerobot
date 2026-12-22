// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (DM05_VISION) persistent megakernel: constants, op sequence, and L1 arena layouts.
// Runs 27L SigLIP-1152 (448x448 -> 1024 patches) + PostLN (with affine) + 2x2 AvgPool (-> 256 tokens)
// + mm_soft_emb_norm (RMSNorm) + mm_input_projection (1152 -> 2560) + Untilize to ROW_MAJOR
// over NUM_CAMERAS cameras in ONE persistent ttnn.generic_op on 11x10 (or 12x10) Blackhole.
// Weights: PatchEmbed & mm_proj in bf16 (CB_W16); 27L SigLIP in bfp8 (CB_W8).
#pragma once
#include <cstdint>
#include "dm05_common.hpp"

#ifndef DM05_NCOL
#define DM05_NCOL 11
#endif

namespace dv {

constexpr uint32_t NCOL = DM05_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "DM05_VISION runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 8;
constexpr uint32_t IF_Y = 9;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ SigLIP-1152 + Gemma3 Projector constants (tiles)
constexpr uint32_t S_R = 8;         // 8 row bands (rpb = 4)
constexpr uint32_t S_M = 32;        // 1024 patches / 32
constexpr uint32_t S_KP = 19;       // 588 padded to 608 / 32
constexpr uint32_t S_D = 36;        // 1152 / 32
constexpr uint32_t S_HEADS = 16;    // 16 heads
constexpr uint32_t S_HD = 3;        // 72 padded to 96 / 32
constexpr uint32_t S_DCTX = 48;     // 16 * 3
constexpr uint32_t S_NQKV = 144;    // 3 * 48
constexpr uint32_t S_I = 136;       // 4304 padded to 4352 / 32
constexpr uint32_t S_L = 27;        // 27 layers
constexpr uint32_t NCG_S = 3;       // 36 / 3 = 12 tiles per norm group -> 32*3 = 96 items <= 110
constexpr uint32_t S_NORM_K = 12;
constexpr uint32_t S_ATT_G = 4;     // 16 heads x 4 groups = 64 cores (8 query rows/core, 1D 4-core mcast)
constexpr uint32_t S_POOL_M = 8;    // 256 pooled tokens / 32
constexpr uint32_t V_D = 80;        // 2560 / 32

constexpr uint32_t S_PIECE_PAT = 19;  // PatchEmbed (bf16): 19 / 19 = 1 page/pair
constexpr uint32_t S_PIECE_36 = 12;   // SigLIP QKV / FC1 / Proj: 36 / 12 = 3 pages/pair
constexpr uint32_t S_PIECE_O = 16;    // SigLIP O (bfp8): 48 / 16 = 3 pages/pair
constexpr uint32_t S_PIECE_FC2 = 17;  // SigLIP FC2 (bfp8, MM_S): 136 / 17 = 8 K-blocks

// Per-layer bias vector offsets in SVEC (bf16 row-broadcast tiles): layer * SV_N + ...
constexpr uint32_t SV_BQKV = 0;
constexpr uint32_t SV_BO = 144;
constexpr uint32_t SV_BFC1 = 180;
constexpr uint32_t SV_BFC2 = 316;
constexpr uint32_t SV_N = 352;

// ------------------------------------------------------------------ op sequence (per camera)
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_MM = 1;
constexpr uint32_t K_NORM = 2;    // LayerNorm (unit or affine postLN)
constexpr uint32_t K_ATTN = 3;
constexpr uint32_t K_POOL = 4;    // 2x2 AvgPool via P_TOP / P_BOT matmul
constexpr uint32_t K_RMS = 5;     // mm_soft_emb_norm (RMSNorm unit)
constexpr uint32_t K_UNTIL = 6;   // Untilize [256, 2560] TILE -> ROW_MAJOR

constexpr uint32_t W_PATCH = 1;
constexpr uint32_t W_SLN1 = 2;
constexpr uint32_t W_SQKV = 3;
constexpr uint32_t W_SATTN = 4;
constexpr uint32_t W_SO = 5;
constexpr uint32_t W_SLN2 = 6;
constexpr uint32_t W_SFC1 = 7;
constexpr uint32_t W_SFC2 = 8;
constexpr uint32_t W_POSTLN = 9;
constexpr uint32_t W_AVGPOOL = 10;
constexpr uint32_t W_MMNORM = 11;
constexpr uint32_t W_PROJ = 12;
constexpr uint32_t W_UNTIL = 13;

constexpr uint32_t OPS_PER_LAYER = 7;
constexpr uint32_t OP_S0 = 1;
constexpr uint32_t OP_POSTLN = OP_S0 + S_L * OPS_PER_LAYER;  // 190
constexpr uint32_t OP_AVGPOOL = OP_POSTLN + 1;               // 191
constexpr uint32_t OP_MMNORM = OP_AVGPOOL + 1;               // 192
constexpr uint32_t OP_PROJ = OP_MMNORM + 1;                  // 193
constexpr uint32_t OP_UNTIL = OP_PROJ + 1;                   // 194
constexpr uint32_t N_OPS_CAM = OP_UNTIL + 1;                 // 195

constexpr uint32_t MM_R = 0;
constexpr uint32_t MM_S = 1;

constexpr uint32_t E_NONE = 0;
constexpr uint32_t E_POS = 1;
constexpr uint32_t E_BIAS = 2;
constexpr uint32_t E_BIAS_GELU = 3;
constexpr uint32_t E_RES_BIAS = 4;

// ------------------------------------------------------------------ circular buffers (0..22)
constexpr uint32_t CB_IN0 = 0;     // bf16 in0
constexpr uint32_t CB_W8 = 1;      // bfp8 weights (27L SigLIP)
constexpr uint32_t CB_W16 = 2;     // bf16 weights (PatchEmbed + mm_proj)
constexpr uint32_t CB_S16 = 3;     // bf16 side (pos / bias / postLN affine)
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
constexpr uint32_t CB_CONST = 19;  // bf16 resident constants (CST_N_VIS = 5 tiles)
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
constexpr uint32_t OD_NITEMS = 11;
constexpr uint32_t OD_A = 12;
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
constexpr uint32_t OD_N = OD_A + OA_N;  // 30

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
constexpr uint32_t S_W_RDY0 = 16;   // 16..23
constexpr uint32_t S_I_RDY0 = 24;   // 24..35
constexpr uint32_t S_IV0 = 36;      // 36..43
constexpr uint32_t S_SHARE = 48;    // 48..63
constexpr uint32_t S_WORDS = 64;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_NUM_CAMS = 0;
constexpr uint32_t CT_EPS_S = 1;
constexpr uint32_t CT_INV_SD = 2;    // f32_bits(1.0 / 1152.0)
constexpr uint32_t CT_INV_SD32 = 3;  // f32_bits(1.0 / (1152.0 * 32.0))
constexpr uint32_t CT_ARENA = 4;
constexpr uint32_t CT_ACC = 5;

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
constexpr uint32_t R_NOCY0 = 17;  // 17..26
constexpr uint32_t R_N = 27;

// ------------------------------------------------------------------ common runtime args
constexpr uint32_t C_IM2COL = 0;
constexpr uint32_t C_X_S = 1;
constexpr uint32_t C_XN_S = 2;
constexpr uint32_t C_QKV_S = 3;
constexpr uint32_t C_CTX_S = 4;
constexpr uint32_t C_H_S = 5;
constexpr uint32_t C_POOL_S = 6;     // fp32 [256, 1152] TILE (2x2 AvgPool output)
constexpr uint32_t C_POOL_N = 7;     // bf16 [256, 1152] TILE (mm_soft_emb_norm output)
constexpr uint32_t C_IMG_TILE = 8;   // bf16 [256, 2560] TILE (mm_proj output)
constexpr uint32_t C_IMG_RM = 9;     // bf16 [NUM_CAMS*256, 2560] ROW_MAJOR (consumed by DM05_PREFIX W_EMBED!)
constexpr uint32_t C_POS = 10;       // bf16 [1024, 1152] TILE
constexpr uint32_t C_SVEC = 11;      // bf16 [27 * 352 * 32, 32] TILE
constexpr uint32_t C_POSTLN = 12;    // bf16 [72 * 32, 32] TILE ([post_ln_w(36) | post_ln_b(36)])
constexpr uint32_t C_CONST = 13;     // bf16 [32, 5*32] TILE
constexpr uint32_t C_WPATCH = 14;    // bf16 8-bank arena
constexpr uint32_t C_WPROJ = 15;     // bf16 8-bank arena
constexpr uint32_t C_WS0 = 16;       // 16..42: 27 SigLIP layer bfp8 8-bank arenas
constexpr uint32_t C_NOCX0 = 43;     // 43..43+NCOL-1
constexpr uint32_t C_N = 43 + NCOL;

// Attention head mapping: 16 heads x 4 groups = 64 cores on rows 0..7, cols 0..7 (1D 4-core row rectangles!)
//   h = 0..7  : row h,     cols 0..3 -> (x = g,     y = h)
//   h = 8..15 : row h - 8, cols 4..7 -> (x = 4 + g, y = h - 8)
FORCE_INLINE bool s_attn_map(uint32_t x, uint32_t y, uint32_t& h, uint32_t& g) {
    if (y < 8 && x < 8) {
        h = (x < 4) ? y : (8 + y);
        g = x & 3u;
        return true;
    }
    return false;
}

constexpr uint32_t W_BUDGET = 229376;
constexpr uint32_t IN0_SLOTS = 3;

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
FORCE_INLINE uint32_t mm_wtile(const Op& o) { return o.wbf16 ? dm05::T16 : dm05::T8; }
FORCE_INLINE uint32_t mm_page_tiles(const Op& o) { return 2 * o.piece; }
FORCE_INLINE uint32_t mm_page_bytes(const Op& o) { return mm_page_tiles(o) * mm_wtile(o); }
FORCE_INLINE uint32_t op_bank_bytes(const Op& o) {
    return dm05::ceil_div(o.np * mm_nq(o), dm05::N_BANKS) * mm_page_bytes(o);
}

#if !defined(COMPILE_FOR_TRISC)
DM_OS Op describe(uint32_t op) {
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
    } else if (op == OP_AVGPOOL) {
        what = W_AVGPOOL;
    } else if (op == OP_MMNORM) {
        what = W_MMNORM;
    } else if (op == OP_PROJ) {
        what = W_PROJ;
    } else if (op == OP_UNTIL) {
        what = W_UNTIL;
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
        case W_PATCH: mm(MM_R, S_M, S_R, S_KP, S_D / 2, S_PIECE_PAT, 1, E_POS); break;
        case W_SQKV: mm(MM_R, S_M, S_R, S_D, S_NQKV / 2, S_PIECE_36, 0, E_BIAS); break;
        case W_SO: mm(MM_R, S_M, S_R, S_DCTX, S_D / 2, S_PIECE_O, 0, E_RES_BIAS); break;
        case W_SFC1: mm(MM_R, S_M, S_R, S_D, S_I / 2, S_PIECE_36, 0, E_BIAS_GELU); break;
        case W_SFC2: mm(MM_S, S_M, S_R, S_I, S_D / 2, S_PIECE_FC2, 0, E_RES_BIAS); break;
        case W_PROJ: mm(MM_R, S_POOL_M, S_POOL_M, S_D, V_D / 2, S_PIECE_36, 1, E_NONE); break;
        case W_SLN1:
        case W_SLN2:
        case W_POSTLN:
            o.kind = K_NORM;
            o.items = S_M * NCG_S;  // 96
            break;
        case W_SATTN:
            o.kind = K_ATTN;
            o.items = S_HEADS * S_ATT_G;  // 64
            break;
        case W_AVGPOOL:
            o.kind = K_POOL;
            o.items = S_POOL_M * S_D;  // 288
            break;
        case W_MMNORM:
            o.kind = K_RMS;
            o.items = S_POOL_M * NCG_S;  // 24
            break;
        case W_UNTIL:
            o.kind = K_UNTIL;
            o.items = S_POOL_M * 4;  // 32 (4 col groups of 20 tiles = 640 bf16 = 1280 B/row)
            break;
        default: o.kind = K_NOP; break;
    }
    return o;
}

DM_OS uint32_t mm_arena_off(const Op& o) {
    if (o.what == W_PATCH || o.what == W_PROJ) {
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
        y.in0_bytes = (o.mode == MM_S ? IN0_SLOTS * rp * o.piece : rp * o.kt) * dm05::T16;
        y.in0 = take(y.in0_bytes);
        y.w_slots = W_BUDGET / mm_page_bytes(o);
        if (y.w_slots > 6) {
            y.w_slots = 6;
        }
        if (y.w_slots < 2) {
            y.w_slots = 2;
        }
        y.w = take(y.w_slots * mm_page_bytes(o));
        if (o.epi != E_NONE) {
            y.s16 = take(16 * dm05::T16);
        }
        if (o.epi == E_RES_BIAS) {
            y.s32 = take(4 * rp * dm05::T32);
        }
        if (o.what == W_SQKV || o.what == W_SFC1 || o.what == W_PROJ) {
            y.o16 = take(4 * rp * dm05::T16);
        } else {
            y.o32 = take(4 * rp * dm05::T32);
        }
        if (o.mode == MM_S) {
            // W_SFC2 has np_max = ceil(18/11) = 2 -> 3 slots of 2*rp fp32 tiles
            y.part = take(3 * 2 * rp * dm05::T32);
        }
        uint32_t st = mm_page_bytes(o);
        if (o.mode == MM_S && rp * o.piece * dm05::T16 > st) {
            st = rp * o.piece * dm05::T16;
        }
        y.stage = 0;
        y.stage_bytes = st;
        if (2 * st > a) {
            a = 2 * st;
        }
    } else if (o.kind == K_NORM) {
        y.x32 = take(S_NORM_K * dm05::T32);
        y.o16 = take(S_NORM_K * dm05::T16);
        y.scr = take(2 * dm05::T32);
        y.r = take(2 * NCG_S * dm05::T32);
        y.o32 = take(2 * dm05::T32);
        if (o.what == W_POSTLN) {
            y.s16 = take(2 * S_NORM_K * dm05::T16);  // 12 gamma + 12 beta tiles
        }
    } else if (o.kind == K_RMS) {
        y.x32 = take(S_NORM_K * dm05::T32);
        y.o16 = take(S_NORM_K * dm05::T16);
        y.scr = take(2 * dm05::T32);
        y.r = take(NCG_S * dm05::T32);
        y.o32 = take(1 * dm05::T32);
    } else if (o.kind == K_ATTN) {
        y.q = take(8 * S_HD * dm05::T16);
        y.kv = take(2 * S_M * S_HD * dm05::T16);
        y.ss = take(8 * dm05::T16);
        y.m = take(dm05::T16);
        y.op_ = take(2 * 4 * S_HD * dm05::T16);
        y.pm = take(2 * 4 * dm05::T16);
        y.pl = take(2 * 4 * dm05::T32);
        y.d = take(4 * dm05::T32);
        y.o16 = take(2 * S_HD * dm05::T16);
    } else if (o.kind == K_POOL) {
        y.in0 = take(4 * dm05::T16);
        y.o32 = take(2 * dm05::T32);
    } else if (o.kind == K_UNTIL) {
        y.stage = take(20 * dm05::T16 + 32 * 1280);  // 40 KB tiled + 40 KB row-major
    }
    y.end = a;
    return y;
}
#endif

}  // namespace dv
