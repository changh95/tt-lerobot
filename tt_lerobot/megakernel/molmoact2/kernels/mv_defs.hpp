// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (MOLMO_VISION) persistent megakernel: constants, op sequence, and L1 arena layouts.
// Runs 25L SigLIP-1152 (378x378 -> 729 patches padded to 768, saving layer 18 & layer 24)
// + 2x2 Masked Attention Pooling (196 tokens padded to 224, 2304 -> 1152, fp32 softmax)
// + SwiGLU Image Projector (1152 -> 9728 -> 2560, with wte[image_patch_id] folded as bias)
// + Untilize to ROW_MAJOR [NUM_CAMS * 196, 2560] in ONE persistent ttnn.generic_op on 11x10 / 12x10 Blackhole.
#pragma once
#include <cstdint>
#include "molmo_common.hpp"

#ifndef MOLMO_NCOL
#define MOLMO_NCOL 11
#endif

namespace mv {

constexpr uint32_t NCOL = MOLMO_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "MOLMO_VISION runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 8;
constexpr uint32_t IF_Y = 9;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ SigLIP-1152 (25L) constants (tiles)
constexpr uint32_t S_M_VALID = 23;   // ceil(729 / 32) = 23 valid row tiles (tile 22 has 25 valid rows)
constexpr uint32_t S_M = 24;         // padded to 8 bands * 3 rows/band = 24 row tiles (768 rows)
constexpr uint32_t S_R = 8;
constexpr uint32_t S_RPB = 3;
constexpr uint32_t S_KP = 19;        // 588 padded to 608 / 32
constexpr uint32_t S_D = 36;         // 1152 / 32
constexpr uint32_t S_HEADS = 16;
constexpr uint32_t S_HD = 3;         // 72 padded to 96 / 32
constexpr uint32_t S_DCTX = 48;      // 16 * 3
constexpr uint32_t S_NQKV = 144;     // 3 * 48
constexpr uint32_t S_I = 136;        // 4304 padded to 4352 / 32
constexpr uint32_t S_L = 25;         // layers 0..24
constexpr uint32_t S_L_EARLY = 18;   // -9 out of 27
constexpr uint32_t NCG_S = 3;        // 36 / 3 = 12 tiles/group -> 24*3 = 72 <= 110
constexpr uint32_t S_NORM_K = 12;
constexpr uint32_t S_ATT_G = 4;      // 16 heads x 4 groups = 64 cores (6 query rows/core)
constexpr uint32_t S_ATT_QR = 6;     // 24 / 4 = 6 query row tiles/core

// ------------------------------------------------------------------ Adapter (Pool2D + SwiGLU Projector) constants
constexpr uint32_t P_M = 7;          // ceil(196 / 32) = 7 row tiles (224 rows; 0..195 valid)
constexpr uint32_t P_SLOTS = 4;      // 2x2 pooling
constexpr uint32_t P_POOL_MT = 28;   // 4 * 7 row tiles
constexpr uint32_t P_IN_D = 72;      // 2 * 36 (2304)
constexpr uint32_t P_PROJ_I = 304;   // 9728 / 32
constexpr uint32_t V_D = 80;         // 2560 / 32

constexpr uint32_t S_PIECE_PAT = 19;
constexpr uint32_t S_PIECE_36 = 12;
constexpr uint32_t S_PIECE_O = 16;
constexpr uint32_t S_PIECE_FC2 = 17;
constexpr uint32_t P_PIECE_72 = 12;
constexpr uint32_t P_PIECE_W2 = 16;

// Per-layer bias vector offsets in SVEC (bf16 row-broadcast tiles): layer * SV_N + ...
constexpr uint32_t SV_BQKV = 0;      // 144
constexpr uint32_t SV_BO = 144;      // 36
constexpr uint32_t SV_BFC1 = 180;    // 136
constexpr uint32_t SV_BFC2 = 316;    // 36
constexpr uint32_t SV_N = 352;

// Adapter bias vector offsets in AVEC (bf16 row-broadcast tiles):
constexpr uint32_t AV_BPQ = 0;       // 48
constexpr uint32_t AV_BPKV = 48;     // 96
constexpr uint32_t AV_BPO = 144;     // 36
constexpr uint32_t AV_BPW2 = 180;    // 80 (wte[image_patch_id] folded as bias!)
constexpr uint32_t AV_N = 260;

// ------------------------------------------------------------------ op sequence (per camera)
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_MM = 1;
constexpr uint32_t K_NORM = 2;
constexpr uint32_t K_ATTN = 3;
constexpr uint32_t K_POOL_REPACK = 4;
constexpr uint32_t K_PATTN = 5;
constexpr uint32_t K_UNTIL = 6;

constexpr uint32_t W_PATCH = 1;
constexpr uint32_t W_SLN1 = 2;
constexpr uint32_t W_SQKV = 3;
constexpr uint32_t W_SATTN = 4;
constexpr uint32_t W_SO = 5;
constexpr uint32_t W_SLN2 = 6;
constexpr uint32_t W_SFC1 = 7;
constexpr uint32_t W_SFC2 = 8;
constexpr uint32_t W_POOL_REPACK = 9;
constexpr uint32_t W_PQ = 10;
constexpr uint32_t W_PKV = 11;
constexpr uint32_t W_PATTN = 12;
constexpr uint32_t W_PO = 13;
constexpr uint32_t W_PROJ_GU = 14;
constexpr uint32_t W_PROJ_W2 = 15;
constexpr uint32_t W_UNTIL = 16;

constexpr uint32_t OPS_PER_LAYER = 7;
constexpr uint32_t OP_S0 = 1;
constexpr uint32_t OP_POOL_REPACK = OP_S0 + S_L * OPS_PER_LAYER;  // 176
constexpr uint32_t OP_PQ = OP_POOL_REPACK + 1;                    // 177
constexpr uint32_t OP_PKV = OP_PQ + 1;                            // 178
constexpr uint32_t OP_PATTN = OP_PKV + 1;                         // 179
constexpr uint32_t OP_PO = OP_PATTN + 1;                          // 180
constexpr uint32_t OP_PROJ_GU = OP_PO + 1;                        // 181
constexpr uint32_t OP_PROJ_W2 = OP_PROJ_GU + 1;                   // 182
constexpr uint32_t OP_UNTIL = OP_PROJ_W2 + 1;                     // 183
constexpr uint32_t N_OPS_CAM = OP_UNTIL + 1;                      // 184

constexpr uint32_t MM_R = 0;
constexpr uint32_t MM_S = 1;

constexpr uint32_t E_NONE = 0;
constexpr uint32_t E_POS = 1;
constexpr uint32_t E_BIAS = 2;
constexpr uint32_t E_BIAS_GELU = 3;
constexpr uint32_t E_RES_BIAS = 4;
constexpr uint32_t E_SWIGLU = 5;

// ------------------------------------------------------------------ circular buffers (0..22)
constexpr uint32_t CB_IN0 = 0;     // bf16 in0
constexpr uint32_t CB_W8 = 1;      // bfp8 weights (25L SigLIP)
constexpr uint32_t CB_W16 = 2;     // bf16 weights (PatchEmbed + Pool2D + SwiGLU Projector)
constexpr uint32_t CB_S16 = 3;     // bf16 side (pos / bias / pool_invcnt / pool_mask)
constexpr uint32_t CB_S32 = 4;     // fp32 side (residual, UnpackToDestFp32)
constexpr uint32_t CB_PART = 5;    // fp32 partials (MM_S, UnpackToDestFp32)
constexpr uint32_t CB_O16 = 6;     // bf16 out
constexpr uint32_t CB_O32 = 7;     // fp32 out
constexpr uint32_t CB_X32 = 8;     // fp32 norm input (FPU operand)
constexpr uint32_t CB_SCR = 9;     // fp32 norm/pattn scratch (FPU operand)
constexpr uint32_t CB_R = 10;      // fp32 norm stats exchange (FPU operand)
constexpr uint32_t CB_Q = 11;      // bf16 attn Q
constexpr uint32_t CB_KV = 12;     // bf16 attn K|V
constexpr uint32_t CB_SS = 13;     // bf16 attn scores / P
constexpr uint32_t CB_M = 14;      // bf16 row max
constexpr uint32_t CB_OP = 15;     // bf16 chunk O parts
constexpr uint32_t CB_PM = 16;     // bf16 chunk m parts
constexpr uint32_t CB_PL = 17;     // fp32 chunk l parts (UnpackToDestFp32)
constexpr uint32_t CB_D = 18;      // fp32 merge weights / pattn weights (FPU operand)
// Static CBs (never re-pointed):
constexpr uint32_t CB_CONST = 19;  // bf16 resident constants (CST_N_VIS = 4 tiles)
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
constexpr uint32_t C_IM2COL = 0;     // bf16 [NUM_CAMS*768, 608] TILE
constexpr uint32_t C_X_S = 1;        // fp32 [768, 1152] TILE (residual, ends as layer 24)
constexpr uint32_t C_X_L18 = 2;      // fp32 [768, 1152] TILE (saved layer 18)
constexpr uint32_t C_XN_S = 3;       // bf16 [768, 1152] TILE
constexpr uint32_t C_QKV_S = 4;      // bf16 [768, 4608] TILE
constexpr uint32_t C_CTX_S = 5;      // bf16 [768, 1536] TILE
constexpr uint32_t C_H_S = 6;        // bf16 [768, 4352] TILE
constexpr uint32_t C_X_POOL = 7;     // bf16 [896, 2304] TILE (4 slots x 7 row tiles)
constexpr uint32_t C_Q_IN = 8;       // bf16 [224, 2304] TILE (7 row tiles mean query)
constexpr uint32_t C_P_Q = 9;        // bf16 [224, 1536] TILE
constexpr uint32_t C_P_KV = 10;      // bf16 [896, 3072] TILE ([K(48) | V(48)])
constexpr uint32_t C_P_CTX = 11;     // bf16 [224, 1536] TILE
constexpr uint32_t C_P_OUT = 12;     // bf16 [224, 1152] TILE
constexpr uint32_t C_P_H = 13;       // bf16 [224, 9728] TILE
constexpr uint32_t C_IMG_TILE = 14;  // bf16 [224, 2560] TILE
constexpr uint32_t C_IMG_RM = 15;    // bf16 [NUM_CAMS*196, 2560] ROW_MAJOR (consumed by MOLMO_PREFIX!)
constexpr uint32_t C_POS = 16;       // bf16 [768, 1152] TILE
constexpr uint32_t C_SVEC = 17;      // bf16 [25 * 352 * 32, 32] TILE
constexpr uint32_t C_AVEC = 18;      // bf16 [260 * 32, 32] TILE
constexpr uint32_t C_PINVCNT = 19;   // bf16 [7 * 32, 32] TILE
constexpr uint32_t C_PMASK = 20;     // bf16 [7 * 4 * 32, 32] TILE
constexpr uint32_t C_CONST = 21;     // bf16 [32, 4*32] TILE
constexpr uint32_t C_WPATCH = 22;    // bf16 8-bank arena
constexpr uint32_t C_WPQ = 23;       // bf16 8-bank arena
constexpr uint32_t C_WPKV = 24;      // bf16 8-bank arena
constexpr uint32_t C_WPO = 25;       // bf16 8-bank arena
constexpr uint32_t C_WPGU = 26;      // bf16 8-bank arena
constexpr uint32_t C_WPW2 = 27;      // bf16 8-bank arena
constexpr uint32_t C_WS0 = 28;       // 28..52: 25 SigLIP layer bfp8 8-bank arenas
constexpr uint32_t C_NOCX0 = 53;     // 53..53+NCOL-1
constexpr uint32_t C_N = 53 + NCOL;

// Attention head mapping: 16 heads x 4 groups = 64 cores on rows 0..7, cols 0..7 (1D 4-core row rectangles!)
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
FORCE_INLINE uint32_t mm_wtile(const Op& o) { return o.wbf16 ? molmo::T16 : molmo::T8; }
FORCE_INLINE uint32_t mm_page_tiles(const Op& o) { return 2 * o.piece; }
FORCE_INLINE uint32_t mm_page_bytes(const Op& o) { return mm_page_tiles(o) * mm_wtile(o); }
FORCE_INLINE uint32_t op_bank_bytes(const Op& o) {
    return molmo::ceil_div(o.np * mm_nq(o), molmo::N_BANKS) * mm_page_bytes(o);
}

FORCE_INLINE bool mm_out_is16(uint32_t what) {
    return (what == W_SQKV || what == W_SFC1 || what == W_PQ || what == W_PKV || what == W_PO ||
            what == W_PROJ_GU || what == W_PROJ_W2);
}

#if !defined(COMPILE_FOR_TRISC)
MO_OS Op describe(uint32_t op) {
    Op o{};
    o.op = op;
    uint32_t what = 0, layer = 0;
    if (op == 0) {
        what = W_PATCH;
    } else if (op < OP_POOL_REPACK) {
        layer = (op - OP_S0) / OPS_PER_LAYER;
        what = W_SLN1 + (op - OP_S0) % OPS_PER_LAYER;
    } else if (op == OP_POOL_REPACK) {
        what = W_POOL_REPACK;
    } else if (op == OP_PQ) {
        what = W_PQ;
    } else if (op == OP_PKV) {
        what = W_PKV;
    } else if (op == OP_PATTN) {
        what = W_PATTN;
    } else if (op == OP_PO) {
        what = W_PO;
    } else if (op == OP_PROJ_GU) {
        what = W_PROJ_GU;
    } else if (op == OP_PROJ_W2) {
        what = W_PROJ_W2;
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
        case W_PQ: mm(MM_R, P_M, P_M, P_IN_D, S_DCTX / 2, P_PIECE_72, 1, E_BIAS); break;
        case W_PKV: mm(MM_R, P_POOL_MT, P_M, P_IN_D, S_DCTX, P_PIECE_72, 1, E_BIAS); break;
        case W_PO: mm(MM_R, P_M, P_M, S_DCTX, S_D / 2, S_PIECE_O, 1, E_BIAS); break;
        case W_PROJ_GU: mm(MM_R, P_M, P_M, S_D, P_PROJ_I, S_PIECE_36, 1, E_SWIGLU); break;
        case W_PROJ_W2: mm(MM_S, P_M, P_M, P_PROJ_I, V_D / 2, P_PIECE_W2, 1, E_BIAS); break;
        case W_SLN1:
        case W_SLN2:
            o.kind = K_NORM;
            o.items = S_M * NCG_S;  // 72
            break;
        case W_SATTN:
            o.kind = K_ATTN;
            o.items = S_HEADS * S_ATT_G;  // 64
            break;
        case W_POOL_REPACK:
            o.kind = K_POOL_REPACK;
            o.items = P_IN_D;  // 72
            break;
        case W_PATTN:
            o.kind = K_PATTN;
            o.items = P_M * S_HEADS;  // 112
            break;
        case W_UNTIL:
            o.kind = K_UNTIL;
            o.items = P_M * 4;  // 28
            break;
        default: o.kind = K_NOP; break;
    }
    return o;
}

MO_OS uint32_t mm_arena_off(const Op& o) {
    if (o.what == W_PATCH || o.what == W_PQ || o.what == W_PKV || o.what == W_PO ||
        o.what == W_PROJ_GU || o.what == W_PROJ_W2) {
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

MO_OS Lay layout(const Op& o) {
    Lay y{};
    uint32_t a = 0;
    auto take = [&](uint32_t bytes) {
        const uint32_t r = a;
        a += (bytes + 63u) & ~63u;
        return r;
    };
    if (o.kind == K_MM) {
        const uint32_t rp = o.rpb;
        y.in0_bytes = (o.mode == MM_S ? IN0_SLOTS * rp * o.piece : rp * o.kt) * molmo::T16;
        y.in0 = take(y.in0_bytes);
        y.w_slots = W_BUDGET / mm_page_bytes(o);
        if (y.w_slots > 6) {
            y.w_slots = 6;
        }
        if (y.w_slots < 2) {
            y.w_slots = 2;
        }
        y.w = take(y.w_slots * mm_page_bytes(o));
        if (o.epi != E_NONE && o.epi != E_SWIGLU) {
            y.s16 = take(16 * molmo::T16);
        }
        if (o.epi == E_RES_BIAS) {
            y.s32 = take(4 * rp * molmo::T32);
        }
        if (mm_out_is16(o.what)) {
            y.o16 = take(4 * rp * molmo::T16);
        } else {
            y.o32 = take(4 * rp * molmo::T32);
        }
        if (o.mode == MM_S) {
            // W_SFC2: np_max = ceil(18/11) = 2; W_PROJ_W2: np_max = ceil(40/11) = 4 -> 5 slots of 2*rp fp32 tiles
            y.part = take(5 * 2 * rp * molmo::T32);
        }
        uint32_t st = mm_page_bytes(o);
        if (o.mode == MM_S && rp * o.piece * molmo::T16 > st) {
            st = rp * o.piece * molmo::T16;
        }
        y.stage = 0;
        y.stage_bytes = st;
        if (2 * st > a) {
            a = 2 * st;
        }
    } else if (o.kind == K_NORM) {
        y.x32 = take(S_NORM_K * molmo::T32);
        y.o16 = take(S_NORM_K * molmo::T16);
        y.scr = take(2 * molmo::T32);
        y.r = take(2 * NCG_S * molmo::T32);
        y.o32 = take(2 * molmo::T32);
    } else if (o.kind == K_ATTN) {
        y.q = take(S_ATT_QR * S_HD * molmo::T16);
        y.kv = take(2 * S_M * S_HD * molmo::T16);
        y.ss = take(8 * molmo::T16);
        y.m = take(molmo::T16);
        y.op_ = take(2 * 3 * S_HD * molmo::T16);
        y.pm = take(2 * 3 * molmo::T16);
        y.pl = take(2 * 3 * molmo::T32);
        y.d = take(3 * molmo::T32);
        y.o16 = take(2 * S_HD * molmo::T16);
    } else if (o.kind == K_POOL_REPACK) {
        // 23 fp32 src tiles (92 KB) + 28 bf16 slot tiles in CB_IN0 (56 KB) + 7 invcnt + 7 out
        y.stage = take(S_M_VALID * molmo::T32);
        y.in0 = take(P_POOL_MT * molmo::T16);
        y.s16 = take(P_M * molmo::T16);
        y.o16 = take(P_M * molmo::T16);
    } else if (o.kind == K_PATTN) {
        y.q = take(S_HD * molmo::T16);
        y.kv = take(2 * P_SLOTS * S_HD * molmo::T16);  // 4*3 K + 4*3 V = 24 tiles
        y.s16 = take(P_SLOTS * molmo::T16);            // 4 mask tiles
        y.scr = take(P_SLOTS * molmo::T32);            // 4 dot-prod fp32 tiles
        y.d = take(P_SLOTS * molmo::T32);              // 4 softmax weight fp32 tiles
        y.o16 = take(S_HD * molmo::T16);
    } else if (o.kind == K_UNTIL) {
        y.stage = take(20 * molmo::T16 + 32 * 1280);
    }
    y.end = a;
    return y;
}
#endif

}  // namespace mv
