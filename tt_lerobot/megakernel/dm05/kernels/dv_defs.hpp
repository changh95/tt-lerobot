// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (DM05_VISION) persistent megakernel v2:
//   - 2-camera batched single pass (195 ops instead of 390, 495 MB weights instead of 990 MB!)
//   - ct=1, RPB=8 (nsub=1!) on ALL 27L SigLIP matmuls + bfp8 XN_S8, QKV_S, CTX_S, H_S, W_PROJ!
//   - Depth-8 trid weight feeders + depth-2 trid pipelined feed_in0_s for W_SFC2!
//   - 2-round double-buffered NORM2 on 108 cores + fast rsqrt!
//   - 96-core (32 (cam,head) x 3 groups) 2-row blocked ROW_MOP FlashAttn + fused P@V & P@ONES + VectorMode::C merge!
//   - Hoisted LREG12-14 deg-4 Horner GELU + LoFi ELWADD bias add (zero HiFi4 CST_IDENT!)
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
constexpr uint32_t S_R = 8;         // 8 row bands
constexpr uint32_t S_M = 32;        // 1024 patches / 32 per camera
constexpr uint32_t S_KP = 19;       // 588 padded to 608 / 32
constexpr uint32_t S_D = 36;        // 1152 / 32
constexpr uint32_t S_HEADS = 16;    // 16 heads
constexpr uint32_t S_HD = 3;        // 72 padded to 96 / 32
constexpr uint32_t S_DCTX = 48;     // 16 * 3
constexpr uint32_t S_NQKV = 144;    // 3 * 48
constexpr uint32_t S_I = 136;       // 4304 padded to 4352 / 32
constexpr uint32_t S_L = 27;        // 27 layers
constexpr uint32_t NCG_S = 3;       // 36 / 3 = 12 tiles per norm group
constexpr uint32_t S_NORM_K = 12;
constexpr uint32_t NNORM = (NCORES / NCG_S) * NCG_S;  // 108 (11x10) or 120 (12x10)
constexpr uint32_t S_ATT_G = 3;     // 32 (cam,head) x 3 groups = 96 cores ([12, 10, 10] rows/core!)
constexpr uint32_t S_POOL_M = 8;    // 256 pooled tokens / 32 per camera
constexpr uint32_t V_D = 80;        // 2560 / 32

constexpr uint32_t S_PIECE_PAT = 19;
constexpr uint32_t S_PIECE_36 = 12;
constexpr uint32_t S_PIECE_O = 16;
constexpr uint32_t S_PIECE_FC2 = 17;

constexpr uint32_t SV_BQKV = 0;
constexpr uint32_t SV_BO = 144;
constexpr uint32_t SV_BFC1 = 180;
constexpr uint32_t SV_BFC2 = 316;
constexpr uint32_t SV_N = 352;

// ------------------------------------------------------------------ op sequence (195 ops for ALL cameras batched!)
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_MM = 1;
constexpr uint32_t K_NORM = 2;
constexpr uint32_t K_ATTN = 3;
constexpr uint32_t K_POOL = 4;
constexpr uint32_t K_RMS = 5;
constexpr uint32_t K_UNTIL = 6;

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

// ------------------------------------------------------------------ circular buffers (0..24)
constexpr uint32_t CB_IN0 = 0;     // bf16 in0 (W_PATCH, W_PROJ, W_AVGPOOL)
constexpr uint32_t CB_IN08 = 1;    // bfp8 in0 (W_SQKV, W_SO, W_SFC1, W_SFC2)
constexpr uint32_t CB_W8 = 2;      // bfp8 weights (27L SigLIP + W_PROJ!)
constexpr uint32_t CB_W16 = 3;     // bf16 weights (W_PATCH)
constexpr uint32_t CB_S16 = 4;     // bf16 side (pos / bias / postLN affine)
constexpr uint32_t CB_S32 = 5;     // fp32 UnpackToDestFp32 (residual)
constexpr uint32_t CB_O8 = 6;      // bfp8 out (SLN1/SLN2, SQKV, SATTN, SFC1)
constexpr uint32_t CB_O16 = 7;     // bf16 out (POSTLN, MMNORM, PROJ)
constexpr uint32_t CB_O32 = 8;     // fp32 out (PATCH, SO, SFC2, norm stats, AVGPOOL)
constexpr uint32_t CB_X32 = 9;     // fp32 FPU operand (norm input)
constexpr uint32_t CB_SCR = 10;    // fp32 FPU operand (norm scratch)
constexpr uint32_t CB_R = 11;      // fp32 FPU operand (norm stats exchange)
constexpr uint32_t CB_Q = 12;      // bfp8 attn Q
constexpr uint32_t CB_KV = 13;     // bfp8 attn K|V ([d, t] K + [t, d] V)
constexpr uint32_t CB_SS = 14;     // bf16 attn scores / P (2 rows x 8 keys = 16 tiles)
constexpr uint32_t CB_M = 15;      // bf16 attn row max (4 chunks x 2 rows = 8 tiles)
constexpr uint32_t CB_OP = 16;     // bf16 attn O parts (4 chunks x 2 rows x 3 cols = 24 tiles)
constexpr uint32_t CB_PL = 17;     // fp32 UnpackToDestFp32 attn l parts (4 chunks x 2 rows = 8 tiles)
constexpr uint32_t CB_D = 18;      // bf16 col-0 merge weights (2 rows x 4 chunks = 8 tiles)
// Static CBs:
constexpr uint32_t CB_CONST = 19;  // bf16 resident constants (CST_N_VIS = 5)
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
constexpr uint32_t OD_CT = 7;
constexpr uint32_t OD_EPI = 8;
constexpr uint32_t OD_WBF16 = 9;
constexpr uint32_t OD_IN08 = 10;
constexpr uint32_t OD_OUT8 = 11;
constexpr uint32_t OD_WSLOTS = 12;
constexpr uint32_t OD_NITEMS = 13;
constexpr uint32_t OD_A = 14;
constexpr uint32_t OA_IN0 = 0;
constexpr uint32_t OA_W = 1;
constexpr uint32_t OA_S16 = 2;
constexpr uint32_t OA_S32 = 3;
constexpr uint32_t OA_PART = 4;
constexpr uint32_t OA_O8 = 5;
constexpr uint32_t OA_O16 = 6;
constexpr uint32_t OA_O32 = 7;
constexpr uint32_t OA_X32 = 8;
constexpr uint32_t OA_SCR = 9;
constexpr uint32_t OA_R = 10;
constexpr uint32_t OA_Q = 11;
constexpr uint32_t OA_KV = 12;
constexpr uint32_t OA_SS = 13;
constexpr uint32_t OA_M = 14;
constexpr uint32_t OA_OP = 15;
constexpr uint32_t OA_PL = 16;
constexpr uint32_t OA_D = 17;
constexpr uint32_t OA_N = 18;
constexpr uint32_t OD_N = OD_A + OA_N;  // 32

// ------------------------------------------------------------------ sync words
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_GO = 0;
constexpr uint32_t S_ARR = 1;
constexpr uint32_t S_NCDONE = 2;
constexpr uint32_t S_OPK = 3;
constexpr uint32_t S_W_VAL = 4;
constexpr uint32_t S_I_VAL = 5;
constexpr uint32_t S_NR0 = 6;
constexpr uint32_t S_NR1 = 7;
constexpr uint32_t S_KVX = 8;
constexpr uint32_t S_SRC_GO = 9;
constexpr uint32_t S_SRC_W = 10;
constexpr uint32_t S_SRC_I = 11;
constexpr uint32_t S_W_RDY0 = 16;   // 16..23
constexpr uint32_t S_I_RDY0 = 24;   // 24..35
constexpr uint32_t S_IV0 = 36;      // 36..43
constexpr uint32_t S_SHARE = 44;    // 44..95 (52 words for Op+Lay!)
constexpr uint32_t S_WORDS = 96;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_NUM_CAMS = 0;
constexpr uint32_t CT_EPS_S = 1;
constexpr uint32_t CT_INV_SD = 2;
constexpr uint32_t CT_INV_SD32 = 3;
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
constexpr uint32_t C_XN_S = 2;       // bf16 [BAT*1024, 1152] (POSTLN -> AVGPOOL)
constexpr uint32_t C_XN_S8 = 3;      // bfp8 [BAT*1024, 1152] (SLN1/SLN2 -> SQKV/SFC1)
constexpr uint32_t C_QKV_S = 4;      // bfp8 [BAT*1024, 4608]
constexpr uint32_t C_CTX_S = 5;      // bfp8 [BAT*1024, 1536]
constexpr uint32_t C_H_S = 6;        // bfp8 [BAT*1024, 4352]
constexpr uint32_t C_POOL_S = 7;     // fp32 [BAT*256, 1152]
constexpr uint32_t C_POOL_N = 8;     // bf16 [BAT*256, 1152]
constexpr uint32_t C_IMG_TILE = 9;   // bf16 [BAT*256, 2560]
constexpr uint32_t C_IMG_RM = 10;    // bf16 [NUM_CAMS*256, 2560] ROW_MAJOR
constexpr uint32_t C_POS = 11;
constexpr uint32_t C_SVEC = 12;
constexpr uint32_t C_POSTLN = 13;
constexpr uint32_t C_CONST = 14;
constexpr uint32_t C_WPATCH = 15;
constexpr uint32_t C_WPROJ = 16;
constexpr uint32_t C_WS0 = 17;       // 17..43: 27 SigLIP bfp8 arenas
constexpr uint32_t C_NOCX0 = 44;     // 44..44+NCOL-1
constexpr uint32_t C_N = 44 + NCOL;

// 96-core Attention mapping: 32 (cam, head) instances x 3 groups (each instance = ONE disjoint 1D 3-core rect!)
//   id = 0..29: row = id / 3 (0..9), cols = (id % 3)*3 .. +2 (horizontal 3-core rect on x=0..8, y=0..9)
//   id = 30   : col 9, rows 0..2 (vertical 3-core rect)
//   id = 31   : col 9, rows 3..5 (vertical 3-core rect)
//   cam = id >> 4, head = id & 15, g = 0..2 -> r0 = {0, 12, 22}, nr = {12, 10, 10}!
FORCE_INLINE bool s_attn_map(uint32_t x, uint32_t y, uint32_t num_cams, uint32_t& id, uint32_t& g) {
    if (x < 9) {
        id = y * 3u + (x / 3u);
        g = x % 3u;
    } else if (x == 9 && y < 6) {
        id = 30u + (y / 3u);
        g = y % 3u;
    } else {
        return false;
    }
    return id < num_cams * S_HEADS;
}
FORCE_INLINE uint32_t s_attn_r0(uint32_t g) { return (g == 0) ? 0u : ((g == 1) ? 12u : 22u); }
FORCE_INLINE uint32_t s_attn_nr(uint32_t g) { return (g == 0) ? 12u : 10u; }

constexpr uint32_t W_BUDGET = 229376;
constexpr uint32_t IN0_SLOTS = 3;

struct Op {
    uint32_t op, kind, what, layer;
    uint32_t mode, mt, nb, rpb, kt, np, ct, piece, wbf16, in0_8, out_8, epi;
    uint32_t items;
};

struct Lay {
    uint32_t in0, w, w_slots, s16, s32, part, o8, o16, o32;
    uint32_t x32, scr, r, q, kv, ss, m, op_, pl, d;
    uint32_t stage, end;
};

FORCE_INLINE uint32_t split_n(uint32_t total, uint32_t c) { return total / NCOL + (c < total % NCOL ? 1 : 0); }
FORCE_INLINE uint32_t split_0(uint32_t total, uint32_t c) {
    return c * (total / NCOL) + (c < total % NCOL ? c : total % NCOL);
}
FORCE_INLINE uint32_t mm_pairs(const Op& o, uint32_t x) { return split_n(o.np, x); }
FORCE_INLINE uint32_t mm_pair0(const Op& o, uint32_t x) { return split_0(o.np, x); }
FORCE_INLINE uint32_t mm_nq(const Op& o) { return o.kt / o.piece; }
FORCE_INLINE uint32_t mm_wtile(const Op& o) { return o.wbf16 ? dm05::T16 : dm05::T8; }
FORCE_INLINE uint32_t mm_page_tiles(const Op& o) { return o.ct * o.piece; }
FORCE_INLINE uint32_t mm_page_bytes(const Op& o) { return mm_page_tiles(o) * mm_wtile(o); }
FORCE_INLINE uint32_t op_bank_bytes(const Op& o) {
    return dm05::ceil_div(o.np * mm_nq(o), dm05::N_BANKS) * mm_page_bytes(o);
}

#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t NUM_CAMS = get_compile_time_arg_val(CT_NUM_CAMS);
constexpr uint32_t S_M_BAT = NUM_CAMS * S_M;
constexpr uint32_t S_POOL_BAT = NUM_CAMS * S_POOL_M;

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
    auto mm = [&](uint32_t mode, uint32_t mt, uint32_t nb, uint32_t kt, uint32_t np, uint32_t ct, uint32_t piece,
                  uint32_t wbf16, uint32_t in0_8, uint32_t out_8, uint32_t epi) {
        o.kind = K_MM;
        o.mode = mode;
        o.mt = mt;
        o.nb = nb;
        o.rpb = mt / nb;
        o.kt = kt;
        o.np = np;
        o.ct = ct;
        o.piece = piece;
        o.wbf16 = wbf16;
        o.in0_8 = in0_8;
        o.out_8 = out_8;
        o.epi = epi;
    };
    switch (what) {
        // ct=1, MM_R on ALL 27L SigLIP matmuls (including W_SFC2 -> 64 parallel DRAM readers, ZERO CB_PART!)
#ifdef DV_XN16
        case W_PATCH: mm(MM_R, S_M_BAT, S_R, S_KP, S_D, 1, S_PIECE_PAT, 1, 0, 0, E_POS); break;
        case W_SQKV: mm(MM_R, S_M_BAT, S_R, S_D, S_NQKV, 1, S_PIECE_36, 0, 0, 1, E_BIAS); break;
        case W_SO: mm(MM_R, S_M_BAT, S_R, S_DCTX, S_D, 1, S_PIECE_O, 0, 1, 0, E_RES_BIAS); break;
        case W_SFC1: mm(MM_R, S_M_BAT, S_R, S_D, S_I, 1, S_PIECE_36, 0, 0, 1, E_BIAS_GELU); break;
        case W_SFC2: mm(MM_R, S_M_BAT, S_R, S_I, S_D, 1, S_PIECE_FC2, 0, 1, 0, E_RES_BIAS); break;
        case W_PROJ: mm(MM_R, S_POOL_BAT, S_R, S_D, V_D / 2, 2, S_PIECE_36, 1, 0, 0, E_NONE); break;
        case W_SLN1:
        case W_SLN2:
            o.kind = K_NORM;
            o.out_8 = 0;
            o.items = S_M_BAT * NCG_S;
            break;
#else
        case W_PATCH: mm(MM_R, S_M_BAT, S_R, S_KP, S_D, 1, S_PIECE_PAT, 1, 0, 0, E_POS); break;
        case W_SQKV: mm(MM_R, S_M_BAT, S_R, S_D, S_NQKV, 1, S_PIECE_36, 0, 1, 1, E_BIAS); break;
        case W_SO: mm(MM_R, S_M_BAT, S_R, S_DCTX, S_D, 1, S_PIECE_O, 0, 1, 0, E_RES_BIAS); break;
        case W_SFC1: mm(MM_R, S_M_BAT, S_R, S_D, S_I, 1, S_PIECE_36, 0, 1, 1, E_BIAS_GELU); break;
        case W_SFC2: mm(MM_R, S_M_BAT, S_R, S_I, S_D, 1, S_PIECE_FC2, 0, 1, 0, E_RES_BIAS); break;
        case W_PROJ: mm(MM_R, S_POOL_BAT, S_R, S_D, V_D / 2, 2, S_PIECE_36, 1, 0, 0, E_NONE); break;
        case W_SLN1:
        case W_SLN2:
            o.kind = K_NORM;
            o.out_8 = 1;
            o.items = S_M_BAT * NCG_S;
            break;
#endif
        case W_POSTLN:
            o.kind = K_NORM;
            o.out_8 = 0;  // bf16 for W_AVGPOOL
            o.items = S_M_BAT * NCG_S;
            break;
        case W_SATTN:
            o.kind = K_ATTN;
            o.items = NUM_CAMS * S_HEADS * S_ATT_G;
            break;
        case W_AVGPOOL:
            o.kind = K_POOL;
            o.items = S_POOL_BAT * S_D;
            break;
        case W_MMNORM:
            o.kind = K_RMS;
            o.items = S_POOL_BAT * NCG_S;
            break;
        case W_UNTIL:
            o.kind = K_UNTIL;
            o.items = S_POOL_BAT * 4;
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
        const uint32_t rp = o.rpb, ct = o.ct, nt = ct * rp;
        const uint32_t in0_tb = o.in0_8 ? dm05::T8 : dm05::T16;
        const uint32_t pb = mm_page_bytes(o);
        const bool tight = (o.what == W_SFC2 && rp == 8);
        y.in0 = take(rp * o.kt * in0_tb);
        if (tight) {
            y.w_slots = 3u;
        } else {
            y.w_slots = W_BUDGET / pb;
            if (y.w_slots > 6) y.w_slots = 6;
            if (y.w_slots < 2) y.w_slots = 2;
        }
        y.w = take(y.w_slots * pb);
        const uint32_t mul = tight ? 1u : 2u;
        if (o.epi != E_NONE) {
            y.s16 = take((o.epi == E_POS ? 2 * nt : 4u) * dm05::T16);
        }
        if (o.epi == E_RES_BIAS) {
            y.s32 = take(mul * nt * dm05::T16);  // bf16 X_S residual!
        }
        if (o.out_8) {
            y.o8 = take(2 * nt * dm05::T8);
        } else {
            y.o16 = take(mul * nt * dm05::T16);  // bf16 X_S & IMG_TILE!
        }
        // Depth-8 trid staging on WF_Y (empty compute arena!)
        y.stage = 0;
        if (8 * pb > a) {
            a = 8 * pb;
        }
    } else if (o.kind == K_NORM) {
        y.x32 = take(2 * S_NORM_K * dm05::T16);  // double-buffered bf16 X_S in CB_IN0!
        if (o.out_8) {
            y.o8 = take(S_NORM_K * dm05::T8);
        } else {
            y.o16 = take(S_NORM_K * dm05::T16);
        }
        y.scr = take(2 * dm05::T32);
        y.r = take(2 * 2 * NCG_S * dm05::T32);  // 2 rounds x 3 groups x 2 stats tiles
        y.o32 = take(2 * dm05::T32);
        if (o.what == W_POSTLN) {
            y.s16 = take(2 * 2 * S_NORM_K * dm05::T16);  // double-buffered 24 tiles
        }
    } else if (o.kind == K_RMS) {
        y.x32 = take(S_NORM_K * dm05::T32);
        y.o16 = take(S_NORM_K * dm05::T16);
        y.scr = take(2 * dm05::T32);
        y.r = take(NCG_S * dm05::T32);
        y.o32 = take(1 * dm05::T32);
    } else if (o.kind == K_ATTN) {
        y.q = take(12 * S_HD * dm05::T8);        // up to 12 query rows x 3 cols bfp8
        y.kv = take(2 * S_M * S_HD * dm05::T8);  // [d, t] K + [t, d] V bfp8 (209 KB!)
        y.ss = take(4 * S_M * dm05::T16);        // 4 rows x 32 keys S = Q@K^T bf16 (TRISC2->TRISC0)
        y.d = take(4 * S_M * dm05::T16);         // 4 rows x 32 keys P = exp(S-m) bf16 (TRISC2->TRISC0, zero stall!)
        y.m = take(4 * dm05::T16);               // 4 row maxima / inv_l bf16 (TRISC2->TRISC0)
        y.op_ = take(4 * S_HD * dm05::T16);      // 4 rows x 3 cols O bf16 (TRISC2->TRISC0)
        y.o8 = take(4 * S_HD * dm05::T8);        // double-buffered 2x(2x3) bfp8 output (TRISC2->BRISC)
    } else if (o.kind == K_POOL) {
        y.in0 = take(4 * dm05::T16);
        y.o32 = take(2 * dm05::T32);
    } else if (o.kind == K_UNTIL) {
        y.stage = take(20 * dm05::T16 + 32 * 1280);
    }
    y.end = a;
    return y;
}
#endif

}  // namespace dv
