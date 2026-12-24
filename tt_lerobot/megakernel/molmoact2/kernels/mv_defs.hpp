// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (MOLMO_VISION) persistent megakernel — 2-Camera Batched Roofline Overhaul:
//   - Batches 2 cameras in ONE pass (184 ops vs 368; streams ALL 25L SigLIP + Adapter weights ONCE!)
//   - bfp8 Adapter weights (W_PQ, W_PKV, W_PO, W_PROJ_GU, W_PROJ_W2) + bfp8 XN_S, QKV_S, CTX_S, H_S, P_H!
//   - 100% MM_R across ALL 10 matmuls (including W_SFC2 & W_PROJ_W2 -> ZERO MM_S, ZERO CB_PART!)
//   - ct=1, rp=6 SigLIP matmuls (nsub=1, zero weight re-unpack, better 11-col load balance!)
//   - 96-core 1-round NCG_S=2 LayerNorm + 96-core (16x6) 2-Row Blocked bfp8 SigLIP Attention (fused P@V + P@ONES!)
//   - Depth-4 trid feed_w + ROW_MOP k_steps + LoFi MLP + LREG-hoisted fast_gelu / fast_silu / fast_rsqrt / fast_recip!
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
constexpr uint32_t WF_Y = 9;      // Row 9 weight feeders (HUB at (NCOL-1, 9) runs in op_end after feed_w!)
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ SigLIP-1152 (25L) constants (tiles)
constexpr uint32_t S_M_VALID = 23;   // ceil(729 / 32) = 23 valid row tiles (tile 22 has 25 valid rows)
constexpr uint32_t S_M = 24;         // per camera (8 bands * 3 rows/band)
constexpr uint32_t S_R = 8;
constexpr uint32_t S_KP = 19;        // 588 padded to 608 / 32
constexpr uint32_t S_D = 36;         // 1152 / 32
constexpr uint32_t S_HEADS = 16;
constexpr uint32_t S_HD = 3;         // 72 padded to 96 / 32
constexpr uint32_t S_DCTX = 48;      // 16 * 3
constexpr uint32_t S_NQKV = 144;     // 3 * 48
constexpr uint32_t S_I = 136;        // 4304 padded to 4352 / 32
constexpr uint32_t S_L = 25;         // layers 0..24
constexpr uint32_t S_L_EARLY = 18;   // -9 out of 27
constexpr uint32_t NCG_S = 2;        // 36 / 2 = 18 tiles/group -> 48*2 = 96 <= 110 (1 SINGLE ROUND for 2 cams!)
constexpr uint32_t S_NORM_K = 18;
constexpr uint32_t S_ATT_G = 6;      // 16 heads x 6 groups = 96 cores (4 query rows/core = 1.5x faster!)
constexpr uint32_t S_ATT_QR = 4;     // 24 / 6 = 4 query row tiles/core (2 blocks x 2 rows!)

// ------------------------------------------------------------------ Adapter (Pool2D + SwiGLU Projector) constants
constexpr uint32_t P_M = 7;          // per camera: ceil(196 / 32) = 7 row tiles
constexpr uint32_t P_SLOTS = 4;      // 2x2 pooling
constexpr uint32_t P_POOL_MT = 28;   // per camera: 4 * 7 row tiles
constexpr uint32_t P_IN_D = 72;      // 2 * 36 (2304)
constexpr uint32_t P_PROJ_I = 304;   // 9728 / 32
constexpr uint32_t V_D = 80;         // 2560 / 32

constexpr uint32_t S_PIECE_PAT = 19;
constexpr uint32_t S_PIECE_36 = 12;
constexpr uint32_t S_PIECE_O = 16;
constexpr uint32_t S_PIECE_FC2 = 17;  // 136 / 17 = 8 <= NCOL (100% MM_R!)
constexpr uint32_t P_PIECE_72 = 12;
constexpr uint32_t P_PIECE_W2 = 38;   // 304 / 38 = 8 <= NCOL (100% MM_R!)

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

// ------------------------------------------------------------------ op sequence (per camera batch)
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
constexpr uint32_t W_PROJ_W2B = 16;  // cam 1 of 2-cam batch (keeps bf16 C_P_H in MM_R with rpb=1!)
constexpr uint32_t W_UNTIL = 17;

constexpr uint32_t OPS_PER_LAYER = 7;
constexpr uint32_t OP_S0 = 1;
constexpr uint32_t OP_POOL_REPACK = OP_S0 + S_L * OPS_PER_LAYER;  // 176
constexpr uint32_t OP_PQ = OP_POOL_REPACK + 1;                    // 177
constexpr uint32_t OP_PKV = OP_PQ + 1;                            // 178
constexpr uint32_t OP_PATTN = OP_PKV + 1;                         // 179
constexpr uint32_t OP_PO = OP_PATTN + 1;                          // 180
constexpr uint32_t OP_PROJ_GU = OP_PO + 1;                        // 181
constexpr uint32_t OP_PROJ_W2 = OP_PROJ_GU + 1;                   // 182
constexpr uint32_t OP_PROJ_W2B = OP_PROJ_W2 + 1;                  // 183
constexpr uint32_t OP_UNTIL = OP_PROJ_W2B + 1;                    // 184
constexpr uint32_t N_OPS_CAM = OP_UNTIL + 1;                      // 185

constexpr uint32_t E_NONE = 0;
constexpr uint32_t E_POS = 1;
constexpr uint32_t E_BIAS = 2;
constexpr uint32_t E_BIAS_GELU = 3;
constexpr uint32_t E_RES_BIAS = 4;
constexpr uint32_t E_SWIGLU = 5;

// ------------------------------------------------------------------ circular buffers (0..25)
constexpr uint32_t CB_IN0 = 0;     // bf16 in0 (PatchEmbed + Adapter Pool2D/GU)
constexpr uint32_t CB_IN08 = 1;    // bfp8 in0 (SigLIP SQKV/SO/SFC1/SFC2 + W_PROJ_W2!)
constexpr uint32_t CB_W8 = 2;      // bfp8 weights (25L SigLIP + Adapter!)
constexpr uint32_t CB_W16 = 3;     // bf16 weights (PatchEmbed)
constexpr uint32_t CB_S16 = 4;     // bf16 side (pos / bias / pool_invcnt / pool_mask)
constexpr uint32_t CB_RES16 = 5;   // bf16 residual side (C_X_S!)
constexpr uint32_t CB_O16 = 6;     // bf16 out (PATCH, SO, SFC2, Adapter PQ/PKV/PO/PROJ_W2/PATTN/REPACK)
constexpr uint32_t CB_O8 = 7;      // bfp8 out (SLN1/2, SQKV, SATTN, SFC1)
constexpr uint32_t CB_O32 = 8;     // fp32 out (NORM stats)
constexpr uint32_t CB_X16 = 9;     // bf16 norm input (FPU operand)
constexpr uint32_t CB_SCR = 10;    // fp32 norm/pattn scratch (FPU operand)
constexpr uint32_t CB_R = 11;      // fp32 norm stats exchange (FPU operand)
constexpr uint32_t CB_Q = 12;      // bf16 pattn Q
constexpr uint32_t CB_Q8 = 13;     // bfp8 sattn Q
constexpr uint32_t CB_KV = 14;     // bf16 pattn K|V
constexpr uint32_t CB_KV8 = 15;    // bfp8 sattn K|V
constexpr uint32_t CB_SS = 16;     // bf16 sattn scores / P
constexpr uint32_t CB_M = 17;      // bf16 sattn row max
constexpr uint32_t CB_OP = 18;     // bf16 sattn chunk O parts
constexpr uint32_t CB_PL = 19;     // fp32 sattn chunk l parts (UnpackToDestFp32)
constexpr uint32_t CB_D = 20;      // bf16 sattn col-0 merge weights
constexpr uint32_t CB_D32 = 21;    // fp32 pattn softmax weights (FPU operand)
// Static CBs (never re-pointed):
constexpr uint32_t CB_CONST = 22;  // bf16 resident constants (CST_N_VIS = 4 tiles)
constexpr uint32_t CB_SYNC = 23;   // raw sync words
constexpr uint32_t CB_OPD = 24;    // raw op descriptors NCRISC -> TRISC
constexpr uint32_t CB_ARENA = 25;  // raw contiguous L1 arena
constexpr uint32_t N_CBS = 26;

constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_WHAT = 1;
constexpr uint32_t OD_RPB = 2;
constexpr uint32_t OD_KT = 3;
constexpr uint32_t OD_PIECE = 4;
constexpr uint32_t OD_NP = 5;
constexpr uint32_t OD_CT = 6;
constexpr uint32_t OD_EPI = 7;
constexpr uint32_t OD_WBF16 = 8;
constexpr uint32_t OD_IN08 = 9;
constexpr uint32_t OD_OUT8 = 10;
constexpr uint32_t OD_WSLOTS = 11;
constexpr uint32_t OD_NITEMS = 12;
constexpr uint32_t OD_A = 13;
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
constexpr uint32_t OA_PL = 14;
constexpr uint32_t OA_D = 15;
constexpr uint32_t OA_N = 16;
constexpr uint32_t OD_N = OD_A + OA_N;  // 29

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
constexpr uint32_t S_W_RDY0 = 16;   // 16..23 (max NB = 8)
constexpr uint32_t S_IV0 = 28;      // 28..35 (max nq = 8)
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
constexpr uint32_t C_IM2COL = 0;     // bf16 [NUM_CAMS*768, 608] TILE
constexpr uint32_t C_X_S = 1;        // fp32 [BAT*768, 1152] TILE
constexpr uint32_t C_X_L18 = 2;      // fp32 [BAT*768, 1152] TILE
constexpr uint32_t C_XN_S = 3;       // bfp8 [BAT*768, 1152] TILE
constexpr uint32_t C_QKV_S = 4;      // bfp8 [BAT*768, 4608] TILE
constexpr uint32_t C_CTX_S = 5;      // bfp8 [BAT*768, 1536] TILE
constexpr uint32_t C_H_S = 6;        // bfp8 [BAT*768, 4352] TILE
constexpr uint32_t C_X_POOL = 7;     // bf16 [BAT*896, 2304] TILE
constexpr uint32_t C_Q_IN = 8;       // bf16 [BAT*224, 2304] TILE
constexpr uint32_t C_P_Q = 9;        // bf16 [BAT*224, 1536] TILE
constexpr uint32_t C_P_KV = 10;      // bf16 [BAT*896, 3072] TILE
constexpr uint32_t C_P_CTX = 11;     // bf16 [BAT*224, 1536] TILE
constexpr uint32_t C_P_OUT = 12;     // bf16 [BAT*224, 1152] TILE
constexpr uint32_t C_P_H = 13;       // bfp8 [BAT*224, 9728] TILE
constexpr uint32_t C_IMG_TILE = 14;  // bf16 [BAT*224, 2560] TILE
constexpr uint32_t C_IMG_RM = 15;    // bf16 [NUM_CAMS*196, 2560] ROW_MAJOR
constexpr uint32_t C_POS = 16;       // bf16 [768, 1152] TILE
constexpr uint32_t C_SVEC = 17;      // bf16 [25 * 352 * 32, 32] TILE
constexpr uint32_t C_AVEC = 18;      // bf16 [260 * 32, 32] TILE
constexpr uint32_t C_PINVCNT = 19;   // bf16 [7 * 32, 32] TILE
constexpr uint32_t C_PMASK = 20;     // bf16 [7 * 4 * 32, 32] TILE
constexpr uint32_t C_CONST = 21;     // bf16 [32, 4*32] TILE
constexpr uint32_t C_WPATCH = 22;    // bf16 8-bank arena
constexpr uint32_t C_WPQ = 23;       // bfp8 8-bank arena
constexpr uint32_t C_WPKV = 24;      // bfp8 8-bank arena
constexpr uint32_t C_WPO = 25;       // bfp8 8-bank arena
constexpr uint32_t C_WPGU = 26;      // bfp8 8-bank arena
constexpr uint32_t C_WPW2 = 27;      // bfp8 8-bank arena
constexpr uint32_t C_WS0 = 28;       // 28..52: 25 SigLIP layer bfp8 8-bank arenas
constexpr uint32_t C_NOCX0 = 53;     // 53..53+NCOL-1
constexpr uint32_t C_N = 53 + NCOL;

// 96-core SigLIP Attention mapping (16 heads x 6 groups = 96 cores, ALL 16 rectangles 100% DISJOINT!):
//   h = 0..9  : horizontal 6-core row (x = 0..5, y = h), g = x
//   h = 10..14: vertical   6-core col (x = 6 + (h - 10), y = 0..5), g = y
//   h = 15    : 2x3 rectangle         (x = 6..7, y = 6..8), g = (y - 6) * 2 + (x - 6)
FORCE_INLINE bool s_attn_map(uint32_t x, uint32_t y, uint32_t& h, uint32_t& g) {
    if (x < 6) {
        h = y;
        g = x;
        return true;
    }
    if (x <= 10 && y < 6) {
        h = 10 + (x - 6);
        g = y;
        return true;
    }
    if ((x == 6 || x == 7) && (y >= 6 && y <= 8)) {
        h = 15;
        g = (y - 6) * 2 + (x - 6);
        return true;
    }
    return false;
}

constexpr uint32_t W_BUDGET = 229376;

struct Op {
    uint32_t op, kind, what, layer;
    uint32_t mt, nb, rpb, kt, np, ct, piece, wbf16, in0_8, out_8, epi;
    uint32_t items;
};

struct Lay {
    uint32_t in0, in0_bytes, w, w_slots, s16, s32, o16, o32;
    uint32_t x32, scr, r, q, kv, ss, m, op_, pl, d;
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
FORCE_INLINE uint32_t mm_page_tiles(const Op& o) { return o.ct * o.piece; }
FORCE_INLINE uint32_t mm_page_bytes(const Op& o) { return mm_page_tiles(o) * mm_wtile(o); }
FORCE_INLINE uint32_t op_bank_bytes(const Op& o) {
    return molmo::ceil_div(o.np * mm_nq(o), molmo::N_BANKS) * mm_page_bytes(o);
}

FORCE_INLINE bool mm_out_is32(uint32_t what) {
    return (what == W_PATCH || what == W_SO || what == W_SFC2);
}

#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t NUM_CAMS = get_compile_time_arg_val(CT_NUM_CAMS);
constexpr uint32_t BAT_CAMS = (NUM_CAMS == 2) ? 2u : 1u;
constexpr uint32_t N_GROUPS = NUM_CAMS / BAT_CAMS;
constexpr uint32_t S_M_BAT = BAT_CAMS * S_M;
constexpr uint32_t P_M_BAT = BAT_CAMS * P_M;
constexpr uint32_t P_POOL_MT_BAT = BAT_CAMS * P_POOL_MT;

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
    } else if (op == OP_PROJ_W2B) {
        what = (BAT_CAMS == 2) ? W_PROJ_W2B : 0u;
    } else if (op == OP_UNTIL) {
        what = W_UNTIL;
    }
    o.what = what;
    o.layer = layer;
    auto mm = [&](uint32_t mt, uint32_t nb, uint32_t kt, uint32_t np, uint32_t ct, uint32_t piece,
                  uint32_t wbf16, uint32_t in0_8, uint32_t out_8, uint32_t epi) {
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
        o.out_8 = out_8;
        o.epi = epi;
    };
    switch (what) {
        // SigLIP: ct=1, rp=6 (BAT=2) or rp=3 (BAT=1) -> ct*rp <= 6 <= 8 (nsub=1, 100% MM_R!)
        case W_PATCH:   mm(S_M_BAT, S_R, S_KP, S_D, 1, S_PIECE_PAT, 1, 0, 0, E_POS); break;
        case W_SQKV:    mm(S_M_BAT, S_R, S_D, S_NQKV, 1, S_PIECE_36, 0, 1, 1, E_BIAS); break;
        case W_SO:      mm(S_M_BAT, S_R, S_DCTX, S_D, 1, S_PIECE_O, 0, 1, 0, E_RES_BIAS); break;
        case W_SFC1:    mm(S_M_BAT, S_R, S_D, S_I, 1, S_PIECE_36, 0, 1, 1, E_BIAS_GELU); break;
        case W_SFC2:    mm(S_M_BAT, S_R, S_I, S_D, 1, S_PIECE_FC2, 0, 1, 0, E_RES_BIAS); break;
        // Adapter: bfp8 weights, 100% MM_R! W_PKV uses NB=8 (rp=7) for BAT=2, NB=7 (rp=4) for BAT=1!
        case W_PQ:      mm(P_M_BAT, P_M, P_IN_D, S_DCTX / 2, 2, P_PIECE_72, 0, 0, 0, E_BIAS); break;
        case W_PKV:     mm(P_POOL_MT_BAT, (BAT_CAMS == 2) ? 8u : P_M, P_IN_D, 2 * S_DCTX, 1, P_PIECE_72, 0, 0, 0, E_BIAS); break;
        case W_PO:      mm(P_M_BAT, P_M, S_DCTX, S_D / 2, 2, S_PIECE_O, 0, 0, 0, E_BIAS); break;
        case W_PROJ_GU:  mm(P_M_BAT, P_M, S_D, P_PROJ_I, 2, S_PIECE_36, 0, 0, 0, E_SWIGLU); break;
        case W_PROJ_W2:  mm(P_M, P_M, P_PROJ_I, V_D / 2, 2, P_PIECE_W2, 0, 0, 0, E_BIAS); break;
        case W_PROJ_W2B: mm(P_M, P_M, P_PROJ_I, V_D / 2, 2, P_PIECE_W2, 0, 0, 0, E_BIAS); break;
        case W_SLN1:
        case W_SLN2:
            o.kind = K_NORM;
            o.items = S_M_BAT * NCG_S;  // 96 (BAT=2) or 48 (BAT=1) <= 110 (1 SINGLE ROUND!)
            break;
        case W_SATTN:
            o.kind = K_ATTN;
            o.items = S_HEADS * S_ATT_G;  // 96
            break;
        case W_POOL_REPACK:
            o.kind = K_POOL_REPACK;
            o.items = P_IN_D;  // 72 cores loop bc=0..BAT_CAMS-1
            break;
        case W_PATTN:
            o.kind = K_PATTN;
            o.items = P_M_BAT * S_HEADS;  // 224 (BAT=2) or 112 (BAT=1)
            break;
        case W_UNTIL:
            o.kind = K_UNTIL;
            o.items = P_M_BAT * 4;  // 56 (BAT=2) or 28 (BAT=1)
            break;
        default: o.kind = K_NOP; break;
    }
    return o;
}

MO_OS uint32_t mm_arena_off(const Op& o) {
    if (o.what == W_PATCH || o.what == W_PQ || o.what == W_PKV || o.what == W_PO ||
        o.what == W_PROJ_GU || o.what == W_PROJ_W2 || o.what == W_PROJ_W2B) {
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
        const uint32_t rp = o.rpb, ct = o.ct, nt = ct * rp;
        const uint32_t in0_tb = o.in0_8 ? molmo::T8 : molmo::T16;
        y.in0_bytes = rp * o.kt * in0_tb;
        y.in0 = take(y.in0_bytes);
        const uint32_t pb = mm_page_bytes(o);
        if (o.what == W_PROJ_W2 || o.what == W_PROJ_W2B) {
            y.w_slots = 3;
        } else if (o.what == W_SFC2 || o.what == W_PKV) {
            y.w_slots = 4;
        } else {
            y.w_slots = W_BUDGET / pb;
            if (y.w_slots > 6) y.w_slots = 6;
            if (y.w_slots < 2) y.w_slots = 2;
        }
        y.w = take(y.w_slots * pb);
        if (o.epi != E_NONE && o.epi != E_SWIGLU) {
            const uint32_t s16_cap = (o.epi == E_POS) ? (2 * nt) : (4 * ct);
            y.s16 = take(s16_cap * molmo::T16);
        }
        if (o.epi == E_RES_BIAS) {
            y.s32 = take(2 * nt * molmo::T16);
        }
        if (o.out_8) {
            y.o16 = take(2 * nt * molmo::T8);
        } else {
            y.o16 = take(2 * nt * molmo::T16);
        }
        // Weight feeder core (x, WF_Y) has empty arena -> depth-8 trid staging at offset 0
        y.stage = 0;
        y.stage_bytes = pb;
        if (8 * pb > a) {
            a = 8 * pb;
        }
    } else if (o.kind == K_NORM) {
        y.x32 = take(S_NORM_K * molmo::T16);
        y.o16 = take(S_NORM_K * molmo::T8);
        y.scr = take(2 * molmo::T32);
        y.r = take(2 * NCG_S * molmo::T32);
        y.o32 = take(2 * molmo::T32);
    } else if (o.kind == K_ATTN) {
        // Double-buffered BAT_CAMS bfp8 Q/KV + 4-row blocked FlashAttention buffers!
        y.q = take(BAT_CAMS * S_ATT_QR * S_HD * molmo::T8);
        y.kv = take(BAT_CAMS * 2 * S_M * S_HD * molmo::T8);
        y.ss = take(4 * 8 * molmo::T16);
        y.m = take(3 * 4 * molmo::T16);
        y.op_ = take(3 * 4 * S_HD * molmo::T16);
        y.pl = take(3 * 4 * molmo::T32);
        y.d = take(4 * 3 * molmo::T16);
        y.o16 = take(2 * 2 * S_HD * molmo::T8);
    } else if (o.kind == K_POOL_REPACK) {
        y.stage = take(S_M_VALID * molmo::T16);
        y.in0 = take(P_POOL_MT * molmo::T16);
        y.s16 = take(P_M * molmo::T16);
        y.o16 = take(P_M * molmo::T16);
    } else if (o.kind == K_PATTN) {
        y.q = take(S_HD * molmo::T16);
        y.kv = take(2 * P_SLOTS * S_HD * molmo::T16);
        y.s16 = take(P_SLOTS * molmo::T16);
        y.scr = take(P_SLOTS * molmo::T32);
        y.d = take(P_SLOTS * molmo::T32);
        y.o16 = take(S_HD * molmo::T16);
    } else if (o.kind == K_UNTIL) {
        y.stage = take(20 * molmo::T16 + 32 * 1280);
    }
    y.end = a;
    return y;
}
#endif

}  // namespace mv
