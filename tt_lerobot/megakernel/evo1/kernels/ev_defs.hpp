// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (EVO_VISION) persistent megakernel — Batched Multi-Cam + Unfused W_VFC2 + bfp8 H_S:
//   - Batches ALL NUM_CAMS cameras in ONE persistent pass (2x fewer weight reads & 2.28x fewer barriers!)
//   - Unfuses W_VFC2A/B into ONE 4-quarter K-streamed W_VFC2 op with bfp8 H_S (zero redundant fp32 RMW!)
//   - PIECE_32 = 8 (4 distributed in0 readers/row = 36 cores!), bfp8 projector weights
//   - 2-cam W_VATTN: 32 heads x 3 contiguous adjacent groups (96 cores, 11 rows/core, 1-2 hop locality!)
//   - Zero-exchange 66-core W_VLN1/2 (NCG_V = 1 for NUM_CAMS >= 2)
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
constexpr uint32_t V_NB = 9;       // y = 0..8 compute bands
constexpr uint32_t V_RPB = 4;      // rows per band PER CAMERA (sub-block = 4 rows = 8 DST tiles)
constexpr uint32_t V_M = 33;       // valid row tiles PER CAMERA (rows 0..1023 patches, 1024 CLS)
constexpr uint32_t V_PK = 20;      // patch K padded 588 -> 640 (5 * 4)
constexpr uint32_t V_D = 32;       // hidden 1024
constexpr uint32_t V_NQKV = 96;    // 3 * 32
constexpr uint32_t V_I = 128;      // MLP 4096
constexpr uint32_t V_IQ = 32;      // quarter MLP (1024) for 4-quarter K-streamed W_VFC2
constexpr uint32_t V_HEADS = 16;
constexpr uint32_t V_HD = 2;       // head_dim 64
constexpr uint32_t V_L = 24;
constexpr uint32_t V_SHUF_M = 8;   // 256 tokens per camera after 2x2 shuffle
constexpr uint32_t V_SHUF_K = 128; // 4096 channels
constexpr uint32_t P_D = 28;       // Qwen2 hidden 896

// K pieces (all <= NCOL = 11):
constexpr uint32_t PIECE_PAT = 4;   // 20 / 4 = 5
constexpr uint32_t PIECE_32 = 8;    // 32 / 8 = 4 (4 in0 readers/row = 36 cores!)
constexpr uint32_t PIECE_128 = 16;  // 128 / 16 = 8
constexpr uint32_t PIECE_28 = 7;    // 28 / 7 = 4

// Per-layer bias offsets in VVEC (bf16 row-broadcast tiles): layer * VV_N + ...
constexpr uint32_t VV_BQKV = 0;     // 96
constexpr uint32_t VV_BO = 96;      // 32
constexpr uint32_t VV_BFC1 = 128;   // 128
constexpr uint32_t VV_BFC2 = 256;   // 32
constexpr uint32_t VV_N = 288;

// ------------------------------------------------------------------ op sequence (ONE batched pass over ALL cameras!)
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_MM = 1;
constexpr uint32_t K_NORM = 2;
constexpr uint32_t K_ATTN = 3;
constexpr uint32_t K_SHUF = 4;

constexpr uint32_t MM_R = 0;  // resident in0 band (multi-cam sub-blocks of 4 rows)
constexpr uint32_t MM_S = 1;  // 4-quarter K-streamed bfp8 in0 (W_VFC2)

constexpr uint32_t W_PATCH = 1;
constexpr uint32_t W_VLN1 = 2;
constexpr uint32_t W_VQKV = 3;
constexpr uint32_t W_VATTN = 4;
constexpr uint32_t W_VO = 5;
constexpr uint32_t W_VLN2 = 6;
constexpr uint32_t W_VFC1 = 7;
constexpr uint32_t W_VFC2 = 8;
constexpr uint32_t W_PSHUF = 9;
constexpr uint32_t W_PROJ_LN = 10;
constexpr uint32_t W_PROJ1 = 11;
constexpr uint32_t W_PROJ2 = 12;

constexpr uint32_t OPS_PER_LAYER = 7;
constexpr uint32_t OP_V0 = 1;
constexpr uint32_t OP_PSHUF = OP_V0 + V_L * OPS_PER_LAYER;  // 169
constexpr uint32_t OP_PROJL = OP_PSHUF + 1;                 // 170
constexpr uint32_t OP_PROJ1 = OP_PROJL + 1;                 // 171
constexpr uint32_t OP_PROJ2 = OP_PROJ1 + 1;                 // 172
constexpr uint32_t N_OPS = OP_PROJ2 + 1;                    // 173 (down from 394!)

// Epilogues
constexpr uint32_t E_POS = 1;
constexpr uint32_t E_BIAS = 2;
constexpr uint32_t E_BIAS_GELU = 3;
constexpr uint32_t E_RES_BIAS = 4;

// ------------------------------------------------------------------ circular buffers (0..24)
constexpr uint32_t CB_IN0 = 0;     // bf16 in0
constexpr uint32_t CB_W8 = 1;      // bfp8 weights
constexpr uint32_t CB_W16 = 2;     // bf16 weights (PatchEmbed)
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
constexpr uint32_t CB_ARENA = 21;  // raw contiguous L1 arena (960 KB)
constexpr uint32_t CB_IN08 = 22;   // bfp8 in0 (W_VFC2)
constexpr uint32_t CB_O8 = 23;     // bfp8 out (W_VFC1)
constexpr uint32_t CB_PART = 24;   // fp32 partials (W_VFC2, UnpackToDestFp32)
constexpr uint32_t N_CBS = 25;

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
constexpr uint32_t OD_ARG0 = 11;   // K_NORM: ncg; K_ATTN: nr; K_MM(S): in0_slots
constexpr uint32_t OD_ARG1 = 12;   // K_NORM: tiles_per_core; K_MM(S): n_kb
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
constexpr uint32_t OA_PM = 14;
constexpr uint32_t OA_PL = 15;
constexpr uint32_t OA_D = 16;
constexpr uint32_t OA_PART = 17;
constexpr uint32_t OA_N = 18;
constexpr uint32_t OD_N = OD_A + OA_N;  // 31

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
constexpr uint32_t S_I_RDY = 10;
constexpr uint32_t S_I_GO = 11;
constexpr uint32_t S_SRC_IG = 12;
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
constexpr uint32_t C_X_S = 1;      // fp32 [NUM_CAMS * 33 * 32, 1024]
constexpr uint32_t C_XN_S = 2;     // bf16 [NUM_CAMS * 33 * 32, 1024]
constexpr uint32_t C_QKV_S = 3;    // bf16 [NUM_CAMS * 33 * 32, 3072]
constexpr uint32_t C_CTX_S = 4;    // bf16 [NUM_CAMS * 33 * 32, 1024]
constexpr uint32_t C_H_S = 5;      // bfp8 [NUM_CAMS * 33 * 32, 4096]
constexpr uint32_t C_SHUF_S = 6;   // fp32 [NUM_CAMS * 256, 4096]
constexpr uint32_t C_SHUF_N = 7;   // bf16 [NUM_CAMS * 256, 4096]
constexpr uint32_t C_P1_S = 8;     // bf16 [NUM_CAMS * 256, 896]
constexpr uint32_t C_VIS_OUT = 9;  // bf16 [NUM_CAMS * 256, 896]
constexpr uint32_t C_POS = 10;     // bf16 [33 * 32, 1024]
constexpr uint32_t C_VVEC = 11;    // bf16 [24 * 288 * 32, 32]
constexpr uint32_t C_BPROJ1 = 12;  // bf16 [28 * 32, 32]
constexpr uint32_t C_BPROJ2 = 13;  // bf16 [28 * 32, 32]
constexpr uint32_t C_CONST = 14;   // bf16 [32, 128] (4 tiles)
constexpr uint32_t C_WPATCH = 15;  // bf16 8-bank arena
constexpr uint32_t C_WPROJ1 = 16;  // bfp8 8-bank arena
constexpr uint32_t C_WPROJ2 = 17;  // bfp8 8-bank arena
constexpr uint32_t C_WV0 = 18;     // 18..41: 24 InternViT layer bfp8 8-bank arenas
constexpr uint32_t C_NOCX0 = 42;   // 42..42+NCOL-1
constexpr uint32_t C_N = 42 + NCOL;

constexpr uint32_t NUM_CAMS_CT = get_compile_time_arg_val(CT_NUM_CAMS);
constexpr uint32_t V_ATT_G = 6u / NUM_CAMS_CT;  // 6 (1 cam), 3 (2 cams), 2 (3 cams) -> ALWAYS 96 cores!
constexpr uint32_t NCG_V = (NUM_CAMS_CT == 1u) ? 2u : 1u;  // 1 group (ZERO peer exchange!) for 2 & 3 cams!
constexpr uint32_t NCG_P = (NUM_CAMS_CT == 1u) ? 8u : 4u;  // 64 cores (1 or 2 cams), 96 cores (3 cams)

// Contiguous adjacent core map for 2-cam W_VATTN (32 heads x 3 peers, 1-2 hops apart!)
FORCE_INLINE bool vattn_core_info(uint32_t x, uint32_t y, uint32_t lin, uint32_t& cam, uint32_t& h, uint32_t& g) {
    if constexpr (NUM_CAMS_CT == 2u) {
        uint32_t hh;
        if (x < 9u) {
            hh = y * 3u + (x / 3u);
            g = x % 3u;
        } else if (x == 9u && y < 6u) {
            hh = 30u + (y / 3u);
            g = y % 3u;
        } else {
            return false;
        }
        cam = hh / V_HEADS;
        h = hh % V_HEADS;
        return true;
    } else {
        if (lin >= NUM_CAMS_CT * V_HEADS * V_ATT_G) {
            return false;
        }
        const uint32_t hh = lin / V_ATT_G;
        g = lin % V_ATT_G;
        cam = hh / V_HEADS;
        h = hh % V_HEADS;
        return true;
    }
}

FORCE_INLINE void vattn_peer_xy(uint32_t cam, uint32_t h, uint32_t pg, uint32_t& px, uint32_t& py) {
    const uint32_t hh = cam * V_HEADS + h;
    if constexpr (NUM_CAMS_CT == 2u) {
        if (hh < 30u) {
            py = hh / 3u;
            px = (hh % 3u) * 3u + pg;
        } else {
            px = 9u;
            py = (hh - 30u) * 3u + pg;
        }
    } else {
        const uint32_t pl = hh * V_ATT_G + pg;
        px = pl % NCOL;
        py = pl / NCOL;
    }
}

FORCE_INLINE void vattn_row_range(uint32_t g, uint32_t& r0, uint32_t& nr) {
    if constexpr (NUM_CAMS_CT == 2u) {
        r0 = g * 11u;
        nr = 11u;  // 11 + 11 + 11 = 33 (perfect 1.00x load balance!)
    } else if constexpr (NUM_CAMS_CT == 1u) {
        r0 = g * 6u;
        nr = (g < 5u) ? 6u : 3u;
    } else {
        r0 = g * 17u;
        nr = (g == 0u) ? 17u : 16u;
    }
}

struct Op {
    uint32_t op, kind, what, mode, layer;
    uint32_t nb, rpb, kt, n_kb, np, piece, wbf16, epi;
    uint32_t items;
};

struct Lay {
    uint32_t in0, in0_slots, w, w_slots, s16, s32, o16, o32, part;
    uint32_t x32, scr, r, q, kv, ss, m, op_, pm, pl, d;
    uint32_t stage, stage_bytes, end;
};

FORCE_INLINE uint32_t split_n(uint32_t total, uint32_t c) { return total / NCOL + (c < total % NCOL ? 1 : 0); }
FORCE_INLINE uint32_t split_0(uint32_t total, uint32_t c) {
    return c * (total / NCOL) + (c < total % NCOL ? c : total % NCOL);
}
FORCE_INLINE bool mm_is_col1(uint32_t what) { return (NUM_CAMS_CT <= 2u) && (what == W_VO || what == W_VFC2); }
FORCE_INLINE uint32_t mm_ct(uint32_t what) { return mm_is_col1(what) ? 1u : 2u; }
FORCE_INLINE uint32_t mm_sub_r(uint32_t what, uint32_t rp) {
    if (mm_is_col1(what)) {
        return rp;  // 4 (1 cam) or 8 (2 cams) -> 1x8 = 8 DST regs, ZERO sub-block loop!
    }
    return (rp > 4u) ? 4u : rp;
}
FORCE_INLINE uint32_t mm_pairs(const Op& o, uint32_t x) { return split_n(o.np, x); }
FORCE_INLINE uint32_t mm_pair0(const Op& o, uint32_t x) { return split_0(o.np, x); }
FORCE_INLINE uint32_t mm_nq(const Op& o) { return o.kt / o.piece; }
FORCE_INLINE uint32_t mm_wtile(const Op& o) { return o.wbf16 ? evo::T16 : evo::T8; }
FORCE_INLINE uint32_t mm_page_tiles(const Op& o) { return mm_ct(o.what) * o.piece; }
FORCE_INLINE uint32_t mm_page_bytes(const Op& o) { return mm_page_tiles(o) * mm_wtile(o); }
FORCE_INLINE uint32_t op_bank_bytes(const Op& o) {
    return evo::ceil_div(o.np * mm_nq(o), evo::N_BANKS) * mm_page_bytes(o);
}

FORCE_INLINE bool in0_is_bfp8(uint32_t what) {
    return what == W_VQKV || what == W_VO || what == W_VFC1 || what == W_VFC2;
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
    auto mm = [&](uint32_t mode, uint32_t nb, uint32_t rpb, uint32_t kt, uint32_t n_kb, uint32_t np, uint32_t piece,
                  uint32_t wbf16, uint32_t epi) {
        o.kind = K_MM;
        o.mode = mode;
        o.nb = nb;
        o.rpb = rpb;
        o.kt = kt;
        o.n_kb = n_kb;
        o.np = np;
        o.piece = piece;
        o.wbf16 = wbf16;
        o.epi = epi;
    };
    const uint32_t vrpb = V_RPB * NUM_CAMS_CT;
    constexpr uint32_t FC2_NKB = (NUM_CAMS_CT <= 2u) ? 2u : 4u;
    constexpr uint32_t FC2_KT = V_I / FC2_NKB;  // 64 for 1/2 cams (8 in0 readers/row!), 32 for 3 cams
    constexpr uint32_t VO_NP = (NUM_CAMS_CT <= 2u) ? V_D : (V_D / 2u);
    switch (what) {
        case W_PATCH: mm(MM_R, V_NB, vrpb, V_PK, 1, V_D / 2, PIECE_PAT, 1, E_POS); break;
        case W_VQKV: mm(MM_R, V_NB, vrpb, V_D, 1, V_NQKV / 2, PIECE_32, 0, E_BIAS); break;
        case W_VO: mm(MM_R, V_NB, vrpb, V_D, 1, VO_NP, PIECE_32, 0, E_RES_BIAS); break;
        case W_VFC1: mm(MM_R, V_NB, vrpb, V_D, 1, V_I / 2, PIECE_32, 0, E_BIAS_GELU); break;
        case W_VFC2: mm(MM_S, V_NB, vrpb, FC2_KT, FC2_NKB, VO_NP, PIECE_32, 0, E_RES_BIAS); break;
        case W_PROJ1: mm(MM_R, V_SHUF_M, NUM_CAMS_CT, V_SHUF_K, 1, P_D / 2, PIECE_128, 0, E_BIAS_GELU); break;
        case W_PROJ2: mm(MM_R, V_SHUF_M, NUM_CAMS_CT, P_D, 1, P_D / 2, PIECE_28, 0, E_BIAS); break;
        case W_VLN1:
        case W_VLN2:
            o.kind = K_NORM;
            o.items = NUM_CAMS_CT * V_M * NCG_V;  // 66 (1 or 2 cams), 99 (3 cams)
            break;
        case W_PROJ_LN:
            o.kind = K_NORM;
            o.items = NUM_CAMS_CT * V_SHUF_M * NCG_P;  // 64 (1 or 2 cams), 96 (3 cams)
            break;
        case W_VATTN:
            o.kind = K_ATTN;
            o.items = NUM_CAMS_CT * V_HEADS * V_ATT_G;  // 96
            break;
        case W_PSHUF:
            o.kind = K_SHUF;
            o.items = NUM_CAMS_CT * V_SHUF_M * V_SHUF_K;
            break;
        default: o.kind = K_NOP; break;
    }
    return o;
}

EVO_OS uint32_t mm_arena_off(const Op& o) {
    if (o.what == W_PATCH || o.what == W_PROJ1 || o.what == W_PROJ2) {
        return 0;
    }
    // Layer arena order: VQKV, VO, VFC1, VFC2[0..3]
    uint32_t off = 0;
    const uint32_t base_op = OP_V0 + o.layer * OPS_PER_LAYER;
    const uint32_t subs[4] = {1, 3, 5, 6};
    const uint32_t whats[4] = {W_VQKV, W_VO, W_VFC1, W_VFC2};
    for (uint32_t i = 0; i < 4; ++i) {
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
        const uint32_t ct = mm_ct(o.what);
        const uint32_t sub_r = mm_sub_r(o.what, rp);
        const uint32_t nq = mm_nq(o);
        if (o.mode == MM_S) {
            // 2-half (64 K, 8 readers/row!) bfp8 W_VFC2 for 1/2 cams (ct=1 -> double-buffered w_slots=2*nq!); 4-quarter for 3 cams
            y.in0_slots = 1u;
            y.in0 = take(y.in0_slots * rp * o.kt * evo::T8);
            y.w_slots = 2u * nq;  // fits easily with ct=1 (139 KB!) and 3-cam 4-quarter (139 KB)!
            const uint32_t max_np = evo::ceil_div(o.np, NCOL);  // 3 for ct=1 (32/11), 2 for ct=2 (16/11)
            y.part = take(max_np * ct * rp * evo::T32);
            y.w = take(y.w_slots * mm_page_bytes(o));
            y.s16 = take(4u * evo::T16);
            y.s32 = take(2u * ct * sub_r * evo::T16);
            y.o16 = take(2u * ct * sub_r * evo::T16);
        } else {
            const uint32_t itb = in0_is_bfp8(o.what) ? evo::T8 : evo::T16;
            y.in0_slots = 1u;
            y.in0 = take(rp * o.kt * itb);
            if (o.what == W_PATCH || o.what == W_PROJ1) {
                y.w_slots = nq;
            } else {
                y.w_slots = 2u * nq;
            }
            y.w = take(y.w_slots * mm_page_bytes(o));
            y.s16 = take(16u * evo::T16);
            if (o.epi == E_RES_BIAS) {
                y.s32 = take(2u * ct * sub_r * evo::T16);
            }
            if (o.what == W_VFC1 || o.what == W_VQKV) {
                y.o16 = take(2u * ct * sub_r * evo::T8);  // CB_O8 (bfp8!)
            } else {
                y.o16 = take(2u * ct * sub_r * evo::T16);  // ALL other MM_R ops output bf16 CB_O16!
            }
        }
        y.stage = 0;
        y.stage_bytes = mm_page_bytes(o);
        if (2u * y.stage_bytes > a) {
            a = 2u * y.stage_bytes;
        }
    } else if (o.kind == K_NORM) {
        const bool is_proj = (o.what == W_PROJ_LN);
        const uint32_t ncg = is_proj ? NCG_P : NCG_V;
        const uint32_t w = (is_proj ? V_SHUF_K : V_D) / ncg;
        y.x32 = take(w * evo::T16);  // bf16 C_X_S / C_SHUF_S!
        y.o16 = take(w * (is_proj ? evo::T16 : evo::T8));
        y.scr = take(2u * evo::T32);
        y.r = take(2u * ncg * evo::T32);
        y.o32 = take(2u * evo::T32);
    } else if (o.kind == K_ATTN) {
        const uint32_t max_nr = (NUM_CAMS_CT == 2u) ? 11u : ((NUM_CAMS_CT == 1u) ? 6u : 17u);
        y.q = take(max_nr * V_HD * evo::T8);
        y.kv = take(2u * V_M * V_HD * evo::T8);
        y.ss = take(3u * V_M * evo::T16);   // 3-row batched scores (202 KB)
        y.op_ = take(3u * V_M * evo::T16);  // 3-row batched probs  (202 KB)
        y.m = take(3u * evo::T16);
        y.pl = take(3u * evo::T32);
        y.o16 = take(max_nr * V_HD * evo::T8);
    } else if (o.kind == K_SHUF) {
        y.stage = take(6u * evo::T16);  // double-buffered bf16: 2x (2 src + 1 dst)
    }
    y.end = a;
    return y;
}
#endif

}  // namespace ev
