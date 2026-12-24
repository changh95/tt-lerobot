// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (G05_PREFIX) persistent megakernel: constants, op sequence, and L1 arena layouts.
// Optimizations:
//   - W_GDN_AB fused into W_GDN_IN (128 -> 129 pairs, kills 18 barriers & 6-core stall!)
//   - 5 NOP slots removed -> 8 ops/layer (191 ops total vs 214!)
//   - bfp8 XN_V / CTX_V / H_V / K_CACHES / V_CACHES (2x less DRAM/NoC traffic!)
//   - bf16 GDN_Q/K/V + 96-core 2x-parallel W_GDN_CONV + double-buffered trid W_GDN_SCAN!
//   - 1x SFPU triangle_solve_tile (L M = I) + FPU M @ [V_beta | dec_KB] (8x fewer SFPU solves!)
#pragma once
#include <cstdint>
#include "g05_common.hpp"

#ifndef G05_NCOL
#define G05_NCOL 11
#endif

namespace gp {

constexpr uint32_t NCOL = G05_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "G05_PREFIX runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 8;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ Hybrid Qwen3.5 VLM constants (tiles)
constexpr uint32_t P_D = 64;          // hidden 2048
constexpr uint32_t P_I = 192;         // MLP 6144
constexpr uint32_t P_L = 24;          // 24 layers
constexpr uint32_t NCG_P = 8;         // RMSNorm / LN col groups: 8 * 8 = 64 tiles
constexpr uint32_t P_HQ = 8;          // 8 Q heads (full attn)
constexpr uint32_t P_HKV = 2;         // 2 KV heads (GQA 4:1)
constexpr uint32_t P_GQA = 4;
constexpr uint32_t P_HD = 8;          // head_dim 256
constexpr uint32_t P_NQ = 64;         // 8 * 8
constexpr uint32_t P_NKV = 16;        // 2 * 8
constexpr uint32_t P_FQKV_N = 160;    // [Q(64) | Gate(64) | K(16) | V(16)] = 80 pairs
constexpr uint32_t P_N_FULL = 6;      // layers 3, 7, 11, 15, 19, 23
constexpr uint32_t P_N_GDN = 18;      // all other 18 layers

// GatedDeltaNet constants (tiles)
constexpr uint32_t GDN_H = 16;        // 16 heads
constexpr uint32_t GDN_HD = 4;        // head_dim 128
constexpr uint32_t GDN_DT = 64;       // 2048 / 32
constexpr uint32_t GDN_IN_N = 256;    // [Q(64)|K(64)|V(64)|Z(64)] = 128 pairs (+ 1 fused AB pair = 129 pairs!)
constexpr uint32_t GDN_IN_PAIRS = GDN_IN_N / 2 + 1;  // 129 pairs
constexpr uint32_t GDN_CONV_TILES_PER_LAYER = 48;  // compact 1 tile per (h, comp) -> 16x less DRAM!
constexpr uint32_t GDN_SCAN_W = 6;                 // 6 workers/head x 16 heads = 96 cores!

constexpr uint32_t PIECE_PROP2 = 16;
constexpr uint32_t PIECE_64 = 16;     // 64 / 16 = 4 K-pieces (optimal trid pipeline overlap!)
constexpr uint32_t PIECE_192 = 24;    // 192 / 24 = 8 K-pieces (optimal trid pipeline overlap!)

// ------------------------------------------------------------------ op kinds & whats
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_MM = 1;
constexpr uint32_t K_RMS = 2;
constexpr uint32_t K_LN = 3;
constexpr uint32_t K_EMBED = 4;
constexpr uint32_t K_QKNORM = 5;
constexpr uint32_t K_FATTN = 6;
constexpr uint32_t K_GDN_CONV = 7;
constexpr uint32_t K_GDN_SCAN = 8;

constexpr uint32_t W_PROP1 = 1;
constexpr uint32_t W_PROPLN = 2;
constexpr uint32_t W_PROP2 = 3;
constexpr uint32_t W_EMBED = 4;
constexpr uint32_t W_VRMS1 = 5;
constexpr uint32_t W_GDN_IN = 6;
constexpr uint32_t W_GDN_CONV = 7;
constexpr uint32_t W_GDN_SCAN = 8;
constexpr uint32_t W_FQKV = 9;
constexpr uint32_t W_FQKNORM = 10;
constexpr uint32_t W_FATTN = 11;
constexpr uint32_t W_VO = 12;
constexpr uint32_t W_VRMS2 = 13;
constexpr uint32_t W_VGU = 14;
constexpr uint32_t W_VDOWN = 15;
constexpr uint32_t W_FQKV_LAST = 16;
constexpr uint32_t W_FQKNORM_LAST = 17;

constexpr uint32_t OPS_PER_LAYER = 8;
constexpr uint32_t OP_L0 = 4;
constexpr uint32_t OP_L23 = OP_L0 + 23 * OPS_PER_LAYER;  // 188
constexpr uint32_t N_OPS = OP_L23 + 3;                   // 191 (down from 214!)

constexpr uint32_t E_NONE = 0;
constexpr uint32_t E_RES = 1;
constexpr uint32_t E_SWIGLU = 2;
constexpr uint32_t E_BIAS = 3;
constexpr uint32_t E_BIAS_GELU_EXACT = 4;

constexpr uint32_t TOK_FLAG_VISION = 0x80000000u;
constexpr uint32_t TOK_FLAG_PROPRIO = 0x40000000u;
constexpr uint32_t TOK_FLAG_PAD = 0x20000000u;

// ------------------------------------------------------------------ circular buffers (0..31)
// Group 1: STRICTLY NCRISC -> TRISC0 (0..10, 18)
constexpr uint32_t CB_IN0 = 0;     // bf16 (W_PROP1/2)
constexpr uint32_t CB_W8 = 1;      // bfp8 (weights; W_FATTN K|V!)
constexpr uint32_t CB_W16 = 2;     // bf16 (W_PROP1/2 weights)
constexpr uint32_t CB_S16 = 3;     // bf16 (bias / QKNorm w+RoPE / GDN_SCAN A_i,B_i)
constexpr uint32_t CB_S32 = 4;     // fp32 UnpackToDestFp32 (MM residual)
constexpr uint32_t CB_X32 = 5;     // fp32 FPU (RMS/LN input)
constexpr uint32_t CB_R = 6;       // fp32 FPU (RMS/LN gathered stats)
constexpr uint32_t CB_Q = 7;       // bf16 (QKNorm/FAttn Q+Gate; GDN_CONV raw x; GDN_SCAN norm_w)
constexpr uint32_t CB_KV = 8;      // bf16 (GDN_CONV conv_w; GDN_SCAN Z_i)
constexpr uint32_t CB_MSK = 9;     // bf16 (FAttn mask; RMS valid mask)
constexpr uint32_t CB_G_IN = 10;   // bf16 (GDN_SCAN double-buffered Q,K,V[2x12])
constexpr uint32_t CB_IN08 = 18;   // bfp8 (VLM matmuls in0: XN_V, CTX_V, H_V!)
// Group 2: STRICTLY TRISC2 -> BRISC (11..12, 31)
constexpr uint32_t CB_O16 = 11;    // bf16
constexpr uint32_t CB_O32 = 12;    // fp32
constexpr uint32_t CB_O8 = 31;     // bfp8 (XN_V, CTX_V, H_V, K_cache, V_cache!)
// Group 3: STRICTLY TRISC2 -> TRISC0 (13..17, 19..26)
constexpr uint32_t CB_SS = 13;     // bf16 (FAttn scores/P)
constexpr uint32_t CB_M = 14;      // bf16 (FAttn max)
constexpr uint32_t CB_PL = 15;     // fp32 UnpackToDestFp32 (FAttn sum L; GDN_SCAN new_values[4])
constexpr uint32_t CB_SCR = 16;    // fp32 FPU (RMS/LN/QKNorm/GDN_CONV rstd; GDN_SCAN V_beta[4] -> out[4])
constexpr uint32_t CB_IR = 17;     // fp32 FPU (2-slot ping-pong sq_sum/rstd for QKNorm/GDN_CONV/GDN_SCAN!)
constexpr uint32_t CB_G_F0 = 19;   // fp32 FPU (GDN_CONV conv[4]; GDN_SCAN ping-pong S[32])
constexpr uint32_t CB_G_F1 = 20;   // fp32 FPU (GDN_SCAN K_beta[4] -> v_new[4])
constexpr uint32_t CB_G_F2 = 21;   // fp32 FPU (GDN_SCAN Q_dec[4])
constexpr uint32_t CB_G_F3 = 22;   // fp32 FPU (GDN_SCAN scalars[7])
constexpr uint32_t CB_G_F4 = 23;   // fp32 FPU (GDN_SCAN K_dec^T[4])
constexpr uint32_t CB_G_F5 = 24;   // fp32 FPU (GDN_SCAN ping-pong dec_KB[4] / neg_KCD[4], cap 8!)
constexpr uint32_t CB_G_L = 25;    // fp32 FPU (GDN_SCAN ut_system L[1] -> M=L^-1[1])
constexpr uint32_t CB_G_U0 = 26;   // fp32 UnpackToDestFp32 (GDN_SCAN cum_d, pw = 2t)
// Group 4: Static CBs (27..30)
constexpr uint32_t CB_CONST = 27;  // bf16 (CST_GDN_N = 12)
constexpr uint32_t CB_SYNC = 28;
constexpr uint32_t CB_OPD = 29;
constexpr uint32_t CB_ARENA = 30;
constexpr uint32_t N_CBS = 32;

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
constexpr uint32_t OD_ARG0 = 12;
constexpr uint32_t OD_ARG1 = 13;
constexpr uint32_t OD_A = 14;
constexpr uint32_t OA_IN0 = 0;
constexpr uint32_t OA_W = 1;
constexpr uint32_t OA_S16 = 2;
constexpr uint32_t OA_S32 = 3;
constexpr uint32_t OA_X32 = 4;
constexpr uint32_t OA_R = 5;
constexpr uint32_t OA_Q = 6;
constexpr uint32_t OA_KV = 7;
constexpr uint32_t OA_MSK = 8;
constexpr uint32_t OA_GIN = 9;
constexpr uint32_t OA_O16 = 10;
constexpr uint32_t OA_O32 = 11;
constexpr uint32_t OA_O8 = 12;
constexpr uint32_t OA_SS = 13;
constexpr uint32_t OA_M = 14;
constexpr uint32_t OA_PL = 15;
constexpr uint32_t OA_SCR = 16;
constexpr uint32_t OA_IR = 17;
constexpr uint32_t OA_G0 = 18;
constexpr uint32_t OA_G1 = 19;
constexpr uint32_t OA_G2 = 20;
constexpr uint32_t OA_G3 = 21;
constexpr uint32_t OA_G4 = 22;
constexpr uint32_t OA_G5 = 23;
constexpr uint32_t OA_GL = 24;
constexpr uint32_t OA_GU0 = 25;
constexpr uint32_t OA_N = 26;
constexpr uint32_t OD_N = OD_A + OA_N;  // 40 (160 bytes <= 256)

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
constexpr uint32_t S_SCAN_RDY = 10;
constexpr uint32_t S_WF_PROD = 11;
constexpr uint32_t S_WF_CONS = 12;
constexpr uint32_t S_W_RDY0 = 16;  // 16..23
constexpr uint32_t S_IV0 = 24;     // 24..31
constexpr uint32_t S_SHARE = 48;   // 48..95
constexpr uint32_t S_WORDS = 96;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_PT = 0;
constexpr uint32_t CT_P = 1;
constexpr uint32_t CT_EPS_RMS = 2;
constexpr uint32_t CT_EPS_PLN = 3;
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
constexpr uint32_t C_VIS_OUT = 0;
constexpr uint32_t C_STATE = 1;
constexpr uint32_t C_TOK = 2;
constexpr uint32_t C_EMB = 3;
constexpr uint32_t C_MASK2D = 4;
constexpr uint32_t C_GDN_MASK = 5;
constexpr uint32_t C_COS = 6;
constexpr uint32_t C_SIN = 7;
constexpr uint32_t C_CONST = 8;
constexpr uint32_t C_PROP_H = 9;
constexpr uint32_t C_PROP_N = 10;
constexpr uint32_t C_PROP_OUT = 11;
constexpr uint32_t C_X_V = 12;
constexpr uint32_t C_XN_V = 13;
constexpr uint32_t C_Q_RAW = 14;
constexpr uint32_t C_K_RAW = 15;
constexpr uint32_t C_V_RAW = 16;
constexpr uint32_t C_Z_V = 17;
constexpr uint32_t C_AB_RAW = 18;
constexpr uint32_t C_GDN_Q = 19;
constexpr uint32_t C_GDN_K = 20;
constexpr uint32_t C_GDN_V = 21;
constexpr uint32_t C_Q_V = 22;
constexpr uint32_t C_CTX_V = 23;
constexpr uint32_t C_H_V = 24;
constexpr uint32_t C_BPROP1 = 25;
constexpr uint32_t C_BPROP2 = 26;
constexpr uint32_t C_QKNORM = 27;
constexpr uint32_t C_CONVW = 28;
constexpr uint32_t C_GDNNW = 29;
constexpr uint32_t C_GDNSC = 30;
constexpr uint32_t C_WPROP1 = 31;
constexpr uint32_t C_WPROP2 = 32;
constexpr uint32_t C_WL0 = 33;        // 33..56 (24 layer arenas!)
constexpr uint32_t C_KC0 = 57;        // 57..62
constexpr uint32_t C_VC0 = 63;        // 63..68
constexpr uint32_t C_NOCX0 = 69;      // 69..69+NCOL-1
constexpr uint32_t C_N = 69 + NCOL;

constexpr uint32_t W_BUDGET = 280000;

struct Op {
    uint32_t op, kind, what, layer;
    uint32_t mt, nb, rpb, kt, np, piece, wbf16, in0_8, epi;
    uint32_t items;
};

struct Lay {
    uint32_t in0, in0_bytes, w, w_slots, s16, s32, x32, r, q, kv, msk, gin;
    uint32_t o16, o32, o8, ss, m, pl, scr, ir, g0, g1, g2, g3, g4, g5, gl, gu0;
    uint32_t stage, stage_bytes, end;
};

FORCE_INLINE bool is_full_layer(uint32_t l) { return (l & 3u) == 3u; }
FORCE_INLINE uint32_t full_idx(uint32_t l) { return l >> 2; }
FORCE_INLINE uint32_t gdn_idx(uint32_t l) { return l - (l >> 2); }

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
constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t P_LEN = get_compile_time_arg_val(CT_P);

// Full-attention 2D core map: (x=r in 0..PT-1, y=h in 0..7) -> 1D row KV multicast along x=0..PT-1!
FORCE_INLINE bool fattn_map(uint32_t x, uint32_t y, uint32_t& r, uint32_t& h) {
    if (x < PT && y < P_HQ) {
        r = x;
        h = y;
        return true;
    }
    return false;
}

G05_OS Op describe(uint32_t op) {
    Op o{};
    o.op = op;
    uint32_t what = 0, layer = 0;
    if (op == 0) {
        what = W_PROP1;
    } else if (op == 1) {
        what = W_PROPLN;
    } else if (op == 2) {
        what = W_PROP2;
    } else if (op == 3) {
        what = W_EMBED;
    } else if (op < OP_L23) {
        layer = (op - OP_L0) / OPS_PER_LAYER;
        const uint32_t sub = (op - OP_L0) % OPS_PER_LAYER;
        if (!is_full_layer(layer)) {
            const uint32_t ws[8] = {W_VRMS1, W_GDN_IN, W_GDN_CONV, W_GDN_SCAN, W_VO, W_VRMS2, W_VGU, W_VDOWN};
            what = ws[sub];
        } else {
            const uint32_t ws[8] = {W_VRMS1, W_FQKV, W_FQKNORM, W_FATTN, W_VO, W_VRMS2, W_VGU, W_VDOWN};
            what = ws[sub];
        }
    } else {
        layer = 23;
        const uint32_t sub = op - OP_L23;
        what = (sub == 0) ? W_VRMS1 : (sub == 1) ? W_FQKV_LAST : W_FQKNORM_LAST;
    }
    o.what = what;
    o.layer = layer;
    auto mm = [&](uint32_t mt, uint32_t nb, uint32_t kt, uint32_t np, uint32_t piece, uint32_t wbf16, uint32_t in0_8,
                  uint32_t epi) {
        o.kind = K_MM;
        o.mt = mt;
        o.nb = nb;
        o.rpb = mt / nb;
        o.kt = kt;
        o.np = np;
        o.piece = piece;
        o.wbf16 = wbf16;
        o.in0_8 = in0_8;
        o.epi = epi;
    };
    switch (what) {
        case W_PROP1: mm(1, 1, 1, P_D / 2, 1, 1, 0, E_BIAS_GELU_EXACT); break;
        case W_PROPLN:
            o.kind = K_LN;
            o.items = NCG_P;
            break;
        case W_PROP2: mm(1, 1, P_D, P_D / 2, PIECE_PROP2, 1, 0, E_BIAS); break;
        case W_EMBED:
            o.kind = K_EMBED;
            o.items = PT * NCG_P;
            break;
        case W_VRMS1:
        case W_VRMS2:
            o.kind = K_RMS;
            o.items = PT * NCG_P;
            break;
        case W_GDN_IN: mm(PT, PT, P_D, GDN_IN_PAIRS, PIECE_64, 0, 1, E_NONE); break;
        case W_GDN_CONV:
            o.kind = K_GDN_CONV;
            o.items = GDN_H * 3 * 2;  // 96 cores (2x parallel over PT halves!)
            break;
        case W_GDN_SCAN:
            o.kind = K_GDN_SCAN;
            o.items = GDN_H * GDN_SCAN_W;  // 96 cores (6 parallel chunk workers per head!)
            break;
        case W_FQKV: mm(PT, PT, P_D, P_FQKV_N / 2, PIECE_64, 0, 1, E_NONE); break;
        case W_FQKV_LAST: mm(PT, PT, P_D, P_NKV, PIECE_64, 0, 1, E_NONE); break;
        case W_FQKNORM:
            o.kind = K_QKNORM;
            o.items = PT * (P_HQ + P_HKV);
            break;
        case W_FQKNORM_LAST:
            o.kind = K_QKNORM;
            o.items = PT * P_HKV;
            break;
        case W_FATTN:
            o.kind = K_FATTN;
            o.items = PT * P_HQ;
            break;
        case W_VO: mm(PT, PT, P_D, P_D / 2, PIECE_64, 0, 1, E_RES); break;
        case W_VGU: mm(PT, PT, P_D, P_I, PIECE_64, 0, 1, E_SWIGLU); break;
        case W_VDOWN: mm(PT, PT, P_I, P_D / 2, PIECE_192, 0, 1, E_RES); break;
        default: o.kind = K_NOP; break;
    }
    return o;
}

G05_OS uint32_t mm_arena_off(const Op& o) {
    if (o.what == W_PROP1 || o.what == W_PROP2 || o.what == W_GDN_IN || o.what == W_FQKV || o.what == W_FQKV_LAST) {
        return 0;
    }
    const uint32_t base = OP_L0 + o.layer * OPS_PER_LAYER;
    const uint32_t subs[4] = {1, 4, 6, 7};
    const uint32_t whats[4] = {is_full_layer(o.layer) ? W_FQKV : W_GDN_IN, W_VO, W_VGU, W_VDOWN};
    uint32_t off = 0;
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
        if (o.epi == E_BIAS || o.epi == E_BIAS_GELU_EXACT) {
            y.s16 = take(16 * g05::T16);
        }
        if (o.epi == E_RES) {
            y.s16 = take(4 * rp * g05::T16);  // bf16 residual in CB_S16!
        }
        if (o.what == W_VGU) {
            y.o8 = take(4 * rp * g05::T8);
        } else if (o.what == W_GDN_IN || o.what == W_FQKV || o.what == W_FQKV_LAST || o.what == W_VO ||
                   o.what == W_VDOWN) {
            y.o16 = take(4 * rp * g05::T16);
            if (o.what == W_FQKV || o.what == W_FQKV_LAST) {
                y.o8 = take(4 * rp * g05::T8);
            }
        } else {
            y.o32 = take(4 * rp * g05::T32);
        }
        y.stage = 0;
        y.stage_bytes = mm_page_bytes(o);
        if (8 * y.stage_bytes > a) {
            a = 8 * y.stage_bytes;
        }
    } else if (o.kind == K_RMS) {
        y.q = take(8 * g05::T16);             // bf16 C_X_V input in CB_Q!
        y.o8 = take(8 * g05::T8);
        y.scr = take(2 * g05::T32);
        y.r = take(NCG_P * g05::T32);
        y.o32 = take(1 * g05::T32);
        y.msk = take(1 * g05::T16);
    } else if (o.kind == K_LN) {
        y.x32 = take(8 * g05::T32);
        y.o16 = take(8 * g05::T16);
        y.scr = take(2 * g05::T32);
        y.r = take(2 * NCG_P * g05::T32);
        y.o32 = take(2 * g05::T32);
    } else if (o.kind == K_EMBED) {
        y.stage = take(P_LEN * 4 > 64 ? P_LEN * 4 : 64);
        y.s16 = take(32 * 1024);              // 32 rows x 1024 B staging (fp32 vis/prop or bf16 text)
        y.o16 = take(8 * g05::T16);           // 8 bf16 output tiles -> C_X_V!
    } else if (o.kind == K_QKNORM) {
        y.q = take(P_HD * g05::T16);
        y.s16 = take((P_HD + 4) * g05::T16);
        y.ir = take(2 * g05::T32);
        y.o16 = take(P_HD * g05::T16);
        y.o8 = take(P_HD * g05::T8);
    } else if (o.kind == K_FATTN) {
        y.q = take(2 * P_HD * g05::T16);
        y.kv = take(2 * PT * P_HD * g05::T8);
        y.msk = take(PT * g05::T16);
        y.ss = take(PT * g05::T16);
        y.m = take(g05::T16);
        y.pl = take(g05::T32);
        y.o8 = take(P_HD * g05::T8);
    } else if (o.kind == K_GDN_CONV) {
        const uint32_t max_q = (PT / 2 + 2) * GDN_HD;
        y.q = take(max_q * g05::T16);
        y.kv = take(1 * g05::T16);              // compact 1-tile conv_w!
        y.g0 = take(GDN_HD * g05::T32);
        y.ir = take(2 * g05::T32);
        y.o16 = take(2 * GDN_HD * g05::T16);
    } else if (o.kind == K_GDN_SCAN) {
        // 96-core parallel prep (6 workers/head): 5 remote slots (360 KB) + scratch (345 KB) = 705 KB <= 768 KB!
        y.gin = take(12 * g05::T16);            // CB_G_IN: 1-chunk bf16 Q,K,V
        y.s16 = take(2 * g05::T16);             // CB_S16: 1-chunk A_i,B_i
        y.q = take(4 * g05::T16);               // CB_Q: norm_w[4] (leader)
        y.kv = take(2 * 4 * g05::T16);          // CB_KV: double-buffered Z_i[4] (leader)
        y.o8 = take(2 * GDN_HD * g05::T8);      // CB_O8: bfp8 CTX_V output[8] (leader)
        y.s32 = take(5 * 4 * g05::T32);         // CB_S32: 5 remote slots of new_values[4] (leader)
        y.x32 = take(5 * 14 * g05::T32);        // CB_X32: 5 remote slots of [neg_KCD(4)|Q_dec(4)|K_decT(4)|cd(1)|intra(1)]
        y.o32 = y.s32;                          // CB_O32: 18t staging on remote workers w=1..5 (disjoint core from leader!)
        y.g0 = take(32 * g05::T32);             // CB_G_F0: ping-pong S[32]
        y.g1 = take(4 * g05::T32);              // CB_G_F1: K_beta[4] -> v_new[4]
        y.g2 = take(4 * g05::T32);              // CB_G_F2: Q_dec[4]
        y.g3 = take(7 * g05::T32);              // CB_G_F3: scalars[7]
        y.g4 = take(4 * g05::T32);              // CB_G_F4: K_dec^T[4]
        y.g5 = take(8 * g05::T32);              // CB_G_F5: ping-pong dec_KB[4] -> neg_KCD[4] (cap 8!)
        y.gl = take(1 * g05::T32);              // CB_G_L: L[1] -> M=L^-1[1]
        y.gu0 = take(2 * g05::T32);             // CB_G_U0: cum_d, pw (2t!)
        y.pl = take(4 * g05::T32);              // CB_PL: local new_values[4]
        y.scr = take(4 * g05::T32);             // CB_SCR: V_beta[4] -> out[4]
        y.ir = take(2 * g05::T32);              // CB_IR: ping-pong sq_sum / rstd (2t)
        y.r = take(8 * g05::T32);               // Leader CB_O32 (2x4t out staging) / Remote CB_R (4t out landing)
        y.stage = take(3 * g05::T16);           // NCRISC ab_stage + sc_l1
    }
    y.end = a;
    return y;
}
#endif

}  // namespace gp
