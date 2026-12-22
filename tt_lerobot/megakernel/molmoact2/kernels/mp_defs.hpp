// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (MOLMO_PREFIX) persistent megakernel: constants, op sequence, and L1 arena layouts.
// Runs Interleaved Text/Image Embedding + 36L Qwen3-4B Prefill (pre-RMSNorm, bf16 QKV, fused QK-Norm+RoPE,
// GQA 4:1 FlashAttention HD=4, SwiGLU MLP=9728, bfp8 O/GU/Down with direct fp32 residual) -> 36 K/V caches.
#pragma once
#include <cstdint>
#include "molmo_common.hpp"

#ifndef MOLMO_NCOL
#define MOLMO_NCOL 11
#endif

namespace mp {

constexpr uint32_t NCOL = MOLMO_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "MOLMO_PREFIX runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 8;
constexpr uint32_t IF_Y = 9;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ Qwen3-4B VLM constants (tiles)
constexpr uint32_t V_D = 80;        // 2560 / 32
constexpr uint32_t V_HQ = 32;       // 32 Q heads
constexpr uint32_t V_HKV = 8;       // 8 KV heads (GQA 4:1)
constexpr uint32_t V_GQA = 4;
constexpr uint32_t V_HD = 4;        // head_dim 128 / 32
constexpr uint32_t V_NQ = 128;      // 32 * 4 (4096)
constexpr uint32_t V_NKV = 32;      // 8 * 4 (1024)
constexpr uint32_t V_NQKV = 192;    // [Q(128) | K(32) | V(32)] = 96 pairs
constexpr uint32_t V_I = 304;       // MLP 9728 / 32
constexpr uint32_t V_L = 36;        // 36 layers (0..35)
constexpr uint32_t NCG_V = 4;       // 80 / 4 = 20 tiles/group
constexpr uint32_t V_NORM_K = 20;
constexpr uint32_t V_PIECE = 16;    // divides 80 (5), 128 (8), 304 (19)
constexpr uint32_t IN0_SLOTS = 3;

// Per-layer vector offsets in VVEC (bf16 row-broadcast tiles): layer * VV_N + ...
constexpr uint32_t VV_QNORM = 0;    // 4 tiles: q_norm.w * (1/sqrt(128))
constexpr uint32_t VV_KNORM = 4;    // 4 tiles: k_norm.w
constexpr uint32_t VV_N = 8;

// ------------------------------------------------------------------ op sequence
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_MM = 1;
constexpr uint32_t K_NORM = 2;      // Pre-RMSNorm (unit, weights folded into QKV/GU)
constexpr uint32_t K_QK_ROPE = 3;   // Fused QK-RMSNorm + weight + Split-Half RoPE (HD=4)
constexpr uint32_t K_ATTN = 4;      // GQA 4:1 FlashAttention (HD=4, chunk=8, NP<=3)
constexpr uint32_t K_EMBED = 5;     // Interleaved text & image embedding (no scaling)

constexpr uint32_t W_EMBED = 1;
constexpr uint32_t W_VRMS1 = 2;
constexpr uint32_t W_VQKV = 3;
constexpr uint32_t W_VQK_ROPE = 4;
constexpr uint32_t W_VATTN = 5;
constexpr uint32_t W_VO = 6;
constexpr uint32_t W_VRMS2 = 7;
constexpr uint32_t W_VGU = 8;
constexpr uint32_t W_VDOWN = 9;

// op 0: W_EMBED
// layers 0..34: 8 ops/layer (VRMS1, VQKV, VQK_ROPE, VATTN, VO, VRMS2, VGU, VDOWN)
// layer 35: 3 ops (VRMS1, VQKV, VQK_ROPE) -> writes final K/V cache
constexpr uint32_t OPS_PER_LAYER = 8;
constexpr uint32_t OP_L0 = 1;
constexpr uint32_t OP_L35 = OP_L0 + (V_L - 1) * OPS_PER_LAYER;  // 281
constexpr uint32_t N_OPS = OP_L35 + 3;                          // 284

constexpr uint32_t MM_R = 0;
constexpr uint32_t MM_S = 1;

constexpr uint32_t E_NONE = 0;
constexpr uint32_t E_RES = 1;
constexpr uint32_t E_SWIGLU = 2;  // [up, gate] -> silu(gate) * up

// ------------------------------------------------------------------ circular buffers (0..24)
constexpr uint32_t CB_IN0 = 0;
constexpr uint32_t CB_W8 = 1;      // bfp8 weights (VO, VGU, VDOWN)
constexpr uint32_t CB_W16 = 2;     // bf16 weights (VQKV)
constexpr uint32_t CB_S16 = 3;     // bf16 side (embed tiles / QK norm+cos+sin)
constexpr uint32_t CB_S32 = 4;     // fp32 side (UnpackToDestFp32: residual in VO & VDOWN)
constexpr uint32_t CB_PART = 5;    // fp32 partials (UnpackToDestFp32: MM_S W_VDOWN)
constexpr uint32_t CB_O16 = 6;     // bf16 out
constexpr uint32_t CB_O32 = 7;     // fp32 out
constexpr uint32_t CB_X32 = 8;     // fp32 norm input (FPU operand)
constexpr uint32_t CB_SCR = 9;     // fp32 norm scratch (FPU operand)
constexpr uint32_t CB_R = 10;      // fp32 norm stats exchange (FPU operand)
constexpr uint32_t CB_Q = 11;      // bf16 attn Q / QK_ROPE input
constexpr uint32_t CB_KV = 12;     // bf16 attn K|V
constexpr uint32_t CB_MSK = 13;    // bf16 2D attn mask
constexpr uint32_t CB_SS = 14;     // bf16 attn scores / P
constexpr uint32_t CB_M = 15;      // bf16 attn row max
constexpr uint32_t CB_PL = 16;     // fp32 attn l parts (UnpackToDestFp32)
constexpr uint32_t CB_OP = 17;     // bf16 attn O parts
constexpr uint32_t CB_PM = 18;     // bf16 attn m parts
constexpr uint32_t CB_D = 19;      // fp32 attn merge weights / QK sum_sq (FPU operand)
// Static CBs (never re-pointed):
constexpr uint32_t CB_CONST = 20;  // bf16 resident constants (CST_N_BASE = 3 tiles)
constexpr uint32_t CB_SYNC = 21;   // raw sync words
constexpr uint32_t CB_OPD = 22;    // raw op descriptors NCRISC -> TRISC
constexpr uint32_t CB_ARENA = 23;  // raw contiguous L1 arena
constexpr uint32_t CB_STAT = 24;   // fp32 PACK -> BRISC only (1 stats tile in K_NORM)
constexpr uint32_t N_CBS = 25;

constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_WHAT = 1;
constexpr uint32_t OD_LAYER = 2;
constexpr uint32_t OD_MODE = 3;
constexpr uint32_t OD_RPB = 4;
constexpr uint32_t OD_KT = 5;
constexpr uint32_t OD_PIECE = 6;
constexpr uint32_t OD_NP = 7;
constexpr uint32_t OD_P0 = 8;
constexpr uint32_t OD_EPI = 9;
constexpr uint32_t OD_WBF16 = 10;
constexpr uint32_t OD_WSLOTS = 11;
constexpr uint32_t OD_NITEMS = 12;
constexpr uint32_t OD_A = 13;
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
constexpr uint32_t OA_MSK = 12;
constexpr uint32_t OA_SS = 13;
constexpr uint32_t OA_M = 14;
constexpr uint32_t OA_PL = 15;
constexpr uint32_t OA_OP = 16;
constexpr uint32_t OA_PM = 17;
constexpr uint32_t OA_D = 18;
constexpr uint32_t OA_N = 19;
constexpr uint32_t OD_N = OD_A + OA_N;  // 32

// ------------------------------------------------------------------ sync words
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_GO = 0;
constexpr uint32_t S_ARR = 1;
constexpr uint32_t S_NCDONE = 2;
constexpr uint32_t S_OPK = 3;
constexpr uint32_t S_W_VAL = 4;
constexpr uint32_t S_I_VAL = 5;
constexpr uint32_t S_NR = 6;
constexpr uint32_t S_SRC_GO = 7;
constexpr uint32_t S_SRC_W = 8;
constexpr uint32_t S_SRC_I = 9;
constexpr uint32_t S_W_RDY0 = 16;   // 16..23
constexpr uint32_t S_I_RDY0 = 24;   // 24..35
constexpr uint32_t S_IV0 = 36;      // 36..43
constexpr uint32_t S_SHARE = 48;    // 48..63
constexpr uint32_t S_WORDS = 64;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_PT = 0;         // prefix row tiles (16, 18, 20)
constexpr uint32_t CT_MAX_PT = 1;     // max PT across buckets (stride inside K_ALL / V_ALL)
constexpr uint32_t CT_NB = 2;         // VLM row bands (8, 6, 7)
constexpr uint32_t CT_RPB = 3;        // rows per band (2 for PT=16, 3 for PT=18/20)
constexpr uint32_t CT_MT = 4;         // NB * RPB (16, 18, 21)
constexpr uint32_t CT_P = 5;          // PT * 32 (512, 576, 640)
constexpr uint32_t CT_EPS_V = 6;      // f32_bits(1e-6)
constexpr uint32_t CT_INV_VD = 7;     // f32_bits(1.0 / 2560.0)
constexpr uint32_t CT_INV_HD = 8;     // f32_bits(1.0 / 128.0)
constexpr uint32_t CT_ARENA = 9;
constexpr uint32_t CT_ACC = 10;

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
constexpr uint32_t C_X_V = 0;       // fp32 [MT*32, 2560] TILE
constexpr uint32_t C_XN_V = 1;      // bf16 [MT*32, 2560] TILE
constexpr uint32_t C_Q_V = 2;       // bf16 [32 * MT * 32, 128] TILE
constexpr uint32_t C_CTX_V = 3;     // bf16 [MT*32, 4096] TILE
constexpr uint32_t C_H_V = 4;       // bf16 [MT*32, 9728] TILE
constexpr uint32_t C_K_ALL = 5;     // bf16 [36 * MAX_PT * 32, 1024] TILE
constexpr uint32_t C_V_ALL = 6;     // bf16 [36 * MAX_PT * 32, 1024] TILE
constexpr uint32_t C_TOK = 7;       // uint32 [1, P] ROW_MAJOR (bit31=1 -> IMG_RM slot)
constexpr uint32_t C_EMB = 8;       // bf16 [154752, 2560] ROW_MAJOR
constexpr uint32_t C_IMG_RM = 9;    // bf16 [NUM_CAMS*196, 2560] ROW_MAJOR
constexpr uint32_t C_MASK = 10;     // bf16 [PT*32, PT*32] TILE
constexpr uint32_t C_COS = 11;      // bf16 [PT*32, 128] TILE
constexpr uint32_t C_SIN = 12;      // bf16 [PT*32, 128] TILE
constexpr uint32_t C_VVEC = 13;     // bf16 [36 * 8 * 32, 32] TILE
constexpr uint32_t C_CONST = 14;    // bf16 [32, 3*32] TILE
constexpr uint32_t C_WV_QKV0 = 15;  // 15..50: 36 bf16 QKV 8-bank arenas
constexpr uint32_t C_WV0 = 51;      // 51..85: 35 bfp8 (VO, VGU, VDOWN) 8-bank arenas (layers 0..34)
constexpr uint32_t C_NOCX0 = 86;    // 86..86+NCOL-1
constexpr uint32_t C_N = 86 + NCOL;

constexpr uint32_t W_BUDGET = 163840;

struct Op {
    uint32_t op, kind, what, layer;
    uint32_t mode, mt, nb, rpb, kt, np, piece, wbf16, epi;
    uint32_t items;
};

struct Lay {
    uint32_t in0, in0_bytes, w, w_slots, s16, s32, part, o16, o32;
    uint32_t x32, scr, r, q, kv, msk, ss, m, pl, op_, pm, d;
    uint32_t tok, rm, stage, stage_bytes, end;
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

#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t MAX_PT = get_compile_time_arg_val(CT_MAX_PT);
constexpr uint32_t NB = get_compile_time_arg_val(CT_NB);
constexpr uint32_t RPB = get_compile_time_arg_val(CT_RPB);
constexpr uint32_t MT = get_compile_time_arg_val(CT_MT);
constexpr uint32_t P_TOK = get_compile_time_arg_val(CT_P);

MO_OS Op describe(uint32_t op) {
    Op o{};
    o.op = op;
    uint32_t what = 0, layer = 0;
    if (op == 0) {
        what = W_EMBED;
    } else if (op < OP_L35) {
        layer = (op - OP_L0) / OPS_PER_LAYER;
        what = W_VRMS1 + (op - OP_L0) % OPS_PER_LAYER;
    } else {
        layer = V_L - 1;
        what = W_VRMS1 + (op - OP_L35);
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
        case W_EMBED:
            o.kind = K_EMBED;
            o.items = MT * 4;  // 64, 72, or 84 <= 110
            break;
        case W_VRMS1:
        case W_VRMS2:
            o.kind = K_NORM;
            o.items = MT * NCG_V;  // 64, 72, or 84 <= 110
            break;
        case W_VQKV: mm(MM_R, MT, NB, V_D, V_NQKV / 2, V_PIECE, 0, E_NONE); break;
        case W_VQK_ROPE:
            o.kind = K_QK_ROPE;
            o.items = PT * (V_HQ + V_HKV);  // PT * 40 (640, 720, 800)
            break;
        case W_VATTN:
            o.kind = K_ATTN;
            o.items = PT * V_HKV;  // 128, 144, 160 (multi-item loop!)
            break;
        case W_VO: mm(MM_R, MT, NB, V_NQ, V_D / 2, V_PIECE, 0, E_RES); break;
        case W_VGU: mm(MM_R, MT, NB, V_D, V_I, V_PIECE, 0, E_SWIGLU); break;
        case W_VDOWN: mm(MM_S, MT, NB, V_I, V_D / 2, V_PIECE, 0, E_RES); break;
        default: o.kind = K_NOP; break;
    }
    return o;
}

MO_OS uint32_t mm_arena_off(const Op& o) {
    // Separate bf16 arena for W_VQKV; bfp8 arena per layer holds [VO, VGU, VDOWN]
    if (o.what == W_VQKV || o.what == W_VO) {
        return 0;
    }
    const uint32_t base_op = OP_L0 + o.layer * OPS_PER_LAYER;
    uint32_t off = op_bank_bytes(describe(base_op + 4));  // VO
    if (o.what == W_VDOWN) {
        off += op_bank_bytes(describe(base_op + 6));  // VGU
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
        if (o.epi == E_RES) {
            y.s32 = take(4 * rp * molmo::T32);
        }
        if (o.what == W_VQKV || o.what == W_VGU) {
            y.o16 = take(4 * rp * molmo::T16);
        } else {
            y.o32 = take(4 * rp * molmo::T32);
        }
        if (o.mode == MM_S) {
            // W_VDOWN: np_max = ceil(40 / 11) = 4 -> 5 slots of 2*rp fp32 tiles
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
        y.x32 = take(V_NORM_K * molmo::T32);
        y.scr = take(2 * molmo::T32);
        y.r = take(NCG_V * molmo::T32);
        y.d = take(1 * molmo::T32);
        y.o16 = take(V_NORM_K * molmo::T16);
    } else if (o.kind == K_QK_ROPE) {
        y.q = take(V_HD * molmo::T16);
        y.s16 = take(3 * V_HD * molmo::T16);  // w[0..3], cos[4..7], sin[8..11]
        y.d = take(2 * molmo::T32);
        y.scr = take(2 * molmo::T32);
        y.o16 = take(4 * molmo::T16);
    } else if (o.kind == K_ATTN) {
        constexpr uint32_t NP = molmo::ceil_div(PT, 8);
        y.q = take(V_GQA * V_HD * molmo::T16);
        y.kv = take(2 * PT * V_HD * molmo::T16);
        y.msk = take(PT * molmo::T16);
        y.ss = take(8 * molmo::T16);
        y.m = take(molmo::T16);
        y.pl = take(2 * NP * molmo::T32);
        y.op_ = take(2 * NP * V_HD * molmo::T16);
        y.pm = take(2 * NP * molmo::T16);
        y.d = take(NP * molmo::T32);
        y.o16 = take(2 * V_HD * molmo::T16);
    } else if (o.kind == K_EMBED) {
        y.tok = take(P_TOK * 4 > 64 ? P_TOK * 4 : 64);
        y.rm = take(32 * 1280);
        y.s16 = take(20 * molmo::T16);
        y.o32 = take(8 * molmo::T32);
    }
    y.end = a;
    return y;
}
#endif

}  // namespace mp
