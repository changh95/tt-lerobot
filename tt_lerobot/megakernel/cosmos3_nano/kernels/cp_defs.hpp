// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (C3N_PREFIX) v2 persistent megakernel:
//   - 50/50 West/East Bank-Local 8-Bank DRAM Weight Feeder (~414 GB/s sustained!)
//   - Dual-NoC WF_Y=9 (NoC-0 DRAM read -> 8-slot ring -> NoC-1 vertical mcast!)
//   - Zero-Multicast-Storm Dual-NoC Bidirectional 1-Hop Ring All-Gathers (+X/+Y & -X/-Y)
//   - 100% L1-resident activations (ZERO x_u / xn_u / q_u / ctx_u / h_u DRAM!)
//   - On-device W_EMBED + 35 full layers (5 ops/layer) + L35 W_QKV -> K_ALL & V_ALL (177 ops vs 284!)
#pragma once
#include <cstdint>
#include "c3n_common.hpp"

#ifndef C3N_NCOL
#define C3N_NCOL 11
#endif

namespace cp {

constexpr uint32_t NCOL = C3N_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "C3N_PREFIX runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 9;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

constexpr uint32_t RING_POS = NCOL / 2;         // 5 (11) or 6 (12)
constexpr uint32_t RING_NEG = (NCOL - 1) / 2;   // 5 (11) or 5 (12)

constexpr uint32_t W_PAGE_TILES = 64;
constexpr uint32_t W_PAGE_BYTES = W_PAGE_TILES * c3n::T8;  // 69,632 B
constexpr uint32_t W_DEPTH = 8;

// ------------------------------------------------------------------ op sequence (177 ops total!)
//   op 0:                 W_EMBED (+ XRES_A + fused L0 RMS1 -> L1 XN_U)
//   layers 0..34 (5 ops): W_QKV (+QK-Norm+M-RoPE -> K_ALL/V_ALL + L1), W_ATTN, W_O (+Res+RMS2), W_GU, W_DOWN (+Res+RMS1)
//   op 176 (layer 35):    W_QKV (+QK-Norm+M-RoPE -> K_ALL[35]/V_ALL[35])
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_MM = 1;
constexpr uint32_t K_ATTN = 2;
constexpr uint32_t K_EMBED = 3;

constexpr uint32_t W_EMBED = 1;
constexpr uint32_t W_QKV = 2;
constexpr uint32_t W_ATTN = 3;
constexpr uint32_t W_O = 4;
constexpr uint32_t W_GU = 5;
constexpr uint32_t W_DOWN = 6;

constexpr uint32_t OPS_PER_LAYER = 5;
constexpr uint32_t OP_L0 = 1;
constexpr uint32_t OP_L35 = OP_L0 + (c3n::N_LAYERS - 1) * OPS_PER_LAYER;  // 176
constexpr uint32_t N_OPS = OP_L35 + 1;                                     // 177

constexpr uint32_t E_NONE = 0;
constexpr uint32_t E_SWIGLU = 1;

// ------------------------------------------------------------------ circular buffers (0..26 < 32)
constexpr uint32_t CB_IN0 = 0;
constexpr uint32_t CB_IN08 = 1;
constexpr uint32_t CB_W8 = 2;
constexpr uint32_t CB_S16 = 3;
constexpr uint32_t CB_S32 = 4;     // UnpackToDestFp32 (RMSNorm rstd)
constexpr uint32_t CB_O8 = 5;
constexpr uint32_t CB_O16 = 6;
constexpr uint32_t CB_SCR = 7;
constexpr uint32_t CB_R = 8;
constexpr uint32_t CB_D = 9;
constexpr uint32_t CB_STAT = 10;
constexpr uint32_t CB_Q = 11;
constexpr uint32_t CB_KV = 12;
constexpr uint32_t CB_SS = 13;
constexpr uint32_t CB_P = 14;
constexpr uint32_t CB_M = 15;
constexpr uint32_t CB_OP = 16;
constexpr uint32_t CB_ARENA = 17;  // 16 * 69,632 = 1,114,112 B (1,088 KB)
// Static CBs:
constexpr uint32_t CB_CONST = 18;   // 3 * T16 = 6 KB
constexpr uint32_t CB_SYNC = 19;    // 128 * 16 = 2 KB
constexpr uint32_t CB_OPD = 20;     // 2 * 256 = 512 B
constexpr uint32_t CB_ROPE = 21;    // 8 * T16 = 16 KB (cos_p[y], sin_p[y])
constexpr uint32_t CB_MASK_P = 22;  // PT * T16 <= 16 KB (mask_2d[y, 0..PT-1])
constexpr uint32_t CB_XRES_A = 23;  // 16 * T32 = 64 KB (UnpackToDestFp32)
constexpr uint32_t CB_XRES_B = 24;  // 16 * T32 = 64 KB (UnpackToDestFp32)

constexpr uint32_t ARENA_BYTES = 16 * 69632;  // 1,114,112 B

// Fixed non-overlapping persistent L1 activation slots inside CB_ARENA:
constexpr uint32_t L1_IN0_D = 0;      // 0 .. 262,144 (128 bf16 tiles = XN_U[y] or CTX_U[y])
constexpr uint32_t L1_HG = 688128;    // 672 KB .. 1,105,920 (384 bfp8 tiles = H_U[y])
constexpr uint32_t L1_Q = 770048;     // 752 KB .. 802,816 (16 bf16 tiles = Q_U[y, g=x])
constexpr uint32_t L1_KV = 802816;    // 784 KB .. 933,888 (2 * PT * 4 <= 64 bf16 tiles = K|V[g=x])

constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_WHAT = 1;
constexpr uint32_t OD_LAYER = 2;
constexpr uint32_t OD_KT = 3;
constexpr uint32_t OD_PIECE = 4;
constexpr uint32_t OD_NP = 5;
constexpr uint32_t OD_P0 = 6;
constexpr uint32_t OD_EPI = 7;
constexpr uint32_t OD_CT = 8;
constexpr uint32_t OD_WSLOTS = 9;
constexpr uint32_t OD_FLAGS = 10;  // bit 0: in0_8; bit 1: xres_in_b; bit 2: last_layer_down (L34); bit 3: is_l35
constexpr uint32_t OD_A = 11;
constexpr uint32_t OA_IN0 = 0;
constexpr uint32_t OA_W = 1;
constexpr uint32_t OA_S16 = 2;
constexpr uint32_t OA_S32 = 3;
constexpr uint32_t OA_O8 = 4;
constexpr uint32_t OA_O16 = 5;
constexpr uint32_t OA_SCR = 6;
constexpr uint32_t OA_R = 7;
constexpr uint32_t OA_D = 8;
constexpr uint32_t OA_Q = 9;
constexpr uint32_t OA_KV = 10;
constexpr uint32_t OA_SS = 11;
constexpr uint32_t OA_P = 12;
constexpr uint32_t OA_M = 13;
constexpr uint32_t OA_OP = 14;
constexpr uint32_t OA_N = 15;
constexpr uint32_t OD_N = OD_A + OA_N;  // 26 <= 64

// ------------------------------------------------------------------ sync words (128 * 16 B = 2048 B)
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_GO = 0;
constexpr uint32_t S_ARR = 1;
constexpr uint32_t S_NCDONE = 2;
constexpr uint32_t S_OPK = 3;
constexpr uint32_t S_W_VAL = 4;
constexpr uint32_t S_SRC_GO = 5;
constexpr uint32_t S_SRC_W = 6;
constexpr uint32_t S_SRC_GV = 7;
constexpr uint32_t S_WF_PROD = 8;
constexpr uint32_t S_WF_CONS = 9;
constexpr uint32_t S_GVEC = 10;
constexpr uint32_t S_RING_GO = 11;
constexpr uint32_t S_W_RDY0 = 16;    // 16..25
constexpr uint32_t S_MARR = 26;
constexpr uint32_t S_MGO = 27;
constexpr uint32_t S_SRC_MGO = 28;
constexpr uint32_t S_KV_ARR_K = 29;
constexpr uint32_t S_KV_ARR_V = 30;
constexpr uint32_t S_SRC_KVA = 31;
constexpr uint32_t S_RP0 = 32;       // 32..38
constexpr uint32_t S_SRC_RP = 39;
constexpr uint32_t S_RN0 = 40;       // 40..46
constexpr uint32_t S_SRC_RN = 47;
constexpr uint32_t S_SHARE = 64;     // 64..127
constexpr uint32_t S_WORDS = 128;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_PT = 0;
constexpr uint32_t CT_MAX_PT = 1;
constexpr uint32_t CT_P = 2;
constexpr uint32_t CT_EPS = 3;
constexpr uint32_t CT_INV_D = 4;
constexpr uint32_t CT_INV_HD = 5;
constexpr uint32_t CT_ARENA = 6;
constexpr uint32_t CT_EAST_X = 7;
constexpr uint32_t CT_B0 = 8;       // 8..11: West banks
constexpr uint32_t CT_B4 = 12;      // 12..15: East banks
constexpr uint32_t CT_ACC = 16;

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
constexpr uint32_t R_NOCY0 = 14;     // 14..23
constexpr uint32_t R_QKV_PACK = 24;
constexpr uint32_t R_N = 25;

// ------------------------------------------------------------------ common runtime args
constexpr uint32_t C_K_ALL = 0;
constexpr uint32_t C_V_ALL = 1;
constexpr uint32_t C_TOK = 2;
constexpr uint32_t C_EMB = 3;
constexpr uint32_t C_MASK = 4;
constexpr uint32_t C_COS_P = 5;
constexpr uint32_t C_SIN_P = 6;
constexpr uint32_t C_PVEC = 7;
constexpr uint32_t C_CONST = 8;
constexpr uint32_t C_WU0 = 9;         // 9..44: 36 bfp8 8-bank West/East bank-local arenas
constexpr uint32_t C_NOCX0 = 45;      // 45..45+NCOL-1
constexpr uint32_t C_N = 45 + NCOL;

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t EAST_X = get_compile_time_arg_val(CT_EAST_X);
constexpr uint32_t VRING_POS = PT / 2;
constexpr uint32_t VRING_NEG = (PT - 1) / 2;

struct Op {
    uint32_t op, kind, what, layer;
    uint32_t nb, kt, np, piece, epi, ct, in0_8;
};

struct Lay {
    uint32_t in0, w, w_slots, s16, s32, o8, o16;
    uint32_t scr, r, d, q, kv, ss, p, m, op_;
    uint32_t tok, rm, stage;
};

FORCE_INLINE uint32_t split_we_n(uint32_t total, uint32_t x) {
    const uint32_t half = total >> 1;
    if (x < EAST_X) {
        return half / EAST_X + (x < (half % EAST_X) ? 1u : 0u);
    }
    const uint32_t ne = NCOL - EAST_X;
    const uint32_t lx = x - EAST_X;
    return half / ne + (lx < (half % ne) ? 1u : 0u);
}
FORCE_INLINE uint32_t split_we_0(uint32_t total, uint32_t x) {
    const uint32_t half = total >> 1;
    if (x < EAST_X) {
        return x * (half / EAST_X) + (x < (half % EAST_X) ? x : (half % EAST_X));
    }
    const uint32_t ne = NCOL - EAST_X;
    const uint32_t lx = x - EAST_X;
    return half + lx * (half / ne) + (lx < (half % ne) ? lx : (half % ne));
}
FORCE_INLINE uint32_t mm_pairs(const Op& o, uint32_t x) { return split_we_n(o.np, x); }
FORCE_INLINE uint32_t mm_pair0(const Op& o, uint32_t x) { return split_we_0(o.np, x); }
FORCE_INLINE uint32_t mm_nq(const Op& o) { return o.kt / o.piece; }

#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t MAX_PT = get_compile_time_arg_val(CT_MAX_PT);
constexpr uint32_t P_TOK = get_compile_time_arg_val(CT_P);

C3_OS Op describe(uint32_t op) {
    Op o{};
    o.op = op;
    uint32_t what = 0, layer = 0;
    if (op == 0) {
        what = W_EMBED;
    } else if (op < OP_L35) {
        layer = (op - OP_L0) / OPS_PER_LAYER;
        what = W_QKV + (op - OP_L0) % OPS_PER_LAYER;
    } else {
        layer = c3n::N_LAYERS - 1;
        what = W_QKV;
    }
    o.what = what;
    o.layer = layer;
    auto mm = [&](uint32_t kt, uint32_t np, uint32_t piece, uint32_t epi, uint32_t ct, uint32_t in0_8) {
        o.kind = K_MM;
        o.nb = PT;
        o.kt = kt;
        o.np = np;
        o.piece = piece;
        o.epi = epi;
        o.ct = ct;
        o.in0_8 = in0_8;
    };
    switch (what) {
        case W_EMBED: o.kind = K_EMBED; break;
        case W_QKV:   mm(c3n::D_T, 48, 16, E_NONE, 4, 0); break;
        case W_ATTN:  o.kind = K_ATTN; break;
        case W_O:     mm(c3n::NQ_T, c3n::D_T / 2, 32, E_NONE, 2, 0); break;
        case W_GU:    mm(c3n::D_T, c3n::I_T / 4, 8, E_SWIGLU, 8, 0); break;
        case W_DOWN:  mm(c3n::I_T, c3n::D_T / 2, 32, E_NONE, 2, 1); break;
        default:      o.kind = K_NOP; break;
    }
    return o;
}

C3_OS uint32_t mm_arena_off(const Op& o) {
    if (o.what == W_QKV) return 0;
    if (o.what == W_O) return 48u * W_PAGE_BYTES;
    if (o.what == W_GU) return (48u + 32u) * W_PAGE_BYTES;
    return (48u + 32u + 192u) * W_PAGE_BYTES;
}

C3_OS Lay layout(const Op& o) {
    Lay y{};
    y.stage = 0;
    if (o.what == W_EMBED) {
        y.tok = 262144;                        // P_TOK * 4 <= 1024 B -> 263,168
        y.rm = 263168;                         // 32 rows * 896 B = 28,672 -> 291,840
        y.s16 = 291840;                        // 14 * 2048 = 28,672 -> 320,512
        y.d = 320512;                          // 7 * 4096 = 28,672 -> 349,184
        y.r = 349184;                          // 12 * 4096 = 49,152 -> 398,336
        y.s32 = 398336;                        // 1 * 4096 = 4,096 -> 402,432
        y.o16 = L1_IN0_D;
    } else if (o.what == W_QKV) {
        y.in0 = L1_IN0_D;
        y.w_slots = 6;
        y.w = 262144;
        y.s16 = 679936;
        y.q = 696320;
        y.d = 704512;
        y.scr = 712704;
        y.o16 = 720896;                        // 20 * 2048 = 40,960 -> 761,856 < L1_Q (770,048)
    } else if (o.what == W_ATTN) {
        y.q = L1_Q;
        y.kv = L1_KV;
        y.o16 = L1_IN0_D;
        y.ss = 262144;                         // 2 * 8 * 2048 = 32,768 -> 294,912
        y.p = 294912;                          // 2 * 8 * 2048 = 32,768 -> 327,680
        y.m = 327680;                          // 2 * 2048 = 4,096 -> 331,776
        y.op_ = 331776;                        // 8 * 2048 = 16,384 -> 348,160
        y.scr = 348160;                        // 2 * 4096 = 8,192 -> 356,352 < L1_Q
    } else if (o.what == W_O) {
        y.in0 = L1_IN0_D;
        y.w_slots = 8;
        y.w = 262144;
        y.d = 819200;
        y.r = 847872;
        y.s32 = 897024;
        y.o16 = L1_IN0_D;
    } else if (o.what == W_GU) {
        y.in0 = L1_IN0_D;
        y.w_slots = 6;
        y.w = 262144;
        y.o8 = L1_HG;
    } else if (o.what == W_DOWN) {
        y.in0 = L1_HG;
        y.w_slots = 8;
        y.w = 0;
        y.d = 557056;
        y.r = 585728;
        y.s32 = 634880;
        y.o16 = L1_IN0_D;
    }
    return y;
}
#endif

}  // namespace cp
