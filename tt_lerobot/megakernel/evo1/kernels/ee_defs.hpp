// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (EVO_EXPERT) persistent megakernel: constants, op sequence, and L1 arena layouts.
// High-throughput design:
//   - Runtime (num_steps 1..32, dt) read from fixed-address 64 B DRAM ctrl buffer (zero trace recapture!)
//   - LN1 folded into W_Q, LN2 + time_emb folded into W_FF1 / b_ff1_step, norm_out folded into W_POOL ->
//     ALL 17 LayerNorms per step are 2-core zero-NoC-exchange pure unit LayerNorm!
//   - 64-core split-KV parallel cross-attention (16 heads*rows x 4 KV chunks)!
//   - Zero full-grid multicast congestion: fast DRAM scratch (xn_e, ctx_e, h_e) read in parallel with weights!
//   - Fast branchless SFPI ReLU + Chebyshev minimax Horner erf-GELU + fast SFPU exp!
#pragma once
#include <cstdint>
#include "evo_common.hpp"

#ifndef EVO_NCOL
#define EVO_NCOL 11
#endif

namespace ee {

constexpr uint32_t NCOL = EVO_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "EVO_EXPERT runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 8;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ FlowmatchingActionHead constants (tiles)
constexpr uint32_t E_D = 28;       // embed_dim 896
constexpr uint32_t E_HEADS = 8;    // 8 heads
constexpr uint32_t E_HD = 4;       // head_dim 112 padded -> 128
constexpr uint32_t E_NATT = 32;    // 8 * 4 = 1024 padded
constexpr uint32_t E_NKV = 64;     // [K(32) | V(32)] = 32 pairs
constexpr uint32_t E_FF = 112;     // 4 * 896 = 3584
constexpr uint32_t E_MLP = 32;     // hidden_dim = state_hidden_dim = 1024
constexpr uint32_t E_L = 8;        // 8 DiT blocks
constexpr uint32_t RT = 2;         // 64 action rows (H = 50)
constexpr uint32_t HORIZON = 50;
constexpr uint32_t FF2_KG = 4;     // FF2 K-groups: 4 * 28 = 112 tiles, 4 * 14 pairs = 56 cores
constexpr uint32_t FF2_K = 28;
constexpr uint32_t POOL_KG = 5;    // seq_pool_proj: 5 K-groups (10 rows/group) x 14 pairs = 70 cores
constexpr uint32_t POOL_ROWS = 10;
constexpr uint32_t POOL_CH = 14;   // 28 / 2 = 14 K-tiles per chunk
constexpr uint32_t PREKV_PIECE = 7;

// ------------------------------------------------------------------ op kinds
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_STATE1 = 1;
constexpr uint32_t K_STATE2 = 2;
constexpr uint32_t K_PREKV = 3;
constexpr uint32_t K_ACT1 = 4;
constexpr uint32_t K_ACT2 = 5;
constexpr uint32_t K_ACT3 = 6;
constexpr uint32_t K_LN = 7;
constexpr uint32_t K_Q = 8;
constexpr uint32_t K_XATTN = 9;
constexpr uint32_t K_O = 10;
constexpr uint32_t K_FF1 = 11;
constexpr uint32_t K_FF2 = 12;
constexpr uint32_t K_POOL = 13;
constexpr uint32_t K_MLP1 = 14;
constexpr uint32_t K_MLP2 = 15;

constexpr uint32_t N_OPS_ONCE = 2 + E_L;  // 10
constexpr uint32_t OPS_PER_LAYER = 7;
constexpr uint32_t OP_S_L0 = 3;
constexpr uint32_t OP_S_LNOUT = OP_S_L0 + E_L * OPS_PER_LAYER;  // 59
constexpr uint32_t N_OPS_STEP = OP_S_LNOUT + 4;                 // 63

// ------------------------------------------------------------------ circular buffers (0..23)
constexpr uint32_t CB_IN0 = 0;     // bf16 in0 (NCRISC -> TRISC_UNPACK)
constexpr uint32_t CB_W = 1;       // bfp8 weights (NCRISC -> TRISC_UNPACK)
constexpr uint32_t CB_S16 = 2;     // bf16 side (NCRISC -> TRISC_UNPACK)
constexpr uint32_t CB_S32 = 3;     // fp32 side (NCRISC -> TRISC_UNPACK, UnpackToDestFp32)
constexpr uint32_t CB_PART = 4;    // fp32 partials (NCRISC -> TRISC_UNPACK, UnpackToDestFp32)
constexpr uint32_t CB_O16 = 5;     // bf16 out (TRISC_PACK -> BRISC)
constexpr uint32_t CB_O32 = 6;     // fp32 out (TRISC_PACK -> BRISC)
constexpr uint32_t CB_X32 = 7;     // fp32 norm input (NCRISC -> TRISC_UNPACK)
constexpr uint32_t CB_SCR = 8;     // fp32 norm scratch (TRISC_PACK -> TRISC_UNPACK)
constexpr uint32_t CB_R = 9;       // fp32 norm stats (TRISC_PACK -> TRISC_UNPACK)
constexpr uint32_t CB_Q = 10;      // bf16 xattn Q
constexpr uint32_t CB_KV = 11;     // bf16 xattn chunk KV
constexpr uint32_t CB_MSK = 12;    // bf16 xattn chunk mask
constexpr uint32_t CB_SS = 13;     // bf16 xattn scores / P
constexpr uint32_t CB_M = 14;      // bf16 row max
constexpr uint32_t CB_PL = 15;     // fp32 chunk l (TRISC_PACK -> BRISC)
constexpr uint32_t CB_OP = 16;     // bf16 chunk O part (TRISC_PACK -> BRISC)
constexpr uint32_t CB_PM = 17;     // bf16 chunk m part (TRISC_PACK -> BRISC)
constexpr uint32_t CB_D = 18;      // fp32 merge weights (TRISC_PACK -> TRISC_UNPACK)
// Static resident CBs:
constexpr uint32_t CB_CONST = 19;  // bf16 resident constants (CST_N = 4)
constexpr uint32_t CB_SYNC = 20;
constexpr uint32_t CB_OPD = 21;
constexpr uint32_t CB_ARENA = 22;  // 352 KB working arena
constexpr uint32_t CB_INBUF = 23;  // bf16 [64 tiles = 128 KB] per-core activation buffer (LN mcast / DRAM in0)
constexpr uint32_t CB_O8 = 24;     // bfp8 out (K_PREKV TRISC_PACK -> BRISC -> bfp8 K/V caches!)
constexpr uint32_t N_CBS = 25;

constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_LAYER = 1;
constexpr uint32_t OD_STEP = 2;
constexpr uint32_t OD_ARG0 = 3;
constexpr uint32_t OD_ARG1 = 4;
constexpr uint32_t OD_ARG2 = 5;
constexpr uint32_t OD_A = 6;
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
constexpr uint32_t OD_N = OD_A + OA_N;  // 25

// ------------------------------------------------------------------ sync words
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_GO = 0;
constexpr uint32_t S_ARR = 1;
constexpr uint32_t S_NCDONE = 2;
constexpr uint32_t S_OPK = 3;
constexpr uint32_t S_W_VAL = 4;
constexpr uint32_t S_XATTN = 5;
constexpr uint32_t S_FF2 = 6;
constexpr uint32_t S_POOL = 7;
constexpr uint32_t S_VROW = 8;
constexpr uint32_t S_SRC_GO = 9;
constexpr uint32_t S_SRC_W = 10;
constexpr uint32_t S_SRC_I = 11;
constexpr uint32_t S_CTRL_RDY = 12;
constexpr uint32_t S_CTRL = 13;
constexpr uint32_t S_XATTN_SELF = 14;
constexpr uint32_t S_W_RDY0 = 16;  // 16..23
constexpr uint32_t S_IV0 = 24;     // 24..31
constexpr uint32_t S_SHARE = 44;   // 44..63
constexpr uint32_t S_WORDS = 64;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_PT = 0;
constexpr uint32_t CT_PKT = 1;
constexpr uint32_t CT_PK_NB = 2;
constexpr uint32_t CT_PK_RPB = 3;
constexpr uint32_t CT_EPS_E = 4;
constexpr uint32_t CT_INV_ED = 5;
constexpr uint32_t CT_ARENA = 6;
constexpr uint32_t CT_ACC = 7;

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
constexpr uint32_t C_CTRL = 0;
constexpr uint32_t C_FUSED_OUT = 1;
constexpr uint32_t C_STATE_IN = 2;
constexpr uint32_t C_CTX_MASK = 3;
constexpr uint32_t C_NOISE = 4;
constexpr uint32_t C_OUT = 5;
constexpr uint32_t C_XT = 6;
constexpr uint32_t C_XT16 = 7;
constexpr uint32_t C_X_E = 8;
constexpr uint32_t C_XN_E = 9;        // bf16 [64, 896] (56 tiles = 112 KB) DRAM scratch!
constexpr uint32_t C_CTX_E = 10;      // bf16 [64, 1024] (64 tiles = 128 KB) DRAM scratch!
constexpr uint32_t C_H_E = 11;        // bf16 [256, 896] (4*2*28 = 224 tiles, kg-contiguous) DRAM scratch!
constexpr uint32_t C_Q_E = 12;
constexpr uint32_t C_BFF1_STEP = 13;
constexpr uint32_t C_ACT_POS = 14;
constexpr uint32_t C_BST1 = 15;
constexpr uint32_t C_BST2 = 16;
constexpr uint32_t C_BACT1 = 17;
constexpr uint32_t C_BACT2 = 18;
constexpr uint32_t C_BACT3 = 19;
constexpr uint32_t C_EVEC = 20;
constexpr uint32_t C_BPOOL = 21;
constexpr uint32_t C_BMLP1 = 22;
constexpr uint32_t C_BMLP2 = 23;
constexpr uint32_t C_CONST = 24;
constexpr uint32_t C_WST1 = 25;
constexpr uint32_t C_WST2 = 26;
constexpr uint32_t C_WACT1 = 27;
constexpr uint32_t C_WACT2 = 28;
constexpr uint32_t C_WACT3 = 29;
constexpr uint32_t C_WPOOL = 30;
constexpr uint32_t C_WMLP1 = 31;
constexpr uint32_t C_WMLP2 = 32;
constexpr uint32_t C_WKV0 = 33;       // 33..40
constexpr uint32_t C_WE0 = 41;        // 41..48
constexpr uint32_t C_KC0 = 49;        // 49..56
constexpr uint32_t C_VC0 = 57;        // 57..64
constexpr uint32_t C_NOCX0 = 65;      // 65..65+NCOL-1
constexpr uint32_t C_N = 65 + NCOL;

constexpr uint32_t EV_BKV = 0;
constexpr uint32_t EV_BQ = 64;
constexpr uint32_t EV_BO = 96;
constexpr uint32_t EV_BFF2 = 124;
constexpr uint32_t EV_N = 152;

constexpr uint32_t bank_region_bytes(uint32_t items, uint32_t tiles_per_item) {
    return evo::ceil_div(items, evo::N_BANKS) * tiles_per_item * evo::T8;
}
constexpr uint32_t OFF_Q = 0;
constexpr uint32_t OFF_O = OFF_Q + bank_region_bytes(16, 2 * E_D);
constexpr uint32_t OFF_FF1 = OFF_O + bank_region_bytes(E_D, E_NATT);
constexpr uint32_t OFF_FF2 = OFF_FF1 + bank_region_bytes(E_FF / 2, 2 * E_D);

constexpr uint32_t PREKV_W_BUDGET = 131072;

FORCE_INLINE uint32_t split_n(uint32_t total, uint32_t c) { return total / NCOL + (c < total % NCOL ? 1 : 0); }
FORCE_INLINE uint32_t split_0(uint32_t total, uint32_t c) {
    return c * (total / NCOL) + (c < total % NCOL ? c : total % NCOL);
}

struct Op {
    uint32_t kind, layer;
};

struct Lay {
    uint32_t in0, w, w_slots, s16, s32, part, o16, o32;
    uint32_t x32, scr, r, q, kv, msk, ss, m, pl, op_, pm, d;
    uint32_t stage, vraw, row_tmp, end;
};

#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t PKT = get_compile_time_arg_val(CT_PKT);
constexpr uint32_t PK_NB = get_compile_time_arg_val(CT_PK_NB);
constexpr uint32_t PK_RPB = get_compile_time_arg_val(CT_PK_RPB);
constexpr uint32_t XATTN_NP = evo::ceil_div(PKT, 6);

EVO_OS Op describe_once(uint32_t op) {
    Op o{};
    if (op == 0) {
        o.kind = K_STATE1;
    } else if (op == 1) {
        o.kind = K_STATE2;
    } else {
        o.kind = K_PREKV;
        o.layer = op - 2;
    }
    return o;
}

EVO_OS Op describe_step(uint32_t op) {
    Op o{};
    if (op == 0) {
        o.kind = K_ACT1;
    } else if (op == 1) {
        o.kind = K_ACT2;
    } else if (op == 2) {
        o.kind = K_ACT3;
    } else if (op < OP_S_LNOUT) {
        o.layer = (op - OP_S_L0) / OPS_PER_LAYER;
        const uint32_t s = (op - OP_S_L0) % OPS_PER_LAYER;
        const uint32_t ks[7] = {K_LN, K_Q, K_XATTN, K_O, K_LN, K_FF1, K_FF2};
        o.kind = ks[s];
    } else if (op == OP_S_LNOUT) {
        o.kind = K_LN;
    } else if (op == OP_S_LNOUT + 1) {
        o.kind = K_POOL;
    } else if (op == OP_S_LNOUT + 2) {
        o.kind = K_MLP1;
    } else {
        o.kind = K_MLP2;
    }
    return o;
}

EVO_OS Lay layout(const Op& o) {
    Lay y{};
    uint32_t a = 0;
    auto take = [&](uint32_t bytes) {
        const uint32_t r = a;
        a += (bytes + 63u) & ~63u;
        return r;
    };
    switch (o.kind) {
        case K_STATE1:
            y.in0 = take(1 * evo::T16);
            y.w = take(1 * evo::T8);
            y.s16 = take(1 * evo::T16);
            y.o16 = take(1 * evo::T16);
            break;
        case K_STATE2:
            y.w = take(E_MLP * evo::T8);
            y.s16 = take(1 * evo::T16);
            y.o16 = take(1 * evo::T16);
            break;
        case K_PREKV: {
            const uint32_t pb = 2 * PREKV_PIECE * evo::T8;
            y.in0 = take(PK_RPB * E_D * evo::T16);
            y.w_slots = PREKV_W_BUDGET / pb;
            if (y.w_slots > 6) {
                y.w_slots = 6;
            }
            y.w = take(y.w_slots * pb);
            y.s16 = take(16 * evo::T16);
            y.o16 = take(4 * PK_RPB * evo::T8);  // bfp8 output for CB_O8!
            y.stage = 0;
            if (2 * pb > a) {
                a = 2 * pb;
            }
            break;
        }
        case K_ACT1:
            y.in0 = take(RT * evo::T16);
            y.x32 = take(RT * evo::T32);
            y.w = take(1 * evo::T8);
            y.s16 = take((1 + RT) * evo::T16);
            y.o16 = take(RT * evo::T16);
            break;
        case K_ACT2:
            y.w = take(E_D * evo::T8);
            y.s16 = take(1 * evo::T16);
            y.o16 = take(RT * evo::T16);
            break;
        case K_ACT3:
            y.w = take(E_D * evo::T8);
            y.s16 = take(1 * evo::T16);
            y.o32 = take(RT * evo::T32);
            break;
        case K_LN:
            y.x32 = take(E_D * evo::T32);
            y.o16 = take(E_D * evo::T16);  // 28 contiguous tiles (56 KB) -> 1 single mcast/core into CB_INBUF!
            y.scr = take(2 * evo::T32);
            y.r = take(2 * evo::T32);
            break;
        case K_Q:
            y.w = take(2 * E_D * evo::T8);
            y.s16 = take(2 * evo::T16);
            y.o16 = take(2 * RT * evo::T16);
            break;
        case K_XATTN:
            // 64-core split-KV (2 rows x 8 heads x 4 chunks) with bfp8 K/V caches (2x DRAM BW + 8x parallelism!)
            y.q = take(E_HD * evo::T16);
            y.kv = take(2 * 6 * E_HD * evo::T8);
            y.msk = take(6 * evo::T16);
            y.ss = take(6 * evo::T16);
            y.m = take(evo::T16);
            y.op_ = take(E_HD * evo::T16);
            y.pm = take(evo::T16);
            y.pl = take(evo::T32);
            y.in0 = take(XATTN_NP * E_HD * evo::T16);
            y.s16 = take(XATTN_NP * evo::T16);
            y.part = take(XATTN_NP * evo::T32);
            y.d = take(XATTN_NP * evo::T32);
            y.o16 = take(E_HD * evo::T16);
            break;
        case K_O:
            y.w = take(E_NATT * evo::T8);
            y.s16 = take(1 * evo::T16);
            y.s32 = take(RT * evo::T32);
            y.o32 = take(RT * evo::T32);
            break;
        case K_FF1:
            y.w = take(2 * E_D * evo::T8);
            y.s16 = take(2 * evo::T16);
            y.o16 = take(2 * RT * evo::T16);
            break;
        case K_FF2:
            y.w = take(2 * FF2_K * evo::T8);
            y.s16 = take(2 * evo::T16);
            y.s32 = take(2 * RT * evo::T32);
            y.part = take((FF2_KG - 1) * 2 * RT * evo::T32);
            y.o32 = take(2 * RT * evo::T32);
            break;
        case K_POOL:
            y.in0 = take(2 * POOL_CH * evo::T16);
            y.w = take(2 * 2 * POOL_CH * evo::T8);
            y.s16 = take(2 * evo::T16);
            y.part = take((POOL_KG - 1) * 2 * evo::T32);
            y.o32 = take(2 * evo::T32);
            y.o16 = take(2 * evo::T16);
            break;
        case K_MLP1:
            y.w = take(2 * E_D * evo::T8);
            y.s16 = take(2 * evo::T16);
            y.o16 = take(2 * evo::T16);
            break;
        case K_MLP2:
            y.w = take(E_MLP * evo::T8);
            y.s16 = take(1 * evo::T16);
            y.s32 = take(1 * evo::T32);
            y.part = take(1 * evo::T32);
            y.o32 = take(2 * evo::T32);
            y.o16 = take(1 * evo::T16);
            y.vraw = take(32 * 128);
            y.row_tmp = take(128);
            break;
        default: break;
    }
    y.end = a;
    return y;
}
#endif

}  // namespace ee
