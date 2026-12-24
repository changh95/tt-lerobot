// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (EVO_EXPERT) persistent megakernel — Step 2B Roofline Architecture:
//   - ONCE phase (11 ops): STATE1, STATE2, 8x PREKV, LOAD_KVC (loads 8L bfp8 K/V + mask + noise + zeros CB_POOL_IN0)
//   - STEP phase (num_steps = 1..32): ZERO global barriers, ZERO CB_OPD handoffs!
//     * NCRISC (NoC 0): continuous depth-8 trid per-core 8-bank weight/bias streaming (w8 + b16 + bff1)
//     * BRISC  (NoC 1): 100% L1-to-L1 activation exchanges with transitive/credit synchronization
//     * TRISC         : non-stop fixed-schedule compute with hoisted reconfig & LoFi @ONES/@IDENT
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

constexpr uint32_t ACT3_KG = 2;    // K_ACT3: 2 kg (14 K-tiles) x 14 pairs = 28 cores
constexpr uint32_t ACT3_K = 14;
constexpr uint32_t O_KG = 4;       // K_O: 4 kg (8 K-tiles) x 14 pairs = 56 cores
constexpr uint32_t O_K = 8;
constexpr uint32_t FF2_KG = 7;     // K_FF2: 7 kg (16 K-tiles) x 14 pairs = 98 cores (7 disjoint rects!)
constexpr uint32_t FF2_K = 16;
constexpr uint32_t POOL_KG = 7;    // K_POOL: 7 kg (8,7,7,7,7,7,7 rows) x 14 pairs = 98 cores
constexpr uint32_t POOL_CH = 14;   // 28 / 2 = 14 K-tiles per chunk
constexpr uint32_t PREKV_PIECE = 7;

// Weight ring streaming page geometry (4 bfp8 tiles/page = 4,352 B -> exact divisor of every op!)
constexpr uint32_t W8_PAGE_TILES = 4;
constexpr uint32_t W8_PAGE_BYTES = W8_PAGE_TILES * evo::T8;  // 4,352 B
constexpr uint32_t W8_RING_PAGES = 42;                       // 168 tiles = 182,784 B (>1.3 layers ahead!)
constexpr uint32_t B16_RING_PAGES = 8;                       // 8 tiles = 16,384 B
constexpr uint32_t BFF1_RING_PAGES = 8;                      // 8 pairs = 16 tiles = 32,768 B (ALL 8 layers ahead!)

// Ping-pong L1 broadcast offsets inside CB_INBUF (120 tiles: INBUF_0 = 56, INBUF_1 = 64)
constexpr uint32_t INBUF0_OFF = 0;
constexpr uint32_t INBUF1_OFF = 56 * evo::T16;

// Fixed non-overlapping STEP offsets inside CB_ARENA (376,832 B)
constexpr uint32_t SA_W = 0;                                             // 182,784 B (42*4 bfp8)
constexpr uint32_t SA_S16 = SA_W + W8_RING_PAGES * W8_PAGE_BYTES;        // 182,784 (+16,384 = 199,168)
constexpr uint32_t SA_BFF1 = SA_S16 + B16_RING_PAGES * evo::T16;         // 199,168 (+32,768 = 231,936)
constexpr uint32_t SA_O16 = SA_BFF1 + BFF1_RING_PAGES * 2 * evo::T16;    // 231,936 (+8,192 = 240,128)
constexpr uint32_t SA_O32 = SA_O16 + 4 * evo::T16;                       // 240,128 (+16,384 = 256,512)
constexpr uint32_t SA_SCR = SA_O32 + 4 * evo::T32;                       // 256,512 (+8,192 = 264,704)
constexpr uint32_t SA_LN_OUT = SA_SCR + 2 * evo::T32;                    // 264,704 (+16,384 = 281,088: own 2 + peer 2 fp32)
constexpr uint32_t SA_VRAW = SA_LN_OUT + 4 * evo::T32;                   // 281,088 (+4,096 = 285,184)
constexpr uint32_t SA_ROWTMP = SA_VRAW + 32 * 128;                       // 285,184 (+128 = 285,312)
// Strictly sequential shared scratch (49 KB for bf16 FF2 partials, 88 KB for XATTN NP=4):
constexpr uint32_t SA_SH32 = SA_ROWTMP + 128;                            // 285,312 (+88,064 = 373,376 < 376,832!)

// ------------------------------------------------------------------ ONCE op kinds (STEP has no op descriptors!)
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_STATE1 = 1;
constexpr uint32_t K_STATE2 = 2;
constexpr uint32_t K_PREKV = 3;
constexpr uint32_t K_LOAD_KVC = 4;
constexpr uint32_t N_OPS_ONCE = 2 + E_L + 1;  // 11

// ------------------------------------------------------------------ circular buffers (0..34)
constexpr uint32_t CB_IN0 = 0;       // bf16 in0 (BRISC -> TRISC in STEP)
constexpr uint32_t CB_W = 1;         // bfp8 weights (NCRISC -> TRISC)
constexpr uint32_t CB_S16 = 2;       // bf16 static bias ring (NCRISC -> TRISC)
constexpr uint32_t CB_S32 = 3;       // fp32 residual side (BRISC -> TRISC, UnpackToDestFp32)
constexpr uint32_t CB_PART = 4;      // fp32 partials (BRISC -> TRISC, UnpackToDestFp32)
constexpr uint32_t CB_O16 = 5;       // bf16 out (TRISC -> BRISC)
constexpr uint32_t CB_O32 = 6;       // fp32 out (TRISC -> BRISC)
constexpr uint32_t CB_X32 = 7;       // fp32 norm input (BRISC -> TRISC, Default unpack)
constexpr uint32_t CB_SCR = 8;       // fp32 norm stats out (TRISC -> BRISC)
constexpr uint32_t CB_R = 9;         // fp32 norm stats gather (BRISC -> TRISC, Default unpack)
constexpr uint32_t CB_Q = 10;        // bf16 xattn Q (BRISC -> TRISC)
constexpr uint32_t CB_KV = 11;       // bfp8 xattn KV (BRISC -> TRISC)
constexpr uint32_t CB_MSK = 12;      // bf16 xattn mask (BRISC -> TRISC)
constexpr uint32_t CB_SS = 13;       // bf16 xattn scores / P (TRISC -> TRISC)
constexpr uint32_t CB_M = 14;        // bf16 row max (TRISC -> TRISC)
constexpr uint32_t CB_PL = 15;       // fp32 chunk l (UnpackToDestFp32)
constexpr uint32_t CB_OP = 16;       // bf16 chunk O part
constexpr uint32_t CB_PM = 17;       // bf16 chunk m part
constexpr uint32_t CB_D = 18;        // fp32 merge weights (TRISC -> TRISC)
// Static resident CBs:
constexpr uint32_t CB_CONST = 19;    // bf16 resident constants (CST_N = 4)
constexpr uint32_t CB_SYNC = 20;
constexpr uint32_t CB_OPD = 21;
constexpr uint32_t CB_ARENA = 22;    // 272 KB fixed STEP arena
constexpr uint32_t CB_INBUF = 23;    // bf16 120 tiles = INBUF_0 (56) + INBUF_1 (64)
constexpr uint32_t CB_O8 = 24;       // bfp8 out (K_PREKV)
constexpr uint32_t CB_STATS = 25;    // fp32 norm broadcast stats (BRISC -> TRISC, Default unpack)
constexpr uint32_t CB_XRES = 26;     // fp32 4 tiles (16 KB) L1-resident residual X_E on 14 owners
constexpr uint32_t CB_XTS = 27;      // fp32 2 tiles (8 KB): [0]=fp32 x_t on cores 0/1; [+T32]=2 bf16 x_t16
constexpr uint32_t CB_QBUF = 28;     // bf16 4 tiles (8 KB) L1 Q receive buffer on K_XATTN cores
constexpr uint32_t CB_CTX_MSK = 29;  // bf16 6 tiles (12 KB) L1-resident cross-attn mask
constexpr uint32_t CB_POOL_IN0 = 30; // bf16 2*14 tiles (56 KB) pre-zeroed K_POOL in0 ring
constexpr uint32_t CB_KVC = 31;      // bfp8 384 tiles (408 KB) L1-resident 8L K/V (also K_PREKV arena in ONCE!)
constexpr uint32_t CB_BFF1 = 32;     // bf16 per-step FF1 bias ring (NCRISC -> TRISC)
constexpr uint32_t CB_XPM = 33;      // bf16 remote K_XATTN m parts (BRISC -> TRISC)
constexpr uint32_t CB_NOISE_L1 = 34; // fp32 2 tiles (8 KB) initial noise for step 0 K_ACT1 (Default unpack)
constexpr uint32_t N_CBS = 35;

constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_LAYER = 1;
constexpr uint32_t OD_ARG0 = 2;
constexpr uint32_t OD_ARG1 = 3;
constexpr uint32_t OD_ARG2 = 4;
constexpr uint32_t OD_A = 5;
constexpr uint32_t OA_IN0 = 0;
constexpr uint32_t OA_W = 1;
constexpr uint32_t OA_S16 = 2;
constexpr uint32_t OA_O16 = 3;
constexpr uint32_t OA_N = 4;
constexpr uint32_t OD_N = OD_A + OA_N;  // 9

// ------------------------------------------------------------------ sync words (112 words x 16 B)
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
constexpr uint32_t S_ACT3 = 14;
constexpr uint32_t S_O_PART = 15;
constexpr uint32_t S_W_RDY0 = 16;   // 16..23
constexpr uint32_t S_IV0 = 24;      // 24..31
constexpr uint32_t S_LN_R0 = 32;
constexpr uint32_t S_LN_R1 = 33;
constexpr uint32_t S_LN_PEER = 34;
constexpr uint32_t S_LN_MDONE = 35;
constexpr uint32_t S_SRC_LN = 36;
constexpr uint32_t S_GATH0 = 37;
constexpr uint32_t S_GATH1 = 38;
constexpr uint32_t S_GATH_NEXT = 39;
constexpr uint32_t S_FF1_ARR = 40;
constexpr uint32_t S_XT_NEXT = 41;
// Barrier-free STEP dataflow flags:
constexpr uint32_t S_SRC_FLG = 42;
constexpr uint32_t S_ACT2_RDY = 43;
constexpr uint32_t S_ACT3_RDY = 44;
constexpr uint32_t S_Q_IN_RDY = 45;
constexpr uint32_t S_Q_ARR = 46;
constexpr uint32_t S_O_IN_RDY = 47;
constexpr uint32_t S_FF1_IN_RDY = 48;
constexpr uint32_t S_FF2_IN_RDY = 49;
constexpr uint32_t S_POOL_IN_RDY = 50;
constexpr uint32_t S_MLP1_IN_RDY = 51;
constexpr uint32_t S_MLP2_IN_RDY = 52;
constexpr uint32_t S_STEP_GO = 53;
constexpr uint32_t S_SHARE = 64;    // 64..96
constexpr uint32_t S_WORDS = 112;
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
constexpr uint32_t R_BANK = 24;
constexpr uint32_t R_W8_OFF = 25;
constexpr uint32_t R_W8_PAGES = 26;
constexpr uint32_t R_B16_OFF = 27;
constexpr uint32_t R_B16_PAGES = 28;
constexpr uint32_t R_N = 29;

// ------------------------------------------------------------------ common runtime args
constexpr uint32_t C_CTRL = 0;
constexpr uint32_t C_FUSED_OUT = 1;
constexpr uint32_t C_STATE_IN = 2;
constexpr uint32_t C_CTX_MASK = 3;
constexpr uint32_t C_NOISE = 4;
constexpr uint32_t C_OUT = 5;
constexpr uint32_t C_CTX_E = 6;       // bf16 [32, 1024] scratch for STATE1->STATE2 in ONCE only!
constexpr uint32_t C_BFF1_STEP = 7;
constexpr uint32_t C_BST1 = 8;
constexpr uint32_t C_BST2 = 9;
constexpr uint32_t C_BKV = 10;
constexpr uint32_t C_CONST = 11;
constexpr uint32_t C_WST1 = 12;
constexpr uint32_t C_WST2 = 13;
constexpr uint32_t C_W8_STREAM = 14;
constexpr uint32_t C_B16_STREAM = 15;
constexpr uint32_t C_WKV0 = 16;       // 16..23
constexpr uint32_t C_KC0 = 24;        // 24..31
constexpr uint32_t C_VC0 = 32;        // 32..39
constexpr uint32_t C_NOCX0 = 40;      // 40..40+NCOL-1
constexpr uint32_t C_N = 40 + NCOL;

constexpr uint32_t PREKV_W_BUDGET = 131072;

FORCE_INLINE uint32_t split_n(uint32_t total, uint32_t c) { return total / NCOL + (c < total % NCOL ? 1 : 0); }
FORCE_INLINE uint32_t split_0(uint32_t total, uint32_t c) {
    return c * (total / NCOL) + (c < total % NCOL ? c : total % NCOL);
}

// Disjoint 7-rectangle core map on 11x10 / 12x10 grid: kg in 0..6, p in 0..13 (98 active cores)
FORCE_INLINE bool core_to_kg_p(uint32_t x, uint32_t y, uint32_t& kg, uint32_t& p) {
    if (x < 7u) {
        kg = y >> 1;
        p = (y & 1u) * 7u + x;
        return true;
    }
    if (x < 11u && y < 4u) {
        const uint32_t pp = y * 4u + (x - 7u);
        if (pp < 14u) {
            kg = 5u;
            p = pp;
            return true;
        }
    }
    if (x < 11u && y >= 4u && y < 8u) {
        const uint32_t pp = (y - 4u) * 4u + (x - 7u);
        if (pp < 14u) {
            kg = 6u;
            p = pp;
            return true;
        }
    }
    kg = 7u;
    p = 0u;
    return false;
}

FORCE_INLINE void kg_rect_logical(uint32_t kg, uint32_t& lx0, uint32_t& ly0, uint32_t& lx1, uint32_t& ly1, uint32_t& ndst) {
    if (kg < 5u) {
        lx0 = 0u;
        ly0 = 2u * kg;
        lx1 = 6u;
        ly1 = 2u * kg + 1u;
        ndst = 14u;
    } else if (kg == 5u) {
        lx0 = 7u;
        ly0 = 0u;
        lx1 = 10u;
        ly1 = 3u;
        ndst = 16u;
    } else {
        lx0 = 7u;
        ly0 = 4u;
        lx1 = 10u;
        ly1 = 7u;
        ndst = 16u;
    }
}

FORCE_INLINE uint32_t pool_h0(uint32_t kg) { return (kg == 0u) ? 0u : (8u + (kg - 1u) * 7u); }
FORCE_INLINE uint32_t pool_nh(uint32_t kg) { return (kg == 0u) ? 8u : 7u; }

// Shared K_XATTN layout inside SA_SH32 (computed identically on BRISC and TRISC)
constexpr uint32_t PKT_CT = get_compile_time_arg_val(CT_PKT);
constexpr uint32_t XATTN_NP_CT = evo::ceil_div(PKT_CT, 6);
constexpr uint32_t XATTN_NREM = (XATTN_NP_CT > 1u) ? (XATTN_NP_CT - 1u) : 1u;
FORCE_INLINE void xattn_chunk_range(uint32_t ch, uint32_t& t0, uint32_t& n) {
    constexpr uint32_t base = PKT_CT / XATTN_NP_CT;
    constexpr uint32_t rem = PKT_CT % XATTN_NP_CT;
    n = base + (ch < rem ? 1u : 0u);
    t0 = ch * base + (ch < rem ? ch : rem);
}
constexpr uint32_t SA_X_SS = SA_SH32;
constexpr uint32_t SA_X_M = SA_X_SS + 6u * evo::T16;
constexpr uint32_t SA_X_OP = SA_X_M + 1u * evo::T16;
constexpr uint32_t SA_X_PM = SA_X_OP + E_HD * evo::T16;
constexpr uint32_t SA_X_PL = SA_X_PM + 1u * evo::T16;
constexpr uint32_t SA_X_D = SA_X_PL + 1u * evo::T32;
constexpr uint32_t SA_X_IN0 = SA_X_D + XATTN_NP_CT * evo::T32;
constexpr uint32_t SA_X_XPM = SA_X_IN0 + XATTN_NREM * E_HD * evo::T16;
constexpr uint32_t SA_X_PART = SA_X_XPM + XATTN_NREM * evo::T16;

struct Op {
    uint32_t kind, layer;
};

struct Lay {
    uint32_t in0, w, w_slots, s16, o16, stage, end;
};

#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t PKT = PKT_CT;
constexpr uint32_t PK_NB = get_compile_time_arg_val(CT_PK_NB);
constexpr uint32_t PK_RPB = get_compile_time_arg_val(CT_PK_RPB);
constexpr uint32_t XATTN_NP = XATTN_NP_CT;

EVO_OS Op describe_once(uint32_t op) {
    Op o{};
    if (op == 0) {
        o.kind = K_STATE1;
    } else if (op == 1) {
        o.kind = K_STATE2;
    } else if (op < 2 + E_L) {
        o.kind = K_PREKV;
        o.layer = op - 2;
    } else {
        o.kind = K_LOAD_KVC;
    }
    return o;
}

EVO_OS Lay layout_once(const Op& o) {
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
            y.o16 = take(4 * PK_RPB * evo::T8);
            y.stage = 0;
            if (2 * pb > a) {
                a = 2 * pb;
            }
            break;
        }
        default: break;
    }
    y.end = a;
    return y;
}
#endif

}  // namespace ee
