// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (C3E_PREFIX) v2 persistent megakernel:
//   - 50/50 West/East Bank-Local 8-Bank DRAM Weight Feeder (~414 GB/s sustained, ZERO cross-half NoC!)
//   - 100% Collision-Free NoC-1 via lightweight BRISC mini-barrier (`mbar`) separating WF_Y=9 & output bursts!
//   - 100% L1-resident activations (CB_XRES_A/B ping-pong, L1_IN0_D, L1_HG, L1_Q, L1_KV) + fused RMSNorm!
//   - 1-pass rt=2 non-chunked ROW_MOP causal GQA 2:1 Attention -> bfp8 K_ALL ([l,g,d,t]) & V_ALL ([l,g,t,d])!
#pragma once
#include <cstdint>
#include "c3e_common.hpp"

#ifndef C3E_NCOL
#define C3E_NCOL 11
#endif

namespace cp {

constexpr uint32_t NCOL = C3E_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "C3E_PREFIX runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 9;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

constexpr uint32_t FEED_SLOT_STRIDE = 64 * c3e::T8;  // 69,632 B
constexpr uint32_t W_DEPTH = 8;
constexpr uint32_t ARENA_BYTES = 10 * 69632;         // 696,320 B (exact multiple of T8, T16, T32)

// ------------------------------------------------------------------ Circular Buffers (0..28, STRICT SPSC!)
// Arena-aliased dynamic CBs (share ONE CBDescriptor with CB_ARENA):
constexpr uint32_t CB_IN0    = 0;   // bf16 in0 (NCRISC->TRISC0)
constexpr uint32_t CB_IN08   = 1;   // bfp8 in0 (NCRISC->TRISC0)
constexpr uint32_t CB_W8     = 2;   // bfp8 weights (NCRISC->TRISC0)
constexpr uint32_t CB_S16    = 3;   // bf16 embed tiles (NCRISC->TRISC0)
constexpr uint32_t CB_S32    = 4;   // fp32 RMS rstd (TRISC2->TRISC0, UnpackToDestFp32)
constexpr uint32_t CB_O8     = 5;   // bfp8 QKV K/V & UP H_U out (TRISC2->BRISC)
constexpr uint32_t CB_O16    = 6;   // bf16 QKV Q, RMS XN_U, ATTN CTX_U out (TRISC2->BRISC)
constexpr uint32_t CB_STAT   = 7;   // fp32 RMS local sum_sq (TRISC2->BRISC)
constexpr uint32_t CB_R      = 8;   // fp32 RMS row stats gather (NCRISC->TRISC0)
constexpr uint32_t CB_D      = 9;   // fp32 partial sum_sq (TRISC2->TRISC0)
constexpr uint32_t CB_KSCR   = 10;  // fp32 QKV K-norm rstd (TRISC2->TRISC0, UnpackToDestFp32)
constexpr uint32_t CB_QKV_Q  = 11;  // bf16 QKV head staging (TRISC2->TRISC0)
constexpr uint32_t CB_Q      = 12;  // bf16 ATTN Q (NCRISC->TRISC0)
constexpr uint32_t CB_KV8    = 13;  // bfp8 ATTN K|V (NCRISC->TRISC0)
constexpr uint32_t CB_SS     = 14;  // bf16 ATTN scores (TRISC2->TRISC0)
constexpr uint32_t CB_P      = 15;  // bf16 ATTN P=exp(S-m) (TRISC2->TRISC0)
constexpr uint32_t CB_M      = 16;  // bf16 ATTN row max (TRISC2->TRISC0)
constexpr uint32_t CB_OP     = 17;  // bf16 ATTN O=P@V (TRISC2->TRISC0)
constexpr uint32_t CB_SCR    = 18;  // fp32 ATTN inv_l (TRISC2->TRISC0)
constexpr uint32_t CB_ARENA  = 19;  // 696,320 B shared L1 arena
// Dedicated static resident CBs (20..27):
constexpr uint32_t CB_CONST  = 20;  // bf16 [3]
constexpr uint32_t CB_SYNC   = 21;  // raw sync words (128 * 16 B)
constexpr uint32_t CB_ROPE   = 22;  // bf16 [8] permanent [cos_p(4), sin_p(4)] for row y
constexpr uint32_t CB_KNORM  = 23;  // bf16 [4] permanent compact 28L k_norm_und_for_gen
constexpr uint32_t CB_MASKL1 = 24;  // bf16 [PT] permanent mask_2d row y
constexpr uint32_t CB_XRES_A = 25;  // fp32 [8] ping-pong L1 residual (UnpackToDestFp32)
constexpr uint32_t CB_XRES_B = 26;  // fp32 [8] ping-pong L1 residual (UnpackToDestFp32)

// ------------------------------------------------------------------ Disjoint L1 Arena Offsets (<= 696,320 B)
constexpr uint32_t L1_IN0_D    = 0;       // 64 * T16 = 131,072 (0 .. 131,072: XN_U / CTX_U)
constexpr uint32_t L1_HG       = 380928;  // 288 * T8 = 313,344 (380,928 .. 694,272: H_U bfp8)
constexpr uint32_t L1_Q        = 589824;  // 8 * T16 = 16,384 (589,824 .. 606,208: ATTN Q)
constexpr uint32_t L1_KV       = 606208;  // 2 * PT * 4 * T8 <= 69,632 (606,208 .. 675,840: ATTN K|V bfp8)

// W_EMBED scratch (above L1_IN0_D = 131,072)
constexpr uint32_t OFF_EMB_TOK = 131072;  // 2,048 B
constexpr uint32_t OFF_EMB_RM  = 133120;  // 32 * 512 = 16,384 B
constexpr uint32_t OFF_EMB_S16 = 151552;  // 8 * T16 = 16,384 B
constexpr uint32_t OFF_EMB_D   = 167936;  // 4 * T32 = 16,384 B
constexpr uint32_t OFF_EMB_R   = 184320;  // 12 * T32 = 49,152 B
constexpr uint32_t OFF_EMB_S32 = 233472;  // 1 * T32 = 4,096 B

// W_QKV scratch (131,072 .. 563,200 < L1_Q = 589,824!)
constexpr uint32_t OFF_W_QKV   = 131072;  // 5 * 69,632 = 348,160 -> 479,232
constexpr uint32_t OFF_QKV_Q   = 479232;  // 4 * T16 = 8,192 -> 487,424
constexpr uint32_t OFF_QKV_D   = 487424;  // 1 * T32 = 4,096 -> 491,520
constexpr uint32_t OFF_QKV_SCR = 491520;  // 1 * T32 = 4,096 -> 495,616
constexpr uint32_t OFF_QKV_O16 = 495616;  // 16 * T16 = 32,768 -> 528,384
constexpr uint32_t OFF_QKV_O8  = 528384;  // 32 * T8 = 34,816 -> 563,200 < L1_Q!

// W_ATTN scratch (131,072 .. 225,280 < L1_Q!)
constexpr uint32_t OFF_AT_SS   = 131072;  // 2 * 8 * T16 = 32,768 -> 163,840
constexpr uint32_t OFF_AT_P    = 163840;  // 2 * 8 * T16 = 32,768 -> 196,608
constexpr uint32_t OFF_AT_M    = 196608;  // 2 * T16 = 4,096 -> 200,704
constexpr uint32_t OFF_AT_OP   = 200704;  // 8 * T16 = 16,384 -> 217,088
constexpr uint32_t OFF_AT_SCR  = 217088;  // 2 * T32 = 8,192 -> 225,280

// W_O scratch (131,072 .. 410,624)
constexpr uint32_t OFF_W_O     = 131072;  // 6 * 34,816 = 208,896 -> 339,968
constexpr uint32_t OFF_WO_D    = 340992;  // 4 * T32 = 16,384 -> 357,376
constexpr uint32_t OFF_WO_R    = 357376;  // 12 * T32 = 49,152 -> 406,528
constexpr uint32_t OFF_WO_S32  = 406528;  // 1 * T32 = 4,096 -> 410,624

// W_UP scratch (131,072 .. 339,968 < L1_HG = 380,928!)
constexpr uint32_t OFF_W_UP    = 131072;  // 3 * 69,632 = 208,896 -> 339,968 < L1_HG!

// W_DOWN scratch (0 .. 331,776 < L1_HG = 380,928!)
constexpr uint32_t OFF_W_DOWN  = 0;       // 5 * 52,224 = 261,120
constexpr uint32_t OFF_WD_D    = 262144;  // 4 * T32 = 16,384 -> 278,528
constexpr uint32_t OFF_WD_R    = 278528;  // 12 * T32 = 49,152 -> 327,680
constexpr uint32_t OFF_WD_S32  = 327680;  // 1 * T32 = 4,096 -> 331,776 < L1_HG!

// ------------------------------------------------------------------ Sync words (128 * 16 B)
constexpr uint32_t STRIDE    = 16;
constexpr uint32_t S_GO      = 0;
constexpr uint32_t S_ARR     = 1;
constexpr uint32_t S_NCDONE  = 2;
constexpr uint32_t S_W_VAL   = 3;
constexpr uint32_t S_WF_PROD = 4;
constexpr uint32_t S_WF_CONS = 5;
constexpr uint32_t S_MARR    = 6;
constexpr uint32_t S_MGO     = 7;
constexpr uint32_t S_SRC_GO  = 8;
constexpr uint32_t S_SRC_MGO = 9;
constexpr uint32_t S_SRC_W   = 10;
constexpr uint32_t S_SRC_R   = 11;
constexpr uint32_t S_W_RDY0  = 16;  // 16..25 (up to 10 receiver rows)
constexpr uint32_t S_RX0     = 28;  // 28..39 (12 per-col RMSNorm stat flags)
constexpr uint32_t S_RTOK    = 40;  // per-row multicast token chain counter
constexpr uint32_t S_SRC_W0  = 48;  // 48..55 (8-slot ring for pipelined feed_w_mcast flags)
constexpr uint32_t S_WORDS   = 64;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_PT     = 0;
constexpr uint32_t CT_MAX_PT = 1;
constexpr uint32_t CT_P      = 2;
constexpr uint32_t CT_EPS    = 3;
constexpr uint32_t CT_INV_D  = 4;
constexpr uint32_t CT_INV_HD = 5;
constexpr uint32_t CT_EAST_X = 6;
constexpr uint32_t CT_B0     = 7;   // 7..10: West DRAM bank IDs
constexpr uint32_t CT_B4     = 11;  // 11..14: East DRAM bank IDs
constexpr uint32_t CT_ACC    = 15;

// ------------------------------------------------------------------ Per-core runtime args
constexpr uint32_t R_X        = 0;
constexpr uint32_t R_Y        = 1;
constexpr uint32_t R_LIN      = 2;
constexpr uint32_t R_WFX      = 3;
constexpr uint32_t R_WFY      = 4;
constexpr uint32_t R_HUBX     = 5;
constexpr uint32_t R_HUBY     = 6;
constexpr uint32_t R_COLX     = 7;
constexpr uint32_t R_ROWX0    = 8;
constexpr uint32_t R_ROWX1    = 9;
constexpr uint32_t R_GX0      = 10;
constexpr uint32_t R_GY0      = 11;
constexpr uint32_t R_GX1      = 12;
constexpr uint32_t R_GY1      = 13;
constexpr uint32_t R_NOCY0    = 14;  // 14..23
constexpr uint32_t R_QKV_PACK = 24;  // 5 x 6-bit head codes (0..15=Q, 16..23=K, 24..31=V)

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_K_ALL = 0;
constexpr uint32_t C_V_ALL = 1;
constexpr uint32_t C_TOK   = 2;
constexpr uint32_t C_EMB   = 3;
constexpr uint32_t C_MASK  = 4;
constexpr uint32_t C_COS_P = 5;
constexpr uint32_t C_SIN_P = 6;
constexpr uint32_t C_KNORM = 7;
constexpr uint32_t C_CONST = 8;
constexpr uint32_t C_WU0   = 9;    // 9..36
constexpr uint32_t C_NOCX0 = 37;   // 37..37+NCOL-1

// ------------------------------------------------------------------ Proportional West/East split & matmul descriptors
constexpr uint32_t EAST_X = get_compile_time_arg_val(CT_EAST_X);

FORCE_INLINE constexpr uint32_t west_groups(uint32_t total) {
    return (total * EAST_X + (NCOL >> 1)) / NCOL;
}
FORCE_INLINE constexpr uint32_t max_side_groups(uint32_t total) {
    const uint32_t w = west_groups(total);
    const uint32_t e = total - w;
    return (w > e) ? w : e;
}
FORCE_INLINE constexpr uint32_t split_we_n(uint32_t total, uint32_t x) {
    const uint32_t wt = west_groups(total);
    if (x < EAST_X) {
        return wt / EAST_X + (x < (wt % EAST_X) ? 1u : 0u);
    }
    const uint32_t et = total - wt;
    const uint32_t ne = NCOL - EAST_X;
    const uint32_t lx = x - EAST_X;
    return et / ne + (lx < (et % ne) ? 1u : 0u);
}
FORCE_INLINE constexpr uint32_t split_we_0(uint32_t total, uint32_t x) {
    const uint32_t wt = west_groups(total);
    if (x < EAST_X) {
        return x * (wt / EAST_X) + (x < (wt % EAST_X) ? x : (wt % EAST_X));
    }
    const uint32_t et = total - wt;
    const uint32_t ne = NCOL - EAST_X;
    const uint32_t lx = x - EAST_X;
    return wt + lx * (et / ne) + (lx < (et % ne) ? lx : (et % ne));
}

constexpr uint32_t MM_QKV  = 0;
constexpr uint32_t MM_O    = 1;
constexpr uint32_t MM_UP   = 2;
constexpr uint32_t MM_DOWN = 3;

struct MmSpec {
    uint32_t kt, ng, piece, nq, np, p0, ct, w_slots, dst_off, arena_off;
};

constexpr uint32_t OFF_AR_QKV  = 0;
constexpr uint32_t OFF_AR_O    = max_side_groups(32) * 1u * 64u * c3e::T8;
constexpr uint32_t OFF_AR_UP   = OFF_AR_O + max_side_groups(32) * 1u * 32u * c3e::T8;
constexpr uint32_t OFF_AR_DOWN = OFF_AR_UP + max_side_groups(72) * 1u * 64u * c3e::T8;

FORCE_INLINE constexpr MmSpec mm_spec(uint32_t which, uint32_t x) {
    switch (which) {
        case MM_QKV:
            return {c3e::D_T, 32, 16, 4, split_we_n(32, x), split_we_0(32, x), 4, 5, OFF_W_QKV, OFF_AR_QKV};
        case MM_O:
            return {c3e::NQ_T, 32, 16, 4, split_we_n(32, x), split_we_0(32, x), 2, 6, OFF_W_O, OFF_AR_O};
        case MM_UP:
            return {c3e::D_T, 72, 16, 4, split_we_n(72, x), split_we_0(72, x), 4, 3, OFF_W_UP, OFF_AR_UP};
        default:  // MM_DOWN
            return {c3e::I_T, 32, 24, 12, split_we_n(32, x), split_we_0(32, x), 2, 5, OFF_W_DOWN, OFF_AR_DOWN};
    }
}

}  // namespace cp
