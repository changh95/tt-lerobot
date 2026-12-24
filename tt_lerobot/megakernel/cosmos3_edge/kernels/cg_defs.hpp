// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (C3E_GEN_DENOISE) v2 persistent megakernel:
//   - 50/50 West/East Bank-Local 8-Bank DRAM Weight Feeder (~414 GB/s sustained, ZERO cross-half NoC!)
//   - 100% Collision-Free NoC-1 via lightweight BRISC mini-barrier (`mbar`) separating WF_Y=9 & output bursts!
//   - 100% L1-resident activations (CB_XRES_A/B ping-pong, L1_IN0_D, L1_HG, L1_Q, L1_KV) + fused RMSNorm!
//   - Sharded 28L bfp8 prefix KV cache in L1 (CB_KV_L1 on x=0..7, y=0..8 -> ZERO KV DRAM reads in loop!)
//   - Compact 8-tile BroadcastType::ROW CB_GVEC (all 28L QK-norm weights resident in 16 KB L1!)
//   - 1-pass rt=2 non-chunked ROW_MOP Joint Bidirectional GQA 2:1 Attention (ZERO p256 3-chunk cliff!)
//   - Local step/layer loop reading runtime CTRL_SCHED directly from CB_CTRL (ZERO CB_OPD mailbox!)
#pragma once
#include <cstdint>
#include "c3e_common.hpp"

#ifndef C3E_NCOL
#define C3E_NCOL 11
#endif

namespace cg {

constexpr uint32_t NCOL = C3E_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "C3E_GEN_DENOISE runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 9;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// Tile-aligned generation stream: 8 video tiles (256 rows) + 1 action tile (32 rows) = 9 tiles
constexpr uint32_t VID_T = 8;
constexpr uint32_t ACT_T = 1;
constexpr uint32_t GT = 9;
constexpr uint32_t PATCH_T = 6;     // 192 / 32
constexpr uint32_t ACT_DIM_T = 2;   // 64 / 32

constexpr uint32_t CTRL_HEADER_WORDS = 4;
constexpr uint32_t CTRL_WORDS_PER_STEP = 10;
constexpr uint32_t CTRL_TOTAL_WORDS = 512;
constexpr uint32_t CTRL_BYTES = CTRL_TOTAL_WORDS * 4;

constexpr uint32_t FEED_SLOT_STRIDE = 64 * c3e::T8;  // 69,632 B
constexpr uint32_t W_DEPTH = 8;
constexpr uint32_t ARENA_BYTES = 11 * 69632;         // 765,952 B (exact multiple of T8, T16, T32)

// ------------------------------------------------------------------ Circular Buffers (0..31, STRICT SPSC!)
// Arena-aliased dynamic CBs (share ONE CBDescriptor with CB_ARENA):
constexpr uint32_t CB_IN0    = 0;   // bf16 in0 (NCRISC->TRISC0)
constexpr uint32_t CB_IN08   = 1;   // bfp8 in0 (NCRISC->TRISC0)
constexpr uint32_t CB_W8     = 2;   // bfp8 weights (NCRISC->TRISC0)
constexpr uint32_t CB_W16    = 3;   // bf16 weights W_GEN_IN/OUT (NCRISC->TRISC0)
constexpr uint32_t CB_S16    = 4;   // bf16 side W_GEN_IN/OUT (NCRISC->TRISC0)
constexpr uint32_t CB_S32    = 5;   // fp32 RMS rstd (TRISC2->TRISC0, UnpackToDestFp32)
constexpr uint32_t CB_O8     = 6;   // bfp8 QKV K/V & UP H_G out (TRISC2->BRISC)
constexpr uint32_t CB_O16    = 7;   // bf16 QKV Q, RMS XN_G, ATTN CTX_G out (TRISC2->BRISC)
constexpr uint32_t CB_O32    = 8;   // fp32 W_GEN_OUT out (TRISC2->BRISC)
constexpr uint32_t CB_X32    = 9;   // fp32 W_GEN_IN input (NCRISC->TRISC0)
constexpr uint32_t CB_ODE32  = 10;  // fp32 W_GEN_OUT ODE state (NCRISC->TRISC0, UnpackToDestFp32)
constexpr uint32_t CB_STAT   = 11;  // fp32 RMS local sum_sq (TRISC2->BRISC)
constexpr uint32_t CB_R      = 12;  // fp32 RMS row stats gather (NCRISC->TRISC0)
constexpr uint32_t CB_D      = 13;  // fp32 partial sum_sq (TRISC2->TRISC0)
constexpr uint32_t CB_KSCR   = 14;  // fp32 QKV QK-norm rstd (TRISC2->TRISC0, UnpackToDestFp32)
constexpr uint32_t CB_QKV_Q  = 15;  // bf16 QKV head staging & ATTN O=P@V (TRISC2->TRISC0)
constexpr uint32_t CB_Q      = 16;  // bf16 ATTN Q (NCRISC->TRISC0)
constexpr uint32_t CB_KV8    = 17;  // bfp8 ATTN K|V (NCRISC->TRISC0)
constexpr uint32_t CB_SS     = 18;  // bf16 ATTN scores (TRISC2->TRISC0)
constexpr uint32_t CB_P      = 19;  // bf16 ATTN P=exp(S-m) (TRISC2->TRISC0)
constexpr uint32_t CB_M      = 20;  // bf16 ATTN row max (TRISC2->TRISC0)
constexpr uint32_t CB_SCR    = 21;  // fp32 ATTN inv_l (TRISC2->TRISC0)
constexpr uint32_t CB_ARENA  = 22;  // 765,952 B shared L1 arena
// Static resident CBs (23..31):
constexpr uint32_t CB_CONST  = 23;  // bf16 [3]
constexpr uint32_t CB_SYNC   = 24;  // raw sync words (64 * 16 B)
constexpr uint32_t CB_CTRL   = 25;  // raw runtime CTRL_SCHED (2048 B)
constexpr uint32_t CB_ROPE   = 26;  // bf16 [8] permanent [cos_g(4), sin_g(4)] for row y
constexpr uint32_t CB_GVEC   = 27;  // bf16 [8] permanent compact 28L [q_norm_s(4), k_norm(4)]
constexpr uint32_t CB_MASK_G = 28;  // bf16 [NKT] permanent mask_gen
constexpr uint32_t CB_XRES_A = 29;  // fp32 [8] ping-pong L1 residual (UnpackToDestFp32)
constexpr uint32_t CB_XRES_B = 30;  // fp32 [8] ping-pong L1 residual (UnpackToDestFp32)
constexpr uint32_t CB_KV_L1  = 31;  // bfp8 [4 * 8 * PT] sharded 28L prefix KV cache in L1!

// ------------------------------------------------------------------ Disjoint L1 Arena Offsets (<= 765,952 B)
constexpr uint32_t L1_IN0_D    = 0;       // 64 * T16 = 131,072 (0 .. 131,072: XN_G / CTX_G)
constexpr uint32_t L1_HG       = 452608;  // 288 * T8 = 313,344 (452,608 .. 765,952: H_G bfp8)
constexpr uint32_t L1_Q        = 589824;  // 8 * T16 = 16,384 (589,824 .. 606,208: ATTN Q)
constexpr uint32_t L1_KV       = 606208;  // 2 * NKT * 4 * T8 <= 147,968 (606,208 .. 754,176 <= 765,952)

// W_GEN_IN scratch (131,072 .. 358,400)
constexpr uint32_t OFF_GI_X32  = 131072;  // 6 * T32 = 24,576 -> 155,648
constexpr uint32_t OFF_GI_W16  = 155648;  // 8 * 6 * T16 = 98,304 -> 253,952
constexpr uint32_t OFF_GI_S16  = 253952;  // 17 * T16 = 34,816 -> 288,768
constexpr uint32_t OFF_GI_D    = 288768;  // 4 * T32 = 16,384 -> 305,152
constexpr uint32_t OFF_GI_R    = 305152;  // 12 * T32 = 49,152 -> 354,304
constexpr uint32_t OFF_GI_S32  = 354304;  // 1 * T32 = 4,096 -> 358,400

// W_QKV scratch (131,072 .. 545,792 < L1_Q = 589,824!)
constexpr uint32_t OFF_W_QKV   = 131072;  // 5 * 69,632 = 348,160 -> 479,232
constexpr uint32_t OFF_QKV_Q   = 479232;  // 4 * T16 = 8,192 -> 487,424
constexpr uint32_t OFF_QKV_D   = 487424;  // 1 * T32 = 4,096 -> 491,520
constexpr uint32_t OFF_QKV_SCR = 491520;  // 1 * T32 = 4,096 -> 495,616
constexpr uint32_t OFF_QKV_O16 = 495616;  // 16 * T16 = 32,768 -> 528,384
constexpr uint32_t OFF_QKV_O8  = 528384;  // 16 * T8 = 17,408 -> 545,792 < L1_Q!

// W_ATTN scratch (131,072 .. 299,008 < L1_Q!)
constexpr uint32_t OFF_AT_SS   = 131072;  // 2 * 17 * T16 = 69,632 -> 200,704
constexpr uint32_t OFF_AT_P    = 200704;  // 2 * 17 * T16 = 69,632 -> 270,336
constexpr uint32_t OFF_AT_M    = 270336;  // 2 * T16 = 4,096 -> 274,432
constexpr uint32_t OFF_AT_OP   = 274432;  // 8 * T16 = 16,384 -> 290,816
constexpr uint32_t OFF_AT_SCR  = 290816;  // 2 * T32 = 8,192 -> 299,008

// W_O scratch (131,072 .. 479,232 <= 765,952)
constexpr uint32_t OFF_W_O     = 131072;  // 8 * 34,816 = 278,528 -> 409,600
constexpr uint32_t OFF_WO_D    = 409600;  // 4 * T32 = 16,384 -> 425,984
constexpr uint32_t OFF_WO_R    = 425984;  // 12 * T32 = 49,152 -> 475,136
constexpr uint32_t OFF_WO_S32  = 475136;  // 1 * T32 = 4,096 -> 479,232

// W_UP scratch (131,072 .. 409,600 < L1_HG = 452,608!)
constexpr uint32_t OFF_W_UP    = 131072;  // 4 * 69,632 = 278,528 -> 409,600 < L1_HG!

// W_DOWN scratch (0 .. 438,272 < L1_HG = 452,608!)
constexpr uint32_t OFF_W_DOWN  = 0;       // 7 * 52,224 = 365,568
constexpr uint32_t OFF_WD_D    = 368640;  // 4 * T32 = 16,384 -> 385,024
constexpr uint32_t OFF_WD_R    = 385024;  // 12 * T32 = 49,152 -> 434,176
constexpr uint32_t OFF_WD_S32  = 434176;  // 1 * T32 = 4,096 -> 438,272 < L1_HG!

// W_GEN_OUT scratch (above L1_IN0_D = 0..131,072!)
constexpr uint32_t OFF_GO_W16  = 131072;  // 64 * T16 = 131,072 -> 262,144
constexpr uint32_t OFF_GO_S16  = 262144;  // 2 * T16 = 4,096 -> 266,240
constexpr uint32_t OFF_GO_S32  = 266240;  // 4 * T32 = 16,384 -> 282,624
constexpr uint32_t OFF_GO_O32  = 282624;  // 4 * T32 = 16,384 -> 299,008

// ------------------------------------------------------------------ Sync words (64 * 16 B = 1024 B)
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
constexpr uint32_t S_SRC_KV  = 12;
constexpr uint32_t S_KVF0    = 13;
constexpr uint32_t S_NSTEPS  = 14;
constexpr uint32_t S_W_RDY0  = 16;  // 16..25
constexpr uint32_t S_RX0     = 28;  // 28..39
constexpr uint32_t S_RTOK    = 40;  // NOC_1 East right-to-left row multicast token chain
constexpr uint32_t S_RTOK0   = 41;  // NOC_0 West left-to-right row multicast token chain
constexpr uint32_t S_NC_MCAST = 42; // local BRISC->NCRISC dual-NoC trigger
constexpr uint32_t S_SRC_R0  = 43;  // NOC_0 stat flag source word
constexpr uint32_t S_NC_STAT = 44;  // local NCRISC->BRISC stat-sent ack
constexpr uint32_t S_SRC_W0  = 48;  // 48..55 (8-slot ring for pipelined feed_w_mcast flags)
constexpr uint32_t S_WORDS   = 64;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_PT     = 0;
constexpr uint32_t CT_MAX_PT = 1;
constexpr uint32_t CT_EPS    = 2;
constexpr uint32_t CT_INV_D  = 3;
constexpr uint32_t CT_INV_HD = 4;
constexpr uint32_t CT_EAST_X = 5;
constexpr uint32_t CT_B0     = 6;   // 6..9: West DRAM bank IDs
constexpr uint32_t CT_B4     = 10;  // 10..13: East DRAM bank IDs
constexpr uint32_t CT_ACC    = 14;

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
constexpr uint32_t C_CTRL   = 0;
constexpr uint32_t C_TEMB   = 1;
constexpr uint32_t C_X_VID  = 2;
constexpr uint32_t C_XL_VID = 3;
constexpr uint32_t C_M0_VID = 4;
constexpr uint32_t C_M1_VID = 5;
constexpr uint32_t C_X_ACT  = 6;
constexpr uint32_t C_XL_ACT = 7;
constexpr uint32_t C_M0_ACT = 8;
constexpr uint32_t C_M1_ACT = 9;
constexpr uint32_t C_K_ALL  = 10;
constexpr uint32_t C_V_ALL  = 11;
constexpr uint32_t C_MASK_G = 12;
constexpr uint32_t C_COS_G  = 13;
constexpr uint32_t C_SIN_G  = 14;
constexpr uint32_t C_VMASK  = 15;
constexpr uint32_t C_AMASK  = 16;
constexpr uint32_t C_W_V2L  = 17;
constexpr uint32_t C_B_V2L  = 18;
constexpr uint32_t C_W_A2L  = 19;
constexpr uint32_t C_B_A2L  = 20;
constexpr uint32_t C_W_L2V  = 21;
constexpr uint32_t C_B_L2V  = 22;
constexpr uint32_t C_W_L2A  = 23;
constexpr uint32_t C_B_L2A  = 24;
constexpr uint32_t C_GVEC   = 25;
constexpr uint32_t C_CONST  = 26;
constexpr uint32_t C_WG0    = 27;   // 27..54: 28 bfp8 8-bank West/East bank-local arenas
constexpr uint32_t C_NOCX0  = 55;   // 55..55+NCOL-1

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
            return {c3e::NQ_T, 32, 16, 4, split_we_n(32, x), split_we_0(32, x), 2, 8, OFF_W_O, OFF_AR_O};
        case MM_UP:
            return {c3e::D_T, 72, 16, 4, split_we_n(72, x), split_we_0(72, x), 4, 4, OFF_W_UP, OFF_AR_UP};
        default:  // MM_DOWN
            return {c3e::I_T, 32, 24, 12, split_we_n(32, x), split_we_0(32, x), 2, 7, OFF_W_DOWN, OFF_AR_DOWN};
    }
}

FORCE_INLINE constexpr bool is_gen_out_core(uint32_t x, uint32_t y) {
    return (y < VID_T && x < PATCH_T) || (y == VID_T && x < ACT_DIM_T);
}

}  // namespace cg
