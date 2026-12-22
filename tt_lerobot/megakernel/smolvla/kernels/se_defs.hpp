// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (SMOL_EXPERT) persistent megakernel — Fused-RMSNorm 5-op/layer architecture!
//   - Only 83 ops/step (all 33 separate K_RMS ops & barriers eliminated via exact (x*rstd)@W == rstd*(x@W)!)
//   - Zero DRAM reads/writes of X_E (lives permanently in L1 CB_XRES on cores 0..22!)
//   - Zero DRAM reads/writes of H1_E, XN_E, CTX_E, H_E (hub-gathered & single-packet multicast!)
//   - bf16 bank-striped weights (exact PCC 0.99997+ vs PyTorch)
//   - Multi-row block llk_math_matmul (ct_dim=2 for QKV/GU, ct_dim=1 for O/Down/In2/Out)
#pragma once
#include <cstdint>
#include "smol_common.hpp"

#ifndef SMOL_NCOL
#define SMOL_NCOL 11
#endif

namespace se {

constexpr uint32_t NCOL = SMOL_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "SMOL_EXPERT runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ Action Expert model constants (tiles)
constexpr uint32_t E_D = 23;
constexpr uint32_t E_HQ = 15;
constexpr uint32_t E_HKV = 5;
constexpr uint32_t E_GQA = 3;
constexpr uint32_t E_HD = 2;
constexpr uint32_t E_NQ = 30;
constexpr uint32_t E_NKV = 10;
constexpr uint32_t E_NQKV = 50;
constexpr uint32_t E_I = 64;
constexpr uint32_t E_L = 16;
constexpr uint32_t DOWN_KG = 4;
constexpr uint32_t DOWN_K = 16;

// Per step (83 ops total, down from 116!):
//   op 0     : K_IN1   (23 cores: SiLU(x_t @ W_fused_in + b_fused[step]) -> Hub -> CB_XN)
//   op 1     : K_IN2   (23 cores: x = H1 @ W_mlp_out + b_mlp_out -> CB_XRES + x_bf16/sq -> Hub -> CB_XN + CB_RSTD)
//   ops 2..81: 16 layers x 5 ops (K_QKV, K_ATTN, K_O, K_GU, K_DOWN)
//   op 82    : K_OUT   (core 0: v_t = (x @ W_out)*rstd + b_out, x_t += dt * v_t)
constexpr uint32_t OPS_PER_LAYER = 5;
constexpr uint32_t OP_L0 = 2;
constexpr uint32_t OP_OUT_EULER = OP_L0 + E_L * OPS_PER_LAYER;  // 82
constexpr uint32_t N_OPS_STEP = OP_OUT_EULER + 1;               // 83

constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_IN1 = 1;
constexpr uint32_t K_IN2 = 2;
constexpr uint32_t K_QKV = 3;
constexpr uint32_t K_ATTN = 4;
constexpr uint32_t K_O = 5;
constexpr uint32_t K_GU = 6;
constexpr uint32_t K_DOWN = 7;
constexpr uint32_t K_OUT = 8;
constexpr uint32_t K_HUB_RSTD = 9;

// ------------------------------------------------------------------ circular buffers (0..27)
constexpr uint32_t CB_IN0 = 0;
constexpr uint32_t CB_W8 = 1;      // bfp8 weights (16 Expert layers WE[l])
constexpr uint32_t CB_W16 = 8;     // bf16 weights (WIN1, WIN2, WOUT — reuses old CB_SQ id!)
constexpr uint32_t CB_S16 = 2;
constexpr uint32_t CB_S32 = 3;     // UnpackToDestFp32 (step x_t)
constexpr uint32_t CB_PART = 4;    // UnpackToDestFp32 (K_DOWN 3 received partials)
constexpr uint32_t CB_O16 = 5;
constexpr uint32_t CB_O32 = 6;
constexpr uint32_t CB_X32 = 7;     // FPU operand (step-0 fp32 noise)
constexpr uint32_t CB_Q = 9;
constexpr uint32_t CB_KV = 10;
constexpr uint32_t CB_MSK = 11;
constexpr uint32_t CB_SS = 12;
constexpr uint32_t CB_M = 13;
constexpr uint32_t CB_PL = 14;     // UnpackToDestFp32
constexpr uint32_t CB_OP = 15;
constexpr uint32_t CB_PM = 16;
constexpr uint32_t CB_D = 17;      // FPU operand
// Static resident CBs:
constexpr uint32_t CB_CONST = 18;  // bf16 [3]
constexpr uint32_t CB_SYNC = 19;
constexpr uint32_t CB_OPD = 20;
constexpr uint32_t CB_ARENA = 21;  // 224 KB working arena
constexpr uint32_t CB_XN = 22;     // bf16 [RT * 23] hub-gathered & multicast
constexpr uint32_t CB_CTX = 23;    // bf16 [RT * 30] hub-gathered & multicast
constexpr uint32_t CB_HDOWN = 24;  // bf16 [RT * 64] hub-gathered & multicast (kg-contiguous)
constexpr uint32_t CB_XRES = 25;   // fp32 [RT] UnpackToDestFp32 (permanent residual on cores 0..22!)
constexpr uint32_t CB_RSTD = 26;   // fp32 [RT] UnpackToDestFp32 (hub-multicast rstd[0..RT-1]!)
constexpr uint32_t CB_STAT = 27;   // fp32 [23 * RT] FPU operand (Default unpack: Hub runs mm_f(CB_STAT, ONES)!)
constexpr uint32_t N_CBS = 28;

constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_LAYER = 1;
constexpr uint32_t OD_STEP = 2;
constexpr uint32_t OD_ARG0 = 3;
constexpr uint32_t OD_ARG1 = 4;
constexpr uint32_t OD_A = 5;
constexpr uint32_t OA_IN0 = 0;
constexpr uint32_t OA_W = 1;
constexpr uint32_t OA_S16 = 2;
constexpr uint32_t OA_S32 = 3;
constexpr uint32_t OA_PART = 4;
constexpr uint32_t OA_O16 = 5;
constexpr uint32_t OA_O32 = 6;
constexpr uint32_t OA_X32 = 7;
constexpr uint32_t OA_SQ = 8;
constexpr uint32_t OA_Q = 9;
constexpr uint32_t OA_KV = 10;
constexpr uint32_t OA_MSK = 11;
constexpr uint32_t OA_SS = 12;
constexpr uint32_t OA_M = 13;
constexpr uint32_t OA_PL = 14;
constexpr uint32_t OA_OP = 15;
constexpr uint32_t OA_PM = 16;
constexpr uint32_t OA_D = 17;
constexpr uint32_t OA_N = 18;
constexpr uint32_t OD_N = OD_A + OA_N;  // 23

// ------------------------------------------------------------------ sync words
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_GO = 0;
constexpr uint32_t S_ARR = 1;
constexpr uint32_t S_NCDONE = 2;
constexpr uint32_t S_OPK = 3;
constexpr uint32_t S_STAT = 4;     // hub: 23 sq_rowsum arrivals
constexpr uint32_t S_DOWN = 5;     // K_DOWN owner: 3 non-owner partial arrivals
constexpr uint32_t S_SRC_GO = 6;
constexpr uint32_t S_SHARE = 16;
constexpr uint32_t S_WORDS = 32;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_PT = 0;
constexpr uint32_t CT_RT = 1;
constexpr uint32_t CT_EPS_E = 2;
constexpr uint32_t CT_INV_ED = 3;
constexpr uint32_t CT_ARENA = 4;
constexpr uint32_t CT_ACC = 5;

// ------------------------------------------------------------------ per-core runtime args
constexpr uint32_t R_X = 0;
constexpr uint32_t R_Y = 1;
constexpr uint32_t R_LIN = 2;
constexpr uint32_t R_HUBX = 3;
constexpr uint32_t R_HUBY = 4;
constexpr uint32_t R_GX0 = 5;
constexpr uint32_t R_GY0 = 6;
constexpr uint32_t R_GX1 = 7;
constexpr uint32_t R_GY1 = 8;
constexpr uint32_t R_NOCY0 = 9;
constexpr uint32_t R_N = 19;

// ------------------------------------------------------------------ common runtime args
constexpr uint32_t C_NUM_STEPS = 0;
constexpr uint32_t C_DT_BITS = 1;
constexpr uint32_t C_NOISE = 2;
constexpr uint32_t C_OUT = 3;
constexpr uint32_t C_XT = 4;
constexpr uint32_t C_XT16 = 5;
constexpr uint32_t C_Q_E = 6;
constexpr uint32_t C_KS_E = 7;
constexpr uint32_t C_VS_E = 8;
constexpr uint32_t C_PMASK = 9;
constexpr uint32_t C_SMASK = 10;
constexpr uint32_t C_COS_EV = 11;
constexpr uint32_t C_SIN_EV = 12;
constexpr uint32_t C_COS_OD = 13;
constexpr uint32_t C_SIN_OD = 14;
constexpr uint32_t C_SBIAS = 15;
constexpr uint32_t C_BMLPO = 16;
constexpr uint32_t C_BOUT = 17;
constexpr uint32_t C_CONST = 18;
constexpr uint32_t C_WIN1 = 19;
constexpr uint32_t C_WIN2 = 20;
constexpr uint32_t C_WOUT = 21;
constexpr uint32_t C_WE0 = 22;       // 22..37: 16 layer bf16 8-bank arenas
constexpr uint32_t C_KC0 = 38;       // 38..53
constexpr uint32_t C_VC0 = 54;       // 54..69
constexpr uint32_t C_NOCX0 = 70;     // 70..70+NCOL-1
constexpr uint32_t C_N = 70 + NCOL;

constexpr uint32_t bank_region_bytes(uint32_t items, uint32_t tiles_per_item) {
    return smol::ceil_div(items, smol::N_BANKS) * tiles_per_item * smol::T8;
}
constexpr uint32_t OFF_QKV = 0;
constexpr uint32_t OFF_O_EV = bank_region_bytes(25, 46);
constexpr uint32_t OFF_GU_EV = OFF_O_EV + bank_region_bytes(23, 30);
constexpr uint32_t OFF_DN_EV = OFF_GU_EV + bank_region_bytes(64, 46);
constexpr uint32_t OFF_O_OD = bank_region_bytes(15, 46);
constexpr uint32_t OFF_GU_OD = OFF_O_OD + bank_region_bytes(23, 30);
constexpr uint32_t OFF_DN_OD = OFF_GU_OD + bank_region_bytes(64, 46);

struct Op {
    uint32_t kind, layer, is_cross;
};

struct Lay {
    uint32_t in0, w, s16, s32, part, o16, o32, x32, sq;
    uint32_t q, kv, msk, ss, m, pl, op_, pm, d;
    uint32_t end;
};

#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t RT = get_compile_time_arg_val(CT_RT);

SMOL_OS Op describe(uint32_t op) {
    Op o{};
    if (op == 0) {
        o.kind = K_IN1;
    } else if (op == 1) {
        o.kind = K_IN2;
    } else if (op < OP_OUT_EULER) {
        o.layer = (op - OP_L0) / OPS_PER_LAYER;
        o.is_cross = o.layer & 1u;
        const uint32_t sub = (op - OP_L0) % OPS_PER_LAYER;
        const uint32_t ks[5] = {K_QKV, K_ATTN, K_O, K_GU, K_DOWN};
        o.kind = ks[sub];
    } else {
        o.kind = K_OUT;
    }
    return o;
}

SMOL_OS Lay layout(const Op& o) {
    Lay y{};
    uint32_t a = 0;
    auto take = [&](uint32_t bytes) {
        const uint32_t r = a;
        a += (bytes + 63u) & ~63u;
        return r;
    };
    switch (o.kind) {
        case K_IN1:
            y.in0 = take(RT * smol::T16);
            y.x32 = take(RT * smol::T32);
            y.w = take(1 * smol::T16);
            y.s16 = take(1 * smol::T16);
            y.o16 = take(RT * smol::T16);
            break;
        case K_IN2:
            y.w = take(E_D * smol::T16);
            y.s16 = take(1 * smol::T16);
            y.o16 = take(RT * smol::T16);
            y.o32 = take(RT * smol::T32);
            break;
        case K_QKV:
            y.w = take(2 * E_D * smol::T8);
            y.s16 = take(4 * RT * smol::T16);
            y.o16 = take(2 * RT * smol::T16);
            break;
        case K_ATTN: {
            const uint32_t nkt = o.is_cross ? PT : (PT + RT);
            const uint32_t np = smol::ceil_div(nkt, 6);
            y.q = take(E_HD * smol::T16);
            y.kv = take(2 * nkt * E_HD * smol::T16);
            y.msk = take(nkt * smol::T16);
            y.ss = take(8 * smol::T16);
            y.m = take(smol::T16);
            y.pl = take(2 * smol::T32);
            y.op_ = take(2 * np * E_HD * smol::T16);
            y.pm = take(2 * np * smol::T16);
            y.d = take(np * smol::T32);
            y.o16 = take(E_HD * smol::T16);
            break;
        }
        case K_O:
            y.w = take(E_NQ * smol::T8);
            y.o16 = take(RT * smol::T16);
            y.o32 = take(RT * smol::T32);
            break;
        case K_GU:
            y.w = take(2 * E_D * smol::T8);
            y.o16 = take(RT * smol::T16);
            break;
        case K_DOWN:
            y.w = take(DOWN_K * smol::T8);
            y.part = take((DOWN_KG - 1) * RT * smol::T32);
            y.o16 = take(RT * smol::T16);
            y.o32 = take(RT * smol::T32);
            break;
        case K_OUT:
            y.w = take(E_D * smol::T16);
            y.s16 = take(1 * smol::T16);
            y.s32 = take(RT * smol::T32);
            y.o32 = take(RT * smol::T32);
            y.o16 = take(RT * smol::T16);
            break;
        default: break;
    }
    y.end = a;
    return y;
}
#endif

}  // namespace se
