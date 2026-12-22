// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (G05_EXPERT) persistent megakernel:
//   - 24L Qwen3.5 Flow Action Expert (chunk_size=32 -> RT=1!)
//   - Permanent-L1 residual CB_XRES (2-slot ping-pong, zero DRAM traffic for X_E!)
//   - Hub-gathered & single-packet multicast CB_XN (64 KB), CB_CTX (128 KB), CB_HDOWN (256 KB), CB_RSTD (4 KB)
//   - Exact FP32 AdaRMS (PiGemmaRMSNorm: scale, shift, gate) via precomputed per-step DRAM table
//   - Q-gate (sigmoid), QK-norm, partial RoPE (first 64/256 dims), 18 self-only + 6 cross+self Attn layers
//   - Runtime num_steps (1..16) & dt via common_runtime_args + action_dim_is_pad masking after every step
//   - STRICT immutable producer->consumer CB partitioning (0..29)
#pragma once
#include <cstdint>
#include "g05_common.hpp"

#ifndef G05_NCOL
#define G05_NCOL 11
#endif

namespace ge {

constexpr uint32_t NCOL = G05_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "G05_EXPERT runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ Action Expert constants (tiles)
constexpr uint32_t E_D = 32;          // hidden 1024
constexpr uint32_t E_I = 128;         // MLP 4096
constexpr uint32_t E_L = 24;          // 24 layers
constexpr uint32_t E_HQ = 8;          // 8 Q heads
constexpr uint32_t E_HKV = 2;         // 2 KV heads (GQA 4:1)
constexpr uint32_t E_GQA = 4;
constexpr uint32_t E_HD = 8;          // head_dim 256
constexpr uint32_t E_NQ = 64;         // 8 * 8
constexpr uint32_t E_NKV = 16;        // 2 * 8
constexpr uint32_t E_QKV_PAIRS = 80;  // [Q(32p) | Gate(32p) | K(8p) | V(8p)] = 80 pairs <= 110 cores!
constexpr uint32_t E_GU_CORES = 64;   // 64 cores x 2 output tiles = 128 tiles!
constexpr uint32_t DOWN_KG = 2;       // 2 K-groups of 64 tiles on 64 cores!
constexpr uint32_t DOWN_K = 64;
constexpr uint32_t E_ADA_VECS = 146;  // 24 * 6 + 2

// Per step (195 ops total):
//   op 0       : K_IN (32 cores: x_t @ W_in + b_in -> CB_XRES + x^2 -> Hub rstd)
//   ops 1..192 : 24 layers x 8 ops (K_ADANORM1, K_QKV, K_QKNORM, K_ATTN, K_O, K_ADANORM2, K_GU, K_DOWN)
//   op 193     : K_ADANORM_F (32 cores: final AdaRMS, pops CB_XRES -> Hub CB_XN)
//   op 194     : K_OUT (core 0: v_t = CB_XN @ W_out + b_out; x_{t+1} = (x_t + dt * v_t) * dim_valid_mask)
constexpr uint32_t OPS_PER_LAYER = 8;
constexpr uint32_t OP_L0 = 1;
constexpr uint32_t OP_ADAF = OP_L0 + E_L * OPS_PER_LAYER;  // 193
constexpr uint32_t OP_OUT = OP_ADAF + 1;                   // 194
constexpr uint32_t N_OPS_STEP = OP_OUT + 1;                // 195

constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_IN = 1;
constexpr uint32_t K_ADANORM = 2;
constexpr uint32_t K_QKV = 3;
constexpr uint32_t K_QKNORM = 4;
constexpr uint32_t K_ATTN = 5;
constexpr uint32_t K_O = 6;
constexpr uint32_t K_GU = 7;
constexpr uint32_t K_DOWN = 8;
constexpr uint32_t K_OUT = 9;
constexpr uint32_t K_HUB_RSTD = 10;

// ------------------------------------------------------------------ circular buffers (0..29)
// Group 1: STRICTLY NCRISC -> TRISC0 (0..10, 29)
constexpr uint32_t CB_IN0 = 0;     // bf16 (CB_XN / CB_CTX / CB_HDOWN alias)
constexpr uint32_t CB_W8 = 1;      // bfp8 layer weights
constexpr uint32_t CB_W16 = 2;     // bf16 W_in / W_out
constexpr uint32_t CB_S16 = 3;     // bf16 biases / AdaRMS s,b,g / QK-norm w+RoPE
constexpr uint32_t CB_S32 = 4;     // fp32 UnpackToDestFp32 (K_OUT x_t + dim_valid_mask)
constexpr uint32_t CB_PART = 5;    // fp32 UnpackToDestFp32 (K_DOWN kg=1 partial)
constexpr uint32_t CB_Q = 6;       // bf16 (K_QKNORM head; K_ATTN Q+Gate)
constexpr uint32_t CB_KV = 7;      // bf16 (K_ATTN K+V)
constexpr uint32_t CB_MSK = 8;     // bf16 (K_ATTN mask)
constexpr uint32_t CB_RSTD = 9;    // fp32 UnpackToDestFp32 (static 1t Hub-multicast rstd!)
constexpr uint32_t CB_STAT = 10;   // fp32 FPU (static 32t on Hub: collects x^2)
constexpr uint32_t CB_X32 = 29;    // fp32 FPU (K_IN x_t input!)
// Group 2: STRICTLY TRISC2 -> BRISC (11..12)
constexpr uint32_t CB_O16 = 11;    // bf16
constexpr uint32_t CB_O32 = 12;    // fp32
// Group 3: STRICTLY TRISC2 -> TRISC0 (13..21)
constexpr uint32_t CB_XRES = 13;   // fp32 UnpackToDestFp32 (static 2t permanent residual on cores 0..31!)
constexpr uint32_t CB_SS = 14;     // bf16
constexpr uint32_t CB_M = 15;      // bf16
constexpr uint32_t CB_PL = 16;     // fp32 UnpackToDestFp32
constexpr uint32_t CB_OP = 17;     // bf16
constexpr uint32_t CB_PM = 18;     // bf16
constexpr uint32_t CB_D = 19;      // fp32 FPU
constexpr uint32_t CB_IR = 20;     // fp32 FPU (K_QKNORM sq_sum)
constexpr uint32_t CB_SCR = 21;    // fp32 FPU (K_QKNORM rstd)
// Group 4: Static CBs (22..28)
constexpr uint32_t CB_CONST = 22;  // bf16 (3 tiles)
constexpr uint32_t CB_SYNC = 23;
constexpr uint32_t CB_OPD = 24;
constexpr uint32_t CB_ARENA = 25;  // 448 KB working arena
constexpr uint32_t CB_XN = 26;     // bf16 (32 tiles = 64 KB)
constexpr uint32_t CB_CTX = 27;    // bf16 (64 tiles = 128 KB)
constexpr uint32_t CB_HDOWN = 28;  // bf16 (128 tiles = 256 KB)
constexpr uint32_t N_CBS = 30;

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
constexpr uint32_t OA_Q = 8;
constexpr uint32_t OA_KV = 9;
constexpr uint32_t OA_MSK = 10;
constexpr uint32_t OA_SS = 11;
constexpr uint32_t OA_M = 12;
constexpr uint32_t OA_PL = 13;
constexpr uint32_t OA_OP = 14;
constexpr uint32_t OA_PM = 15;
constexpr uint32_t OA_D = 16;
constexpr uint32_t OA_IR = 17;
constexpr uint32_t OA_SCR = 18;
constexpr uint32_t OA_N = 19;
constexpr uint32_t OD_N = OD_A + OA_N;  // 24

// ------------------------------------------------------------------ sync words
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_GO = 0;
constexpr uint32_t S_ARR = 1;
constexpr uint32_t S_NCDONE = 2;
constexpr uint32_t S_OPK = 3;
constexpr uint32_t S_STAT = 4;     // hub: 32 x^2 arrivals
constexpr uint32_t S_DOWN = 5;     // K_DOWN owner: 1 kg=1 partial arrival
constexpr uint32_t S_SRC_GO = 6;
constexpr uint32_t S_SHARE = 16;
constexpr uint32_t S_WORDS = 32;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_PT = 0;
constexpr uint32_t CT_EPS_E = 1;
constexpr uint32_t CT_ARENA = 2;
constexpr uint32_t CT_ACC = 3;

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
constexpr uint32_t C_NOISE = 2;      // fp32 [32, 32]
constexpr uint32_t C_OUT = 3;        // fp32 [32, 32]
constexpr uint32_t C_XT = 4;         // fp32 [32, 32]
constexpr uint32_t C_Q_E = 5;        // bf16 [32, 2048]
constexpr uint32_t C_G_E = 6;        // bf16 [32, 2048]
constexpr uint32_t C_KS_E = 7;       // bf16 [32, 512]
constexpr uint32_t C_VS_E = 8;       // bf16 [32, 512]
constexpr uint32_t C_PMASK = 9;      // bf16 [32, PT*32]
constexpr uint32_t C_COS = 10;       // bf16 [32, 64]
constexpr uint32_t C_SIN = 11;       // bf16 [32, 64]
constexpr uint32_t C_DIMMASK = 12;   // fp32 [32, 32]
constexpr uint32_t C_BIN = 13;       // bf16 [32*32, 32]
constexpr uint32_t C_BOUT = 14;      // bf16 [32, 32]
constexpr uint32_t C_QKNORM = 15;    // bf16 [24 * 16 * 32, 32]
constexpr uint32_t C_ADA = 16;       // bf16 [MAX_STEPS * 146 * 32 * 32, 32]
constexpr uint32_t C_CONST = 17;     // bf16 [32, 96]
constexpr uint32_t C_WIN = 18;       // bf16 8-bank arena
constexpr uint32_t C_WOUT = 19;      // bf16 8-bank arena
constexpr uint32_t C_WE0 = 20;       // 20..43: 24 bfp8 8-bank layer arenas
constexpr uint32_t C_KC0 = 44;       // 44..49: 6 prefix K caches
constexpr uint32_t C_VC0 = 50;       // 50..55: 6 prefix V caches
constexpr uint32_t C_NOCX0 = 56;     // 56..56+NCOL-1
constexpr uint32_t C_N = 56 + NCOL;

constexpr uint32_t bank_region_bytes(uint32_t items, uint32_t tiles_per_item) {
    return g05::ceil_div(items, g05::N_BANKS) * tiles_per_item * g05::T8;
}
// Every layer arena has identical region offsets:
//   QKV: 80 items x 64 bfp8 tiles
//   O  : 32 items x 64 bfp8 tiles
//   GU : 128 items x 64 bfp8 tiles (64 cores each read 2 items: 2*p and 2*p+1)
//   DN : 64 items x 64 bfp8 tiles (2 K-groups x 32 N-tiles)
constexpr uint32_t OFF_QKV = 0;
constexpr uint32_t OFF_O = bank_region_bytes(80, 64);
constexpr uint32_t OFF_GU = OFF_O + bank_region_bytes(32, 64);
constexpr uint32_t OFF_DN = OFF_GU + bank_region_bytes(128, 64);

FORCE_INLINE bool is_cross_layer(uint32_t l) { return (l & 3u) == 3u; }
FORCE_INLINE uint32_t full_idx(uint32_t l) { return l >> 2; }

struct Op {
    uint32_t kind, layer, is_cross, sub;
};

struct Lay {
    uint32_t in0, w, s16, s32, part, o16, o32, x32;
    uint32_t q, kv, msk, ss, m, pl, op_, pm, d, ir, scr;
    uint32_t end;
};

#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);

G05_OS Op describe(uint32_t op) {
    Op o{};
    if (op == 0) {
        o.kind = K_IN;
    } else if (op < OP_ADAF) {
        o.layer = (op - OP_L0) / OPS_PER_LAYER;
        o.is_cross = is_cross_layer(o.layer) ? 1u : 0u;
        o.sub = (op - OP_L0) % OPS_PER_LAYER;
        const uint32_t ks[8] = {K_ADANORM, K_QKV, K_QKNORM, K_ATTN, K_O, K_ADANORM, K_GU, K_DOWN};
        o.kind = ks[o.sub];
    } else if (op == OP_ADAF) {
        o.kind = K_ADANORM;
        o.layer = E_L;
        o.sub = 2;  // final AdaRMS (pops CB_XRES!)
    } else {
        o.kind = K_OUT;
    }
    return o;
}

G05_OS Lay layout(const Op& o) {
    Lay y{};
    uint32_t a = 0;
    auto take = [&](uint32_t bytes) {
        const uint32_t r = a;
        a += (bytes + 63u) & ~63u;
        return r;
    };
    switch (o.kind) {
        case K_IN:
            y.x32 = take(1 * g05::T32);
            y.w = take(1 * g05::T16);
            y.s16 = take(1 * g05::T16);
            y.o32 = take(1 * g05::T32);
            break;
        case K_ADANORM:
            y.s16 = take(2 * g05::T16);  // (1+scale, shift)
            y.o16 = take(1 * g05::T16);
            break;
        case K_QKV:
            y.w = take(64 * g05::T8);
            y.o16 = take(2 * g05::T16);
            break;
        case K_QKNORM:
            y.q = take(E_HD * g05::T16);
            y.s16 = take((E_HD + 4) * g05::T16);
            y.ir = take(1 * g05::T32);
            y.scr = take(1 * g05::T32);
            y.o16 = take(E_HD * g05::T16);
            break;
        case K_ATTN: {
            const uint32_t nkt = o.is_cross ? (PT + 1) : 1;
            const uint32_t np = (nkt <= 8) ? 1 : 2;
            y.q = take(2 * E_HD * g05::T16);
            y.kv = take(2 * nkt * E_HD * g05::T16);
            y.msk = take(nkt * g05::T16);
            y.ss = take(10 * g05::T16);
            y.m = take(1 * g05::T16);
            y.pl = take(2 * g05::T32);
            y.op_ = take(2 * np * E_HD * g05::T16);
            y.pm = take(2 * np * g05::T16);
            y.d = take(np * g05::T32);
            y.o16 = take(E_HD * g05::T16);
            break;
        }
        case K_O:
            y.w = take(E_NQ * g05::T8);
            y.s16 = take(1 * g05::T16);  // gate1
            y.o32 = take(1 * g05::T32);  // x^2 (or Hub rstd)
            break;
        case K_GU:
            y.w = take(2 * 64 * g05::T8);  // 2 passes of 64 bfp8 tiles
            y.o16 = take(2 * g05::T16);
            break;
        case K_DOWN:
            y.w = take(DOWN_K * g05::T8);
            y.part = take(1 * g05::T32);
            y.s16 = take(1 * g05::T16);  // gate2
            y.o32 = take(1 * g05::T32);  // partial / x^2 / Hub rstd
            break;
        case K_OUT:
            y.w = take(E_D * g05::T16);
            y.s16 = take(1 * g05::T16);
            y.s32 = take(2 * g05::T32);  // x_t + dim_valid_mask
            y.o32 = take(1 * g05::T32);
            break;
        default: break;
    }
    y.end = a;
    return y;
}
#endif

}  // namespace ge
