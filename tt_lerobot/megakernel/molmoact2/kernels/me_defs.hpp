// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (MOLMO_EXPERT) persistent megakernel:
//   - Runtime (num_steps in 1..16, dt) read from fixed-address 64-byte DRAM ctrl buffer (ZERO trace recapture!)
//   - Phase 1 (ONE-TIME PRE_CTX): 36L Context K/V projection (1024 -> 768) + context_norm(768) + k_norm(96)
//   - Phase 2 (N Euler steps): Permanent L1 residual CB_XRES on cores 0..23 + Hub-multicast CB_ACT & CB_RSTD
//     + 36L ActionExpertBlock (AdaLN-Zero from precomputed MOD_TAB, Self-Attn with QK-RMSNorm & exact 96D
//     split-half RoPE via P_ROT96, Cross-Attn with Q-RMSNorm over KC/VC, SwiGLU MLP=3072) + masked FinalLayer.
#pragma once
#include <cstdint>
#include "molmo_common.hpp"

#ifndef MOLMO_NCOL
#define MOLMO_NCOL 11
#endif

namespace me {

constexpr uint32_t NCOL = MOLMO_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "MOLMO_EXPERT runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ MolmoAct2 Action Expert constants (tiles)
constexpr uint32_t V_NKV = 32;      // VLM K/V dim 1024 / 32
constexpr uint32_t E_D = 24;        // 768 / 32
constexpr uint32_t E_HEADS = 8;     // 8 MHA heads
constexpr uint32_t E_HD = 3;        // head_dim 96 / 32 (exact!)
constexpr uint32_t E_NATT = 24;     // 8 * 3
constexpr uint32_t E_I = 96;        // MLP 3072 / 32
constexpr uint32_t E_L = 36;        // 36 layers
constexpr uint32_t DOWN_KG = 3;     // 3 K-groups x 32 tiles = 96 -> 72 cores
constexpr uint32_t DOWN_K = 32;
constexpr uint32_t PRECTX_RG = 8;   // 8 row groups x 12 col pairs = 96 cores for resident W_ctx_k/v!

// MOD_TAB layout: per step has 36 * 9 + 2 = 326 vectors of 24 tiles each
constexpr uint32_t MOD_VECS_PER_STEP = E_L * 9 + 2;  // 326

// Per-layer bias offsets in EVEC (bf16 row-broadcast tiles): layer * EV_N + ...
constexpr uint32_t EV_BSQKV = 0;    // 72 (24 Q + 24 K + 24 V)
constexpr uint32_t EV_BSO = 72;     // 24
constexpr uint32_t EV_BCQ = 96;     // 24
constexpr uint32_t EV_BCO = 120;    // 24
constexpr uint32_t EV_BUP = 144;    // 96
constexpr uint32_t EV_BGATE = 240;  // 96
constexpr uint32_t EV_BDOWN = 336;  // 24
constexpr uint32_t EV_N = 360;

// ------------------------------------------------------------------ op sequence
// Phase 1 (once):
//   0: K_PRECTX_MM   (96 cores: resident W_ctx_k/v -> KC, VC)
//   1: K_PRECTX_NORM (110 cores: in-place context_norm(768) + k_norm(96) on KC, context_norm(768) on VC)
constexpr uint32_t N_OPS_ONCE = 2;

// Phase 2 (per Euler step):
//   op 0: K_IN (action_embed -> CB_XRES + Hub rstd)
//   layers 0..35 (11 ops/layer = 396 ops):
//     +0: K_ADANORM (sub=0: msa)
//     +1: K_SELF_QKV (24 cores: Q/K/V + QK-RMSNorm + Q-scale + 96D RoPE -> CB_ACT[0..71])
//     +2: K_SELF_ATTN (8 cores: 1-tile bidirectional softmax -> CB_ACT[0..23])
//     +3: K_O_RES (sub=0: self_attn.out_proj + gate_msa residual -> CB_XRES + Hub rstd)
//     +4: K_ADANORM (sub=1: mca)
//     +5: K_CROSS_Q (8 cores: cross_attn.q_proj + Q-RMSNorm + Q-scale -> CB_ACT[0..23])
//     +6: K_CROSS_ATTN (8 cores: FlashAttention over KC[l]/VC[l] -> CB_ACT[0..23])
//     +7: K_O_RES (sub=1: cross_attn.out_proj + gate_mca residual -> CB_XRES + Hub rstd)
//     +8: K_ADANORM (sub=2: mlp)
//     +9: K_GU (96 cores: SwiGLU with up/gate biases -> CB_ACT[0..95])
//    +10: K_DOWN_RES (72 cores: 3-way K-split Down + b_down + gate_mlp residual -> CB_XRES + Hub rstd)
//   op 397: K_ADANORM (sub=3: final)
//   op 398: K_OUT (final_layer.linear + ACT_MASK + Euler update x_t += dt * v_t)
constexpr uint32_t OPS_PER_LAYER = 11;
constexpr uint32_t OP_L0 = 1;
constexpr uint32_t OP_ADANORM_FIN = OP_L0 + E_L * OPS_PER_LAYER;  // 397
constexpr uint32_t OP_OUT = OP_ADANORM_FIN + 1;                   // 398
constexpr uint32_t N_OPS_STEP = OP_OUT + 1;                       // 399

constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_PRECTX_MM = 1;
constexpr uint32_t K_PRECTX_NORM = 2;
constexpr uint32_t K_IN = 3;
constexpr uint32_t K_ADANORM = 4;
constexpr uint32_t K_SELF_QKV = 5;
constexpr uint32_t K_SELF_ATTN = 6;
constexpr uint32_t K_O_RES = 7;
constexpr uint32_t K_CROSS_Q = 8;
constexpr uint32_t K_CROSS_ATTN = 9;
constexpr uint32_t K_GU = 10;
constexpr uint32_t K_DOWN_RES = 11;
constexpr uint32_t K_OUT = 12;
constexpr uint32_t K_HUB_RSTD = 13;

// ------------------------------------------------------------------ circular buffers (0..28)
// NCRISC -> TRISC UNPACK:
constexpr uint32_t CB_IN0 = 0;     // bf16 (points into CB_ACT or A+L.in0)
constexpr uint32_t CB_W8 = 1;      // bfp8 weights (36 Expert layers WE[l])
constexpr uint32_t CB_W16 = 2;     // bf16 weights (W_CTX, W_IN, W_OUT)
constexpr uint32_t CB_S16 = 3;     // bf16 side (bias / mod / cos+sin+P_ROT96 / act_mask)
constexpr uint32_t CB_S32 = 4;     // fp32 UnpackToDestFp32 (x_t in K_OUT)
constexpr uint32_t CB_PART = 5;    // fp32 UnpackToDestFp32 (kg=1,2 partials in K_DOWN_RES)
constexpr uint32_t CB_X32 = 6;     // fp32 FPU operand (step-0 noise in K_IN)
constexpr uint32_t CB_STAT = 7;    // fp32 FPU operand (Hub 24 sq tiles in K_HUB_RSTD)
constexpr uint32_t CB_Q = 8;       // bf16 attn Q (points into CB_ACT!)
constexpr uint32_t CB_KV = 9;      // bf16 cross-attn K|V (2 * PT * 3 tiles)
constexpr uint32_t CB_MSK = 10;    // bf16 attn mask (SMASK or PMASK)
// TRISC PACK -> TRISC UNPACK:
constexpr uint32_t CB_HEAD = 11;   // bf16 intermediate head/norm buffer
constexpr uint32_t CB_SS = 12;     // bf16 attn scores / P
constexpr uint32_t CB_M = 13;      // bf16 attn row max
constexpr uint32_t CB_PL = 14;     // fp32 UnpackToDestFp32 attn l parts
constexpr uint32_t CB_OP = 15;     // bf16 attn O parts
constexpr uint32_t CB_PM = 16;     // bf16 attn m parts
constexpr uint32_t CB_D = 17;      // fp32 FPU operand (sum_sq / merge weights D)
constexpr uint32_t CB_SCR = 26;    // fp32 FPU operand (rstd)
// Static CBs (never re-pointed):
constexpr uint32_t CB_CONST = 18;  // bf16 [3] NCRISC -> UNPACK
constexpr uint32_t CB_SYNC = 19;   // raw sync words
constexpr uint32_t CB_OPD = 20;    // raw op descriptors NCRISC -> UNPACK
constexpr uint32_t CB_ARENA = 21;  // raw contiguous L1 arena
constexpr uint32_t CB_ACT = 22;    // bf16 [96] shared hub-gathered & multicast L1 buffer (192 KB)
constexpr uint32_t CB_XRES = 23;   // fp32 [2] UnpackToDestFp32 permanent residual on cores 0..23
constexpr uint32_t CB_RSTD = 24;   // fp32 [1] UnpackToDestFp32 hub-multicast rstd
constexpr uint32_t CB_RSV = 25;    // unused placeholder (keeps IDs clean)
// TRISC PACK -> BRISC:
constexpr uint32_t CB_O16 = 27;    // bf16 out
constexpr uint32_t CB_O32 = 28;    // fp32 out
constexpr uint32_t N_CBS = 29;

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
constexpr uint32_t OA_X32 = 5;
constexpr uint32_t OA_STAT = 6;
constexpr uint32_t OA_Q = 7;
constexpr uint32_t OA_KV = 8;
constexpr uint32_t OA_MSK = 9;
constexpr uint32_t OA_HEAD = 10;
constexpr uint32_t OA_SS = 11;
constexpr uint32_t OA_M = 12;
constexpr uint32_t OA_PL = 13;
constexpr uint32_t OA_OP = 14;
constexpr uint32_t OA_PM = 15;
constexpr uint32_t OA_D = 16;
constexpr uint32_t OA_SCR = 17;
constexpr uint32_t OA_O16 = 18;
constexpr uint32_t OA_O32 = 19;
constexpr uint32_t OA_N = 20;
constexpr uint32_t OD_N = OD_A + OA_N;  // 25

// ------------------------------------------------------------------ sync words
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_GO = 0;
constexpr uint32_t S_ARR = 1;
constexpr uint32_t S_NCDONE = 2;
constexpr uint32_t S_OPK = 3;
constexpr uint32_t S_STAT = 4;      // hub: 24 sq arrivals
constexpr uint32_t S_DOWN = 5;      // K_DOWN_RES owner: 2 non-owner partial arrivals (DOWN_KG - 1)
constexpr uint32_t S_SRC_GO = 6;
constexpr uint32_t S_CTRL_RDY = 7;
constexpr uint32_t S_CTRL = 8;      // [0]=num_steps, [1]=dt_bits
constexpr uint32_t S_SHARE = 16;    // 16..31
constexpr uint32_t S_WORDS = 32;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_PT = 0;         // prefix row tiles (16, 18, 20)
constexpr uint32_t CT_MAX_PT = 1;     // max PT across buckets (stride inside K_ALL/V_ALL/KC/VC)
constexpr uint32_t CT_EPS_E = 2;      // f32_bits(1e-6)
constexpr uint32_t CT_INV_ED = 3;     // f32_bits(1.0 / 768.0)
constexpr uint32_t CT_INV_HD = 4;     // f32_bits(1.0 / 96.0)
constexpr uint32_t CT_Q_SCALE = 5;    // f32_bits(1.0 / sqrt(96.0))
constexpr uint32_t CT_ARENA = 6;
constexpr uint32_t CT_ACC = 7;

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
constexpr uint32_t R_NOCY0 = 9;  // 9..18
constexpr uint32_t R_N = 19;

// ------------------------------------------------------------------ common runtime args
constexpr uint32_t C_CTRL = 0;       // uint32 [1, 16] ROW_MAJOR (64 B: [0]=num_steps, [1]=dt_bits)
constexpr uint32_t C_NOISE = 1;      // fp32 [32, 32] TILE
constexpr uint32_t C_OUT = 2;        // fp32 [32, 32] TILE
constexpr uint32_t C_XT = 3;         // fp32 [32, 32] TILE
constexpr uint32_t C_XT16 = 4;       // bf16 [32, 32] TILE
constexpr uint32_t C_K_ALL = 5;      // bf16 [36 * MAX_PT * 32, 1024] TILE (from MOLMO_PREFIX)
constexpr uint32_t C_V_ALL = 6;      // bf16 [36 * MAX_PT * 32, 1024] TILE (from MOLMO_PREFIX)
constexpr uint32_t C_KC = 7;         // bf16 [36 * MAX_PT * 32, 768] TILE (projected & normed K_ctx)
constexpr uint32_t C_VC = 8;         // bf16 [36 * MAX_PT * 32, 768] TILE (projected & normed V_ctx)
constexpr uint32_t C_PMASK = 9;      // bf16 [32, PT * 32] TILE (cross-attn key mask)
constexpr uint32_t C_SMASK = 10;     // bf16 [32, 32] TILE (self-attn 10-token mask)
constexpr uint32_t C_ACT_MASK = 11;  // bf16 [32, 32] TILE (active action rows 0..9 x cols 0..6 = 1.0)
constexpr uint32_t C_ROPE96 = 12;    // bf16 [15 * 32, 32] TILE ([cos(3) | sin(3) | P_ROT96(9)])
constexpr uint32_t C_MOD_TAB = 13;   // bf16 [MAX_STEPS * 326 * 24 * 32, 32] TILE
constexpr uint32_t C_EVEC = 14;      // bf16 [36 * 360 * 32, 32] TILE
constexpr uint32_t C_BIN = 15;       // bf16 [24 * 32, 32] TILE (action_embed.bias)
constexpr uint32_t C_BOUT = 16;      // bf16 [32, 32] TILE (final_layer.linear.bias)
constexpr uint32_t C_CONST = 17;     // bf16 [32, 3 * 32] TILE
constexpr uint32_t C_WCTX = 18;      // bf16 8-bank arena ([W_ctx_k(12x64) | W_ctx_v(12x64)])
constexpr uint32_t C_WIN = 19;       // bf16 8-bank arena (24 items x 1 tile)
constexpr uint32_t C_WOUT = 20;      // bf16 8-bank arena (1 item x 24 tiles)
constexpr uint32_t C_WE0 = 21;       // 21..56: 36 Expert layer bfp8 8-bank arenas
constexpr uint32_t C_NOCX0 = 57;     // 57..57+NCOL-1
constexpr uint32_t C_N = 57 + NCOL;

// Direct bank-striped region offsets inside C_WCTX (bf16):
constexpr uint32_t bank_region_bytes_16(uint32_t items, uint32_t tiles_per_item) {
    return molmo::ceil_div(items, molmo::N_BANKS) * tiles_per_item * molmo::T16;
}
constexpr uint32_t OFF_CTX_K = 0;
constexpr uint32_t OFF_CTX_V = bank_region_bytes_16(12, 64);

// Direct bank-striped region offsets inside each WE[l] bfp8 arena:
//   SQKV: 24 items (8 Q + 8 K + 8 V), each item = 24 * 3 = 72 bfp8 tiles
//   SO  : 24 items (n = 0..23), each item = 24 bfp8 tiles
//   CQ  :  8 items (h = 0..7),  each item = 24 * 3 = 72 bfp8 tiles
//   CO  : 24 items (n = 0..23), each item = 24 bfp8 tiles
//   GU  : 96 items (p = 0..95), each item = 24 * 2 = 48 bfp8 tiles ([up, gate] interleaved)
//   DN  : 72 items (3 kg x 24), each item = 32 bfp8 tiles
constexpr uint32_t bank_region_bytes_8(uint32_t items, uint32_t tiles_per_item) {
    return molmo::ceil_div(items, molmo::N_BANKS) * tiles_per_item * molmo::T8;
}
constexpr uint32_t OFF_SQKV = 0;
constexpr uint32_t OFF_SO = OFF_SQKV + bank_region_bytes_8(24, 72);
constexpr uint32_t OFF_CQ = OFF_SO + bank_region_bytes_8(24, 24);
constexpr uint32_t OFF_CO = OFF_CQ + bank_region_bytes_8(8, 72);
constexpr uint32_t OFF_GU = OFF_CO + bank_region_bytes_8(24, 24);
constexpr uint32_t OFF_DN = OFF_GU + bank_region_bytes_8(96, 48);

struct Op {
    uint32_t kind, layer, sub_mode;
};

struct Lay {
    uint32_t in0, w, s16, s32, part, x32, stat, q, kv, msk;
    uint32_t head, ss, m, pl, op_, pm, d, scr, o16, o32;
    uint32_t end;
};

#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t MAX_PT = get_compile_time_arg_val(CT_MAX_PT);

MO_OS Op describe_once(uint32_t op) {
    Op o{};
    o.kind = (op == 0) ? K_PRECTX_MM : K_PRECTX_NORM;
    return o;
}

MO_OS Op describe_step(uint32_t op) {
    Op o{};
    if (op == 0) {
        o.kind = K_IN;
    } else if (op < OP_ADANORM_FIN) {
        o.layer = (op - OP_L0) / OPS_PER_LAYER;
        const uint32_t sub = (op - OP_L0) % OPS_PER_LAYER;
        switch (sub) {
            case 0: o.kind = K_ADANORM; o.sub_mode = 0; break;
            case 1: o.kind = K_SELF_QKV; break;
            case 2: o.kind = K_SELF_ATTN; break;
            case 3: o.kind = K_O_RES; o.sub_mode = 0; break;
            case 4: o.kind = K_ADANORM; o.sub_mode = 1; break;
            case 5: o.kind = K_CROSS_Q; break;
            case 6: o.kind = K_CROSS_ATTN; break;
            case 7: o.kind = K_O_RES; o.sub_mode = 1; break;
            case 8: o.kind = K_ADANORM; o.sub_mode = 2; break;
            case 9: o.kind = K_GU; break;
            case 10: o.kind = K_DOWN_RES; break;
            default: o.kind = K_NOP; break;
        }
    } else if (op == OP_ADANORM_FIN) {
        o.kind = K_ADANORM;
        o.sub_mode = 3;
    } else {
        o.kind = K_OUT;
    }
    return o;
}

MO_OS Lay layout(const Op& o) {
    Lay y{};
    uint32_t a = 0;
    auto take = [&](uint32_t bytes) {
        const uint32_t r = a;
        a += (bytes + 63u) & ~63u;
        return r;
    };
    switch (o.kind) {
        case K_PRECTX_MM:
            y.w = take(128 * molmo::T16);    // 64 K + 64 V resident bf16 weight tiles (256 KB)
            y.in0 = take(128 * molmo::T16);  // 2 double-buffered slots x 64 tiles (256 KB)
            y.o16 = take(16 * molmo::T16);   // 4 slots x 4 tiles (32 KB)
            break;
        case K_PRECTX_NORM:
            y.in0 = take(E_D * molmo::T16);   // 24 bf16 tiles (48 KB)
            y.head = take(E_D * molmo::T16);  // 24 bf16 tiles (48 KB)
            y.d = take(2 * molmo::T32);
            y.scr = take(2 * molmo::T32);
            y.o16 = take(E_D * molmo::T16);   // 24 bf16 tiles (48 KB)
            break;
        case K_IN:
            y.in0 = take(1 * molmo::T16);
            y.x32 = take(1 * molmo::T32);
            y.w = take(1 * molmo::T16);
            y.s16 = take(1 * molmo::T16);
            y.stat = take(E_D * molmo::T32);
            y.o32 = take(1 * molmo::T32);
            break;
        case K_ADANORM:
            y.s16 = take(2 * molmo::T16);
            y.o16 = take(1 * molmo::T16);
            break;
        case K_SELF_QKV:
            y.w = take(E_D * E_HD * molmo::T8);     // 72 bfp8 tiles (~78 KB)
            y.s16 = take((E_HD + 15) * molmo::T16); // bias(3) + cos(3) + sin(3) + P_ROT96(9) = 18 tiles
            y.head = take(2 * E_HD * molmo::T16);   // 6 bf16 tiles
            y.d = take(2 * molmo::T32);
            y.scr = take(2 * molmo::T32);
            y.o16 = take(E_HD * molmo::T16);
            break;
        case K_SELF_ATTN:
            y.msk = take(1 * molmo::T16);
            y.ss = take(1 * molmo::T16);
            y.m = take(1 * molmo::T16);
            y.o16 = take(E_HD * molmo::T16);
            break;
        case K_O_RES:
            y.w = take(E_D * molmo::T8);
            y.s16 = take(2 * molmo::T16);  // bias(1) + gate(1)
            y.stat = take(E_D * molmo::T32);
            y.o32 = take(1 * molmo::T32);
            break;
        case K_CROSS_Q:
            y.w = take(E_D * E_HD * molmo::T8);  // 72 bfp8 tiles
            y.s16 = take(E_HD * molmo::T16);     // bias(3)
            y.head = take(E_HD * molmo::T16);
            y.d = take(2 * molmo::T32);
            y.scr = take(2 * molmo::T32);
            y.o16 = take(E_HD * molmo::T16);
            break;
        case K_CROSS_ATTN: {
            constexpr uint32_t NP = molmo::ceil_div(PT, 8);
            y.kv = take(2 * PT * E_HD * molmo::T16);  // <= 120 tiles = 240 KB
            y.msk = take(PT * molmo::T16);            // <= 20 tiles = 40 KB
            y.ss = take(8 * molmo::T16);
            y.m = take(1 * molmo::T16);
            y.pl = take(2 * NP * molmo::T32);
            y.op_ = take(2 * NP * E_HD * molmo::T16);
            y.pm = take(2 * NP * molmo::T16);
            y.d = take(NP * molmo::T32);
            y.o16 = take(E_HD * molmo::T16);
            break;
        }
        case K_GU:
            y.w = take(2 * E_D * molmo::T8);  // 48 bfp8 tiles
            y.s16 = take(2 * molmo::T16);     // b_up(1) + b_gate(1)
            y.o16 = take(1 * molmo::T16);
            break;
        case K_DOWN_RES:
            y.w = take(DOWN_K * molmo::T8);
            y.s16 = take(2 * molmo::T16);  // b_down(1) + gate_mlp(1)
            y.part = take((DOWN_KG - 1) * molmo::T32);
            y.stat = take(E_D * molmo::T32);
            y.o32 = take(1 * molmo::T32);
            break;
        case K_OUT:
            y.w = take(E_D * molmo::T16);
            y.s16 = take(2 * molmo::T16);  // b_out(1) + ACT_MASK(1)
            y.s32 = take(1 * molmo::T32);
            y.o32 = take(1 * molmo::T32);
            y.o16 = take(1 * molmo::T16);
            break;
        default: break;
    }
    y.end = a;
    return y;
}
#endif

}  // namespace me
