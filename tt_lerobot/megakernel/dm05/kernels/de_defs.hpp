// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (DM05_EXPERT) persistent megakernel: 34L Gemma3-1B AdaRMSNorm Action Expert x N Euler Steps (1..16).
//   - Permanent L1 residual CB_XRES on cores 0..31 (zero X_E DRAM traffic!)
//   - Shared hub-gathered & single-packet multicast L1 CB_ACT (XN / CTX / HDOWN) + CB_RSTD
//   - Fused QKV + QK-Norm + Sliding/Full RoPE on 16 head cores (zero extra barrier / DRAM roundtrip!)
//   - Double-buffered streaming KV FlashAttention (chunks of 8 key tiles) over Prefix + Suffix
//   - Precomputed AdaRMSNorm modulation table MOD_TAB uploaded per runtime (num_steps, dt)
#pragma once
#include <cstdint>
#include "dm05_common.hpp"

#ifndef DM05_NCOL
#define DM05_NCOL 11
#endif

namespace de {

constexpr uint32_t NCOL = DM05_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "DM05_EXPERT runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ Gemma3-1B Action Expert constants (tiles)
constexpr uint32_t E_D = 32;        // 1024 / 32
constexpr uint32_t E_HQ = 8;        // 8 Q heads
constexpr uint32_t E_HKV = 4;       // 4 KV heads (GQA 2:1)
constexpr uint32_t E_GQA = 2;
constexpr uint32_t E_HD = 8;        // head_dim 256 / 32
constexpr uint32_t E_NQ = 64;       // 8 * 8 (2048)
constexpr uint32_t E_NKV = 32;      // 4 * 8 (1024)
constexpr uint32_t E_NQKV = 128;    // [Q(64) | K(32) | V(32)]
constexpr uint32_t E_I = 128;       // MLP 4096 / 32
constexpr uint32_t E_L = 34;        // 34 layers
constexpr uint32_t DOWN_KG = 2;     // 2 K-groups of 64 tiles -> 64 cores
constexpr uint32_t DOWN_K = 64;
constexpr uint32_t KV_CHUNK = 8;    // streaming KV chunk size (8 key tiles -> 2*8*8 = 128 bf16 tiles)
constexpr uint32_t KV_SLOT_T = 2 * KV_CHUNK * E_HD;  // 128 tiles (256 KB per slot)

// MOD_TAB layout: per step has 34 * 6 + 2 = 206 vectors of 32 tiles each
constexpr uint32_t MOD_VECS_PER_STEP = E_L * 6 + 2;  // 206

// EVEC layout: per layer has 16 tiles ([q_norm_w_scaled(8) | k_norm_w(8)])
constexpr uint32_t EV_N = 16;

FORCE_INLINE constexpr bool layer_is_full(uint32_t l) { return ((l + 1) % 6) == 0; }

// ------------------------------------------------------------------ op sequence per Euler step
// op 0: K_IN (action_in_proj -> CB_XRES + Hub rstd)
// layers 0..33 (9 ops/layer = 306 ops):
//   +0: K_ADANORM (input)    -> CB_ACT (XN)
//   +1: K_QKV                -> fused QKV + QK-Norm + RoPE -> Q_E, KS_E, VS_E
//   +2: K_ATTN               -> streaming prefix+suffix FlashAttn -> CB_ACT (CTX)
//   +3: K_O                  -> CB_TMP + Hub rstd_post_attn
//   +4: K_RES_ADD (attn)     -> CB_XRES += CB_TMP * rstd * gw_att + Hub rstd_mlp
//   +5: K_ADANORM (mlp)      -> CB_ACT (XN)
//   +6: K_GU                 -> 64 cores x 2 tiles GeGLU -> CB_ACT (HDOWN)
//   +7: K_DOWN               -> 64 cores (2 K-groups) -> CB_TMP + Hub rstd_post_mlp
//   +8: K_RES_ADD (mlp)      -> CB_XRES += CB_TMP * rstd * gw_mlp + Hub rstd_next
// op 307: K_ADANORM (final)  -> CB_ACT (H_FIN)
// op 308: K_OUT              -> v_t = H_FIN @ W_out + b_out; x_t += dt * v_t
constexpr uint32_t OPS_PER_LAYER = 9;
constexpr uint32_t OP_L0 = 1;
constexpr uint32_t OP_ADANORM_FIN = OP_L0 + E_L * OPS_PER_LAYER;  // 307
constexpr uint32_t OP_OUT = OP_ADANORM_FIN + 1;                   // 308
constexpr uint32_t N_OPS_STEP = OP_OUT + 1;                       // 309

constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_IN = 1;
constexpr uint32_t K_ADANORM = 2;
constexpr uint32_t K_QKV = 3;
constexpr uint32_t K_ATTN = 4;
constexpr uint32_t K_O = 5;
constexpr uint32_t K_RES_ADD = 6;
constexpr uint32_t K_GU = 7;
constexpr uint32_t K_DOWN = 8;
constexpr uint32_t K_OUT = 9;
constexpr uint32_t K_HUB_RSTD = 10;

// ------------------------------------------------------------------ circular buffers (0..28)
// Strictly single-producer AND single-consumer!
// NCRISC -> TRISC UNPACK:
constexpr uint32_t CB_IN0 = 0;     // bf16 (points into CB_ACT or A+L.in0)
constexpr uint32_t CB_W8 = 1;      // bfp8 weights (34 Expert layers WE[l])
constexpr uint32_t CB_W16 = 2;     // bf16 weights (WIN, WOUT)
constexpr uint32_t CB_S16 = 3;     // bf16 side (bias / mod s1,sh,gw / QK norm+cos+sin)
constexpr uint32_t CB_S32 = 4;     // fp32 UnpackToDestFp32 (x_t in K_OUT)
constexpr uint32_t CB_PART = 5;    // fp32 UnpackToDestFp32 (kg=1 partial in K_DOWN)
constexpr uint32_t CB_X32 = 6;     // fp32 FPU operand (step-0 noise in K_IN)
constexpr uint32_t CB_STAT = 7;    // fp32 FPU operand (Hub 32*RT sq tiles in K_HUB_RSTD)
constexpr uint32_t CB_Q = 8;       // bf16 attn Q
constexpr uint32_t CB_KV = 9;      // bf16 attn streaming K|V (2 slots x 128 tiles)
constexpr uint32_t CB_MSK = 10;    // bf16 attn mask
// TRISC PACK -> TRISC UNPACK:
constexpr uint32_t CB_HEAD = 11;   // bf16 fused QKV -> QK-Norm+RoPE buffer
constexpr uint32_t CB_SS = 12;     // bf16 attn scores / P
constexpr uint32_t CB_M = 13;      // bf16 attn row max
constexpr uint32_t CB_PL = 14;     // fp32 UnpackToDestFp32 attn l parts
constexpr uint32_t CB_OP = 15;     // bf16 attn O parts
constexpr uint32_t CB_PM = 16;     // bf16 attn m parts
constexpr uint32_t CB_D = 17;      // fp32 FPU operand (sum_sq in K_QKV, merge weights D in K_ATTN)
constexpr uint32_t CB_SCR = 26;    // fp32 FPU operand (rstd in K_QKV)
// Static CBs (never re-pointed):
constexpr uint32_t CB_CONST = 18;  // bf16 [3] NCRISC -> UNPACK
constexpr uint32_t CB_SYNC = 19;   // raw sync words
constexpr uint32_t CB_OPD = 20;    // raw op descriptors NCRISC -> UNPACK
constexpr uint32_t CB_ARENA = 21;  // raw contiguous L1 arena
constexpr uint32_t CB_ACT = 22;    // bf16 [RT * 128] shared hub-gathered & multicast L1 buffer
constexpr uint32_t CB_XRES = 23;   // fp32 [2 * RT] UnpackToDestFp32 (PACK -> UNPACK permanent residual!)
constexpr uint32_t CB_TMP = 24;    // fp32 [RT] UnpackToDestFp32 (PACK -> UNPACK pre-postnorm output!)
constexpr uint32_t CB_RSTD = 25;   // fp32 [RT] UnpackToDestFp32 (NCRISC -> UNPACK hub-multicast rstd!)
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
constexpr uint32_t S_STAT = 4;     // hub: 32 sq_rowsum arrivals
constexpr uint32_t S_DOWN = 5;     // K_DOWN owner: 1 non-owner partial arrival (DOWN_KG - 1)
constexpr uint32_t S_SRC_GO = 6;
constexpr uint32_t S_SHARE = 16;   // 16..31
constexpr uint32_t S_WORDS = 32;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_PT = 0;
constexpr uint32_t CT_MAX_PT = 1;
constexpr uint32_t CT_RT = 2;
constexpr uint32_t CT_EPS_E = 3;     // f32_bits(1e-6)
constexpr uint32_t CT_INV_ED = 4;    // f32_bits(1.0 / 1024.0)
constexpr uint32_t CT_INV_HD = 5;    // f32_bits(1.0 / 256.0)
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
constexpr uint32_t C_NUM_STEPS = 0;
constexpr uint32_t C_DT_BITS = 1;
constexpr uint32_t C_NOISE = 2;
constexpr uint32_t C_OUT = 3;
constexpr uint32_t C_XT = 4;
constexpr uint32_t C_XT16 = 5;
constexpr uint32_t C_Q_E = 6;
constexpr uint32_t C_KS_E = 7;
constexpr uint32_t C_VS_E = 8;
constexpr uint32_t C_K_ALL = 9;      // bf16 [34 * MAX_PT * 32, 1024]
constexpr uint32_t C_V_ALL = 10;     // bf16 [34 * MAX_PT * 32, 1024]
constexpr uint32_t C_PMASK = 11;     // bf16 [32, PT*32]
constexpr uint32_t C_SMASK = 12;     // bf16 [RT*32, RT*32]
constexpr uint32_t C_COS_SL = 13;    // bf16 [RT*32, 256]
constexpr uint32_t C_SIN_SL = 14;    // bf16 [RT*32, 256]
constexpr uint32_t C_COS_FU = 15;    // bf16 [RT*32, 256]
constexpr uint32_t C_SIN_FU = 16;    // bf16 [RT*32, 256]
constexpr uint32_t C_MOD_TAB = 17;   // bf16 [MAX_STEPS * 206 * 32 * 32, 32]
constexpr uint32_t C_EVEC = 18;      // bf16 [34 * 16 * 32, 32]
constexpr uint32_t C_BIN = 19;       // bf16 [32 * 32, 32] (b_action_in)
constexpr uint32_t C_BOUT = 20;      // bf16 [32, 32] (b_action_out)
constexpr uint32_t C_CONST = 21;     // bf16 [32, 3*32]
constexpr uint32_t C_WIN = 22;       // bf16 8-bank arena (32 items x 1 tile)
constexpr uint32_t C_WOUT = 23;      // bf16 8-bank arena (1 item x 32 tiles)
constexpr uint32_t C_WE0 = 24;       // 24..57: 34 Expert layer bfp8 8-bank arenas
constexpr uint32_t C_NOCX0 = 58;     // 58..58+NCOL-1
constexpr uint32_t C_N = 58 + NCOL;

// Direct bank-striped region offsets inside each WE[l] bfp8 arena:
//   QKV : 64 items (16 heads x 4 pairs), each item = 2 * 32 = 64 bfp8 tiles (pair p of head h -> item 4*h + p)
//   O   : 32 items (cols 0..31), each item = 64 bfp8 tiles
//   GU  : 128 items (cols 0..127), each item = 2 * 32 = 64 bfp8 tiles ([up, gate] interleaved)
//   DOWN: 64 items (2 kg x 32 cols), each item = 64 bfp8 tiles
constexpr uint32_t bank_region_bytes(uint32_t items, uint32_t tiles_per_item) {
    return dm05::ceil_div(items, dm05::N_BANKS) * tiles_per_item * dm05::T8;
}
constexpr uint32_t OFF_QKV = 0;
constexpr uint32_t OFF_O = OFF_QKV + bank_region_bytes(64, 64);
constexpr uint32_t OFF_GU = OFF_O + bank_region_bytes(32, 64);
constexpr uint32_t OFF_DN = OFF_GU + bank_region_bytes(128, 64);

struct Op {
    uint32_t kind, layer, sub_mode;  // sub_mode: for K_ADANORM: 0=in, 1=mlp, 2=fin; for K_RES_ADD: 0=attn, 1=mlp
};

struct Lay {
    uint32_t in0, w, s16, s32, part, x32, stat, q, kv, msk;
    uint32_t head, ss, m, pl, op_, pm, d, scr, o16, o32;
    uint32_t end;
};

#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t MAX_PT = get_compile_time_arg_val(CT_MAX_PT);
constexpr uint32_t RT = get_compile_time_arg_val(CT_RT);

DM_OS Op describe(uint32_t op) {
    Op o{};
    if (op == 0) {
        o.kind = K_IN;
    } else if (op < OP_ADANORM_FIN) {
        o.layer = (op - OP_L0) / OPS_PER_LAYER;
        const uint32_t sub = (op - OP_L0) % OPS_PER_LAYER;
        switch (sub) {
            case 0: o.kind = K_ADANORM; o.sub_mode = 0; break;
            case 1: o.kind = K_QKV; break;
            case 2: o.kind = K_ATTN; break;
            case 3: o.kind = K_O; break;
            case 4: o.kind = K_RES_ADD; o.sub_mode = 0; break;
            case 5: o.kind = K_ADANORM; o.sub_mode = 1; break;
            case 6: o.kind = K_GU; break;
            case 7: o.kind = K_DOWN; break;
            case 8: o.kind = K_RES_ADD; o.sub_mode = 1; break;
            default: o.kind = K_NOP; break;
        }
    } else if (op == OP_ADANORM_FIN) {
        o.kind = K_ADANORM;
        o.sub_mode = 2;
    } else {
        o.kind = K_OUT;
    }
    return o;
}

DM_OS Lay layout(const Op& o) {
    Lay y{};
    uint32_t a = 0;
    auto take = [&](uint32_t bytes) {
        const uint32_t r = a;
        a += (bytes + 63u) & ~63u;
        return r;
    };
    switch (o.kind) {
        case K_IN:
            y.in0 = take(RT * dm05::T16);
            y.x32 = take(RT * dm05::T32);
            y.w = take(1 * dm05::T16);
            y.s16 = take(1 * dm05::T16);
            y.stat = take(E_D * RT * dm05::T32);
            y.o32 = take(RT * dm05::T32);
            break;
        case K_ADANORM:
            y.s16 = take(2 * dm05::T16);
            y.o16 = take(RT * dm05::T16);
            break;
        case K_QKV:
            // All 4 weight pairs prefetched in parallel (4 * 64 bfp8 tiles = 278 KB)
            y.w = take(4 * 2 * E_D * dm05::T8);
            y.head = take(E_HD * RT * dm05::T16);
            y.s16 = take((E_HD + 2 * RT * E_HD) * dm05::T16);  // w[8] + cos[RT*8] + sin[RT*8]
            y.d = take(2 * dm05::T32);
            y.scr = take(2 * dm05::T32);
            y.o16 = take(4 * RT * dm05::T16);
            break;
        case K_ATTN: {
            constexpr uint32_t NKT = PT + RT;
            constexpr uint32_t NP = dm05::ceil_div(NKT, KV_CHUNK);
            y.q = take(E_HD * dm05::T16);
            y.kv = take(2 * KV_SLOT_T * dm05::T16);  // 2 double-buffered slots x 128 tiles = 512 KB!
            y.msk = take(NKT * dm05::T16);
            y.ss = take(KV_CHUNK * dm05::T16);
            y.m = take(dm05::T16);
            y.pl = take(2 * NP * dm05::T32);
            y.op_ = take(2 * NP * E_HD * dm05::T16);
            y.pm = take(2 * NP * dm05::T16);
            y.d = take(NP * dm05::T32);
            y.o16 = take(E_HD * dm05::T16);
            break;
        }
        case K_O:
            y.w = take(E_NQ * dm05::T8);
            y.stat = take(E_D * RT * dm05::T32);
            y.o32 = take(RT * dm05::T32);
            break;
        case K_RES_ADD:
            y.s16 = take(1 * dm05::T16);
            y.stat = take(E_D * RT * dm05::T32);
            y.o32 = take(RT * dm05::T32);
            break;
        case K_GU:
            // Double-buffered 2 weight items (2 * 64 bfp8 tiles = 139 KB)
            y.w = take(2 * 2 * E_D * dm05::T8);
            y.o16 = take(2 * RT * dm05::T16);
            break;
        case K_DOWN:
            y.w = take(DOWN_K * dm05::T8);
            y.part = take((DOWN_KG - 1) * RT * dm05::T32);
            y.stat = take(E_D * RT * dm05::T32);
            y.o32 = take(RT * dm05::T32);
            break;
        case K_OUT:
            y.w = take(E_D * dm05::T16);
            y.s16 = take(1 * dm05::T16);
            y.s32 = take(RT * dm05::T32);
            y.o32 = take(RT * dm05::T32);
            y.o16 = take(RT * dm05::T16);
            break;
        default: break;
    }
    y.end = a;
    return y;
}
#endif

}  // namespace de
