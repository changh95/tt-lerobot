// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (C3N_GEN_DENOISE) persistent megakernel: constants, op sequence, and L1 arena layouts.
// Runs the full multi-step Flow/UniPC/Euler Generation Denoising Loop in ONE persistent generic_op:
//   for step in 0 .. num_steps - 1 (runtime from CTRL_SCHED, zero recompile / zero recapture):
//     - W_GEN_IN: vae2llm (rows 0..7) & action2llm+modality (row 8) + masked timestep embed
//     - 36L Qwen3-VL Generation Pathway (GT=9 rows = 99 compute cores, WF_Y=9):
//         RMSNorm(1e-6), bfp8 QKV(ct=2), QK-Norm+M-RoPE, Joint Bidirectional GQA 4:1 FlashAttn over [PT | 9],
//         bfp8 O(ct=4,+streamed fp32 res), RMSNorm(1e-6), bfp8 GU(ct=4,SwiGLU), bfp8 DOWN(ct=2,pc=48,+streamed fp32 res)
//     - W_RMS_FIN: Final norm_gen RMSNorm
//     - W_GEN_OUT: llm2vae (48 tiles) & llm2action (2 tiles) + masked velocity + exact fp32 UniPC/Euler step
#pragma once
#include <cstdint>
#include "c3n_common.hpp"

#ifndef C3N_NCOL
#define C3N_NCOL 11
#endif

namespace cg {

constexpr uint32_t NCOL = C3N_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "C3N_GEN_DENOISE runs on 11x10 or 12x10");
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
constexpr uint32_t OUT_ITEMS = VID_T * PATCH_T + ACT_T * ACT_DIM_T;  // 48 + 2 = 50

constexpr uint32_t CTRL_HEADER_WORDS = 4;
constexpr uint32_t CTRL_WORDS_PER_STEP = 10;
constexpr uint32_t CTRL_TOTAL_WORDS = 512;
constexpr uint32_t CTRL_BYTES = CTRL_TOTAL_WORDS * 4;

// ------------------------------------------------------------------ op sequence
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_MM = 1;
constexpr uint32_t K_NORM = 2;
constexpr uint32_t K_QK_ROPE = 3;
constexpr uint32_t K_ATTN = 4;
constexpr uint32_t K_GEN_IN = 5;
constexpr uint32_t K_GEN_OUT = 6;
constexpr uint32_t K_DONE = 255;

constexpr uint32_t W_GEN_IN = 1;
constexpr uint32_t W_RMS1 = 2;
constexpr uint32_t W_QKV = 3;
constexpr uint32_t W_QK_ROPE = 4;
constexpr uint32_t W_ATTN = 5;
constexpr uint32_t W_O = 6;
constexpr uint32_t W_RMS2 = 7;
constexpr uint32_t W_GU = 8;
constexpr uint32_t W_DOWN = 9;
constexpr uint32_t W_RMS_FIN = 10;
constexpr uint32_t W_GEN_OUT = 11;

constexpr uint32_t OPS_PER_LAYER = 8;
constexpr uint32_t OP_L0 = 1;
constexpr uint32_t OP_FIN_RMS = OP_L0 + c3n::N_LAYERS * OPS_PER_LAYER;  // 289
constexpr uint32_t OP_OUT = OP_FIN_RMS + 1;                              // 290
constexpr uint32_t OPS_PER_STEP = OP_OUT + 1;                            // 291

constexpr uint32_t E_NONE = 0;
constexpr uint32_t E_SWIGLU = 1;

// ------------------------------------------------------------------ circular buffers (0..24)
constexpr uint32_t CB_IN0 = 0;
constexpr uint32_t CB_W8 = 1;      // bfp8 weights
constexpr uint32_t CB_W16 = 2;     // bf16 weights (W_GEN_IN / W_GEN_OUT)
constexpr uint32_t CB_S16 = 3;     // bf16 side (biases, t_emb, masks, QK norm+cos+sin)
constexpr uint32_t CB_S32 = 4;     // fp32 side (UnpackToDestFp32: streamed residual in W_O/W_DOWN; flow state in W_GEN_OUT)
constexpr uint32_t CB_O16 = 5;     // bf16 out
constexpr uint32_t CB_O32 = 6;     // fp32 out
constexpr uint32_t CB_X32 = 7;     // fp32 FPU input (RMSNorm / X_VID, X_ACT in W_GEN_IN)
constexpr uint32_t CB_SCR = 8;     // fp32 rstd scratch (FPU operand)
constexpr uint32_t CB_R = 9;       // fp32 norm stats exchange (FPU operand)
constexpr uint32_t CB_Q = 10;      // bf16 attn Q / QK_ROPE input
constexpr uint32_t CB_KV = 11;     // bf16 attn K|V
constexpr uint32_t CB_MSK = 12;    // bf16 attn mask
constexpr uint32_t CB_SS = 13;     // bf16 attn scores / P
constexpr uint32_t CB_M = 14;      // bf16 attn row max
constexpr uint32_t CB_PL = 15;     // fp32 attn l parts (UnpackToDestFp32)
constexpr uint32_t CB_OP = 16;     // bf16 attn O parts
constexpr uint32_t CB_PM = 17;     // bf16 attn m parts
constexpr uint32_t CB_D = 18;      // fp32 attn merge weights / QK_ROPE sum_sq
// Static CBs (never re-pointed):
constexpr uint32_t CB_CONST = 19;  // bf16 resident constants (CST_N = 3 tiles)
constexpr uint32_t CB_SYNC = 20;   // raw sync words
constexpr uint32_t CB_OPD = 21;    // raw op descriptors NCRISC -> TRISC (256 B = 64 u32)
constexpr uint32_t CB_ARENA = 22;  // raw contiguous L1 arena
constexpr uint32_t CB_STAT = 23;   // fp32 PACK -> BRISC only (1 stats tile in K_NORM)
constexpr uint32_t CB_CTRL = 24;   // raw runtime CTRL_SCHED copy in L1 (2048 B)

constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_WHAT = 1;
constexpr uint32_t OD_LAYER = 2;
constexpr uint32_t OD_STEP = 3;
constexpr uint32_t OD_KT = 4;
constexpr uint32_t OD_PIECE = 5;
constexpr uint32_t OD_NP = 6;
constexpr uint32_t OD_P0 = 7;
constexpr uint32_t OD_EPI = 8;
constexpr uint32_t OD_RES = 9;
constexpr uint32_t OD_CT = 10;
constexpr uint32_t OD_WSLOTS = 11;
constexpr uint32_t OD_NITEMS = 12;
constexpr uint32_t OD_A = 13;
constexpr uint32_t OA_IN0 = 0;
constexpr uint32_t OA_W = 1;
constexpr uint32_t OA_S16 = 2;
constexpr uint32_t OA_S32 = 3;
constexpr uint32_t OA_O16 = 4;
constexpr uint32_t OA_O32 = 5;
constexpr uint32_t OA_X32 = 6;
constexpr uint32_t OA_SCR = 7;
constexpr uint32_t OA_R = 8;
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
constexpr uint32_t OD_SCH0 = OD_A + OA_N;  // 31..39 (9 UniPC step words)
constexpr uint32_t OD_N = OD_SCH0 + 9;     // 40 <= 64

// ------------------------------------------------------------------ sync words
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_GO = 0;
constexpr uint32_t S_ARR = 1;
constexpr uint32_t S_NCDONE = 2;
constexpr uint32_t S_OPK = 3;
constexpr uint32_t S_W_VAL = 4;
constexpr uint32_t S_NR = 5;
constexpr uint32_t S_SRC_GO = 6;
constexpr uint32_t S_SRC_W = 7;
constexpr uint32_t S_SRC_I = 8;
constexpr uint32_t S_NSTEPS = 9;
constexpr uint32_t S_W_RDY0 = 16;   // 16..25 (up to 10 receiver rows)
constexpr uint32_t S_IV0 = 28;      // 28..39 (up to nq=12 K-pieces)
constexpr uint32_t S_SHARE = 44;    // 44..79
constexpr uint32_t S_WORDS = 80;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_PT = 0;       // prompt row tiles (4, 6, 8)
constexpr uint32_t CT_MAX_PT = 1;   // max PT across buckets (stride inside K_ALL / V_ALL)
constexpr uint32_t CT_EPS = 2;      // f32_bits(1e-6)
constexpr uint32_t CT_INV_D = 3;    // f32_bits(1.0 / 4096.0)
constexpr uint32_t CT_INV_HD = 4;   // f32_bits(1.0 / 128.0)
constexpr uint32_t CT_ARENA = 5;
constexpr uint32_t CT_ACC = 6;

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
constexpr uint32_t C_CTRL = 0;        // uint32 [1, 512] ROW_MAJOR (runtime num_steps + UniPC/Euler coeffs)
constexpr uint32_t C_TEMB = 1;        // bf16 [MAX_STEPS * 128 * 32, 32] TILE (row-bcast timestep embeds)
constexpr uint32_t C_X_VID = 2;       // fp32 [8*32, 192] TILE (flow state video)
constexpr uint32_t C_XL_VID = 3;      // fp32 [8*32, 192] TILE (UniPC x_last video)
constexpr uint32_t C_M0_VID = 4;      // fp32 [8*32, 192] TILE (UniPC m0 video)
constexpr uint32_t C_M1_VID = 5;      // fp32 [8*32, 192] TILE (UniPC m1 video)
constexpr uint32_t C_X_ACT = 6;       // fp32 [32, 64] TILE (flow state action)
constexpr uint32_t C_XL_ACT = 7;      // fp32 [32, 64] TILE (UniPC x_last action)
constexpr uint32_t C_M0_ACT = 8;      // fp32 [32, 64] TILE (UniPC m0 action)
constexpr uint32_t C_M1_ACT = 9;      // fp32 [32, 64] TILE (UniPC m1 action)
constexpr uint32_t C_X_G = 10;        // fp32 [9*32, 4096] TILE
constexpr uint32_t C_XN_G = 11;       // bf16 [9*32, 4096] TILE
constexpr uint32_t C_Q_G = 12;        // bf16 [32 * 9 * 32, 128] TILE
constexpr uint32_t C_K_G = 13;        // bf16 [9*32, 1024] TILE
constexpr uint32_t C_V_G = 14;        // bf16 [9*32, 1024] TILE
constexpr uint32_t C_CTX_G = 15;      // bf16 [9*32, 4096] TILE
constexpr uint32_t C_H_G = 16;        // bf16 [9*32, 12288] TILE
constexpr uint32_t C_K_ALL = 17;      // bf16 [36 * MAX_PT * 32, 1024] TILE (from Stage 1!)
constexpr uint32_t C_V_ALL = 18;      // bf16 [36 * MAX_PT * 32, 1024] TILE (from Stage 1!)
constexpr uint32_t C_MASK_G = 19;     // bf16 [32, (PT+9)*32] TILE
constexpr uint32_t C_COS_G = 20;      // bf16 [9*32, 128] TILE
constexpr uint32_t C_SIN_G = 21;      // bf16 [9*32, 128] TILE
constexpr uint32_t C_VMASK = 22;      // bf16 [8*32, 32] TILE (video noisy row mask)
constexpr uint32_t C_AMASK = 23;      // bf16 [2*32, 32] TILE (action noisy tile mask)
constexpr uint32_t C_W_V2L = 24;      // bf16 [128 * 6 * 32, 32] TILE (col-major [c * 6 + k])
constexpr uint32_t C_B_V2L = 25;      // bf16 [128 * 32, 32] TILE
constexpr uint32_t C_W_A2L = 26;      // bf16 [128 * 2 * 32, 32] TILE (col-major [c * 2 + k])
constexpr uint32_t C_B_A2L = 27;      // bf16 [128 * 32, 32] TILE (bias + action_modality_embed)
constexpr uint32_t C_W_L2V = 28;      // bf16 [6 * 128 * 32, 32] TILE (col-major [c * 128 + k])
constexpr uint32_t C_B_L2V = 29;      // bf16 [6 * 32, 32] TILE
constexpr uint32_t C_W_L2A = 30;      // bf16 [2 * 128 * 32, 32] TILE (col-major [c * 128 + k])
constexpr uint32_t C_B_L2A = 31;      // bf16 [2 * 32, 32] TILE
constexpr uint32_t C_GVEC = 32;       // bf16 [36 * 8 * 32, 32] TILE ([q_norm_s(4), k_norm(4)]/layer)
constexpr uint32_t C_CONST = 33;      // bf16 [32, 3*32] TILE
constexpr uint32_t C_WG0 = 34;        // 34..69: 36 bfp8 8-bank arenas
constexpr uint32_t C_NOCX0 = 70;      // 70..70+NCOL-1
constexpr uint32_t C_N = 70 + NCOL;

constexpr uint32_t W_BUDGET = 229376;

struct Op {
    uint32_t op, kind, what, layer, step;
    uint32_t nb, kt, np, piece, epi, res, ct;
    uint32_t items;
};

struct Lay {
    uint32_t in0, in0_bytes, w, w_slots, s16, s32, o16, o32;
    uint32_t x32, scr, r, q, kv, msk, ss, m, pl, op_, pm, d;
    uint32_t stage, stage_bytes, end;
};

FORCE_INLINE uint32_t split_n(uint32_t total, uint32_t c) { return total / NCOL + (c < total % NCOL ? 1 : 0); }
FORCE_INLINE uint32_t split_0(uint32_t total, uint32_t c) {
    return c * (total / NCOL) + (c < total % NCOL ? c : total % NCOL);
}
FORCE_INLINE uint32_t mm_pairs(const Op& o, uint32_t x) { return split_n(o.np, x); }
FORCE_INLINE uint32_t mm_pair0(const Op& o, uint32_t x) { return split_0(o.np, x); }
FORCE_INLINE uint32_t mm_nq(const Op& o) { return o.kt / o.piece; }
FORCE_INLINE uint32_t mm_page_tiles(const Op& o) { return o.ct * o.piece; }
FORCE_INLINE uint32_t mm_page_bytes(const Op& o) { return mm_page_tiles(o) * c3n::T8; }
FORCE_INLINE uint32_t op_bank_bytes(const Op& o) {
    return c3n::ceil_div(o.np * mm_nq(o), c3n::N_BANKS) * mm_page_bytes(o);
}

#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t MAX_PT = get_compile_time_arg_val(CT_MAX_PT);
constexpr uint32_t NKT = PT + GT;
constexpr uint32_t NP_ATTN = c3n::ceil_div(NKT, 8);

C3_OS Op describe(uint32_t op, uint32_t step) {
    Op o{};
    o.op = op;
    o.step = step;
    uint32_t what = 0, layer = 0;
    if (op == 0) {
        what = W_GEN_IN;
    } else if (op < OP_FIN_RMS) {
        layer = (op - OP_L0) / OPS_PER_LAYER;
        what = W_RMS1 + (op - OP_L0) % OPS_PER_LAYER;
    } else if (op == OP_FIN_RMS) {
        what = W_RMS_FIN;
    } else {
        what = W_GEN_OUT;
    }
    o.what = what;
    o.layer = layer;
    auto mm = [&](uint32_t kt, uint32_t np, uint32_t piece, uint32_t epi, uint32_t res, uint32_t ct) {
        o.kind = K_MM;
        o.nb = GT;
        o.kt = kt;
        o.np = np;
        o.piece = piece;
        o.epi = epi;
        o.res = res;
        o.ct = ct;
    };
    switch (what) {
        case W_GEN_IN:
            o.kind = K_GEN_IN;
            o.items = GT * c3n::NCG;  // 72 <= 110
            break;
        case W_RMS1:
        case W_RMS2:
        case W_RMS_FIN:
            o.kind = K_NORM;
            o.items = GT * c3n::NCG;  // 72 <= 110
            break;
        case W_QKV: mm(c3n::D_T, c3n::NQKV_T / 2, 16, E_NONE, 0, 2); break;
        case W_QK_ROPE:
            o.kind = K_QK_ROPE;
            o.items = GT * (c3n::H_Q + c3n::H_KV);  // 360
            break;
        case W_ATTN:
            o.kind = K_ATTN;
            o.items = GT * c3n::H_KV;  // 72 <= 110
            break;
        case W_O: mm(c3n::NQ_T, c3n::D_T / 4, 16, E_NONE, 1, 4); break;
        case W_GU: mm(c3n::D_T, c3n::I_T / 2, 16, E_SWIGLU, 0, 4); break;
        case W_DOWN: mm(c3n::I_T, c3n::D_T / 2, 48, E_NONE, 1, 2); break;
        case W_GEN_OUT:
            o.kind = K_GEN_OUT;
            o.items = OUT_ITEMS;  // 50 <= 110
            break;
        default: o.kind = K_NOP; break;
    }
    return o;
}

C3_OS uint32_t mm_arena_off(const Op& o) {
    if (o.what == W_QKV) return 0;
    const uint32_t base_op = OP_L0 + o.layer * OPS_PER_LAYER;
    uint32_t off = op_bank_bytes(describe(base_op + 1, 0));  // QKV
    if (o.what == W_O) return off;
    off += op_bank_bytes(describe(base_op + 4, 0));          // O
    if (o.what == W_GU) return off;
    off += op_bank_bytes(describe(base_op + 6, 0));          // GU
    return off;                                              // DOWN
}

C3_OS Lay layout(const Op& o) {
    Lay y{};
    uint32_t a = 0;
    auto take = [&](uint32_t bytes) {
        const uint32_t r = a;
        a += (bytes + 63u) & ~63u;
        return r;
    };
    if (o.kind == K_MM) {
        y.in0_bytes = o.kt * c3n::T16;
        y.in0 = take(y.in0_bytes);
        y.w_slots = W_BUDGET / mm_page_bytes(o);
        if (y.w_slots > 6) y.w_slots = 6;
        if (y.w_slots < 2) y.w_slots = 2;
        y.w = take(y.w_slots * mm_page_bytes(o));
        if (o.res) {
            y.s32 = take(2 * o.ct * c3n::T32);  // double-buffered streamed fp32 residual
            y.o32 = take(2 * o.ct * c3n::T32);
        } else {
            const uint32_t nout = (o.epi == E_SWIGLU) ? (o.ct / 2) : o.ct;
            y.o16 = take(2 * nout * c3n::T16);
        }
        const uint32_t st = mm_page_bytes(o);
        y.stage = 0;
        y.stage_bytes = st;
        if (2 * st > a) a = 2 * st;
    } else if (o.kind == K_NORM) {
        y.x32 = take(c3n::NORM_K * c3n::T32);
        y.scr = take(2 * c3n::T32);
        y.r = take(c3n::NCG * c3n::T32);
        y.d = take(1 * c3n::T32);
        y.o16 = take(c3n::NORM_K * c3n::T16);
    } else if (o.kind == K_QK_ROPE) {
        y.q = take(c3n::HD_T * c3n::T16);
        y.s16 = take(3 * c3n::HD_T * c3n::T16);
        y.d = take(2 * c3n::T32);
        y.scr = take(2 * c3n::T32);
        y.o16 = take(4 * c3n::T16);
    } else if (o.kind == K_ATTN) {
        y.q = take(c3n::GQA * c3n::HD_T * c3n::T16);
        y.kv = take(2 * NKT * c3n::HD_T * c3n::T16);
        y.msk = take(NKT * c3n::T16);
        y.ss = take(8 * c3n::T16);
        y.m = take(c3n::T16);
        y.pl = take(2 * NP_ATTN * c3n::T32);
        y.op_ = take(2 * NP_ATTN * c3n::HD_T * c3n::T16);
        y.pm = take(2 * NP_ATTN * c3n::T16);
        y.d = take(NP_ATTN * c3n::T32);
        y.o16 = take(2 * c3n::HD_T * c3n::T16);
    } else if (o.kind == K_GEN_IN) {
        y.x32 = take(PATCH_T * c3n::T32);                   // up to 6 fp32 tiles
        y.w = take(c3n::NORM_K * PATCH_T * c3n::T16);       // up to 96 bf16 tiles (192 KB)
        y.s16 = take((2 * c3n::NORM_K + 1) * c3n::T16);     // b[0..15], t_emb[16..31], v_mask[32]
        y.o32 = take(8 * c3n::T32);                         // double-buffered 4-tile writes
    } else if (o.kind == K_GEN_OUT) {
        y.in0 = take(c3n::D_T * c3n::T16);                  // 128 bf16 tiles (256 KB)
        y.w = take(c3n::D_T * c3n::T16);                    // 128 bf16 tiles (256 KB)
        y.s16 = take(2 * c3n::T16);                         // bias[0], mask[1]
        y.s32 = take(4 * c3n::T32);                         // x_t, x_last, m0, m1
        y.o32 = take(4 * c3n::T32);                         // x_next, x_cur, mt, old_m0
    }
    y.end = a;
    return y;
}
#endif

}  // namespace cg
