// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (C3N_GEN_DENOISE_TP) multi-chip Tensor-Parallel persistent megakernel (TP=2 1x2 & TP=4 1x4 Ring):
//   - Column-Parallel W_QKV & W_GU, 1-pass 2-head local W_ATTN (zero KV comm!), sharded prefix K_ALL/V_ALL
//   - Row-Parallel W_O & W_DOWN with Zero-DRAM Dual-NoC L1-to-L1 Fabric AllReduce (fabric_tp.hpp)
//   - Per-coordinate east_x support (handles QuietBox 2 Chip 2 east_x=5 vs Chip 3 east_x=6 seamlessly!)
//   - Canonical chip-order fp32 residual accumulation -> BIT-IDENTICAL X_G & UniPC ODE state across all chips!
#pragma once
#include <cstdint>
#include "../../cosmos3_nano/kernels/c3n_common.hpp"

#ifndef C3N_NCOL
#define C3N_NCOL 11
#endif
#ifndef C3N_TP_SIZE
#define C3N_TP_SIZE 2
#endif

namespace cg_tp {

constexpr uint32_t NCOL = C3N_NCOL;
constexpr uint32_t TP_SIZE = C3N_TP_SIZE;
static_assert(NCOL == 11 || NCOL == 12, "C3N_GEN_DENOISE_TP runs on 11x10 or 12x10");
static_assert(TP_SIZE == 2 || TP_SIZE == 4, "C3N_GEN_DENOISE_TP supports TP=2 and TP=4");

constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 9;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;
constexpr uint32_t N_SENDERS = (TP_SIZE == 2) ? 2u : 4u;
constexpr uint32_t SENDER_X[4] = {(TP_SIZE == 2) ? 4u : 3u, (TP_SIZE == 2) ? 9u : 8u, 4u, 9u};

FORCE_INLINE uint32_t sender_k_of(uint32_t x, uint32_t y) {
    if (y != WF_Y) return 255u;
    for (uint32_t k = 0; k < N_SENDERS; ++k) {
        if (x == SENDER_X[k]) return k;
    }
    return 255u;
}

constexpr uint32_t H_Q_TP = c3n::H_Q / TP_SIZE;        // 16 (TP=2) or 8 (TP=4)
constexpr uint32_t H_KV_TP = c3n::H_KV / TP_SIZE;      // 4 (TP=2) or 2 (TP=4)
constexpr uint32_t NQ_TP = H_Q_TP * c3n::HD_T;         // 64 (TP=2) or 32 (TP=4)
constexpr uint32_t NKV_TP = H_KV_TP * c3n::HD_T;       // 16 (TP=2) or 8 (TP=4)
constexpr uint32_t QKV_NG = H_Q_TP + 2u * H_KV_TP;     // 24 (TP=2) or 12 (TP=4)
constexpr uint32_t ATTN_COLS = H_Q_TP / 2u;            // 8 (TP=2) or 4 (TP=4): 1-pass 2-head W_ATTN!
constexpr uint32_t I_TP = c3n::I_T / TP_SIZE;          // 192 (TP=2) or 96 (TP=4)
constexpr uint32_t GU_NG = I_TP / 4u;                  // 48 (TP=2) or 24 (TP=4)
constexpr uint32_t O_PC = (TP_SIZE == 2) ? 16u : 8u;
constexpr uint32_t DOWN_PC = 24u;
constexpr uint32_t MAX_OWN = 14u;

constexpr uint32_t RING_POS = NCOL / 2;
constexpr uint32_t RING_NEG = (NCOL - 1) / 2;
constexpr uint32_t VRING_POS = 4;
constexpr uint32_t VRING_NEG = 4;

constexpr uint32_t VID_T = 8;
constexpr uint32_t ACT_T = 1;
constexpr uint32_t GT = 9;
constexpr uint32_t PATCH_T = 6;
constexpr uint32_t ACT_DIM_T = 2;

constexpr uint32_t CTRL_HEADER_WORDS = 4;
constexpr uint32_t CTRL_WORDS_PER_STEP = 10;
constexpr uint32_t CTRL_TOTAL_WORDS = 512;
constexpr uint32_t CTRL_BYTES = CTRL_TOTAL_WORDS * 4;
constexpr uint32_t W_DEPTH = 8;

// ------------------------------------------------------------------ op sequence (5 ops/layer)
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_MM = 1;
constexpr uint32_t K_ATTN = 2;
constexpr uint32_t K_GEN_IN = 3;
constexpr uint32_t K_GEN_OUT = 4;
constexpr uint32_t K_DONE = 255;

constexpr uint32_t W_GEN_IN = 1;
constexpr uint32_t W_QKV = 2;
constexpr uint32_t W_ATTN = 3;
constexpr uint32_t W_O = 4;
constexpr uint32_t W_GU = 5;
constexpr uint32_t W_DOWN = 6;
constexpr uint32_t W_GEN_OUT = 7;

constexpr uint32_t OPS_PER_LAYER = 5;
constexpr uint32_t OP_L0 = 1;
constexpr uint32_t OP_OUT = OP_L0 + c3n::N_LAYERS * OPS_PER_LAYER;  // 181
constexpr uint32_t OPS_PER_STEP = OP_OUT + 1;                       // 182

constexpr uint32_t E_NONE = 0;
constexpr uint32_t E_SWIGLU = 1;

// ------------------------------------------------------------------ circular buffers (0..29 < 32)
constexpr uint32_t CB_IN0 = 0;
constexpr uint32_t CB_IN08 = 1;
constexpr uint32_t CB_W8 = 2;
constexpr uint32_t CB_W16 = 3;
constexpr uint32_t CB_S16 = 4;
constexpr uint32_t CB_S32 = 5;     // UnpackToDestFp32
constexpr uint32_t CB_O8 = 6;
constexpr uint32_t CB_O16 = 7;
constexpr uint32_t CB_O32 = 8;
constexpr uint32_t CB_X32 = 9;
constexpr uint32_t CB_SCR = 10;
constexpr uint32_t CB_R = 11;
constexpr uint32_t CB_D = 12;
constexpr uint32_t CB_STAT = 13;
constexpr uint32_t CB_Q = 14;
constexpr uint32_t CB_KV = 15;
constexpr uint32_t CB_SS = 16;
constexpr uint32_t CB_P = 17;
constexpr uint32_t CB_M = 18;
constexpr uint32_t CB_OP = 19;
constexpr uint32_t CB_RSTD = 29;   // UnpackToDestFp32
constexpr uint32_t CB_ARENA = 20;
constexpr uint32_t CB_CONST = 21;
constexpr uint32_t CB_SYNC = 22;
constexpr uint32_t CB_OPD = 23;
constexpr uint32_t CB_CTRL = 24;
constexpr uint32_t CB_ROPE = 25;
constexpr uint32_t CB_MASK_G = 26;
constexpr uint32_t CB_XRES_A = 27;
constexpr uint32_t CB_XRES_B = 28;

constexpr uint32_t ARENA_BYTES = 16 * 69632;  // 1,114,112 B

// Fixed non-overlapping persistent L1 slots inside CB_ARENA:
//   Sanctuary band [557,056 .. 786,432) NEVER touched by W_GEN_IN/W_QKV/W_ATTN/W_GU/W_GEN_OUT!
constexpr uint32_t L1_IN0_D = 0;       // 0 .. 262,144 (XN_G: 128t; CTX_G: NQ_TP <= 64t)
constexpr bool AR_BFP8 = (TP_SIZE == 4);
constexpr uint32_t AR_TILE_BYTES = AR_BFP8 ? c3n::T8 : c3n::T16;
constexpr uint32_t AR_BUF0 = (TP_SIZE == 2) ? 614400u : 557056u;
constexpr uint32_t AR_BUF1 = 671744u;
constexpr uint32_t AR_SLOT_BYTES = MAX_OWN * AR_TILE_BYTES;  // 28,672 B (bf16 TP=2) or 15,232 B (bfp8 TP=4)
constexpr uint32_t AR_STAGE_OFF = 600000u;              // Row-9 staging ring (disjoint from prefetch 0..557 KB!)
constexpr uint32_t L1_Q = 786432u;     // 768 KB .. 802,816 (8 bf16 tiles = 2 heads)
constexpr uint32_t L1_KV = 802816u;    // 784 KB .. 1,081,344 (2 * NKT * 4 <= 136 bf16 tiles)
constexpr uint32_t L1_HG = 884736u;    // 864 KB .. 1,093,632 (I_TP <= 192 bfp8 tiles)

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
constexpr uint32_t OD_CT = 9;
constexpr uint32_t OD_WSLOTS = 10;
constexpr uint32_t OD_FLAGS = 11;
constexpr uint32_t OD_A = 12;
constexpr uint32_t OA_IN0 = 0;
constexpr uint32_t OA_W = 1;
constexpr uint32_t OA_S16 = 2;
constexpr uint32_t OA_S32 = 3;
constexpr uint32_t OA_O8 = 4;
constexpr uint32_t OA_O16 = 5;
constexpr uint32_t OA_O32 = 6;
constexpr uint32_t OA_X32 = 7;
constexpr uint32_t OA_SCR = 8;
constexpr uint32_t OA_R = 9;
constexpr uint32_t OA_D = 10;
constexpr uint32_t OA_Q = 11;
constexpr uint32_t OA_KV = 12;
constexpr uint32_t OA_SS = 13;
constexpr uint32_t OA_P = 14;
constexpr uint32_t OA_M = 15;
constexpr uint32_t OA_OP = 16;
constexpr uint32_t OA_AR = 17;
constexpr uint32_t OA_N = 18;
constexpr uint32_t OD_SCH0 = OD_A + OA_N;  // 30..38
constexpr uint32_t OD_N = OD_SCH0 + 9;     // 39 <= 64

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
constexpr uint32_t S_SRC_KV = 8;
constexpr uint32_t S_NSTEPS = 9;
constexpr uint32_t S_WF_PROD = 10;
constexpr uint32_t S_WF_CONS = 11;
constexpr uint32_t S_GVEC = 12;
constexpr uint32_t S_KVF0 = 13;
constexpr uint32_t S_KVF1 = 14;
constexpr uint32_t S_RING_GO = 15;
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
constexpr uint32_t S_AR_START = 48;
constexpr uint32_t S_AR_PROD = 49;
constexpr uint32_t S_AR_CONS = 50;
constexpr uint32_t S_AR_DONE = 51;
constexpr uint32_t S_AR_GO = 52;
constexpr uint32_t S_SRC_ARGO = 53;
constexpr uint32_t S_COL_RDY0 = 54;  // 54..65 (12 cols)
constexpr uint32_t S_SHARE = 68;     // 68..127 (60 u32 words >= OP_WORDS + LAY_WORDS)
constexpr uint32_t S_WORDS = 128;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_PT = 0;
constexpr uint32_t CT_MAX_PT = 1;
constexpr uint32_t CT_EPS = 2;
constexpr uint32_t CT_INV_D = 3;
constexpr uint32_t CT_INV_HD = 4;
constexpr uint32_t CT_ARENA = 5;
constexpr uint32_t CT_EAST_X = 6;
constexpr uint32_t CT_B0 = 7;        // 7..10: West banks
constexpr uint32_t CT_B4 = 11;       // 11..14: East banks
constexpr uint32_t CT_COORD = 15;    // this chip's mesh coord (0..TP_SIZE-1)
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
constexpr uint32_t R_CNT_BASE = 25;
constexpr uint32_t R_PEER_X = 26;
constexpr uint32_t R_PEER_Y = 27;
constexpr uint32_t R_FAB0 = 28;      // fabric connection args follow on sender cores!

// ------------------------------------------------------------------ common runtime args
constexpr uint32_t C_CTRL = 0;
constexpr uint32_t C_TEMB = 1;
constexpr uint32_t C_X_VID = 2;
constexpr uint32_t C_XL_VID = 3;
constexpr uint32_t C_M0_VID = 4;
constexpr uint32_t C_M1_VID = 5;
constexpr uint32_t C_X_ACT = 6;
constexpr uint32_t C_XL_ACT = 7;
constexpr uint32_t C_M0_ACT = 8;
constexpr uint32_t C_M1_ACT = 9;
constexpr uint32_t C_K_ALL = 10;
constexpr uint32_t C_V_ALL = 11;
constexpr uint32_t C_MASK_G = 12;
constexpr uint32_t C_COS_G = 13;
constexpr uint32_t C_SIN_G = 14;
constexpr uint32_t C_VMASK = 15;
constexpr uint32_t C_AMASK = 16;
constexpr uint32_t C_W_V2L = 17;
constexpr uint32_t C_B_V2L = 18;
constexpr uint32_t C_W_A2L = 19;
constexpr uint32_t C_B_A2L = 20;
constexpr uint32_t C_W_L2V = 21;
constexpr uint32_t C_B_L2V = 22;
constexpr uint32_t C_W_L2A = 23;
constexpr uint32_t C_B_L2A = 24;
constexpr uint32_t C_GVEC = 25;
constexpr uint32_t C_CONST = 26;
constexpr uint32_t C_PROF = 27;
constexpr uint32_t C_WG0 = 28;             // 28..63: 36 sharded bfp8 8-bank arenas
constexpr uint32_t C_NOCX0 = 64;           // 64..64+NCOL-1
constexpr uint32_t C_EASTX0 = 64 + NCOL;   // per-coord east_x[0..TP_SIZE-1]

constexpr uint32_t EAST_X = get_compile_time_arg_val(CT_EAST_X);
constexpr uint32_t MY_COORD = get_compile_time_arg_val(CT_COORD);

struct Op {
    uint32_t op, kind, what, layer, step;
    uint32_t nb, kt, np, piece, epi, ct, in0_8;
};

struct Lay {
    uint32_t in0, w, w_slots, s16, s32, o8, o16, o32;
    uint32_t x32, scr, r, d, q, kv, ss, p, m, op_, ar;
    uint32_t stage;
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
FORCE_INLINE uint32_t mm_page_tiles(const Op& o) { return o.ct * o.piece; }
FORCE_INLINE uint32_t mm_page_bytes(const Op& o) { return o.ct * o.piece * c3n::T8; }

#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t MAX_PT = get_compile_time_arg_val(CT_MAX_PT);
constexpr uint32_t NKT = PT + GT;

C3_OS Op describe(uint32_t op, uint32_t step) {
    Op o{};
    o.op = op;
    o.step = step;
    uint32_t what = 0, layer = 0;
    if (op == 0) {
        what = W_GEN_IN;
    } else if (op < OP_OUT) {
        layer = (op - OP_L0) / OPS_PER_LAYER;
        what = W_QKV + (op - OP_L0) % OPS_PER_LAYER;
    } else {
        what = W_GEN_OUT;
    }
    o.what = what;
    o.layer = layer;
    auto mm = [&](uint32_t kt, uint32_t np, uint32_t piece, uint32_t epi, uint32_t ct, uint32_t in0_8) {
        o.kind = K_MM;
        o.nb = GT;
        o.kt = kt;
        o.np = np;
        o.piece = piece;
        o.epi = epi;
        o.ct = ct;
        o.in0_8 = in0_8;
    };
    switch (what) {
        case W_GEN_IN:  o.kind = K_GEN_IN; break;
        case W_QKV:     mm(c3n::D_T, QKV_NG, 16, E_NONE, 4, 0); break;
        case W_ATTN:    o.kind = K_ATTN; break;
        case W_O:       mm(NQ_TP, c3n::D_T / 2, O_PC, E_NONE, 2, 0); break;
        case W_GU:      mm(c3n::D_T, GU_NG, 8, E_SWIGLU, 8, 0); break;
        case W_DOWN:    mm(I_TP, c3n::D_T / 2, DOWN_PC, E_NONE, 2, 1); break;
        case W_GEN_OUT: o.kind = K_GEN_OUT; break;
        default:        o.kind = K_NOP; break;
    }
    return o;
}

C3_OS uint32_t mm_arena_off(const Op& o) {
    constexpr uint32_t QKV_T = (QKV_NG / 2u) * 2u * 64u;
    constexpr uint32_t O_T = (c3n::D_T / 4u) * 1u * (2u * O_PC);
    constexpr uint32_t GU_T = (GU_NG / 2u) * 4u * 64u;
    if (o.what == W_QKV) return 0u;
    if (o.what == W_O) return QKV_T * c3n::T8;
    if (o.what == W_GU) return (QKV_T + O_T) * c3n::T8;
    return (QKV_T + O_T + GU_T) * c3n::T8;
}

C3_OS Lay layout(const Op& o) {
    Lay y{};
    y.stage = 0;
    if (o.what == W_GEN_IN) {
        // Disjoint from AR sanctuary [557,056 .. 786,432)!
        y.x32 = 262144;    // 6 * 4096 = 24,576 -> 286,720
        y.w = 286720;      // 84 * 2048 = 172,032 -> 458,752
        y.s16 = 458752;    // 29 * 2048 = 59,392 -> 518,144 < 557,056
        y.d = 786432;      // 7 * 4096 = 28,672 -> 815,104
        y.r = 815104;      // 12 * 4096 = 49,152 -> 864,256
        y.s32 = 864256;    // 1 * 4096 = 4,096 -> 868,352
        y.o16 = L1_IN0_D;
    } else if (o.what == W_QKV) {
        y.in0 = L1_IN0_D;
        y.w_slots = (TP_SIZE == 2) ? 4u : 3u;
        y.w = 262144;
        const uint32_t w_end = y.w + y.w_slots * 69632u;
        y.s16 = w_end;
        y.q = w_end + 16384u;
        y.d = w_end + 24576u;
        y.scr = w_end + 32768u;
        y.o16 = w_end + 40960u;
    } else if (o.what == W_ATTN) {
        y.q = L1_Q;
        y.kv = L1_KV;
        y.o16 = L1_IN0_D;
        y.ss = 262144;
        y.p = 331776;
        y.m = 401408;
        y.op_ = 405504;
        y.scr = 421888;
    } else if (o.what == W_O) {
        y.in0 = L1_IN0_D;
        y.w_slots = 8;
        y.w = 131072;
        y.d = 409600;
        y.r = 438272;
        y.s32 = 487424;
        y.o16 = L1_IN0_D;
        y.ar = AR_BUF0;
    } else if (o.what == W_GU) {
        y.in0 = L1_IN0_D;
        y.w_slots = (TP_SIZE == 2) ? 5u : 4u;
        y.w = 262144;
        y.o8 = L1_HG;
    } else if (o.what == W_DOWN) {
        y.in0 = L1_HG;
        y.w_slots = 8;
        y.w = 0;
        y.d = 417792;
        y.r = 446464;
        y.s32 = 495616;
        y.o16 = L1_IN0_D;
        y.ar = AR_BUF1;
    } else if (o.what == W_GEN_OUT) {
        y.in0 = L1_IN0_D;
        y.w = 262144;
        y.s16 = 524288;
        y.s32 = 528384;
        y.o32 = 544768;  // -> 561,152 (W_DOWN(35) AR already finished before W_GEN_OUT!)
    }
    return y;
}
#endif

}  // namespace cg_tp
