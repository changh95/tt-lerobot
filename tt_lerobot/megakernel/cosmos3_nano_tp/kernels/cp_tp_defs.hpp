// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (C3N_PREFIX_TP) multi-chip Tensor-Parallel persistent megakernel (TP=2 1x2 & TP=4 1x4 Ring):
//   - Column-Parallel W_QKV & W_GU, 1-pass 2-head local W_ATTN (zero KV comm!), sharded K_ALL/V_ALL
//   - Row-Parallel W_O & W_DOWN with Zero-DRAM Dual-NoC L1-to-L1 Fabric AllReduce (fabric_tp.hpp)
//   - Per-coordinate east_x support (handles QuietBox 2 Chip 2 east_x=5 vs Chip 3 east_x=6 seamlessly!)
//   - Canonical chip-order fp32 residual accumulation -> BIT-IDENTICAL across all TP chips!
#pragma once
#include <cstdint>
#include "../../cosmos3_nano/kernels/c3n_common.hpp"

#ifndef C3N_NCOL
#define C3N_NCOL 11
#endif
#ifndef C3N_TP_SIZE
#define C3N_TP_SIZE 2
#endif

namespace cp_tp {

constexpr uint32_t NCOL = C3N_NCOL;
constexpr uint32_t TP_SIZE = C3N_TP_SIZE;
static_assert(NCOL == 11 || NCOL == 12, "C3N_PREFIX_TP runs on 11x10 or 12x10");
static_assert(TP_SIZE == 2 || TP_SIZE == 4, "C3N_PREFIX_TP supports TP=2 and TP=4");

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
constexpr uint32_t MAX_OWN = 14u;                      // max tiles per col for D_T=128, NCOL=11, east_x in {5,6}

constexpr uint32_t RING_POS = NCOL / 2;
constexpr uint32_t RING_NEG = (NCOL - 1) / 2;
constexpr uint32_t W_DEPTH = 8;

// ------------------------------------------------------------------ op sequence (177 ops total)
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_MM = 1;
constexpr uint32_t K_ATTN = 2;
constexpr uint32_t K_EMBED = 3;

constexpr uint32_t W_EMBED = 1;
constexpr uint32_t W_QKV = 2;
constexpr uint32_t W_ATTN = 3;
constexpr uint32_t W_O = 4;
constexpr uint32_t W_GU = 5;
constexpr uint32_t W_DOWN = 6;

constexpr uint32_t OPS_PER_LAYER = 5;
constexpr uint32_t OP_L0 = 1;
constexpr uint32_t OP_L35 = OP_L0 + (c3n::N_LAYERS - 1) * OPS_PER_LAYER;  // 176
constexpr uint32_t N_OPS = OP_L35 + 1;                                     // 177

constexpr uint32_t E_NONE = 0;
constexpr uint32_t E_SWIGLU = 1;

// ------------------------------------------------------------------ circular buffers (0..24 < 32)
constexpr uint32_t CB_IN0 = 0;
constexpr uint32_t CB_IN08 = 1;
constexpr uint32_t CB_W8 = 2;
constexpr uint32_t CB_S16 = 3;
constexpr uint32_t CB_S32 = 4;
constexpr uint32_t CB_O8 = 5;
constexpr uint32_t CB_O16 = 6;
constexpr uint32_t CB_SCR = 7;
constexpr uint32_t CB_R = 8;
constexpr uint32_t CB_D = 9;
constexpr uint32_t CB_STAT = 10;
constexpr uint32_t CB_Q = 11;
constexpr uint32_t CB_KV = 12;
constexpr uint32_t CB_SS = 13;
constexpr uint32_t CB_P = 14;
constexpr uint32_t CB_M = 15;
constexpr uint32_t CB_OP = 16;
constexpr uint32_t CB_ARENA = 17;
constexpr uint32_t CB_CONST = 18;
constexpr uint32_t CB_SYNC = 19;
constexpr uint32_t CB_OPD = 20;
constexpr uint32_t CB_ROPE = 21;
constexpr uint32_t CB_MASK_P = 22;
constexpr uint32_t CB_XRES_A = 23;
constexpr uint32_t CB_XRES_B = 24;

constexpr uint32_t ARENA_BYTES = 16 * 69632;  // 1,114,112 B

// Fixed non-overlapping persistent L1 slots inside CB_ARENA:
//   Sanctuary band [557,056 .. 786,432) NEVER touched by W_EMBED/W_QKV/W_ATTN/W_GU!
//   TP=2: AR_BUF0 = 614,400 (56 KB), AR_BUF1 = 671,744 (56 KB)
//   TP=4: AR_BUF0 = 557,056 (112 KB), AR_BUF1 = 671,744 (112 KB)
constexpr uint32_t L1_IN0_D = 0;       // 0 .. 262,144 (XN_U: 128t; CTX_U: NQ_TP <= 64t)
constexpr bool AR_BFP8 = (TP_SIZE == 4);
constexpr uint32_t AR_TILE_BYTES = AR_BFP8 ? c3n::T8 : c3n::T16;
constexpr uint32_t AR_BUF0 = (TP_SIZE == 2) ? 614400u : 557056u;
constexpr uint32_t AR_BUF1 = 671744u;
constexpr uint32_t AR_SLOT_BYTES = MAX_OWN * AR_TILE_BYTES;  // 28,672 B (bf16 TP=2) or 15,232 B (bfp8 TP=4)
constexpr uint32_t AR_STAGE_OFF = 600000u;              // Row-9 staging ring (600 KB..636 KB, disjoint from prefetch 0..557 KB!)
constexpr uint32_t L1_Q = 786432u;     // 768 KB .. 802,816 (8 bf16 tiles = 2 heads)
constexpr uint32_t L1_KV = 802816u;    // 784 KB .. 933,888 (2 * PT * 4 <= 64 bf16 tiles)
constexpr uint32_t L1_HG = 884736u;    // 864 KB .. 1,093,632 (I_TP <= 192 bfp8 tiles = 204 KB)

constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_WHAT = 1;
constexpr uint32_t OD_LAYER = 2;
constexpr uint32_t OD_KT = 3;
constexpr uint32_t OD_PIECE = 4;
constexpr uint32_t OD_NP = 5;
constexpr uint32_t OD_P0 = 6;
constexpr uint32_t OD_EPI = 7;
constexpr uint32_t OD_CT = 8;
constexpr uint32_t OD_WSLOTS = 9;
constexpr uint32_t OD_FLAGS = 10;  // bit 0: in0_8; bit 1: xres_in_b; bit 2: last_layer_down; bit 3: is_l35
constexpr uint32_t OD_A = 11;
constexpr uint32_t OA_IN0 = 0;
constexpr uint32_t OA_W = 1;
constexpr uint32_t OA_S16 = 2;
constexpr uint32_t OA_S32 = 3;
constexpr uint32_t OA_O8 = 4;
constexpr uint32_t OA_O16 = 5;
constexpr uint32_t OA_SCR = 6;
constexpr uint32_t OA_R = 7;
constexpr uint32_t OA_D = 8;
constexpr uint32_t OA_Q = 9;
constexpr uint32_t OA_KV = 10;
constexpr uint32_t OA_SS = 11;
constexpr uint32_t OA_P = 12;
constexpr uint32_t OA_M = 13;
constexpr uint32_t OA_OP = 14;
constexpr uint32_t OA_AR = 15;
constexpr uint32_t OA_N = 16;
constexpr uint32_t OD_N = OD_A + OA_N;  // 27 <= 64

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
constexpr uint32_t S_WF_PROD = 8;
constexpr uint32_t S_WF_CONS = 9;
constexpr uint32_t S_GVEC = 10;
constexpr uint32_t S_RING_GO = 11;
constexpr uint32_t S_AR_START = 12;
constexpr uint32_t S_AR_PROD = 13;
constexpr uint32_t S_AR_CONS = 14;
constexpr uint32_t S_AR_DONE = 15;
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
constexpr uint32_t S_AR_GO = 48;
constexpr uint32_t S_SRC_ARGO = 49;
constexpr uint32_t S_COL_RDY0 = 52;  // 52..63 (12 cols)
constexpr uint32_t S_SHARE = 68;     // 68..127 (60 u32 words >= OP_WORDS + LAY_WORDS)
constexpr uint32_t S_WORDS = 128;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_PT = 0;
constexpr uint32_t CT_MAX_PT = 1;
constexpr uint32_t CT_P = 2;
constexpr uint32_t CT_EPS = 3;
constexpr uint32_t CT_INV_D = 4;
constexpr uint32_t CT_INV_HD = 5;
constexpr uint32_t CT_ARENA = 6;
constexpr uint32_t CT_EAST_X = 7;
constexpr uint32_t CT_B0 = 8;        // 8..11: West banks
constexpr uint32_t CT_B4 = 12;       // 12..15: East banks
constexpr uint32_t CT_COORD = 16;    // this chip's mesh coord (0..TP_SIZE-1)
constexpr uint32_t CT_ACC = 17;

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
constexpr uint32_t C_K_ALL = 0;
constexpr uint32_t C_V_ALL = 1;
constexpr uint32_t C_TOK = 2;
constexpr uint32_t C_EMB = 3;
constexpr uint32_t C_MASK = 4;
constexpr uint32_t C_COS_P = 5;
constexpr uint32_t C_SIN_P = 6;
constexpr uint32_t C_PVEC = 7;
constexpr uint32_t C_CONST = 8;
constexpr uint32_t C_WU0 = 9;             // 9..44: 36 sharded bfp8 8-bank arenas
constexpr uint32_t C_NOCX0 = 45;          // 45..45+NCOL-1
constexpr uint32_t C_EASTX0 = 45 + NCOL;  // per-coord east_x[0..TP_SIZE-1]

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t EAST_X = get_compile_time_arg_val(CT_EAST_X);
constexpr uint32_t MY_COORD = get_compile_time_arg_val(CT_COORD);
constexpr uint32_t VRING_POS = PT / 2;
constexpr uint32_t VRING_NEG = (PT - 1) / 2;

struct Op {
    uint32_t op, kind, what, layer;
    uint32_t nb, kt, np, piece, epi, ct, in0_8;
};

struct Lay {
    uint32_t in0, w, w_slots, s16, s32, o8, o16;
    uint32_t scr, r, d, q, kv, ss, p, m, op_, ar;
    uint32_t tok, rm, stage;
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
constexpr uint32_t MAX_PT = get_compile_time_arg_val(CT_MAX_PT);
constexpr uint32_t P_TOK = get_compile_time_arg_val(CT_P);

C3_OS Op describe(uint32_t op) {
    Op o{};
    o.op = op;
    uint32_t what = 0, layer = 0;
    if (op == 0) {
        what = W_EMBED;
    } else if (op < OP_L35) {
        layer = (op - OP_L0) / OPS_PER_LAYER;
        what = W_QKV + (op - OP_L0) % OPS_PER_LAYER;
    } else {
        layer = c3n::N_LAYERS - 1;
        what = W_QKV;
    }
    o.what = what;
    o.layer = layer;
    auto mm = [&](uint32_t kt, uint32_t np, uint32_t piece, uint32_t epi, uint32_t ct, uint32_t in0_8) {
        o.kind = K_MM;
        o.nb = PT;
        o.kt = kt;
        o.np = np;
        o.piece = piece;
        o.epi = epi;
        o.ct = ct;
        o.in0_8 = in0_8;
    };
    switch (what) {
        case W_EMBED: o.kind = K_EMBED; break;
        case W_QKV:   mm(c3n::D_T, QKV_NG, 16, E_NONE, 4, 0); break;
        case W_ATTN:  o.kind = K_ATTN; break;
        case W_O:     mm(NQ_TP, c3n::D_T / 2, O_PC, E_NONE, 2, 0); break;
        case W_GU:    mm(c3n::D_T, GU_NG, 8, E_SWIGLU, 8, 0); break;
        case W_DOWN:  mm(I_TP, c3n::D_T / 2, DOWN_PC, E_NONE, 2, 1); break;
        default:      o.kind = K_NOP; break;
    }
    return o;
}

C3_OS uint32_t mm_arena_off(const Op& o) {
    // Exact zero-waste per-bank byte offsets matching pack_prefix_layer_tp_arenas:
    constexpr uint32_t QKV_T = (QKV_NG / 2u) * 2u * 64u;                         // 1536 (TP=2) or 768 (TP=4)
    constexpr uint32_t O_T = (c3n::D_T / 4u) * 1u * (2u * O_PC);                 // 1024 (TP=2) or 512 (TP=4)
    constexpr uint32_t GU_T = (GU_NG / 2u) * 4u * 64u;                           // 6144 (TP=2) or 3072 (TP=4)
    if (o.what == W_QKV) return 0u;
    if (o.what == W_O) return QKV_T * c3n::T8;
    if (o.what == W_GU) return (QKV_T + O_T) * c3n::T8;
    return (QKV_T + O_T + GU_T) * c3n::T8;
}

C3_OS Lay layout(const Op& o) {
    Lay y{};
    y.stage = 0;
    if (o.what == W_EMBED) {
        y.tok = 262144;
        y.rm = 263168;
        y.s16 = 291840;
        y.d = 320512;
        y.r = 349184;
        y.s32 = 398336;
        y.o16 = L1_IN0_D;
    } else if (o.what == W_QKV) {
        y.in0 = L1_IN0_D;
        y.w_slots = (TP_SIZE == 2) ? 4u : 3u;
        y.w = 262144;
        const uint32_t w_end = y.w + y.w_slots * 69632u;  // 540,672 (TP=2) or 471,040 (TP=4)
        y.s16 = w_end;
        y.q = w_end + 16384u;
        y.d = w_end + 24576u;
        y.scr = w_end + 32768u;
        y.o16 = w_end + 40960u;  // + 12*2048 = 606,208 < AR_BUF0 (614,400) on TP=2; < 528,384 < 557,056 on TP=4!
    } else if (o.what == W_ATTN) {
        y.q = L1_Q;
        y.kv = L1_KV;
        y.o16 = L1_IN0_D;
        y.ss = 262144;
        y.p = 294912;
        y.m = 327680;
        y.op_ = 331776;
        y.scr = 348160;
    } else if (o.what == W_O) {
        y.in0 = L1_IN0_D;  // 0 .. NQ_TP*2048 <= 131,072
        y.w_slots = 8;
        y.w = 131072;      // + 8 * (34,816 or 17,408) <= 409,600
        y.d = 409600;
        y.r = 438272;
        y.s32 = 487424;    // -> 491,520 < AR_BUF0!
        y.o16 = L1_IN0_D;
        y.ar = AR_BUF0;
    } else if (o.what == W_GU) {
        y.in0 = L1_IN0_D;
        y.w_slots = (TP_SIZE == 2) ? 5u : 4u;  // 262,144 + 5*69632 = 610,304 < AR_BUF0 (614,400) / 540,672 < 557,056!
        y.w = 262144;
        y.o8 = L1_HG;
    } else if (o.what == W_DOWN) {
        y.in0 = L1_HG;     // 884,736 .. 1,093,632
        y.w_slots = 8;
        y.w = 0;           // + 8 * (34,816 or 52,224) <= 417,792
        y.d = 417792;
        y.r = 446464;
        y.s32 = 495616;    // -> 499,712 < AR_BUF0!
        y.o16 = L1_IN0_D;
        y.ar = AR_BUF1;
    }
    return y;
}
#endif

}  // namespace cp_tp
