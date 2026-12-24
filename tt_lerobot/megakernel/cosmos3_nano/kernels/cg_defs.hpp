// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (C3N_GEN_DENOISE) v2.2 persistent megakernel:
//   - 50/50 West/East Bank-Local 8-Bank DRAM Weight Feeder (~414 GB/s sustained!)
//   - Dual-NoC WF_Y=9 (NoC-0 DRAM read -> 8-slot ring -> NoC-1 vertical mcast @ 725 GB/s!)
//   - Zero-Multicast-Storm Dual-NoC Bidirectional 1-Hop Ring All-Gathers (1.2-3.6 us/layer vs 46-59 us/layer!)
//   - Balanced ct=2, pc=32 W_O & W_DOWN (64 pairs -> 32W+32E, max 7 pairs vs 4 quads!) + ct=8 W_GU + ct=4 W_QKV
//   - 100% L1-resident activations across ALL 36 layers & ALL denoising steps
//   - 1-pass 2-head (rt=2) non-chunked ROW_MOP W_ATTN (ZERO p256 3-chunk cliff!)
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

// Bidirectional 1-hop row ring round counts (1 self + POS + NEG == NCOL)
constexpr uint32_t RING_POS = NCOL / 2;         // 5 (NCOL=11) or 6 (NCOL=12)
constexpr uint32_t RING_NEG = (NCOL - 1) / 2;   // 5 (NCOL=11) or 5 (NCOL=12)
// Bidirectional 1-hop vertical ring round counts for GT=9 rows (1 + 4 + 4 == 9)
constexpr uint32_t VRING_POS = 4;
constexpr uint32_t VRING_NEG = 4;

// Tile-aligned generation stream: 8 video tiles (256 rows) + 1 action tile (32 rows) = 9 tiles
constexpr uint32_t VID_T = 8;
constexpr uint32_t ACT_T = 1;
constexpr uint32_t GT = 9;
constexpr uint32_t PATCH_T = 6;    // 192 / 32
constexpr uint32_t ACT_DIM_T = 2;  // 64 / 32

constexpr uint32_t CTRL_HEADER_WORDS = 4;
constexpr uint32_t CTRL_WORDS_PER_STEP = 10;
constexpr uint32_t CTRL_TOTAL_WORDS = 512;
constexpr uint32_t CTRL_BYTES = CTRL_TOTAL_WORDS * 4;

// Uniform weight page geometry (64 bfp8 tiles = 69,632 B)
constexpr uint32_t W_PAGE_TILES = 64;
constexpr uint32_t W_PAGE_BYTES = W_PAGE_TILES * c3n::T8;  // 69,632 B
constexpr uint32_t W_DEPTH = 8;

// ------------------------------------------------------------------ op sequence (5 ops/layer!)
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

// ------------------------------------------------------------------ circular buffers (0..28 < 32)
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
constexpr uint32_t CB_RSTD = 29;   // UnpackToDestFp32 (TRISC2->TRISC0 dedicated RMSNorm rstd!)
constexpr uint32_t CB_ARENA = 20;  // 16 * 69,632 = 1,114,112 B (1,088 KB)
// Static CBs:
constexpr uint32_t CB_CONST = 21;   // 3 * T16 = 6 KB
constexpr uint32_t CB_SYNC = 22;    // 128 * 16 = 2 KB
constexpr uint32_t CB_OPD = 23;     // 2 * 256 = 512 B
constexpr uint32_t CB_CTRL = 24;    // 2 KB
constexpr uint32_t CB_ROPE = 25;    // 8 * T16 = 16 KB
constexpr uint32_t CB_MASK_G = 26;  // NKT * T16 <= 34 KB
constexpr uint32_t CB_XRES_A = 27;  // 16 * T32 = 64 KB (UnpackToDestFp32)
constexpr uint32_t CB_XRES_B = 28;  // 16 * T32 = 64 KB (UnpackToDestFp32)

constexpr uint32_t ARENA_BYTES = 16 * 69632;  // 1,114,112 B

// Fixed non-overlapping persistent L1 activation slots inside CB_ARENA:
constexpr uint32_t L1_IN0_D = 0;      // 0 .. 262,144 (128 bf16 tiles = XN_G[y] or CTX_G[y])
constexpr uint32_t L1_HG = 688128;    // 672 KB .. 1,105,920 (384 bfp8 tiles = H_G[y])
constexpr uint32_t L1_Q = 770048;     // 752 KB .. 802,816 (16 bf16 tiles = Q_G[y, g=x])
constexpr uint32_t L1_KV = 802816;    // 784 KB .. 1,081,344 (2 * NKT * 4 bf16 tiles = K|V[g=x])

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
constexpr uint32_t OA_N = 17;
constexpr uint32_t OD_SCH0 = OD_A + OA_N;  // 29..37
constexpr uint32_t OD_N = OD_SCH0 + 9;     // 38 <= 64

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
constexpr uint32_t S_RING_GO = 15;   // BRISC -> local NCRISC: start +X/+Y ring!
constexpr uint32_t S_W_RDY0 = 16;    // 16..25 (10 receiver rows)
constexpr uint32_t S_MARR = 26;
constexpr uint32_t S_MGO = 27;
constexpr uint32_t S_SRC_MGO = 28;
constexpr uint32_t S_KV_ARR_K = 29;  // W_QKV: K arrived at (g, y)
constexpr uint32_t S_KV_ARR_V = 30;  // W_QKV: V arrived at (g, y)
constexpr uint32_t S_SRC_KVA = 31;   // scratch word for 4-byte K/V arrival write
constexpr uint32_t S_RP0 = 32;       // 32..38: NCRISC +X/+Y ring round flags (0..6)
constexpr uint32_t S_SRC_RP = 39;    // NCRISC ring 4-byte source word
constexpr uint32_t S_RN0 = 40;       // 40..46: BRISC -X/-Y ring round flags (0..6)
constexpr uint32_t S_SRC_RN = 47;    // BRISC ring 4-byte source word
constexpr uint32_t S_SHARE = 64;     // 64..127 (64 u32 words for Op + Lay)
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
constexpr uint32_t CT_B0 = 7;       // 7..10: West DRAM bank IDs
constexpr uint32_t CT_B4 = 11;      // 11..14: East DRAM bank IDs
constexpr uint32_t CT_ACC = 15;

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
constexpr uint32_t R_QKV_PACK = 24;  // 5 x 6-bit head codes
constexpr uint32_t R_N = 25;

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
constexpr uint32_t C_WG0 = 28;    // 28..63: 36 bfp8 8-bank West/East bank-local arenas
constexpr uint32_t C_NOCX0 = 64;  // 64..64+NCOL-1
constexpr uint32_t C_N = 64 + NCOL;

constexpr uint32_t EAST_X = get_compile_time_arg_val(CT_EAST_X);

struct Op {
    uint32_t op, kind, what, layer, step;
    uint32_t nb, kt, np, piece, epi, ct, in0_8;
};

struct Lay {
    uint32_t in0, w, w_slots, s16, s32, o8, o16, o32;
    uint32_t x32, scr, r, d, q, kv, ss, p, m, op_;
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
        case W_QKV:     mm(c3n::D_T, 48, 16, E_NONE, 4, 0); break;
        case W_ATTN:    o.kind = K_ATTN; break;
        case W_O:       mm(c3n::NQ_T, c3n::D_T / 2, 32, E_NONE, 2, 0); break;  // 64 pairs, pc=32, nq=4!
        case W_GU:      mm(c3n::D_T, c3n::I_T / 4, 8, E_SWIGLU, 8, 0); break;  // 96 octets, pc=8, nq=16!
        case W_DOWN:    mm(c3n::I_T, c3n::D_T / 2, 32, E_NONE, 2, 1); break;   // 64 pairs, pc=32, nq=12!
        case W_GEN_OUT: o.kind = K_GEN_OUT; break;
        default:        o.kind = K_NOP; break;
    }
    return o;
}

C3_OS uint32_t mm_arena_off(const Op& o) {
    // Per-bank slots (all exact multiples of 4 -> ZERO padding):
    //   QKV:  24 * (8/4)  = 48  pages/bank
    //   O:    32 * (4/4)  = 32  pages/bank
    //   GU:   48 * (16/4) = 192 pages/bank
    //   DOWN: 32 * (12/4) = 96  pages/bank
    if (o.what == W_QKV) return 0;
    if (o.what == W_O) return 48u * W_PAGE_BYTES;
    if (o.what == W_GU) return (48u + 32u) * W_PAGE_BYTES;
    return (48u + 32u + 192u) * W_PAGE_BYTES;
}

C3_OS Lay layout(const Op& o) {
    Lay y{};
    y.stage = 0;  // WF_Y=9 uses 0 .. 8*69632 = 557,056
    if (o.what == W_GEN_IN) {
        y.x32 = 262144;                        // 6 * 4096 = 24,576
        y.w = 286720;                          // up to 14 * 6 * 2048 = 172,032 -> 458,752
        y.s16 = 458752;                        // up to 29 * 2048 = 59,392 -> 518,144
        y.d = 518144;                          // 7 * 4096 = 28,672 -> 546,816
        y.r = 546816;                          // 12 * 4096 = 49,152 -> 595,968
        y.s32 = 595968;                        // 1 * 4096 = 4,096 -> 600,064
        y.o16 = L1_IN0_D;
    } else if (o.what == W_QKV) {
        y.in0 = L1_IN0_D;                      // 0 .. 262,144
        y.w_slots = 6;
        y.w = 262144;                          // 6 * 69,632 = 417,792 -> 679,936
        y.s16 = 679936;                        // GVEC 8 * 2048 = 16,384 -> 696,320
        y.q = 696320;                          // CB_HEAD 4 * 2048 = 8,192 -> 704,512
        y.d = 704512;                          // sum_sq 2 * 4096 = 8,192 -> 712,704
        y.scr = 712704;                        // rstd 2 * 4096 = 8,192 -> 720,896
        y.o16 = 720896;                        // 20 * 2048 = 40,960 -> 761,856 < L1_Q (770,048)
    } else if (o.what == W_ATTN) {
        y.q = L1_Q;                            // 770,048 .. 802,816
        y.kv = L1_KV;                          // 802,816 .. 1,081,344
        y.o16 = L1_IN0_D;                      // + 16 * g * T16
        y.ss = 262144;                         // 2 * 17 * 2048 = 69,632 -> 331,776
        y.p = 331776;                          // 2 * 17 * 2048 = 69,632 -> 401,408
        y.m = 401408;                          // 2 * 2048 = 4,096 -> 405,504
        y.op_ = 405504;                        // 8 * 2048 = 16,384 -> 421,888
        y.scr = 421888;                        // inv_l 2 * 4096 = 8,192 -> 430,080 < L1_Q
    } else if (o.what == W_O) {
        y.in0 = L1_IN0_D;                      // 0 .. 262,144
        y.w_slots = 8;
        y.w = 262144;                          // 8 * 69,632 = 557,056 -> 819,200
        y.d = 819200;                          // 7 * 4096 = 28,672 -> 847,872
        y.r = 847872;                          // 12 * 4096 = 49,152 -> 897,024
        y.s32 = 897024;                        // 1 * 4096 = 4,096 -> 901,120 < ARENA_BYTES
        y.o16 = L1_IN0_D;
    } else if (o.what == W_GU) {
        y.in0 = L1_IN0_D;                      // 0 .. 262,144
        y.w_slots = 6;
        y.w = 262144;                          // 6 * 69,632 = 417,792 -> 679,936 < L1_HG (688,128)
        y.o8 = L1_HG;                          // + 4 * p0 * T8
    } else if (o.what == W_DOWN) {
        y.in0 = L1_HG;                         // 688,128 .. 1,105,920
        y.w_slots = 8;
        y.w = 0;                               // 8 * 69,632 = 557,056
        y.d = 557056;                          // 7 * 4096 = 28,672 -> 585,728
        y.r = 585728;                          // 12 * 4096 = 49,152 -> 634,880
        y.s32 = 634880;                        // 1 * 4096 = 4,096 -> 638,976 < L1_HG (688,128)
        y.o16 = L1_IN0_D;
    } else if (o.what == W_GEN_OUT) {
        y.in0 = L1_IN0_D;                      // 0 .. 262,144
        y.w = 262144;                          // 128 * 2048 = 262,144 -> 524,288
        y.s16 = 524288;                        // 2 * 2048 = 4,096 -> 528,384
        y.s32 = 528384;                        // 4 * 4096 = 16,384 -> 544,768
        y.o32 = 544768;                        // 4 * 4096 = 16,384 -> 561,152
    }
    return y;
}
#endif

}  // namespace cg
