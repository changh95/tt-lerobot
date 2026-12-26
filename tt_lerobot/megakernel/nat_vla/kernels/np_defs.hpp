// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (NAT_PREFIX) persistent megakernel:
//   On-device Multimodal Embed (Vision + Text + Pad) +
//   16L LiquidAI LFM2-350M Hybrid Prefill (10 ShortConv L_cache=3 + 6 FullAttention H_Q=16/H_KV=8) +
//   Exact conv_state[0..9] (bx[L-2], bx[L-1]) & KV cache[0..5] & OUT_HIDDEN (row L-1) handoff to NAT_DECODE!
#pragma once
#include <cstdint>
#include "nat_common.hpp"

#ifndef NAT_NCOL
#define NAT_NCOL 11
#endif

namespace np {

constexpr uint32_t NCOL = NAT_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "NAT_PREFIX runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 8;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ LFM2-350M model constants (tiles)
constexpr uint32_t P_D = 32;        // hidden 1024
constexpr uint32_t P_I = 144;       // intermediate 4608
constexpr uint32_t P_L = 16;        // 16 layers
constexpr uint32_t NCG_P = 4;       // RMSNorm / Embed col groups: 4 * 8 = 32 tiles
constexpr uint32_t P_CONV_IN = 96;  // [B(32) | C(32) | X(32)] = 48 pairs
constexpr uint32_t P_HQ = 16;
constexpr uint32_t P_HKV = 8;
constexpr uint32_t P_GQA = 2;
constexpr uint32_t P_HD = 2;        // head_dim 64
constexpr uint32_t P_NQ = 32;
constexpr uint32_t P_NKV = 16;
constexpr uint32_t P_FQKV = 64;     // [Q(32) | K(16) | V(16)] = 32 pairs
constexpr uint32_t P_N_CONV = 10;
constexpr uint32_t P_N_FULL = 6;

constexpr uint32_t PIECE_32 = 8;    // 32 / 8 = 4 K-pieces
constexpr uint32_t PIECE_144 = 16;  // 144 / 16 = 9 K-pieces

// FullAttention layers: 2, 5, 8, 10, 12, 14 -> bitmask 0x5524
constexpr uint32_t FULL_MASK = (1u << 2) | (1u << 5) | (1u << 8) | (1u << 10) | (1u << 12) | (1u << 14);
FORCE_INLINE bool is_full_layer(uint32_t l) { return (FULL_MASK & (1u << l)) != 0u; }
FORCE_INLINE uint32_t full_idx(uint32_t l) {
    uint32_t idx = 0;
    for (uint32_t i = 0; i < l; ++i) {
        if (is_full_layer(i)) {
            ++idx;
        }
    }
    return idx;
}
FORCE_INLINE uint32_t conv_idx(uint32_t l) { return l - full_idx(l); }

constexpr uint32_t TOK_FLAG_VISION = 0x80000000u;
constexpr uint32_t TOK_FLAG_PAD = 0x20000000u;

// ------------------------------------------------------------------ op kinds & whats
constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_EMBED = 1;
constexpr uint32_t K_MM = 2;
constexpr uint32_t K_RMS = 3;
constexpr uint32_t K_SCONV = 4;
constexpr uint32_t K_QKNORM = 5;
constexpr uint32_t K_FATTN = 6;

constexpr uint32_t W_EMBED = 1;
constexpr uint32_t W_VRMS1 = 2;
constexpr uint32_t W_CONV_IN = 3;
constexpr uint32_t W_SHORTCONV = 4;
constexpr uint32_t W_FQKV = 5;
constexpr uint32_t W_FQKNORM = 6;
constexpr uint32_t W_FATTN = 7;
constexpr uint32_t W_VO = 8;
constexpr uint32_t W_VRMS2 = 9;
constexpr uint32_t W_VGU = 10;
constexpr uint32_t W_VDOWN = 11;
constexpr uint32_t W_FINAL_RMS = 12;

// 1 (EMBED) + 10*7 (conv layers) + 6*8 (attn layers) + 1 (FINAL_RMS) = 120 ops (ZERO NOPs!)
constexpr uint32_t N_OPS = 1 + P_N_CONV * 7 + P_N_FULL * 8 + 1;  // 120

constexpr uint32_t E_NONE = 0;
constexpr uint32_t E_RES = 1;
constexpr uint32_t E_SWIGLU = 2;

// ------------------------------------------------------------------ circular buffers (0..22)
// Group 1: STRICTLY NCRISC -> TRISC0
constexpr uint32_t CB_IN0 = 0;     // bf16 MM in0
constexpr uint32_t CB_W16 = 1;     // bf16 MM weights
constexpr uint32_t CB_S16 = 2;     // bf16 side (MM residual / RMS gamma / QKNorm w+RoPE)
constexpr uint32_t CB_Q = 3;       // bf16 (RMS input / QKNorm data / FAttn Q / ShortConv B)
constexpr uint32_t CB_KV = 4;      // bf16 (FAttn K|V / ShortConv conv_w)
constexpr uint32_t CB_MSK = 5;     // bf16 (FAttn mask / RMS conv valid mask / ShortConv C)
constexpr uint32_t CB_X = 6;       // bf16 (ShortConv X)
constexpr uint32_t CB_R = 7;       // fp32 (RMS gathered partial x^2 sums)
// Group 2: STRICTLY TRISC2 -> BRISC
constexpr uint32_t CB_O16 = 8;     // bf16 out
constexpr uint32_t CB_O32 = 9;     // fp32 out (RMS local partial x^2)
// Group 3: STRICTLY TRISC2 -> TRISC0
constexpr uint32_t CB_SCR = 10;    // fp32 (RMS/QKNorm rstd)
constexpr uint32_t CB_IR = 11;     // fp32 (QKNorm partial x^2)
constexpr uint32_t CB_BX = 12;     // bf16 (ShortConv bx = B * X, PT tiles resident in L1!)
constexpr uint32_t CB_SS = 13;     // bf16 (FAttn scores / P)
constexpr uint32_t CB_M = 14;      // bf16 (FAttn rowmax / online m)
constexpr uint32_t CB_PL = 15;     // fp32 (FAttn inv-sum / online l, UnpackToDestFp32)
constexpr uint32_t CB_OP = 16;     // fp32 (FAttn online O accum for PT > 8, UnpackToDestFp32)
// Group 4: Static CBs
constexpr uint32_t CB_CONST = 17;  // bf16 resident constants (CST_CONV_N = 7)
constexpr uint32_t CB_SYNC = 18;   // raw sync words
constexpr uint32_t CB_OPD = 19;    // raw op descriptors NCRISC -> TRISC
constexpr uint32_t CB_ARENA = 20;  // raw contiguous L1 arena
constexpr uint32_t N_CBS = 21;

constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_WHAT = 1;
constexpr uint32_t OD_LAYER = 2;
constexpr uint32_t OD_RPB = 3;
constexpr uint32_t OD_KT = 4;
constexpr uint32_t OD_PIECE = 5;
constexpr uint32_t OD_NP = 6;
constexpr uint32_t OD_NITEMS = 7;
constexpr uint32_t OD_EPI = 8;
constexpr uint32_t OD_WSLOTS = 9;
constexpr uint32_t OD_ARG0 = 10;   // RMS: apply_mask; SCONV: t_last; FATTN: n_queries
constexpr uint32_t OD_ARG1 = 11;
constexpr uint32_t OD_A = 12;
constexpr uint32_t OA_IN0 = 0;
constexpr uint32_t OA_W = 1;
constexpr uint32_t OA_S16 = 2;
constexpr uint32_t OA_Q = 3;
constexpr uint32_t OA_KV = 4;
constexpr uint32_t OA_MSK = 5;
constexpr uint32_t OA_X = 6;
constexpr uint32_t OA_R = 7;
constexpr uint32_t OA_O16 = 8;
constexpr uint32_t OA_O32 = 9;
constexpr uint32_t OA_SCR = 10;
constexpr uint32_t OA_IR = 11;
constexpr uint32_t OA_BX = 12;
constexpr uint32_t OA_SS = 13;
constexpr uint32_t OA_M = 14;
constexpr uint32_t OA_PL = 15;
constexpr uint32_t OA_OP = 16;
constexpr uint32_t OA_N = 17;
constexpr uint32_t OD_N = OD_A + OA_N;  // 29

// ------------------------------------------------------------------ sync words
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_GO = 0;
constexpr uint32_t S_ARR = 1;
constexpr uint32_t S_NCDONE = 2;
constexpr uint32_t S_OPK = 3;
constexpr uint32_t S_W_VAL = 4;
constexpr uint32_t S_NR0 = 5;
constexpr uint32_t S_KVX = 6;
constexpr uint32_t S_SRC_GO = 7;
constexpr uint32_t S_SRC_W = 8;
constexpr uint32_t S_SRC_I = 9;
constexpr uint32_t S_CTRL = 12;    // 12..15 (64 B, 64B-aligned: 12*16 = 192 = 3*64!)
constexpr uint32_t S_W_RDY0 = 16;  // 16..23 (8 rows)
constexpr uint32_t S_IV0 = 24;     // 24..35 (up to 12 cols)
constexpr uint32_t S_SHARE = 40;   // 40..63 (384 B)
constexpr uint32_t S_WORDS = 64;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_PT = 0;
constexpr uint32_t CT_PLEN = 1;
constexpr uint32_t CT_EPS_RMS = 2;
constexpr uint32_t CT_ARENA = 3;
constexpr uint32_t CT_ACC = 4;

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
constexpr uint32_t R_NOCY0 = 14;
constexpr uint32_t R_N = 24;

// ------------------------------------------------------------------ common runtime args
constexpr uint32_t C_VIS_OUT = 0;
constexpr uint32_t C_TOK = 1;
constexpr uint32_t C_CTRL = 2;
constexpr uint32_t C_EMB = 3;
constexpr uint32_t C_MASK2D = 4;
constexpr uint32_t C_CONVMASK = 5;
constexpr uint32_t C_COS_P = 6;
constexpr uint32_t C_SIN_P = 7;
constexpr uint32_t C_CONST = 8;
constexpr uint32_t C_X_V = 9;
constexpr uint32_t C_XN_V = 10;
constexpr uint32_t C_BCX_B = 11;
constexpr uint32_t C_BCX_C = 12;
constexpr uint32_t C_BCX_X = 13;
constexpr uint32_t C_Q_RAW = 14;
constexpr uint32_t C_K_RAW = 15;
constexpr uint32_t C_Q_V = 16;
constexpr uint32_t C_CTX_V = 17;
constexpr uint32_t C_H_V = 18;
constexpr uint32_t C_PREFIX_OUT = 19;
constexpr uint32_t C_OUT_HIDDEN = 20;
constexpr uint32_t C_CONV_STATE = 21;
constexpr uint32_t C_NORMW = 22;   // [(2*16 + 1) * 32, 32] bf16 row-bcast gamma tiles
constexpr uint32_t C_CONVW = 23;   // [10 * 32, 32] bf16 compact conv_w tiles (row 0=w2, 1=w1, 2=w0)
constexpr uint32_t C_QKNORM = 24;  // [6 * 4, 32] bf16 row-bcast Q/K norm tiles
constexpr uint32_t C_WL0 = 25;     // 25..40 (16 layer bf16 arenas)
constexpr uint32_t C_KC0 = 41;     // 41..46 (6 persistent bf16 K caches)
constexpr uint32_t C_VC0 = 47;     // 47..52 (6 persistent bf16 V caches)
constexpr uint32_t C_NOCX0 = 53;   // 53..53+NCOL-1
constexpr uint32_t C_N = 53 + NCOL;

struct Op {
    uint32_t op, kind, what, layer;
    uint32_t nb, rpb, kt, np, piece, epi;
    uint32_t items;
};

struct Lay {
    uint32_t in0, w, w_slots, s16, q, kv, msk, x, r, o16, o32, scr, ir, bx, ss, m, pl, op_, stage, end;
};

FORCE_INLINE uint32_t split_n(uint32_t total, uint32_t c) { return total / NCOL + (c < total % NCOL ? 1 : 0); }
FORCE_INLINE uint32_t split_0(uint32_t total, uint32_t c) {
    return c * (total / NCOL) + (c < total % NCOL ? c : total % NCOL);
}
FORCE_INLINE uint32_t mm_pairs(const Op& o, uint32_t x) { return split_n(o.np, x); }
FORCE_INLINE uint32_t mm_pair0(const Op& o, uint32_t x) { return split_0(o.np, x); }
FORCE_INLINE uint32_t mm_nq(const Op& o) { return o.kt / o.piece; }
FORCE_INLINE uint32_t mm_page_tiles(const Op& o) { return 2 * o.piece; }
FORCE_INLINE uint32_t mm_page_bytes(const Op& o) { return mm_page_tiles(o) * nat::T16; }

FORCE_INLINE uint32_t mm_bank_slots(uint32_t np, uint32_t nq) {
    uint32_t cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t cx = 0; cx < NCOL; ++cx) {
        const uint32_t pc = split_n(np, cx) * nq;
        const uint32_t full = pc >> 3, rem = pc & 7u;
        for (uint32_t b = 0; b < 8; ++b) {
            cnt[b] += full;
        }
        for (uint32_t r = 0; r < rem; ++r) {
            cnt[(cx + r) & 7u] += 1;
        }
    }
    uint32_t mx = 0;
    for (uint32_t b = 0; b < 8; ++b) {
        if (cnt[b] > mx) {
            mx = cnt[b];
        }
    }
    return mx;
}

FORCE_INLINE uint32_t mm_arena_off(const Op& o) {
    if (o.what == W_CONV_IN || o.what == W_FQKV) {
        return 0;
    }
    const uint32_t p0_np = is_full_layer(o.layer) ? (P_FQKV / 2) : (P_CONV_IN / 2);
    uint32_t off = mm_bank_slots(p0_np, P_D / PIECE_32) * (2 * PIECE_32 * nat::T16);
    if (o.what == W_VO) {
        return off;
    }
    off += mm_bank_slots(P_D / 2, P_D / PIECE_32) * (2 * PIECE_32 * nat::T16);
    if (o.what == W_VGU) {
        return off;
    }
    off += mm_bank_slots(P_I, P_D / PIECE_32) * (2 * PIECE_32 * nat::T16);
    return off;  // W_VDOWN
}

FORCE_INLINE Op make_op(uint32_t op, uint32_t pt) {
    Op o{};
    o.op = op;
    const uint32_t nb = (pt == 12) ? 6u : pt;
    const uint32_t rpb = pt / nb;
    if (op == 0) {
        o.kind = K_EMBED;
        o.what = W_EMBED;
        o.items = pt * NCG_P;
        return o;
    }
    if (op == N_OPS - 1) {
        o.kind = K_RMS;
        o.what = W_FINAL_RMS;
        o.layer = P_L;
        o.items = pt * NCG_P;
        return o;
    }
    uint32_t cur = 1;
    for (uint32_t l = 0; l < P_L; ++l) {
        const bool full = is_full_layer(l);
        const uint32_t n_l = full ? 8u : 7u;
        if (op < cur + n_l) {
            o.layer = l;
            const uint32_t sub = op - cur;
            if (sub == 0) {
                o.kind = K_RMS;
                o.what = W_VRMS1;
                o.items = pt * NCG_P;
                return o;
            }
            if (!full) {
                switch (sub) {
                    case 1:
                        o.kind = K_MM;
                        o.what = W_CONV_IN;
                        o.nb = nb;
                        o.rpb = rpb;
                        o.kt = P_D;
                        o.np = P_CONV_IN / 2;
                        o.piece = PIECE_32;
                        o.epi = E_NONE;
                        return o;
                    case 2:
                        o.kind = K_SCONV;
                        o.what = W_SHORTCONV;
                        o.items = P_D;
                        return o;
                    case 3:
                        o.kind = K_MM;
                        o.what = W_VO;
                        o.nb = nb;
                        o.rpb = rpb;
                        o.kt = P_D;
                        o.np = P_D / 2;
                        o.piece = PIECE_32;
                        o.epi = E_RES;
                        return o;
                    case 4:
                        o.kind = K_RMS;
                        o.what = W_VRMS2;
                        o.items = pt * NCG_P;
                        return o;
                    case 5:
                        o.kind = K_MM;
                        o.what = W_VGU;
                        o.nb = nb;
                        o.rpb = rpb;
                        o.kt = P_D;
                        o.np = P_I;
                        o.piece = PIECE_32;
                        o.epi = E_SWIGLU;
                        return o;
                    default:
                        o.kind = K_MM;
                        o.what = W_VDOWN;
                        o.nb = nb;
                        o.rpb = rpb;
                        o.kt = P_I;
                        o.np = P_D / 2;
                        o.piece = PIECE_144;
                        o.epi = E_RES;
                        return o;
                }
            } else {
                switch (sub) {
                    case 1:
                        o.kind = K_MM;
                        o.what = W_FQKV;
                        o.nb = nb;
                        o.rpb = rpb;
                        o.kt = P_D;
                        o.np = P_FQKV / 2;
                        o.piece = PIECE_32;
                        o.epi = E_NONE;
                        return o;
                    case 2:
                        o.kind = K_QKNORM;
                        o.what = W_FQKNORM;
                        o.items = pt * (P_HQ + P_HKV);
                        return o;
                    case 3:
                        o.kind = K_FATTN;
                        o.what = W_FATTN;
                        return o;
                    case 4:
                        o.kind = K_MM;
                        o.what = W_VO;
                        o.nb = nb;
                        o.rpb = rpb;
                        o.kt = P_D;
                        o.np = P_D / 2;
                        o.piece = PIECE_32;
                        o.epi = E_RES;
                        return o;
                    case 5:
                        o.kind = K_RMS;
                        o.what = W_VRMS2;
                        o.items = pt * NCG_P;
                        return o;
                    case 6:
                        o.kind = K_MM;
                        o.what = W_VGU;
                        o.nb = nb;
                        o.rpb = rpb;
                        o.kt = P_D;
                        o.np = P_I;
                        o.piece = PIECE_32;
                        o.epi = E_SWIGLU;
                        return o;
                    default:
                        o.kind = K_MM;
                        o.what = W_VDOWN;
                        o.nb = nb;
                        o.rpb = rpb;
                        o.kt = P_I;
                        o.np = P_D / 2;
                        o.piece = PIECE_144;
                        o.epi = E_RES;
                        return o;
                }
            }
        }
        cur += n_l;
    }
    return o;
}

FORCE_INLINE Lay layout_op(const Op& o, uint32_t pt, uint32_t arena_bytes) {
    Lay L{};
    uint32_t off = 0;
    auto alloc = [&](uint32_t bytes) -> uint32_t {
        const uint32_t a = off;
        off += (bytes + 63u) & ~63u;
        return a;
    };
    if (o.kind == K_EMBED) {
        L.stage = alloc(pt * 32 * 4);   // tok_src
        L.s16 = alloc(32 * 512);        // rm_l1 (32 rows x 256 bf16 for text tokens)
        L.q = alloc(6 * 8 * nat::T16);  // vis_l1 (up to 3 cams * 2 row tiles * 8 col tiles = 96 KB!)
        L.o16 = alloc(8 * nat::T16);    // 8 packed bf16 tiles
        L.end = off;
    } else if (o.kind == K_MM) {
        const uint32_t rp = o.rpb;
        const uint32_t pb = mm_page_bytes(o);
        L.in0 = alloc(rp * o.kt * nat::T16);
        L.w_slots = (o.what == W_VDOWN) ? 3u : 4u;
        L.w = alloc(L.w_slots * pb);
        if (o.epi == E_RES) {
            L.s16 = alloc(4 * rp * nat::T16);
        }
        L.o16 = alloc(4 * rp * nat::T16);
        L.stage = 0;  // WF core does not compute!
        L.end = (off > 8 * pb) ? off : 8 * pb;
    } else if (o.kind == K_RMS) {
        L.q = alloc(8 * nat::T16);
        L.s16 = alloc(8 * nat::T16);  // gamma tiles
        if (o.what == W_VRMS1 && !is_full_layer(o.layer)) {
            L.msk = alloc(1 * nat::T16);
        }
        L.r = alloc(NCG_P * nat::T32);
        L.o32 = alloc(1 * nat::T32);
        L.scr = alloc(1 * nat::T32);
        L.o16 = alloc(8 * nat::T16);
        L.stage = alloc(1 * nat::T16);  // scratch tile for OUT_HIDDEN row-0 extract
        L.end = off;
    } else if (o.kind == K_SCONV) {
        L.q = alloc(pt * nat::T16);     // B
        L.msk = alloc(pt * nat::T16);   // C
        L.x = alloc(pt * nat::T16);     // X
        L.kv = alloc(1 * nat::T16);     // conv_w (row 0=w2, 1=w1, 2=w0)
        L.bx = alloc(pt * nat::T16);    // local bx = B * X
        L.o16 = alloc(4 * nat::T16);    // output stream + final 2 bx tiles for conv_state
        L.stage = alloc(2 * nat::T16);  // BRISC scratch tiles for conv_state (s0, s1)
        L.end = off;
    } else if (o.kind == K_QKNORM) {
        L.q = alloc(2 * P_HD * nat::T16);
        L.s16 = alloc(2 * (P_HD + 4) * nat::T16);
        L.ir = alloc(2 * nat::T32);
        L.o16 = alloc(2 * P_HD * nat::T16);
        L.end = off;
    } else if (o.kind == K_FATTN) {
        L.q = alloc(2 * P_HD * nat::T16);
        L.kv = alloc(2 * pt * P_HD * nat::T16);
        L.msk = alloc(2 * pt * nat::T16);
        L.ss = alloc(8 * nat::T16);
        L.m = alloc(2 * nat::T16);
        L.pl = alloc(2 * nat::T32);
        L.op_ = alloc(P_HD * nat::T32);
        L.o16 = alloc(2 * P_HD * nat::T16);
        L.end = off;
    }
    (void)arena_bytes;
    return L;
}

}  // namespace np
