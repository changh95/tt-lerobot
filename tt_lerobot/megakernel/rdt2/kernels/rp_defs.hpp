// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (RDT2_PREFIX) v2 Roofline Turbo Megakernel:
//   - Direct Token + Vision Embed -> permanent L1 fp32 CB_XRES
//   - Uniform rpb=2 bands across ALL 3 buckets (b416/b448: NB=7; b512: NB=8) -> ZERO b512 hangs!
//   - bf16 XN_attn & CTX_V (preserves Qwen2.5-VL outlier precision) + bfp8 XN_mlp (2x faster GU UNPACK & mcast!)
//   - W_GU piece=28 (119 KiB DRAM bursts, 5 ring slots) -> ~390 GB/s!
//   - 2-Half L1-Resident W_DOWN (Half 0: 270 tiles, Half 1: 324 tiles; piece=18 -> 16.5x fewer XRES reloads, ZERO DRAM H_V!)
//   - Row-9 background weight prefetch across barriers & attention!
#pragma once
#include <cstdint>
#include "rdt2_common.hpp"

#ifndef RDT2_NCOL
#define RDT2_NCOL 11
#endif
#ifndef RDT2_EAST_X
#define RDT2_EAST_X 6
#endif

namespace rp {

constexpr uint32_t NCOL = RDT2_NCOL;
constexpr uint32_t EAST_X = RDT2_EAST_X;
static_assert(NCOL == 11 || NCOL == 12, "RDT2_PREFIX runs on 11x10 or 12x10");
static_assert(EAST_X >= 1 && EAST_X < NCOL, "Invalid EAST_X");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 9;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ Qwen2.5-VL-7B Prefix constants (tiles)
constexpr uint32_t L_D = 112;        // 3584 / 32 (= 28 quads of ct=4)
constexpr uint32_t L_DQ = 28;
constexpr uint32_t L_HQ = 28;
constexpr uint32_t L_HKV = 4;
constexpr uint32_t L_GQA = 7;
constexpr uint32_t L_HD = 4;
constexpr uint32_t L_NQ = 112;
constexpr uint32_t L_NKV = 16;
constexpr uint32_t L_NQKV_Q = 36;    // 28 Q + 4 K + 4 V quads
constexpr uint32_t L_KV13_Q = 8;     // Layer 13: 4 K + 4 V quads
constexpr uint32_t L_I = 594;        // 18944 padded to 19008 (= 11 * 54 = 270 + 324!)
constexpr uint32_t L_GU_Q = 297;     // 594 / 2 ct=4 quads (27 exact per col on 11 cols!)
constexpr uint32_t L_DN_K0 = 270;    // Half 0: cols 0..4 (5 * 54 = 270 = 15 * 18)
constexpr uint32_t L_DN_K1 = 324;    // Half 1: cols 5..10 (6 * 54 = 324 = 18 * 18)
constexpr uint32_t L_DN_PC = 18;
constexpr uint32_t L_FULL = 13;
constexpr uint32_t L_KV = 14;
constexpr uint32_t RPB = 2;
constexpr uint32_t W_DEPTH = 8;

// ------------------------------------------------------------------ Proportional West/East column split
constexpr FORCE_INLINE uint32_t west_groups(uint32_t total) {
    return (total * EAST_X + (NCOL >> 1)) / NCOL;
}
constexpr FORCE_INLINE uint32_t split_we_n(uint32_t total, uint32_t x) {
    const uint32_t w = west_groups(total);
    if (x < EAST_X) {
        return w / EAST_X + ((x < (w % EAST_X)) ? 1u : 0u);
    }
    const uint32_t e = total - w, ne = NCOL - EAST_X, lx = x - EAST_X;
    return e / ne + ((lx < (e % ne)) ? 1u : 0u);
}
constexpr FORCE_INLINE uint32_t split_we_0(uint32_t total, uint32_t x) {
    const uint32_t w = west_groups(total);
    if (x < EAST_X) {
        const uint32_t q = w / EAST_X, r = w % EAST_X;
        return x * q + ((x < r) ? x : r);
    }
    const uint32_t e = total - w, ne = NCOL - EAST_X, lx = x - EAST_X;
    const uint32_t q = e / ne, r = e % ne;
    return w + lx * q + ((lx < r) ? lx : r);
}
constexpr FORCE_INLINE uint32_t col_slot0(uint32_t total, uint32_t nq, uint32_t x) {
    const uint32_t x0 = (x < EAST_X) ? 0u : EAST_X;
    uint32_t sl = 0;
    for (uint32_t c = x0; c < x; ++c) {
        sl += (split_we_n(total, c) * nq + 3u) >> 2;
    }
    return sl;
}

// ------------------------------------------------------------------ Matmul phase IDs
constexpr uint32_t MM_QKV   = 0;  // K=112 (pc=16, nq=7), N=36 quads (ct=4), bf16 in0
constexpr uint32_t MM_O     = 1;  // K=112 (pc=16, nq=7), N=28 quads (ct=4), bf16 in0
constexpr uint32_t MM_GU    = 2;  // K=112 (pc=28, nq=4), N=297 quads (ct=4), bfp8 in0! (119 KiB bursts!)
constexpr uint32_t MM_DOWN0 = 3;  // K=270 (pc=18, nq=15), N=28 quads (ct=4), bfp8 in0! (Half 0!)
constexpr uint32_t MM_DOWN1 = 4;  // K=324 (pc=18, nq=18), N=28 quads (ct=4), bfp8 in0! (Half 1!)
constexpr uint32_t MM_KV13  = 5;  // K=112 (pc=16, nq=7), N=8 quads (ct=4), bf16 in0

struct MmSpec {
    uint32_t ng, p0, np, kt, piece, nq, ct, w_slots, pb, slot0, arena_off, dst_off;
    bool in0_8;
};

// ------------------------------------------------------------------ Circular Buffers (0..27, strict 1P/1C!)
constexpr uint32_t CB_IN0    = 0;   // bf16 in0 (QKV, O, KV13: 2x112 = 448 KiB)
constexpr uint32_t CB_IN08   = 1;   // bfp8 in0 (GU: 2x112=238 KiB; DOWN0: 2x270=574 KiB; DOWN1: 2x324=688 KiB)
constexpr uint32_t CB_W8     = 2;   // bfp8 weight ring (NCRISC -> UNPACK)
constexpr uint32_t CB_BIAS   = 3;   // bf16 row-0 bias / gamma (BRISC -> UNPACK)
constexpr uint32_t CB_TD     = 4;   // bf16 T_l[8] & D_l[8] for K heads (BRISC -> UNPACK)
constexpr uint32_t CB_O16    = 5;   // bf16 output (PACK -> BRISC)
constexpr uint32_t CB_O8     = 6;   // bfp8 output (PACK -> BRISC)
constexpr uint32_t CB_STAT   = 7;   // fp32 local 2-tile sq_sum (PACK -> BRISC)
constexpr uint32_t CB_R      = 8;   // fp32 11-way gathered sq_sum (NCRISC -> UNPACK)
constexpr uint32_t CB_SCR    = 9;   // fp32 UnpackToDestFp32 2-tile rstd (PACK -> UNPACK)
constexpr uint32_t CB_QKV_R  = 10;  // bf16 raw 8-tile Q/K before mRoPE (PACK -> UNPACK)
constexpr uint32_t CB_K_ROT  = 11;  // bf16 post-RoPE K_rot_nb 8 tiles (PACK -> UNPACK)
constexpr uint32_t CB_Q      = 12;  // bf16 attn Q (BRISC -> UNPACK)
constexpr uint32_t CB_KS     = 13;  // bf16 attn K_score [d, t] (BRISC -> UNPACK)
constexpr uint32_t CB_V8     = 14;  // bfp8 attn V [t, d] (BRISC -> UNPACK)
constexpr uint32_t CB_SS     = 15;  // bf16 attn scores (PACK -> UNPACK)
constexpr uint32_t CB_M      = 16;  // bf16 attn row max (PACK -> UNPACK)
constexpr uint32_t CB_PL     = 17;  // fp32 UnpackToDestFp32 attn row sum l (PACK -> UNPACK)
constexpr uint32_t CB_OP     = 18;  // bf16 attn P / chunk O / merge weights (PACK -> UNPACK)
constexpr uint32_t CB_OACC   = 19;  // fp32 Default FPU alias of CB_XRES (PACK -> UNPACK)
constexpr uint32_t CB_EMB_IN = 20;  // bf16 Op-0 tilized embed (BRISC -> UNPACK)
// Static permanent CBs (21..27):
constexpr uint32_t CB_CONST  = 21;  // bf16 4 tiles: [ONES, IDENT, ZERO, CAUSAL]
constexpr uint32_t CB_SYNC   = 22;  // raw 1,024 B
constexpr uint32_t CB_XRES   = 23;  // fp32 24 tiles (96 KiB, UnpackToDestFp32)
constexpr uint32_t CB_ROPE   = 24;  // bf16 16 tiles (32 KiB)
constexpr uint32_t CB_GAM    = 25;  // raw 20,736 B
constexpr uint32_t CB_HOWN   = 26;  // bfp8 108 tiles (115 KiB, PACK -> BRISC!)
constexpr uint32_t CB_ARENA  = 27;  // raw 983,040 B (960 KiB, leaves ~163 KiB L1 headroom!)
constexpr uint32_t N_CBS     = 28;

// ------------------------------------------------------------------ L1 Arena Offsets (within 983,040 B = 960 KiB)
constexpr uint32_t ARENA_BYTES      = 983040;
constexpr uint32_t FEED_SLOT_STRIDE = 122880;   // >= 112 * 1088 = 121,856 B (8 slots = 983,040 B EXACT on Row 9!)

constexpr uint32_t L1_IN0        = 0;        // QKV/O: 458,752 B | GU: 243,712 B | DOWN0: 587,520 B | DOWN1: 705,024 B
constexpr uint32_t L1_W_STD      = 462848;   // QKV/O/KV13: 4 * 64 * 1088 = 278,528 B (462,848..741,376)
constexpr uint32_t L1_W_GU       = 245760;   // GU: 5 * 112 * 1088 = 609,280 B (245,760..855,040)!
constexpr uint32_t L1_W_DOWN0    = 589824;   // DOWN0: 4 * 72 * 1088 = 313,344 B (589,824..903,168)!
constexpr uint32_t L1_W_DOWN1    = 708608;   // DOWN1: 3 * 72 * 1088 = 235,008 B (708,608..943,616)!

// Fused RMSNorm scratch (runs AFTER mbar when W_O / W_DOWN1 finishes! Disjoint from bf16 XN at 0..458,752!):
constexpr uint32_t L1_RMS_R      = 462848;   // 2 * 12 * 4096 = 98,304 B (462,848..561,152)
constexpr uint32_t L1_RMS_STAT   = 561152;   // 2 * 4096 = 8,192 B (561,152..569,344)
constexpr uint32_t L1_RMS_SCR    = 569344;   // 2 * 4096 = 8,192 B (569,344..577,536)
constexpr uint32_t L1_RMS_O16    = 577536;   // 24 * 2048 = 49,152 B (577,536..626,688) (also Op-0 CB_EMB_IN!)
constexpr uint32_t L1_EMB_RM     = 630784;   // 64 rows * 12 * 64B = 49,152 B
constexpr uint32_t L1_TOK_L1     = 680960;   // 512 * 4 = 2,048 B

// QKV aux scratch (strictly above L1_W_STD end 741,376!):
constexpr uint32_t L1_TD         = 745472;   // 16 * 2048 = 32,768 B (745,472..778,240)
constexpr uint32_t L1_QR         = 778240;   // 8 * 2048  = 16,384 B (778,240..794,624)
constexpr uint32_t L1_KR         = 794624;   // 8 * 2048  = 16,384 B (794,624..811,008)
constexpr uint32_t L1_QO16       = 811008;   // 16 * 2048 = 32,768 B (811,008..843,776)
constexpr uint32_t L1_QO8        = 843776;   // 16 * 1088 = 17,408 B (843,776..861,184)
// Permanently zeroed 16-tile CB_BIAS strictly above ALL W rings (943,616)!
constexpr uint32_t L1_BIAS       = 946176;   // 16 * 2048 = 32,768 B (946,176..978,944, NEVER overwritten!)
constexpr uint32_t L1_BV_STAGE   = 978944;   // 4,096 B staging (978,944..983,040 -> EXACT 960 KiB!)

// Attention scratch inside CB_ARENA (0..946,176 is 100% free during W_ATTN!):
constexpr uint32_t L1_ATT_KS     = 0;        // 64 * 2048 = 131,072 B
constexpr uint32_t L1_ATT_V8     = 131072;   // 64 * 1088 = 69,632 B
constexpr uint32_t L1_ATT_Q      = 204800;   // 32 * 2048 = 65,536 B
constexpr uint32_t L1_ATT_SS     = 270336;   // 8 * 2048  = 16,384 B
constexpr uint32_t L1_ATT_P      = 286720;   // 8 * 2048  = 16,384 B
constexpr uint32_t L1_ATT_M      = 303104;   // 2 * 2048  = 4,096 B
constexpr uint32_t L1_ATT_PL     = 307200;   // 2 * 4096  = 8,192 B
constexpr uint32_t L1_ATT_OP     = 315392;   // 10 * 2048 = 20,480 B
constexpr uint32_t L1_ATT_O16    = 335872;   // 32 * 2048 = 65,536 B

// ------------------------------------------------------------------ Sync words (64 x 16 B = 1,024 B)
constexpr uint32_t STRIDE      = 16;
constexpr uint32_t S_GO        = 0;
constexpr uint32_t S_ARR       = 1;
constexpr uint32_t S_NCDONE    = 2;
constexpr uint32_t S_MARR      = 3;
constexpr uint32_t S_MGO       = 4;
constexpr uint32_t S_WF_PROD   = 5;
constexpr uint32_t S_WF_CONS   = 6;
constexpr uint32_t S_W_VAL     = 7;
constexpr uint32_t S_RTOK      = 8;
constexpr uint32_t S_KV_RDY    = 9;
constexpr uint32_t S_SRC_GO    = 10;
constexpr uint32_t S_SRC_MGO   = 11;
constexpr uint32_t S_SRC_RX    = 12;
constexpr uint32_t S_SRC_KV    = 13;
constexpr uint32_t S_HTOK      = 14;  // dedicated NoC-1 token word for 2-half load_l1_h_half!
constexpr uint32_t S_SRC_W0    = 16;  // 16..23 (8 slots)
constexpr uint32_t S_W_RDY0    = 24;  // 24..31 (8 bands)
constexpr uint32_t S_RX0       = 32;  // 32..33 (2 Dual-NoC RMSNorm stat flags: West & East!)
constexpr uint32_t S_RTOK0     = 44;  // NoC-0 left-to-right row token
constexpr uint32_t S_HTOK0     = 45;  // NoC-0 left-to-right H-half token
constexpr uint32_t S_SRC_RX0   = 46;  // NoC-0 RMSNorm stat flag src
constexpr uint32_t S_RMS_S     = 47;  // BRISC -> local NCRISC: CB_STAT ready after mbar
constexpr uint32_t S_RMS_O     = 48;  // BRISC -> local NCRISC: CB_O ready for West mcast
constexpr uint32_t S_KV_RDY0   = 49;  // NoC-0 2D KS mcast arrival
constexpr uint32_t S_SRC_KV0   = 50;  // NoC-0 2D KS flag src
constexpr uint32_t S_WORDS     = 64;
constexpr uint32_t SYNC_BYTES  = S_WORDS * STRIDE;

constexpr uint32_t BV_BQ    = 0;
constexpr uint32_t BV_BV    = 112;
constexpr uint32_t BV_LAY   = 128;
constexpr uint32_t BV_L13_V = L_FULL * BV_LAY;

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_PT        = 0;
constexpr uint32_t CT_MAX_PT    = 1;
constexpr uint32_t CT_NB        = 2;
constexpr uint32_t CT_EPS_L     = 3;
constexpr uint32_t CT_INV_LD    = 4;
constexpr uint32_t CT_OFF_O     = 5;
constexpr uint32_t CT_OFF_GU    = 6;
constexpr uint32_t CT_OFF_DOWN0 = 7;
constexpr uint32_t CT_OFF_DOWN1 = 8;
constexpr uint32_t CT_B0        = 9;   // 9..12: west DRAM bank IDs
constexpr uint32_t CT_B4        = 13;  // 13..16: east DRAM bank IDs
constexpr uint32_t CT_ACC_TILE  = 17;

// ------------------------------------------------------------------ Per-core runtime args
constexpr uint32_t R_X       = 0;
constexpr uint32_t R_Y       = 1;
constexpr uint32_t R_LIN     = 2;
constexpr uint32_t R_WFX     = 3;
constexpr uint32_t R_WFY     = 4;
constexpr uint32_t R_HUBX    = 5;
constexpr uint32_t R_HUBY    = 6;
constexpr uint32_t R_COLX    = 7;
constexpr uint32_t R_ROWX0   = 8;
constexpr uint32_t R_ROWX1   = 9;
constexpr uint32_t R_GX0     = 10;
constexpr uint32_t R_GY0     = 11;
constexpr uint32_t R_GX1     = 12;
constexpr uint32_t R_GY1     = 13;
constexpr uint32_t R_NOCY0   = 14;  // 14..23
constexpr uint32_t R_KV_X0   = 24;
constexpr uint32_t R_KV_Y0   = 25;
constexpr uint32_t R_KV_X1   = 26;
constexpr uint32_t R_KV_Y1   = 27;
constexpr uint32_t R_N       = 28;

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_TOK     = 0;
constexpr uint32_t C_EMB     = 1;
constexpr uint32_t C_IMG_OUT = 2;
constexpr uint32_t C_Q_V     = 3;
constexpr uint32_t C_KS_V    = 4;
constexpr uint32_t C_CTX_V   = 5;
constexpr uint32_t C_K_ALL   = 6;
constexpr uint32_t C_V_ALL   = 7;
constexpr uint32_t C_ROPE    = 8;
constexpr uint32_t C_KTAB    = 9;
constexpr uint32_t C_GAM     = 10;
constexpr uint32_t C_BVEC    = 11;
constexpr uint32_t C_CONST   = 12;
constexpr uint32_t C_W13     = 13;
constexpr uint32_t C_WL0     = 14;  // 14..26: 13 full-layer 8-bank bfp8 arenas [QKV | O | GU | DOWN0 | DOWN1]
constexpr uint32_t C_NOCX0   = 27;
constexpr uint32_t C_N       = 27 + NCOL;

FORCE_INLINE MmSpec mm_spec(uint32_t which, uint32_t x, uint32_t off_o, uint32_t off_gu, uint32_t off_dn0, uint32_t off_dn1) {
    MmSpec s{};
    s.ct = 4;
    s.in0_8 = false;
    switch (which) {
        case MM_QKV:
            s.ng = L_NQKV_Q; s.kt = L_D; s.piece = 16; s.w_slots = 4; s.arena_off = 0; s.dst_off = L1_W_STD;
            break;
        case MM_O:
            s.ng = L_DQ; s.kt = L_D; s.piece = 16; s.w_slots = 4; s.arena_off = off_o; s.dst_off = L1_W_STD;
            break;
        case MM_GU:
            s.ng = L_GU_Q; s.kt = L_D; s.piece = 28; s.w_slots = 5; s.arena_off = off_gu; s.dst_off = L1_W_GU; s.in0_8 = true;
            break;
        case MM_DOWN0:
            s.ng = L_DQ; s.kt = L_DN_K0; s.piece = L_DN_PC; s.w_slots = 4; s.arena_off = off_dn0; s.dst_off = L1_W_DOWN0; s.in0_8 = true;
            break;
        case MM_DOWN1:
            s.ng = L_DQ; s.kt = L_DN_K1; s.piece = L_DN_PC; s.w_slots = 3; s.arena_off = off_dn1; s.dst_off = L1_W_DOWN1; s.in0_8 = true;
            break;
        default:  // MM_KV13
            s.ng = L_KV13_Q; s.kt = L_D; s.piece = 16; s.w_slots = 4; s.arena_off = 0; s.dst_off = L1_W_STD;
            break;
    }
    s.nq = s.kt / s.piece;
    s.p0 = split_we_0(s.ng, x);
    s.np = split_we_n(s.ng, x);
    s.pb = s.ct * s.piece * rdt2::T8;
    s.slot0 = col_slot0(s.ng, s.nq, x);
    return s;
}

constexpr FORCE_INLINE uint32_t attn_r0(uint32_t pt, uint32_t qg) {
    if (qg == 0) return 0;
    if (qg == 1) return (pt == 16) ? 8u : 7u;
    return (pt == 16) ? 12u : ((pt == 14) ? 11u : 10u);
}
constexpr FORCE_INLINE uint32_t attn_r1(uint32_t pt, uint32_t qg) {
    if (qg == 2) return pt;
    return attn_r0(pt, qg + 1);
}

}  // namespace rp
