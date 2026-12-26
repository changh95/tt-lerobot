// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (W05_PREFIX) Roofline Turbo Megakernel for Wall-OSS-0.5:
//   - On-device multimodal Token + Vision scatter-embed -> permanent L1 fp32 CB_XRES (72 KiB)
//   - 35 full layers (0..34) + Layer-35 K/V of Qwen2.5-VL-3B VLM pathway (token_type=0, H=2048,
//     I=11008->11264, H_Q=16, H_KV=2, GQA=8:1, HD=128, mRoPE, exact fp64 k_bias T/D tables)
//   - Uniform RPB=3, NB=8 bands across BOTH buckets (b704: PT=22; b768: PT=24 exact!)
//   - Uniform 64-tile (68 KiB) 8-bank bfp8 weight pages on ALL matmuls (ct=2, rp=3 -> 6 DST tiles),
//     2-Half L1-resident W_DOWN (ZERO DRAM H_V!), and 80-core Dual-NoC 2D-mcast Causal Attention!
#pragma once
#include <cstdint>
#include "w05_common.hpp"

#ifndef W05_NCOL
#define W05_NCOL 11
#endif
#ifndef W05_EAST_X
#define W05_EAST_X 6
#endif

namespace wp {

constexpr uint32_t NCOL = W05_NCOL;
constexpr uint32_t EAST_X = W05_EAST_X;
static_assert(NCOL == 11 || NCOL == 12, "W05_PREFIX runs on 11x10 or 12x10");
static_assert(EAST_X >= 1 && EAST_X < NCOL, "Invalid EAST_X");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 9;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ Qwen2.5-VL-3B Prefix constants (tiles)
constexpr uint32_t L_D = 64;         // 2048 / 32 (= 32 pairs of ct=2)
constexpr uint32_t L_DP = 32;
constexpr uint32_t L_HQ = 16;
constexpr uint32_t L_HKV = 2;
constexpr uint32_t L_GQA = 8;
constexpr uint32_t L_HD = 4;
constexpr uint32_t L_NQ = 64;
constexpr uint32_t L_NKV = 8;
constexpr uint32_t L_NQKV_H = 20;    // 16 Q + 2 K + 2 V heads (sub=2 pairs of ct=2 per head)
constexpr uint32_t L_KV35_H = 4;     // Layer 35: 2 K + 2 V heads
constexpr uint32_t L_I = 352;        // 11008 padded to 11264 (= 11 * 32 exact!)
constexpr uint32_t L_FULL = 35;      // layers 0..34 full
constexpr uint32_t L_KV = 36;        // layers 0..35 K/V
constexpr uint32_t RPB = 3;
constexpr uint32_t NB = 8;           // 8 * 3 = 24 row tiles (covers PT=22 & PT=24!)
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

constexpr uint32_t L_DN_K0 = split_we_0(L_I, 5);  // 160 on 11x10 (cols 0..4, 5 * 32)
constexpr uint32_t L_DN_K1 = L_I - L_DN_K0;       // 192 on 11x10 (cols 5..10, 6 * 32)

// ------------------------------------------------------------------ Matmul phase IDs (ALL pages = 64 tiles = 69,632 B!)
constexpr uint32_t MM_QKV   = 0;  // K=64 (pc=32, nq=2), ng=20 heads, sub=2, ct=2, bf16 in0
constexpr uint32_t MM_O     = 1;  // K=64 (pc=32, nq=2), ng=32 pairs, sub=1, ct=2, bf16 in0
constexpr uint32_t MM_GU    = 2;  // K=64 (pc=32, nq=2), ng=352 pairs [up,gate], sub=1, ct=2, bf16 in0!
constexpr uint32_t MM_DOWN0 = 3;  // K=160 (pc=32, nq=5), ng=32 pairs, sub=1, ct=2, bfp8 in0 (Half 0)
constexpr uint32_t MM_DOWN1 = 4;  // K=192 (pc=32, nq=6), ng=32 pairs, sub=1, ct=2, bfp8 in0 (Half 1)
constexpr uint32_t MM_KV35  = 5;  // K=64 (pc=32, nq=2), ng=4 heads, sub=2, ct=2, bf16 in0

struct MmSpec {
    uint32_t ng, p0, np, sub, kt, piece, nq, ct, w_slots, pb, slot0, arena_off, dst_off;
    bool in0_8;
};

// ------------------------------------------------------------------ Circular Buffers (0..27, strict 1P/1C!)
constexpr uint32_t CB_IN0    = 0;   // bf16 in0 (QKV, O, KV35: 3x64 = 384 KiB)
constexpr uint32_t CB_IN08   = 1;   // bfp8 in0 (GU: 204 KiB; DOWN0: 510 KiB; DOWN1: 612 KiB)
constexpr uint32_t CB_W8     = 2;   // bfp8 weight ring (NCRISC -> UNPACK)
constexpr uint32_t CB_BIAS   = 3;   // bf16 row-0 bias / gamma (BRISC -> UNPACK)
constexpr uint32_t CB_TD     = 4;   // bf16 T_l[12] & D_l[12] for K heads (BRISC -> UNPACK)
constexpr uint32_t CB_O16    = 5;   // bf16 output (PACK -> BRISC)
constexpr uint32_t CB_O8     = 6;   // bfp8 output (PACK -> BRISC)
constexpr uint32_t CB_STAT   = 7;   // fp32 local 3-tile sq_sum (PACK -> BRISC)
constexpr uint32_t CB_R      = 8;   // fp32 11-way gathered sq_sum (NCRISC -> UNPACK)
constexpr uint32_t CB_SCR    = 9;   // fp32 temp scratch
constexpr uint32_t CB_QKV_R  = 10;  // bf16 raw 12-tile Q/K before mRoPE / attn P (PACK -> UNPACK)
constexpr uint32_t CB_K_ROT  = 11;  // bf16 post-RoPE K_rot_nb 12 tiles (PACK -> UNPACK)
constexpr uint32_t CB_Q      = 12;  // bf16 attn Q (BRISC -> UNPACK)
constexpr uint32_t CB_KS     = 13;  // bf16 attn K_score [d, t] (BRISC -> UNPACK)
constexpr uint32_t CB_V8     = 14;  // bfp8 attn V [t, d] (BRISC -> UNPACK)
constexpr uint32_t CB_SS     = 15;  // bf16 attn scores / merge weights (PACK -> UNPACK)
constexpr uint32_t CB_M      = 16;  // bf16 attn row max / RMS rstd (PACK -> UNPACK)
constexpr uint32_t CB_PL     = 17;  // fp32 UnpackToDestFp32 attn row sum l (PACK -> UNPACK)
constexpr uint32_t CB_OP     = 18;  // bf16 attn chunk O (PACK -> UNPACK)
constexpr uint32_t CB_OACC   = 19;  // fp32 Default FPU alias of CB_XRES (PACK -> UNPACK)
constexpr uint32_t CB_EMB_IN = 20;  // bf16 Op-0 tilized embed (BRISC -> UNPACK)
// Static permanent CBs (21..27):
constexpr uint32_t CB_CONST  = 21;  // bf16 4 tiles: [ONES, IDENT, ZERO, CAUSAL]
constexpr uint32_t CB_SYNC   = 22;  // raw 1,024 B
constexpr uint32_t CB_XRES   = 23;  // fp32 18 tiles (72 KiB, UnpackToDestFp32): permanent L1 residual!
constexpr uint32_t CB_ROPE   = 24;  // bf16 24 tiles (48 KiB): 3 rows x [cos(0..3), sin_signed(4..7)]
constexpr uint32_t CB_GAM    = 25;  // raw 27,264 B: 71 norms x 6 cols x 64 B
constexpr uint32_t CB_HOWN   = 26;  // bfp8 96 tiles (102 KiB, PACK -> BRISC!)
constexpr uint32_t CB_ARENA  = 27;  // raw 983,040 B (960 KiB)
constexpr uint32_t N_CBS     = 28;

// ------------------------------------------------------------------ L1 Arena Offsets (within 983,040 B = 960 KiB)
constexpr uint32_t ARENA_BYTES      = 983040;
constexpr uint32_t FEED_SLOT_STRIDE = 71680;    // >= 64 * 1088 = 69,632 B (8 slots = 573,440 B <= 983,040 B on Row 9!)

constexpr uint32_t L1_IN0        = 0;        // QKV/O/GU/KV35: 393,216 | DOWN0: 522,240 | DOWN1: 626,688
constexpr uint32_t L1_W_STD      = 397312;   // QKV/KV35: 4*64*1088=278,528 (..675,840); O/GU: 7*64*1088=487,424 (..884,736)
constexpr uint32_t L1_W_GU       = 397312;   // 7 * 64 * 1088 = 487,424 B (397,312..884,736 < L1_RMS_STAT!)
constexpr uint32_t L1_W_DOWN0    = 524288;   // 5 * 64 * 1088 = 348,160 B (524,288..872,448 < L1_RMS_STAT!)
constexpr uint32_t L1_W_DOWN1    = 630784;   // 4 * 64 * 1088 = 278,528 B (630,784..909,312 < L1_RMS_STAT!)

// Fused RMSNorm scratch (L1_RMS_STAT strictly above ALL W rings 909,312!)
constexpr uint32_t L1_RMS_R      = 397312;   // 3 * 12 * 4096 = 147,456 B (397,312..544,768)
constexpr uint32_t L1_RMS_O16    = 544768;   // 18 * 2048     = 36,864 B  (544,768..581,632) (also CB_EMB_IN!)
constexpr uint32_t L1_EMB_RM     = 581632;   // 96 rows * 6 * 64 B = 36,864 B (581,632..618,496)
constexpr uint32_t L1_TOK_L1     = 618496;   // 768 * 4 = 3,072 B (618,496..621,568)
constexpr uint32_t L1_RMS_STAT   = 913408;   // 3 * 4096 = 12,288 B (913,408..925,696)
constexpr uint32_t L1_RMS_SCR    = 925696;   // 3 * 2048 = 6,144 B  (925,696..931,840)

// QKV aux scratch (strictly above W_STD end 675,840!)
constexpr uint32_t L1_TD         = 679936;   // 24 * 2048 = 49,152 B (679,936..729,088)
constexpr uint32_t L1_QR         = 729088;   // 12 * 2048 = 24,576 B (729,088..753,664)
constexpr uint32_t L1_KR         = 753664;   // 12 * 2048 = 24,576 B (753,664..778,240)
constexpr uint32_t L1_QO16       = 778240;   // 24 * 2048 = 49,152 B (778,240..827,392)
constexpr uint32_t L1_QO8        = 827392;   // 24 * 1088 = 26,112 B (827,392..853,504)

// Permanently zeroed 16-tile CB_BIAS & 4 KiB staging strictly above ALL scratch!
constexpr uint32_t L1_BIAS       = 946176;   // 16 * 2048 = 32,768 B (946,176..978,944, NEVER overwritten!)
constexpr uint32_t L1_BV_STAGE   = 978944;   // 4,096 B   (978,944..983,040 -> EXACT 960 KiB!)

// Attention scratch inside CB_ARENA (0..946,176 is 100% free during W_ATTN!)
constexpr uint32_t L1_ATT_KS     = 0;        // 24 * 4 * 2048 = 196,608 B
constexpr uint32_t L1_ATT_V8     = 196608;   // 24 * 4 * 1088 = 104,448 B
constexpr uint32_t L1_ATT_Q      = 303104;   // 10 * 4 * 2048 = 81,920 B
constexpr uint32_t L1_ATT_SS     = 385024;   // 8 * 2048      = 16,384 B
constexpr uint32_t L1_ATT_P      = 401408;   // 8 * 2048      = 16,384 B
constexpr uint32_t L1_ATT_M      = 417792;   // 3 * 2048      = 6,144 B
constexpr uint32_t L1_ATT_PL     = 425984;   // 3 * 4096      = 12,288 B
constexpr uint32_t L1_ATT_OP     = 438272;   // 12 * 2048     = 24,576 B
constexpr uint32_t L1_ATT_O16    = 462848;   // 10 * 4 * 2048 = 81,920 B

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
constexpr uint32_t S_HTOK      = 14;
constexpr uint32_t S_SRC_W0    = 16;  // 16..23 (8 slots)
constexpr uint32_t S_W_RDY0    = 24;  // 24..31 (8 bands)
constexpr uint32_t S_RX0       = 32;  // 32..33 (West & East RMSNorm flags)
constexpr uint32_t S_RTOK0     = 44;
constexpr uint32_t S_HTOK0     = 45;
constexpr uint32_t S_SRC_RX0   = 46;
constexpr uint32_t S_RMS_S     = 47;
constexpr uint32_t S_RMS_O     = 48;
constexpr uint32_t S_KV_RDY0   = 49;
constexpr uint32_t S_SRC_KV0   = 50;
constexpr uint32_t S_WORDS     = 64;
constexpr uint32_t SYNC_BYTES  = S_WORDS * STRIDE;

constexpr uint32_t BV_BQ    = 0;
constexpr uint32_t BV_BV    = 64;
constexpr uint32_t BV_LAY   = 72;  // 64 Q + 8 V bias vectors per full layer
constexpr uint32_t BV_L35_V = L_FULL * BV_LAY;

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_PT        = 0;
constexpr uint32_t CT_MAX_PT    = 1;
constexpr uint32_t CT_EPS_L     = 2;
constexpr uint32_t CT_INV_LD    = 3;
constexpr uint32_t CT_OFF_O     = 4;
constexpr uint32_t CT_OFF_GU    = 5;
constexpr uint32_t CT_OFF_DOWN0 = 6;
constexpr uint32_t CT_OFF_DOWN1 = 7;
constexpr uint32_t CT_B0        = 8;   // 8..11: west DRAM bank IDs
constexpr uint32_t CT_B4        = 12;  // 12..15: east DRAM bank IDs
constexpr uint32_t CT_ACC_TILE  = 16;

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
constexpr uint32_t C_W35     = 13;
constexpr uint32_t C_WL0     = 14;  // 14..48: 35 full-layer 8-bank bfp8 arenas!
constexpr uint32_t C_NOCX0   = 14 + L_FULL;  // 49..49+NCOL-1
constexpr uint32_t C_N       = C_NOCX0 + NCOL;

FORCE_INLINE MmSpec mm_spec(uint32_t which, uint32_t x, uint32_t off_o, uint32_t off_gu, uint32_t off_dn0, uint32_t off_dn1) {
    MmSpec s{};
    s.ct = 2;
    s.sub = 1;
    s.piece = 32;
    s.in0_8 = false;
    switch (which) {
        case MM_QKV:
            s.ng = L_NQKV_H; s.sub = 2; s.kt = L_D; s.w_slots = 4; s.arena_off = 0; s.dst_off = L1_W_STD;
            break;
        case MM_O:
            s.ng = L_DP; s.kt = L_D; s.w_slots = 7; s.arena_off = off_o; s.dst_off = L1_W_STD;
            break;
        case MM_GU:
            s.ng = L_I; s.kt = L_D; s.w_slots = 7; s.arena_off = off_gu; s.dst_off = L1_W_GU; s.in0_8 = false;
            break;
        case MM_DOWN0:
            s.ng = L_DP; s.kt = L_DN_K0; s.w_slots = 5; s.arena_off = off_dn0; s.dst_off = L1_W_DOWN0; s.in0_8 = true;
            break;
        case MM_DOWN1:
            s.ng = L_DP; s.kt = L_DN_K1; s.w_slots = 4; s.arena_off = off_dn1; s.dst_off = L1_W_DOWN1; s.in0_8 = true;
            break;
        default:  // MM_KV35
            s.ng = L_KV35_H; s.sub = 2; s.kt = L_D; s.w_slots = 4; s.arena_off = 0; s.dst_off = L1_W_STD;
            break;
    }
    s.nq = s.kt / s.piece;
    s.p0 = split_we_0(s.ng, x);
    s.np = split_we_n(s.ng, x);
    s.pb = s.ct * s.piece * w05::T8;  // ALWAYS 64 * 1088 = 69,632 B!
    s.slot0 = col_slot0(s.ng, s.sub * s.nq, x);
    return s;
}

// Balanced 5-group triangular causal split for PT=22 (704) & PT=24 (768), max nr <= 10!
constexpr FORCE_INLINE uint32_t attn_r0(uint32_t pt, uint32_t qg) {
    if (qg == 0) return 0;
    if (qg == 1) return 10;
    if (qg == 2) return (pt == 24) ? 15u : 14u;
    if (qg == 3) return (pt == 24) ? 18u : 17u;
    return (pt == 24) ? 21u : 20u;
}
constexpr FORCE_INLINE uint32_t attn_r1(uint32_t pt, uint32_t qg) {
    if (qg == 4) return pt;
    return attn_r0(pt, qg + 1);
}

}  // namespace wp
