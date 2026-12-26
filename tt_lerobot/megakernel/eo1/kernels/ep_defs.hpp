// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (EO1_PREFIX) Persistent Megakernel — Shared 36L Qwen2.5-VL-3B Backbone:
//   - Direct Token + Vision + State scatter-embed (C_IMG_OUT[0..255]=vision, [256]=state_proj!) -> L1 fp32 CB_XRES
//   - 50/50 EXACT DRAM-half bank-local 8-bank bfp8 arenas (150.00 pages/bank across ALL 8 Blackhole banks!)
//     SHARED IDENTICALLY with Stage 3 (EO1_DENOISE_LOOP) -> ZERO duplication of the 3.01 GB backbone!
//   - Uniform 64-tile (69.6 KiB) bursts on ALL 4 matmuls (MM_QKV, MM_O, MM_GU, MM_DOWN)
//   - 1-pass L1-resident W_DOWN (NO 2-half split!), bf16 K_ALL & V_ALL with exact fp64 shared-mu D_l tables!
//   - RPB=1, NB=8 for bucket 256 (88 compute cores!); RPB=2, NB=6/8 for buckets 384/512!
#pragma once
#include <cstdint>
#include "eo1_common.hpp"

#ifndef EO1_NCOL
#define EO1_NCOL 11
#endif
#ifndef EO1_EAST_X
#define EO1_EAST_X 5
#endif

namespace ep {

constexpr uint32_t NCOL = EO1_NCOL;
constexpr uint32_t EAST_X = EO1_EAST_X;
static_assert(NCOL == 11 || NCOL == 12, "EO1_PREFIX runs on 11x10 or 12x10");
static_assert(EAST_X >= 1 && EAST_X < NCOL, "Invalid EAST_X");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 9;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ Qwen2.5-VL-3B LLM constants (tiles)
constexpr uint32_t L_D = 64;         // 2048 / 32 (= 32 pairs of ct=2)
constexpr uint32_t L_DP = 32;        // 32 pairs
constexpr uint32_t L_HQ = 16;        // 16 Q heads
constexpr uint32_t L_HKV = 2;        // 2 KV heads (GQA 8:1!)
constexpr uint32_t L_GQA = 8;
constexpr uint32_t L_HD = 4;         // 128 / 32
constexpr uint32_t L_NQ = 64;
constexpr uint32_t L_NKV = 8;
constexpr uint32_t L_NQKV_Q = 20;    // 16 Q + 2 K + 2 V quads of ct=4
constexpr uint32_t L_I = 352;        // 11008 padded to 11264 (= 11 * 32 = 32 * 11!)
constexpr uint32_t L_GU_Q = 176;     // 352 / 2 quads of ct=4 ([up(2q), gate(2q), up(2q+1), gate(2q+1)])
constexpr uint32_t L_DEPTH = 36;           // 36 decoder layers
constexpr uint32_t W_DEPTH = 8;

// ------------------------------------------------------------------ Exact 50/50 West/East DRAM-half column split
constexpr FORCE_INLINE uint32_t west_groups_50(uint32_t total) { return total >> 1; }
constexpr FORCE_INLINE uint32_t split_we_n(uint32_t total, uint32_t x) {
    const uint32_t w = west_groups_50(total);
    if (x < EAST_X) {
        return w / EAST_X + ((x < (w % EAST_X)) ? 1u : 0u);
    }
    const uint32_t e = total - w, ne = NCOL - EAST_X, lx = x - EAST_X;
    return e / ne + ((lx < (e % ne)) ? 1u : 0u);
}
constexpr FORCE_INLINE uint32_t split_we_0(uint32_t total, uint32_t x) {
    const uint32_t w = west_groups_50(total);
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

// ------------------------------------------------------------------ Matmul phase IDs (ALL uniform 64-tile = 69.6 KiB pages!)
constexpr uint32_t MM_QKV   = 0;  // K=64  (pc=16, nq=4),  N=20 quads (ct=4), bf16 in0
constexpr uint32_t MM_O     = 1;  // K=64  (pc=32, nq=2),  N=32 pairs (ct=2), bf16 in0
constexpr uint32_t MM_GU    = 2;  // K=64  (pc=16, nq=4),  N=176 quads (ct=4), bf16 in0
constexpr uint32_t MM_DOWN  = 3;  // K=352 (pc=32, nq=11), N=32 pairs (ct=2), bf16 in0 (RPB=1 1-pass!)
constexpr uint32_t MM_DOWN0 = 4;  // K=160 (pc=32, nq=5),  N=32 pairs (ct=2), bf16 in0 (RPB=2 half 0)
constexpr uint32_t MM_DOWN1 = 5;  // K=192 (pc=32, nq=6),  N=32 pairs (ct=2), bf16 in0 (RPB=2 half 1)

struct MmSpec {
    uint32_t ng, p0, np, kt, piece, nq, ct, w_slots, pb, slot0, arena_off, dst_off;
    uint32_t k_q0, k_qt;
    bool in0_8;
};

// ------------------------------------------------------------------ Circular Buffers (0..27, strict 1P/1C!)
constexpr uint32_t CB_IN0    = 0;   // bf16 in0 (QKV, O: <= 2*64 = 256 KiB)
constexpr uint32_t CB_IN08   = 1;   // bfp8 in0 (GU: <= 136 KiB; DOWN: <= 2*352 = 748 KiB)
constexpr uint32_t CB_W8     = 2;   // bfp8 weight ring (NCRISC -> UNPACK)
constexpr uint32_t CB_BIAS   = 3;   // bf16 row-0 bias / gamma (BRISC -> UNPACK)
constexpr uint32_t CB_TD     = 4;   // bf16 D_l[RPB*4] for K heads (BRISC -> UNPACK)
constexpr uint32_t CB_O16    = 5;   // bf16 output (PACK -> BRISC)
constexpr uint32_t CB_O8     = 6;   // bfp8 output (PACK -> BRISC)
constexpr uint32_t CB_STAT   = 7;   // fp32 local RPB-tile sq_sum (PACK -> BRISC)
constexpr uint32_t CB_R      = 8;   // fp32 11-way gathered sq_sum (NCRISC -> UNPACK)
constexpr uint32_t CB_SCR    = 9;   // fp32 UnpackToDestFp32 RPB-tile scratch
constexpr uint32_t CB_QKV_R  = 10;  // bf16 raw RPB*4 Q/K before mRoPE
constexpr uint32_t CB_K_ROT  = 11;  // bf16 post-RoPE K_rot_nb RPB*4
constexpr uint32_t CB_Q      = 12;  // bf16 attn Q (BRISC -> UNPACK)
constexpr uint32_t CB_K      = 13;  // bf16 attn K [d, t] (BRISC -> UNPACK)
constexpr uint32_t CB_V      = 14;  // bf16 attn V [t, d] (BRISC -> UNPACK)
constexpr uint32_t CB_SS     = 15;  // bf16 attn scores
constexpr uint32_t CB_M      = 16;  // bf16 attn row max
constexpr uint32_t CB_PL     = 17;  // fp32 UnpackToDestFp32 attn row sum l
constexpr uint32_t CB_OP     = 18;  // bf16 attn chunk O
constexpr uint32_t CB_OACC   = 19;  // fp32 Default FPU alias of CB_XRES
constexpr uint32_t CB_EMB_IN = 20;  // bf16 Op-0 tilized embed (BRISC -> UNPACK)
// Static permanent CBs (21..27):
constexpr uint32_t CB_CONST  = 21;  // bf16 4 tiles: [ONES, IDENT, ZERO, CAUSAL]
constexpr uint32_t CB_SYNC   = 22;  // raw 1,024 B
constexpr uint32_t CB_XRES   = 23;  // fp32 16 tiles (64 KiB, UnpackToDestFp32: max 4 pairs x 2 rows x 2 cols!)
constexpr uint32_t CB_ROPE   = 24;  // bf16 16 tiles (32 KiB: <= 2 rows x 8 tiles!)
constexpr uint32_t CB_GAM    = 25;  // raw 36,864 B (72 norms x 8 cols x 64 B!)
constexpr uint32_t CB_HOWN   = 26;  // bfp8 72 tiles (78,336 B: <= 2 rows x 36 cols!)
constexpr uint32_t CB_ARENA  = 27;  // raw 1,015,808 B (992 KiB, leaves ~153 KiB L1 headroom!)
constexpr uint32_t N_CBS     = 28;

// ------------------------------------------------------------------ L1 Arena Offsets (within 1,015,808 B)
constexpr uint32_t ARENA_BYTES      = 1015808;
constexpr uint32_t FEED_SLOT_STRIDE = 73728;    // >= 64 * 1088 = 69,632 B (8 slots = 589,824 B <= 1,015,808 B)

constexpr uint32_t L1_IN0        = 0;        // QKV/O/GU: <= 262,144 | DOWN(RPB=1): 720,896 | DOWN1(RPB=2): 786,432
constexpr uint32_t L1_W_STD      = 266240;   // QKV/O: 4 * 69,632 = 278,528 B (266,240..544,768)
constexpr uint32_t L1_W_GU       = 266240;   // GU:    6 * 69,632 = 417,792 B (266,240..684,032, bf16 in0!)
constexpr uint32_t L1_W_DOWN     = 770048;   // DOWN(RPB=1): 3 * 69,632 = 208,896 B (770,048..978,944)
constexpr uint32_t L1_W_DOWN_H   = 786432;   // DOWN0/1(RPB=2): 2 * 69,632 = 139,264 B (786,432..925,696 < L1_BIAS!)

// Fused RMSNorm scratch (548,864..630,784 is strictly disjoint from BOTH L1_W_STD <= 544,768 AND L1_W_DOWN >= 770,048!)
constexpr uint32_t L1_RMS_R      = 266240;   // 2 * 12 * 4096 = 98,304 B (266,240..364,544, strictly above bf16 XN!)
constexpr uint32_t L1_RMS_STAT   = 548864;   // 2 * 4096 = 8,192 B (548,864..557,056)
constexpr uint32_t L1_RMS_SCR    = 557056;   // 2 * 4096 = 8,192 B (557,056..565,248)
constexpr uint32_t L1_RMS_O16    = 565248;   // 16 * 2048 = 32,768 B (565,248..598,016) (also Op-0 CB_EMB_IN!)
constexpr uint32_t L1_EMB_RM     = 598016;   // 64 rows * 8 * 64 B = 32,768 B (598,016..630,784)
constexpr uint32_t L1_TOK_L1     = 630784;   // 512 * 4 = 2,048 B (630,784..632,832)

// QKV aux scratch (strictly above L1_W_STD end 544,768!)
constexpr uint32_t L1_TD         = 548864;   // 8 * 2048 = 16,384 B (548,864..565,248)
constexpr uint32_t L1_QR         = 565248;   // 8 * 2048 = 16,384 B (565,248..581,632)
constexpr uint32_t L1_KR         = 581632;   // 8 * 2048 = 16,384 B (581,632..598,016)
constexpr uint32_t L1_QO16       = 598016;   // 16 * 2048 = 32,768 B (598,016..630,784)

// Permanently zeroed 16-tile CB_BIAS strictly above ALL W rings (max end = 978,944)!
constexpr uint32_t L1_BIAS       = 978944;   // 16 * 2048 = 32,768 B (978,944..1,011,712)
constexpr uint32_t L1_BV_STAGE   = 1011712;  // 4,096 B (1,011,712..1,015,808 -> EXACT 992 KiB!)

// Attention scratch inside CB_ARENA (0..978,944 is 100% free during W_ATTN!)
constexpr uint32_t L1_ATT_K      = 0;        // 64 * 2048 = 131,072 B
constexpr uint32_t L1_ATT_V      = 131072;   // 64 * 2048 = 131,072 B (131,072..262,144)
constexpr uint32_t L1_ATT_Q      = 262144;   // 16 * 2048 = 32,768 B  (262,144..294,912)
constexpr uint32_t L1_ATT_SS     = 294912;   // 8 * 2048  = 16,384 B  (294,912..311,296)
constexpr uint32_t L1_ATT_P      = 311296;   // 8 * 2048  = 16,384 B  (311,296..327,680)
constexpr uint32_t L1_ATT_M      = 327680;   // 2 * 2048  = 4,096 B   (327,680..331,776)
constexpr uint32_t L1_ATT_PL     = 331776;   // 2 * 4096  = 8,192 B   (331,776..339,968)
constexpr uint32_t L1_ATT_OP     = 339968;   // 10 * 2048 = 20,480 B  (339,968..360,448)
constexpr uint32_t L1_ATT_O16    = 360448;   // 16 * 2048 = 32,768 B  (360,448..393,216)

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
constexpr uint32_t S_SRC_W0    = 16;  // 16..23 (8 slots)
constexpr uint32_t S_W_RDY0    = 24;  // 24..31 (8 bands)
constexpr uint32_t S_RX0       = 32;  // 32..33 (West & East 2-flag RMSNorm!)
constexpr uint32_t S_RTOK0     = 44;
constexpr uint32_t S_SRC_RX0   = 46;
constexpr uint32_t S_RMS_S     = 47;
constexpr uint32_t S_RMS_O     = 48;
constexpr uint32_t S_KV_RDY0   = 49;
constexpr uint32_t S_SRC_KV0   = 50;
constexpr uint32_t S_WORDS     = 64;
constexpr uint32_t SYNC_BYTES  = S_WORDS * STRIDE;

// Compact bias table C_BVEC: per layer l in 0..35: [b_q(64) | b_v(8)] = 72 vectors of 64 B!
constexpr uint32_t BV_BQ  = 0;
constexpr uint32_t BV_BV  = 64;
constexpr uint32_t BV_LAY = 72;

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_PT       = 0;
constexpr uint32_t CT_MAX_PT   = 1;
constexpr uint32_t CT_NB       = 2;
constexpr uint32_t CT_RPB      = 3;
constexpr uint32_t CT_EPS_L    = 4;
constexpr uint32_t CT_INV_LD   = 5;
constexpr uint32_t CT_OFF_O    = 6;
constexpr uint32_t CT_OFF_GU   = 7;
constexpr uint32_t CT_OFF_DOWN = 8;
constexpr uint32_t CT_B0       = 9;   // 9..12: west DRAM bank IDs
constexpr uint32_t CT_B4       = 13;  // 13..16: east DRAM bank IDs
constexpr uint32_t CT_ACC_TILE = 17;  // TensorAccessorArgs for TILE (+ RM right after)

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
constexpr uint32_t C_TOK       = 0;
constexpr uint32_t C_EMB       = 1;
constexpr uint32_t C_IMG_OUT   = 2;
constexpr uint32_t C_STATE_EMB = 3;
constexpr uint32_t C_Q_V       = 4;
constexpr uint32_t C_CTX_V     = 5;
constexpr uint32_t C_K_ALL     = 6;
constexpr uint32_t C_V_ALL     = 7;
constexpr uint32_t C_ROPE      = 8;
constexpr uint32_t C_KTAB      = 9;
constexpr uint32_t C_GAM       = 10;
constexpr uint32_t C_BVEC      = 11;
constexpr uint32_t C_CONST     = 12;
constexpr uint32_t C_WL0       = 13;  // 13..48: 36 shared 8-bank bfp8 layer arenas [QKV | O | GU | DOWN]
constexpr uint32_t C_NOCX0     = 49;  // 49..49+NCOL-1
constexpr uint32_t C_N         = 49 + NCOL;

FORCE_INLINE MmSpec mm_spec(uint32_t which, uint32_t x, uint32_t off_o, uint32_t off_gu, uint32_t off_dn) {
    MmSpec s{};
    s.in0_8 = false;
    s.k_q0 = 0;
    s.k_qt = 0;
    switch (which) {
        case MM_QKV:
            s.ng = L_NQKV_Q; s.kt = L_D; s.piece = 16; s.ct = 4; s.w_slots = 4; s.arena_off = 0; s.dst_off = L1_W_STD;
            break;
        case MM_O:
            s.ng = L_DP; s.kt = L_D; s.piece = 32; s.ct = 2; s.w_slots = 4; s.arena_off = off_o; s.dst_off = L1_W_STD;
            break;
        case MM_GU:
            s.ng = L_GU_Q; s.kt = L_D; s.piece = 16; s.ct = 4; s.w_slots = 6; s.arena_off = off_gu; s.dst_off = L1_W_GU;
            break;
        case MM_DOWN:
            s.ng = L_DP; s.kt = L_I; s.piece = 32; s.ct = 2; s.w_slots = 3; s.arena_off = off_dn; s.dst_off = L1_W_DOWN;
            break;
        case MM_DOWN0:
            s.ng = L_DP; s.kt = 160; s.piece = 32; s.ct = 2; s.w_slots = 2; s.arena_off = off_dn; s.dst_off = L1_W_DOWN_H;
            s.k_q0 = 0; s.k_qt = 11;
            break;
        default:  // MM_DOWN1
            s.ng = L_DP; s.kt = 192; s.piece = 32; s.ct = 2; s.w_slots = 2; s.arena_off = off_dn; s.dst_off = L1_W_DOWN_H;
            s.k_q0 = 5; s.k_qt = 11;
            break;
    }
    s.nq = s.kt / s.piece;
    if (s.k_qt == 0) s.k_qt = s.nq;
    s.p0 = split_we_0(s.ng, x);
    s.np = split_we_n(s.ng, x);
    s.pb = s.ct * s.piece * eo1::T8;  // ALWAYS 64 * 1088 = 69,632 B!
    s.slot0 = col_slot0(s.ng, s.k_qt, x);
    return s;
}

}  // namespace ep
