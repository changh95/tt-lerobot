// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (FASTWAM_VIDEO_PREFILL) persistent megakernel on 11x10 = 110 Blackhole cores — Optimized:
//   - Dual-Group M=4 Matmuls: 88 compute cores (y=0..7) + 22 depth-4 trid weight feeders (y=8, y=9)
//     + BRISC NoC-1 parallel input feeding (0 NoC-0 contention with weight feeders!)
//   - Boot-preloaded L1 VidOp table (CB_OPTAB, 54 KB -> ZERO per-op optab DRAM reads!)
//   - Non-blocking trid=5 side reads + 4x-buffered CB_O16/CB_O32 + HiFi2 matmuls!
//   - OP_NORM: 1-hop 256B transposed stat gather + 1-sync fused leader + disjoint linked mcast + 4-tile batched TRISC!
//   - OP_ATTN: 4x vertical KV multicast across Q-rows (disjoint linked mcast!) + hoisted SDPA + ct_dim=4 P@V!
#pragma once
#include <cstdint>
#include "../../fw_common.hpp"

#ifndef FW_NCOL
#define FW_NCOL 11
#endif

namespace fp {

constexpr uint32_t NCOL = FW_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "FASTWAM_VIDEO_PREFILL runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 8;        // weight feeders on M!=4 (single-group, noc_y=10 -> NoC-1 -Y -> 6..2!)
constexpr uint32_t WF0_Y = 4;       // Dual-group M=4 Group 0 feeders (y=4, noc_y=6  -> NoC-1 -Y -> 5..2!) — ZERO WRAP, 4 HOPS!
constexpr uint32_t WF1_Y = 9;       // Dual-group M=4 Group 1 feeders (y=9, noc_y=11 -> NoC-1 -Y -> 10..7!) — ZERO OVERLAP!
constexpr uint32_t IF_Y = 9;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

constexpr uint32_t PIECE = 16;
constexpr uint32_t F_SLOTS = 8;     // 8 staging slots in feeder L1 ring (BRISC NoC-1 -> NCRISC NoC-0!)
constexpr uint32_t F_DEPTH = 6;     // depth-6 trid DRAM reader on feeder BRISC (NoC-1)
constexpr uint32_t IN0_SLOTS = 3;   // 3 streaming input slots for Case B (FFN.2 K_t=448)

FORCE_INLINE uint32_t mm_w_slots(bool largek, bool wbf16, bool single) {
    if (largek) return single ? 12 : 6; // MMB_W = 208,896 B: 6*32*1088 = 12*16*1088 = 208,896 B exact!
    if (wbf16) return 4;                // MMA_W = 262,144 B: 4*32*2048 = 262,144 B exact!
    return single ? 12 : 6;             // MMA_W = 262,144 B: 12*16*1088 = 6*32*1088 = 208,896 B!
}

// ------------------------------------------------------------------ Op kinds
constexpr uint32_t OP_DONE = 0;
constexpr uint32_t OP_COPY_CTX = 1;
constexpr uint32_t OP_MM = 2;
constexpr uint32_t OP_NORM = 3;
constexpr uint32_t OP_ATTN = 4;
constexpr uint32_t OP_INIT_X = 5;

// OP_MM flags (bitmask)
constexpr uint32_t MF_LARGEK = 1;
constexpr uint32_t MF_WBF16 = 2;
constexpr uint32_t MF_GELU = 4;
constexpr uint32_t MF_RES_ADD = 8;
constexpr uint32_t MF_RES_GATE = 16;
constexpr uint32_t MF_HAS_BIAS = 32;
constexpr uint32_t MF_ROW0_ONLY = 64;
constexpr uint32_t MF_SINGLE = 128;  // 1-tile column items (ct_dim=1) instead of 2-tile pairs (kills 48/22 imbalance!)

// OP_NORM flags (bitmask)
constexpr uint32_t NF_RMS = 1;
constexpr uint32_t NF_ROPE = 2;
constexpr uint32_t NF_IN_FP32 = 4;
constexpr uint32_t NF_AFFINE = 8;

// Buffer IDs
constexpr uint32_t B_VTOK = 0;
constexpr uint32_t B_TEXT = 1;
constexpr uint32_t B_STATE = 2;
constexpr uint32_t B_CTX = 3;
constexpr uint32_t B_VCTX = 4;
constexpr uint32_t B_ACTX = 5;
constexpr uint32_t B_XV = 6;
constexpr uint32_t B_XNV = 7;
constexpr uint32_t B_QV = 8;
constexpr uint32_t B_KTMP = 9;
constexpr uint32_t B_CTXV = 10;
constexpr uint32_t B_HV = 11;
constexpr uint32_t B_VCK = 12;
constexpr uint32_t B_VCV = 13;
constexpr uint32_t B_KV_ALL = 14;
constexpr uint32_t B_VV_ALL = 15;
constexpr uint32_t B_KAC_ALL = 16;
constexpr uint32_t B_VAC_ALL = 17;
constexpr uint32_t B_TBUF = 18;

struct VidOp {
    uint32_t kind;
    uint32_t flags;
    uint32_t m_t;
    uint32_t k_t;
    uint32_t n_t;
    uint32_t src_buf;
    uint32_t dst0_buf;
    uint32_t dst1_buf;
    uint32_t dst2_buf;
    uint32_t dst0_r0;
    uint32_t dst1_r0;
    uint32_t dst2_r0;
    uint32_t split_nt;
    uint32_t w_arena_id;
    uint32_t w_off;
    uint32_t vec0_off;
    uint32_t vec1_off;
    uint32_t src_r0;
    uint32_t aux0;
    uint32_t aux1;
    uint32_t aux2;
    uint32_t aux3;
    uint32_t aux4;
    uint32_t aux5;
    uint32_t pad[8];  // pad to 128 B (64B Blackhole DRAM-to-L1 NoC read alignment!)
};
static_assert(sizeof(VidOp) == 128, "VidOp must be 128 bytes (64B aligned!)");
constexpr uint32_t MAX_OPS = 560;

// ------------------------------------------------------------------ Circular Buffers (0..25)
// Dynamic CBs re-pointed into CB_ARENA (680 KB):
constexpr uint32_t CB_IN0   = 0;   // bf16 matmul input
constexpr uint32_t CB_W8    = 1;   // bfp8 weights
constexpr uint32_t CB_W16   = 2;   // bf16 weights
constexpr uint32_t CB_S16   = 3;   // bf16 side (bias / gate / norm w & b / cos & sin)
constexpr uint32_t CB_S32   = 4;   // fp32 side (UnpackToDestFp32: residual x_v)
constexpr uint32_t CB_PART  = 5;   // fp32 partials (UnpackToDestFp32: Case B FFN.2)
constexpr uint32_t CB_O16   = 6;   // bf16 output (4x-buffered!)
constexpr uint32_t CB_O32   = 7;   // fp32 output (4x-buffered!)
constexpr uint32_t CB_X32   = 8;   // fp32 norm input (UnpackToDestFp32)
constexpr uint32_t CB_X16   = 9;   // bf16 norm input
constexpr uint32_t CB_STAT  = 10;  // fp32 norm leader compact transposed stats (1 or 2 tiles!)
constexpr uint32_t CB_MR    = 11;  // fp32 norm [mu, rstd] / [rstd] (UnpackToDestFp32)
constexpr uint32_t CB_Q     = 12;  // bf16 attn Q (4 tiles)
constexpr uint32_t CB_K     = 13;  // bf16 attn K (<= 20 tiles)
constexpr uint32_t CB_V     = 14;  // bf16 attn V (<= 20 tiles)
constexpr uint32_t CB_SC    = 15;  // bf16 attn scores / P (<= 5 tiles)
constexpr uint32_t CB_M     = 16;  // bf16 attn row max (1 tile)
constexpr uint32_t CB_MF    = 17;  // fp32 attn row max / inv_l (UnpackToDestFp32)
constexpr uint32_t CB_PF    = 18;  // fp32 attn P_unnorm & norm local FPU stats (Default!)
constexpr uint32_t CB_MSK   = 19;  // bf16 attn mask (1 tile)
// Static CBs:
constexpr uint32_t CB_CONST = 20;  // bf16 [4] resident constants
constexpr uint32_t CB_OPD   = 21;  // raw [128 B] x 4 slots NCRISC -> TRISC
constexpr uint32_t CB_SYNC  = 22;  // raw [2048 B] sync words + core_xy table (256 B)
constexpr uint32_t CB_OPTAB = 23;  // raw [53,760 B] boot-preloaded VidOp[560] table in L1!
constexpr uint32_t CB_ARENA = 24;  // raw [680 KB] contiguous L1 working arena!
constexpr uint32_t N_CBS    = 25;

constexpr uint32_t ARENA_BYTES = 696320;  // 680 KB = 640*1088 = 340*2048 = 170*4096!
constexpr uint32_t OPTAB_BYTES = MAX_OPS * sizeof(VidOp);  // 53,760 B
constexpr uint32_t OPD_BYTES = 128;
constexpr uint32_t STRIDE = 16;

// Sync word indices inside CB_SYNC (words 0..63 -> 1024 B):
constexpr uint32_t S_GO       = 0;
constexpr uint32_t S_ARR      = 1;
constexpr uint32_t S_NCDONE   = 2;
constexpr uint32_t S_BRDONE   = 3;
constexpr uint32_t S_W_VAL    = 4;
constexpr uint32_t S_I_VAL    = 5;
constexpr uint32_t S_SRC_GO   = 6;
constexpr uint32_t S_SRC_W    = 7;
constexpr uint32_t S_SRC_I    = 8;
constexpr uint32_t S_NR_ARR   = 9;
constexpr uint32_t S_NR_RDY   = 10;
constexpr uint32_t S_SRC_NR   = 11;
constexpr uint32_t S_KV_RDY   = 12;
constexpr uint32_t S_SRC_KV   = 13;
constexpr uint32_t S_SRC_IN0  = 14;
constexpr uint32_t S_W_RDY0   = 16;  // 16..20: weight feeder credits from up to 5 compute rows
constexpr uint32_t S_I_RDY0   = 22;  // 22..45: input feeder credits from up to 24 compute cols (2*NCOL!)
constexpr uint32_t S_IN0_D0   = 48;  // 48..55: per-piece IN0 mcast done flags for Dual-Group Case A!
constexpr uint32_t S_F_PROD   = 56;  // Same-core feeder ring producer count (BRISC -> NCRISC)
constexpr uint32_t S_F_CONS   = 57;  // Same-core feeder ring consumer count (NCRISC -> BRISC)
constexpr uint32_t COREXY_OFF = 64 * STRIDE;  // 1024..1280
constexpr uint32_t SYNC_BYTES = 2048;

// TRISC OPD word indices:
constexpr uint32_t OD_KIND  = 0;
constexpr uint32_t OD_FLAGS = 1;
constexpr uint32_t OD_KT    = 2;
constexpr uint32_t OD_NP    = 3;
constexpr uint32_t OD_ARG0  = 4;
constexpr uint32_t OD_ARG1  = 5;
constexpr uint32_t OD_BASE  = 6;
constexpr uint32_t OD_N     = 7;

// ------------------------------------------------------------------ Arena layouts (all <= 696,320 B!)
// 1) OP_MM Case A (K_t <= 128):
//    IN0 : 128 * 2048 = 262,144 (0..262,144)
//    W   : <= 262,144           (262,144..524,288) [4*wbf16 | 6*bfp8(col_w=2) | 12*bfp8(col_w=1)]
//    S16 : 12 * 2048  =  24,576 (524,288..548,864) [up to 2*5=10 for MF_SINGLE or 2*4=8 double-buf!]
//    S32 : 6  * 4096  =  24,576 (548,864..573,440) [up to 5 for MF_SINGLE or 2*2=4 double-buf!]
//    O16 : 8  * 2048  =  16,384 (573,440..589,824) [5 for MF_SINGLE or 4x2=8 buffered!]
//    O32 : 8  * 4096  =  32,768 (589,824..622,592 <= 696,320!) [5 for MF_SINGLE or 4x2=8 buffered!]
//    Weight feeders (WF0/WF1/WF_Y): 8 * pb <= 524,288 starting at 0!
constexpr uint32_t MMA_IN0 = 0;
constexpr uint32_t MMA_W   = 262144;
constexpr uint32_t MMA_S16 = 524288;
constexpr uint32_t MMA_S32 = 548864;
constexpr uint32_t MMA_O16 = 573440;
constexpr uint32_t MMA_O32 = 589824;

// 2) OP_MM Case B (K_t == 448, M == 4 dual-group, np*col_w <= 6 — ZERO CB_PART, 100% DST[0..5]-resident!):
//    IN0    : 3 * 16 * 2048 =  98,304 (0..98,304)
//    W      : 6 * 32 * 1088 = 208,896 (98,304..307,200) [6 col_w=2 slots or 12 col_w=1 slots!]
//    S16    : 12 * 2048     =  24,576 (307,200..331,776)
//    S32    : 6  * 4096     =  24,576 (331,776..356,352)
//    O32    : 6  * 4096     =  24,576 (356,352..380,928)
//    ISTAGE : 2 * 16 * 2048 =  65,536 (380,928..446,464 <= 696,320!) [NCRISC own-row IN0 feeder on x==0!]
constexpr uint32_t MMB_IN0    = 0;
constexpr uint32_t MMB_W      = 98304;
constexpr uint32_t MMB_S16    = 307200;
constexpr uint32_t MMB_S32    = 331776;
constexpr uint32_t MMB_O32    = 356352;
constexpr uint32_t MMB_ISTAGE = 380928;

// 3) OP_NORM (1-hop compact transposed stats -> only 2 STAT tiles = 8 KB!):
constexpr uint32_t NM_X32  = 0;       // 6 * 4096 = 24,576
constexpr uint32_t NM_X16  = 24576;   // 6 * 2048 = 12,288
constexpr uint32_t NM_S16  = 36864;   // 16 * 2048 = 32,768
constexpr uint32_t NM_STAT = 69632;   // 2 * 4096 = 8,192 (compact transposed on leader!)
constexpr uint32_t NM_PF   = 77824;   // 2 * 4096 = 8,192 (local FPU reduce staging)
constexpr uint32_t NM_MR   = 86016;   // 2 * 4096 = 8,192
constexpr uint32_t NM_O16  = 94208;   // 6 * 2048 = 12,288
constexpr uint32_t NM_O32  = 106496;  // 2 * 4096 = 8,192 (ends 114,688)

// 4) OP_ATTN (KV_MT <= 5):
constexpr uint32_t AT_Q   = 0;
constexpr uint32_t AT_K   = 8192;
constexpr uint32_t AT_V   = 49152;
constexpr uint32_t AT_SC  = 90112;
constexpr uint32_t AT_M   = 100352;
constexpr uint32_t AT_MF  = 102400;
constexpr uint32_t AT_PF  = 106496;
constexpr uint32_t AT_MSK = 126976;
constexpr uint32_t AT_O16 = 129024;

// Split total pairs evenly across `n_vcols` virtual columns (2*NCOL for M==4 dual-group, NCOL otherwise!)
FORCE_INLINE uint32_t vcol_np(uint32_t total_pairs, uint32_t vc, uint32_t n_vcols) {
    const uint32_t base = total_pairs / n_vcols;
    const uint32_t rem = total_pairs - base * n_vcols;
    return base + (vc < rem ? 1 : 0);
}
FORCE_INLINE uint32_t vcol_p0(uint32_t total_pairs, uint32_t vc, uint32_t n_vcols) {
    const uint32_t base = total_pairs / n_vcols;
    const uint32_t rem = total_pairs - base * n_vcols;
    return vc * base + (vc < rem ? vc : rem);
}

// Helper: OP_NORM (x, y) -> (active, r, g, leader_lin) for disjoint row-aligned multicast rects!
//   M == 4 (ng=24, tg=4): row r owns 2 full rows (2r, 2r+1) [g=0..21] + 2 cores in row 8 (2r, 8) & (2r+1, 8) [g=22..23]
//   M == 5 (ng=16, tg=6): row r owns 1 full row (r) [g=0..10] + 5 cores in rows 5..7 [lin = 5*NCOL + 5*r + 0..4, g=11..15]
FORCE_INLINE bool norm_role(uint32_t m_t, uint32_t x, uint32_t y, uint32_t lin, uint32_t& r, uint32_t& g) {
    if (m_t == 4) {
        if (y < 8) {
            r = y >> 1;
            g = (y & 1) * NCOL + x;
            return true;
        }
        if (y == 8 && x < 8) {
            r = x >> 1;
            g = 2 * NCOL + (x & 1);
            return (g < 24);
        }
        return false;
    } else {
        // m_t == 5, ng == 16
        if (y < 5) {
            r = y;
            g = x;
            return true;
        }
        if (lin >= 5 * NCOL && lin < 5 * NCOL + 25) {
            const uint32_t idx = lin - 5 * NCOL;
            r = idx / 5;
            g = NCOL + (idx - r * 5);
            return (g < 16);
        }
        return false;
    }
}

// Helper: OP_ATTN (x, y) -> (active, r, h) with 4 Q-rows of each head h in ONE disjoint column/row rect!
FORCE_INLINE bool attn_role(uint32_t x, uint32_t y, uint32_t& r, uint32_t& h) {
    if (y < 4) {
        h = x;
        r = y;
        return (h < 24);
    }
    if (y < 8) {
        h = NCOL + x;
        r = y - 4;
        return (h < 24);
    }
    if (NCOL == 11 && y == 8 && x < 8) {
        h = 22 + (x >> 2);
        r = x & 3;
        return true;
    }
    return false;
}

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_NOPS  = 0;
constexpr uint32_t CT_EPS   = 1;
constexpr uint32_t CT_INV_D = 2;
constexpr uint32_t CT_ACC   = 3;

// ------------------------------------------------------------------ Per-core runtime args
constexpr uint32_t R_X      = 0;
constexpr uint32_t R_Y      = 1;
constexpr uint32_t R_LIN    = 2;
constexpr uint32_t R_WFX    = 3;
constexpr uint32_t R_WFY    = 4;   // Single-group weight feeder Y (logical y=8)
constexpr uint32_t R_WF0Y   = 5;   // Dual-group Group 0 weight feeder Y (logical y=9, noc_y=11 -> 2..5)
constexpr uint32_t R_WF1Y   = 6;   // Dual-group Group 1 weight feeder Y (logical y=4, noc_y=6  -> 7..10)
constexpr uint32_t R_IFX    = 7;
constexpr uint32_t R_IFY    = 8;
constexpr uint32_t R_HUBX   = 9;
constexpr uint32_t R_HUBY   = 10;
constexpr uint32_t R_COLX   = 11;
constexpr uint32_t R_ROWY   = 12;
constexpr uint32_t R_ROWX0  = 13;
constexpr uint32_t R_ROWX1  = 14;
constexpr uint32_t R_GX0    = 15;
constexpr uint32_t R_GY0    = 16;
constexpr uint32_t R_GX1    = 17;
constexpr uint32_t R_GY1    = 18;
constexpr uint32_t R_NOCX0  = 19;  // 19..30: physical NoC X for logical cols 0..11 (12 entries)
constexpr uint32_t R_NOCY0  = 31;  // 31..40: physical NoC Y for logical rows 0..9  (10 entries)
constexpr uint32_t R_N      = 41;

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_BUF0   = 0;   // 0..18: 19 buffers
constexpr uint32_t C_VEC    = 19;
constexpr uint32_t C_ROPE   = 20;
constexpr uint32_t C_MSK    = 21;
constexpr uint32_t C_CONST  = 22;
constexpr uint32_t C_OPTAB  = 23;
constexpr uint32_t C_COREXY = 24;
constexpr uint32_t C_WA0    = 25;  // 25..56: 32 weight arenas
constexpr uint32_t N_COMMON = 57;

}  // namespace fp
