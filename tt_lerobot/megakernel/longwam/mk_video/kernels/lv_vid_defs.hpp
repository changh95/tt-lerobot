// SPDX-License-Identifier: Apache-2.0
//
// Stages 2 & 3 (LW_CLEAN_PREFILL & LW_VIDEO_IMAGINE) Dual-Group 88-Core + 22 Dual-NoC Weight-Feeder Megakernel:
//   - Group 0 (y=0..3, WF0=y4) + Group 1 (y=5..8, WF1=y9): 22 parallel depth-6 trid swizzled 8-bank DRAM weight
//     feeders on NoC-0 -> 8-slot L1 ring -> BRISC NoC-1 -Y 4-hop disjoint vertical linked mcast (~270 GB/s!)
//   - Own-row ΔY=0 IN0 feeding on NoC-0 (Case A: x=0..nq-1; Case B FFN.2: 2 parallel readers x=0,1!)
//   - MF_SINGLE (col_w=1) on n_t=96 + 2-pass (M=7) / 3-pass (M=13) DST-resident FFN.2 (ZERO mid-K CB_PART!)
//   - bfloat8_b KV caches + 7x/13x Vertical KV Multicast in OP_ATTN + 1-hop 256B Transposed OP_NORM!
#pragma once
#include <cstdint>
#include "../../lw_common.hpp"

#ifndef LW_NCOL
#define LW_NCOL 11
#endif
#ifndef LW_IS_IMAGINE
#define LW_IS_IMAGINE 0
#endif

namespace lvv {

constexpr uint32_t NCOL = LW_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "LW_VIDEO runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF0_Y  = 4;  // Group 0 weight feeders (noc_y=6  -> NoC-1 -Y -> 5..2, ZERO wrap!)
constexpr uint32_t WF1_Y  = 9;  // Group 1 weight feeders (noc_y=11 -> NoC-1 -Y -> 10..7, ZERO overlap!)
constexpr uint32_t HUB_X  = NCOL - 1;
constexpr uint32_t HUB_Y  = 9;

constexpr uint32_t PIECE         = 16;
constexpr uint32_t F_SLOTS       = 8;
constexpr uint32_t F_DEPTH       = 6;
constexpr uint32_t V_LAYERS      = 30;
constexpr uint32_t V_DT          = 96;
constexpr uint32_t V_FT          = 448;
constexpr uint32_t V_PT          = 6;
constexpr uint32_t CLEAN_MT      = 13;
constexpr uint32_t FUTURE_MT     = 7;
constexpr uint32_t TOTAL_KV_MT   = 20;
constexpr uint32_t CTX_MT        = 5;
constexpr uint32_t MOD_STEP_STRIDE = 30 * 6 + 2;
constexpr uint32_t MAX_OPS_CLEAN = 560;

FORCE_INLINE uint32_t mm_w_slots(bool largek, bool wbf16, bool single) {
    if (largek) return 12u;
    if (wbf16) return 4u;
    return single ? 12u : 6u;
}
FORCE_INLINE uint32_t mm_r_cnt(uint32_t m_t, uint32_t r_slot) {
    return (m_t > r_slot) ? (((m_t - 1u - r_slot) >> 2) + 1u) : 0u;
}
FORCE_INLINE uint32_t mm_in0_slots(uint32_t m_t) {
    return (m_t > 7u) ? 4u : 8u;
}
FORCE_INLINE uint32_t mm_ffn2_passes(uint32_t m_t) {
    return (m_t > 7u) ? 3u : 2u;
}
FORCE_INLINE uint32_t mm_ffn2_gcnt(uint32_t m_t, uint32_t np, uint32_t grp, uint32_t& g_lo) {
    if (m_t <= 7u) {
        if (grp == 0u) { g_lo = 0u; return (np >= 3u) ? 3u : np; }
        g_lo = 3u;
        return (np > 3u) ? (np - 3u) : 0u;
    } else {
        // m_t == 13, np in {4, 5}: 3 passes -> (2, 2, 1) for np=5; (2, 1, 1) for np=4!
        const uint32_t g0 = (np >= 4u) ? 2u : 1u;
        const uint32_t g1 = (np >= 5u) ? 2u : 1u;
        if (grp == 0u) { g_lo = 0u; return g0; }
        if (grp == 1u) { g_lo = g0; return g1; }
        g_lo = g0 + g1;
        return (np > g_lo) ? (np - g_lo) : 0u;
    }
}

// ------------------------------------------------------------------ Op kinds
constexpr uint32_t OP_DONE       = 0;
constexpr uint32_t OP_COPY_CTX   = 1;
constexpr uint32_t OP_MM         = 2;
constexpr uint32_t OP_NORM       = 3;
constexpr uint32_t OP_ATTN       = 4;
constexpr uint32_t OP_CAST_16_32 = 5;
constexpr uint32_t OP_CAST_32_16 = 6;
constexpr uint32_t OP_COPY_32    = 7;

// OP_MM flags (bitmask)
constexpr uint32_t MF_LARGEK       = 1;
constexpr uint32_t MF_WBF16        = 2;
constexpr uint32_t MF_GELU         = 4;
constexpr uint32_t MF_RES_ADD      = 8;
constexpr uint32_t MF_RES_GATE     = 16;
constexpr uint32_t MF_HAS_BIAS     = 32;
constexpr uint32_t MF_OUT_FP32     = 64;
constexpr uint32_t MF_EULER        = 128;
constexpr uint32_t MF_STEPMOD_GATE = 256;
constexpr uint32_t MF_SINGLE       = 512;
constexpr uint32_t MF_LAST_BFP8    = 1024;
constexpr uint32_t MF_OUT_BFP8     = 2048;
constexpr uint32_t MF_IN0_BFP8     = 4096;

// OP_NORM flags (bitmask)
constexpr uint32_t NF_RMS      = 1;
constexpr uint32_t NF_ROPE     = 2;
constexpr uint32_t NF_IN_FP32  = 4;
constexpr uint32_t NF_AFFINE   = 8;
constexpr uint32_t NF_STEPMOD  = 16;
constexpr uint32_t NF_ROPE_FUT = 32;
constexpr uint32_t NF_OUT_BFP8 = 64;

// Buffer IDs (indices into common runtime args C_BUF0 .. C_BUF21)
constexpr uint32_t B_CTOK    = 0;
constexpr uint32_t B_TEXT    = 1;
constexpr uint32_t B_STATE   = 2;
constexpr uint32_t B_FNOISE  = 3;
constexpr uint32_t B_XT      = 4;
constexpr uint32_t B_XT16    = 5;
constexpr uint32_t B_CTX     = 6;
constexpr uint32_t B_VCTX    = 7;
constexpr uint32_t B_ACTX    = 8;
constexpr uint32_t B_XV      = 9;
constexpr uint32_t B_XNV     = 10;
constexpr uint32_t B_QV      = 11;
constexpr uint32_t B_KTMP    = 12;
constexpr uint32_t B_CTXV    = 13;
constexpr uint32_t B_HV      = 14;
constexpr uint32_t B_TBUF    = 15;
constexpr uint32_t B_KV_ALL  = 16;
constexpr uint32_t B_VV_ALL  = 17;
constexpr uint32_t B_KVC_ALL = 18;
constexpr uint32_t B_VVC_ALL = 19;
constexpr uint32_t B_KAC_ALL = 20;
constexpr uint32_t B_VAC_ALL = 21;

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
    uint32_t pad[11];
};
static_assert(sizeof(VidOp) == 128, "VidOp must be 128 bytes");

// Fixed byte offsets inside each video layer's 8-bank bfp8 arena
constexpr uint32_t PB8_2 = 2 * PIECE * lw::T8;
constexpr uint32_t PB8_1 = 1 * PIECE * lw::T8;
constexpr uint32_t LOFF_SA_QKV = 0;
constexpr uint32_t LOFF_SA_O   = LOFF_SA_QKV + 108 * PB8_2;
constexpr uint32_t LOFF_CA_Q   = LOFF_SA_O   + 72 * PB8_1;
constexpr uint32_t LOFF_CA_O   = LOFF_CA_Q   + 72 * PB8_1;
constexpr uint32_t LOFF_FFN0   = LOFF_CA_O   + 72 * PB8_1;
constexpr uint32_t LOFF_FFN2   = LOFF_FFN0   + 168 * PB8_2;

constexpr uint32_t IV_SA_QKV_B = 0;
constexpr uint32_t IV_SA_NQ    = 288;
constexpr uint32_t IV_SA_NK    = 384;
constexpr uint32_t IV_SA_O_B   = 480;
constexpr uint32_t IV_N2_W     = 576;
constexpr uint32_t IV_N2_B     = 672;
constexpr uint32_t IV_CA_Q_B   = 768;
constexpr uint32_t IV_CA_NQ    = 864;
constexpr uint32_t IV_CA_O_B   = 960;
constexpr uint32_t IV_FF0_B    = 1056;
constexpr uint32_t IV_FF2_B    = 1504;
constexpr uint32_t IV_STRIDE   = 1600;

// ------------------------------------------------------------------ Circular Buffers (0..25)
constexpr uint32_t CB_IN0   = 0;
constexpr uint32_t CB_W8    = 1;
constexpr uint32_t CB_W16   = 2;
constexpr uint32_t CB_S16   = 3;
constexpr uint32_t CB_S32   = 4;
constexpr uint32_t CB_PART  = 5;   // fp32 UnpackToDestFp32 (ONLY end-of-K 8-tile epilogue on m_t==13 r_slot==0!)
constexpr uint32_t CB_O16   = 6;
constexpr uint32_t CB_O8    = 7;
constexpr uint32_t CB_O32   = 8;
constexpr uint32_t CB_X32   = 9;
constexpr uint32_t CB_X16   = 10;
constexpr uint32_t CB_STAT  = 11;
constexpr uint32_t CB_MR    = 12;
constexpr uint32_t CB_Q     = 13;
constexpr uint32_t CB_K     = 14;
constexpr uint32_t CB_V     = 15;
constexpr uint32_t CB_SC    = 16;
constexpr uint32_t CB_M     = 17;
constexpr uint32_t CB_MF    = 18;
constexpr uint32_t CB_PF    = 19;
constexpr uint32_t CB_MSK   = 20;
constexpr uint32_t CB_IN08  = 21;  // bfp8 IN0 for Case B FFN.2 (47% less DRAM + 2x L1 ring slots!)
// Static CBs:
constexpr uint32_t CB_CONST = 22;
constexpr uint32_t CB_OPD   = 23;
constexpr uint32_t CB_SYNC  = 24;
constexpr uint32_t CB_OPTAB = 25;
constexpr uint32_t CB_ARENA = 26;
constexpr uint32_t CB_R16   = 27;  // bf16 residual (B_XV)
constexpr uint32_t N_CBS    = 28;

constexpr uint32_t ARENA_BYTES = 15 * 69632;  // 1,044,480 B (1020 KB = 960*T8 = 510*T16 = 255*T32!)
constexpr uint32_t OPTAB_BYTES = MAX_OPS_CLEAN * sizeof(VidOp);  // 71,680 B
constexpr uint32_t OPD_BYTES   = 128;
constexpr uint32_t STRIDE      = 16;

// Sync words inside CB_SYNC (0..63 -> 1024 B):
constexpr uint32_t S_GO        = 0;
constexpr uint32_t S_ARR       = 1;
constexpr uint32_t S_NCDONE    = 2;
constexpr uint32_t S_BRDONE    = 3;
constexpr uint32_t S_W_VAL     = 4;
constexpr uint32_t S_I0_VAL    = 5;
constexpr uint32_t S_I1_VAL    = 6;
constexpr uint32_t S_SRC_GO    = 7;
constexpr uint32_t S_SRC_W     = 8;
constexpr uint32_t S_SRC_I0    = 9;
constexpr uint32_t S_SRC_I1    = 10;
constexpr uint32_t S_NR_ARR    = 11;
constexpr uint32_t S_NR_RDY    = 12;
constexpr uint32_t S_F_PROD    = 13;
constexpr uint32_t S_F_CONS    = 14;
constexpr uint32_t S_KV_K      = 15;
constexpr uint32_t S_W_RDY0    = 16;  // 16..19: 4 compute rows per group
constexpr uint32_t S_SRC_IN0   = 20;
constexpr uint32_t S_KV_V      = 21;
constexpr uint32_t S_SRC_K     = 22;
constexpr uint32_t S_SRC_V     = 23;
constexpr uint32_t S_I0_RDY0   = 24;  // 24..35: 12 compute cols -> x=0
constexpr uint32_t S_I1_RDY0   = 36;  // 36..47: 12 compute cols -> x=1
constexpr uint32_t S_IN0_D0    = 48;  // 48..55: up to 8 Case-A piece done flags
constexpr uint32_t S_KV_FREE_K = 56;
constexpr uint32_t S_KV_FREE_V = 57;
constexpr uint32_t S_NR_RDY_MC = 58;
constexpr uint32_t S_SRC_MR    = 59;
constexpr uint32_t COREXY_OFF  = 64 * STRIDE;      // 1024..1280
constexpr uint32_t CUROP_OFF   = COREXY_OFF + 256; // 1280..1408 (128 B)
constexpr uint32_t CTRL_OFF    = CUROP_OFF + 128;  // 1408..1536 (128 B)
constexpr uint32_t SYNC_BYTES  = 2048;

// TRISC OPD word indices:
constexpr uint32_t OD_KIND  = 0;
constexpr uint32_t OD_FLAGS = 1;
constexpr uint32_t OD_KT    = 2;
constexpr uint32_t OD_NP    = 3;
constexpr uint32_t OD_ARG0  = 4;  // r_cnt (OP_MM/OP_ATTN) or is_leader (OP_NORM)
constexpr uint32_t OD_ARG1  = 5;  // delta_bits (MF_EULER) or split_col_bfp8 (MF_LAST_BFP8) or kv_mt (OP_ATTN)
constexpr uint32_t OD_ARG2  = 6;  // p0 (OP_MM) or n_heads (OP_ATTN)
constexpr uint32_t OD_ARG3  = 7;  // m_t (OP_MM)
constexpr uint32_t OD_BASE  = 8;  // cbase(CB_ARENA)
constexpr uint32_t OD_N     = 9;

// ------------------------------------------------------------------ Arena layouts (all <= 1,044,480 B!)
// 1) OP_MM Case A:
//    m_t <= 7 (r_cnt <= 2):
//      IN0=0 (<=393,216), W=393,216 (<=262,144 -> 655,360), S16=655,360 (24K), S32=679,936 (24K),
//      O16=704,512 (16K), O32/O8=720,896 (32K -> 753,664)
//    m_t == 13 (r_cnt <= 4, always bfp8):
//      IN0=0 (4*96*2048 = 786,432), W=786,432 (208,896 -> 995,328),
//      S16=995,328 (4t=8K -> 1,003,520), S32=1,003,520 (4t=16K -> 1,019,904),
//      O16(has_res=0)=1,003,520 (12t=24K -> 1,028,096), O8(bfp8 V)=1,028,096 (8t=8.7K -> 1,036,800),
//      O16(has_res=1,unused), O32=1,028,096 (4t=16K -> 1,044,480!)
struct MmaLay {
    uint32_t in0, w, s16, s32, o16, o8, o32;
};
FORCE_INLINE MmaLay make_mma_lay(uint32_t m_t, bool has_res, bool in0_bfp8 = false) {
    (void)has_res;
    if (m_t <= 7u) {
        // IN0 <= 524,288 (bf16 m_t=5 k_t=128) or <= 208,896 (bfp8); W <= 262,144 -> 786,432
        // S16(12t=24K)->811,008; S32(10t=40K)->851,968; O16(12t=24K)->876,544; O8(12t=13K)->889,600; O32(10t=40K)->930,560!
        return {0u, 524288u, 786432u, 811008u, 851968u, 876544u, 889600u};
    }
    if (in0_bfp8) {
        // m_t == 13 bfp8 IN0: 4*96*1088 = 417,792 -> W@425,984 (208,896->634,880),
        // S16(12t=24K)->659,456, S32(20t=80K)->741,376, O16(20t=40K)->782,336, O8(12t=13K)->795,392, O32(20t=80K)->877,312!
        return {0u, 425984u, 634880u, 659456u, 741376u, 782336u, 795392u};
    }
    // Fallback m_t == 13 bf16 IN0 (unused on Video DiT):
    return {0u, 786432u, 995328u, 1003520u, 1003520u, 1028096u, 1028096u};
}

// 2) OP_MM Case B (FFN.2 K_t=448, bfp8 IN0, direct-to-MMB_IN0 ZERO self-copy!):
constexpr uint32_t MMB_IN0    = 0;       // 278,528 B (8x2x16t*T8 on M<=7, 4x4x16t*T8 on M=13)
constexpr uint32_t MMB_W      = 278528;  // 12*16*1088 = 208,896 -> 487,424
constexpr uint32_t MMB_S16    = 487424;  // 10*2048    =  20,480 -> 507,904
constexpr uint32_t MMB_S32    = 507904;  // 20*4096    =  81,920 -> 589,824
constexpr uint32_t MMB_PART   = 589824;  // 8*4096     =  32,768 -> 622,592
constexpr uint32_t MMB_O32    = 622592;  // 20*4096    =  81,920 -> 704,512 <= 1,044,480!

// 3) OP_NORM:
constexpr uint32_t NM_X32  = 0;
constexpr uint32_t NM_X16  = 49152;
constexpr uint32_t NM_S16  = 73728;
constexpr uint32_t NM_STAT = 131072;
constexpr uint32_t NM_PF   = 139264;
constexpr uint32_t NM_MR   = 147456;
constexpr uint32_t NM_O16  = 155648;
constexpr uint32_t NM_O32  = 180224;

// 4) OP_ATTN (2-slot double-buffered Q/K/V/MSK/O8 -> ZERO inter-head KV wait, bfp8 B_CTXV output!):
constexpr uint32_t AT_Q   = 0;       // 2 * 8 * 2048  =  32,768
constexpr uint32_t AT_K   = 32768;   // 2 * 80 * 1088 = 174,080 -> 206,848
constexpr uint32_t AT_V   = 208896;  // 2 * 80 * 1088 = 174,080 -> 382,976
constexpr uint32_t AT_MSK = 385024;  // 2 * 40 * 2048 = 163,840 -> 548,864
constexpr uint32_t AT_SC  = 548864;  // 20 * 2048     =  40,960 -> 589,824
constexpr uint32_t AT_M   = 589824;  // 1 * 2048      =   2,048 -> 591,872
constexpr uint32_t AT_MF  = 591872;  // 1 * 4096      =   4,096 -> 595,968
constexpr uint32_t AT_PF  = 595968;  // 20 * 4096     =  81,920 -> 677,888
constexpr uint32_t AT_O8  = 677888;  // 2 * 8 * 1088  =  17,408 -> 695,296 <= 1,044,480!

FORCE_INLINE uint32_t vcol_np(uint32_t total_items, uint32_t vc, uint32_t n_vcols) {
    const uint32_t base = total_items / n_vcols;
    const uint32_t rem = total_items - base * n_vcols;
    return base + (vc < rem ? 1u : 0u);
}
FORCE_INLINE uint32_t vcol_p0(uint32_t total_items, uint32_t vc, uint32_t n_vcols) {
    const uint32_t base = total_items / n_vcols;
    const uint32_t rem = total_items - base * n_vcols;
    return vc * base + (vc < rem ? vc : rem);
}

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_NOPS       = 0;
constexpr uint32_t CT_EPS        = 1;
constexpr uint32_t CT_INV_D      = 2;
constexpr uint32_t CT_VBASE_IMG  = 3;
constexpr uint32_t CT_BPATCH_OFF = 4;
constexpr uint32_t CT_BPOUT_OFF  = 5;
constexpr uint32_t CT_WPATCH_OFF = 6;
constexpr uint32_t CT_WPOUT_OFF  = 7;
constexpr uint32_t CT_ACC        = 8;

// ------------------------------------------------------------------ Per-core runtime args
constexpr uint32_t R_X     = 0;
constexpr uint32_t R_Y     = 1;
constexpr uint32_t R_LIN   = 2;
constexpr uint32_t R_WFX   = 3;
constexpr uint32_t R_WF0Y  = 4;   // noc_y of WF0 (y=4)
constexpr uint32_t R_WF1Y  = 5;   // noc_y of WF1 (y=9)
constexpr uint32_t R_HUBX  = 6;
constexpr uint32_t R_HUBY  = 7;
constexpr uint32_t R_COLX  = 8;
constexpr uint32_t R_ROWY  = 9;
constexpr uint32_t R_ROWX0 = 10;
constexpr uint32_t R_ROWX1 = 11;
constexpr uint32_t R_GX0   = 12;
constexpr uint32_t R_GY0   = 13;
constexpr uint32_t R_GX1   = 14;
constexpr uint32_t R_GY1   = 15;
constexpr uint32_t R_NOCX0 = 16;  // 16..27: physical NoC X for logical cols 0..11
constexpr uint32_t R_NOCY0 = 28;  // 28..37: physical NoC Y for logical rows 0..9
constexpr uint32_t R_N     = 38;

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_BUF0       = 0;
constexpr uint32_t C_VEC        = 22;
constexpr uint32_t C_STEPMOD    = 23;
constexpr uint32_t C_ROPE_CLEAN = 24;
constexpr uint32_t C_ROPE_FUT   = 25;
constexpr uint32_t C_MSK_CROSS  = 26;
constexpr uint32_t C_MSK_CLEAN  = 27;
constexpr uint32_t C_MSK_FUT    = 28;
constexpr uint32_t C_CONST      = 29;
constexpr uint32_t C_OPTAB      = 30;
constexpr uint32_t C_CTRL       = 31;
constexpr uint32_t C_COREXY     = 32;
constexpr uint32_t C_WA0        = 33;
constexpr uint32_t N_COMMON     = 66;

}  // namespace lvv
