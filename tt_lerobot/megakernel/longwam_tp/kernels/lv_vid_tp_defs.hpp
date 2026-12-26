// SPDX-License-Identifier: Apache-2.0
//
// Stages 2 & 3 (LW_CLEAN_PREFILL_TP & LW_VIDEO_IMAGINE_TP) — Multi-Chip Tensor-Parallel (TP=2 & TP=4)
//   - Per-vc Reverse-Order Pipelined L1-to-L1 Fabric AllReduce (overlaps AR with np=5 stragglers!)
//   - 1-Pass L1-Resident FFN.2 on m_t <= 7 (Imagine) & TP=4 (2x less B_HV DRAM & 0 credit stalls!)
//   - Fused Parallel norm_k || norm_q (NF_TP_RMS_QK) over BOTH 400G links simultaneously!
#pragma once
#include <cstdint>
#include "../../longwam/lw_common.hpp"

#ifndef LW_NCOL
#define LW_NCOL 11
#endif
#ifndef LW_IS_IMAGINE
#define LW_IS_IMAGINE 0
#endif
#ifndef LW_TP_SIZE
#define LW_TP_SIZE 2
#endif

namespace lvv_tp {

constexpr uint32_t NCOL       = LW_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "LW_VIDEO_TP runs on 11x10 or 12x10");
constexpr uint32_t TP_SIZE    = LW_TP_SIZE;
static_assert(TP_SIZE == 2 || TP_SIZE == 4, "TP_SIZE must be 2 or 4");
constexpr uint32_t GRID_Y     = 10;
constexpr uint32_t NCORES     = NCOL * GRID_Y;
constexpr uint32_t WF0_Y      = 4;
constexpr uint32_t WF1_Y      = 9;
constexpr uint32_t HUB_X      = NCOL - 1;
constexpr uint32_t HUB_Y      = 9;

constexpr uint32_t N_SENDERS  = TP_SIZE;
constexpr uint32_t SENDER_X0  = (TP_SIZE == 2) ? (NCOL - 3u) : (NCOL - 5u);
constexpr uint32_t HALF_VC    = (NCOL == 11) ? 10u : 12u;

FORCE_INLINE uint32_t sender_k_of(uint32_t x, uint32_t y) {
    if (y != WF1_Y || x < SENDER_X0 || x >= SENDER_X0 + N_SENDERS) return 0xFFu;
    return x - SENDER_X0;
}

constexpr uint32_t PIECE         = 16;
constexpr uint32_t PIECE_O       = (TP_SIZE == 4) ? 8u : 16u;
constexpr uint32_t F_SLOTS       = 8;
constexpr uint32_t F_DEPTH       = 6;
constexpr uint32_t V_LAYERS      = 30;
constexpr uint32_t V_DT          = 96;
constexpr uint32_t V_FT          = 448;
constexpr uint32_t V_PT          = 6;
constexpr uint32_t V_HEADS       = 24;
constexpr uint32_t D_TP          = V_DT / TP_SIZE;     // 48 (TP=2), 24 (TP=4)
constexpr uint32_t F_TP          = V_FT / TP_SIZE;     // 224 (TP=2), 112 (TP=4)
constexpr uint32_t H_TP          = V_HEADS / TP_SIZE;  // 12 (TP=2), 6 (TP=4)
// RMS_NG = 4 (TP=2) or 2 (TP=4), RMS_TG = 12 -> 2*RMS_NG <= 8 <= NCOL (enables fused norm_k||norm_q!)
constexpr uint32_t RMS_NG        = D_TP / 12u;
constexpr uint32_t RMS_TG        = 12u;
// Imagine (m_t=7) high-parallelism RMSNorm groups (84 <= 110 cores, disjoint from Row-9 HUB/Senders!):
constexpr uint32_t IMG_QK_NG     = 6u;              // 6*8=48 (TP=2: 2 heads/core), 6*4=24 (TP=4: 1 head/core)
constexpr uint32_t IMG_QK_TG     = D_TP / 6u;
constexpr uint32_t IMG_CAQ_NG    = D_TP / 4u;       // 12 (TP=2: 84 cores!), 6 (TP=4: 42 cores!)
constexpr uint32_t IMG_CAQ_TG    = 4u;
constexpr uint32_t CLEAN_MT      = 13;
constexpr uint32_t FUTURE_MT     = 7;
constexpr uint32_t TOTAL_KV_MT   = 20;
constexpr uint32_t CTX_MT        = 5;
constexpr uint32_t MOD_STEP_STRIDE = 30 * 6 + 2;
constexpr uint32_t MAX_OPS_CLEAN = 560;

FORCE_INLINE uint32_t mm_piece_of(uint32_t k_t) {
    if (k_t < PIECE) return k_t;
    return ((k_t % PIECE) == 0u) ? PIECE : 8u;
}
FORCE_INLINE uint32_t mm_w_slots(bool largek, bool wbf16, bool single) {
    if (largek) return 12u;
    if (wbf16) return 4u;
    return single ? 12u : 6u;
}
FORCE_INLINE uint32_t mm_r_cnt(uint32_t m_t, uint32_t r_slot) {
    return (m_t > r_slot) ? (((m_t - 1u - r_slot) >> 2) + 1u) : 0u;
}
FORCE_INLINE uint32_t mm_in0_slots(uint32_t m_t) { return (m_t > 7u) ? 4u : 8u; }
FORCE_INLINE uint32_t mm_ffn2_passes(uint32_t m_t) { return (m_t > 7u) ? 3u : 2u; }
FORCE_INLINE uint32_t mm_ffn2_gcnt(uint32_t m_t, uint32_t np, uint32_t grp, uint32_t& g_lo) {
    if (m_t <= 7u) {
        if (grp == 0u) { g_lo = 0u; return (np >= 3u) ? 3u : np; }
        g_lo = 3u;
        return (np > 3u) ? (np - 3u) : 0u;
    }
    const uint32_t g0 = (np >= 4u) ? 2u : 1u;
    const uint32_t g1 = (np >= 5u) ? 2u : 1u;
    if (grp == 0u) { g_lo = 0u; return g0; }
    if (grp == 1u) { g_lo = g0; return g1; }
    g_lo = g0 + g1;
    return (np > g_lo) ? (np - g_lo) : 0u;
}

// ------------------------------------------------------------------ Op kinds & Flags
constexpr uint32_t OP_DONE       = 0;
constexpr uint32_t OP_COPY_CTX   = 1;
constexpr uint32_t OP_MM         = 2;
constexpr uint32_t OP_NORM       = 3;
constexpr uint32_t OP_ATTN       = 4;
constexpr uint32_t OP_CAST_16_32 = 5;
constexpr uint32_t OP_CAST_32_16 = 6;
constexpr uint32_t OP_COPY_32    = 7;
constexpr uint32_t OP_NORM_HUB   = 8;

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
constexpr uint32_t MF_TP_AR        = 8192;

constexpr uint32_t NF_RMS       = 1;
constexpr uint32_t NF_ROPE      = 2;
constexpr uint32_t NF_IN_FP32   = 4;
constexpr uint32_t NF_AFFINE    = 8;
constexpr uint32_t NF_STEPMOD   = 16;
constexpr uint32_t NF_ROPE_FUT  = 32;
constexpr uint32_t NF_OUT_BFP8  = 64;
constexpr uint32_t NF_TP_RMS    = 128;
constexpr uint32_t NF_TP_RMS_QK = 256;  // Fused parallel K (bfp8->dst0) || Q (bf16->dst2) RMSNorm + RoPE!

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
    uint32_t kind, flags, m_t, k_t, n_t;
    uint32_t src_buf, dst0_buf, dst1_buf, dst2_buf;
    uint32_t dst0_r0, dst1_r0, dst2_r0, split_nt;
    uint32_t w_arena_id, w_off, vec0_off, vec1_off;
    uint32_t src_r0, aux0, aux1, aux2;
    uint32_t pad[11];
};
static_assert(sizeof(VidOp) == 128, "VidOp must be 128 bytes");

constexpr uint32_t PB8_2   = 2u * PIECE * lw::T8;
constexpr uint32_t PB8_1   = 1u * PIECE * lw::T8;
constexpr uint32_t PB8_O   = 1u * PIECE_O * lw::T8;
constexpr uint32_t SL_QKV  = (3u * (D_TP / 2u) * 6u) / 8u;
constexpr uint32_t SL_O    = (96u * 3u) / 8u;
constexpr uint32_t SL_CAQ  = (D_TP * 6u) / 8u;
constexpr uint32_t SL_FF0  = ((F_TP / 2u) * 6u) / 8u;
constexpr uint32_t LOFF_SA_QKV = 0u;
constexpr uint32_t LOFF_SA_O   = LOFF_SA_QKV + SL_QKV * PB8_2;
constexpr uint32_t LOFF_CA_Q   = LOFF_SA_O   + SL_O   * PB8_O;
constexpr uint32_t LOFF_CA_O   = LOFF_CA_Q   + SL_CAQ * PB8_1;
constexpr uint32_t LOFF_FFN0   = LOFF_CA_O   + SL_O   * PB8_O;
constexpr uint32_t LOFF_FFN2   = LOFF_FFN0   + SL_FF0 * PB8_2;

constexpr uint32_t IV_SA_QKV_B = 0u;
constexpr uint32_t IV_SA_NQ    = 3u * D_TP;
constexpr uint32_t IV_SA_NK    = 4u * D_TP;
constexpr uint32_t IV_SA_O_B   = 5u * D_TP;
constexpr uint32_t IV_N2_W     = 5u * D_TP + V_DT;
constexpr uint32_t IV_N2_B     = 5u * D_TP + 2u * V_DT;
constexpr uint32_t IV_CA_Q_B   = 5u * D_TP + 3u * V_DT;
constexpr uint32_t IV_CA_NQ    = 6u * D_TP + 3u * V_DT;
constexpr uint32_t IV_CA_O_B   = 7u * D_TP + 3u * V_DT;
constexpr uint32_t IV_FF0_B    = 7u * D_TP + 4u * V_DT;
constexpr uint32_t IV_FF2_B    = 7u * D_TP + 4u * V_DT + F_TP;
constexpr uint32_t IV_STRIDE   = 7u * D_TP + 5u * V_DT + F_TP;

// Circular Buffers (0..29 < 32)
constexpr uint32_t CB_IN0   = 0;
constexpr uint32_t CB_W8    = 1;
constexpr uint32_t CB_W16   = 2;
constexpr uint32_t CB_S16   = 3;
constexpr uint32_t CB_S32   = 4;
constexpr uint32_t CB_PART  = 5;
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
constexpr uint32_t CB_IN08  = 21;
constexpr uint32_t CB_CONST = 22;
constexpr uint32_t CB_OPD   = 23;
constexpr uint32_t CB_SYNC  = 24;
constexpr uint32_t CB_OPTAB = 25;
constexpr uint32_t CB_ARENA = 26;
constexpr uint32_t CB_R16   = 27;
constexpr uint32_t CB_PEER  = 28;
constexpr uint32_t CB_ARLOC = 29;

constexpr uint32_t ARENA_BYTES = 15 * 69632;  // 1,044,480 B
constexpr uint32_t OPTAB_BYTES = MAX_OPS_CLEAN * sizeof(VidOp);
constexpr uint32_t OPD_BYTES   = 128;
constexpr uint32_t STRIDE      = 16;

// Sync words inside CB_SYNC (0..63 -> 1024 B):
constexpr uint32_t S_GO           = 0;
constexpr uint32_t S_ARR          = 1;
constexpr uint32_t S_NCDONE       = 2;
constexpr uint32_t S_BRDONE       = 3;
constexpr uint32_t S_W_VAL        = 4;
constexpr uint32_t S_I0_VAL       = 5;
constexpr uint32_t S_I1_VAL       = 6;
constexpr uint32_t S_SRC_GO       = 7;
constexpr uint32_t S_SRC_W        = 8;
constexpr uint32_t S_SRC_I0       = 9;
constexpr uint32_t S_SRC_I1       = 10;
constexpr uint32_t S_NR_ARR       = 11;
constexpr uint32_t S_NR_RDY       = 12;
constexpr uint32_t S_F_PROD       = 13;
constexpr uint32_t S_F_CONS       = 14;
constexpr uint32_t S_KV_K         = 15;
constexpr uint32_t S_W_RDY0       = 16;  // 16..19
constexpr uint32_t S_SRC_IN0      = 20;
constexpr uint32_t S_KV_V         = 21;
constexpr uint32_t S_SRC_K        = 22;
constexpr uint32_t S_SRC_V        = 23;
constexpr uint32_t S_I0_RDY0      = 24;  // 24..35
constexpr uint32_t S_AR_PROD      = 36;
constexpr uint32_t S_AR_CONS      = 37;
constexpr uint32_t S_AR_DONE      = 38;
constexpr uint32_t S_AR_GO        = 39;
constexpr uint32_t S_SRC_AR_GO    = 40;
constexpr uint32_t S_TP_STAT_ARR  = 41;
constexpr uint32_t S_TP_STAT_SEND = 42;
constexpr uint32_t S_TP_STAT_RDY  = 43;
constexpr uint32_t S_TP_STAT_BACK = 44;
constexpr uint32_t S_NR_RDY_MC    = 45;
constexpr uint32_t S_SRC_MR       = 46;
constexpr uint32_t S_AR_VC0       = 48;  // 48..59: 12 per-vc ready counters for pipelined AR gather!
constexpr uint32_t COREXY_OFF     = 64 * STRIDE;      // 1024..1280
constexpr uint32_t CUROP_OFF      = COREXY_OFF + 256; // 1280..1408
constexpr uint32_t CTRL_OFF       = CUROP_OFF + 128;  // 1408..1536
constexpr uint32_t SYNC_BYTES     = 2048;

constexpr uint32_t OD_KIND  = 0;
constexpr uint32_t OD_FLAGS = 1;
constexpr uint32_t OD_KT    = 2;
constexpr uint32_t OD_NP    = 3;
constexpr uint32_t OD_ARG0  = 4;
constexpr uint32_t OD_ARG1  = 5;
constexpr uint32_t OD_ARG2  = 6;
constexpr uint32_t OD_ARG3  = 7;
constexpr uint32_t OD_BASE  = 8;
constexpr uint32_t OD_SLOT  = 9;
constexpr uint32_t OD_N     = 10;

// Dedicated bfp8 AllReduce Sanctuary at top of CB_ARENA (20 bfp8 tiles = 21,760 B -> 1.88x smaller, fits TP=2 & TP=4!):
constexpr uint32_t AR_CORE_TILES  = 20u;
constexpr uint32_t AR_CORE_BYTES  = AR_CORE_TILES * lw::T8;  // 21,760 B
constexpr uint32_t AR_LOCAL_OFF   = 757760u;
constexpr uint32_t AR_PEER_BASE   = AR_LOCAL_OFF + AR_CORE_BYTES;  // ends at 823,040 (TP=2) or 910,080 (TP=4)!
constexpr uint32_t AR_STAGE_OFF   = 589824u;  // 8*4352 + 512 = 35,328 B -> 625,152 < AR_STAT_STAGE (626,688)!
constexpr uint32_t AR_STAT_STAGE  = 626688u;  // 2,048 B stat packet staging (< HUB_STAT_LOCAL!)
// HUB (10, 9) during NF_TP_RMS / NF_TP_RMS_QK (supports 2 tiles: tile 0=K, tile 1=Q!):
constexpr uint32_t HUB_STAT_LOCAL  = 757760u;                 // 2 * T32 = 8,192 B -> 765,952
constexpr uint32_t HUB_STAT_PEER_K = 765952u;                 // 2 * (TP-1) * T32 <= 24,576 -> 790,528
constexpr uint32_t HUB_STAT_PEER_Q = 790528u;                 // 2 * (TP-1) * T32 <= 24,576 -> 815,104
constexpr uint32_t HUB_STAT_O32    = 815104u;                 // 2 * T32 = 8,192 B -> 823,296
constexpr uint32_t STAT_PKT_BYTES  = 2048u;

struct MmaLay { uint32_t in0, w, s16, s32, o16, o8, o32; };
FORCE_INLINE MmaLay make_mma_lay(uint32_t m_t, bool in0_bfp8) {
    if (in0_bfp8) return {0u, 425984u, 634880u, 659456u, 700416u, 741376u, 700416u};
    if (m_t <= 7u) return {0u, 524288u, 786432u, 811008u, 851968u, 876544u, 889600u};
    return {0u, 786432u, 995328u, 1003520u, 1003520u, 1028096u, 1028096u};
}

// Case B (FFN.2, MF_SINGLE col_w=1 -> max 5 cols/vcol):
//   - 1-pass (m_t <= 7): IN0 = 2*F_TP*T8 resident in L1 (487,424 B on TP=2; 243,712 B on TP=4)!
constexpr uint32_t MMB1_IN0 = 0;       // 487,424 B
constexpr uint32_t MMB1_W   = 487424;  // 208,896 -> 696,320
constexpr uint32_t MMB1_S16 = 696320;  //  20,480 -> 716,800
constexpr uint32_t MMB1_R16 = 716800;  //  20,480 -> 737,280
constexpr uint32_t MMB1_O16 = 737280;  //  20,480 -> 757,760 == AR_LOCAL_OFF!
//   - Streaming (m_t == 13):
constexpr uint32_t MMB_IN0  = 0;       // 278,528 B
constexpr uint32_t MMB_W    = 278528;  // 208,896 -> 487,424
constexpr uint32_t MMB_S16  = 487424;  //  20,480 -> 507,904
constexpr uint32_t MMB_R16  = 507904;  //  40,960 -> 548,864
constexpr uint32_t MMB_O16  = 548864;  //  40,960 -> 589,824

FORCE_INLINE uint32_t mmb_w_off(uint32_t m_t)   { return (m_t <= 7u) ? MMB1_W   : MMB_W; }
FORCE_INLINE uint32_t mmb_s16_off(uint32_t m_t) { return (m_t <= 7u) ? MMB1_S16 : MMB_S16; }
FORCE_INLINE uint32_t mmb_r16_off(uint32_t m_t) { return (m_t <= 7u) ? MMB1_R16 : MMB_R16; }
FORCE_INLINE uint32_t mmb_o16_off(uint32_t m_t) { return (m_t <= 7u) ? MMB1_O16 : MMB_O16; }

constexpr uint32_t NM_X32  = 0;
constexpr uint32_t NM_X16  = 49152;
constexpr uint32_t NM_S16  = 73728;
constexpr uint32_t NM_STAT = 131072;
constexpr uint32_t NM_PF   = 139264;
constexpr uint32_t NM_MR   = 147456;
constexpr uint32_t NM_O16  = 155648;
constexpr uint32_t NM_O32  = 180224;

constexpr uint32_t AT_Q   = 0;
constexpr uint32_t AT_K   = 32768;
constexpr uint32_t AT_V   = 208896;
constexpr uint32_t AT_MSK = 385024;
constexpr uint32_t AT_SC  = 548864;
constexpr uint32_t AT_M   = 589824;
constexpr uint32_t AT_MF  = 591872;
constexpr uint32_t AT_PF  = 595968;
constexpr uint32_t AT_O8  = 677888;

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

constexpr uint32_t CT_NOPS       = 0;
constexpr uint32_t CT_EPS        = 1;
constexpr uint32_t CT_INV_D      = 2;
constexpr uint32_t CT_VBASE_IMG  = 3;
constexpr uint32_t CT_BPATCH_OFF = 4;
constexpr uint32_t CT_BPOUT_OFF  = 5;
constexpr uint32_t CT_WPATCH_OFF = 6;
constexpr uint32_t CT_WPOUT_OFF  = 7;
constexpr uint32_t CT_MY_COORD   = 8;
constexpr uint32_t CT_ACC        = 9;

constexpr uint32_t R_X        = 0;
constexpr uint32_t R_Y        = 1;
constexpr uint32_t R_LIN      = 2;
constexpr uint32_t R_WFX      = 3;
constexpr uint32_t R_WF0Y     = 4;
constexpr uint32_t R_WF1Y     = 5;
constexpr uint32_t R_HUBX     = 6;
constexpr uint32_t R_HUBY     = 7;
constexpr uint32_t R_COLX     = 8;
constexpr uint32_t R_ROWY     = 9;
constexpr uint32_t R_ROWX0    = 10;
constexpr uint32_t R_ROWX1    = 11;
constexpr uint32_t R_GX0      = 12;
constexpr uint32_t R_GY0      = 13;
constexpr uint32_t R_GX1      = 14;
constexpr uint32_t R_GY1      = 15;
constexpr uint32_t R_NOCX0    = 16;
constexpr uint32_t R_NOCY0    = 28;
constexpr uint32_t R_CNT_BASE = 38;
constexpr uint32_t R_PEER_X   = 39;
constexpr uint32_t R_PEER_Y   = 40;
constexpr uint32_t R_FAB0     = 41;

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

}  // namespace lvv_tp
