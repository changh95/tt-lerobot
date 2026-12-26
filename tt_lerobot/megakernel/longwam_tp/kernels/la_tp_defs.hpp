// SPDX-License-Identifier: Apache-2.0
//
// Stage 4 (LW_ACTION_LOOP_TP) — Multi-Chip Tensor-Parallel (TP=2 & TP=4):
//   - Direct HUB0=Sender0 & HUB1=Sender1 (ZERO HUB<->Sender L1 hops on TP=2!)
//   - 192 KB bf16 L1-to-L1 AllReduce (2 pkts/core: 4096B + 2048B = 2x less traffic!)
//   - 1-Sync Hub RMS-Stat Expansion via CST_E0/E1/E2 (ZERO 3rd TRISC<->BRISC round-trip!)
//   - WP_TILES=16 on TP=2 (8 on TP=4) for full 17.4 KB DRAM bursts!
#pragma once
#include <cstdint>
#include "../../longwam/lw_common.hpp"

#ifndef LW_NCOL
#define LW_NCOL 11
#endif
#ifndef LW_TP_SIZE
#define LW_TP_SIZE 2
#endif

namespace la_tp {

constexpr uint32_t NCOL       = LW_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "LW_ACTION_LOOP_TP runs on 11x10 or 12x10");
constexpr uint32_t TP_SIZE    = LW_TP_SIZE;
static_assert(TP_SIZE == 2 || TP_SIZE == 4, "TP_SIZE must be 2 or 4");
constexpr uint32_t GRID_Y     = 10;
constexpr uint32_t NCORES     = NCOL * GRID_Y;

constexpr uint32_t WID_HUB0    = 96;   // also Fabric Sender k=0!
constexpr uint32_t WID_HUB1    = 97;   // also Fabric Sender k=1!
constexpr uint32_t WID_HUB2    = 98;
constexpr uint32_t WID_SENDER2 = 102;  // TP=4 Fabric Sender k=2 (-1, link 0)
constexpr uint32_t WID_SENDER3 = 103;  // TP=4 Fabric Sender k=3 (-1, link 1)
constexpr uint32_t WID_IDLE    = 0xFF;
constexpr uint32_t N_SENDERS   = TP_SIZE;

FORCE_INLINE uint32_t sender_k_of_wid(uint32_t wid) {
    if (wid == WID_HUB0) return 0u;
    if (wid == WID_HUB1) return 1u;
    if constexpr (TP_SIZE == 4u) {
        if (wid == WID_SENDER2) return 2u;
        if (wid == WID_SENDER3) return 3u;
    }
    return 0xFFu;
}

// 6 constant tiles in CB_CONST: [ONES, IDENT, ZERO, E0, E1, E2]
constexpr uint32_t LA_CST_E1 = 4;
constexpr uint32_t LA_CST_E2 = 5;
constexpr uint32_t LA_CST_N  = 6;

constexpr uint32_t A_L       = 30;
constexpr uint32_t A_MT      = 3;
constexpr uint32_t A_D       = 32;
constexpr uint32_t A_H       = 24;
constexpr uint32_t A_HD      = 4;
constexpr uint32_t A_ATT     = 96;
constexpr uint32_t A_F       = 128;

constexpr uint32_t H_TP      = A_H / TP_SIZE;       // 12 (TP=2), 6 (TP=4)
constexpr uint32_t ATT_TP    = A_ATT / TP_SIZE;     // 48 (TP=2), 24 (TP=4)
constexpr uint32_t F_TP      = A_F / TP_SIZE;       // 64 (TP=2), 32 (TP=4)
constexpr uint32_t S_H       = TP_SIZE;             // 2 (TP=2), 4 (TP=4)
constexpr uint32_t D_PC      = 4u / S_H;            // 2 (TP=2), 1 (TP=4)
constexpr uint32_t K_SLICE_O = ATT_TP / 3u;         // 16 (TP=2), 8 (TP=4)
constexpr uint32_t K_SLICE_F = F_TP / 2u;           // 32 (TP=2), 16 (TP=4)
constexpr uint32_t H_PER_HUB = H_TP / 3u;           // 4 (TP=2), 2 (TP=4)

constexpr uint32_t KV_VID    = 20;
constexpr uint32_t KV_MIX    = 23;
constexpr uint32_t KV_CTX    = 5;
constexpr uint32_t MAX_STEPS = 16;

// Full 16-tile (17.4 KB) DRAM weight bursts on TP=2; 8-tile on TP=4!
constexpr uint32_t WP_TILES     = (TP_SIZE == 4u) ? 8u : 16u;
constexpr uint32_t WP_BYTES     = WP_TILES * lw::T8;
constexpr uint32_t W_RING_PAGES = 128u / WP_TILES;
constexpr uint32_t W_TRID_DEPTH = 4;

constexpr uint32_t VS_SA_QKV_B = 0;
constexpr uint32_t VS_SA_NW    = 4;
constexpr uint32_t VS_SA_O_B   = 8;
constexpr uint32_t VS_N2_W     = 9;
constexpr uint32_t VS_N2_B     = 10;
constexpr uint32_t VS_CA_Q_B   = 11;
constexpr uint32_t VS_CA_NQ    = 12;
constexpr uint32_t VS_CA_O_B   = 16;
constexpr uint32_t VS_FF0_B    = 17;
constexpr uint32_t VS_FF2_B    = 19;
constexpr uint32_t VS_PER_L    = 20;
constexpr uint32_t VS_ENC_B    = A_L * VS_PER_L;
constexpr uint32_t VS_HEAD_B   = A_L * VS_PER_L + 1;
constexpr uint32_t VEC_SLOTS   = 608;
constexpr uint32_t VEC_BYTES   = VEC_SLOTS * 64;
constexpr uint32_t SM_SLOTS    = A_L * 6;
constexpr uint32_t SM_BYTES    = SM_SLOTS * 64;
constexpr uint32_t VECL1_BYTES = 51200;

constexpr uint32_t CB_W16    = 0;
constexpr uint32_t CB_S16    = 1;
constexpr uint32_t CB_PART   = 2;
constexpr uint32_t CB_STAT   = 3;
constexpr uint32_t CB_MR     = 4;
constexpr uint32_t CB_K      = 5;
constexpr uint32_t CB_V      = 6;
constexpr uint32_t CB_Q_PEER = 7;
constexpr uint32_t CB_O16    = 8;
constexpr uint32_t CB_O8     = 9;
constexpr uint32_t CB_O32    = 10;
constexpr uint32_t CB_Q      = 11;
constexpr uint32_t CB_SC     = 12;
constexpr uint32_t CB_M      = 13;
constexpr uint32_t CB_MF     = 14;
constexpr uint32_t CB_PF     = 15;
constexpr uint32_t CB_BIG    = 16;
constexpr uint32_t CB_W8     = 17;
constexpr uint32_t CB_XRES   = 18;
constexpr uint32_t CB_XT     = 19;
constexpr uint32_t CB_ACT    = 20;
constexpr uint32_t CB_ROPE   = 21;
constexpr uint32_t CB_MSK    = 22;
constexpr uint32_t CB_CONST  = 23;
constexpr uint32_t CB_CTRL   = 24;
constexpr uint32_t CB_VECL1  = 25;
constexpr uint32_t CB_SYNC   = 26;
constexpr uint32_t CB_ACT8   = 27;
constexpr uint32_t CB_AR     = 28;  // static bf16 AR sanctuary: local[3] + 2*(TP-1)*peer[3]!

constexpr uint32_t BIG_BYTES  = 7 * 69632;
constexpr uint32_t CTRL_BYTES = 128;
constexpr uint32_t STRIDE     = 16;
constexpr uint32_t WIDXY_OFF     = 32 * STRIDE;
constexpr uint32_t CTRL_SYNC_OFF = 768;
constexpr uint32_t SYNC_BYTES    = 1024;

constexpr uint32_t B_S16     = 0;
constexpr uint32_t B_MR_Q    = 16384;
constexpr uint32_t B_MR_K    = 40960;
constexpr uint32_t B_O32     = 53248;
constexpr uint32_t B_O16     = 77824;
constexpr uint32_t B_Q       = 102400;
constexpr uint32_t B_SC      = 126976;
constexpr uint32_t B_Q_PEER  = 139264;
constexpr uint32_t B_M       = 174080;
constexpr uint32_t B_MF      = 176128;
constexpr uint32_t B_PF      = 180224;
constexpr uint32_t B_PART    = 180224;
constexpr uint32_t B_CA_SQP  = 192512;
constexpr uint32_t B_NOISE   = 180224;
constexpr uint32_t B_K       = 274432;
constexpr uint32_t B_W16     = 274432;
constexpr uint32_t B_V       = 374528;

// HUB0 / HUB1 offsets inside CB_BIG (disjoint from SENDER_STAGE_OFF @ 131,072!):
constexpr uint32_t B_H_NORM       = 0;       // 6 * T32 = 24,576
constexpr uint32_t B_H_CAQ        = 24576;   // 3 * T32 = 12,288
constexpr uint32_t B_H_SAQ        = 36864;   // 3 * T32 = 12,288
constexpr uint32_t B_H_O32        = 49152;   // 6 * T32 = 24,576 -> 73,728
constexpr uint32_t B_H_STAT_LOC   = 73728;   // 1 * T32 =  4,096 -> 77,824
constexpr uint32_t B_H_STAT_PF    = 77824;   // 1 * T32 =  4,096 -> 81,920 (TRISC internal rstd_all!)
constexpr uint32_t B_H_STAT_PEER  = 81920;   // 2*(TP-1)*T32 <= 24,576 -> 106,496
constexpr uint32_t STAT_PKT_BYTES = 2048u;

// Fabric staging ring on ALL sender cores (HUB0, HUB1, & SENDER2/3 on TP=4): completely above HUB stat bufs!
constexpr uint32_t SENDER_STAGE_OFF = 131072u;  // 32,768 B ring + 512 B headers -> 164,352
constexpr uint32_t SENDER_STAT_OFF  = 167936u;  // 2,048 B stat staging (used by SENDER2/3 on TP=4)

// Dedicated static CB_AR layout (192 KB bf16 on TP=2; 104 KB bfp8 1-pkt/core on TP=4!):
constexpr bool ACT_AR_BFP8 = (TP_SIZE == 4u);
constexpr uint32_t AR_TILE_B = ACT_AR_BFP8 ? lw::T8 : lw::T16;
constexpr uint32_t AR_PEER_STRIDE = A_MT * AR_TILE_B;  // 6,144 B bf16 (TP=2) or 3,264 B bfp8 1-pkt (TP=4!)
FORCE_INLINE uint32_t ar_local_addr(uint32_t ar_base) { return ar_base; }
FORCE_INLINE uint32_t ar_peer_addr(uint32_t ar_base, uint32_t ar_slot) {
    return ar_base + AR_PEER_STRIDE + ar_slot * (TP_SIZE - 1u) * AR_PEER_STRIDE;
}

// Sync words (0..31)
constexpr uint32_t S_GO           = 0;
constexpr uint32_t S_ARR          = 1;
constexpr uint32_t S_BOOT         = 2;
constexpr uint32_t S_SRC_GO       = 3;
constexpr uint32_t S_SRC_MR       = 4;
constexpr uint32_t S_SRC_BC       = 5;
constexpr uint32_t S_STAT         = 6;
constexpr uint32_t S_MR_Q         = 7;
constexpr uint32_t S_MR_K         = 8;
constexpr uint32_t S_KV_ARR       = 9;
constexpr uint32_t S_CAQ_ARR      = 10;
constexpr uint32_t S_PART         = 11;
constexpr uint32_t S_GATH         = 12;
constexpr uint32_t S_XN_RDY       = 13;
constexpr uint32_t S_XN01_RDY     = 14;
constexpr uint32_t S_ACT_RDY      = 15;
constexpr uint32_t S_H_RDY        = 16;
constexpr uint32_t S_XT_RDY       = 17;
constexpr uint32_t S_AR_LOCAL_RDY = 18;
constexpr uint32_t S_AR_PROD      = 19;
constexpr uint32_t S_AR_CONS      = 20;
constexpr uint32_t S_AR_DONE      = 21;
constexpr uint32_t S_AR_GO        = 22;
constexpr uint32_t S_SRC_AR       = 23;
constexpr uint32_t S_TP_STAT_SEND = 24;
constexpr uint32_t S_TP_STAT_RDY  = 25;

constexpr uint32_t CT_EPS      = 0;
constexpr uint32_t CT_INV_D    = 1;
constexpr uint32_t CT_INV_A    = 2;
constexpr uint32_t CT_MY_COORD = 3;
constexpr uint32_t CT_ACC      = 4;

constexpr uint32_t R_X        = 0;
constexpr uint32_t R_Y        = 1;
constexpr uint32_t R_LIN      = 2;
constexpr uint32_t R_WID      = 3;
constexpr uint32_t R_GX0      = 4;
constexpr uint32_t R_GY0      = 5;
constexpr uint32_t R_GX1      = 6;
constexpr uint32_t R_GY1      = 7;
constexpr uint32_t R_W_OFF    = 8;
constexpr uint32_t R_W_PAGES  = 9;
constexpr uint32_t R_NOCY0    = 10;
constexpr uint32_t R_CNT_BASE = 20;
constexpr uint32_t R_PEER_X   = 21;
constexpr uint32_t R_PEER_Y   = 22;
constexpr uint32_t R_FAB0     = 23;

constexpr uint32_t C_CTRL    = 0;
constexpr uint32_t C_NOISE   = 1;
constexpr uint32_t C_OUT     = 2;
constexpr uint32_t C_KV_ALL  = 3;
constexpr uint32_t C_VV_ALL  = 4;
constexpr uint32_t C_KAC_ALL = 5;
constexpr uint32_t C_VAC_ALL = 6;
constexpr uint32_t C_STEPMOD = 7;
constexpr uint32_t C_VEC     = 8;
constexpr uint32_t C_WENC    = 9;
constexpr uint32_t C_WHEAD   = 10;
constexpr uint32_t C_ROPE    = 11;
constexpr uint32_t C_MSK     = 12;
constexpr uint32_t C_CONST   = 13;
constexpr uint32_t C_WIDXY   = 14;
constexpr uint32_t C_WE_ALL  = 15;

}  // namespace la_tp
