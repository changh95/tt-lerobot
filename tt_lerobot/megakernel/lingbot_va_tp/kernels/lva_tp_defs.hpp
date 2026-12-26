// SPDX-License-Identifier: Apache-2.0
//
// LingBot-VA Multi-Chip Tensor-Parallel (TP=2 1x2 & TP=4 1x4 Ring / 2x2 Hybrid) 30L Wan2.2-5B DiT definitions.
//
// Sharding across TP in {2, 4} Blackhole chips:
//   - Column-Parallel: QKV1 (0..D_TP-1 = Q+K, D_TP..2*D_TP-1 = V), Q2 (0..D_TP-1), FF1 (all 96 owners, F_TP cols)
//   - Head-Sharded Attention & KV Cache: 24/TP heads/chip (zero KV comm!), parallel pos||neg on Video (ATTN_CFG_LOOP=1),
//     8-way Split-K on Action!
//   - Row-Parallel: O1, O2 (N_KB_O=3 KBs), FF2 (N_KB_F_TP=14 or 7 KBs) -> Zero-DRAM L1-to-L1 Fabric AllReduce
//     across dedicated Row-9 senders (x=5..6 for TP=2, x=5..8 for TP=4) -> canonical fp32 residual CB_XRES!
//   - Exact Full-Width RMSNorm(3072) on Q1, K1, Q2 via 1-packet (2048 B) Hub RMS-stat exchange!
#pragma once
#include <cstdint>
#include "../../lingbot_va/kernels/lva_common.hpp"

#ifndef LVA_NCOL
#define LVA_NCOL 11
#endif
#ifndef LVA_TP_SIZE
#define LVA_TP_SIZE 2
#endif
#ifndef LVA_MT
#define LVA_MT 8
#endif
#ifndef LVA_B_CFG
#define LVA_B_CFG 2
#endif
#ifndef LVA_ACTION_MODE
#define LVA_ACTION_MODE 0
#endif
#ifndef LVA_KV_COMMIT
#define LVA_KV_COMMIT 0
#endif
#ifndef LVA_AR_FP32
#define LVA_AR_FP32 0
#endif

namespace lvd_tp {

constexpr uint32_t NCOL = LVA_NCOL;
constexpr uint32_t TP_SIZE = LVA_TP_SIZE;
static_assert(NCOL == 11 || NCOL == 12, "LingBot-VA TP runs on 11x10 or 12x10");
static_assert(TP_SIZE == 2 || TP_SIZE == 4, "LingBot-VA TP supports TP=2 and TP=4");

constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;
constexpr uint32_t HUB_LIN = HUB_Y * NCOL + HUB_X;
constexpr uint32_t HUB1_LIN = HUB_LIN - 1;

// Dedicated Row-9 Fabric Sender cores (completely disjoint from 96 owners, 8 reducers, & 2 hubs on 11x10 & 12x10!)
constexpr uint32_t N_SENDERS = (TP_SIZE == 2u) ? 2u : 4u;
constexpr uint32_t SENDER_Y = 9;
constexpr uint32_t SENDER_X[4] = {5u, 6u, 7u, 8u};

FORCE_INLINE uint32_t sender_k_of(uint32_t x, uint32_t y) {
    if (y != SENDER_Y) return 255u;
    for (uint32_t k = 0; k < N_SENDERS; ++k) {
        if (x == SENDER_X[k]) return k;
    }
    return 255u;
}

// Compile-time stage geometry
constexpr uint32_t MT = LVA_MT;                // 8 (vid B=2), 4 (vid B=1 hybrid), 1 (act B=1), 2 (act B=2)
constexpr uint32_t B_CFG = LVA_B_CFG;          // 2 or 1
constexpr uint32_t MT_S = MT / B_CFG;          // 4 (vid) or 1 (act)
constexpr uint32_t ACTION_MODE = LVA_ACTION_MODE;
constexpr uint32_t KV_COMMIT = LVA_KV_COMMIT;
constexpr uint32_t AR_FP32 = LVA_AR_FP32;
constexpr uint32_t KIN_T = ACTION_MODE ? 1u : 6u;

// Wan2.2-5B DiT exact TP-sharded tile constants
constexpr uint32_t D_T = 96;
constexpr uint32_t D_TP = D_T / TP_SIZE;               // 48 (TP=2) or 24 (TP=4)
constexpr uint32_t N_HEADS = 24;
constexpr uint32_t N_HEADS_TP = N_HEADS / TP_SIZE;     // 12 (TP=2) or 6 (TP=4)
constexpr uint32_t HD_T = 4;
constexpr uint32_t F_T = 448;
constexpr uint32_t F_TP = F_T / TP_SIZE;               // 224 (TP=2) or 112 (TP=4)
constexpr uint32_t N_LAYERS = 30;
constexpr uint32_t K_BLOCK = 16;
constexpr uint32_t K_BLOCK_O = (TP_SIZE == 4u) ? 8u : 16u;
constexpr uint32_t ACT_SLOTS = 3;
constexpr uint32_t W_SLOTS = 4;
constexpr uint32_t N_KB_D = D_T / K_BLOCK;             // 6
constexpr uint32_t N_KB_O = D_TP / K_BLOCK_O;          // 3 (for BOTH TP=2 & TP=4!)
constexpr uint32_t N_KB_F_TP = F_TP / K_BLOCK;         // 14 (TP=2) or 7 (TP=4)
constexpr uint32_t MAX_FF_COLS = (F_TP + D_T - 1u) / D_T;  // 3 (TP=2) or 2 (TP=4)

constexpr uint32_t N_REDUCERS = 8;
constexpr uint32_t RED_BASE = 96;
constexpr uint32_t OWN_PER_RED = 12;
constexpr uint32_t N_RED_TP = D_TP / OWN_PER_RED;      // 4 (TP=2) or 2 (TP=4)
constexpr uint32_t LVEC_N = 15;
constexpr uint32_t KV_CHUNK = 8;
constexpr uint32_t KV8_SLOT_T = 2 * KV_CHUNK * HD_T;   // 64 bfp8 tiles
constexpr uint32_t MAX_KV_TILES = 80;
constexpr uint32_t TXT_KV_TILES = 2;
constexpr uint32_t TXT_SLOT_T = 2 * TXT_KV_TILES * HD_T + TXT_KV_TILES;  // 18 tiles

// Parallel Attention geometry:
//   Video (ACTION_MODE=0): B_CFG * N_HEADS_TP disjoint 4-core rects (24 rects = 96 cores for TP=2 B=2 -> pos || neg!)
//   Action K_ATTN1:        B_CFG * N_HEADS_TP * ACT_SPLITS (TP=2: 8 splits for B=1 -> 96 cores, 4 splits for B=2 -> 96!)
//   Action K_ATTN2:        B_CFG * N_HEADS_TP (12 for B=1, 24 for B=2 on TP=2)
constexpr uint32_t ACT_SPLITS = ACTION_MODE ? ((B_CFG == 1u) ? 5u : 4u) : 1u;
constexpr uint32_t ATTN1_CORES = ACTION_MODE ? (B_CFG * N_HEADS_TP * ACT_SPLITS) : (B_CFG * N_HEADS_TP * MT_S);
constexpr uint32_t ATTN2_CORES = ACTION_MODE ? (B_CFG * N_HEADS_TP) : (B_CFG * N_HEADS_TP * MT_S);
constexpr uint32_t VID_ATTN_RECTS = B_CFG * N_HEADS_TP;  // 24 (TP=2 B=2), 12 (TP=2 B=1 / TP=4 B=2), 6 (TP=4 B=1)
constexpr uint32_t SPLIT_TILES = HD_T + 2;  // 6 fp32 tiles

// AllReduce payload sizing:
//   - TP=4 Video (MT=8, !AR_FP32): bfp8 4352-B packets (4 tiles/pkt -> 2 pkts/owner, 1.88x less wire traffic!)
//   - Otherwise: bf16/fp32 4096-B packets
constexpr bool AR_BFP8 = (TP_SIZE == 4u && MT == 8u && AR_FP32 == 0u);
constexpr uint32_t AR_TILE_BYTES = AR_BFP8 ? lva::T8 : (AR_FP32 ? lva::T32 : lva::T16);
constexpr uint32_t AR_PART_BYTES = MT * AR_TILE_BYTES;
constexpr uint32_t AR_PKT_BYTES = AR_BFP8 ? 4352u : ((AR_PART_BYTES < 4096u) ? AR_PART_BYTES : 4096u);
constexpr uint32_t AR_PKTS_PER_OWN = AR_PART_BYTES / AR_PKT_BYTES;
constexpr uint32_t AR_SLOT_BYTES = TP_SIZE * AR_PART_BYTES;
constexpr uint32_t AR_TOTAL_BYTES = 2u * AR_SLOT_BYTES;  // double-buffered ping-pong!
constexpr uint32_t STAT_PKT_BYTES = 2048u;               // Face 0 + Face 1 of compact fp32 stat tile!
constexpr uint32_t STAT_STAGE_OFF = 36864u;              // Sender L1 staging for 1-packet Hub RMS stat (disjoint from 8*4352+1024=35840B AR ring!)

// ------------------------------------------------------------------ CTRL_BUF layout (80 uint32 = 320 B)
constexpr uint32_t CTRL_BYTES = 320;
constexpr uint32_t CTRL_WORDS = 80;
constexpr uint32_t CTRL_NUM_STEPS = 0;
constexpr uint32_t CTRL_DO_PRED_KV = 1;
constexpr uint32_t CTRL_IS_FIRST = 2;
constexpr uint32_t CTRL_ACTIVE_KV = 3;
constexpr uint32_t CTRL_WRITE_SLOT = 4;
constexpr uint32_t CTRL_PRED_ACTIVE_KV = 5;
constexpr uint32_t CTRL_PRED_WRITE_SLOT = 6;
constexpr uint32_t CTRL_G_POS_BITS = 7;
constexpr uint32_t CTRL_G_NEG_BITS = 8;
constexpr uint32_t CTRL_DELTA0 = 10;
constexpr uint32_t CTRL_KV_BITS0 = 62;
constexpr uint32_t CTRL_PRED_KV_BITS0 = 67;

// ------------------------------------------------------------------ op sequence per pass
constexpr uint32_t OPS_PER_LAYER = 13;
constexpr uint32_t OP_L0 = 1;
constexpr uint32_t OP_NORM_OUT = OP_L0 + N_LAYERS * OPS_PER_LAYER;  // 391
constexpr uint32_t OP_OUT = OP_NORM_OUT + 1;                        // 392
constexpr uint32_t N_OPS_FULL = OP_OUT + 1;                         // 393
constexpr uint32_t N_OPS_KVONLY = OP_NORM_OUT;                      // 391

constexpr uint32_t K_NOP = 0;
constexpr uint32_t K_IN = 1;
constexpr uint32_t K_NORM = 2;
constexpr uint32_t K_QKV1 = 3;
constexpr uint32_t K_QK_ROPE = 4;
constexpr uint32_t K_ATTN1 = 5;
constexpr uint32_t K_O1 = 6;
constexpr uint32_t K_Q2 = 7;
constexpr uint32_t K_Q2_NORM = 8;
constexpr uint32_t K_ATTN2 = 9;
constexpr uint32_t K_O2 = 10;
constexpr uint32_t K_FF1 = 11;
constexpr uint32_t K_FF2 = 12;
constexpr uint32_t K_OUT = 13;
constexpr uint32_t K_REDUCE_L1 = 14;
constexpr uint32_t K_HUB_STAT = 15;

constexpr uint32_t NORM_1 = 0;
constexpr uint32_t NORM_2_PLAIN = 1;
constexpr uint32_t NORM_3 = 2;
constexpr uint32_t NORM_OUT = 3;

constexpr uint32_t STAT_LN = 0;
constexpr uint32_t STAT_RMS2 = 1;
constexpr uint32_t STAT_RMS1 = 2;

// ------------------------------------------------------------------ circular buffers (0..31)
constexpr uint32_t CB_W8 = 0;
constexpr uint32_t CB_W16 = 1;
constexpr uint32_t CB_S16 = 2;
constexpr uint32_t CB_S32 = 3;
constexpr uint32_t CB_X32 = 4;
constexpr uint32_t CB_STAT = 5;
constexpr uint32_t CB_Q = 6;
constexpr uint32_t CB_KV = 7;
constexpr uint32_t CB_PEER = 8;
constexpr uint32_t CB_PART = 9;
constexpr uint32_t CB_TMP = 10;
constexpr uint32_t CB_SS = 11;
constexpr uint32_t CB_M = 12;
constexpr uint32_t CB_OACC = 13;
constexpr uint32_t CB_OCUR = 14;
constexpr uint32_t CB_MACC = 15;
constexpr uint32_t CB_LACC = 16;
constexpr uint32_t CB_MCUR = 17;
constexpr uint32_t CB_CONST = 18;
constexpr uint32_t CB_SYNC = 19;
constexpr uint32_t CB_OPD = 20;
constexpr uint32_t CB_ARENA = 21;
constexpr uint32_t CB_ACT = 22;
constexpr uint32_t CB_XRES = 23;
constexpr uint32_t CB_XLOC = 24;
constexpr uint32_t CB_FF = 25;
constexpr uint32_t CB_QK = 26;
constexpr uint32_t CB_STAT_MC = 27;
constexpr uint32_t CB_O16 = 28;
constexpr uint32_t CB_O32 = 29;
constexpr uint32_t CB_SUM = 30;
constexpr uint32_t CB_O8 = 31;
constexpr uint32_t CB_KV8 = CB_W8;
constexpr uint32_t N_CBS = 32;

constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_LAYER = 1;
constexpr uint32_t OD_STEP = 2;
constexpr uint32_t OD_ARG0 = 3;
constexpr uint32_t OD_ARG1 = 4;
constexpr uint32_t OD_ARG2 = 5;
constexpr uint32_t OD_ARG3 = 6;
constexpr uint32_t OD_A = 7;
constexpr uint32_t OA_W = 0;
constexpr uint32_t OA_S16 = 1;
constexpr uint32_t OA_S32 = 2;
constexpr uint32_t OA_X32 = 3;
constexpr uint32_t OA_STAT = 4;
constexpr uint32_t OA_Q = 5;
constexpr uint32_t OA_KV = 6;
constexpr uint32_t OA_PEER = 7;
constexpr uint32_t OA_PART = 8;
constexpr uint32_t OA_TMP = 9;
constexpr uint32_t OA_SS = 10;
constexpr uint32_t OA_M = 11;
constexpr uint32_t OA_OACC = 12;
constexpr uint32_t OA_OCUR = 13;
constexpr uint32_t OA_MACC = 14;
constexpr uint32_t OA_LACC = 15;
constexpr uint32_t OA_MCUR = 16;
constexpr uint32_t OA_O16 = 17;
constexpr uint32_t OA_O32 = 18;
constexpr uint32_t OA_O8 = 19;
constexpr uint32_t OA_N = 20;
constexpr uint32_t OD_KVB = OD_A + OA_N;  // 27..31
constexpr uint32_t OD_N = OD_KVB + 5;     // 32

// ------------------------------------------------------------------ sync words (16 B stride)
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_GO = 0;
constexpr uint32_t S_ARR = 1;
constexpr uint32_t S_NCDONE = 2;
constexpr uint32_t S_OPK = 3;
constexpr uint32_t S_STAT = 4;
constexpr uint32_t S_PEER = 5;
constexpr uint32_t S_KB_PROD0 = 6;
constexpr uint32_t S_KB_PROD1 = 7;
constexpr uint32_t S_KB_READY0 = 8;
constexpr uint32_t S_KB_DONE0 = 9;
constexpr uint32_t S_H0_FREE = 10;
constexpr uint32_t S_SRC_GO = 11;
constexpr uint32_t S_SRC_KBR = 12;
constexpr uint32_t S_SRC_KBF = 13;
constexpr uint32_t S_CTRL_RDY = 14;
constexpr uint32_t S_KB_DONE1 = 15;
constexpr uint32_t S_KV_FREE = 16;
constexpr uint32_t S_KV_GO = 17;
constexpr uint32_t S_KV_RDY0 = 18;
constexpr uint32_t S_KB_PROD2 = 20;
constexpr uint32_t S_KB_DONE2 = 21;
constexpr uint32_t S_SRC_KV = 22;
constexpr uint32_t S_SPLIT_RDY = 23;
constexpr uint32_t S_KB_READY1 = 24;
constexpr uint32_t S_H1_FREE = 25;
constexpr uint32_t S_AR_OWN_RDY = 26;
constexpr uint32_t S_AR_PROD = 27;
constexpr uint32_t S_AR_CONS = 28;
constexpr uint32_t S_AR_DONE = 29;
constexpr uint32_t S_AR_GO = 30;
constexpr uint32_t S_SRC_ARGO = 31;
constexpr uint32_t S_STAT_AR = 32;
constexpr uint32_t S_STAT_AR_GO = 33;
constexpr uint32_t S_N_WORDS = 34;
constexpr uint32_t S_SHARE_OFF = S_N_WORDS * STRIDE;               // 544 B
constexpr uint32_t S_CTRL_OFF = (S_SHARE_OFF + 128u + 63u) & ~63u; // 704 B (64B-aligned!)
constexpr uint32_t SYNC_ALLOC = 1536;
static_assert((S_CTRL_OFF % 64u) == 0u && (S_CTRL_OFF + CTRL_BYTES) <= SYNC_ALLOC, "S_CTRL_OFF alignment");

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_EPS = 0;
constexpr uint32_t CT_INV_D = 1;
constexpr uint32_t CT_ARENA = 2;
constexpr uint32_t CT_MY_COORD = 3;
constexpr uint32_t CT_AR_OFF = 4;
constexpr uint32_t CT_B0 = 5;        // 5..8: West DRAM banks
constexpr uint32_t CT_B4 = 9;        // 9..12: East DRAM banks
constexpr uint32_t CT_ACC = 13;

constexpr uint32_t MY_COORD = get_compile_time_arg_val(CT_MY_COORD);
constexpr uint32_t AR_SANCTUARY_OFF = get_compile_time_arg_val(CT_AR_OFF);

// ------------------------------------------------------------------ per-core runtime args
constexpr uint32_t R_X = 0;
constexpr uint32_t R_Y = 1;
constexpr uint32_t R_LIN = 2;
constexpr uint32_t R_HUBX = 3;
constexpr uint32_t R_HUBY = 4;
constexpr uint32_t R_GX0 = 5;
constexpr uint32_t R_GY0 = 6;
constexpr uint32_t R_GX1 = 7;
constexpr uint32_t R_GY1 = 8;
constexpr uint32_t R_NOCY0 = 9;      // 9..18
constexpr uint32_t R_CNT_BASE = 19;  // persistent L1 epoch counters on Row-9 senders
constexpr uint32_t R_PEER_X = 20;    // peer sender NOC X
constexpr uint32_t R_PEER_Y = 21;    // peer sender NOC Y
constexpr uint32_t R_FAB0 = 22;      // EDM fabric connection args follow on sender cores!

// ------------------------------------------------------------------ common runtime args
constexpr uint32_t C_CTRL = 0;
constexpr uint32_t C_NOISE = 1;
constexpr uint32_t C_XT = 2;
constexpr uint32_t C_OUT = 3;
constexpr uint32_t C_Q_BUF = 4;
constexpr uint32_t C_K_CACHE = 5;
constexpr uint32_t C_V_CACHE = 6;
constexpr uint32_t C_KV_MASK = 7;
constexpr uint32_t C_K_TXT = 8;
constexpr uint32_t C_V_TXT = 9;
constexpr uint32_t C_TXT_MASK = 10;
constexpr uint32_t C_COS = 11;
constexpr uint32_t C_SIN = 12;
constexpr uint32_t C_MOD_TAB = 13;
constexpr uint32_t C_ACT_MASK = 14;
constexpr uint32_t C_LVEC = 15;
constexpr uint32_t C_WIN = 16;
constexpr uint32_t C_BIN = 17;
constexpr uint32_t C_WOUT = 18;
constexpr uint32_t C_BOUT = 19;
constexpr uint32_t C_CONST = 20;
constexpr uint32_t C_WL0 = 21;       // 21..50: 30 sharded bfp8 8-bank arenas
constexpr uint32_t C_NOCX0 = 51;     // 51..51+NCOL-1

// Exact 48/48 West/East owner partition & 4-bank-rotated region offsets inside each sharded WL[l] arena!
constexpr bool owner_is_west(uint32_t n) {
    const uint32_t x = n % NCOL;
    const uint32_t y = n / NCOL;
    if constexpr (NCOL == 11u) {
        return (x < 5u) || (x == 5u && y < 3u);
    }
    return x < 6u;
}
constexpr uint32_t region_quads(uint32_t n_lo, uint32_t n_hi) {
    uint32_t nw = 0u, ne = 0u;
    for (uint32_t n = n_lo; n < n_hi; ++n) {
        if (owner_is_west(n)) {
            ++nw;
        } else {
            ++ne;
        }
    }
    const uint32_t mx = (nw > ne) ? nw : ne;
    return (mx + 3u) >> 2;
}

constexpr uint32_t FF1_BASE_COLS = F_TP / D_T;              // 2 (TP=2) or 1 (TP=4)
constexpr uint32_t FF1_REM_N = F_TP - FF1_BASE_COLS * D_T;  // 32 (TP=2) or 16 (TP=4)
constexpr uint32_t QUADS_ALL = region_quads(0u, D_T);
constexpr uint32_t QUADS_QK = region_quads(0u, D_TP);
constexpr uint32_t QUADS_V = region_quads(D_TP, 2u * D_TP);
constexpr uint32_t QUADS_FF1_REM = region_quads(0u, FF1_REM_N);

constexpr uint32_t KB_ITEM_BYTES = K_BLOCK * lva::T8;      // 17,408 B
constexpr uint32_t KBO_ITEM_BYTES = K_BLOCK_O * lva::T8;   // 17,408 B (TP=2) or 8,704 B (TP=4)

constexpr uint32_t OFF_QKV1_QK = 0u;
constexpr uint32_t OFF_QKV1_V = OFF_QKV1_QK + N_KB_D * 2u * QUADS_QK * KB_ITEM_BYTES;
constexpr uint32_t OFF_O1 = OFF_QKV1_V + N_KB_D * 1u * QUADS_V * KB_ITEM_BYTES;
constexpr uint32_t OFF_Q2 = OFF_O1 + N_KB_O * 1u * QUADS_ALL * KBO_ITEM_BYTES;
constexpr uint32_t OFF_O2 = OFF_Q2 + N_KB_D * 1u * QUADS_QK * KB_ITEM_BYTES;
constexpr uint32_t OFF_FF1_BASE = OFF_O2 + N_KB_O * 1u * QUADS_ALL * KBO_ITEM_BYTES;
constexpr uint32_t OFF_FF1_REM = OFF_FF1_BASE + N_KB_D * FF1_BASE_COLS * QUADS_ALL * KB_ITEM_BYTES;
constexpr uint32_t OFF_FF2 = OFF_FF1_REM + N_KB_D * 1u * QUADS_FF1_REM * KB_ITEM_BYTES;

FORCE_INLINE uint32_t kv_page(uint32_t l, uint32_t cfg, uint32_t h, uint32_t kt, uint32_t d) {
    return ((((l * 2u + cfg) * N_HEADS_TP + h) * MAX_KV_TILES + kt) * HD_T) + d;
}
FORCE_INLINE uint32_t txt_kv_page(uint32_t l, uint32_t cfg, uint32_t h, uint32_t kt, uint32_t d) {
    return ((((l * 2u + cfg) * N_HEADS_TP + h) * TXT_KV_TILES + kt) * HD_T) + d;
}
FORCE_INLINE uint32_t qbuf_page(uint32_t cfg, uint32_t h, uint32_t r_local, uint32_t d) {
    return (((cfg * N_HEADS_TP + h) * MT_S + r_local) * HD_T) + d;
}
FORCE_INLINE uint32_t mod_page(uint32_t step, uint32_t layer_idx, uint32_t n) {
    return ((step * (N_LAYERS + 1u) + layer_idx) * D_T) + n;
}
FORCE_INLINE uint32_t lvec_page(uint32_t l, uint32_t n, uint32_t idx) {
    return ((l * D_T + n) * LVEC_N) + idx;
}
FORCE_INLINE uint32_t ff1_ncols_tp(uint32_t n) {
    constexpr uint32_t base = F_TP / D_T;
    constexpr uint32_t rem = F_TP - base * D_T;
    return (n < rem) ? (base + 1u) : base;
}
FORCE_INLINE uint32_t kv_code(const uint32_t* kv_bits, uint32_t kt) {
    return (kv_bits[kt >> 4] >> ((kt & 15u) << 1)) & 3u;
}

// 24 disjoint 4-core rectangles on 11x10 / 12x10 grid for Video 4-row KV all-gather (id = cfg * N_HEADS_TP + h!)
struct AttnHead {
    bool active;
    uint32_t id, rl;
    uint32_t x0, y0, x1, y1;
};

FORCE_INLINE AttnHead make_attn_head(uint32_t x, uint32_t y) {
    AttnHead a{};
    if (x < 11 && y < 4) {
        a = {true, x, y, x, 0, x, 3};
    } else if (x < 11 && y < 8) {
        a = {true, 11u + x, y - 4u, x, 4, x, 7};
    } else if (y == 8 && x < 4) {
        a = {true, 22u, x, 0, 8, 3, 8};
    } else if (y == 8 && x < 8) {
        a = {true, 23u, x - 4u, 4, 8, 7, 8};
    }
    if (a.id >= VID_ATTN_RECTS) a.active = false;
    return a;
}

struct Op {
    uint32_t kind, layer, sub_mode;
};

struct Lay {
    uint32_t w, s16, s32, x32, stat, q, kv, peer;
    uint32_t part, tmp, ss, m, oacc, ocur, macc, lacc, mcur, o16, o32, o8;
    uint32_t end;
};

constexpr uint32_t RED_STAT_OFF = 0;
constexpr uint32_t RED_O32_OFF = OWN_PER_RED * lva::T32;                     // 48 KB
constexpr uint32_t HUB_STAT_OFF = 0;                                          // 32 KB (8 reducers)
constexpr uint32_t HUB_SUM_OFF = N_REDUCERS * lva::T32;                       // 32 KB -> 36 KB
constexpr uint32_t HUB_O32_OFF = (N_REDUCERS + 1u) * lva::T32;                // 36 KB -> 36 + 8*MT KB
constexpr uint32_t HUB_PEER_STAT_OFF = (N_REDUCERS + 1u + 2u * MT) * lva::T32; // double-buffered 2*TP_SIZE fp32 tiles!

#if !defined(COMPILE_FOR_TRISC)
LVA_OS Op describe(uint32_t op) {
    Op o{};
    if (op == 0) {
        o.kind = K_IN;
    } else if (op < OP_NORM_OUT) {
        o.layer = (op - OP_L0) / OPS_PER_LAYER;
        const uint32_t sub = (op - OP_L0) % OPS_PER_LAYER;
        switch (sub) {
            case 0: o.kind = K_NORM; o.sub_mode = NORM_1; break;
            case 1: o.kind = K_QKV1; break;
            case 2: o.kind = K_QK_ROPE; break;
            case 3: o.kind = K_ATTN1; break;
            case 4: o.kind = K_O1; break;
            case 5: o.kind = K_NORM; o.sub_mode = NORM_2_PLAIN; break;
            case 6: o.kind = K_Q2; break;
            case 7: o.kind = K_Q2_NORM; break;
            case 8: o.kind = K_ATTN2; break;
            case 9: o.kind = K_O2; break;
            case 10: o.kind = K_NORM; o.sub_mode = NORM_3; break;
            case 11: o.kind = K_FF1; break;
            case 12: o.kind = K_FF2; break;
            default: o.kind = K_NOP; break;
        }
    } else if (op == OP_NORM_OUT) {
        o.kind = K_NORM;
        o.layer = N_LAYERS;
        o.sub_mode = NORM_OUT;
    } else {
        o.kind = K_OUT;
        o.layer = N_LAYERS;
    }
    return o;
}

// Note: ALL op layouts fit strictly below AR_SANCTUARY_OFF so peer AllReduce writes NEVER collide with arena scratch!
LVA_OS Lay layout(const Op& o) {
    Lay y{};
    uint32_t a = 0;
    auto take = [&](uint32_t bytes) {
        const uint32_t r = a;
        a += (bytes + 63u) & ~63u;
        return r;
    };
    switch (o.kind) {
        case K_IN: {
            constexpr uint32_t x32_t = (MT_S * KIN_T > 2 * MT_S) ? (MT_S * KIN_T) : (2 * MT_S);
            y.x32 = take(x32_t * lva::T32);
            y.w = take(KIN_T * lva::T16);
            y.s16 = take(1 * lva::T16);
            y.o32 = take(MT * lva::T32);
            break;
        }
        case K_NORM:
            y.s16 = take(1 * lva::T16);
            break;
        case K_QKV1:
            y.w = take(W_SLOTS * K_BLOCK * lva::T8);
            y.s16 = take(2 * lva::T16);
            y.part = take((MT <= 2 ? 2 * MT : 2 * 2 * MT) * lva::T32);
            y.o8 = take(MT * lva::T8);
            y.o32 = take(MT * lva::T32);
            break;
        case K_QK_ROPE:
            y.s16 = take((2 + 2 * MT_S) * lva::T16);
            y.ss = take(2 * MT * lva::T16);
            y.peer = take(2 * MT * lva::T16);
            y.o16 = take(2 * MT * lva::T16);
            y.o8 = take(MT * lva::T8);
            break;
        case K_ATTN1:
            y.q = take(HD_T * lva::T16);
            y.kv = take(2 * KV8_SLOT_T * lva::T8);
            y.ss = take(KV_CHUNK * lva::T16);
            y.m = take(1 * lva::T16);
            y.oacc = take(2 * HD_T * lva::T32);
            y.macc = take(2 * lva::T32);
            y.lacc = take(2 * lva::T32);
            y.mcur = take(4 * lva::T32);
            y.o8 = take(HD_T * lva::T8);
            if constexpr (ACTION_MODE != 0 && ACT_SPLITS > 1) {
                y.o32 = take(SPLIT_TILES * lva::T32);
                y.s32 = take((ACT_SPLITS - 1u) * SPLIT_TILES * lva::T32);
            }
            break;
        case K_O1:
        case K_O2:
        case K_FF2:
            y.w = take(W_SLOTS * K_BLOCK * lva::T8);
            y.s16 = take(2 * lva::T16);
            y.part = take(2 * MT * lva::T32);  // CB_SUM [x_new, x_new^2]
            y.o32 = take(MT * lva::T32);       // compact LN stat -> reducer
            break;
        case K_Q2:
            y.w = take(W_SLOTS * K_BLOCK * lva::T8);
            y.s16 = take(1 * lva::T16);
            y.o32 = take(MT * lva::T32);
            break;
        case K_Q2_NORM:
            y.s16 = take(1 * lva::T16);
            y.o16 = take(MT * lva::T16);
            break;
        case K_ATTN2:
            y.q = take(HD_T * lva::T16);
            y.kv = take(TXT_SLOT_T * lva::T16);
            y.ss = take(TXT_KV_TILES * lva::T16);
            y.m = take(1 * lva::T16);
            y.ocur = take(HD_T * lva::T32);
            y.mcur = take(2 * lva::T32);
            y.o8 = take(HD_T * lva::T8);
            break;
        case K_FF1:
            y.w = take(W_SLOTS * K_BLOCK * lva::T8);
            y.s16 = take(MAX_FF_COLS * lva::T16);
            y.part = take((MT == 1 ? 1u : (MT > 2 ? MAX_FF_COLS * MT : 2 * MAX_FF_COLS * MT)) * lva::T32);
            break;
        case K_OUT:
            y.w = take(2 * K_BLOCK * lva::T16);
            y.s16 = take(2 * lva::T16);
            y.s32 = take(MT_S * lva::T32);
            y.tmp = take(MT * lva::T32);
            y.o32 = take(MT_S * lva::T32);
            break;
        default: break;
    }
    y.end = a;
    return y;
}
#endif

}  // namespace lvd_tp
