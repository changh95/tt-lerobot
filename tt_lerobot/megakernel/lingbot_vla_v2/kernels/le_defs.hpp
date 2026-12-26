// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (LBV2_EXPERT) persistent megakernel — 36L Qwen2 Sparse-MoE AdaRMS Action Expert x runtime N=1..16 Euler!
//   - 96 workers in 12 Disjoint 8-Core 1D-Line Groups (g = 0..11, lane c = 0..7, bank = c -> 100% 8-bank balanced!)
//       * g = 0..7: (x=c, y=g) horizontal 8-core lines; g=0 = 8 Residual Owners (3 cols/core, permanent fp32 CB_XRES!)
//       * g = 8:    (x=c, y=8) horizontal 8-core line (K_suf d=0,1 + MoE group 8)
//       * g = 9:    (x=8, y=c) vertical 8-core line   (K_suf d=2,3 + MoE group 9)
//       * g = 10:   (x=9, y=c) vertical 8-core line   (V_suf d=0,1 + MoE group 10)
//       * g = 11:   (x=10,y=c) vertical 8-core line   (V_suf d=2,3 + Shared Expert + MoE group 11)
//   - HUB0 (NCOL-1, 9) = wid 96: AdaRMS hub, exact fp32 Router Top-4 (sigmoid + e_bias + norm * 4.0), K_OUT, fp32 Euler!
//   - Dynamic active-expert skipping inside Metal trace (NCRISC skips inactive experts' DRAM reads completely!)
#pragma once
#include <cstdint>
#include "lbv2_common.hpp"

#ifndef LBV2_NCOL
#define LBV2_NCOL 11
#endif

namespace le {

constexpr uint32_t NCOL = LBV2_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "LBV2_EXPERT runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;

constexpr uint32_t WID_HUB0 = 96;
constexpr uint32_t WID_IDLE = 0xFF;

// ------------------------------------------------------------------ Action Expert constants (tiles, RT = 2)
constexpr uint32_t RT = 2;          // 64 rows (row 0 = state, rows 1..50 = 50 actions, 51..63 = pad)
constexpr uint32_t SUF_LEN = 51;    // valid suffix tokens (0..50)
constexpr uint32_t E_D = 24;        // hidden 768 / 32
constexpr uint32_t E_COLS = 3;      // 24 / 8 lanes = 3 hidden col tiles per lane c!
constexpr uint32_t E_HQ = 32;       // 32 Q heads
constexpr uint32_t E_HKV = 8;       // 8 KV heads (GQA 4:1)
constexpr uint32_t E_GQA = 4;
constexpr uint32_t E_HD = 4;        // head_dim 128 / 32
constexpr uint32_t E_NQ = 128;      // 32 * 4
constexpr uint32_t E_NKV = 32;      // 8 * 4
constexpr uint32_t E_L = 36;        // 36 layers
constexpr uint32_t ACT_T = 2;       // 55 -> 64 = 2 tiles
constexpr uint32_t MAX_STEPS = 16;

// Sparse MoE constants
constexpr uint32_t MOE_E = 32;      // 32 routed experts
constexpr uint32_t MOE_TOPK = 4;
constexpr uint32_t MOE_I = 16;      // 512 / 32 (2 pairs per lane c)
constexpr uint32_t SH_I = 24;       // 704 -> 768 / 32 (3 pairs per lane c)
constexpr uint32_t EXP_SHARED = 32; // sentinel ID for shared expert

// Continuous bfp8 weight ring (8-bank balanced: bank = c!)
constexpr uint32_t WP_TILES = 8;
constexpr uint32_t WP_BYTES = WP_TILES * lbv2::T8;        // 8,704 B
constexpr uint32_t W_RING_PAGES = 20;                     // 160 bfp8 tiles = 174,080 B
constexpr uint32_t W_RING_TILES = W_RING_PAGES * WP_TILES;
constexpr uint32_t W_TRID_DEPTH = 8;

// Weight pages per core per op:
constexpr uint32_t PAGES_QKV = 6;       // 24 K * 2 N / 8 = 6 pages (ct=2, 4 K/page)
constexpr uint32_t PAGES_O = 6;         // 16 K * 3 N / 8 = 6 pages (ct=1, 8 K/page)
constexpr uint32_t PAGES_MOE_GU = 12;   // 2 pairs * 24 K * 2 / 8 = 12 pages
constexpr uint32_t PAGES_MOE_DN = 6;    // 3 cols * 16 K / 8 = 6 pages
constexpr uint32_t PAGES_MOE_EXP = 18;  // 12 + 6 = 18 pages = 156,672 B per expert per bank!
constexpr uint32_t PAGES_SH_GU = 18;    // 3 pairs * 24 K * 2 / 8 = 18 pages
constexpr uint32_t PAGES_SH_DN = 9;     // 3 cols * 24 K / 8 = 9 pages
constexpr uint32_t PAGES_SH_EXP = 27;   // 18 + 9 = 27 pages = 235,008 B per bank!

// Compact 1-row (64 B = 32 bf16) VEC & AdaRMS L1 layout inside CB_VECL1 (36,864 B = 36 KiB)
constexpr uint32_t BQKV_SLOTS = E_L * 2;               // 72 vectors = 4,608 B (all 96 workers!)
constexpr uint32_t BQKV_BYTES = BQKV_SLOTS * 64;       // 4,608 B
constexpr uint32_t B0_SLOTS = 9;                       // b_state(3), b_act_in(3), b_mlp_out(3) = 576 B (Group 0)
constexpr uint32_t B0_BYTES = 1024;                    // padded to 1 KB
constexpr uint32_t ADA_SLOTS = E_L * 4 * E_COLS + 3;   // 432 + 3 (b_mlp_in_time) = 435 vectors = 27,840 B (Group 0!)
constexpr uint32_t ADA_BYTES = ADA_SLOTS * 64;         // 27,840 B
constexpr uint32_t VEC_OFF_B0 = BQKV_BYTES;            // 4,608
constexpr uint32_t VEC_OFF_ADA = BQKV_BYTES + B0_BYTES; // 5,632
constexpr uint32_t VECL1_BYTES = 36864;                // 36 KiB (>= 5632 + 27840 = 33472)

// Router broadcast package (multicast from HUB0 -> all 96 workers):
//   Header: 192 B (48 uint32: [0]=n_active, [1..32]=active_ids[0..31], pad)
//   Weights: 32 * 64 * 2 B = 4,096 B (bf16 routing weights w[k][0..63] for active_ids[k]!)
//   Total = 4,288 B (multiple of 64 B)!
constexpr uint32_t RTR_HDR_BYTES = 192;
constexpr uint32_t RTR_WT_BYTES = MOE_E * 64 * 2;      // 4,096 B
constexpr uint32_t RTR_PKG_BYTES = RTR_HDR_BYTES + RTR_WT_BYTES;  // 4,288 B

// ------------------------------------------------------------------ Circular Buffers (0..31)
// Dynamic / re-pointed CBs (0..18, point into CB_BIG):
constexpr uint32_t CB_W16     = 0;   // bf16 (BRISC->TRISC: W_state, W_act_in, W_mlpin, W_mlpout, W_act_out, W_router)
constexpr uint32_t CB_S16     = 1;   // bf16 (BRISC->TRISC: zero-init row-0 staging for CST_E0!)
constexpr uint32_t CB_PART    = 2;   // fp32 UnpackToDestFp32 (BRISC->TRISC: O_proj / MoE partials & K_IN masks)
constexpr uint32_t CB_STAT    = 3;   // fp32 Default FPU (BRISC->TRISC: HUB0 16-tile sum_sq gather)
constexpr uint32_t CB_MR      = 4;   // fp32 UnpackToDestFp32 (BRISC->TRISC: HUB0 rstd[2], boot NOISE[4], M_ACT_OUT[4])
constexpr uint32_t CB_KV      = 5;   // bfp8 (BRISC->TRISC: FlashAttn K_cat|V_cat, O_proj CTX, MoE H_e)
constexpr uint32_t CB_Q_PEER  = 6;   // bf16 (BRISC->TRISC: peer Q/K half, HUB0 x_t/state, HUB0 e_bias)
constexpr uint32_t CB_RWT     = 7;   // bf16 (BRISC->TRISC: per-expert col-0 routing weight [2 tiles])
constexpr uint32_t CB_O16     = 8;   // bf16 (TRISC->BRISC)
constexpr uint32_t CB_O8      = 9;   // bfp8 (TRISC->BRISC)
constexpr uint32_t CB_O32     = 10;  // fp32 (TRISC->BRISC)
constexpr uint32_t CB_Q       = 11;  // bfp8 (TRISC->TRISC: roped Q[8] for FlashAttn)
constexpr uint32_t CB_Q16     = 12;  // bf16 (TRISC->TRISC: local raw Q/K[4], MoE Y_e[6], FlashAttn OP)
constexpr uint32_t CB_SS      = 13;  // bf16 (TRISC->TRISC: attn scores / P)
constexpr uint32_t CB_M       = 14;  // bf16 (TRISC->TRISC: attn chunk max)
constexpr uint32_t CB_PL      = 15;  // fp32 UnpackToDestFp32 (TRISC->TRISC: attn chunk l)
constexpr uint32_t CB_D       = 16;  // bf16 (TRISC->TRISC: attn merge weights)
constexpr uint32_t CB_PF      = 17;  // fp32 UnpackToDestFp32 (TRISC->TRISC: MoE accumulator[6])
constexpr uint32_t CB_SCR     = 18;  // fp32 Default FPU (TRISC->TRISC: scratch)
// Static permanent CBs (19..30):
constexpr uint32_t CB_BIG     = 19;  // raw 425,984 B (416 KiB) scratch container
constexpr uint32_t CB_W8      = 20;  // bfp8 160 tiles (174,080 B): continuous depth-8 weight ring (NCRISC->TRISC)
constexpr uint32_t CB_XN      = 21;  // bf16 48 tiles (98,304 B): HUB0-multicast normalized x [2, 24]
constexpr uint32_t CB_XRES    = 22;  // fp32 6 tiles UnpackToDestFp32: Group 0 residual / HUB0 Euler x_t[0..3]
constexpr uint32_t CB_STEMB   = 23;  // fp32 3 tiles UnpackToDestFp32: Group 0 resident row-0 state_emb
constexpr uint32_t CB_ROPE    = 24;  // bf16 16 tiles: resident [cos_e(8) | sin_e(8)]
constexpr uint32_t CB_MSK     = 25;  // bf16 (2*(PT+2)) tiles: resident [pmask | smask]
constexpr uint32_t CB_CONST   = 26;  // bf16 4 tiles: resident [ONES, IDENT, ZERO, E0]
constexpr uint32_t CB_VECL1   = 27;  // raw 36,864 B: resident b_qkv + b0 + per-step AdaRMS
constexpr uint32_t CB_CTRL    = 28;  // raw 64 B: [num_steps, dt_bits]
constexpr uint32_t CB_META    = 29;  // raw 64 B: per-layer MoE meta [n_my, is_sh0, is_sh1, is_sh2]
constexpr uint32_t CB_SYNC    = 30;  // raw 4,096 B: sync words + wid_xy + flag arrays
constexpr uint32_t N_CBS      = 31;

constexpr uint32_t BIG_BYTES  = 630784;  // 616 KiB (100% disjoint ATTN, CTX, PART_O, PART_M, & KIN_MSK!)
constexpr uint32_t CTRL_BYTES = 64;
constexpr uint32_t META_BYTES = 64;

// ------------------------------------------------------------------ Offsets inside CB_BIG (630,784 B)
// Shared worker layout (zero overlap within any active phase!):
constexpr uint32_t B_S16      = 0;        // 6 * 2048 = 12,288 (PERMANENTLY zeroed rows 1..31 at boot!)
constexpr uint32_t B_RTR_PKG  = 12288;    // 4,288 B -> padded to 4,608 (12288..16896)
constexpr uint32_t B_MR       = 16896;    // 4 * 4096 = 16,384 (rstd[2] / HUB0 NOISE[4])
constexpr uint32_t B_O32      = 33280;    // 6 * 4096 = 24,576 (O_proj / MoE partial out / sum_sq[2])
constexpr uint32_t B_O16      = 57856;    // 6 * 2048 = 12,288 (Q/K raw out / XN slice out / K_IN out)
constexpr uint32_t B_O8       = 70144;    // 8 * 1088 = 8,704  (FlashAttn CTX[8] / K_suf[8] / H_e[6]) -> pad to 79,360
constexpr uint32_t B_RWT      = 79360;    // 2 * 2048 = 4,096  (col-0 routing weights for current expert)
constexpr uint32_t B_YE       = 83456;    // 6 * 2048 = 12,288 (MoE Y_e[6] bf16)
constexpr uint32_t B_MOE_ACC  = 95744;    // 6 * 4096 = 24,576 (MoE fp32 accumulator[6])
constexpr uint32_t B_Q16      = 120320;   // 4 * 2048 = 8,192  (local Q/K d=0,1[4])
constexpr uint32_t B_Q_PEER   = 128512;   // 4 * 2048 = 8,192  (peer Q/K d=2,3[4] / x_t[4])
constexpr uint32_t B_Q8       = 136704;   // 8 * 1088 = 8,704  (roped Q[8] bfp8) -> pad to 145,920
// End of common header: 145,920 B. Remaining 484,864 B (145,920..630,784) reused cleanly by disjoint phases:
//   Phase K_IN (Group 0 only, runs BEFORE layer 0 of each step s):
constexpr uint32_t B_KIN_W    = 145920;   // 72 * 2048 = 147,456 (W_state[6], W_actin[6], W_mlpin[72], W_mlpout[72] -> 293,376)
//   Phase ATTN (g=0..7):
constexpr uint32_t B_ATT_KV   = 145920;   // up to 144 * 1088 = 156,672 -> pad 303,104
constexpr uint32_t B_ATT_SS   = 303104;   // 16 * 2048 = 32,768 -> 335,872
constexpr uint32_t B_ATT_PL   = 335872;   // 6 * 4096  = 24,576 -> 360,448
constexpr uint32_t B_ATT_OP   = 360448;   // 24 * 2048 = 49,152 -> 409,600
constexpr uint32_t B_ATT_M    = B_YE;     // 6 * 2048  = 12,288 (83,456..95,744, unused in ATTN!)
constexpr uint32_t B_ATT_D    = B_MOE_ACC;// 6 * 2048  = 12,288 (95,744..108,032, unused in ATTN!)
//   Phase O_PROJ & MoE (100% disjoint from ATTN, CTX, & permanent KIN_MSK!):
constexpr uint32_t B_HE0      = 145920;   // 48 * 1088 = 52,224 -> pad 198,656 (g=0: 32 * 1088 = 34,816 -> 180,736)
constexpr uint32_t B_HE1      = 198656;   // 48 * 1088 = 52,224 -> pad 251,392 (g=0: 180,736..215,552 < B_PART_M!)
constexpr uint32_t B_CTX      = 409600;   // 32 * 1088 = 34,816 (409,600..444,416, disjoint from B_ATT_*!)
constexpr uint32_t B_PART_O   = 445440;   // 42 * 4096 = 172,032 (445,440..617,472, disjoint from B_ATT_* & B_CTX!)
constexpr uint32_t B_PART_M   = 253952;   // 66 * 4096 = 270,336 (253,952..524,288, disjoint from B_HE0/1 & B_KIN_MSK!)
//   Permanent boot-loaded Group 0 K_IN masks (NEVER overwritten across all steps s=0..15!):
constexpr uint32_t B_KIN_MSK  = 618496;   // 3 * 4096 = 12,288 (618,496..630,784 == BIG_BYTES!)

// HUB0-specific offsets inside CB_BIG (HUB0 never runs ATTN/O_proj/MoE!):
constexpr uint32_t B_H_STAT   = 145920;   // 16 * 4096 = 65,536 (8 cores x 2 row tiles sum_sq -> 211,456)
constexpr uint32_t B_H_WOUT   = 211456;   // 48 * 2048 = 98,304 (resident W_act_out -> 309,760)
constexpr uint32_t B_H_AMASK  = 309760;   // 4 * 4096  = 16,384 (resident M_ACT_OUT -> 326,144)
constexpr uint32_t B_H_BOUT   = 326144;   // 2 * 2048  = 4,096  (resident b_act_out -> 330,240)
constexpr uint32_t B_H_WRTR   = 330240;   // 24 * 2048 = 49,152 (per-layer W_router -> 379,392)
constexpr uint32_t B_H_RO32   = 379392;   // 2 * 4096  = 8,192  (router sigmoid scores[0..1] -> 387,584)
constexpr uint32_t B_H_STATE  = 399872;   // 2 * 2048  = 4,096  (boot state[2] -> 403,968, disjoint from Group 0 K_IN!)

// ------------------------------------------------------------------ Sync words & flag arrays inside CB_SYNC (4,096 B)
constexpr uint32_t STRIDE        = 16;
constexpr uint32_t S_GO          = 0;
constexpr uint32_t S_BOOT        = 1;
constexpr uint32_t S_SRC_GO      = 2;
constexpr uint32_t S_SRC_BC      = 3;
constexpr uint32_t S_SRC_U       = 4;
constexpr uint32_t S_SRC_MR      = 5;
constexpr uint32_t S_MR          = 6;   // Group 0: rstd ready from HUB0
constexpr uint32_t S_XN_RDY      = 7;   // All 96 workers: CB_XN ready from HUB0
constexpr uint32_t S_RTR_RDY     = 8;   // All 96 workers: B_RTR_PKG ready from HUB0
constexpr uint32_t S_XT_RDY      = 9;   // Group 0: x_t / state ready from HUB0
constexpr uint32_t S_CTX_RDY     = 10;  // g=0..7: row CTX ready from x=0
constexpr uint32_t S_HE_RDY      = 11;  // g=0..11: group H_e ready from lane 0
constexpr uint32_t S_MOE_RDY     = 12;  // BRISC -> local NCRISC: dynamic expert list ready!
constexpr uint32_t S_MOE_N       = 13;  // n_my (0..3)
constexpr uint32_t S_MOE_E0      = 14;  // 14, 15, 16: my_exp[0..2]
constexpr uint32_t S_KIN_XN      = 17;  // Group 0: K_IN intermediate CB_XN ready from HUB0
constexpr uint32_t S_SRC_HE      = 18;
constexpr uint32_t S_SRC_CTX     = 19;
constexpr uint32_t S_SRC_RTR     = 20;

// Tables & 16B-aligned per-sender flag arrays inside CB_SYNC (4,096 B):
constexpr uint32_t WIDXY_OFF     = 512;   // 512..768: 256 B wid->noc_xy
constexpr uint32_t CTRL_SYNC_OFF = 768;   // 768..832: 64 B ctrl from NCRISC
constexpr uint32_t F_STAT_OFF    = 832;   // 8 * 16 = 128 B (HUB0: 8 Group-0 stat arrivals)
constexpr uint32_t F_GATH_OFF    = 960;   // 8 * 16 = 128 B (HUB0: 8 Group-0 XN arrivals)
constexpr uint32_t F_PART_O_OFF  = 1088;  // 7 * 16 = 112 B (Group 0: 7 O_proj partials)
constexpr uint32_t F_PART_M_OFF  = 1200;  // 11 * 16 = 176 B (Group 0: 11 MoE partials)
constexpr uint32_t F_QK_OFF      = 1376;  // 1 * 16 = 16 B  (Q/K leader: peer half arrival)
constexpr uint32_t F_KVPRE_OFF   = 1392;  // 4 * 16 = 64 B  (Q-leader: 3 peer K/V prefix arrivals)
constexpr uint32_t F_KVSUF_OFF   = 1456;  // 3 * 16 = 48 B  (Q-leader: K_suf(0), V0(1), V1(2) arrivals)
constexpr uint32_t F_CTXG_OFF    = 1504;  // 4 * 16 = 64 B  (row x=0: 3 Q-leader CTX arrivals)
constexpr uint32_t F_HEG_OFF     = 1568;  // 8 * 16 = 128 B (group lane 0: 7 peer H_e arrivals)
constexpr uint32_t SYNC_BYTES    = 2048;

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_PT      = 0;   // prefix row tiles (10, 12, 16)
constexpr uint32_t CT_MAX_PT  = 1;   // max PT across buckets (stride in K_ALL/V_ALL)
constexpr uint32_t CT_EPS_E   = 2;   // f32_bits(1e-6)
constexpr uint32_t CT_INV_ED  = 3;   // f32_bits(1.0 / 768.0)
constexpr uint32_t CT_ACC     = 4;

// ------------------------------------------------------------------ Per-core runtime args
constexpr uint32_t R_X        = 0;
constexpr uint32_t R_Y        = 1;
constexpr uint32_t R_LIN      = 2;
constexpr uint32_t R_WID      = 3;   // 0..95 worker (g=wid/8, c=wid%8), 96 HUB0, 0xFF spare
constexpr uint32_t R_GX0      = 4;
constexpr uint32_t R_GY0      = 5;
constexpr uint32_t R_GX1      = 6;
constexpr uint32_t R_GY1      = 7;
constexpr uint32_t R_ATTN_OFF = 8;   // byte offset in bank c of C_WATTN
constexpr uint32_t R_NOCX0    = 9;
constexpr uint32_t R_NOCY0    = 9 + NCOL;
constexpr uint32_t R_N        = 9 + NCOL + GRID_Y;

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_CTRL     = 0;   // uint32 [1, 16] ROW_MAJOR (64 B: [0]=num_steps, [1]=dt_bits)
constexpr uint32_t C_STATE    = 1;   // bf16 [32, 64] TILE (row 0 = canonical 55-D state)
constexpr uint32_t C_NOISE    = 2;   // fp32 [64, 64] TILE (rows 1..50 = noise, rest 0)
constexpr uint32_t C_OUT      = 3;   // fp32 [64, 64] TILE (rows 1..50 = denoised canonical actions)
constexpr uint32_t C_K_ALL    = 4;   // bfp8 [36 * MAX_PT * 32, 1024] TILE (from LBV2_PREFIX)
constexpr uint32_t C_V_ALL    = 5;   // bfp8 [36 * MAX_PT * 32, 1024] TILE (from LBV2_PREFIX)
constexpr uint32_t C_PMASK    = 6;   // bf16 [64, PT * 32] TILE
constexpr uint32_t C_SMASK    = 7;   // bf16 [64, 64] TILE
constexpr uint32_t C_COS_E    = 8;   // bf16 [64, 128] TILE
constexpr uint32_t C_SIN_E    = 9;   // bf16 [64, 128] TILE
constexpr uint32_t C_CONST    = 10;  // bf16 [32, 128] TILE ([ONES, IDENT, ZERO, E0])
constexpr uint32_t C_WIDXY    = 11;  // uint32 [1, 64] ROW_MAJOR
constexpr uint32_t C_BQKV     = 12;  // bf16 [96, 72 * 32] ROW_MAJOR
constexpr uint32_t C_B0       = 13;  // bf16 [8, 16 * 32] ROW_MAJOR (b_state, b_actin, b_mlpout for Group 0)
constexpr uint32_t C_ADA_TAB  = 14;  // bf16 [MAX_STEPS * 8, 435 * 32] ROW_MAJOR (runtime schedule!)
constexpr uint32_t C_KIN_W    = 15;  // bf16 [8, (6+6+72+72)*32, 32] TILE (W_state, W_actin, W_mlpin, W_mlpout per lane c)
constexpr uint32_t C_KIN_MSK  = 16;  // fp32 [3 * 32, 32] TILE ([M_ROW0, M_ACT_ROWS[0], M_ACT_ROWS[1]])
constexpr uint32_t C_WOUT     = 17;  // bf16 [48 * 32, 32] TILE (W_act_out for HUB0)
constexpr uint32_t C_BOUT     = 18;  // bf16 [2 * 32, 32] TILE (b_act_out for HUB0)
constexpr uint32_t C_AMASK    = 19;  // fp32 [4 * 32, 32] TILE (M_ACT_OUT for HUB0)
constexpr uint32_t C_WRTR     = 20;  // bf16 [36 * 24 * 32, 32] TILE (W_router for HUB0)
constexpr uint32_t C_EBIAS    = 21;  // fp32 [36, 32] ROW_MAJOR (128 B/layer, boot-loaded into HUB0 CB_VECL1!)
constexpr uint32_t C_WATTN    = 22;  // bfp8 8-bank arena (ALL 36 layers QKV + O_proj, bank = c!)
constexpr uint32_t C_WSH0     = 23;  // 23..58: 36 per-layer 8-bank bfp8 Shared Expert arenas
constexpr uint32_t C_WMOE0    = 59;  // 59..94: 36 per-layer 8-bank bfp8 32-Expert MoE arenas
constexpr uint32_t N_COMMON   = 95;

// Helper: prefix KV slice [t0, t1) for Q-leader hh in 0..3
FORCE_INLINE constexpr uint32_t kv_slice_t0(uint32_t pt, uint32_t hh) { return (hh * pt) / 4; }
FORCE_INLINE constexpr uint32_t kv_slice_t1(uint32_t pt, uint32_t hh) { return ((hh + 1) * pt) / 4; }

}  // namespace le
