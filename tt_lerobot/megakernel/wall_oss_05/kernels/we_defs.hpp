// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (W05_EXPERT) persistent megakernel for Wall-OSS-0.5:
//   - Zero global barriers inside the N-step x 36-layer denoising loop!
//   - Continuous depth-4 trid per-core single-bank bfp8 weight streaming on NCRISC:
//       bank = (x + y) % 8 -> 8 cores/bank, EXACTLY 758 pages/core (422.26 MB/step, 0 padding waste!)
//   - 64 active compute cores on ALL 5 matmuls: W3 (2p), Q (4p), K/V (1p), O (4p), GU (8p), DOWN (4p)!
//   - 64-core chunk-parallel FlashAttention (16 Q heads x 4 chunks) with 8:1 GQA deduplicated bfp8 KV prefetch
//     and EXACT lower-triangular CAUSAL action self-attention!
//   - Exact fp64-folded ActionProcessor (x_t @ W_in + b_step[s] -> SiLU -> W_3) + exact fp32 Euler update
//     with fixed 128B DRAM ctrl_buf [num_steps, dt_bits[0..15]] -> zero-recapture runtime num_steps (1..16)!
#pragma once
#include <cstdint>
#include "w05_common.hpp"

#ifndef W05_NCOL
#define W05_NCOL 11
#endif

namespace we {

constexpr uint32_t NCOL = W05_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "W05_EXPERT runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;

// ------------------------------------------------------------------ Wall-OSS-0.5 Action Expert constants (tiles)
constexpr uint32_t E_D = 32;        // 1024 / 32
constexpr uint32_t E_HQ = 16;       // 16 Q heads
constexpr uint32_t E_HKV = 2;       // 2 KV heads (GQA 8:1!)
constexpr uint32_t E_GQA = 8;
constexpr uint32_t E_HD = 4;        // head_dim 128 / 32
constexpr uint32_t E_NQ = 64;       // 16 * 4 (2048)
constexpr uint32_t E_NKV = 8;       // 2 * 4 (256)
constexpr uint32_t E_I = 64;        // MLP 2048 / 32 (= 1 tile per compute core!)
constexpr uint32_t E_L = 36;        // 36 layers
constexpr uint32_t MAX_STEPS = 16;
constexpr uint32_t NCH = 4;         // 4 key chunks per Q head (all buckets have CHT <= 7!)
constexpr uint32_t PAGE_TILES = 8;
constexpr uint32_t W8_PAGES = 40;   // 320 bfp8 tiles = 348 KB (~2 full layers depth-4 trid ring!)
constexpr uint32_t RSTD_PER_STEP = 1 + 2 * E_L;  // 73 (ln1(0), then 36 x [ln2, ln1/final_norm])

// Compact L1 resident tables packed inside CB_SYNC after SYNC_BYTES:
constexpr uint32_t SYNC_BYTES   = 2048;                 // 128 sync words x 16 B
constexpr uint32_t GAM_BYTES    = RSTD_PER_STEP * 64;   // 73 * 64 = 4,672 B (on R_OWNER)
constexpr uint32_t BSTEP_BYTES  = MAX_STEPS * 64;       // 16 * 64 = 1,024 B (on R_OWNER)
constexpr uint32_t QBV_BYTES    = E_L * 64;             // 36 * 64 = 2,304 B (on all 64 R_COMPUTE)
constexpr uint32_t KVBV_BYTES   = E_L * 64;             // 36 * 64 = 2,304 B (on 16 R_LASTCH)
constexpr uint32_t CTRL_BYTES   = 128;                  // [num_steps, dt_bits[0..15], pad...]
constexpr uint32_t SYNC_TOTAL_BYTES = SYNC_BYTES + GAM_BYTES + BSTEP_BYTES + QBV_BYTES + KVBV_BYTES;

// ------------------------------------------------------------------ Role bits
constexpr uint32_t R_COMPUTE = 1u << 0;   // x=0..7, y=0..7 (64 cores)
constexpr uint32_t R_LO      = 1u << 1;   // x=0..3, y=0..7 (32 cores): Q 0..7 (g=0), K split, O_P0, W3_P0
constexpr uint32_t R_OWNER   = 1u << 2;   // x=4..7, y=0..7 (32 cores): Q 8..15 (g=1), V split, O_P1, W3_P1, XRES, RMS
constexpr uint32_t R_QLEAD   = 1u << 3;   // (x==0 || x==4), y=0..7 (16 cores): Q RoPE + mcast, 4-chunk ATTN merger
constexpr uint32_t R_LASTCH  = 1u << 4;   // (x==3 || x==7), y=0..7 (16 cores): suffix K_s/V_s + causal mask, K/V reduce
constexpr uint32_t R_KROPE   = 1u << 5;   // x==3, y in {0,4} (2 cores): gather 4 K_s -> RoPE -> mcast to 8 R_LASTCH
constexpr uint32_t R_VGATH   = 1u << 6;   // x==7, y in {0,4} (2 cores): gather 4 V_s -> mcast to 8 R_LASTCH
constexpr uint32_t R_KVREAD  = 1u << 7;   // y==0, x=0..7 (8 cores): 8:1 GQA dedup prefix KV DRAM read -> vert mcast
constexpr uint32_t R_ROWLEAD = 1u << 8;   // x==0, y=0..7 (8 cores): MLP row H gather + mcast
constexpr uint32_t R_PHUB    = 1u << 9;   // x==8, y=0..3 (4 cores): 8-owner partial RMS sq_sum hub
constexpr uint32_t R_H0      = 1u << 10;  // (NCOL-1, 9): ctrl, RMS rstd, XN hub, K_OUT + Euler x_t
constexpr uint32_t R_H1      = 1u << 11;  // (NCOL-2, 9): CTX heads 0..7 hub -> R_LO
constexpr uint32_t R_H2      = 1u << 12;  // (NCOL-3, 9): CTX heads 8..15 hub -> R_OWNER

// ------------------------------------------------------------------ Circular Buffers (0..31, strict 1P/1C!)
constexpr uint32_t CB_IN0     = 0;   // bfp8 32: XN / h_pre_silu / CTX_half / H_fin (BRISC -> UNPACK)
constexpr uint32_t CB_W8      = 1;   // bfp8 W8_PAGES*8: continuous depth-4 trid bfp8 weight ring (NCRISC -> UNPACK)
constexpr uint32_t CB_RSTD    = 2;   // fp32 1 (UnpackToDestFp32): RMS rstd / H0 noise boot (BRISC -> UNPACK)
constexpr uint32_t CB_MOD     = 3;   // bf16 2: expanded row-0 gamma / b_step / b_q / b_kv / x_t (BRISC -> UNPACK)
constexpr uint32_t CB_TAB     = 4;   // bf16 8: resident 1D Action RoPE [cos(0..3) | sin_signed(4..7)] (BRISC -> UNPACK)
constexpr uint32_t CB_QKVO    = 5;   // bf16 1: Q_raw / KV_reduced / non-merger m / H0 bf16(x_t) (PACK -> BRISC)
constexpr uint32_t CB_Q       = 6;   // bf16 4: gathered Q head (BRISC -> UNPACK)
constexpr uint32_t CB_ROT     = 7;   // bf16 4: rotated Q (R_QLEAD) or rotated K_s (R_KROPE) (PACK -> BRISC)
constexpr uint32_t CB_KVGATH  = 8;   // bf16 4: gathered K_raw (R_KROPE) or V_s (R_VGATH) (BRISC -> UNPACK/BRISC)
constexpr uint32_t CB_KSV     = 9;   // bf16 8: suffix [K_s(0..3) | V_s(4..7)] on R_LASTCH (BRISC -> UNPACK)
constexpr uint32_t CB_KV      = 10;  // bfp8 2*MAX_CHT*4: prefetched prefix [K(d,i) | V(i,d)] (BRISC -> UNPACK)
constexpr uint32_t CB_MSK     = 11;  // bf16 MAX_CHT: resident chunk attention masks (BRISC -> UNPACK)
constexpr uint32_t CB_SS      = 12;  // bf16 8: attn scores / P (PACK -> UNPACK)
constexpr uint32_t CB_M       = 13;  // bf16 1: attn chunk rowmax (PACK -> UNPACK)
constexpr uint32_t CB_OP      = 14;  // bfp8 4: attn chunk O (PACK -> BRISC non-merger, PACK -> UNPACK merger)
constexpr uint32_t CB_PL      = 15;  // fp32 1 (UnpackToDestFp32): attn chunk l (PACK -> BRISC/UNPACK)
constexpr uint32_t CB_PART    = 16;  // bfp8 12: merger remote O parts (BRISC -> UNPACK)
constexpr uint32_t CB_PM      = 17;  // bf16 3: merger remote m parts (BRISC -> UNPACK)
constexpr uint32_t CB_PL_IN   = 18;  // fp32 3 (UnpackToDestFp32): merger remote l parts (BRISC -> UNPACK)
constexpr uint32_t CB_D       = 19;  // bf16 4: merger col-0 weights (PACK -> UNPACK)
constexpr uint32_t CB_CTXO    = 20;  // bfp8 4: merger ctx output -> H1/H2 (PACK -> BRISC)
constexpr uint32_t CB_XRES    = 21;  // fp32 1 (UnpackToDestFp32): Owner residual / H0 Euler x_t (PACK -> UNPACK)
constexpr uint32_t CB_XS      = 22;  // bfp8 1: Owner XN / h_pre_silu output -> H0 (PACK -> BRISC)
constexpr uint32_t CB_H       = 23;  // bfp8 1: MLP GU output -> row leader (PACK -> BRISC)
constexpr uint32_t CB_HG      = 24;  // bfp8 8: MLP row H (BRISC -> UNPACK)
constexpr uint32_t CB_DP      = 25;  // fp32 4: MLP DOWN partials -> 4 Owners (PACK -> BRISC)
constexpr uint32_t CB_RED     = 26;  // fp32 8 (FPU operand): KV 4-way / O partial / DOWN 8-way / phub / H0 stats
constexpr uint32_t CB_STO     = 27;  // fp32 1: KV part / O part / RMS sq/rstd / final C_OUT (PACK -> BRISC)
constexpr uint32_t CB_BIAS    = 28;  // bf16 32: Owner W_in(1) / H0 W_out(32) (BRISC -> UNPACK)
constexpr uint32_t CB_CONST   = 29;  // bf16 4: resident [ONES, IDENT, ZERO, CAUSAL] (BRISC -> UNPACK)
constexpr uint32_t CB_CTRL    = 30;  // raw 128 B: [num_steps, dt_bits[0..15]] (BRISC -> UNPACK)
constexpr uint32_t CB_SYNC    = 31;  // raw SYNC_TOTAL_BYTES: sync words + compact L1 GAM/BSTEP/QBV/KVBV!
constexpr uint32_t N_CBS      = 32;

// ------------------------------------------------------------------ Sync words (cumulative, 16B stride)
constexpr uint32_t STRIDE     = 16;
constexpr uint32_t S_XT_RDY   = 0;
constexpr uint32_t S_XT_FLAG  = 1;
constexpr uint32_t S_R_FLAG   = 2;
constexpr uint32_t S_XN_RDY   = 3;
constexpr uint32_t S_XN_FLAG  = 4;
constexpr uint32_t S_Q_RDY    = 5;
constexpr uint32_t S_Q_FLAG   = 6;
constexpr uint32_t S_KSV_RDY  = 7;   // R_LASTCH -> R_KROPE ready credits
constexpr uint32_t S_KS_FLAG  = 8;   // R_KROPE -> R_LASTCH K_s landed
constexpr uint32_t S_VSV_RDY  = 9;   // R_LASTCH -> R_VGATH ready credits
constexpr uint32_t S_VS_FLAG  = 10;  // R_VGATH -> R_LASTCH V_s landed
constexpr uint32_t S_KV_RDY   = 11;  // rows 1..7 -> R_KVREAD (y=0) ready credits
constexpr uint32_t S_KV_FLAG  = 12;  // R_KVREAD -> rows 1..7 prefix KV landed
constexpr uint32_t S_CTX_ARR  = 13;  // H1/H2: 8 merger CTX arrivals
constexpr uint32_t S_CTX_RDY  = 14;  // H1/H2: 32 compute CTX ready credits
constexpr uint32_t S_CTX_FLAG = 15;  // H1/H2 -> 32 compute CTX flag
constexpr uint32_t S_OPART_ARR = 16; // R_OWNER: 1 O_P0 / W3_P0 partial arrival
constexpr uint32_t S_H_RDY    = 17;  // R_ROWLEAD: 7 non-lead H ready credits
constexpr uint32_t S_H_FLAG   = 18;  // R_ROWLEAD -> row H flag
constexpr uint32_t S_SRC0     = 20;  // 20..29: local flag sources
constexpr uint32_t S_ST0      = 30;  // 30..37: 8 owner->phub & 4 phub->H0 ordered unicast slots
constexpr uint32_t S_Q0       = 38;  // 38..41: 4 Q tile -> qlead ordered unicast slots
constexpr uint32_t S_KVP0     = 42;  // 42..45: 4 KV partial -> R_LASTCH ordered unicast slots
constexpr uint32_t S_KVG0     = 46;  // 46..49: 4 K/V reduced -> R_KROPE/R_VGATH ordered unicast slots
constexpr uint32_t S_PT0      = 50;  // 50..52: 3 attn part -> merger ordered unicast slots
constexpr uint32_t S_H0       = 53;  // 53..60: 8 GU -> rowlead ordered unicast slots
constexpr uint32_t S_DN0      = 61;  // 61..68: 8 DOWN kg -> owner ordered unicast slots
constexpr uint32_t S_XN0      = 69;  // 69..100: 32 Owner XN -> H0 ordered unicast slots
constexpr uint32_t S_WORDS    = 104; // 104 * 16 = 1,664 B <= SYNC_BYTES (2,048 B)!

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_PT      = 0;
constexpr uint32_t CT_MAX_PT  = 1;
constexpr uint32_t CT_MAX_CHT = 2;   // ceil((PT + 1) / 4) <= 7
constexpr uint32_t CT_EPS_E   = 3;   // f32_bits(1e-6)
constexpr uint32_t CT_INV_ED  = 4;   // f32_bits(1.0 / 1024.0)
constexpr uint32_t CT_ACC     = 5;

// ------------------------------------------------------------------ Per-core runtime args (BRISC & NCRISC)
constexpr uint32_t A_ROLE      = 0;
constexpr uint32_t A_X         = 1;
constexpr uint32_t A_Y         = 2;
constexpr uint32_t A_QH        = 3;   // Q head 0..15
constexpr uint32_t A_ATT_G     = 4;   // KV head 0 or 1
constexpr uint32_t A_ATT_C     = 5;   // chunk 0..3 (= q_d)
constexpr uint32_t A_KT0       = 6;   // chunk start key tile
constexpr uint32_t A_CHN       = 7;   // chunk total key tiles (npre + nsuf)
constexpr uint32_t A_NPRE      = 8;   // chunk prefix key tiles
constexpr uint32_t A_QLEAD_X   = 9;   // Q leader (0, y) or (4, y)
constexpr uint32_t A_QLEAD_Y   = 10;
constexpr uint32_t A_QROW_X0   = 11;  // 11..14: 4-core Q row rect (0..3, y) or (4..7, y)
constexpr uint32_t A_QROW_Y0   = 12;
constexpr uint32_t A_QROW_X1   = 13;
constexpr uint32_t A_QROW_Y1   = 14;
constexpr uint32_t A_KVRED_X   = 15;  // 4-way K/V reduce target: (3, y) if x<4, (7, y) if x>=4
constexpr uint32_t A_KVRED_Y   = 16;
constexpr uint32_t A_KVG_X     = 17;  // R_LASTCH gather target: R_KROPE (3, y&4) or R_VGATH (7, y&4)
constexpr uint32_t A_KVG_Y     = 18;
constexpr uint32_t A_KSV_X0    = 19;  // 19..22: R_KROPE/R_VGATH mcast target rect (3, 0..7) or (7, 0..7)
constexpr uint32_t A_KSV_Y0    = 20;
constexpr uint32_t A_KSV_X1    = 21;
constexpr uint32_t A_KSV_Y1    = 22;
constexpr uint32_t A_KSV_SELF  = 23;  // 1 if sender is inside target KSV rect (loopback, 7 remote credits), else 0 (8 credits)
constexpr uint32_t A_KSM_X     = 24;  // R_LASTCH's K_s master R_KROPE (3, att_g*4)
constexpr uint32_t A_KSM_Y     = 25;
constexpr uint32_t A_VSM_X     = 26;  // R_LASTCH's V_s master R_VGATH (7, att_g*4)
constexpr uint32_t A_VSM_Y     = 27;
constexpr uint32_t A_KVLEAD_X  = 28;  // R_KVREAD (x, 0)
constexpr uint32_t A_KVLEAD_Y  = 29;
constexpr uint32_t A_KVCOL_X0  = 30;  // 30..33: vertical mcast rect (x, 1)..(x, 7) (7 dests)
constexpr uint32_t A_KVCOL_Y0  = 31;
constexpr uint32_t A_KVCOL_X1  = 32;
constexpr uint32_t A_KVCOL_Y1  = 33;
constexpr uint32_t A_OP1_X     = 34;  // R_LO partner Owner (x+4, y)
constexpr uint32_t A_OP1_Y     = 35;
constexpr uint32_t A_OWNER_N   = 36;  // 0..31
constexpr uint32_t A_PHUB_X    = 37;
constexpr uint32_t A_PHUB_Y    = 38;
constexpr uint32_t A_PHUB_SLOT = 39;
constexpr uint32_t A_ROWL_X    = 40;  // MLP row leader (0, y)
constexpr uint32_t A_ROWL_Y    = 41;
constexpr uint32_t A_MROW_X0   = 42;  // 42..45: 7-dest non-leader MLP row (1, y)..(7, y)
constexpr uint32_t A_MROW_Y0   = 43;
constexpr uint32_t A_MROW_X1   = 44;
constexpr uint32_t A_MROW_Y1   = 45;
constexpr uint32_t A_OWNX0     = 46;  // 46..49: 4 DOWN target owners (4+i, x)
constexpr uint32_t A_OWNY0     = 50;  // 50..53
constexpr uint32_t A_BANK      = 54;
constexpr uint32_t A_W8_OFF    = 55;
constexpr uint32_t A_W8_PAGES  = 56;
constexpr uint32_t A_KVBV_ROW  = 57;  // row index in C_KVBV (0..15) for R_LASTCH
constexpr uint32_t N_RT_ARGS   = 58;

// ------------------------------------------------------------------ Common runtime args (BRISC & NCRISC)
constexpr uint32_t C_H0_X       = 0;
constexpr uint32_t C_H0_Y       = 1;
constexpr uint32_t C_H1_X       = 2;
constexpr uint32_t C_H1_Y       = 3;
constexpr uint32_t C_H2_X       = 4;
constexpr uint32_t C_H2_Y       = 5;
constexpr uint32_t C_RCOMP_X0   = 6;   // 6..9:   (0,0)..(7,7) 64 dests
constexpr uint32_t C_RLO_X0     = 10;  // 10..13: (0,0)..(3,7) 32 dests
constexpr uint32_t C_ROWN_X0    = 14;  // 14..17: (4,0)..(7,7) 32 dests
constexpr uint32_t C_RALL_X0    = 18;  // 18..21: whole grid (NCORES - 1 dests)
constexpr uint32_t C_CTRL       = 22;  // 128B DRAM [num_steps, dt_bits[0..15]]
constexpr uint32_t C_NOISE      = 23;  // fp32 TILE [32, 32]
constexpr uint32_t C_OUT        = 24;  // fp32 TILE [32, 32]
constexpr uint32_t C_K_ALL      = 25;  // bfp8 TILE [36 * 2 * MAX_PT * 32, 128]
constexpr uint32_t C_V_ALL      = 26;  // bfp8 TILE [36 * 2 * MAX_PT * 32, 128]
constexpr uint32_t C_PMASK      = 27;  // bf16 TILE [32, PT*32]
constexpr uint32_t C_ACT_ROPE   = 28;  // bf16 TILE [8 * 32, 32]: [cos(0..3) | sin_signed(4..7)]
constexpr uint32_t C_GAM        = 29;  // bf16 RM [32, 73 * 32] (per-owner 73 gammas = 4,672 B!)
constexpr uint32_t C_BSTEP      = 30;  // bf16 RM [32, 16 * 32] (per-owner 16 b_step = 1,024 B!)
constexpr uint32_t C_QBV        = 31;  // bf16 RM [64, 36 * 32] (per-Q-tile 36 b_q = 2,304 B!)
constexpr uint32_t C_KVBV       = 32;  // bf16 RM [16, 36 * 32] (per-KV-tile 36 b_k/b_v = 2,304 B!)
constexpr uint32_t C_WIN        = 33;  // bf16 TILE [32 * 32, 32] (32 tiles)
constexpr uint32_t C_WOUT       = 34;  // bf16 TILE [32 * 32, 32] (32 tiles)
constexpr uint32_t C_CONST      = 35;  // bf16 TILE [32, 4 * 32] ([ONES, IDENT, ZERO, CAUSAL])
constexpr uint32_t C_W8         = 36;  // bfp8 8-bank continuous arena!
constexpr uint32_t N_COMMON_ARGS = 37;

}  // namespace we
