// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (XVLA_ACTION_LOOP) persistent Blackhole megakernel:
//   24-Block Pre-LN SoftPromptedTransformer (H=1024, NH=16, HD=64, FF=4096, GELU-tanh)
//   x Runtime N=1..16 Euler Flow-Matching Steps via fixed 256B DRAM ctrl_buf!
//   - ZERO global barriers inside the N-step x 24-layer denoising loop
//   - Perfect 0.00%-imbalance 8-bank continuous depth-4 trid bfp8 weight streaming (321 MB/step)
//   - Permanent L1-resident fp32 residual CB_XRES + permanent L1-resident context CB_XCTX (0 context DRAM reads!)
//   - 2-way parallel 32-core Attention (16 R_Q0 + 16 R_Q1) + 4-way parallel tree LayerNorm (R_PHUB -> H_STAT)
#pragma once
#include <cstdint>
#include "xvla_common.hpp"

#ifndef XVLA_NCOL
#define XVLA_NCOL 11
#endif

namespace xa {

constexpr uint32_t NCOL = XVLA_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "XVLA_ACTION_LOOP runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;

// ------------------------------------------------------------------ Model geometry (tiles)
constexpr uint32_t D_T = 32;        // hidden 1024
constexpr uint32_t NH = 16;         // heads
constexpr uint32_t HD_T = 2;        // head_dim 64
constexpr uint32_t FF_T = 128;      // mlp 4096
constexpr uint32_t N_L = 24;        // 24 SoftPromptedTransformer blocks
constexpr uint32_t MAX_STEPS = 16;
constexpr uint32_t PAGE_TILES = 8;
constexpr uint32_t W8_PAGES = 12;   // 96 bfp8 tiles = 104 KB continuous ring
constexpr uint32_t W16_PAGES = 3;   // 24 bf16 tiles = 48 KB continuous ring (never straddles pages!)

// ------------------------------------------------------------------ Role bits
constexpr uint32_t R_MLP     = 1u << 0;  // x=0..7, y=0..7 (64 cores): FC1 + GELU + FC2
constexpr uint32_t R_ROWLEAD = 1u << 1;  // x=0,    y=0..7 (8 cores):  MLP row H gather + 1D row mcast
constexpr uint32_t R_OWN     = 1u << 2;  // x=0..7, y=0..3 (32 cores): residual owner, Enc, LN, O_proj, FC2 reduce
constexpr uint32_t R_Q0      = 1u << 3;  // x=0..7, y=0..1 (16 cores): Q_h proj + Attn rows [0..R0-1]
constexpr uint32_t R_K       = 1u << 4;  // x=0..7, y=2..3 (16 cores): K_h proj -> R_Q0 & R_Q1
constexpr uint32_t R_V       = 1u << 5;  // x=0..7, y=4..5 (16 cores): V_h proj -> R_Q0 & R_Q1
constexpr uint32_t R_Q1      = 1u << 6;  // x=0..7, y=6..7 (16 cores): Attn rows [R0..MT-1]
constexpr uint32_t R_PHUB    = 1u << 7;  // x=8,    y=0..3 (4 cores):  4-way parallel LN stats partial hub
constexpr uint32_t R_HSTAT   = 1u << 8;  // (8, 9): final LN stats reduce + [mu, rstd] mcast to R_OWN
constexpr uint32_t R_H1      = 1u << 9;  // (NCOL-2, 9): ctx gather from R_Q0+R_Q1 -> mcast to R_OWN
constexpr uint32_t R_H0      = 1u << 10; // (NCOL-1, 9): x_hat mcast + Euler x_t + final action_decoder

// ------------------------------------------------------------------ Constants (CB_CONST, 9 bf16 tiles)
constexpr uint32_t C_ONES  = 0;
constexpr uint32_t C_IDENT = 1;
constexpr uint32_t C_ZERO  = 2;
constexpr uint32_t C_E0    = 3;
constexpr uint32_t C_L0    = 4;  // 1.0 in cols 0..7   (packs sum_x into cols 0..7)
constexpr uint32_t C_L1    = 5;  // 1.0 in cols 8..15  (packs sum_x2 into cols 8..15)
constexpr uint32_t C_B0    = 6;  // 1/1024 in row 0    (broadcasts sum_x/1024 to all 32 cols!)
constexpr uint32_t C_B1    = 7;  // 1/1024 in row 8    (broadcasts sum_x2/1024 to all 32 cols!)
constexpr uint32_t C_M30   = 8;  // 1.0 in rows 0..29, 0.0 in rows 30..31 (mask pad rows of row 0)
constexpr uint32_t N_CONST = 9;

// ------------------------------------------------------------------ Circular Buffers (0..30, uniform on ALL cores)
constexpr uint32_t CB_W8    = 0;   // bfp8 [96]      continuous depth-4 trid weight ring
constexpr uint32_t CB_W16   = 1;   // bf16 [32]      continuous depth-4 trid bias ring
constexpr uint32_t CB_IN0   = 2;   // bfp8 [MT*32]   x_hat broadcast (also aliased by CB_CTX8 & CB_ACT16!)
constexpr uint32_t CB_CTX8  = 3;   // bfp8 [MT*32]   aliased onto CB_IN0!
constexpr uint32_t CB_ACT16 = 4;   // bf16 [32]      aliased onto CB_IN0! (H0 final LN row 0!)
constexpr uint32_t CB_XRES  = 5;   // fp32 [MT]      UnpackToDestFp32: permanent Owner residual
constexpr uint32_t CB_XCTX  = 6;   // bf16 [MT-1]    permanent Owner L1 context tokens
constexpr uint32_t CB_MR    = 7;   // fp32 [2*MT]    UnpackToDestFp32: [mu(MT) | rstd(MT)]
constexpr uint32_t CB_BOOT  = 8;   // bf16 [33]      Owner: [W_act, W_prop, pos0, step_bias[0..15]]; H0: [W_dec(32), b_dec]
constexpr uint32_t CB_MSK   = 9;   // bf16 [MT]      resident attention key mask (0 valid, -1e9 masked)
constexpr uint32_t CB_XT    = 10;  // bf16 [2]       [proprio_m, x_t]
constexpr uint32_t CB_NOISE = 11;  // fp32 [2]       UnpackToDestFp32: H0 [x1, action]
constexpr uint32_t CB_CONST = 12;  // bf16 [9]       resident constants
constexpr uint32_t CB_SYNC  = 13;  // raw  [2048 B]  sync words
constexpr uint32_t CB_CTRL  = 14;  // raw  [256 B]   [num_steps, t[0..15], one_minus_t[0..15]]
constexpr uint32_t CB_ARENA = 15;  // raw  [348,160 B] shared dynamic L1 scratch (5 * 69,632 B)
// Dynamic CBs aliased onto CB_ARENA (16..30):
constexpr uint32_t CB_SUM   = 16;  // fp32           Default FPU: Owner LN [x, x^2] (R_PHUB/HSTAT use CB_IN0!)
constexpr uint32_t CB_STO   = 17;  // fp32           Default FPU: Owner / PHUB packed stats out
constexpr uint32_t CB_XS    = 18;  // bfp8           Owner x_hat staging -> H0
constexpr uint32_t CB_Q     = 19;  // bf16           Attn local Q[nr, 2] (and final row-0 bf16 x_hat!)
constexpr uint32_t CB_KV    = 20;  // bfp8           Attn K[d, MT] | V[MT, d]
constexpr uint32_t CB_SS    = 21;  // bf16           Attn scores / P [<=6]
constexpr uint32_t CB_M     = 22;  // bf16           Attn chunk max [2]
constexpr uint32_t CB_OP    = 23;  // bf16           Attn chunk O parts [4]
constexpr uint32_t CB_PL    = 24;  // fp32           UnpackToDestFp32: Attn chunk l parts [2]
constexpr uint32_t CB_D     = 25;  // bf16           Attn merge weights [2]
constexpr uint32_t CB_CTXO  = 26;  // bfp8           Attn output ctx[nr, 2] -> H1
constexpr uint32_t CB_H     = 27;  // bfp8           MLP core FC1+GELU out [2*MT]
constexpr uint32_t CB_HG    = 28;  // bfp8           MLP row gathered H [16*MT]
constexpr uint32_t CB_DP    = 29;  // bfp8           MLP core FC2 partials [4*MT]
constexpr uint32_t CB_RED   = 30;  // bfp8           Owner FC2 reduce landing [8*MT]
constexpr uint32_t CB_Q1O   = 31;  // bf16           Strict 1P/1C TRISC->BRISC: R_Q0->R_Q1 Q tail & final_bf16!
constexpr uint32_t N_CBS    = 32;

constexpr uint32_t ARENA_BYTES = 5 * 69632;  // 348,160 B (340 KB; exact multiple of T8, T16, T32 -> <1.38 MB top L1!)
constexpr uint32_t CTRL_BYTES = 256;

// Arena sub-offsets (all strictly <= 348,160 B for MT <= 11!):
// 1) LN phase:
//    R_OWN:  SUM [2*4096 = 8KB], STO [11*4096 = 44KB], XS [11*2048 = 22KB] in CB_ARENA
//    R_PHUB: SUM [8*11*4096 = 352KB] in CB_IN0 (R_PHUB never uses CB_IN0!), STO [11*4096 = 44KB] in CB_ARENA!
//    H_STAT: SUM [4*11*4096 = 176KB] in CB_IN0 (H_STAT never uses CB_IN0!)!
constexpr uint32_t LN_SUM_OFF  = 0;
constexpr uint32_t LN_STO_OFF  = 0;                  // in CB_ARENA on R_PHUB
constexpr uint32_t OWN_STO_OFF = 8 * xvla::T32;      // 32,768 in CB_ARENA on R_OWN (leaves 8 fp32 tiles for batched SUM!)
constexpr uint32_t OWN_XS_OFF  = 20 * xvla::T32;     // 81,920 in CB_ARENA on R_OWN

// 2) Attention phase (in CB_ARENA; max MT=11, max nr=6 -> total 159 KB <= 340 KB!):
constexpr uint32_t AT_Q_OFF    = 0;
constexpr uint32_t AT_KV_OFF   = 49152;
constexpr uint32_t AT_SS_OFF   = 102400;
constexpr uint32_t AT_M_OFF    = 118784;
constexpr uint32_t AT_OP_OFF   = 122880;
constexpr uint32_t AT_PL_OFF   = 131072;
constexpr uint32_t AT_D_OFF    = 139264;
constexpr uint32_t AT_CTXO_OFF = 143360;
constexpr uint32_t AT_KVS_OFF  = 163840;  // 22 * 1088 = 23,936 -> 187,776 (disjoint from all Attn CBs!)

// 3) MLP + Owner Reduce phase (in CB_ARENA; ML_H popped strictly BEFORE ML_DP written; ML_RED disjoint from all!):
//    HG  : 0 .. 191,488       (align 192,512)
//    H/DP: 192,512 .. 240,384 (align 241,664)
//    RED : 241,664 .. 337,408 (<= 348,160 B!)
constexpr uint32_t ML_HG_OFF   = 0;
constexpr uint32_t ML_H_OFF    = 192512;
constexpr uint32_t ML_DP_OFF   = 192512;
constexpr uint32_t ML_RED_OFF  = 241664;

// ------------------------------------------------------------------ Sync words (cumulative, 16B stride)
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_XT_RDY   = 0;   // R_OWN -> H0: ready for x_t
constexpr uint32_t S_XT_FLAG  = 1;   // H0 -> R_OWN: x_t landed
constexpr uint32_t S_STO_ARR  = 2;   // R_OWN -> R_PHUB (8) / R_PHUB -> H_STAT (4)
constexpr uint32_t S_MR_FLAG  = 3;   // H_STAT -> R_OWN: [mu, rstd] landed
constexpr uint32_t S_X_ARR    = 4;   // R_OWN -> H0: x_hat (32 owners)
constexpr uint32_t S_X_RDY    = 5;   // R_QKV(48) or R_MLP(64) -> H0: ready for CB_IN0
constexpr uint32_t S_X_FLAG   = 6;   // H0 -> R_QKV or R_MLP: x_hat landed in CB_IN0
constexpr uint32_t S_KV_RDY   = 7;   // R_Q0/R_Q1 -> R_K & R_V (2) / R_Q1 -> R_Q0 (1): CB_KV/CB_Q ready
constexpr uint32_t S_Q1_FLAG  = 8;   // R_Q0 -> R_Q1: Q rows [R0..MT-1] landed
constexpr uint32_t S_K_FLAG   = 9;   // R_K -> R_Q0 & R_Q1: K landed in CB_KV
constexpr uint32_t S_V_FLAG   = 10;  // R_V -> R_Q0 & R_Q1: V landed in CB_KV
constexpr uint32_t S_CTX_ARR  = 11;  // R_Q0+R_Q1 (32) -> H1: ctx landed
constexpr uint32_t S_CTX_RDY  = 12;  // R_OWN (32) -> H1: CB_CTX8 ready (after QKV popped CB_IN0!)
constexpr uint32_t S_CTX_FLAG = 13;  // H1 -> R_OWN: ctx landed in CB_CTX8
constexpr uint32_t S_H_ARR    = 14;  // row MLP (8) -> row leader: H landed
constexpr uint32_t S_H_RDY    = 15;  // row peers (7) -> row leader: CB_HG ready
constexpr uint32_t S_H_FLAG   = 16;  // row leader -> row peers: CB_HG landed
constexpr uint32_t S_RED_ARR  = 17;  // MLP (8) -> Owner: FC2 partials landed in CB_RED
constexpr uint32_t S_ACT_ARR  = 18;  // R_OWN (32) -> H0: final row-0 x_hat landed
constexpr uint32_t S_PHUB_RDY = 19;  // H_STAT -> R_PHUB (implicit via S_MR_FLAG)
constexpr uint32_t S_SRC0     = 20;  // 20..27: local mcast flag source words
constexpr uint32_t S_WORDS    = 32;
constexpr uint32_t SYNC_BYTES = 2048;

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_MT    = 0;  // total tile rows (10 or 11)
constexpr uint32_t CT_R0    = 1;  // rows on R_Q0 (= MT / 2, e.g. 5)
constexpr uint32_t CT_EPS   = 2;  // f32_bits(1e-5)
constexpr uint32_t CT_ACC   = 3;  // TensorAccessorArgs

// ------------------------------------------------------------------ Per-core runtime args (BRISC & NCRISC)
constexpr uint32_t A_ROLE    = 0;
constexpr uint32_t A_X       = 1;
constexpr uint32_t A_Y       = 2;
constexpr uint32_t A_MYX     = 3;
constexpr uint32_t A_MYY     = 4;
constexpr uint32_t A_HEAD    = 5;   // 0..15 for Q0/K/V/Q1
constexpr uint32_t A_OWN_N   = 6;   // 0..31 for R_OWN
constexpr uint32_t A_KG      = 7;   // 0..7 for R_MLP
constexpr uint32_t A_NG      = 8;   // 0..7 for R_MLP
constexpr uint32_t A_Q0_X    = 9;   // NoC coord of R_Q0(head)
constexpr uint32_t A_Q0_Y    = 10;
constexpr uint32_t A_Q1_X    = 11;  // NoC coord of R_Q1(head)
constexpr uint32_t A_Q1_Y    = 12;
constexpr uint32_t A_K_X     = 13;  // NoC coord of R_K(head)
constexpr uint32_t A_K_Y     = 14;
constexpr uint32_t A_V_X     = 15;  // NoC coord of R_V(head)
constexpr uint32_t A_V_Y     = 16;
constexpr uint32_t A_PHUB_X  = 17;  // NoC coord of R_PHUB(y) for R_OWN
constexpr uint32_t A_PHUB_Y  = 18;
constexpr uint32_t A_ROWL_X  = 19;  // NoC coord of row leader (0, y)
constexpr uint32_t A_ROWL_Y  = 20;
constexpr uint32_t A_ROW_X0  = 21;  // 21..24: 1D row rect (0, y)..(7, y)
constexpr uint32_t A_OWNX0   = 25;  // 25..28: 4 Owner dests for FC2 partials (4*ng + 0..3)
constexpr uint32_t A_OWNY0   = 29;  // 29..32
constexpr uint32_t A_BANK    = 33;  // DRAM bank (0..7)
constexpr uint32_t A_W8_OFF  = 34;  // per-bank byte offset in w8_arena
constexpr uint32_t A_W8_P    = 35;  // w8 pages per step
constexpr uint32_t A_W16_OFF = 36;  // per-bank byte offset in w16_arena
constexpr uint32_t A_W16_P   = 37;  // w16 pages per step
constexpr uint32_t N_RT_ARGS = 38;

// ------------------------------------------------------------------ Common runtime args (BRISC & NCRISC)
constexpr uint32_t C_H0_X     = 0;
constexpr uint32_t C_H0_Y     = 1;
constexpr uint32_t C_H1_X     = 2;
constexpr uint32_t C_H1_Y     = 3;
constexpr uint32_t C_HS_X     = 4;
constexpr uint32_t C_HS_Y     = 5;
constexpr uint32_t C_RQKV_X0  = 6;   // 6..9:   (0,0)..(7,5) = 48 cores
constexpr uint32_t C_RMLP_X0  = 10;  // 10..13: (0,0)..(7,7) = 64 cores
constexpr uint32_t C_ROWN_X0  = 14;  // 14..17: (0,0)..(7,3) = 32 cores
constexpr uint32_t C_RALL_X0  = 18;  // 18..21: (0,0)..(NCOL-1,9) = NCORES
constexpr uint32_t C_CTRL     = 22;  // 256B DRAM [num_steps, t[0..15], 1-t[0..15]]
constexpr uint32_t C_NOISE    = 23;  // fp32 [32, 32]
constexpr uint32_t C_PROPRIO  = 24;  // bf16 [32, 32]
constexpr uint32_t C_XCTX     = 25;  // bf16 [(MT-1)*32, 1024] context tokens from Stage 2!
constexpr uint32_t C_OUT      = 26;  // fp32 [32, 32] final predicted actions
constexpr uint32_t C_MSK      = 27;  // bf16 [32, MT*32] attention key mask
constexpr uint32_t C_WACT     = 28;  // bf16 [32, 1024] domain W_act
constexpr uint32_t C_WPROP    = 29;  // bf16 [32, 1024] domain W_prop
constexpr uint32_t C_POS0     = 30;  // bf16 [32, 1024] pos_emb[:30]
constexpr uint32_t C_SBIAS    = 31;  // bf16 [16*32, 1024] step_bias[0..15]
constexpr uint32_t C_WDEC     = 32;  // bf16 [1024, 32] domain W_dec (folded final LN gamma)
constexpr uint32_t C_BDEC     = 33;  // bf16 [32, 32] domain b_dec (folded final LN beta)
constexpr uint32_t C_CONST    = 34;  // bf16 [9*32, 32]
constexpr uint32_t C_W8       = 35;  // 8-bank striped bfp8 weight arena
constexpr uint32_t C_W16      = 36;  // 8-bank striped bf16 bias arena
constexpr uint32_t N_COMMON   = 37;

}  // namespace xa
