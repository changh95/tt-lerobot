// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (XVLA_PREFIX) persistent Blackhole megakernel:
//   12-Layer Post-LN Florence-2 BART Encoder (H=1024, NH=16, HD=64, FF=4096, GELU)
//   + Fused vlm_proj + aux_visual_proj + SoftPromptedTransformer pos_emb -> x_ctx!
//   - ZERO global barriers inside the 12-layer encoder
//   - 100% unlinked (linked=false) multicasts -> physically immune to NOC_1 VC deadlocks
//   - Perfect 0.00%-imbalance 8-bank continuous depth-4 trid bfp8 weight streaming (162 MB -> ~0.9 ms!)
//   - Single-pass FlashAttention (BT <= 6, zero online-softmax chunking!)
#pragma once
#include <cstdint>
#include "xvla_common.hpp"

#ifndef XVLA_NCOL
#define XVLA_NCOL 11
#endif

namespace xp {

constexpr uint32_t NCOL = XVLA_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "XVLA_PREFIX runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;

// ------------------------------------------------------------------ Model geometry (tiles)
constexpr uint32_t D_T = 32;
constexpr uint32_t NH = 16;
constexpr uint32_t HD_T = 2;
constexpr uint32_t FF_T = 128;
constexpr uint32_t N_L = 12;        // 12 BART encoder layers
constexpr uint32_t VIEW_T = 2;      // 50 tokens -> 2 tile rows
constexpr uint32_t PAGE_TILES = 8;
constexpr uint32_t W8_PAGES = 12;   // 96 bfp8 tiles = 104 KB ring
constexpr uint32_t W16_PAGES = 4;   // 32 bf16 tiles = 65 KB ring (biases + Post-LN gamma/beta!)

// ------------------------------------------------------------------ Role bits
constexpr uint32_t R_MLP     = 1u << 0;  // x=0..7, y=0..7 (64 cores): FC1 + GELU + FC2
constexpr uint32_t R_ROWLEAD = 1u << 1;  // x=0,    y=0..7 (8 cores):  MLP row H gather + 1D row mcast
constexpr uint32_t R_OWN     = 1u << 2;  // x=0..7, y=0..3 (32 cores): Post-LN, O_proj, FC2 reduce, vlm/aux proj
constexpr uint32_t R_Q0      = 1u << 3;  // x=0..7, y=0..1 (16 cores): Q_h proj + single-pass Attn (all BT rows!)
constexpr uint32_t R_K       = 1u << 4;  // x=0..7, y=2..3 (16 cores): K_h proj -> R_Q0
constexpr uint32_t R_V       = 1u << 5;  // x=0..7, y=4..5 (16 cores): V_h proj -> R_Q0
constexpr uint32_t R_PHUB    = 1u << 6;  // x=8,    y=0..3 (4 cores):  4-way parallel LN stats partial hub
constexpr uint32_t R_HSTAT   = 1u << 7;  // (8, 9): final LN stats reduce + [mu, rstd] mcast to R_OWN
constexpr uint32_t R_H1      = 1u << 8;  // (NCOL-2, 9): ctx gather from R_Q0 (16) -> mcast to R_OWN (32)
constexpr uint32_t R_H0      = 1u << 9;  // (NCOL-1, 9): x gather/mcast + aux_img mcast to R_OWN

// ------------------------------------------------------------------ Constants (shared 9-tile CB_CONST)
constexpr uint32_t C_ONES  = 0;
constexpr uint32_t C_IDENT = 1;
constexpr uint32_t C_ZERO  = 2;
constexpr uint32_t C_E0    = 3;
constexpr uint32_t C_L0    = 4;
constexpr uint32_t C_L1    = 5;
constexpr uint32_t C_B0    = 6;
constexpr uint32_t C_B1    = 7;
constexpr uint32_t C_M30   = 8;
constexpr uint32_t N_CONST = 9;

// ------------------------------------------------------------------ Circular Buffers (0..25)
constexpr uint32_t CB_W8    = 0;   // bfp8 [96]       continuous depth-4 trid weight ring
constexpr uint32_t CB_W16   = 1;   // bf16 [32]       continuous depth-4 trid bias + LN gamma/beta ring
constexpr uint32_t CB_IN0   = 2;   // bfp8 [BT*32]    x broadcast (aliased by CB_CTX8 & CB_AUX16!)
constexpr uint32_t CB_CTX8  = 3;   // bfp8 [BT*32]    aliased onto CB_IN0
constexpr uint32_t CB_AUX16 = 4;   // bf16 [2*32]     aliased onto CB_IN0 (aux camera features for aux_visual_proj!)
constexpr uint32_t CB_XRES  = 5;   // fp32 [2*BT]     UnpackToDestFp32: double-buffered Owner residual
constexpr uint32_t CB_MR    = 6;   // fp32 [2*BT]     UnpackToDestFp32: [mu(BT) | rstd(BT)]
constexpr uint32_t CB_MSK   = 7;   // bf16 [BT]       resident BART key attention mask
constexpr uint32_t CB_CONST = 8;   // bf16 [9]        resident constants
constexpr uint32_t CB_SYNC  = 9;   // raw  [2048 B]   sync words
constexpr uint32_t CB_ARENA = 10;  // raw  [208,896 B] shared dynamic L1 scratch (3 * 69,632 B)
// Dynamic CBs aliased onto CB_ARENA (11..23):
constexpr uint32_t CB_SUM   = 11;  // fp32  Default FPU: Owner LN [x, x^2] / PHUB [8*BT] / HSTAT [4*BT]
constexpr uint32_t CB_STO   = 12;  // fp32  Default FPU: Owner / PHUB packed stats [BT]
constexpr uint32_t CB_XS    = 13;  // bfp8  Owner normalized x staging -> H0 [BT]
constexpr uint32_t CB_IN16  = 14;  // bf16  Owner boot img0+pos0 / txt / spt_pos / out16 staging [BT]
constexpr uint32_t CB_Q     = 15;  // bf16  R_Q0 local Q [BT * 2]
constexpr uint32_t CB_KV    = 16;  // bfp8  R_Q0 K[d, BT] | V[BT, d] [2 * BT * 2]
constexpr uint32_t CB_SS    = 17;  // bf16  R_Q0 single-pass scores / P [BT]
constexpr uint32_t CB_M     = 18;  // bf16  R_Q0 row max [1]
constexpr uint32_t CB_CTXO  = 19;  // bfp8  R_Q0 attn output [BT * 2]
constexpr uint32_t CB_H     = 20;  // bfp8  MLP core FC1+GELU out [2 * BT]
constexpr uint32_t CB_HG    = 21;  // bfp8  MLP row gathered H [16 * BT]
constexpr uint32_t CB_DP    = 22;  // bfp8  MLP core FC2 partials [4 * BT]
constexpr uint32_t CB_RED   = 23;  // bfp8  Owner FC2 reduce landing [8 * BT]
constexpr uint32_t CB_OUT16 = 24;  // bf16  Strict 1P/1C TRISC->BRISC: vlm_proj / aux_visual_proj -> DRAM x_ctx!
constexpr uint32_t N_CBS    = 25;

constexpr uint32_t ARENA_BYTES = 3 * 69632;  // 208,896 B (204 KB; exact multiple of T8, T16, T32!)

// Arena sub-offsets (all strictly <= 208,896 B for BT <= 6!):
// 1) LN phase:
//    R_OWN:  SUM [2*4096 = 8KB], STO [6*4096 = 24KB], XS [6*1088 = 6.5KB], IN16 [6*2048 = 12KB] -> 56 KB
//    R_PHUB: SUM [8*6*4096 = 196KB] -> in CB_IN0 (max BT=4 -> 131KB <= 139KB!), STO [6*4096] in CB_ARENA!
//    H_STAT: SUM [4*6*4096 = 98KB] in CB_ARENA!
constexpr uint32_t LN_SUM_OFF  = 0;
constexpr uint32_t LN_STO_OFF  = 0;              // in CB_ARENA on R_PHUB
constexpr uint32_t OWN_STO_OFF = 2 * xvla::T32;  // 8,192
constexpr uint32_t OWN_XS_OFF  = 8 * xvla::T32;  // 32,768
constexpr uint32_t OWN_I16_OFF = 12 * xvla::T32; // 49,152 (up to 8 bf16 tiles = 16 KB)

// 2) Attention phase (max BT=6 -> total 65 KB <= 204 KB!):
constexpr uint32_t AT_Q_OFF    = 0;       // 12 * 2048 = 24,576
constexpr uint32_t AT_KV_OFF   = 24576;   // 24 * 1088 = 26,112 -> align 53,248
constexpr uint32_t AT_SS_OFF   = 53248;   // 6 * 2048 = 12,288 -> 65,536
constexpr uint32_t AT_M_OFF    = 65536;   // 1 * 2048 = 2,048 -> 67,584
constexpr uint32_t AT_CTXO_OFF = 67584;   // 12 * 1088 = 13,056 -> 80,640

// 3) MLP + Owner Reduce phase (NON-OVERLAPPING inside 204 KB for BT <= 4!):
//    HG   : 0 .. 69,632       (64 * 1088 = 69,632)
//    H/DP : 69,632 .. 87,040  (16 * 1088 = 17,408 -> align 90,112)
//    RED  : 90,112 .. 124,928 (32 * 1088 = 34,816 <= 208,896!)
constexpr uint32_t ML_HG_OFF   = 0;
constexpr uint32_t ML_H_OFF    = 73728;
constexpr uint32_t ML_DP_OFF   = 73728;
constexpr uint32_t ML_RED_OFF  = 110592;

// ------------------------------------------------------------------ Sync words
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_STO_ARR  = 0;
constexpr uint32_t S_MR_FLAG  = 1;
constexpr uint32_t S_X_ARR    = 2;
constexpr uint32_t S_X_RDY    = 3;
constexpr uint32_t S_X_FLAG   = 4;
constexpr uint32_t S_KV_RDY   = 5;
constexpr uint32_t S_K_FLAG   = 6;
constexpr uint32_t S_V_FLAG   = 7;
constexpr uint32_t S_CTX_ARR  = 8;
constexpr uint32_t S_CTX_RDY  = 9;
constexpr uint32_t S_CTX_FLAG = 10;
constexpr uint32_t S_H_ARR    = 11;
constexpr uint32_t S_H_RDY    = 12;
constexpr uint32_t S_H_FLAG   = 13;
constexpr uint32_t S_RED_ARR  = 14;
constexpr uint32_t S_AUX_RDY  = 15;
constexpr uint32_t S_AUX_FLAG = 16;
constexpr uint32_t S_SRC0     = 20;  // 20..27
constexpr uint32_t S_WORDS    = 32;
constexpr uint32_t SYNC_BYTES = 2048;

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_BT       = 0;  // bart_mt (3 or 4)
constexpr uint32_t CT_TXT_T    = 1;  // bart_txt_t (1 or 2)
constexpr uint32_t CT_NAUX     = 2;  // num_cameras - 1 (1 for 2-cam LIBERO)
constexpr uint32_t CT_EPS      = 3;  // f32_bits(1e-5)
constexpr uint32_t CT_ACC      = 4;  // TensorAccessorArgs

// ------------------------------------------------------------------ Per-core runtime args (BRISC & NCRISC)
constexpr uint32_t A_ROLE    = 0;
constexpr uint32_t A_X       = 1;
constexpr uint32_t A_Y       = 2;
constexpr uint32_t A_HEAD    = 3;
constexpr uint32_t A_OWN_N   = 4;
constexpr uint32_t A_KG      = 5;
constexpr uint32_t A_NG      = 6;
constexpr uint32_t A_Q0_X    = 7;
constexpr uint32_t A_Q0_Y    = 8;
constexpr uint32_t A_K_X     = 9;
constexpr uint32_t A_K_Y     = 10;
constexpr uint32_t A_V_X     = 11;
constexpr uint32_t A_V_Y     = 12;
constexpr uint32_t A_PHUB_X  = 13;
constexpr uint32_t A_PHUB_Y  = 14;
constexpr uint32_t A_ROWL_X  = 15;
constexpr uint32_t A_ROWL_Y  = 16;
constexpr uint32_t A_ROW_X0  = 17;  // 17..20
constexpr uint32_t A_OWNX0   = 21;  // 21..24
constexpr uint32_t A_OWNY0   = 25;  // 25..28
constexpr uint32_t A_BANK    = 29;
constexpr uint32_t A_W8_OFF  = 30;
constexpr uint32_t A_W8_P    = 31;
constexpr uint32_t A_W16_OFF = 32;
constexpr uint32_t A_W16_P   = 33;
constexpr uint32_t N_RT_ARGS = 34;

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_H0_X     = 0;
constexpr uint32_t C_H0_Y     = 1;
constexpr uint32_t C_H1_X     = 2;
constexpr uint32_t C_H1_Y     = 3;
constexpr uint32_t C_HS_X     = 4;
constexpr uint32_t C_HS_Y     = 5;
constexpr uint32_t C_RQKV_X0  = 6;   // 6..9
constexpr uint32_t C_RMLP_X0  = 10;  // 10..13
constexpr uint32_t C_ROWN_X0  = 14;  // 14..17
constexpr uint32_t C_RALL_X0  = 18;  // 18..21
constexpr uint32_t C_IMG      = 22;  // bf16 [NUM_CAMS * 64, 1024] from Stage 1
constexpr uint32_t C_TXT      = 23;  // bf16 [TXT_T * 32, 1024] text_embeds + bart_pos[52..]
constexpr uint32_t C_BPOS0    = 24;  // bf16 [64, 1024] bart_pos[2..51]
constexpr uint32_t C_SPOS     = 25;  // bf16 [(BT + 2*NAUX) * 32, 1024] spt_pos_emb for dynamic ctx rows
constexpr uint32_t C_XCTX     = 26;  // bf16 [(spt_mt - 1) * 32, 1024] output -> Stage 3!
constexpr uint32_t C_MSK      = 27;  // bf16 [32, BT * 32] BART key attention mask
constexpr uint32_t C_CONST    = 28;  // bf16 [9 * 32, 32]
constexpr uint32_t C_W8       = 29;  // 8-bank striped bfp8 weight arena
constexpr uint32_t C_W16      = 30;  // 8-bank striped bf16 bias + Post-LN gamma/beta arena
constexpr uint32_t N_COMMON   = 31;

}  // namespace xp
