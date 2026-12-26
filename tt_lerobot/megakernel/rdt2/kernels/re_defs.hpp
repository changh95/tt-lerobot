// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (RDT2_EXPERT) persistent megakernel — Zero-Global-Barrier Continuous Depth-4 trid Engine:
//   - ZERO global barriers inside the N-step x 14-layer denoising loop!
//   - 100% 8-bank balanced continuous depth-4 trid bfp8 weight streaming on NCRISC (bank = y in 0..7 -> exact 3,048 pages/step/bank!)
//   - 100% L1-resident 14L bfp8 Cross-Attention KV cache (476 KiB on R_Q, loaded ONCE at boot for ALL N=1..16 steps!)
//   - 100% L1-resident fp32 residual CB_XRES + 100% L1-resident AdaLN MOD_TAB (up to 16 steps!)
//   - 88-core (11x8) 100% balanced systolic FFN: W13 (8 pages/core) -> vertical column H mcast -> W2 (4 pages/core) -> horizontal row reduce!
//   - Fused 64-core FC1 -> FC2 (zero 128-tile gather/broadcast!)
//   - Fixed 64B DRAM ctrl_buf [num_steps, dt_bits] -> zero-recapture runtime num_steps (1..16, default 5)!
#pragma once
#include <cstdint>
#include "rdt2_common.hpp"

#ifndef RDT2_NCOL
#define RDT2_NCOL 11
#endif

namespace re {

constexpr uint32_t NCOL = RDT2_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "RDT2_EXPERT runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;

// ------------------------------------------------------------------ RDT2-FM Action Expert constants (tiles)
constexpr uint32_t E_D = 32;         // 1024 / 32
constexpr uint32_t E_HQ = 8;         // 8 Q heads
constexpr uint32_t E_HKV = 4;        // 4 KV heads (GQA 2:1)
constexpr uint32_t E_HD = 4;         // head_dim 128 / 32
constexpr uint32_t E_I = 88;         // SwiGLU 2816 / 32 (= 11 * 8 exact!)
constexpr uint32_t E_F1 = 128;       // final fc1 4096 / 32 (= 64 * 2 exact!)
constexpr uint32_t E_L = 14;         // 14 RDT blocks
constexpr uint32_t NCH = 4;          // 4 cross-attention key chunks per head
constexpr uint32_t MAX_CHT = 4;      // <= 4 key tiles per chunk (bucket <= 512)
constexpr uint32_t MAX_STEPS = 16;
constexpr uint32_t MOD_VECS = E_L * 9 + 2;  // 128 AdaLN vectors per step

// Weight ring: 20 pages x 8 tiles = 160 bfp8 tiles (174,080 B)
constexpr uint32_t PAGE_TILES = 8;
constexpr uint32_t W8_PAGES = 20;
constexpr uint32_t W8_TILES = W8_PAGES * PAGE_TILES;  // 160
constexpr uint32_t KV_L1_TILES = E_L * 2 * MAX_CHT * E_HD;  // 14 * 32 = 448 bfp8 tiles (476 KiB)

// MODL1 layout (147,456 B):
//   [0 .. 131,072):  MOD_TAB (MAX_STEPS * 128 * 64 B = 131,072 B, bf16 T+S per owner)
//   [131,072 .. 147,456): EVEC (16,384 B = 256 x 64 B compact boot vectors: QK-norms + act/fc1 biases!)
//     EVEC slots (per core):
//       R_Q (x=0..3, y=0..7):     slots 0..13 = sa_nq_scaled[l, d], slots 14..27 = ca_nq_scaled[l, d], slots 28..29 = b_fc1[2]
//       R_OWNER (x=4..7, y=0..7): slots 0..13 = sa_nk[l, d] (y<4), slots 28..29 = b_fc1[2], slots 30..32 = b_a0, b_a1, b_a2
constexpr uint32_t MOD_STEP_BYTES = MOD_VECS * 64;             // 8,192 B/step
constexpr uint32_t MOD_MAX_BYTES  = MAX_STEPS * MOD_STEP_BYTES; // 131,072 B
constexpr uint32_t EVEC_OFF       = MOD_MAX_BYTES;
constexpr uint32_t EVEC_SLOTS     = 64;                         // 4,096 B
constexpr uint32_t MODL1_BYTES    = MOD_MAX_BYTES + EVEC_SLOTS * 64;  // 135,168 B
constexpr uint32_t EV_SA_NQ       = 0;   // 0..13 (R_Q) / 0..13 sa_nk (R_K)
constexpr uint32_t EV_CA_NQ       = 14;  // 14..27 (R_Q)
constexpr uint32_t EV_BFC1        = 28;  // 28..29 (R_COMP64)
constexpr uint32_t EV_BA0         = 30;  // 30..32 (R_OWNER)

// Per-step weight page counts (exact multiples of PAGE_TILES = 8!):
//   R_COMP64 (x=0..7, y=0..7):
//     act_adaptor: A2(2) + A3(2) = 4 pages
//     14 blocks:   QKV(4) + WO(2) + CQ(2) + CWO(2) + W13(8) + W2(4) = 22 pages/block * 14 = 308 pages
//     final_layer: FC1(8) = 8 pages
//     Total R_COMP64 = 320 pages/step!
//   R_FFN_EXTRA (x=8..10, y=0..7):
//     14 blocks:   W13(8) + W2(4) = 12 pages/block * 14 = 168 pages/step!
constexpr uint32_t W_PAGES_COMP64 = 320;
constexpr uint32_t W_PAGES_EXTRA  = 168;

// ------------------------------------------------------------------ Role bits
constexpr uint32_t R_COMP64   = 1u << 0;  // x=0..7,  y=0..7 (64 cores)
constexpr uint32_t R_FFN88    = 1u << 1;  // x=0..10, y=0..7 (88 cores)
constexpr uint32_t R_Q        = 1u << 2;  // x=0..3,  y=0..7 (32 cores: SA Q, CA chunk, WO/CQ/CWO K-half 0)
constexpr uint32_t R_OWNER    = 1u << 3;  // x=4..7,  y=0..7 (32 cores: residual owner, A1/A2/A3, WO/CQ/CWO K-half 1)
constexpr uint32_t R_K        = 1u << 4;  // x=4..7,  y=0..3 (16 cores: SA K)
constexpr uint32_t R_V        = 1u << 5;  // x=4..7,  y=4..7 (16 cores: SA V)
constexpr uint32_t R_QLEAD    = 1u << 6;  // x=0,     y=0..7 (8 cores: SA leader, CA merger, FC2 row leader)
constexpr uint32_t R_KLEAD    = 1u << 7;  // x=4,     y=0..3 (4 cores: SA K-norm leader)
constexpr uint32_t R_COLLEAD  = 1u << 8;  // x=0..10, y=0    (11 cores: vertical W13->W2 column H leader!)
constexpr uint32_t R_PHUB     = 1u << 9;  // x=0..3,  y=8    (4 cores: 8-owner partial RMS sq_sum hub)
constexpr uint32_t R_H0       = 1u << 10; // (NCOL-1, 9): ctrl, NOISE, RMS rstd, XN/A1/A2 hub, Euler a_t
constexpr uint32_t R_H1       = 1u << 11; // (NCOL-2, 9): CTX heads 0..3 hub -> R_Q
constexpr uint32_t R_H2       = 1u << 12; // (NCOL-3, 9): CTX heads 4..7 hub -> R_OWNER

// ------------------------------------------------------------------ Circular Buffers (0..30 < 32, strict 1P/1C!)
constexpr uint32_t CB_W8     = 0;   // bfp8 160: NCRISC -> UNPACK
constexpr uint32_t CB_IN0    = 1;   // bf16 32:  BRISC -> UNPACK (XN[32] / CTX_half[16] / A1/A2[32])
constexpr uint32_t CB_H      = 2;   // bf16 8:   BRISC -> UNPACK (vertical column H[8] for W2)
constexpr uint32_t CB_Q      = 3;   // bf16 4:   BRISC -> UNPACK (gathered SA/CA Q[4])
constexpr uint32_t CB_SA_KV  = 4;   // bf16 8:   BRISC -> UNPACK (SA leader [K(4) | V(4)])
constexpr uint32_t CB_KV_L1  = 5;   // bfp8 448: BRISC -> UNPACK (permanent 14L L1 Cross-KV!)
constexpr uint32_t CB_MSK    = 6;   // bf16 4:   BRISC -> UNPACK (permanent Cross-Attn chunk masks!)
constexpr uint32_t CB_MOD    = 7;   // bf16 4:   BRISC -> UNPACK (pre-zeroed row-0 expanded beta/gamma/gate/bias/norm!)
constexpr uint32_t CB_RSTD   = 8;   // fp32 1 UnpackToDestFp32: BRISC -> UNPACK (RMS/QK rstd, boot NOISE on H0)
constexpr uint32_t CB_RED    = 9;   // fp32 11 Default FPU: BRISC -> UNPACK (partials & sq reductions)
constexpr uint32_t CB_PART   = 10;  // bf16 12:  BRISC -> UNPACK (CA merger remote O[1..3])
constexpr uint32_t CB_PM     = 11;  // bf16 3:   BRISC -> UNPACK (CA merger remote m[1..3])
constexpr uint32_t CB_PL_IN  = 12;  // fp32 3 UnpackToDestFp32: BRISC -> UNPACK (CA merger remote l[1..3])
constexpr uint32_t CB_XT     = 13;  // bf16 1:   BRISC -> UNPACK (step a_t from H0 -> Owners)
constexpr uint32_t CB_BOOTW  = 14;  // bf16 3:   BRISC -> UNPACK (resident boot weights: [fc2_w0, fc2_w1, act_w0])
constexpr uint32_t CB_CPOS   = 15;  // fp32 1 UnpackToDestFp32: BRISC -> UNPACK (resident C_pos_reg[n] on Owner, b_fc2 on H0)
constexpr uint32_t CB_O16    = 16;  // bf16 4:   PACK -> BRISC
constexpr uint32_t CB_O32    = 17;  // fp32 4:   PACK -> BRISC
constexpr uint32_t CB_XRES   = 18;  // fp32 1 UnpackToDestFp32: PACK -> UNPACK (permanent Owner residual / H0 Euler a_t!)
constexpr uint32_t CB_HEAD   = 19;  // bf16 1:   PACK -> UNPACK (raw Q/K before QK-norm)
constexpr uint32_t CB_SS     = 20;  // bf16 4:   PACK -> UNPACK (attn scores / P)
constexpr uint32_t CB_M      = 21;  // bf16 1:   PACK -> UNPACK (local chunk m)
constexpr uint32_t CB_PL     = 22;  // fp32 1 UnpackToDestFp32: PACK -> UNPACK (local chunk l)
constexpr uint32_t CB_OP     = 23;  // bf16 4:   PACK -> UNPACK (local chunk O)
constexpr uint32_t CB_D      = 24;  // bf16 4:   PACK -> UNPACK (CA merger weights)
constexpr uint32_t CB_SCR    = 25;  // fp32 2 Default FPU: PACK -> UNPACK (local scratch)
constexpr uint32_t CB_FC1H   = 26;  // bf16 2:   PACK -> UNPACK (R_COMP64 SiLU(FC1) 2 tiles -> fused FC2!)
constexpr uint32_t CB_CONST  = 27;  // bf16 7:   BRISC -> UNPACK ([ONES, IDENT, ZERO, E0, SMASK, EMASK, RMASK24])
constexpr uint32_t CB_CTRL   = 28;  // raw 64B:  BRISC -> UNPACK ([num_steps, dt_bits])
constexpr uint32_t CB_MODL1  = 29;  // raw 135,168 B: BRISC private MOD_TAB + EVEC
constexpr uint32_t CB_SYNC   = 30;  // raw 2,048 B: sync words
constexpr uint32_t N_CBS     = 31;

// ------------------------------------------------------------------ Sync words (128 x 16 B = 2,048 B)
constexpr uint32_t STRIDE      = 16;
constexpr uint32_t S_XT_RDY    = 0;   // H0: 32 Owner a_t ready credits
constexpr uint32_t S_XT_FLAG   = 1;   // H0 -> Owners a_t flag
constexpr uint32_t S_R_FLAG    = 2;   // H0 -> Owners RMS rstd flag
constexpr uint32_t S_XN_RDY    = 3;   // H0: 64 or 88 compute XN ready credits
constexpr uint32_t S_XN_FLAG   = 4;   // H0 -> compute XN flag
constexpr uint32_t S_QKR_RDY   = 5;   // Q/K leader: 3 non-leader rstd ready credits
constexpr uint32_t S_QKR_FLAG  = 6;   // Q/K leader -> 4-core row rstd flag
constexpr uint32_t S_Q_RDY     = 7;   // Q leader: 3 non-leader Q ready credits
constexpr uint32_t S_Q_FLAG    = 8;   // Q leader -> 4-core row Q flag
constexpr uint32_t S_CTX_RDY   = 9;   // H1/H2: 32 compute CTX ready credits
constexpr uint32_t S_CTX_FLAG  = 10;  // H1/H2 -> 32 compute CTX flag
constexpr uint32_t S_COL_RDY   = 11;  // Col leader (x,0): 7 non-leader H ready credits
constexpr uint32_t S_COL_FLAG  = 12;  // Col leader -> 8-core col H flag
constexpr uint32_t S_PART_FLG  = 13;  // 1-to-1 partner partial flag (A2/A3/WO/CQ/CWO!)
constexpr uint32_t S_SRC0      = 14;  // 14..23: local flag write sources
// Ordered per-sender unicast flag arrays (ZERO atomic barriers, ZERO write barriers!):
constexpr uint32_t S_ST0       = 24;  // 24..31: 8 owners -> PHUB, or 4 PHUBs -> H0, or 8 FC2 row-leads -> H0
constexpr uint32_t S_QK0       = 32;  // 32..35: 4 Q/K sq -> leader
constexpr uint32_t S_Q0        = 36;  // 36..39: 4 Q -> leader
constexpr uint32_t S_SAKV0     = 40;  // 40..47: SA leader: K[0..3] (40..43) + V[0..3] (44..47) = 8 slots!
constexpr uint32_t S_PT0       = 48;  // 48..50: CA merger: 3 remote chunk parts (c = 1, 2, 3)
constexpr uint32_t S_CTX0      = 52;  // 52..55: H1/H2: 4 SA/CA leaders -> hub
constexpr uint32_t S_COL0      = 56;  // 56..63: Col leader: 8 vertical W13 tiles -> (x, 0)
constexpr uint32_t S_W20       = 64;  // 64..74: Owner: 11 row W2 partials -> Owner
constexpr uint32_t S_XN0       = 76;  // 76..107: H0: 32 Owner XN/A1/A2 arrivals
constexpr uint32_t S_FC20      = 108; // 108..115: QLEAD & H0: 8 FC2 partials
constexpr uint32_t S_WORDS     = 116;
constexpr uint32_t SYNC_BYTES  = 2048;
constexpr uint32_t CTRL_BYTES  = 64;

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_PT       = 0;
constexpr uint32_t CT_MAX_PT   = 1;
constexpr uint32_t CT_EPS_E    = 2;   // f32_bits(1e-5)
constexpr uint32_t CT_INV_ED   = 3;   // f32_bits(1.0 / 1024.0)
constexpr uint32_t CT_INV_HD   = 4;   // f32_bits(1.0 / 128.0)
constexpr uint32_t CT_ACC_TILE = 5;   // TensorAccessorArgs for TILE DRAM buffers (+ RM right after)

// ------------------------------------------------------------------ Per-core runtime args (BRISC & NCRISC)
constexpr uint32_t A_ROLE      = 0;
constexpr uint32_t A_X         = 1;
constexpr uint32_t A_Y         = 2;
constexpr uint32_t A_BANK      = 3;   // NCRISC DRAM bank (0..7)
constexpr uint32_t A_W8_OFF    = 4;   // NCRISC byte offset inside C_W8
constexpr uint32_t A_W8_PAGES  = 5;   // NCRISC pages/step (320 or 168 or 0)
constexpr uint32_t A_OWNER_N   = 6;   // 0..31 on R_OWNER
constexpr uint32_t A_KT0       = 7;   // CA chunk start key tile (R_Q)
constexpr uint32_t A_NKT       = 8;   // CA chunk key tiles (1..4, R_Q)
constexpr uint32_t A_PARTNER_X = 9;   // 1-to-1 partner NoC x, y: (x+4,y) for R_Q, (x-4,y) for R_OWNER
constexpr uint32_t A_PARTNER_Y = 10;
constexpr uint32_t A_QKLEAD_X  = 11;  // QK-norm leader (0, y) or (4, y)
constexpr uint32_t A_QKLEAD_Y  = 12;
constexpr uint32_t A_QKROW_X0  = 13;  // 13..16: 4-core Q/K row rect (0..3, y) or (4..7, y)
constexpr uint32_t A_QKROW_Y0  = 14;
constexpr uint32_t A_QKROW_X1  = 15;
constexpr uint32_t A_QKROW_Y1  = 16;
constexpr uint32_t A_SA0_X     = 17;  // R_K/R_V target SA leaders (0, 2g) & (0, 2g+1)
constexpr uint32_t A_SA0_Y     = 18;
constexpr uint32_t A_SA1_X     = 19;
constexpr uint32_t A_SA1_Y     = 20;
constexpr uint32_t A_PHUB_X    = 21;  // Owner's PHUB NoC x, y (or PHUB's slot in H0)
constexpr uint32_t A_PHUB_Y    = 22;
constexpr uint32_t A_PHUB_SLOT = 23;
constexpr uint32_t A_COLL_X    = 24;  // Vertical W13->W2 column leader (x, 0)
constexpr uint32_t A_COLL_Y    = 25;
constexpr uint32_t A_COL_X0    = 26;  // 26..29: 7-dest non-leader column (x, 1)..(x, 7)
constexpr uint32_t A_COL_Y0    = 27;
constexpr uint32_t A_COL_X1    = 28;
constexpr uint32_t A_COL_Y1    = 29;
constexpr uint32_t A_OWNX0     = 30;  // 30..33: 4 Owners in this row y: (4..7, y) NoC x
constexpr uint32_t A_OWNY0     = 34;  // 34..37: 4 Owners in this row y: (4..7, y) NoC y
constexpr uint32_t A_ROWL_X    = 38;  // Row leader (0, y) NoC x, y (for Phase 2 FC2 reduce!)
constexpr uint32_t A_ROWL_Y    = 39;
constexpr uint32_t A_N         = 40;

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_W8        = 0;   // 8-bank bfp8 continuous weight arena
constexpr uint32_t C_K_ALL     = 1;   // bfp8 [14 * 4 * MAX_PT * 32, 128] from Stage 2!
constexpr uint32_t C_V_ALL     = 2;   // bfp8 [14 * 4 * MAX_PT * 32, 128] from Stage 2!
constexpr uint32_t C_MASK      = 3;   // bf16 [32, PT * 32] cross-attn key mask
constexpr uint32_t C_MOD_TAB   = 4;   // bf16 RM [MAX_STEPS * 128 * 32, 32] (64B pages: (step*128 + v)*32 + owner_n)
constexpr uint32_t C_EVEC      = 5;   // bf16 RM [64 * 64, 32] (64B pages: comp64_id * 64 + slot)
constexpr uint32_t C_BOOTW     = 6;   // bf16 TILE [64 * 3, 32]: comp64_id * 3 + {fc2_w0, fc2_w1, act_w0}
constexpr uint32_t C_CPOS      = 7;   // fp32 TILE [33, 32]: 0..31 = C_pos_reg[n], 32 = b_fc2
constexpr uint32_t C_NOISE     = 8;   // fp32 TILE [32, 32]
constexpr uint32_t C_OUT       = 9;   // fp32 TILE [32, 32]
constexpr uint32_t C_CTRL      = 10;  // uint32 RM [16] (64B): [num_steps, dt_bits]
constexpr uint32_t C_CONST     = 11;  // bf16 TILE [32, 7 * 32]
constexpr uint32_t C_H0_X      = 12;
constexpr uint32_t C_H0_Y      = 13;
constexpr uint32_t C_H1_X      = 14;
constexpr uint32_t C_H1_Y      = 15;
constexpr uint32_t C_H2_X      = 16;
constexpr uint32_t C_H2_Y      = 17;
constexpr uint32_t C_RCOMP_X0  = 18;  // 18..21: 64-core (0,0)..(7,7)
constexpr uint32_t C_RFFN_X0   = 22;  // 22..25: 88-core (0,0)..(10,7)
constexpr uint32_t C_RQ_X0     = 26;  // 26..29: 32-core (0,0)..(3,7)
constexpr uint32_t C_ROWN_X0   = 30;  // 30..33: 32-core (4,0)..(7,7)
constexpr uint32_t C_RALL_X0   = 34;  // 34..37: all NCORES (0,0)..(NCOL-1,9)
constexpr uint32_t C_N         = 38;

}  // namespace re
