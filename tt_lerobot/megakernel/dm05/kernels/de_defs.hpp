// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (DM05_EXPERT) persistent megakernel v2 — zero-barrier 64-core continuous dataflow engine!
//   - ZERO global barriers inside the N-step x 34-layer denoising loop (down from 3,090!)
//   - Continuous depth-4 trid per-core single-bank bfp8 weight streaming on NCRISC (100% 8-bank balanced!)
//   - 64 active compute cores on ALL 4 matmuls: K_QKV (64), K_O (64, 2-way K-split), K_GU (64), K_DOWN (64, 8-way)
//   - 32-core chunk-parallel FlashAttention (8 Q heads x 4 chunks) with GQA 2:1 deduplicated bfp8 KV prefetch
//   - Compact 1-row L1-resident AdaRMSNorm MOD_TAB + EVEC + RoPE + W_in/W_out (0 non-weight/KV DRAM reads in loop!)
//   - Fixed 64B DRAM control buffer (num_steps, dt_bits) -> reconfigure_runtime_steps NEVER invalidates Metal traces!
#pragma once
#include <cstdint>
#include "dm05_common.hpp"

#ifndef DM05_NCOL
#define DM05_NCOL 11
#endif

namespace de {

constexpr uint32_t NCOL = DM05_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "DM05_EXPERT runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;

// ------------------------------------------------------------------ Gemma3-1B Action Expert constants (tiles)
constexpr uint32_t E_D = 32;        // 1024 / 32
constexpr uint32_t E_HQ = 8;        // 8 Q heads
constexpr uint32_t E_HKV = 4;       // 4 KV heads (GQA 2:1)
constexpr uint32_t E_GQA = 2;
constexpr uint32_t E_HD = 8;        // head_dim 256 / 32
constexpr uint32_t E_NQ = 64;       // 8 * 8 (2048)
constexpr uint32_t E_NKV = 32;      // 4 * 8 (1024)
constexpr uint32_t E_I = 128;       // MLP 4096 / 32
constexpr uint32_t E_L = 34;        // 34 layers
constexpr uint32_t MAX_STEPS = 16;
constexpr uint32_t NCH = 4;         // 4 key chunks per Q head (all buckets have CHT <= 7!)
constexpr uint32_t PAGE_TILES = 8;
constexpr uint32_t W8_PAGES = 40;   // 320 bfp8 tiles = 348 KB (> 1 full layer continuous depth-4 trid ring!)
constexpr uint32_t MOD_VECS_PER_STEP = E_L * 6 + 2;  // 206 vectors x 64 B = 13,184 B/step/owner
constexpr uint32_t MOD_STEP_BYTES = MOD_VECS_PER_STEP * 64;   // 13,184 B (64B aligned)
constexpr uint32_t MOD_MAX_BYTES = MAX_STEPS * MOD_STEP_BYTES; // 210,944 B
constexpr uint32_t EVEC_BYTES = E_L * 2 * 64;                  // 4,352 B (64B aligned)

FORCE_INLINE constexpr bool layer_is_full(uint32_t l) { return ((l + 1) % 6) == 0; }

// ------------------------------------------------------------------ role bits
constexpr uint32_t R_COMPUTE = 1u << 0;   // x=0..7, y=0..7 (64 cores): QKV, O, GU, DOWN
constexpr uint32_t R_Q = 1u << 1;         // x=0..3, y=0..7 (32 cores): Q pair, ATTN unit, O_P0
constexpr uint32_t R_K = 1u << 2;         // x=4..7, y=0..3 (16 cores): K pair
constexpr uint32_t R_V = 1u << 3;         // x=4..7, y=4..7 (16 cores): V pair
constexpr uint32_t R_QLEAD = 1u << 4;     // x=0,    y=0..7 (8 cores):  Q norm/mcast, ATTN merger, MLP row leader
constexpr uint32_t R_KLEAD = 1u << 5;     // x=4,    y=0..3 (4 cores):  K norm leader
constexpr uint32_t R_KVREAD = 1u << 6;    // x=0..3, even y (16 cores): GQA 2:1 prefix KV DRAM reader -> (x, y+1)
constexpr uint32_t R_LASTCH = 1u << 7;    // x=3,    y=0..7 (8 cores):  receives suffix K_s / V_s
constexpr uint32_t R_OWNER = 1u << 8;     // x=4..7, y=0..7 (32 cores): residual owner, K_IN, O_P1, AdaRMSNorm, DOWN reduce
constexpr uint32_t R_PHUB = 1u << 9;      // x=8,    y=0..3 (4 cores):  8-owner partial RMS sq_sum hub
constexpr uint32_t R_H0 = 1u << 10;       // (NCOL-1, 9): boot ctrl, RMS rstd, XN hub, K_OUT + Euler x_t
constexpr uint32_t R_H1 = 1u << 11;       // (NCOL-2, 9): CTX heads 0..3 hub -> R_Q (O_P0)
constexpr uint32_t R_H2 = 1u << 12;       // (NCOL-3, 9): CTX heads 4..7 hub -> R_OWNER (O_P1)

// ------------------------------------------------------------------ circular buffers (0..31, strictly 1P/1C!)
constexpr uint32_t CB_IN0 = 0;      // bfp8 RT*32: XN (32*RT) or CTX_half (32*RT)
constexpr uint32_t CB_W8 = 1;       // bfp8 W8_PAGES*8: continuous depth-4 trid bfp8 weight ring (NCRISC -> UNPACK)
constexpr uint32_t CB_RSTD = 2;     // fp32 RT (UnpackToDestFp32): RMS or QK-Norm rstd (BRISC -> UNPACK)
constexpr uint32_t CB_MOD = 3;      // bf16 4: expanded row-0 modulation / QK-norm / step x_t (BRISC -> UNPACK)
constexpr uint32_t CB_TAB = 4;      // bf16 8*RT: resident RoPE [sl(4*RT) | fu(4*RT)] (BRISC -> UNPACK)
constexpr uint32_t CB_HEAD = 5;     // bf16 2*RT: pre-QK-norm (x_d, x_{d+4}) (PACK -> UNPACK)
constexpr uint32_t CB_QKVO = 6;     // bf16 2*RT: post-RoPE Q/K/V, non-merger attn m, H0 bf16(x_t) (PACK -> BRISC)
constexpr uint32_t CB_Q = 7;        // bf16 8*RT: gathered Q head (BRISC -> UNPACK)
constexpr uint32_t CB_KSV = 8;      // bf16 16*RT: gathered suffix [K_s(8*RT) | V_s(8*RT)] (BRISC -> UNPACK)
constexpr uint32_t CB_KV = 9;       // bfp8 2*MAX_CHT*8: prefetched prefix [K(d,i) | V(i,d)] (BRISC -> UNPACK)
constexpr uint32_t CB_MSK = 10;     // bf16 MAX_CHT*RT: resident chunk attention masks (BRISC -> UNPACK)
constexpr uint32_t CB_SS = 11;      // bf16 8: attn scores / P (PACK -> UNPACK)
constexpr uint32_t CB_M = 12;       // bf16 1: attn chunk rowmax (PACK -> UNPACK)
constexpr uint32_t CB_OP = 13;      // bf16 8: attn chunk O (PACK -> BRISC non-merger, PACK -> UNPACK merger)
constexpr uint32_t CB_PL = 14;      // fp32 1 (UnpackToDestFp32): attn chunk l (PACK -> BRISC / PACK -> UNPACK)
constexpr uint32_t CB_PART = 15;    // bf16 24: merger remote O parts (BRISC -> UNPACK)
constexpr uint32_t CB_PM = 16;      // bf16 3: merger remote m parts (BRISC -> UNPACK)
constexpr uint32_t CB_PL_IN = 17;   // fp32 3 (UnpackToDestFp32): merger remote l parts (BRISC -> UNPACK)
constexpr uint32_t CB_D = 18;       // bf16 4: merger col-0 weights (PACK -> UNPACK)
constexpr uint32_t CB_CTXO = 19;    // bfp8 8: merger ctx output -> H1/H2 (PACK -> BRISC)
constexpr uint32_t CB_XRES = 20;    // fp32 RT (UnpackToDestFp32): Owner residual / H0 Euler x_t (PACK -> UNPACK)
constexpr uint32_t CB_TMP = 21;     // fp32 RT (UnpackToDestFp32): Owner pre-postnorm tmp (PACK -> UNPACK)
constexpr uint32_t CB_XS = 22;      // bfp8 RT: Owner XN output -> H0 (PACK -> BRISC)
constexpr uint32_t CB_H = 23;       // bfp8 2*RT: MLP GU output -> row leader (PACK -> BRISC)
constexpr uint32_t CB_HG = 24;      // bfp8 16*RT: MLP row H (BRISC -> UNPACK)
constexpr uint32_t CB_DP = 25;      // fp32 4*RT: MLP DOWN partials -> 4 Owners (PACK -> BRISC)
constexpr uint32_t CB_RED = 26;     // fp32 8*RT (FPU operand): QK sq / O partial / DOWN partials / phub / H0 stats
constexpr uint32_t CB_STO = 27;     // fp32 RT: QK sq/rstd / O partial / RMS sq/rstd / final C_OUT (PACK -> BRISC)
constexpr uint32_t CB_BIAS = 28;    // bf16 33: Owner [W_in, b_in] / H0 [W_out(32), b_out(1)] (BRISC -> UNPACK)
constexpr uint32_t CB_CONST = 29;   // bf16 3: resident [ONES, IDENT, ZERO] (BRISC -> UNPACK)
constexpr uint32_t CB_CTRL = 30;    // raw 64B: [num_steps, dt_bits] broadcast at boot (BRISC -> UNPACK)
constexpr uint32_t CB_SYNC = 31;    // raw: sync words (first 1024 B) + L1-resident compact MOD_TAB & EVEC!
constexpr uint32_t N_CBS = 32;

// ------------------------------------------------------------------ sync words (cumulative, 16B stride)
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_XT_RDY = 0;
constexpr uint32_t S_XT_FLAG = 1;
constexpr uint32_t S_ST_ARR = 2;     // phub (8 owners) & H0 (4 phubs) sq_sum arrivals
constexpr uint32_t S_R_FLAG = 3;     // H0 -> Owners RMS rstd flag
constexpr uint32_t S_XN_ARR = 4;     // H0: 32 Owner XN arrivals
constexpr uint32_t S_XN_RDY = 5;     // H0: 64 compute XN ready credits
constexpr uint32_t S_XN_FLAG = 6;    // H0 -> 64 compute XN flag
constexpr uint32_t S_QK_ARR = 7;     // Q/K lead: 4 sq arrivals
constexpr uint32_t S_QKR_RDY = 8;    // Q/K lead: 3 non-lead rstd ready credits
constexpr uint32_t S_QKR_FLAG = 9;   // Q/K lead -> 4-core row rstd flag
constexpr uint32_t S_Q_ARR = 10;     // Q lead: 4 Q pair arrivals
constexpr uint32_t S_Q_RDY = 11;     // Q lead: 3 non-lead Q ready credits
constexpr uint32_t S_Q_FLAG = 12;    // Q lead -> 4-core row Q flag
constexpr uint32_t S_KSV_ARR = 13;   // R_LASTCH: 8 K/V pair arrivals
constexpr uint32_t S_KV_RDY = 14;    // R_KVREAD: 1 odd-row ready credit
constexpr uint32_t S_KV_FLAG = 15;   // R_KVREAD -> odd-row KV flag
constexpr uint32_t S_PART_ARR = 16;  // R_MERGER: 3 remote chunk part arrivals
constexpr uint32_t S_PRT_FLAG = 17;  // R_MERGER -> 3 non-mergers row-1 free flag (RT==2)
constexpr uint32_t S_CTX_ARR = 18;   // H1/H2: 4*RT merger CTX arrivals
constexpr uint32_t S_CTX_RDY = 19;   // H1/H2: 32 compute CTX ready credits
constexpr uint32_t S_CTX_FLAG = 20;  // H1/H2 -> 32 compute CTX flag
constexpr uint32_t S_OPART_ARR = 21; // R_OWNER: 1 O_P0 partial arrival
constexpr uint32_t S_H_ARR = 22;     // R_ROWLEAD: 8 GU arrivals
constexpr uint32_t S_H_RDY = 23;     // R_ROWLEAD: 7 non-lead H ready credits
constexpr uint32_t S_H_FLAG = 24;    // R_ROWLEAD -> row H flag
constexpr uint32_t S_DOWN_ARR = 25;  // unused (replaced by per-slot S_DN0..7)
constexpr uint32_t S_SRC0 = 26;      // 26..35: local mcast & unicast flag source words
constexpr uint32_t S_ST0 = 36;       // 36..43: 8 owner->phub & 4 phub->H0 ordered unicast slots
constexpr uint32_t S_QK0 = 44;       // 44..47: 4 Q/K sq -> lead ordered unicast slots
constexpr uint32_t S_Q0 = 48;        // 48..51: 4 Q pair -> qlead ordered unicast slots
constexpr uint32_t S_PT0 = 52;       // 52..54: 3 attn part -> merger ordered unicast slots
constexpr uint32_t S_H0 = 55;        // 55..62: 8 GU -> rowlead ordered unicast slots
constexpr uint32_t S_DN0 = 63;       // 63..70: 8 DOWN kg -> owner ordered unicast slots
constexpr uint32_t S_XN0 = 71;       // 71..102: 32 Owner XN -> H0 ordered unicast slots
constexpr uint32_t S_WORDS = 104;
constexpr uint32_t SYNC_BYTES = 2048;  // 64B-aligned (>= S_WORDS * STRIDE = 1664 B)
constexpr uint32_t CTRL_BYTES = 64;
constexpr uint32_t SYNC_TOTAL_BYTES = SYNC_BYTES + MOD_MAX_BYTES + EVEC_BYTES;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_PT = 0;
constexpr uint32_t CT_MAX_PT = 1;
constexpr uint32_t CT_RT = 2;
constexpr uint32_t CT_MAX_CHT = 3;   // ceil((PT + RT) / 4) <= 7
constexpr uint32_t CT_EPS_E = 4;     // f32_bits(1e-6)
constexpr uint32_t CT_INV_ED = 5;    // f32_bits(1.0 / 1024.0)
constexpr uint32_t CT_INV_HD = 6;    // f32_bits(1.0 / 256.0)
constexpr uint32_t CT_ACC = 7;

// ------------------------------------------------------------------ per-core runtime args (BRISC & NCRISC)
constexpr uint32_t A_ROLE = 0;
constexpr uint32_t A_X = 1;
constexpr uint32_t A_Y = 2;
constexpr uint32_t A_QKV_D = 3;      // 0..3 (pair index inside head)
constexpr uint32_t A_QKV_H = 4;      // Q: 0..7, K: 0..3, V: 0..3
constexpr uint32_t A_ATT_G = 5;      // KV head 0..3
constexpr uint32_t A_ATT_C = 6;      // chunk 0..3
constexpr uint32_t A_KT0 = 7;        // chunk start key tile
constexpr uint32_t A_CHN = 8;        // chunk total key tiles (npre + nsuf)
constexpr uint32_t A_NPRE = 9;       // chunk prefix key tiles
constexpr uint32_t A_QKLEAD_X = 10;  // QK-norm leader NoC x, y
constexpr uint32_t A_QKLEAD_Y = 11;
constexpr uint32_t A_QKROW_X0 = 12;  // 12..15: 4-core Q/K row rect (for QK-norm rstd & Q mcast)
constexpr uint32_t A_QKROW_Y0 = 13;
constexpr uint32_t A_QKROW_X1 = 14;
constexpr uint32_t A_QKROW_Y1 = 15;
constexpr uint32_t A_KVPEER_X = 16;  // R_KVREAD: odd-row (x,y+1); odd-row: R_KVREAD (x,y-1)
constexpr uint32_t A_KVPEER_Y = 17;
constexpr uint32_t A_KSV0_X = 18;    // R_K/R_V: target R_LASTCH (3, 2*g) & (3, 2*g+1)
constexpr uint32_t A_KSV0_Y = 19;
constexpr uint32_t A_KSV1_X = 20;
constexpr uint32_t A_KSV1_Y = 21;
constexpr uint32_t A_OP1_X = 22;     // R_O_P0: partner Owner (x+4, y)
constexpr uint32_t A_OP1_Y = 23;
constexpr uint32_t A_OWNER_N = 24;   // 0..31
constexpr uint32_t A_PHUB_X = 25;    // Owner's phub NoC x, y
constexpr uint32_t A_PHUB_Y = 26;
constexpr uint32_t A_PHUB_SLOT = 27; // Owner's slot 0..7 in phub, or phub's slot 0..3 in H0
constexpr uint32_t A_ROWL_X = 28;    // MLP row leader (0, y)
constexpr uint32_t A_ROWL_Y = 29;
constexpr uint32_t A_MROW_X0 = 30;   // 30..33: 7-dest non-leader MLP row (1, y)..(7, y)
constexpr uint32_t A_MROW_Y0 = 31;
constexpr uint32_t A_MROW_X1 = 32;
constexpr uint32_t A_MROW_Y1 = 33;
constexpr uint32_t A_OWNX0 = 34;     // 34..37: 4 DOWN target owners (4+i, x)
constexpr uint32_t A_OWNY0 = 38;     // 38..41
constexpr uint32_t A_BANK = 42;      // NCRISC single-bank weight stream
constexpr uint32_t A_W8_OFF = 43;
constexpr uint32_t A_W8_PAGES = 44;
constexpr uint32_t N_RT_ARGS = 45;

// ------------------------------------------------------------------ common runtime args (BRISC & NCRISC)
constexpr uint32_t C_H0_X = 0;
constexpr uint32_t C_H0_Y = 1;
constexpr uint32_t C_H1_X = 2;
constexpr uint32_t C_H1_Y = 3;
constexpr uint32_t C_H2_X = 4;
constexpr uint32_t C_H2_Y = 5;
constexpr uint32_t C_RCOMP_X0 = 6;   // 6..9:   (0,0)..(7,7) 64 dests
constexpr uint32_t C_ROP0_X0 = 10;   // 10..13: (0,0)..(3,7) 32 dests
constexpr uint32_t C_ROWN_X0 = 14;   // 14..17: (4,0)..(7,7) 32 dests
constexpr uint32_t C_RALL_X0 = 18;   // 18..21: whole grid (NCORES - 1 dests)
constexpr uint32_t C_CTRL = 22;      // 64B DRAM [num_steps, dt_bits]
constexpr uint32_t C_NOISE = 23;
constexpr uint32_t C_OUT = 24;
constexpr uint32_t C_K_ALL = 25;     // bfp8 [34 * MAX_PT * 32, 1024]
constexpr uint32_t C_V_ALL = 26;     // bfp8 [34 * MAX_PT * 32, 1024]
constexpr uint32_t C_PMASK = 27;     // bf16 [32, PT*32]
constexpr uint32_t C_SMASK = 28;     // bf16 [RT*32, RT*32]
constexpr uint32_t C_COS_SL = 29;    // bf16 [RT*32, 256]
constexpr uint32_t C_SIN_SL = 30;
constexpr uint32_t C_COS_FU = 31;
constexpr uint32_t C_SIN_FU = 32;
constexpr uint32_t C_MOD_COMP = 33;  // bf16 ROW_MAJOR [32 * MAX_STEPS, 206 * 32]
constexpr uint32_t C_EVEC_COMP = 34; // bf16 ROW_MAJOR [8, 34 * 2 * 32]
constexpr uint32_t C_WIN = 35;       // bf16 TILE [32 * 32, 32] (32 tiles)
constexpr uint32_t C_BIN = 36;       // bf16 TILE [32 * 32, 32] (32 tiles)
constexpr uint32_t C_WOUT = 37;      // bf16 TILE [32 * 32, 32] (32 tiles)
constexpr uint32_t C_BOUT = 38;      // bf16 TILE [32, 32] (1 tile)
constexpr uint32_t C_CONST = 39;     // bf16 TILE [32, 3*32]
constexpr uint32_t C_W8 = 40;        // bfp8 8-bank continuous arena!
constexpr uint32_t N_COMMON_ARGS = 41;

}  // namespace de
