// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (G05_EXPERT) persistent megakernel — zero-barrier continuous depth-4 trid dataflow engine!
//   - ZERO global barriers inside the N-step x 24-layer denoising loop (1,950 -> 0!)
//   - 100.0% exact 8-bank balanced continuous per-core weight streams on NCRISC (304 pages/bank/layer!)
//   - Permanent L1-resident 6-layer bfp8 KV caches on 8 R_ATTN cores (0 KV DRAM reads in Expert!)
//   - Permanent L1-resident compact AdaRMS table on 32 R_OWNER cores via hardware BroadcastType::ROW
//     (95.7 MB -> 0.15 MB, 0 AdaRMS DRAM reads in loop!)
//   - Permanent L1-resident compact QK-Norm weights + RoPE on 10 R_ATTN|R_KNORM cores (0 DRAM reads in loop!)
//   - Fused L1-to-L1 QKV (80 cores) -> QK-Norm + partial RoPE -> FlashAttn + sigmoid(Gate) (0 DRAM scratch!)
//   - Fixed 64B DRAM ctrl_buf [num_steps, dt_bits] -> reconfigure_runtime_steps NEVER invalidates Metal traces!
#pragma once
#include <cstdint>
#include "g05_common.hpp"

#ifndef G05_NCOL
#define G05_NCOL 11
#endif

namespace ge {

constexpr uint32_t NCOL = G05_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "G05_EXPERT runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;

// ------------------------------------------------------------------ Action Expert constants (tiles, RT = 1)
constexpr uint32_t E_D = 32;          // hidden 1024
constexpr uint32_t E_I = 128;         // MLP 4096
constexpr uint32_t E_L = 24;          // 24 layers
constexpr uint32_t E_HQ = 8;          // 8 Q heads
constexpr uint32_t E_HKV = 2;         // 2 KV heads (GQA 4:1)
constexpr uint32_t E_GQA = 4;
constexpr uint32_t E_HD = 8;          // head_dim 256
constexpr uint32_t E_NQ = 64;         // 8 * 8
constexpr uint32_t E_NKV = 16;        // 2 * 8
constexpr uint32_t E_N_FULL = 6;      // cross layers {3, 7, 11, 15, 19, 23}
constexpr uint32_t E_ADA_VECS = 146;  // 24 * 6 + 2
constexpr uint32_t E_ADA_TILES = 73;  // 16 * 146 / 32 = 73 tiles per Owner
constexpr uint32_t MAX_STEPS = 16;

constexpr uint32_t PAGE_TILES = 8;
constexpr uint32_t W8_PAGES = 24;     // 192 bfp8 tiles = 209 KB continuous ring!

FORCE_INLINE bool is_cross_layer(uint32_t l) { return (l & 3u) == 3u; }
FORCE_INLINE uint32_t full_idx(uint32_t l) { return l >> 2; }

// ------------------------------------------------------------------ role bits
constexpr uint32_t R_QKV_QG = 1u << 0;   // x=0..7,  y=0..7  (64 cores): Q[y, x] & Gate[y, x]
constexpr uint32_t R_QKV_KV = 1u << 1;   // x=0..7,  y=8..9  (16 cores): K[y-8, x] & V[y-8, x]
constexpr uint32_t R_ATTN = 1u << 2;     // x=0,     y=0..7  (8 cores):  Q-Norm + RoPE + FlashAttn + sigmoid(Gate)
constexpr uint32_t R_KNORM = 1u << 3;    // x=0,     y=8..9  (2 cores):  K-Norm + RoPE + 1D col mcast K|V_self
constexpr uint32_t R_MLP = 1u << 4;      // x=0..7,  y=0..7  (64 cores): GU (2 pairs) + DOWN (4 cols, K=16)
constexpr uint32_t R_ROWLEAD = 1u << 5;  // x=0,     y=0..7  (8 cores):  MLP row 16-tile H gather + 1D row mcast
constexpr uint32_t R_OWNER = 1u << 6;    // x=7..10, y=0..7  (32 cores): permanent residual, IN, O, DOWN_REDUCE, ADANORM
constexpr uint32_t R_H0 = 1u << 7;       // (NCOL-1, 9): RMS rstd hub, xn mcast hub, K_OUT + Euler x_t
constexpr uint32_t R_H1 = 1u << 8;       // (NCOL-2, 9): ctx gather -> 1-packet mcast to 32 Owners

// ------------------------------------------------------------------ circular buffers (0..31)
// Uniform CBs (0..23): IDENTICAL L1 base address on ALL 110 cores!
constexpr uint32_t CB_IN0 = 0;      // bfp8 32: shared xn (H0, RQKV, RMLP)
constexpr uint32_t CB_W8 = 1;       // bfp8 W8_PAGES*8: continuous depth-4 trid bfp8 weight ring
constexpr uint32_t CB_RSTD = 2;     // fp32 1 (UnpackToDestFp32): H0-multicast rstd -> Owners
constexpr uint32_t CB_QKVO = 3;     // bf16 2: QKV [Q|Gate]/[K|V] staging & Owner x staging -> H0 CB_STAT
constexpr uint32_t CB_TAB = 4;      // bf16 10: resident RoPE(4)+qknorm(6) on x=0; b_in+W_in on Owners; b_out on H0
constexpr uint32_t CB_Q = 5;        // bf16 16: [Q_raw(8)|Gate(8)] on R_ATTN; [K_raw(8)|V(8)] on R_KNORM
constexpr uint32_t CB_KSV = 6;      // bf16 16: [K_self(8)|V_self(8)] on R_ATTN & R_KNORM
constexpr uint32_t CB_KV = 7;       // bfp8 1: placeholder re-pointed per cross layer into CB_KVSTORE
constexpr uint32_t CB_MSK = 8;      // bf16 9: resident [pmask(PT)|zero(1)] on R_ATTN
constexpr uint32_t CB_SS = 9;       // bf16 10: attn scores / P
constexpr uint32_t CB_M = 10;       // bf16 2: attn chunk row max
constexpr uint32_t CB_PL = 11;      // fp32 2 (UnpackToDestFp32): attn L sum / H0 boot [noise, dim_mask]
constexpr uint32_t CB_D = 12;       // bf16 2: attn 2-chunk merge weights
constexpr uint32_t CB_CTXO = 13;    // bfp8 8: R_ATTN ctx[h, 0..7] -> H1
constexpr uint32_t CB_XRES = 14;    // fp32 1 (UnpackToDestFp32): Owner residual / H0 Euler x_t
constexpr uint32_t CB_H = 15;       // bfp8 2: MLP h[2] -> RowLead & Owner xn[1] -> H0 CB_IN0
constexpr uint32_t CB_HG = 16;      // bfp8 16: MLP row 16 h tiles (K_DOWN in0)
constexpr uint32_t CB_DP = 17;      // bf16 4: MLP DOWN 4 partials -> 4 Owners
constexpr uint32_t CB_SCR = 18;     // fp32 2 (FPU): H0 RMS / QKNORM sq_sum & rstd
constexpr uint32_t CB_ROUT = 19;    // fp32 1: H0 rstd / final x_t output staging
constexpr uint32_t CB_XT32 = 20;    // fp32 1 (FPU): H0 -> Owner Euler x_t
constexpr uint32_t CB_CONST = 21;   // bf16 3: resident [ONES, IDENT, ZERO]
constexpr uint32_t CB_SYNC = 22;    // raw: sync words
constexpr uint32_t CB_CTRL = 23;    // raw 64B: [num_steps, dt_bits, h0_stat_addr, h1_ctx_addr, owner_red_addr]
// Role-specific CBs (24..31): allocated ONLY on their owning roles (keeps R_ATTN L1 <= 1.27 MB at l128!)
constexpr uint32_t CB_CTX = 24;     // bfp8 64: on R_H1 | R_OWNER (exact same L1 base on both!)
constexpr uint32_t CB_STAT = 25;    // bf16 32: on R_H0 (RMS x gather)
constexpr uint32_t CB_W16 = 26;     // bf16 32: on R_H0 (resident W_out)
constexpr uint32_t CB_RED = 27;     // bf16 8:  on R_OWNER (DOWN 8 partials)
constexpr uint32_t CB_ADA_RAW = 28; // bf16 73: on R_OWNER (compact L1-resident AdaRMS table!)
constexpr uint32_t CB_OP = 29;      // bf16 16 (PT==8) or 1: on R_ATTN (2-chunk O parts)
constexpr uint32_t CB_QN = 30;      // bf16 8:  on R_ATTN (TRISC-local Q_norm[0..7])
constexpr uint32_t CB_KVSTORE = 31; // bfp8 6*2*PT*8: on R_ATTN (all 6 cross-layer KV caches in L1!)
constexpr uint32_t N_CBS = 32;

// ------------------------------------------------------------------ sync words (cumulative, 16B stride)
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_XT_RDY = 0;
constexpr uint32_t S_XT_FLAG = 1;
constexpr uint32_t S_X_ARR = 2;     // H0: 32 Owner x arrivals for RMS
constexpr uint32_t S_R_FLAG = 3;    // Owners: rstd multicast landed
constexpr uint32_t S_XN_ARR = 4;    // H0: 32 Owner xn arrivals
constexpr uint32_t S_QKV_RDY = 5;   // H0: 80 RQKV cores ready for xn1
constexpr uint32_t S_QKV_FLAG = 6;  // RQKV: xn1 multicast landed
constexpr uint32_t S_MLP_RDY = 7;   // H0: 64 RMLP cores ready for xn2
constexpr uint32_t S_MLP_FLAG = 8;  // RMLP: xn2 multicast landed
constexpr uint32_t S_QG_ARR = 9;    // R_ATTN / R_KNORM: 7 remote Q|Gate or K|V arrivals
constexpr uint32_t S_KSV_FLAG = 10; // R_ATTN: K_self|V_self multicast landed
constexpr uint32_t S_CTX_ARR = 11;  // H1: 8 R_ATTN ctx arrivals
constexpr uint32_t S_CTX_RDY = 12;  // H1: 32 Owner ready for ctx
constexpr uint32_t S_CTX_FLAG = 13; // Owners: ctx multicast landed
constexpr uint32_t S_H_ARR = 14;    // R_ROWLEAD: 7 remote h arrivals
constexpr uint32_t S_H_RDY = 15;    // R_ROWLEAD: 7 remote cores ready for CB_HG
constexpr uint32_t S_H_FLAG = 16;   // R_MLP: CB_HG row multicast landed
constexpr uint32_t S_RED_ARR = 17;  // Owners: 8 DOWN partial arrivals
constexpr uint32_t S_KVBOOT = 18;   // R_ATTN: 3 boot KV multicast peers done
constexpr uint32_t S_SRC0 = 20;     // 20..29: sender-local flag multicast source words
constexpr uint32_t S_WORDS = 32;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;
constexpr uint32_t CTRL_BYTES = 64;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_PT = 0;
constexpr uint32_t CT_EPS_E = 1;
constexpr uint32_t CT_ACC = 2;

// ------------------------------------------------------------------ per-core runtime args (BRISC & NCRISC)
constexpr uint32_t A_ROLE = 0;
constexpr uint32_t A_X = 1;
constexpr uint32_t A_Y = 2;
constexpr uint32_t A_MYX = 3;
constexpr uint32_t A_MYY = 4;
constexpr uint32_t A_HEAD = 5;       // Q head (0..7) or KV head (0..1)
constexpr uint32_t A_DTILE = 6;      // d tile (0..7)
constexpr uint32_t A_ATT_G = 7;      // KV group (0..1) for R_ATTN / R_KNORM
constexpr uint32_t A_KVCOL_X0 = 8;   // 8..11: (0, 4g)..(0, 4g+3) for R_KNORM & boot KV mcast
constexpr uint32_t A_OWNER_N = 12;   // 0..31
constexpr uint32_t A_MLP_KG = 13;    // 0..7
constexpr uint32_t A_MLP_NG = 14;    // 0..7
constexpr uint32_t A_ROWL_X = 15;    // NoC x of (0, y)
constexpr uint32_t A_ROWL_Y = 16;    // NoC y of (0, y)
constexpr uint32_t A_ROW_X0 = 17;    // 17..20: (0, y)..(7, y)
constexpr uint32_t A_OWNX0 = 21;     // 21..24: 4 Owner NoC x for DOWN cols 4*ng + 0..3
constexpr uint32_t A_OWNY0 = 25;     // 25..28: 4 Owner NoC y for DOWN cols 4*ng + 0..3
constexpr uint32_t A_BANK = 29;
constexpr uint32_t A_W8_OFF = 30;
constexpr uint32_t A_W8_PAGES = 31;
constexpr uint32_t N_RT_ARGS = 32;

// ------------------------------------------------------------------ common runtime args (BRISC & NCRISC)
constexpr uint32_t C_H0_X = 0;
constexpr uint32_t C_H0_Y = 1;
constexpr uint32_t C_H1_X = 2;
constexpr uint32_t C_H1_Y = 3;
constexpr uint32_t C_RQKV_X0 = 4;    // 4..7:  (0,0)..(7,9)  80 cores
constexpr uint32_t C_RMLP_X0 = 8;    // 8..11: (0,0)..(7,7)  64 cores
constexpr uint32_t C_ROWN_X0 = 12;   // 12..15:(7,0)..(10,7) 32 cores
constexpr uint32_t C_RALL_X0 = 16;   // 16..19: whole grid
constexpr uint32_t C_CTRL = 20;      // 64B DRAM [num_steps, dt_bits]
constexpr uint32_t C_NOISE = 21;     // fp32 [32, 32]
constexpr uint32_t C_OUT = 22;       // fp32 [32, 32]
constexpr uint32_t C_PMASK = 23;     // bf16 [32, PT*32]
constexpr uint32_t C_COS = 24;       // bf16 [32, 64]
constexpr uint32_t C_SIN = 25;       // bf16 [32, 64]
constexpr uint32_t C_DIMMASK = 26;   // fp32 [32, 32]
constexpr uint32_t C_BIN = 27;       // bf16 [32*32, 32]
constexpr uint32_t C_BOUT = 28;      // bf16 [32, 32]
constexpr uint32_t C_WIN = 29;       // bf16 [32*32, 32]
constexpr uint32_t C_WOUT = 30;      // bf16 [32*32, 32]
constexpr uint32_t C_QKNORM = 31;    // bf16 [12*32, 32] (6 packed Q tiles + 6 packed K tiles)
constexpr uint32_t C_ADA = 32;       // bf16 [32*73*32, 32] (compact per-owner AdaRMS)
constexpr uint32_t C_CONST = 33;     // bf16 [32, 96]
constexpr uint32_t C_W8 = 34;        // bfp8 8-bank continuous arena
constexpr uint32_t C_KC0 = 35;       // 35..40: 6 prefix bfp8 K caches
constexpr uint32_t C_VC0 = 41;       // 41..46: 6 prefix bfp8 V caches
constexpr uint32_t C_ATTY0 = 47;     // 47..54: NoC y of logical rows 0..7 (for boot KV peer inc)
constexpr uint32_t N_COMMON_ARGS = 55;

}  // namespace ge
