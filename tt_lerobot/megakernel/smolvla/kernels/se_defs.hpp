// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (SMOL_EXPERT) persistent megakernel — pi0.5-caliber continuous dataflow engine (v2)!
//   - 2x parallel K_QKV: ALL 30 R_Q cores (x=0..5, y=0..4) compute their own single row of Q directly into CB_Q
//     (ZERO Q BRISC copy, ZERO Q unicast, ZERO Q->ATTN handoff on odd layers!), + 10 R_K0/R_K1 (1 row each) + 5 R_V!
//   - ZERO global barriers inside the N-step x 16-layer denoising loop
//   - Continuous depth-4 trid per-core single-bank weight streaming on NCRISC (NoC 0)
//   - Permanent L1-resident bfp8 KV caches (ALL 16 layers loaded ONCE at boot -> 0 KV DRAM reads!)
//   - Fixed 64B DRAM control buffer (num_steps, dt_bits) -> reconfigure_runtime_steps NEVER invalidates Metal traces!
#pragma once
#include <cstdint>
#include "smol_common.hpp"

#ifndef SMOL_NCOL
#define SMOL_NCOL 11
#endif

namespace se {

constexpr uint32_t NCOL = SMOL_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "SMOL_EXPERT runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;

// ------------------------------------------------------------------ Action Expert model constants (tiles)
constexpr uint32_t E_D = 23;
constexpr uint32_t E_HQ = 15;
constexpr uint32_t E_HKV = 5;
constexpr uint32_t E_GQA = 3;
constexpr uint32_t E_HD = 2;
constexpr uint32_t E_NQ = 30;
constexpr uint32_t E_NKV = 10;
constexpr uint32_t E_I = 64;
constexpr uint32_t E_L = 16;
constexpr uint32_t MAX_STEPS = 16;
constexpr uint32_t PAGE_TILES = 8;
constexpr uint32_t W8_PAGES = 12;   // 96 bfp8 tiles = 104 KB continuous ring
constexpr uint32_t W16_PAGES = 4;   // 32 bf16 tiles = 65 KB continuous ring

// ------------------------------------------------------------------ role bits
constexpr uint32_t R_Q = 1u << 0;        // x=0..3*RT-1, y=0..4 (15*RT cores): Q[r,h] AND Attention[r,h]!
constexpr uint32_t R_K0 = 1u << 1;       // x=6,         y=0..4 (5 cores):  K_s[r=0, g=y] (even layers)
constexpr uint32_t R_K1 = 1u << 2;       // x=7,         y=0..4 (5 cores, RT==2): K_s[r=1, g=y] (even layers)
constexpr uint32_t R_V0 = 1u << 3;       // x=0..4,      y=5    (5 cores):  V_s[r=0, g=x] (even layers)
constexpr uint32_t R_OWNER = 1u << 4;    // x=8..10, y=0..7 first 23 cores: residual col n, IN1/IN2/O/DOWN_REDUCE
constexpr uint32_t R_MLP = 1u << 5;      // x=0..7,  y=0..7 (64 cores): GU + DOWN (kg=y, ng=x)
constexpr uint32_t R_ROWLEAD = 1u << 6;  // x=0,     y=0..7 (8 cores):  MLP row H gather + 1D row multicast
constexpr uint32_t R_H0 = 1u << 7;       // (NCOL-1, 9): x/x_mid/h1 hub, RMS rstd, K_OUT + Euler x_t
constexpr uint32_t R_H1 = 1u << 8;       // (NCOL-2, 9): ctx arrival flag hub -> Owners (0-byte direct mcast!)
constexpr uint32_t R_V1 = 1u << 9;       // x=0..4,      y=6    (5 cores, RT==2): V_s[r=1, g=x] (even layers)

// ------------------------------------------------------------------ circular buffers (0..30, uniform on ALL cores!)
constexpr uint32_t CB_IN0 = 0;      // bf16 RT*E_D (46): shared x, x_mid, h1, x_t
constexpr uint32_t CB_W8 = 1;       // bfp8 W8_PAGES*8: continuous depth-4 trid bfp8 weight ring
constexpr uint32_t CB_W16 = 2;      // bf16 W16_PAGES*8: continuous depth-4 trid bf16 weight ring
constexpr uint32_t CB_RSTD = 3;     // fp32 RT (UnpackToDestFp32): hub-multicast rstd[0..RT-1]
constexpr uint32_t CB_QKVO = 4;     // bf16 2*RT: K_s / V_s output staging
constexpr uint32_t CB_TAB = 5;      // bf16 8: resident single-row RoPE tables [even(4) | odd(4)]
constexpr uint32_t CB_Q = 6;        // bf16 E_HD: R_Q TRISC-private Q[r, h] -> core_attn!
constexpr uint32_t CB_KSV = 7;      // bf16 4*RT: attn unit suffix [K_s(2*RT) | V_s(2*RT)]
constexpr uint32_t CB_KV = 8;       // bfp8 placeholder (re-pointed per layer into CB_KVSTORE)
constexpr uint32_t CB_MSK = 9;      // bf16 PT+RT: resident [pmask(PT) | smask_row_r(RT)]
constexpr uint32_t CB_SS = 10;      // bf16 8: attn scores / P
constexpr uint32_t CB_M = 11;       // bf16 2: attn chunk row max
constexpr uint32_t CB_OP = 12;      // bf16 2*E_HD: attn chunk O parts (l128 even 2-chunk)
constexpr uint32_t CB_CTX8 = 13;    // bfp8 RT*E_NQ (60): H1 & Owner ctx buffer (2x less NoC traffic!)
constexpr uint32_t CB_PL = 14;      // fp32 2 (UnpackToDestFp32): attn chunk l parts (H0: boot noise load!)
constexpr uint32_t CB_D = 15;       // bf16 2: attn merge col-0 weights
constexpr uint32_t CB_CTXO = 16;    // bfp8 E_HD: attn output ctx[r, h] -> H1 (2x less NoC traffic!)
constexpr uint32_t CB_XRES = 17;    // fp32 RT (UnpackToDestFp32): Owner residual / H0 Euler x_t
constexpr uint32_t CB_XS = 18;      // bf16 RT: Owner x / x_mid / h1 staging -> H0
constexpr uint32_t CB_H = 19;       // bfp8 RT: MLP core h[r, p] -> row leader (2x less NoC traffic!)
constexpr uint32_t CB_HG = 20;      // bfp8 8*RT: MLP row 8 h tiles (K_DOWN in0)
constexpr uint32_t CB_DP = 21;      // fp32 6*RT: MLP K_DOWN partials -> 3 owners (divisible by 3*RT & 2*RT)
constexpr uint32_t CB_RED = 22;     // fp32 8*RT (FPU operand): Owner reduce landing [kg][r]
constexpr uint32_t CB_SCR = 23;     // fp32 RT (FPU operand): H0 RMS scratch
constexpr uint32_t CB_ROUT = 24;    // fp32 RT: H0 rstd / final x_t output staging
constexpr uint32_t CB_XT16 = 25;    // bf16 RT: H0 x_t bf16 staging -> Owners
constexpr uint32_t CB_BIAS = 26;    // bf16 17: resident [step_bias[0..15] | b_mlp_out] (H0: [b_out])
constexpr uint32_t CB_CONST = 27;   // bf16 3: resident [ONES, IDENT, ZERO]
constexpr uint32_t CB_SYNC = 28;    // raw: sync words
constexpr uint32_t CB_CTRL = 29;    // raw 64B: [num_steps, dt_bits] broadcast at boot
constexpr uint32_t CB_KVSTORE = 30; // bfp8 16*2*PT*E_HD: ALL 16 layers of KV head g in L1!
constexpr uint32_t N_CBS = 31;

// ------------------------------------------------------------------ sync words (cumulative, 16B stride)
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_XT_RDY = 0;
constexpr uint32_t S_XT_FLAG = 1;
constexpr uint32_t S_H1_ARR = 2;
constexpr uint32_t S_H1_RDY = 3;
constexpr uint32_t S_H1_FLAG = 4;
constexpr uint32_t S_X_ARR = 5;
constexpr uint32_t S_X_RDY = 6;
constexpr uint32_t S_X_FLAG = 7;
constexpr uint32_t S_R_FLAG = 8;
constexpr uint32_t S_KS0_FLAG = 9;
constexpr uint32_t S_KS1_FLAG = 10;
constexpr uint32_t S_VS0_FLAG = 11;
constexpr uint32_t S_CTX_ARR = 12;
constexpr uint32_t S_CTX_RDY = 13;
constexpr uint32_t S_CTX_FLAG = 14;
constexpr uint32_t S_XM_ARR = 15;
constexpr uint32_t S_XM_RDY = 16;
constexpr uint32_t S_XM_FLAG = 17;
constexpr uint32_t S_RP_FLAG = 18;
constexpr uint32_t S_H_ARR = 19;
constexpr uint32_t S_H_RDY = 20;
constexpr uint32_t S_H_FLAG = 21;
constexpr uint32_t S_RED_ARR = 22;
constexpr uint32_t S_KVBOOT = 23;
constexpr uint32_t S_VS1_FLAG = 24;
constexpr uint32_t S_SRC0 = 25;  // 25..32: sender-local flag multicast source words
constexpr uint32_t S_WORDS = 36;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;
constexpr uint32_t CTRL_BYTES = 64;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t CT_PT = 0;
constexpr uint32_t CT_RT = 1;
constexpr uint32_t CT_EPS_E = 2;
constexpr uint32_t CT_INV_ED = 3;
constexpr uint32_t CT_ACC = 4;

// ------------------------------------------------------------------ per-core runtime args (BRISC & NCRISC)
constexpr uint32_t A_ROLE = 0;
constexpr uint32_t A_X = 1;
constexpr uint32_t A_Y = 2;
constexpr uint32_t A_MYX = 3;
constexpr uint32_t A_MYY = 4;
constexpr uint32_t A_HEAD = 5;
constexpr uint32_t A_ATT_R = 6;
constexpr uint32_t A_ATT_G = 7;
constexpr uint32_t A_KVROW_X0 = 8;
constexpr uint32_t A_KVROW_Y0 = 9;
constexpr uint32_t A_KVROW_X1 = 10;
constexpr uint32_t A_KVROW_Y1 = 11;
constexpr uint32_t A_OWNER_N = 12;
constexpr uint32_t A_MLP_KG = 13;
constexpr uint32_t A_MLP_NG = 14;
constexpr uint32_t A_MLP_NC = 15;
constexpr uint32_t A_ROWL_X = 16;
constexpr uint32_t A_ROWL_Y = 17;
constexpr uint32_t A_ROW_X0 = 18;
constexpr uint32_t A_ROW_Y0 = 19;
constexpr uint32_t A_ROW_X1 = 20;
constexpr uint32_t A_ROW_Y1 = 21;
constexpr uint32_t A_OWNX0 = 22;   // 22..24
constexpr uint32_t A_OWNY0 = 25;   // 25..27
constexpr uint32_t A_BANK = 28;
constexpr uint32_t A_W8_OFF = 29;
constexpr uint32_t A_W8_PAGES = 30;
constexpr uint32_t A_W16_OFF = 31;
constexpr uint32_t A_W16_PAGES = 32;
constexpr uint32_t N_RT_ARGS = 33;

// ------------------------------------------------------------------ common runtime args (BRISC & NCRISC)
constexpr uint32_t C_H0_X = 0;
constexpr uint32_t C_H0_Y = 1;
constexpr uint32_t C_H1_X = 2;
constexpr uint32_t C_H1_Y = 3;
constexpr uint32_t C_RQKV_EV_X0 = 4;   // 4..7: 8x6 rect (0,0)..(7,5) (48 dests, 20*RT+5 rdy)
constexpr uint32_t C_RQKV_OD_X0 = 8;   // 8..11: (0,0)..(3*RT-1,4) (15*RT dests, 15*RT rdy)
constexpr uint32_t C_RMLP_X0 = 12;     // 12..15: 8x8 rect (0,0)..(7,7)
constexpr uint32_t C_ROWN_X0 = 16;     // 16..19: 3x8 rect (8,0)..(10,7)
constexpr uint32_t C_RALL_X0 = 20;     // 20..23: whole grid
constexpr uint32_t C_CTRL = 24;        // 64B DRAM [num_steps, dt_bits]
constexpr uint32_t C_NOISE = 25;
constexpr uint32_t C_OUT = 26;
constexpr uint32_t C_PMASK = 27;
constexpr uint32_t C_SMASK = 28;
constexpr uint32_t C_COS_EV = 29;
constexpr uint32_t C_SIN_EV = 30;
constexpr uint32_t C_COS_OD = 31;
constexpr uint32_t C_SIN_OD = 32;
constexpr uint32_t C_SBIAS = 33;
constexpr uint32_t C_BMLPO = 34;
constexpr uint32_t C_BOUT = 35;
constexpr uint32_t C_CONST = 36;
constexpr uint32_t C_W8 = 37;
constexpr uint32_t C_W16 = 38;
constexpr uint32_t C_KC0 = 39;         // 39..54: 16 bfp8 K caches
constexpr uint32_t C_VC0 = 55;         // 55..70: 16 bfp8 V caches
constexpr uint32_t C_ATTX0 = 71;       // 71..76: NoC x of logical cols 0..5
constexpr uint32_t N_COMMON_ARGS = 77;

}  // namespace se
