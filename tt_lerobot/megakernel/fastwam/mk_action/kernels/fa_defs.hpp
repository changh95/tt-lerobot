// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (FASTWAM_ACTION_LOOP) persistent megakernel on 11x10 = 110 Blackhole cores:
//   30-layer ActionDiT x runtime num_steps (1..16) Euler Flow-Matching denoising loop!
//   - M = 1 tile (32 action tokens, ZERO row padding!)
//   - Permanent L1-resident residual CB_XRES on cores 0..31 (ZERO DRAM activation traffic!)
//   - Hub-gathered & multicast CB_XN (64 KB), CB_CTX (192 KB), CB_H (256 KB)
//   - 8-bank striped bfp8 weights (869 MB) read directly by 24..96 parallel worker cores
//   - Runtime num_steps & non-uniform shift=5.0 step_deltas[0..15] with ZERO kernel recompilation!
#pragma once
#include <cstdint>
#include "../../fw_common.hpp"

#ifndef FW_NCOL
#define FW_NCOL 11
#endif

namespace fa {

constexpr uint32_t NCOL = FW_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "FASTWAM_ACTION_LOOP runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;
constexpr uint32_t HUB_LIN = HUB_Y * NCOL + HUB_X;   // 109 (or 119 on 12x10)
constexpr uint32_t HUB2_LIN = HUB_LIN - 1;           // 108 (parallel K-RMSNorm hub during A_SA_ALL!)

constexpr uint32_t A_L = 30;
constexpr uint32_t A_D = 32;       // hidden 1024 in tiles
constexpr uint32_t A_H = 24;       // 24 heads
constexpr uint32_t A_HD = 4;       // head_dim 128 in tiles
constexpr uint32_t A_ATT = 96;     // 24 * 4 = 3072 in tiles
constexpr uint32_t A_F = 128;      // ffn 4096 in tiles
constexpr uint32_t MAX_STEPS = 16;

// ------------------------------------------------------------------ Op kinds (per step: 1 + 30*9 + 1 = 272 ops)
constexpr uint32_t OP_DONE = 0;
constexpr uint32_t OP_NOP = 0xFF;
constexpr uint32_t A_ENC = 1;       // cores 0..31: CB_XRES = x_t @ a_enc_w + a_enc_b
constexpr uint32_t A_NORM = 2;      // cores 0..31 + Hub: LN(1024) + (mod or norm3) -> Hub mcast CB_XN
constexpr uint32_t A_SA_ALL = 3;    // cores 0..71 + Hub + Hub2: QKV + Q/K RMSNorm + 1D RoPE + Mixed Attn -> Hub mcast CB_CTX
constexpr uint32_t A_O_PROJ = 4;    // cores 0..95 (3x32 split-K): self_attn.o (gated) or cross_attn.o (ungated) -> CB_XRES
constexpr uint32_t A_CA_ALL = 5;    // cores 0..23 + Hub: cross_attn.q + Q RMSNorm + Cross Attn -> Hub mcast CB_CTX
constexpr uint32_t A_FF0 = 6;       // cores 0..63 (2 cols/core): ffn.0 + bias + fast_gelu -> Hub mcast CB_H
constexpr uint32_t A_FF2 = 7;       // cores 0..63 (2x32 split-K): ffn.2 + bias + gate_mlp -> CB_XRES
constexpr uint32_t A_HEAD = 8;      // cores 0..31 -> Hub mcast CB_XN -> core 0: v_pred + Euler x_t += delta*v_pred

// Sub-modes passed in OPD arg0:
constexpr uint32_t SA_ROLE_Q = 0;   // cores 0..23: Q proj + Q RMSNorm + 1D RoPE + Mixed Attention
constexpr uint32_t SA_ROLE_K = 1;   // cores 24..47: K proj + K RMSNorm + 1D RoPE -> send K_a to core h
constexpr uint32_t SA_ROLE_V = 2;   // cores 48..71: V proj -> send V_a to core h
constexpr uint32_t SA_ROLE_HQ = 3;  // HUB_LIN: Q RMSNorm reduction
constexpr uint32_t SA_ROLE_HK = 4;  // HUB2_LIN: K RMSNorm reduction

// Per-layer bfp8 8-bank weight arena region byte offsets (computed in program.py, passed as compile-time args!):
// Regions inside each layer's WE[l] bfp8 arena:
//   0: SA QKV (72 items: 0..23=Q, 24..47=K, 48..71=V; each item = 32*4 = 128 tiles)
//   1: SA O   (96 items: kg*32 + n, kg in 0..2, n in 0..31; each item = 32 tiles)
//   2: CA Q   (24 items: h in 0..23; each item = 32*4 = 128 tiles)
//   3: CA O   (96 items: kg*32 + n; each item = 32 tiles)
//   4: FF0    (64 items: p in 0..63, 2 cols/item; each item = 32*2 = 64 tiles)
//   5: FF2    (64 items: kg*32 + n, kg in 0..1, n in 0..31; each item = 64 tiles)
// Exact byte offsets per bank (all 100% uniform across layers 0..29!):
//   Reg 0: 72 items / 8 = 9 slots * 128 * 1088 = 1,253,376 B
//   Reg 1: 96 items / 8 = 12 slots * 32 * 1088 =   417,792 B
//   Reg 2: 24 items / 8 = 3 slots * 128 * 1088 =   417,792 B
//   Reg 3: 96 items / 8 = 12 slots * 32 * 1088 =   417,792 B
//   Reg 4: 64 items / 8 = 8 slots * 64 * 1088  =   557,056 B
//   Reg 5: 64 items / 8 = 8 slots * 64 * 1088  =   557,056 B
constexpr uint32_t OFF_SA_QKV = 0;
constexpr uint32_t OFF_SA_O   = OFF_SA_QKV + 9 * 128 * fw::T8;
constexpr uint32_t OFF_CA_Q   = OFF_SA_O   + 12 * 32 * fw::T8;
constexpr uint32_t OFF_CA_O   = OFF_CA_Q   + 3 * 128 * fw::T8;
constexpr uint32_t OFF_FF0    = OFF_CA_O   + 12 * 32 * fw::T8;
constexpr uint32_t OFF_FF2    = OFF_FF0    + 8 * 64 * fw::T8;

// Per-layer VEC tile offsets inside layer's slice (stride = VEC_LAYER_T tiles per layer):
//   0..287   : SA Q|K|V bias (288 tiles: Q[0..95], K[96..191], V[192..287])
//   288..383 : SA norm_q weight (96 tiles, pre-scaled by 1/sqrt(128))
//   384..479 : SA norm_k weight (96 tiles)
//   480..511 : SA O bias (32 tiles)
//   512..543 : norm3 weight (32 tiles)
//   544..575 : norm3 bias (32 tiles)
//   576..671 : CA Q bias (96 tiles)
//   672..767 : CA norm_q weight (96 tiles, pre-scaled by 1/sqrt(128))
//   768..799 : CA O bias (32 tiles)
//   800..927 : FF0 bias (128 tiles)
//   928..959 : FF2 bias (32 tiles)
constexpr uint32_t VL_SA_QKV_B = 0;
constexpr uint32_t VL_SA_NQ    = 288;
constexpr uint32_t VL_SA_NK    = 384;
constexpr uint32_t VL_SA_O_B   = 480;
constexpr uint32_t VL_N3_W     = 512;
constexpr uint32_t VL_N3_B     = 544;
constexpr uint32_t VL_CA_Q_B   = 576;
constexpr uint32_t VL_CA_NQ    = 672;
constexpr uint32_t VL_CA_O_B   = 768;
constexpr uint32_t VL_FF0_B    = 800;
constexpr uint32_t VL_FF2_B    = 928;
constexpr uint32_t VL_STRIDE   = 960;

// ------------------------------------------------------------------ Circular Buffers (0..26)
// Dynamic CBs (0..16) aliased onto CB_ARENA (348,160 B = 320*1088 = 170*2048 = 85*4096):
constexpr uint32_t CB_W8 = 0;       // bfp8 weights
constexpr uint32_t CB_W16 = 1;      // bf16 weights (enc / head)
constexpr uint32_t CB_S16 = 2;      // bf16 side (bias / gate / norm_w / mod)
constexpr uint32_t CB_PART = 3;     // fp32 split-K partials (UnpackToDestFp32)
constexpr uint32_t CB_O16 = 4;      // bf16 output
constexpr uint32_t CB_O32 = 5;      // fp32 output
constexpr uint32_t CB_STAT = 6;     // fp32 Hub stats gather (FPU operand)
constexpr uint32_t CB_TOT = 7;      // fp32 Hub reduced stats (FPU operand)
constexpr uint32_t CB_MR = 8;       // fp32 [mu, rstd] / [rstd] broadcast (UnpackToDestFp32)
constexpr uint32_t CB_Q = 9;        // bf16 Q (4 tiles)
constexpr uint32_t CB_K = 10;       // bf16 K (20 tiles = 5 row tiles x 4 hd)
constexpr uint32_t CB_V = 11;       // bf16 V (20 tiles = 5 row tiles x 4 hd)
constexpr uint32_t CB_SC = 12;      // bf16 attn scores / P (5 tiles)
constexpr uint32_t CB_M = 13;       // bf16 attn row max (1 tile)
constexpr uint32_t CB_MF = 14;      // fp32 attn row max / inv_l (UnpackToDestFp32)
constexpr uint32_t CB_PF = 15;      // fp32 attn P_unnorm (FPU operand, 5 tiles)
constexpr uint32_t CB_ARENA = 16;   // raw 348,160 B contiguous L1 arena!
// Static permanent L1-resident CBs (17..26):
constexpr uint32_t CB_XRES = 17;    // fp32 [1] permanent residual slice on cores 0..31 (UnpackToDestFp32)
constexpr uint32_t CB_XT = 18;      // fp32 [1] permanent Euler x_t on core 0 (UnpackToDestFp32)
constexpr uint32_t CB_XN = 19;      // bf16 [32] Hub-multicast normalized x [32, 1024] (64 KB)
constexpr uint32_t CB_CTX = 20;     // bf16 [96] Hub-multicast attn out [32, 3072] (192 KB)
constexpr uint32_t CB_H = 21;       // bf16 [128] Hub-multicast FFN hidden [32, 4096] (256 KB)
constexpr uint32_t CB_ROPE = 22;    // bf16 [4] 1D Action RoPE [cos0, cos1, sin0, sin1] (8 KB)
constexpr uint32_t CB_MSK = 23;     // bf16 [2] [0]=mixed(98..127), [1]=cross(129..159) (4 KB)
constexpr uint32_t CB_CONST = 24;   // bf16 [4] resident constants (8 KB)
constexpr uint32_t CB_OPD = 25;     // raw [64 B] x 4 slots NCRISC -> TRISC
constexpr uint32_t CB_SYNC = 26;    // raw [1024 B] sync words + core_xy table (256 B)
constexpr uint32_t N_CBS = 27;

constexpr uint32_t ARENA_BYTES = 348160;  // 340 KB = 320*1088 = 170*2048 = 85*4096!
constexpr uint32_t OPD_BYTES = 256;
constexpr uint32_t STRIDE = 16;
constexpr uint32_t COREXY_OFF = 32 * STRIDE;  // 512..768
constexpr uint32_t SYNC_BYTES = 1024;

// Arena sub-offsets inside CB_ARENA (348,160 B):
// 1) A_ENC / A_HEAD:
constexpr uint32_t EH_W = 0;        // up to 32 * 2048 = 65536 B
constexpr uint32_t EH_S16 = 65536;  // 1 * 2048 B
constexpr uint32_t EH_O16 = 69632;  // 1 * 2048 B
constexpr uint32_t EH_O32 = 73728;  // 1 * 4096 B
constexpr uint32_t EH_NOISE = 77824; // 1 * 4096 B (s==0 initial fp32 noise -> CB_XT owned exclusively by TRISC2!)

// 2) A_NORM (cores 0..31 & Hub):
//    On Hub: STAT = 32 * 2 * 4096 = 262,144 B (0..262144), TOT = 8 KB (262144..270336), O32 = 8 KB (270336..278528)
//    On 0..31: S16 = 2 * 2048 = 4 KB (0..4096), O32 = 8 KB (4096..12288), MR = 8 KB (12288..20480), O16 = 2 KB (20480..22528)
constexpr uint32_t AN_HUB_STAT = 0;
constexpr uint32_t AN_HUB_TOT = 262144;
constexpr uint32_t AN_HUB_O32 = 270336;
constexpr uint32_t AN_S16 = 0;
constexpr uint32_t AN_O32 = 4096;
constexpr uint32_t AN_MR = 12288;
constexpr uint32_t AN_O16 = 20480;

// 3) A_SA_ALL & A_CA_ALL:
//    On Q cores 0..23:
//      K (20t = 40K): 0..40960 (slot 0..15 = K_v from DRAM, slot 16..19 = K_a from core 24+h!)
//      V (20t = 40K): 40960..81920 (slot 0..15 = V_v from DRAM, slot 16..19 = V_a from core 48+h!)
//      Q (4t = 8K)  : 81920..90112
//      W8 (128t = 139264B): 90112..229376
//      S16 (8t = 16K): 229376..245760 (bias[4] + norm_w[4])
//      SC (5t = 10K): 245760..256000
//      M (1t = 2K)  : 256000..258048
//      MF (1t = 4K) : 258048..262144
//      PF (5t = 20K): 262144..282624
//      MR (1t = 4K) : 282624..286720
//      O32 (1t = 4K): 286720..290816
//      O16 (4t = 8K): 290816..299008 (<= 348,160!)
//    On K cores 24..47 / V cores 48..71: reuse same W8(90112), S16(229376), MR(282624), O32(286720), O16(290816)!
//    On Hub / Hub2: STAT = 24 * 4096 = 98304 B (0..98304), TOT = 4K (98304), O32 = 4K (102400)!
constexpr uint32_t AA_K = 0;
constexpr uint32_t AA_V = 40960;
constexpr uint32_t AA_Q = 81920;
constexpr uint32_t AA_W8 = 90112;
constexpr uint32_t AA_S16 = 229376;
constexpr uint32_t AA_SC = 245760;
constexpr uint32_t AA_M = 256000;
constexpr uint32_t AA_MF = 258048;
constexpr uint32_t AA_PF = 262144;
constexpr uint32_t AA_MR = 282624;
constexpr uint32_t AA_O32 = 286720;
constexpr uint32_t AA_O16 = 290816;
constexpr uint32_t AA_H_STAT = 0;
constexpr uint32_t AA_H_TOT = 98304;
constexpr uint32_t AA_H_O32 = 102400;

// 4) A_O_PROJ (3x32 split-K) / A_FF0 (64 cores) / A_FF2 (2x32 split-K):
//    W8 (<= 64t = 69632 B): 0..69632 -> align next to 73728
//    PART (2 fp32 = 8K): 73728..81920
//    S16 (2 bf16 = 4K): 81920..86016
//    O16 (2 bf16 = 4K): 86016..90112
//    O32 (1 fp32 = 4K): 90112..94208
constexpr uint32_t AM_W8 = 0;
constexpr uint32_t AM_PART = 73728;
constexpr uint32_t AM_S16 = 81920;
constexpr uint32_t AM_O16 = 86016;
constexpr uint32_t AM_O32 = 90112;

// ------------------------------------------------------------------ Sync words (at CB_SYNC base, 0..31)
constexpr uint32_t S_GO = 0;        // hub -> all: barrier release
constexpr uint32_t S_ARR = 1;       // all -> hub: barrier arrival
constexpr uint32_t S_NCDONE = 2;    // NCRISC -> BRISC
constexpr uint32_t S_BRDONE = 3;    // BRISC -> NCRISC
constexpr uint32_t S_SRC_GO = 4;    // hub mcast source
constexpr uint32_t S_STAT = 5;      // Hub/Hub2: peer stats arrivals
constexpr uint32_t S_MR = 6;        // peer: [mu, rstd] or [rstd] arrival
constexpr uint32_t S_KV_ARR = 7;    // Q core 0..23: K_a & V_a arrival (expects += 2)
constexpr uint32_t S_PART = 8;      // owner 0..31: split-K partial arrivals
constexpr uint32_t S_GATH = 9;      // Hub: gather arrivals for CB_XN/CB_CTX/CB_H
constexpr uint32_t S_BCAST = 10;    // all cores: Hub multicast of CB_XN/CB_CTX/CB_H done
constexpr uint32_t S_SRC_BC = 11;   // Hub mcast source for S_BCAST

// TRISC OPD word indices (16 uint32 = 64 B):
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_ARG0 = 1;
constexpr uint32_t OD_ARG1 = 2;
constexpr uint32_t OD_ARG2 = 3;
constexpr uint32_t OD_BASE = 4;
constexpr uint32_t OD_N = 5;

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_EPS = 0;       // f32_bits(1e-6)
constexpr uint32_t CT_INV_D = 1;     // f32_bits(1.0 / 1024.0)
constexpr uint32_t CT_INV_A = 2;     // f32_bits(1.0 / 3072.0)
constexpr uint32_t CT_ACC = 3;

// ------------------------------------------------------------------ Per-core runtime args
constexpr uint32_t R_X = 0;
constexpr uint32_t R_Y = 1;
constexpr uint32_t R_LIN = 2;
constexpr uint32_t R_HUBX = 3;
constexpr uint32_t R_HUBY = 4;
constexpr uint32_t R_HUB2X = 5;
constexpr uint32_t R_HUB2Y = 6;
constexpr uint32_t R_GX0 = 7;
constexpr uint32_t R_GY0 = 8;
constexpr uint32_t R_GX1 = 9;
constexpr uint32_t R_GY1 = 10;
constexpr uint32_t R_N = 11;

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_NUM_STEPS = 0;   // runtime num_steps in 1..16!
constexpr uint32_t C_NOISE = 1;       // fp32 [32, 32] input noise
constexpr uint32_t C_OUT = 2;         // fp32 [32, 32] output denoised actions
constexpr uint32_t C_KV_ALL = 3;      // bf16 [30*128, 3072] Video self-attn K cache
constexpr uint32_t C_VV_ALL = 4;      // bf16 [30*128, 3072] Video self-attn V cache
constexpr uint32_t C_KAC_ALL = 5;     // bf16 [30*160, 3072] Action cross-attn K cache
constexpr uint32_t C_VAC_ALL = 6;     // bf16 [30*160, 3072] Action cross-attn V cache
constexpr uint32_t C_STEPMOD = 7;     // bf16 [16*30*6*32, 32] TILE_LAYOUT runtime step_mod!
constexpr uint32_t C_VEC = 8;         // bf16 [30*VL_STRIDE + 33, 32] biases + norm_w (tail +32=enc_b, +1=head_b)
constexpr uint32_t C_WENC = 9;        // bf16 [32, 1024] action_encoder weight (32 tiles)
constexpr uint32_t C_WHEAD = 10;      // bf16 [1024, 32] action_head weight (32 tiles)
constexpr uint32_t C_ROPE = 11;       // bf16 [4*32, 32] 1D Action RoPE [cos0, cos1, sin0, sin1]
constexpr uint32_t C_MSK = 12;        // bf16 [2*32, 32] [0]=mixed(98..127), [1]=cross(129..159)
constexpr uint32_t C_CONST = 13;      // bf16 [4*32, 32] constants
constexpr uint32_t C_COREXY = 14;     // 256-byte core_xy table
constexpr uint32_t C_DELTA0 = 15;     // 15..30: 16 runtime f32_bits(delta[s]) values!
constexpr uint32_t C_WE0 = 31;        // 31..60: 30 layer bfp8 8-bank weight arenas!
constexpr uint32_t N_COMMON = 61;

}  // namespace fa
