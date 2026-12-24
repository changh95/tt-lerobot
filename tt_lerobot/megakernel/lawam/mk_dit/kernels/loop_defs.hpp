// SPDX-License-Identifier: Apache-2.0
//
// LaWAM DIT_LOOP megakernel: 16-layer AlternateVLDiT x N Euler steps on an 8x8 = 64 core grid.
// All 8 cross-attention layers' K/V (4 VLM + 4 Image) are loaded ONCE into L1 of attention cores 0..15 and stay
// 100% L1-resident across all N Euler steps. Runtime args: num_steps (1..16), dt, embodiment_id (0..31), vlm_m (7..10).
#pragma once
#include <cstdint>

namespace dlx {

constexpr uint32_t GX = 8;
constexpr uint32_t GY = 8;
constexpr uint32_t NCORES = 64;
constexpr uint32_t DT = 32;        // hidden 1024 in tiles
constexpr uint32_t FT = 128;       // ff 4096 in tiles
constexpr uint32_t NH = 16;        // heads
constexpr uint32_t HD_T = 2;       // head_dim 64
constexpr uint32_t NBLK = 16;      // 16 AlternateVLDiT layers
constexpr uint32_t N_VLM_BLK = 4;  // layers 0, 4, 8, 12
constexpr uint32_t N_IMG_BLK = 4;  // layers 2, 6, 10, 14
constexpr uint32_t VLM_M_MAX = 10; // max 320 VLM tokens
constexpr uint32_t VLM_HALF_MAX = 5; // half of max VLM tiles per attention core (R_ATT / R_ATT1)
constexpr uint32_t IMG_M = 16;     // 512 image tokens (256 h_t + 256 h_t1_pred)
constexpr uint32_t IMG_HALF = 8;   // half of IMG tiles per attention core (R_ATT / R_ATT1)
constexpr uint32_t KG_T = 64;      // 2 K-groups of 64 tiles each
constexpr uint32_t PAGE_TILES = 8;
constexpr uint32_t N_EMBOD = 32;

// ---------------------------------------------------------------- circular buffers
constexpr uint32_t CB_W = 0;       // bfp8 weight ring (SLOTS pages)
constexpr uint32_t CB_XN = 1;      // bfp8 [32] x-hat broadcast (owners -> 32 owners or all 64 cores)
constexpr uint32_t CB_O = 2;       // bf16 [32] x_t / h1 / attn_out / d1 landing (owners & hub)
constexpr uint32_t CB_FL = 3;      // bfp8 [128] K-group f landing (139 KB); aliased by CB_A32, CB_AP, CB_S16
constexpr uint32_t CB_ST = 4;      // fp32 [128] view of CB_KV_IMG: LN stats landing on hub (FPU operand)
constexpr uint32_t CB_AP = 5;      // fp32 [34] view of CB_FL: softmax P at 16..31 (FPU operand)
constexpr uint32_t CB_S16 = 6;     // bf16 [68] view of CB_FL: attention scores at 32..47 for row max
constexpr uint32_t CB_KV_VLM = 7;  // bf16 [160] 4 VLM blocks x 2(K,V) x 10 row tiles x 2 HD_T (L1-resident!)
constexpr uint32_t CB_KV_IMG = 8;  // bf16 [256] 4 IMG blocks x 2(K,V) x 16 row tiles x 2 HD_T (L1-resident!)
constexpr uint32_t CB_VMASK = 9;   // bf16 [10] vlm_key_mask (L1-resident!)
constexpr uint32_t CB_CONST = 10;  // bf16 [N_CONST] constants
constexpr uint32_t CB_XR = 11;     // fp32 [1] owner residual slice (UnpackToDestFp32)
constexpr uint32_t CB_POS = 12;    // fp32 [1] owner action_time_emb slice (UnpackToDestFp32)
constexpr uint32_t CB_MOD = 13;    // fp32 [4] owner per-layer (1+scale, shift) double-buffered (UnpackToDestFp32)
constexpr uint32_t CB_SUM = 14;    // fp32 [2] S0 | Q0 (FPU operand)
constexpr uint32_t CB_STO = 15;    // fp32 [1] owner partial stats -> hub
constexpr uint32_t CB_AM = 16;     // fp32 [4] R_ATT1 -> R_ATT online-softmax merge landing (m1, l1, num1_0, num1_1)
constexpr uint32_t CB_MR = 17;     // fp32 [2] [mu, rstd] landing on owners (UnpackToDestFp32)
constexpr uint32_t CB_PT = 18;     // fp32 [1] ff2 group-1 partial landing on owner (UnpackToDestFp32)
constexpr uint32_t CB_A = 19;      // fp32 [1] hub Euler state (UnpackToDestFp32)
constexpr uint32_t CB_QL = 20;     // bf16 [6] att core q(0..1) | k(2..3) | v(4..5) landing
constexpr uint32_t CB_OUT16 = 21;  // bf16 [4] TRISC -> BRISC bf16 outputs
constexpr uint32_t CB_OUT32 = 22;  // fp32 [2] TRISC -> BRISC fp32 outputs
constexpr uint32_t CB_M = 23;      // bf16 [1] row max
constexpr uint32_t CB_MF = 24;     // fp32 [1] row max broadcast (UnpackToDestFp32)
constexpr uint32_t CB_SYNC = 25;   // raw sync words
constexpr uint32_t CB_A32 = 26;    // fp32 [34] view of CB_FL: 1-pass attention fp32 scores at 0..15 (UnpackToDestFp32)
constexpr uint32_t CB_FO8 = 27;    // bfp8 [2] TRISC -> BRISC ff0 bfp8 output

constexpr uint32_t FL_CAP = 128;   // 128 bfp8 tiles = 139,264 B = 2 * lcm(1088, 2048, 4096)!
constexpr uint32_t AP_CAP = 34;    // 34 fp32 tiles = 139,264 B (CB_AP / CB_A32 view of CB_FL)
constexpr uint32_t S16_CAP = 68;   // 68 bf16 tiles = 139,264 B (CB_S16 view of CB_FL)
constexpr uint32_t AP_P = 16;      // softmax P at CB_AP tiles 16..31 (bytes 64KB..128KB)
constexpr uint32_t S16_OFF = 32;   // bf16 scores at CB_S16 tiles 32..47 (bytes 64KB..96KB)
constexpr uint32_t KV_VLM_CAP = 80;   // N_VLM_BLK * 2 * VLM_HALF_MAX * HD_T (160 KB per att core!)
constexpr uint32_t KV_IMG_CAP = 128;  // N_IMG_BLK * 2 * IMG_HALF * HD_T (256 KB = 64 fp32 tiles for CB_ST on hub!)
constexpr uint32_t ST_CAP = 64;       // CB_ST aliased to CB_KV_IMG (hub is neither R_ATT nor R_ATT1!)

// constants (CB_CONST)
constexpr uint32_t C_ONES = 0;
constexpr uint32_t C_IDENT = 1;
constexpr uint32_t C_E0 = 2;       // ones in col 0
constexpr uint32_t C_L0 = 3;       // ones in cols 0..7
constexpr uint32_t C_L1 = 4;       // ones in cols 8..15
constexpr uint32_t C_B0 = 5;       // 1/1024 in row 0
constexpr uint32_t C_B1 = 6;       // 1/1024 in row 8
constexpr uint32_t C_MASK_SELF = 7; // 0 in cols 0..7, -1e9 in cols 8..31 (8 valid action tokens!)
constexpr uint32_t C_ACT_ROW = 8;   // 1.0 in rows 0..7 (all 32 cols), 0.0 in rows 8..31
constexpr uint32_t N_CONST = 9;

// ---------------------------------------------------------------- sync words
constexpr uint32_t SYNC_STRIDE = 16;
constexpr uint32_t W_XN = 0;       // H_X -> all 64 cores: CB_XN generation
constexpr uint32_t W_O = 1;        // H_O -> 32 owners: CB_O generation
constexpr uint32_t W_MR = 2;       // H_S -> 32 owners: CB_MR generation
constexpr uint32_t W_F = 3;        // H_F0 / H_F1 -> group's 32 cores: CB_FL generation
constexpr uint32_t W_A = 4;        // hub -> 32 owners: x_t landed in CB_XN[0]
constexpr uint32_t W_PT = 5;       // owner: ff2 group-1 partial generation
constexpr uint32_t W_AM = 6;       // R_ATT: R_ATT1 online-softmax merge arrival generation
constexpr uint32_t W_QL = 8;       // 8..13: att core per-slot q(0..1)/k(2..3)/v(4..5) generation
constexpr uint32_t W_STD = 16;     // 16..47: H_S per-owner stats deposits (32 words)
constexpr uint32_t W_XND = 48;     // 48..79: H_X per-owner x-hat deposits (32 words)
constexpr uint32_t W_FD = 80;      // 80..111: H_F0 / H_F1 per-core f deposits (32 words)
constexpr uint32_t W_OD = 112;     // 112..143: H_O per-sender attn / h1 / d1 deposits (32 words)
constexpr uint32_t W_SRC = 144;    // 144..155 local source words
constexpr uint32_t SRC_XN = 0;
constexpr uint32_t SRC_O = 1;
constexpr uint32_t SRC_MR = 2;
constexpr uint32_t SRC_F = 3;
constexpr uint32_t SRC_A = 4;
constexpr uint32_t SRC_U0 = 5;     // unicast flag source word
constexpr uint32_t N_SYNC = 156;
constexpr uint32_t SYNC_BYTES = 2560;

// ---------------------------------------------------------------- roles
constexpr uint32_t R_OWN = 1;      // c < 32
constexpr uint32_t R_ATT = 2;      // c < 16
constexpr uint32_t R_HUB = 4;      // c == 31 (also H_O, H_S, H_F0)
constexpr uint32_t R_HX = 8;       // c == 63 (also H_F1)
constexpr uint32_t R_ATT1 = 16;    // c in 32..47: 2-way parallel cross-attention partner for head h = c - 32!
constexpr uint32_t R_PHUB = 32;    // c in {28, 29, 30}: 4-way parallel LN stats partial hubs!

// ---------------------------------------------------------------- per-core runtime args
constexpr uint32_t A_IDX = 0;      // 0..63
constexpr uint32_t A_ROLE = 1;
constexpr uint32_t A_ATT_X = 2;    // NoC x/y of att core h = (c % 32) / 2
constexpr uint32_t A_ATT_Y = 3;
constexpr uint32_t A_OWN_X = 4;    // NoC x/y of owner n = c % 32 (for group-1 ff2 partial)
constexpr uint32_t A_OWN_Y = 5;
constexpr uint32_t A_DIT_P0 = 6;   // first page in arena_dit
constexpr uint32_t A_DIT_NP = 7;   // pages per step in arena_dit
constexpr uint32_t A_DIT_PAD = 8;  // pad tiles in arena_dit
constexpr uint32_t A_EENC_P0 = 9;  // per-embodiment offset in arena_emb: enc1+enc2
constexpr uint32_t A_EENC_NP = 10;
constexpr uint32_t A_EENC_PAD = 11;
constexpr uint32_t A_EDEC_P0 = 12; // per-embodiment offset in arena_emb: pd1 (+ dec2 on hub)
constexpr uint32_t A_EDEC_NP = 13;
constexpr uint32_t A_EDEC_PAD = 14;
constexpr uint32_t A_BANK = 15;    // dedicated DRAM bank (0..7) for WIDTH_SHARDED weight arenas
constexpr uint32_t A_ATT1_X = 16;  // owner: partner R_ATT1 (32+h); R_ATT1: partner R_ATT (c-32)
constexpr uint32_t A_ATT1_Y = 17;
constexpr uint32_t A_PHUB_X = 18;  // NoC x/y of LN stats partial hub 28 + (c >> 3)
constexpr uint32_t A_PHUB_Y = 19;
constexpr uint32_t N_RT_ARGS = 20;

// ---------------------------------------------------------------- common runtime args
constexpr uint32_t C_ALL_X0 = 0;   // 8x8 box (0,0)..(7,7)
constexpr uint32_t C_ALL_Y0 = 1;
constexpr uint32_t C_ALL_X1 = 2;
constexpr uint32_t C_ALL_Y1 = 3;
constexpr uint32_t C_OWN_X0 = 4;   // top half (0,0)..(7,3) = 32 cores (owners & group 0)
constexpr uint32_t C_OWN_Y0 = 5;
constexpr uint32_t C_OWN_X1 = 6;
constexpr uint32_t C_OWN_Y1 = 7;
constexpr uint32_t C_G1_X0 = 8;    // bottom half (0,4)..(7,7) = 32 cores (group 1)
constexpr uint32_t C_G1_Y0 = 9;
constexpr uint32_t C_G1_X1 = 10;
constexpr uint32_t C_G1_Y1 = 11;
constexpr uint32_t C_HUB_X = 12;   // core 31 (7, 3): HUB, H_O, H_S, H_F0
constexpr uint32_t C_HUB_Y = 13;
constexpr uint32_t C_HX_X = 14;    // core 63 (7, 7): H_X, H_F1
constexpr uint32_t C_HX_Y = 15;
constexpr uint32_t C_NSTEPS = 16;  // runtime num_steps (1..16)
constexpr uint32_t C_DT = 17;      // runtime f32_bits(1.0 / num_steps)
constexpr uint32_t C_EMBOD = 18;   // runtime embodiment_id (0..31)
constexpr uint32_t C_VLM_M = 19;   // runtime S_b // 32 (7..10)
constexpr uint32_t C_EPS_BLK = 20; // 1e-5
constexpr uint32_t C_EPS_OUT = 21; // 1e-6
constexpr uint32_t C_EMB_STRIDE = 22; // pages per embodiment in arena_emb
constexpr uint32_t C_ARENA_DIT = 23;
constexpr uint32_t C_ARENA_EMB = 24;
constexpr uint32_t C_CONST = 25;
constexpr uint32_t C_POS = 26;     // fp32 [32, 1024] action_time_emb
constexpr uint32_t C_STEPMOD = 27; // fp32 [N_max * 34, 1024] per-step (1+scale, shift)
constexpr uint32_t C_KVVLM = 28;   // bf16 head-contiguous VLM K/V from DiTPrepMK
constexpr uint32_t C_KVIMG = 29;   // bf16 head-contiguous IMG K/V from DiTPrepMK
constexpr uint32_t C_VMASK = 30;   // bf16 [32, S_b] vlm_key_mask
constexpr uint32_t C_NOISE = 31;   // fp32 [32, 32] initial noise
constexpr uint32_t C_OUT = 32;     // fp32 [32, 32] final normalized actions
constexpr uint32_t N_COMMON_ARGS = 33;

// ---------------------------------------------------------------- compile-time args
constexpr uint32_t CT_SLOTS = 0;
constexpr uint32_t CT_ACC0 = 1;

}  // namespace dlx
