// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (XVLA_VISION) persistent Blackhole megakernel:
//   100% On-Device 4-Stage Florence-2 DaViT + MultiModalProjector in Row-Aligned TILE_LAYOUT!
//   - 6 compact pure-FPU handlers (OP_LINEAR, OP_LN, OP_DWCONV, OP_DOWN_IM2COL, OP_SEL_XFORM, OP_ATTN)
//   - 100% strict 1-Producer / 1-Consumer on every CB (0 dual-producer / dual-consumer hazards)
//   - 100% unlinked (linked=false) multicasts -> physically immune to NOC_1 VC deadlocks
//   - Exact 0.00%-imbalance 8-bank continuous bfp8 weight streaming (1.00x W & 1.00x X on S2/S3/MMP!)
#pragma once
#include <cstdint>
#include "xvla_common.hpp"

#ifndef XVLA_NCOL
#define XVLA_NCOL 11
#endif

namespace xv {

constexpr uint32_t NCOL = XVLA_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "XVLA_VISION runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;

constexpr uint32_t PAGE_TILES = 8;
constexpr uint32_t W8_PAGES = 12;   // 96 bfp8 tiles = 104 KB
constexpr uint32_t W16_PAGES = 4;   // 32 bf16 tiles = 65 KB
constexpr uint32_t ARENA_BYTES = 819200;  // 800 KB = 200 fp32 tiles = 400 bf16 tiles
constexpr uint32_t OPD_WORDS = 16;
constexpr uint32_t OPD_BYTES = OPD_WORDS * 4;  // 64 B per op descriptor
constexpr uint32_t PLAN_WORDS = 16;            // [n_pairs, src0, sel0, ..., src6, sel6, pad]
constexpr uint32_t PLAN_BYTES = PLAN_WORDS * 4;

// ------------------------------------------------------------------ Op kinds
constexpr uint32_t OP_DONE        = 0;
constexpr uint32_t OP_LINEAR      = 1;
constexpr uint32_t OP_LN          = 2;
constexpr uint32_t OP_DWCONV      = 3;
constexpr uint32_t OP_DOWN_IM2COL = 4;
constexpr uint32_t OP_SEL_XFORM   = 5;
constexpr uint32_t OP_WIN_ATTN    = 6;
constexpr uint32_t OP_CHAN_ATTN   = 7;

// Op descriptor word layout (16 uint32s = 64 B)
constexpr uint32_t OD_KIND  = 0;
constexpr uint32_t OD_IN    = 1;  // DRAM buf id (0..5)
constexpr uint32_t OD_OUT   = 2;  // DRAM buf id (0..5)
constexpr uint32_t OD_RES   = 3;  // DRAM buf id (0..5) or 0xFF if none
constexpr uint32_t OD_P0    = 4;
constexpr uint32_t OD_P1    = 5;
constexpr uint32_t OD_P2    = 6;
constexpr uint32_t OD_P3    = 7;
constexpr uint32_t OD_P4    = 8;
constexpr uint32_t OD_P5    = 9;
constexpr uint32_t OD_P6    = 10;
constexpr uint32_t OD_P7    = 11;
constexpr uint32_t OD_P8    = 12;
constexpr uint32_t OD_P9    = 13;
constexpr uint32_t OD_P10   = 14;
constexpr uint32_t OD_FLAGS = 15;

// OP_LINEAR flags
constexpr uint32_t FL_GELU    = 1u << 0;
constexpr uint32_t FL_RES     = 1u << 1;
constexpr uint32_t FL_MASK    = 1u << 2;
constexpr uint32_t FL_MCAST_X = 1u << 3;
constexpr uint32_t FL_HAS_GB  = 1u << 4;  // OP_LN: apply gamma/beta
constexpr uint32_t FL_ADD_POS = 1u << 5;  // OP_SEL_XFORM: add mmp_pos to X before Sel @ X!

// ------------------------------------------------------------------ DRAM buffer IDs (in common args)
constexpr uint32_t BUF_IN  = 0;  // conv0 im2col input [B*112, 5]
constexpr uint32_t BUF_A   = 1;  // scratch A (primary feature map)
constexpr uint32_t BUF_B   = 2;  // scratch B (secondary feature map / windows)
constexpr uint32_t BUF_C   = 3;  // scratch C (wide QKV / FC1 / down_im2col)
constexpr uint32_t BUF_D   = 4;  // scratch D (win_attn out / MMP)
constexpr uint32_t BUF_OUT = 5;  // final img_feats [B*2, 32] -> Stage 2!
constexpr uint32_t N_BUFS  = 6;

// ------------------------------------------------------------------ Resident Constant Tiles (CB_CONST, 23 bf16 tiles)
constexpr uint32_t C_ONES     = 0;
constexpr uint32_t C_IDENT    = 1;
constexpr uint32_t C_ZERO     = 2;
constexpr uint32_t C_E0       = 3;
constexpr uint32_t C_SHIFT_L1 = 4;   // dx = -1 (down 1)
constexpr uint32_t C_SHIFT_R1 = 5;   // dx = +1 (up 1)
constexpr uint32_t C_SEAM_DN  = 6;   // W_t=2 tile0 row31 -> tile1 row0
constexpr uint32_t C_SEAM_UP  = 7;   // W_t=2 tile1 row0 -> tile0 row31
constexpr uint32_t C_MASK_W0  = 8;   // rows 0..23 = 1 (W=56 tile1)
constexpr uint32_t C_MASK_W1  = 9;   // rows 0..27 = 1 (W=28)
constexpr uint32_t C_MASK_W2  = 10;  // rows 0..13 = 1 (W=14)
constexpr uint32_t C_MASK_W3  = 11;  // rows 0..6  = 1 (W=7)
constexpr uint32_t C_MASK_MMP = 12;  // rows 0..17 = 1 (MMP tile1: 50-32=18)
constexpr uint32_t C_D0_T0    = 13;  // downsampler dx=0, src tile 0
constexpr uint32_t C_D0_T1    = 14;  // downsampler dx=0, src tile 1
constexpr uint32_t C_DP1_T0   = 15;  // downsampler dx=+1, src tile 0
constexpr uint32_t C_DP1_T1   = 16;  // downsampler dx=+1, src tile 1
constexpr uint32_t C_DM1_T0   = 17;  // downsampler dx=-1, src tile 0
constexpr uint32_t C_DM1_T1   = 18;  // downsampler dx=-1, src tile 1
constexpr uint32_t C_WIN_MSK  = 19;  // cols 16..31 = -1e9 (window attn tile 4 key mask)
constexpr uint32_t N_CONST    = 20;

// ------------------------------------------------------------------ Circular Buffers (0..12, ALL STRICT 1P/1C!)
constexpr uint32_t CB_W8    = 0;   // bfp8 [96]       NCRISC -> TRISC_UNPACK
constexpr uint32_t CB_W16   = 1;   // bf16 [32]       NCRISC -> TRISC_UNPACK
constexpr uint32_t CB_CONST = 2;   // bf16 [20]       BRISC  -> TRISC_UNPACK
constexpr uint32_t CB_OPD   = 3;   // raw  [2*64 B]   BRISC  -> TRISC_UNPACK
constexpr uint32_t CB_SYNC  = 4;   // raw  [2048 B]   BRISC only
constexpr uint32_t CB_ARENA = 5;   // raw  [819,200B] shared dynamic L1 arena
// Aliased onto CB_ARENA:
constexpr uint32_t CB_ACC   = 6;   // fp32 UnpackToDestFp32: TRISC_PACK -> TRISC_UNPACK
constexpr uint32_t CB_XMC   = 7;   // bf16: BRISC -> TRISC_UNPACK
constexpr uint32_t CB_AUX   = 8;   // bf16: BRISC -> TRISC_UNPACK
constexpr uint32_t CB_OUT16 = 9;   // bf16: TRISC_PACK -> BRISC
constexpr uint32_t CB_TMP16 = 10;  // bf16: TRISC_PACK -> TRISC_UNPACK
constexpr uint32_t CB_TMP32 = 11;  // fp32 Default FPU: TRISC_PACK -> TRISC_UNPACK
constexpr uint32_t CB_M     = 12;  // bf16: TRISC_PACK -> TRISC_UNPACK
constexpr uint32_t N_CBS    = 13;

// ------------------------------------------------------------------ Arena sub-offsets (strictly <= 819,200 B!)
// OP_LINEAR:
//   ct == 1: ACC [0..163,840] (40 fp32), XMC/AUX/OUT16 [163,840..819,200] (320 bf16; AUX/OUT16 disjoint in time!)
//   ct >= 2: ACC [0..327,680] (80 fp32), XMC [327,680..655,360] (160 bf16), AUX [655,360..671,744], OUT16 [671,744..688,128]
constexpr uint32_t LIN_ACC_OFF    = 0;
constexpr uint32_t LIN_AUX_TOP    = ARENA_BYTES - 16384;  // 802,816 (8 bf16 tiles for res!)

// OP_LN (C_t <= 64):
constexpr uint32_t LN_X_OFF   = 0;       // 64 * 2048 = 131,072
constexpr uint32_t LN_GB_OFF  = 131072;  // 128 * 2048 = 262,144 -> 393,216
constexpr uint32_t LN_T32_OFF = 393216;  // 2 * 4096 = 8,192 -> 401,408
constexpr uint32_t LN_MR_OFF  = 401408;  // 2 * 4096 = 8,192 -> 409,600
constexpr uint32_t LN_OUT_OFF = 409600;  // 64 * 2048 = 131,072 -> 540,672

// OP_DWCONV:
constexpr uint32_t DW_AUX_OFF = 0;      // 10 * 2048 = 20,480 (w[0..8], b[9])
constexpr uint32_t DW_X_OFF   = 20480;  // 6 * 2048 = 12,288 -> 32,768
constexpr uint32_t DW_T16_OFF = 32768;  // 6 * 2048 = 12,288 -> 45,056
constexpr uint32_t DW_OUT_OFF = 45056;  // 1 * 2048 = 2,048 -> 47,104

// OP_DOWN_IM2COL:
constexpr uint32_t DN_X_OFF   = 0;      // 6 * 2048 = 12,288
constexpr uint32_t DN_OUT_OFF = 12288;  // 9 * 2048 = 18,432 -> 30,720

// OP_SEL_XFORM:
constexpr uint32_t SX_X_OFF   = 0;      // 7 * 2048 = 14,336
constexpr uint32_t SX_AUX_OFF = 14336;  // 15 * 2048 = 30,720 -> 45,056
constexpr uint32_t SX_T16_OFF = 45056;  // up to 7 * 2048 = 14,336 -> 59,392
constexpr uint32_t SX_OUT_OFF = 65536;  // 1 * 2048 = 2,048 -> 67,584

// OP_WIN_ATTN:
constexpr uint32_t WA_Q_OFF   = 0;      // 5 * 2048 = 10,240
constexpr uint32_t WA_KV_OFF  = 10240;  // 10 * 2048 = 20,480 -> 30,720
constexpr uint32_t WA_SS_OFF  = 30720;  // 5 * 2048 = 10,240 -> 40,960
constexpr uint32_t WA_M_OFF   = 40960;  // 1 * 2048 = 2,048 -> 43,008
constexpr uint32_t WA_OUT_OFF = 43008;  // 5 * 2048 = 10,240 -> 53,248

// OP_CHAN_ATTN (Nr <= 112):
constexpr uint32_t CA_Q_OFF   = 0;       // <= 112 * 2048 = 229,376
constexpr uint32_t CA_KV_OFF  = 229376;  // <= 224 * 2048 = 458,752 -> 688,128
constexpr uint32_t CA_T16_OFF = 688128;  // 2 * 2048 = 4,096 -> 692,224
constexpr uint32_t CA_M_OFF   = 692224;  // 1 * 2048 = 2,048 -> 694,272
constexpr uint32_t CA_ACC_OFF = 696320;  // 1 * 4096 = 4,096 -> 700,416
constexpr uint32_t CA_OUT_OFF = 700416;  // 8 * 2048 = 16,384 -> 716,800

// ------------------------------------------------------------------ Sync words (cumulative, 16B stride)
constexpr uint32_t STRIDE = 16;
constexpr uint32_t S_ARR      = 0;  // all NCORES -> Hub: op finished
constexpr uint32_t S_GO       = 1;  // Hub -> all NCORES: next op starts
constexpr uint32_t S_XR_ARR   = 2;  // 8 X-readers (8, 0..7) -> Hub: X chunk landed in Hub's arena
constexpr uint32_t S_XR_RDY   = 3;  // Hub -> 8 X-readers: Hub finished previous mcast, ready for next chunk
constexpr uint32_t S_XM_RDY   = 4;  // CG compute cores -> Hub: ready to receive X chunk in CB_XMC
constexpr uint32_t S_XM_FLAG  = 5;  // Hub -> CG compute cores: X chunk landed in CB_XMC
constexpr uint32_t S_SRC0     = 16; // 16..23: local mcast flag source words
constexpr uint32_t S_WORDS    = 32;
constexpr uint32_t SYNC_BYTES = 2048;

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_NOPS   = 0;
constexpr uint32_t CT_EPS    = 1;
constexpr uint32_t CT_B      = 2;  // num_cameras (2)
constexpr uint32_t CT_ACC    = 3;  // TensorAccessorArgs

// ------------------------------------------------------------------ Per-core runtime args
constexpr uint32_t A_X       = 0;
constexpr uint32_t A_Y       = 1;
constexpr uint32_t A_CID     = 2;  // y * NCOL + x (0..NCORES-1)
constexpr uint32_t A_BANK    = 3;
constexpr uint32_t A_W8_OFF  = 4;
constexpr uint32_t A_W8_P    = 5;
constexpr uint32_t A_W16_OFF = 6;
constexpr uint32_t A_W16_P   = 7;
constexpr uint32_t N_RT_ARGS = 8;

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_HUB_X    = 0;
constexpr uint32_t C_HUB_Y    = 1;
constexpr uint32_t C_HUB0_X   = 2;
constexpr uint32_t C_HUB0_Y   = 3;
constexpr uint32_t C_RALL_X0  = 4;   // 4..7: (0,0)..(NCOL-1,9)
constexpr uint32_t C_R32_X0   = 8;   // 8..11: (0,0)..(7,3) = 32 cores (lo half)
constexpr uint32_t C_R32H_X0  = 12;  // 12..15: (0,4)..(7,7) = 32 cores (hi half)
constexpr uint32_t C_R48_X0   = 16;  // 16..19: (0,0)..(7,5) = 48 cores
constexpr uint32_t C_R64_X0   = 20;  // 20..23: (0,0)..(7,7) = 64 cores
constexpr uint32_t C_RXR_X0   = 24;  // 24..27: (8,0)..(8,7) = 8 X-reader cores
constexpr uint32_t C_RXR0_X0  = 28;  // 28..31: (8,0)..(8,3) = 4 X-reader cores (lo)
constexpr uint32_t C_RXR1_X0  = 32;  // 32..35: (8,4)..(8,7) = 4 X-reader cores (hi)
constexpr uint32_t C_BUF0     = 36;  // 36..41: BUF_IN, BUF_A, BUF_B, BUF_C, BUF_D, BUF_OUT
constexpr uint32_t C_OPTAB    = 42;  // op_table DRAM address (64B pages)
constexpr uint32_t C_PARAM16  = 43;  // interleaved bf16 LN gamma/beta & DWCONV kernels
constexpr uint32_t C_SELTIL   = 44;  // interleaved bf16 unique selection tiles
constexpr uint32_t C_SELPLN   = 45;  // interleaved uint32 sel_plan (64B pages)
constexpr uint32_t C_MMPPOS   = 46;  // interleaved bf16 mmp_pos_plus_temp [7*32, 2048]
constexpr uint32_t C_CONST    = 47;  // interleaved bf16 consts [20*32, 32]
constexpr uint32_t C_W8       = 48;  // 8-bank striped bfp8 weight arena
constexpr uint32_t C_W16      = 49;  // 8-bank striped bf16 linear bias arena
constexpr uint32_t N_COMMON   = 50;

}  // namespace xv
