// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (LW_VAE_ENC) persistent megakernel — Row-Aligned TILE_LAYOUT + Associative FPU Shift
// + 2D Multicast (8-bank vertical bfp8 weight mcast + horizontal input mcast across cgs)
// + 3D Causal 6/9/12-row Rolling L1 Ring + 3-Slot CB_ACC u-Ring + Pure-FPU 3D AvgDown3D:
//   Exact 3D Causal T=13 Wan2.2 VAE Encoder (conv_in + 4 ResidualDownBlocks w/ 3x3x3 causal Conv3d,
//   3x3 stride-2 spatial downsample, 3x1x1 stride-2 temporal downsample, AvgDown3D + MidBlock w/
//   4-frame 1-head 392-tok SDPA + norm_out + conv_out) + Fused QuantConv/Std/Patchify -> [416, 3072] TILE_LAYOUT.
#pragma once
#include <cstdint>
#include "../../lw_common.hpp"

#ifndef LW_NCOL
#define LW_NCOL 11
#endif

namespace lv {

constexpr uint32_t NCOL = LW_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "LW_VAE_ENC runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ Op kinds
constexpr uint32_t OP_DONE     = 0;
constexpr uint32_t OP_CONV     = 1;  // 3x3x3 causal, 3x3 s2, 3x1x1 time_s2, or 1x1 (Row-Aligned TILE_LAYOUT!)
constexpr uint32_t OP_RMS      = 2;  // WanRMS_norm(C) + optional SiLU (TILE_LAYOUT -> TILE_LAYOUT)
constexpr uint32_t OP_AVGDOWN  = 3;  // 100% Pure-FPU 3D AvgDown3D (ft=1|2, fs=1|2) + residual add
constexpr uint32_t OP_MID_ATTN = 4;  // 4 frames x 14 Q-rows = 56 parallel cores, 1-head 392-tok SDPA
constexpr uint32_t OP_PATCH4   = 5;  // Fused 2x2 patchify(4x14x28x96 -> 392x384) + Linear(384->3072) -> VTOK

// Conv mode (bits 0..2 of op.flags)
constexpr uint32_t CF_3X3X3     = 0;  // 27-tap causal 3x3x3 s1 pad_t=(2,0) pad_hw=1
constexpr uint32_t CF_3X3_S2    = 1;  // 9-tap spatial 3x3 s2 pad=(0,1,0,1) per frame
constexpr uint32_t CF_TIME_S2   = 2;  // 3-tap temporal 3x1x1 s2 (out[0]=in[0], out[k]=conv(2k-2..2k))
constexpr uint32_t CF_1X1       = 3;  // 1-tap 1x1 per pixel
constexpr uint32_t CF_MODE_MASK = 3;
constexpr uint32_t CF_ADD_RES   = 4;  // fuse + res_buf in fp32 DST

// Buffer IDs (indices into common runtime args C_BUF0 .. C_BUF7)
constexpr uint32_t BUF_PIX  = 0;  // [13*784*32, 32]   TILE_LAYOUT bf16 (13x112x224 patchified input)
constexpr uint32_t BUF_B0   = 1;  // [13*784*32, 160]  TILE_LAYOUT bf16 scratch (50,960 tiles = 104 MB)
constexpr uint32_t BUF_B1   = 2;  // [13*784*32, 160]  TILE_LAYOUT bf16 scratch
constexpr uint32_t BUF_B2   = 3;  // [13*784*32, 160]  TILE_LAYOUT bf16 scratch
constexpr uint32_t BUF_B3   = 4;  // [13*784*32, 160]  TILE_LAYOUT bf16 scratch
constexpr uint32_t BUF_QKV  = 5;  // [4*14*32, 1920]   TILE_LAYOUT bf16 (MidBlock Q|K|V for 4 frames)
constexpr uint32_t BUF_MOUT = 6;  // [4*14*32, 640]    TILE_LAYOUT bf16 (MidBlock attn out for 4 frames)
constexpr uint32_t BUF_VTOK = 7;  // [13*32, 3072]     TILE_LAYOUT bf16 (392 clean video tokens -> Stage 2)

// Extended VAE constant tiles in CB_CONST (20 bf16 tiles = 40 KB):
constexpr uint32_t VC_ONES   = 0;
constexpr uint32_t VC_IDENT  = 1;
constexpr uint32_t VC_ZERO   = 2;
constexpr uint32_t VC_E0     = 3;
constexpr uint32_t VC_S_DN   = 4;   // [r, r-1] = 1 for r=1..31
constexpr uint32_t VC_S_UP   = 5;   // [r, r+1] = 1 for r=0..30
constexpr uint32_t VC_E_0_31 = 6;   // [0, 31] = 1
constexpr uint32_t VC_E_31_0 = 7;   // [31, 0] = 1
constexpr uint32_t VC_D_EV0  = 8;   // [r, 2r] = 1 for r=0..15 (also right-mul EXP_EV_LO!)
constexpr uint32_t VC_D_EV1  = 9;   // [16+r, 2r] = 1 for r=0..15 (also right-mul EXP_EV_HI!)
constexpr uint32_t VC_D_OD0  = 10;  // [r, 2r+1] = 1 for r=0..15 (also right-mul EXP_OD_LO!)
constexpr uint32_t VC_D_OD1  = 11;  // [16+r, 2r+1] = 1 for r=0..15 (also right-mul EXP_OD_HI!)
constexpr uint32_t VC_D2_A   = 12;  // [r, 2r+2] = 1 for r=0..14
constexpr uint32_t VC_D2_B   = 13;  // [15, 0] = 1, [16+r, 2r+2] = 1 for r=0..14
constexpr uint32_t VC_AVG0   = 14;  // [r, 2r] = [r, 2r+1] = 0.25 for r=0..15
constexpr uint32_t VC_AVG1   = 15;  // [16+r, 2r] = [16+r, 2r+1] = 0.25 for r=0..15
constexpr uint32_t VC_M16    = 16;  // rows 0..15 = 1, 16..31 = 0 (W=112)
constexpr uint32_t VC_M24    = 17;  // rows 0..23 = 1, 24..31 = 0 (W=56)
constexpr uint32_t VC_M28    = 18;  // rows 0..27 = 1, 28..31 = 0 (W=28)
constexpr uint32_t VC_MSK28  = 19;  // cols 0..27 = 0, 28..31 = -1e9 (MidAttn 14x28)
constexpr uint32_t VC_N      = 20;

// Op descriptor record (stored in DRAM op-table, 32 uint32 words = 128 B, exact 64B DRAM alignment!)
struct VaeOp {
    uint32_t kind;
    uint32_t flags;     // OP_CONV: mode | CF_ADD_RES; OP_RMS: silu; OP_AVGDOWN: ft (1 or 2)
    uint32_t src_buf;
    uint32_t dst_buf;
    uint32_t res_buf;
    uint32_t t_in;
    uint32_t h_in;
    uint32_t w_in_t;    // ceil(w_in / 32): 7, 4, 2, 1
    uint32_t c_in_t;    // 1, 3, 5, 10, 20
    uint32_t t_out;
    uint32_t h_out;
    uint32_t w_out_t;   // 7, 4, 2, 1
    uint32_t c_out_t;   // 3, 5, 10, 20, 60, 96
    uint32_t c_blk;     // 1, 2, 4, 6
    uint32_t w_off;     // per-bank byte offset in 8-bank bfp8 W_ARENA
    uint32_t vec_off;   // tile offset in VEC buffer
    uint32_t aux0;      // OP_CONV: pad_mask (0 or VC_M16..28); OP_RMS: f32_bits(1/C); OP_AVGDOWN: fs (1 or 2)
    uint32_t aux1;      // OP_CONV: chunk_t per bank; OP_RMS: f32_bits(1e-12/C)
    uint32_t aux2;      // OP_CONV: ring_s (2, 3, 4)
    uint32_t aux3;      // OP_CONV: exact w_tiles in L1 (540 for n_cg==20, else 8*chunk_t)
    uint32_t pad[12];
};
static_assert(sizeof(VaeOp) == 128, "VaeOp must be 128 bytes");
constexpr uint32_t MAX_OPS = 72;

// ------------------------------------------------------------------ Circular Buffers (0..22 < 32!)
// Dynamic CBs (0..17) aliased onto ONE contiguous 1088 KB L1 arena (CB_ARENA = 17):
constexpr uint32_t CB_IN0    = 0;   // bf16 input tiles
constexpr uint32_t CB_W      = 1;   // bfp8 weights
constexpr uint32_t CB_RES    = 2;   // bf16 residual tiles
constexpr uint32_t CB_OUT    = 3;   // bf16 output tiles
constexpr uint32_t CB_GAM    = 4;   // bf16 RMSNorm gamma tiles
constexpr uint32_t CB_SQ     = 5;   // fp32 RMSNorm sum-of-squares (Default FPU operand)
constexpr uint32_t CB_RSTD   = 6;   // fp32 RMSNorm rstd (UnpackToDestFp32)
constexpr uint32_t CB_ACC0   = 7;   // fp32 Associative shift staging slot 0 (or full ACC for 3x3_s2)
constexpr uint32_t CB_ACC1   = 8;   // fp32 Associative shift staging slot 1 (3-slot u-ring!)
constexpr uint32_t CB_ACC2   = 9;   // fp32 Associative shift staging slot 2 (3-slot u-ring!)
// MidAttn dynamic CBs (also aliased onto CB_ARENA):
constexpr uint32_t CB_Q      = 10;  // bf16 [20]
constexpr uint32_t CB_K      = 11;  // bf16 [40] (double-buffered 20+20)
constexpr uint32_t CB_V      = 12;  // bf16 [280] (14 * 20)
constexpr uint32_t CB_SC     = 13;  // bf16 [14]
constexpr uint32_t CB_M      = 14;  // bf16 [2]  (MidAttn row max OR AvgDown sp_a/sp_b)
constexpr uint32_t CB_MF     = 15;  // fp32 [1]  (UnpackToDestFp32)
constexpr uint32_t CB_PF     = 16;  // fp32 [14] (Default FPU operand)
constexpr uint32_t CB_ARENA  = 17;  // raw 1,114,112 B (1088 KB = 16 * 69,632 B = 1024*T8 = 544*T16 = 272*T32!)
// Static CBs (never aliased onto CB_ARENA):
constexpr uint32_t CB_CONST  = 18;  // bf16 [20] resident constants (40 KB)
constexpr uint32_t CB_BIAS   = 19;  // bf16 [6]  output bias tiles (12 KB — outside arena so blk2_res fits cleanly!)
constexpr uint32_t CB_OPD    = 20;  // raw [256 B] x 4 slots NCRISC -> TRISC
constexpr uint32_t CB_ROWRDY = 21;  // raw [16 B] x 4 slots ring token NCRISC -> TRISC
constexpr uint32_t CB_SYNC   = 22;  // raw [10,240 B] sync words + local VaeOp[72] table
constexpr uint32_t N_CBS     = 23;

constexpr uint32_t ARENA_BYTES = 16 * 69632;  // 1,114,112 B (exact multiple of T8, T16, T32!)
constexpr uint32_t OPD_BYTES   = 256;
constexpr uint32_t STRIDE      = 16;
constexpr uint32_t OPTAB_OFF   = 64 * STRIDE;                     // 1024 B
constexpr uint32_t SYNC_BYTES  = OPTAB_OFF + MAX_OPS * sizeof(VaeOp);  // 10,240 B

// ------------------------------------------------------------------ Dynamic ConvLayout inside CB_ARENA
struct ConvLayout {
    uint32_t w_off;
    uint32_t in0_off;
    uint32_t in0_tiles;
    uint32_t acc_off;
    uint32_t acc_slot_tiles;  // ct3 for 3x3x3 u-ring, or w_in_t*ct3 for 3x3_s2
    uint32_t res_off;
    uint32_t res_slots;
    uint32_t out_off;
    uint32_t out_slots;
};

FORCE_INLINE ConvLayout make_conv_layout(
    uint32_t mode, bool add_res, uint32_t w_in_t, uint32_t c_in_t, uint32_t w_out_t, uint32_t c_blk,
    uint32_t w_tiles_l1, uint32_t ring_s) {
    ConvLayout L{};
    L.w_off = 0;
    L.in0_off = w_tiles_l1 * lw::T8;  // every multiple of T8=1088 is 64B aligned!
    const uint32_t nf = (mode == CF_3X3X3 || mode == CF_TIME_S2) ? 3u : 1u;
    L.in0_tiles = ring_s * nf * w_in_t * c_in_t;
    L.acc_off = L.in0_off + L.in0_tiles * lw::T16;
    const uint32_t ct3 = 3u * c_blk;
    uint32_t acc_tot = 0;
    if (mode == CF_3X3X3) {
        L.acc_slot_tiles = ct3;
        acc_tot = ((w_in_t < 3u) ? w_in_t : 3u) * ct3;
    } else if (mode == CF_3X3_S2) {
        L.acc_slot_tiles = w_in_t * ct3;
        acc_tot = L.acc_slot_tiles;
    } else {
        L.acc_slot_tiles = 0;
        acc_tot = 0;
    }
    L.res_off = L.acc_off + acc_tot * lw::T32;
    const uint32_t slots = (mode == CF_3X3X3 && ring_s == 2u) ? 1u : 2u;
    L.res_slots = slots;
    L.out_slots = slots;
    const uint32_t out_row_tiles = w_out_t * c_blk;
    L.out_off = L.res_off + (add_res ? (slots * out_row_tiles * lw::T16) : 0u);
    return L;
}

// ------------------------------------------------------------------ 2D-Multicast Conv Grid Geometry
// Maps (x, y) -> (active, cg, x0, seg_len, lx, y0, v_len, ly, grp_id, grp_cnt)
struct ConvGrid {
    bool active;
    uint32_t cg;
    uint32_t x0, seg_len, lx;   // horizontal input-mcast segment [x0 .. x0+seg_len-1] at row y
    uint32_t y0, v_len, ly;     // vertical weight-mcast segment [y0 .. y0+v_len-1] at col x
    uint32_t grp_id, grp_cnt;   // spatial-row work group index (identical for all lx in horizontal segment!)
};

FORCE_INLINE ConvGrid make_conv_grid(uint32_t n_cg, uint32_t x, uint32_t y) {
    ConvGrid g{};
    if (n_cg == 20) {
        if (x >= 10) return g;
        g.active = true;
        const uint32_t hy = (y >= 5) ? 1u : 0u;
        g.cg = hy * 10u + x;
        g.x0 = 0; g.seg_len = 10; g.lx = x;
        g.y0 = hy * 5u; g.v_len = 5; g.ly = y - g.y0;
        g.grp_id = g.ly; g.grp_cnt = 5;
    } else if (n_cg == 10) {
        if (x >= 10) return g;
        g.active = true;
        g.cg = x;
        g.x0 = 0; g.seg_len = 10; g.lx = x;
        g.y0 = 0; g.v_len = 10; g.ly = y;
        g.grp_id = y; g.grp_cnt = 10;
    } else if (n_cg == 5) {
        if (x >= 10) return g;
        g.active = true;
        const uint32_t hx = (x >= 5) ? 1u : 0u;
        g.x0 = hx * 5u; g.seg_len = 5; g.lx = x - g.x0;
        g.cg = g.lx;
        g.y0 = 0; g.v_len = 10; g.ly = y;
        g.grp_id = hx * 10u + y; g.grp_cnt = 20;
    } else {
        // n_cg == 3 (conv_out): 3 horizontal segments x=0..2, 3..5, 6..8
        if (x >= 9) return g;
        g.active = true;
        const uint32_t hx = x / 3u;
        g.x0 = hx * 3u; g.seg_len = 3; g.lx = x - g.x0;
        g.cg = g.lx;
        g.y0 = 0; g.v_len = 10; g.ly = y;
        g.grp_id = hx * 10u + y; g.grp_cnt = 30;
    }
    return g;
}

// ------------------------------------------------------------------ Fixed Arena layouts for RMS / AVGDOWN / MID_ATTN / PATCH4
// 2) OP_RMS:
constexpr uint32_t RM_GAM  = 0;       // 20 * 2048 = 40,960
constexpr uint32_t RM_IN0  = 40960;   // 40 * 2048 = 81,920 (double-buf)
constexpr uint32_t RM_SQ   = 122880;  // 1  * 4096 =  4,096
constexpr uint32_t RM_RSTD = 126976;  // 1  * 4096 =  4,096
constexpr uint32_t RM_OUT  = 131072;  // 40 * 2048 = 81,920 (double-buf -> 212,992)

// 3) OP_AVGDOWN:
constexpr uint32_t AD_IN0  = 0;       // 16 * 2048 = 32,768 (double-buf 8+8 for ft=2!)
constexpr uint32_t AD_RES  = 32768;   // 4  * 2048 =  8,192 (double-buf 2+2)
constexpr uint32_t AD_AVG  = 40960;   // 2  * 2048 =  4,096 (sp_a, sp_b)
constexpr uint32_t AD_OUT  = 45056;   // 4  * 2048 =  8,192 (double-buf 2+2 -> 53,248)

// 4) OP_MID_ATTN (14 rows x 20 D-tiles per frame, 56 cores across 4 frames!):
constexpr uint32_t MA_Q   = 0;                        // 20 * 2048 = 40,960
constexpr uint32_t MA_K   = MA_Q  + 20 * lw::T16;     // 40,960 (+81,920 = 122,880, double-buf 40t)
constexpr uint32_t MA_SC  = MA_K  + 40 * lw::T16;     // 122,880 (+28,672 = 151,552)
constexpr uint32_t MA_M   = MA_SC + 14 * lw::T16;     // 151,552 (+2,048 = 153,600)
constexpr uint32_t MA_MF  = MA_M  + 1  * lw::T16;     // 153,600 (+4,096 = 157,696)
constexpr uint32_t MA_PF  = MA_MF + 1  * lw::T32;     // 157,696 (+57,344 = 215,040)
constexpr uint32_t MA_V   = MA_PF + 14 * lw::T32;     // 215,040 (+573,440 = 788,480)
constexpr uint32_t MA_OUT = MA_V  + 280 * lw::T16;    // 788,480 (+40,960 = 829,440 <= 1,114,112!)

// 5) OP_PATCH4 (4 frames x 98 tok = 392 tok -> 13 M-tiles x 24 cgs):
constexpr uint32_t PT_W   = 0;        // 48 * 1088 = 52,224 (64B aligned!)
constexpr uint32_t PT_IN0 = 53248;    // 24 * 2048 = 49,152 (double-buf 12+12 -> 102,400)
constexpr uint32_t PT_OUT = 102400;   // 8  * 2048 = 16,384 (double-buf 4+4   -> 118,784)
constexpr uint32_t PT_SCR = 118784;   // 24 * 2048 = 49,152 (up to 8 rows x 3t -> 167,936)

// TRISC OPD word indices (<= 64 words = 256 B):
constexpr uint32_t OD_KIND  = 0;
constexpr uint32_t OD_FLAGS = 1;
constexpr uint32_t OD_CIN_T = 2;
constexpr uint32_t OD_CBLK  = 3;
constexpr uint32_t OD_WINT  = 4;
constexpr uint32_t OD_WOUTT = 5;
constexpr uint32_t OD_HIN   = 6;
constexpr uint32_t OD_HOUT  = 7;
constexpr uint32_t OD_ROW0  = 8;    // starting output row (OP_CONV) or lin (OP_AVGDOWN)
constexpr uint32_t OD_NWORK = 9;    // number of rows / items
constexpr uint32_t OD_AUX0  = 10;   // pad_mask (OP_CONV) / invc (OP_RMS) / fs (OP_AVGDOWN)
constexpr uint32_t OD_AUX1  = 11;   // w_tiles_l1 (OP_CONV) / eps (OP_RMS) / t_out (OP_AVGDOWN)
constexpr uint32_t OD_AUX2  = 12;   // ring_s (OP_CONV)
constexpr uint32_t OD_ABASE = 13;   // cbase(CB_ARENA)
constexpr uint32_t OD_N     = 14;

// ------------------------------------------------------------------ Sync words (at CB_SYNC base, 0..31)
constexpr uint32_t S_GO       = 0;
constexpr uint32_t S_ARR      = 1;
constexpr uint32_t S_NCDONE   = 2;
constexpr uint32_t S_BRDONE   = 3;
constexpr uint32_t S_SRC_GO   = 4;
constexpr uint32_t S_SRC_WM   = 5;
constexpr uint32_t S_SRC_IN   = 6;
constexpr uint32_t S_SEG_FREE = 7;
constexpr uint32_t S_SEG_GO   = 8;
constexpr uint32_t S_SRC_SEG  = 9;
constexpr uint32_t S_WM0      = 10;  // 10..17: up to 8 vertical weight chunk completion flags
constexpr uint32_t S_IN0      = 18;  // 18..27: up to 10 horizontal input slice completion flags

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_NOPS = 0;
constexpr uint32_t CT_ACC  = 1;

// ------------------------------------------------------------------ Per-core runtime args
constexpr uint32_t R_X     = 0;
constexpr uint32_t R_Y     = 1;
constexpr uint32_t R_LIN   = 2;
constexpr uint32_t R_HUBX  = 3;
constexpr uint32_t R_HUBY  = 4;
constexpr uint32_t R_GX0   = 5;
constexpr uint32_t R_GY0   = 6;
constexpr uint32_t R_GX1   = 7;
constexpr uint32_t R_GY1   = 8;
constexpr uint32_t R_NOCX0 = 9;   // 9..20: physical NoC X for logical cols 0..11 (12 entries)
constexpr uint32_t R_NOCY0 = 21;  // 21..30: physical NoC Y for logical rows 0..9 (10 entries)
constexpr uint32_t R_N     = 31;

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_BUF0   = 0;   // 0..7: PIX, B0, B1, B2, B3, QKV, MOUT, VTOK
constexpr uint32_t C_WARENA = 8;   // 8-bank striped bfp8 weight arena
constexpr uint32_t C_VEC    = 9;   // bias + gamma row-bcast tiles (bf16 TILE_LAYOUT)
constexpr uint32_t C_CONST  = 10;  // 20 constant tiles (bf16 TILE_LAYOUT)
constexpr uint32_t C_OPTAB  = 11;  // VaeOp[NOPS] table (ROW_MAJOR uint32, 128B/page)
constexpr uint32_t N_COMMON = 12;

}  // namespace lv
