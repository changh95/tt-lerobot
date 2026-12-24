// SPDX-License-Identifier: Apache-2.0
//
// LVA_VAE_ENC persistent megakernel — Streaming 3D Causal Wan2.2 VAE Encoder on Blackhole:
//   - Row-Aligned TILE_LAYOUT + Associative FPU Shift + 2D Multicast (8-bank vertical bfp8 weight mcast
//     + horizontal input mcast across cgs) + Persistent DRAM Causal Feature Cache (BUF_CACHE)
//   - Runtime CTRL_BUF [n_frames, is_first] -> ONE single Metal trace handles F=1 (chunk 0),
//     F=12 (chunk 1), F=16 (chunk >= 2), or any F=4*k <= 16 across B=2 cameras (128x128 -> 8x8x48)!
//   - Exact algebraic folding of quant_conv[:48] + (mu - latents_mean) / latents_std into conv_out!
#pragma once
#include <cstdint>
#include "lva_common.hpp"

#ifndef LVA_NCOL
#define LVA_NCOL 11
#endif

namespace lvav {

constexpr uint32_t NCOL = LVA_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "LVA_VAE_ENC runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;
constexpr uint32_t B_CAMS = 2;  // 2 cameras (agentview, wrist) processed together in batch!

// ------------------------------------------------------------------ Op kinds
constexpr uint32_t OP_DONE      = 0;
constexpr uint32_t OP_CONV      = 1;  // 3x3x3 causal, 3x3 s2, 3x1x1 time_s2, or 1x1
constexpr uint32_t OP_RMS       = 2;  // WanRMS_norm(C) + optional SiLU
constexpr uint32_t OP_AVGDOWN   = 3;  // 100% Pure-FPU 3D AvgDown3D (ft=1|2, fs=1|2) + residual add
constexpr uint32_t OP_MID_ATTN  = 4;  // 2*T_lat frames x 8 Q-rows parallel 1-head 64-tok SDPA
constexpr uint32_t OP_CACHE_UPD = 5;  // Update persistent DRAM causal cache (1-frame or 2-frame)

// Conv flags (bits 0..3)
constexpr uint32_t CF_3X3X3     = 0;
constexpr uint32_t CF_3X3_S2    = 1;
constexpr uint32_t CF_TIME_S2   = 2;
constexpr uint32_t CF_1X1       = 3;
constexpr uint32_t CF_MODE_MASK = 3;
constexpr uint32_t CF_ADD_RES   = 4;
constexpr uint32_t CF_IS_FIRST  = 8;  // passed to TRISC via OD_FLAGS

// Buffer IDs (indices into common runtime args C_BUF0 .. C_BUF8)
constexpr uint32_t BUF_PIX   = 0;  // [2*16*64*2*32, 32]   bf16 TILE_LAYOUT (4096 tiles = 8.4 MB)
constexpr uint32_t BUF_B0    = 1;  // [2*16*64*2*32, 160]  bf16 TILE_LAYOUT (20480 tiles = 41.9 MB)
constexpr uint32_t BUF_B1    = 2;  // [2*16*64*2*32, 160]  bf16 TILE_LAYOUT
constexpr uint32_t BUF_B2    = 3;  // [2*16*64*2*32, 160]  bf16 TILE_LAYOUT
constexpr uint32_t BUF_B3    = 4;  // [2*16*64*2*32, 160]  bf16 TILE_LAYOUT
constexpr uint32_t BUF_QKV   = 5;  // [2*4*8*32, 1920]     bf16 TILE_LAYOUT (3840 tiles = 7.9 MB)
constexpr uint32_t BUF_MOUT  = 6;  // [2*4*8*32, 640]      bf16 TILE_LAYOUT (1280 tiles = 2.6 MB)
constexpr uint32_t BUF_OUT   = 7;  // [2*4*8*32, 64]       bf16 TILE_LAYOUT (128 tiles = 262 KB)
constexpr uint32_t BUF_CACHE = 8;  // [31872*32, 32]       bf16 TILE_LAYOUT (persistent causal cache = 65.3 MB!)

// Extended VAE constant tiles in CB_CONST (19 bf16 tiles = 38 KB):
constexpr uint32_t VC_ONES   = 0;
constexpr uint32_t VC_IDENT  = 1;
constexpr uint32_t VC_ZERO   = 2;
constexpr uint32_t VC_E0     = 3;
constexpr uint32_t VC_S_DN   = 4;   // [r, r-1] = 1 for r=1..31
constexpr uint32_t VC_S_UP   = 5;   // [r, r+1] = 1 for r=0..30
constexpr uint32_t VC_E_0_31 = 6;   // [0, 31] = 1
constexpr uint32_t VC_E_31_0 = 7;   // [31, 0] = 1
constexpr uint32_t VC_D_EV0  = 8;   // [r, 2r] = 1 for r=0..15
constexpr uint32_t VC_D_EV1  = 9;   // [16+r, 2r] = 1 for r=0..15
constexpr uint32_t VC_D_OD0  = 10;  // [r, 2r+1] = 1 for r=0..15
constexpr uint32_t VC_D_OD1  = 11;  // [16+r, 2r+1] = 1 for r=0..15
constexpr uint32_t VC_D2_A   = 12;  // [r, 2r+2] = 1 for r=0..14
constexpr uint32_t VC_D2_B   = 13;  // [15, 0] = 1, [16+r, 2r+2] = 1 for r=0..14
constexpr uint32_t VC_AVG0   = 14;  // [r, 2r] = [r, 2r+1] = 0.25 for r=0..15
constexpr uint32_t VC_AVG1   = 15;  // [16+r, 2r] = [16+r, 2r+1] = 0.25 for r=0..15
constexpr uint32_t VC_M16    = 16;  // rows 0..15 = 1, 16..31 = 0 (W=16)
constexpr uint32_t VC_M8     = 17;  // rows 0..7  = 1, 8..31  = 0 (W=8)
constexpr uint32_t VC_MSK8   = 18;  // cols 0..7  = 0, 8..31  = -1e4 (MidAttn 8x8)
constexpr uint32_t VC_N      = 19;

// Op descriptor record (DRAM op-table, 32 uint32 words = 128 B)
struct VaeOp {
    uint32_t kind;
    uint32_t flags;      // OP_CONV: mode | CF_ADD_RES; OP_RMS: silu; OP_AVGDOWN: ft; OP_CACHE_UPD: n_slots (1 or 2)
    uint32_t src_buf;
    uint32_t dst_buf;
    uint32_t res_buf;
    uint32_t t_div_in;   // temporal divisor from n_frames (1, 2, or 4)
    uint32_t h_in;
    uint32_t w_in_t;     // ceil(w_in / 32): 2 or 1
    uint32_t c_in_t;     // 1, 5, 10, 20
    uint32_t t_div_out;  // temporal divisor from n_frames (1, 2, or 4)
    uint32_t h_out;
    uint32_t w_out_t;    // 2 or 1
    uint32_t c_out_t;    // 2, 5, 10, 20, 60
    uint32_t c_blk;      // 1, 2, 6
    uint32_t w_off;      // per-bank byte offset in 8-bank bfp8 W_ARENA
    uint32_t vec_off;    // tile offset in VEC buffer
    uint32_t aux0;       // OP_CONV: pad_mask (0, VC_M16, VC_M8); OP_RMS: f32_bits(1/C); OP_AVGDOWN: fs (1 or 2)
    uint32_t aux1;       // OP_CONV: chunk_t per bank; OP_RMS: f32_bits(1e-12/C)
    uint32_t aux2;       // OP_CONV: ring_s (4 or 2)
    uint32_t aux3;       // OP_CONV: exact w_tiles in L1 (540 for n_cg==20, else 8*chunk_t)
    uint32_t cache_off;  // tile offset inside BUF_CACHE (for CF_3X3X3, CF_TIME_S2, OP_CACHE_UPD)
    uint32_t pad[11];
};
static_assert(sizeof(VaeOp) == 128, "VaeOp must be 128 bytes");
constexpr uint32_t MAX_OPS = 96;

// ------------------------------------------------------------------ Circular Buffers (0..22)
constexpr uint32_t CB_IN0    = 0;   // bf16 input tiles
constexpr uint32_t CB_W      = 1;   // bfp8 weights
constexpr uint32_t CB_RES    = 2;   // bf16 residual tiles
constexpr uint32_t CB_OUT    = 3;   // bf16 output tiles
constexpr uint32_t CB_GAM    = 4;   // bf16 RMSNorm gamma tiles
constexpr uint32_t CB_SQ     = 5;   // fp32 RMSNorm sum-of-squares (Default FPU operand)
constexpr uint32_t CB_RSTD   = 6;   // fp32 RMSNorm rstd (UnpackToDestFp32)
constexpr uint32_t CB_ACC0   = 7;   // fp32 Associative shift staging slot 0 (or full ACC for 3x3_s2)
constexpr uint32_t CB_ACC1   = 8;   // fp32 Associative shift staging slot 1
constexpr uint32_t CB_ACC2   = 9;   // fp32 Associative shift staging slot 2
// MidAttn dynamic CBs:
constexpr uint32_t CB_Q      = 10;  // bf16 [20]
constexpr uint32_t CB_K      = 11;  // bf16 [40] (double-buffered 20+20)
constexpr uint32_t CB_V      = 12;  // bf16 [160] (8 * 20)
constexpr uint32_t CB_SC     = 13;  // bf16 [8]
constexpr uint32_t CB_M      = 14;  // bf16 [2]  (MidAttn row max OR AvgDown sp_a/sp_b)
constexpr uint32_t CB_MF     = 15;  // fp32 [1]  (UnpackToDestFp32)
constexpr uint32_t CB_PF     = 16;  // fp32 [8]  (Default FPU operand)
constexpr uint32_t CB_ARENA  = 17;  // raw 1,114,112 B (1088 KB = 16 * 69,632 B)
// Static CBs:
constexpr uint32_t CB_CONST  = 18;  // bf16 [19] resident constants (38 KB)
constexpr uint32_t CB_BIAS   = 19;  // bf16 [6]  output bias tiles (12 KB)
constexpr uint32_t CB_OPD    = 20;  // raw [256 B] x 4 slots NCRISC -> TRISC
constexpr uint32_t CB_ROWRDY = 21;  // raw [16 B] x 4 slots ring token NCRISC -> TRISC
constexpr uint32_t CB_SYNC   = 22;  // raw [14,336 B] sync words + CTRL + local VaeOp[96] table
constexpr uint32_t N_CBS     = 23;

constexpr uint32_t ARENA_BYTES = 16 * 69632;  // 1,114,112 B (exact multiple of T8, T16, T32!)
constexpr uint32_t OPD_BYTES   = 256;
constexpr uint32_t STRIDE      = 16;
constexpr uint32_t CTRL_OFF    = 48 * STRIDE;  // 768 B: 64 words (256 B) CTRL_BUF copy
constexpr uint32_t OPTAB_OFF   = 64 * STRIDE;  // 1024 B: VaeOp[96] table
constexpr uint32_t SYNC_BYTES  = OPTAB_OFF + MAX_OPS * sizeof(VaeOp);  // 13,312 B (align 14,336)

// Dynamic ConvLayout inside CB_ARENA (all layers fit cleanly with ring_s = 4 <= 1,114,112 B!)
struct ConvLayout {
    uint32_t w_off;
    uint32_t in0_off;
    uint32_t in0_tiles;
    uint32_t acc_off;
    uint32_t acc_slot_tiles;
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
    L.in0_off = w_tiles_l1 * lva::T8;  // every multiple of T8=1088 is 64B aligned!
    const uint32_t nf = (mode == CF_3X3X3 || mode == CF_TIME_S2) ? 3u : 1u;
    L.in0_tiles = ring_s * nf * w_in_t * c_in_t;
    L.acc_off = L.in0_off + L.in0_tiles * lva::T16;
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
    L.res_off = L.acc_off + acc_tot * lva::T32;
    const uint32_t slots = 2u;
    L.res_slots = slots;
    L.out_slots = slots;
    const uint32_t out_row_tiles = w_out_t * c_blk;
    L.out_off = L.res_off + (add_res ? (slots * out_row_tiles * lva::T16) : 0u);
    return L;
}

// ------------------------------------------------------------------ 2D-Multicast Conv Grid Geometry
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
        // n_cg == 2 (folded conv_out: 640 -> 48 padded to 64 = 2 tiles): 5 horizontal segments x=0..1, 2..3, 4..5, 6..7, 8..9!
        if (x >= 10) return g;
        g.active = true;
        const uint32_t hx = x >> 1u;
        g.x0 = hx << 1u; g.seg_len = 2; g.lx = x - g.x0;
        g.cg = g.lx;
        g.y0 = 0; g.v_len = 10; g.ly = y;
        g.grp_id = hx * 10u + y; g.grp_cnt = 50;
    }
    return g;
}

FORCE_INLINE uint32_t resolve_t(uint32_t n_frames, uint32_t is_first, uint32_t t_div) {
    return is_first ? 1u : (n_frames / t_div);
}

// ------------------------------------------------------------------ Fixed Arena layouts for RMS / AVGDOWN / MID_ATTN
constexpr uint32_t RM_GAM  = 0;       // 20 * 2048 = 40,960
constexpr uint32_t RM_IN0  = 40960;   // 40 * 2048 = 81,920 (double-buf)
constexpr uint32_t RM_SQ   = 122880;  // 1  * 4096 =  4,096
constexpr uint32_t RM_RSTD = 126976;  // 1  * 4096 =  4,096
constexpr uint32_t RM_OUT  = 131072;  // 40 * 2048 = 81,920

constexpr uint32_t AD_IN0  = 0;       // 16 * 2048 = 32,768 (double-buf 8+8 for ft=2!)
constexpr uint32_t AD_RES  = 32768;   // 4  * 2048 =  8,192 (double-buf 2+2)
constexpr uint32_t AD_AVG  = 40960;   // 2  * 2048 =  4,096 (sp_a, sp_b)
constexpr uint32_t AD_OUT  = 45056;   // 4  * 2048 =  8,192

// OP_MID_ATTN (8 rows x 20 D-tiles per frame, up to 2*4*8 = 64 parallel cores!):
constexpr uint32_t MA_Q   = 0;                        // 20  * 2048 =  40,960
constexpr uint32_t MA_K   = MA_Q  + 20 * lva::T16;    // 40,960  (+81,920 = 122,880, double-buf 40t)
constexpr uint32_t MA_SC  = MA_K  + 40 * lva::T16;    // 122,880 (+16,384 = 139,264)
constexpr uint32_t MA_M   = MA_SC + 8  * lva::T16;    // 139,264 (+ 2,048 = 141,312)
constexpr uint32_t MA_MF  = MA_M  + 1  * lva::T16;    // 141,312 (+ 4,096 = 145,408)
constexpr uint32_t MA_PF  = MA_MF + 1  * lva::T32;    // 145,408 (+32,768 = 178,176)
constexpr uint32_t MA_V   = MA_PF + 8  * lva::T32;    // 178,176 (+327,680 = 505,856)
constexpr uint32_t MA_OUT = MA_V  + 160 * lva::T16;   // 505,856 (+40,960 = 546,816 <= 1,114,112!)

// TRISC OPD word indices
constexpr uint32_t OD_KIND  = 0;
constexpr uint32_t OD_FLAGS = 1;
constexpr uint32_t OD_CIN_T = 2;
constexpr uint32_t OD_CBLK  = 3;
constexpr uint32_t OD_WINT  = 4;
constexpr uint32_t OD_WOUTT = 5;
constexpr uint32_t OD_HIN   = 6;
constexpr uint32_t OD_HOUT  = 7;
constexpr uint32_t OD_ROW0  = 8;
constexpr uint32_t OD_NWORK = 9;
constexpr uint32_t OD_AUX0  = 10;
constexpr uint32_t OD_AUX1  = 11;
constexpr uint32_t OD_AUX2  = 12;
constexpr uint32_t OD_ABASE = 13;
constexpr uint32_t OD_N     = 14;

// Sync words (at CB_SYNC base, 0..31)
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
constexpr uint32_t S_WM0      = 10;  // 10..17: 8 vertical weight chunk completion flags
constexpr uint32_t S_IN0      = 18;  // 18..27: 10 horizontal input slice completion flags

// Compile-time args
constexpr uint32_t CT_NOPS = 0;
constexpr uint32_t CT_ACC  = 1;

// Per-core runtime args
constexpr uint32_t R_X     = 0;
constexpr uint32_t R_Y     = 1;
constexpr uint32_t R_LIN   = 2;
constexpr uint32_t R_HUBX  = 3;
constexpr uint32_t R_HUBY  = 4;
constexpr uint32_t R_GX0   = 5;
constexpr uint32_t R_GY0   = 6;
constexpr uint32_t R_GX1   = 7;
constexpr uint32_t R_GY1   = 8;
constexpr uint32_t R_NOCX0 = 9;   // 9..20 (12 entries)
constexpr uint32_t R_NOCY0 = 21;  // 21..30 (10 entries)
constexpr uint32_t R_N     = 31;

// Common runtime args
constexpr uint32_t C_BUF0   = 0;   // 0..8: PIX, B0, B1, B2, B3, QKV, MOUT, OUT, CACHE
constexpr uint32_t C_WARENA = 9;   // 8-bank striped bfp8 weight arena
constexpr uint32_t C_VEC    = 10;  // bias + gamma row-bcast tiles (bf16 TILE_LAYOUT)
constexpr uint32_t C_CONST  = 11;  // 19 constant tiles (bf16 TILE_LAYOUT)
constexpr uint32_t C_OPTAB  = 12;  // VaeOp[NOPS] table (ROW_MAJOR uint32, 128B/page)
constexpr uint32_t C_CTRL   = 13;  // uint32 ROW_MAJOR [64] dynamic [n_frames, is_first]
constexpr uint32_t N_COMMON = 14;

}  // namespace lvav
