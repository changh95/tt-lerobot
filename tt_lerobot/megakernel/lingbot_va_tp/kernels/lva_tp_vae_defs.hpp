// SPDX-License-Identifier: Apache-2.0
//
// LVA_TP_VAE_ENC persistent megakernel — Cam-Parallel Streaming 3D Causal Wan2.2 VAE Encoder:
//   - Compiles with LVA_VAE_B_CAMS=1 so Chip 0 encodes Cam 0 || Chip 1 encodes Cam 1 in parallel
//     (2x faster: 35.4 ms -> ~18 ms, 2x smaller scratch & causal cache per chip, BIT-IDENTICAL output!).
#pragma once
#include <cstdint>
#include "../../lingbot_va/kernels/lva_common.hpp"

#ifndef LVA_NCOL
#define LVA_NCOL 11
#endif
#ifndef LVA_VAE_B_CAMS
#define LVA_VAE_B_CAMS 1
#endif

namespace lvav {

constexpr uint32_t NCOL = LVA_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "LVA_TP_VAE_ENC runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;
constexpr uint32_t B_CAMS = LVA_VAE_B_CAMS;  // 1 camera/chip (Cam 0 on Chip 0 || Cam 1 on Chip 1!)

// ------------------------------------------------------------------ Op kinds
constexpr uint32_t OP_DONE      = 0;
constexpr uint32_t OP_CONV      = 1;
constexpr uint32_t OP_RMS       = 2;
constexpr uint32_t OP_AVGDOWN   = 3;
constexpr uint32_t OP_MID_ATTN  = 4;
constexpr uint32_t OP_CACHE_UPD = 5;

// Conv flags (bits 0..3)
constexpr uint32_t CF_3X3X3     = 0;
constexpr uint32_t CF_3X3_S2    = 1;
constexpr uint32_t CF_TIME_S2   = 2;
constexpr uint32_t CF_1X1       = 3;
constexpr uint32_t CF_MODE_MASK = 3;
constexpr uint32_t CF_ADD_RES   = 4;
constexpr uint32_t CF_IS_FIRST  = 8;

// Buffer IDs (indices into common runtime args C_BUF0 .. C_BUF8)
constexpr uint32_t BUF_PIX   = 0;
constexpr uint32_t BUF_B0    = 1;
constexpr uint32_t BUF_B1    = 2;
constexpr uint32_t BUF_B2    = 3;
constexpr uint32_t BUF_B3    = 4;
constexpr uint32_t BUF_QKV   = 5;
constexpr uint32_t BUF_MOUT  = 6;
constexpr uint32_t BUF_OUT   = 7;
constexpr uint32_t BUF_CACHE = 8;

// Extended VAE constant tiles in CB_CONST (19 bf16 tiles = 38 KB):
constexpr uint32_t VC_ONES   = 0;
constexpr uint32_t VC_IDENT  = 1;
constexpr uint32_t VC_ZERO   = 2;
constexpr uint32_t VC_E0     = 3;
constexpr uint32_t VC_S_DN   = 4;
constexpr uint32_t VC_S_UP   = 5;
constexpr uint32_t VC_E_0_31 = 6;
constexpr uint32_t VC_E_31_0 = 7;
constexpr uint32_t VC_D_EV0  = 8;
constexpr uint32_t VC_D_EV1  = 9;
constexpr uint32_t VC_D_OD0  = 10;
constexpr uint32_t VC_D_OD1  = 11;
constexpr uint32_t VC_D2_A   = 12;
constexpr uint32_t VC_D2_B   = 13;
constexpr uint32_t VC_AVG0   = 14;
constexpr uint32_t VC_AVG1   = 15;
constexpr uint32_t VC_M16    = 16;
constexpr uint32_t VC_M8     = 17;
constexpr uint32_t VC_MSK8   = 18;
constexpr uint32_t VC_N      = 19;

struct VaeOp {
    uint32_t kind;
    uint32_t flags;
    uint32_t src_buf;
    uint32_t dst_buf;
    uint32_t res_buf;
    uint32_t t_div_in;
    uint32_t h_in;
    uint32_t w_in_t;
    uint32_t c_in_t;
    uint32_t t_div_out;
    uint32_t h_out;
    uint32_t w_out_t;
    uint32_t c_out_t;
    uint32_t c_blk;
    uint32_t w_off;
    uint32_t vec_off;
    uint32_t aux0;
    uint32_t aux1;
    uint32_t aux2;
    uint32_t aux3;
    uint32_t cache_off;
    uint32_t pad[11];
};
static_assert(sizeof(VaeOp) == 128, "VaeOp must be 128 bytes");
constexpr uint32_t MAX_OPS = 96;

// ------------------------------------------------------------------ Circular Buffers (0..22)
constexpr uint32_t CB_IN0    = 0;
constexpr uint32_t CB_W      = 1;
constexpr uint32_t CB_RES    = 2;
constexpr uint32_t CB_OUT    = 3;
constexpr uint32_t CB_GAM    = 4;
constexpr uint32_t CB_SQ     = 5;
constexpr uint32_t CB_RSTD   = 6;
constexpr uint32_t CB_ACC0   = 7;
constexpr uint32_t CB_ACC1   = 8;
constexpr uint32_t CB_ACC2   = 9;
constexpr uint32_t CB_Q      = 10;
constexpr uint32_t CB_K      = 11;
constexpr uint32_t CB_V      = 12;
constexpr uint32_t CB_SC     = 13;
constexpr uint32_t CB_M      = 14;
constexpr uint32_t CB_MF     = 15;
constexpr uint32_t CB_PF     = 16;
constexpr uint32_t CB_ARENA  = 17;
constexpr uint32_t CB_CONST  = 18;
constexpr uint32_t CB_BIAS   = 19;
constexpr uint32_t CB_OPD    = 20;
constexpr uint32_t CB_ROWRDY = 21;
constexpr uint32_t CB_SYNC   = 22;
constexpr uint32_t N_CBS     = 23;

constexpr uint32_t ARENA_BYTES = 16 * 69632;  // 1,114,112 B
constexpr uint32_t OPD_BYTES   = 256;
constexpr uint32_t STRIDE      = 16;
constexpr uint32_t CTRL_OFF    = 48 * STRIDE;
constexpr uint32_t OPTAB_OFF   = 64 * STRIDE;
constexpr uint32_t SYNC_BYTES  = OPTAB_OFF + MAX_OPS * sizeof(VaeOp);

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
    L.in0_off = w_tiles_l1 * lva::T8;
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

struct ConvGrid {
    bool active;
    uint32_t cg;
    uint32_t x0, seg_len, lx;
    uint32_t y0, v_len, ly;
    uint32_t grp_id, grp_cnt;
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

constexpr uint32_t RM_GAM  = 0;
constexpr uint32_t RM_IN0  = 40960;
constexpr uint32_t RM_SQ   = 122880;
constexpr uint32_t RM_RSTD = 126976;
constexpr uint32_t RM_OUT  = 131072;

constexpr uint32_t AD_IN0  = 0;
constexpr uint32_t AD_RES  = 32768;
constexpr uint32_t AD_AVG  = 40960;
constexpr uint32_t AD_OUT  = 45056;

constexpr uint32_t MA_Q   = 0;
constexpr uint32_t MA_K   = MA_Q  + 20 * lva::T16;
constexpr uint32_t MA_SC  = MA_K  + 40 * lva::T16;
constexpr uint32_t MA_M   = MA_SC + 8  * lva::T16;
constexpr uint32_t MA_MF  = MA_M  + 1  * lva::T16;
constexpr uint32_t MA_PF  = MA_MF + 1  * lva::T32;
constexpr uint32_t MA_V   = MA_PF + 8  * lva::T32;
constexpr uint32_t MA_OUT = MA_V  + 160 * lva::T16;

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
constexpr uint32_t S_WM0      = 10;
constexpr uint32_t S_IN0      = 18;

constexpr uint32_t CT_NOPS = 0;
constexpr uint32_t CT_ACC  = 1;

constexpr uint32_t R_X     = 0;
constexpr uint32_t R_Y     = 1;
constexpr uint32_t R_LIN   = 2;
constexpr uint32_t R_HUBX  = 3;
constexpr uint32_t R_HUBY  = 4;
constexpr uint32_t R_GX0   = 5;
constexpr uint32_t R_GY0   = 6;
constexpr uint32_t R_GX1   = 7;
constexpr uint32_t R_GY1   = 8;
constexpr uint32_t R_NOCX0 = 9;
constexpr uint32_t R_NOCY0 = 21;
constexpr uint32_t R_N     = 31;

constexpr uint32_t C_BUF0   = 0;
constexpr uint32_t C_WARENA = 9;
constexpr uint32_t C_VEC    = 10;
constexpr uint32_t C_CONST  = 11;
constexpr uint32_t C_OPTAB  = 12;
constexpr uint32_t C_CTRL   = 13;
constexpr uint32_t N_COMMON = 14;

}  // namespace lvav
