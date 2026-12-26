// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (LW_VAE_ENC_TP) definitions — 1-Row H-Halo Spatial-Height-Parallel 3D Causal T=13 Wan2.2 VAE Encoder:
//   - TP=2 (LW_VAE_TP=1): DownBlocks 0..2 split along H (112->56, 56->28, 28->14) with 1-row Fabric halo exchange
//     + one 1.15 MB AllGather at 4x14x28 before DB3 + MidBlock + Patch4 -> bit-exact PCC=1.0000 & ~1.8x faster!
//   - Replicated fallback (LW_VAE_TP=0): exact replicated across all chips (e.g. TP=4 until 4-way halo).
#pragma once
#include <cstdint>
#include "../../longwam/lw_common.hpp"

#ifndef LW_NCOL
#define LW_NCOL 11
#endif
#ifndef LW_TP_SIZE
#define LW_TP_SIZE 2
#endif
#ifndef LW_VAE_TP
#define LW_VAE_TP 0
#endif

namespace lv {

constexpr uint32_t NCOL       = LW_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "LW_VAE_ENC_TP runs on 11x10 or 12x10");
constexpr uint32_t TP_SIZE    = LW_TP_SIZE;
constexpr uint32_t GRID_Y     = 10;
constexpr uint32_t NCORES     = NCOL * GRID_Y;
constexpr uint32_t HUB_X      = NCOL - 1;
constexpr uint32_t HUB_Y      = 9;
constexpr uint32_t SENDER_X0  = NCOL - 3;  // (8, 9) = k=0 (link 0), (9, 9) = k=1 (link 1)
constexpr uint32_t N_SENDERS  = 2;

FORCE_INLINE uint32_t sender_k_of(uint32_t x, uint32_t y) {
    if (y != HUB_Y || x < SENDER_X0 || x >= SENDER_X0 + N_SENDERS) return 0xFFu;
    return x - SENDER_X0;
}

constexpr uint32_t OP_DONE        = 0;
constexpr uint32_t OP_CONV        = 1;
constexpr uint32_t OP_RMS         = 2;
constexpr uint32_t OP_AVGDOWN     = 3;
constexpr uint32_t OP_MID_ATTN    = 4;
constexpr uint32_t OP_PATCH4      = 5;
constexpr uint32_t OP_HALO_EXCH   = 6;
constexpr uint32_t OP_ALLGATHER_H = 7;

constexpr uint32_t CF_3X3X3     = 0;
constexpr uint32_t CF_3X3_S2    = 1;
constexpr uint32_t CF_TIME_S2   = 2;
constexpr uint32_t CF_1X1       = 3;
constexpr uint32_t CF_MODE_MASK = 3;
constexpr uint32_t CF_ADD_RES   = 4;
constexpr uint32_t CF_H_SHARDED = 8;  // H-sharded across TP=2 chips (uses BUF_HALO / BUF_PIX boundary row!)

constexpr uint32_t BUF_PIX  = 0;
constexpr uint32_t BUF_B0   = 1;
constexpr uint32_t BUF_B1   = 2;
constexpr uint32_t BUF_B2   = 3;
constexpr uint32_t BUF_B3   = 4;
constexpr uint32_t BUF_QKV  = 5;
constexpr uint32_t BUF_MOUT = 6;
constexpr uint32_t BUF_VTOK = 7;
constexpr uint32_t BUF_HALO = 8;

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
constexpr uint32_t VC_M24    = 17;
constexpr uint32_t VC_M28    = 18;
constexpr uint32_t VC_MSK28  = 19;
constexpr uint32_t VC_N      = 20;

struct VaeOp {
    uint32_t kind, flags, src_buf, dst_buf, res_buf;
    uint32_t t_in, h_in, w_in_t, c_in_t;
    uint32_t t_out, h_out, w_out_t, c_out_t;
    uint32_t c_blk, w_off, vec_off;
    uint32_t aux0, aux1, aux2, aux3;
    uint32_t pad[12];
};
static_assert(sizeof(VaeOp) == 128, "VaeOp must be 128 bytes");
constexpr uint32_t MAX_OPS = 96;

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

constexpr uint32_t ARENA_BYTES = 16 * 69632;  // 1,114,112 B
constexpr uint32_t OPD_BYTES   = 256;
constexpr uint32_t STRIDE      = 16;
constexpr uint32_t OPTAB_OFF   = 64 * STRIDE;
constexpr uint32_t SYNC_BYTES  = OPTAB_OFF + MAX_OPS * sizeof(VaeOp);

// Fabric staging inside CB_ARENA during OP_HALO_EXCH / OP_ALLGATHER_H (strictly above RM_OUT/AD_OUT + cross-chip RDY!):
constexpr uint32_t XCHG_STAGE_OFF = 0u;       // 32,768 B send ring + 512 B rot hdrs -> 33,280
constexpr uint32_t XCHG_RX_OFF    = 524288u;  // up to 280 * 2048 = 573,440 B -> 1,097,728 <= 1,114,112!

struct ConvLayout {
    uint32_t w_off, in0_off, in0_tiles, acc_off, acc_slot_tiles, res_off, res_slots, out_off, out_slots;
};

FORCE_INLINE ConvLayout make_conv_layout(
    uint32_t mode, bool add_res, uint32_t w_in_t, uint32_t c_in_t, uint32_t w_out_t, uint32_t c_blk,
    uint32_t w_tiles_l1, uint32_t ring_s) {
    ConvLayout L{};
    L.w_off = 0;
    L.in0_off = w_tiles_l1 * lw::T8;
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
    }
    L.res_off = L.acc_off + acc_tot * lw::T32;
    const uint32_t slots = (mode == CF_3X3X3 && ring_s == 2u) ? 1u : 2u;
    L.res_slots = slots;
    L.out_slots = slots;
    const uint32_t out_row_tiles = w_out_t * c_blk;
    L.out_off = L.res_off + (add_res ? (slots * out_row_tiles * lw::T16) : 0u);
    return L;
}

struct ConvGrid {
    bool active;
    uint32_t cg, x0, seg_len, lx, y0, v_len, ly, grp_id, grp_cnt;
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
constexpr uint32_t MA_K   = MA_Q  + 20 * lw::T16;
constexpr uint32_t MA_SC  = MA_K  + 40 * lw::T16;
constexpr uint32_t MA_M   = MA_SC + 14 * lw::T16;
constexpr uint32_t MA_MF  = MA_M  + 1  * lw::T16;
constexpr uint32_t MA_PF  = MA_MF + 1  * lw::T32;
constexpr uint32_t MA_V   = MA_PF + 14 * lw::T32;
constexpr uint32_t MA_OUT = MA_V  + 280 * lw::T16;

constexpr uint32_t PT_W   = 0;
constexpr uint32_t PT_IN0 = 53248;
constexpr uint32_t PT_OUT = 102400;
constexpr uint32_t PT_SCR = 118784;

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
constexpr uint32_t S_AR_PROD  = 30;
constexpr uint32_t S_AR_CONS  = 31;

constexpr uint32_t CT_NOPS     = 0;
constexpr uint32_t CT_MY_COORD = 1;
constexpr uint32_t CT_ACC      = 2;

constexpr uint32_t R_X        = 0;
constexpr uint32_t R_Y        = 1;
constexpr uint32_t R_LIN      = 2;
constexpr uint32_t R_HUBX     = 3;
constexpr uint32_t R_HUBY     = 4;
constexpr uint32_t R_GX0      = 5;
constexpr uint32_t R_GY0      = 6;
constexpr uint32_t R_GX1      = 7;
constexpr uint32_t R_GY1      = 8;
constexpr uint32_t R_NOCX0    = 9;
constexpr uint32_t R_NOCY0    = 21;
constexpr uint32_t R_CNT_BASE = 31;
constexpr uint32_t R_PEER_X   = 32;
constexpr uint32_t R_PEER_Y   = 33;
constexpr uint32_t R_FAB0     = 34;

constexpr uint32_t C_BUF0   = 0;
constexpr uint32_t C_WARENA = 9;
constexpr uint32_t C_VEC    = 10;
constexpr uint32_t C_CONST  = 11;
constexpr uint32_t C_OPTAB  = 12;

}  // namespace lv
