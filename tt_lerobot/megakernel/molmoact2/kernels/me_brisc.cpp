// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (MOLMO_EXPERT) BRISC (NoC 1):
//   - Boot + Fused Phase 1 PreCtx directly into Distributed L1 bfp8 CB_KV_L1 (ZERO KC/VC DRAM R/W!)
//   - ONE single post-PreCtx barrier, then ZERO global barriers across ALL N Euler steps x 36 layers!
//   - 4-Band Disjoint Linked Multi-Hub (HUB0..3 on Row 9, Bands 0..3 disjoint -> 100% linked=true mcast!)
//   - 1-Hop 128B Transposed Stat Gather + Compact 1-Row L1 VEC/MOD + 24-Core 3-Way Split-K Cross-Attn!
#include "api/dataflow/dataflow_api.h"
#include "me_defs.hpp"

using namespace molmo;
using namespace me;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t MAX_PT = get_compile_time_arg_val(CT_MAX_PT);
constexpr uint32_t KV_L_TILES = 6 * PT;
constexpr uint32_t KV_L_BYTES = KV_L_TILES * T8;

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();
FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
MO_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, dram(arg, z), l1);
}
MO_NOINL void rd_bank(uint32_t arena_arg, uint32_t reg_off, uint32_t bank, uint32_t bytes, uint32_t l1) {
    noc_async_read(get_noc_addr_from_bank_id<true>(bank, cra(arena_arg) + reg_off), l1, bytes);
}

FORCE_INLINE uint32_t s_addr(uint32_t w) { return cbase(CB_SYNC) + w * STRIDE; }
FORCE_INLINE volatile tt_l1_ptr uint32_t* s_ptr(uint32_t w) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_addr(w));
}
FORCE_INLINE uint32_t s_read(uint32_t w) {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    return *s_ptr(w);
}
FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    while (s_read(w) < v) {
    }
}

struct Rect {
    uint32_t x0, y0, x1, y1, n;
};

FORCE_INLINE Rect make_rect(
    const uint32_t* nocx, const uint32_t* nocy, uint32_t cx0, uint32_t cy0, uint32_t cx1, uint32_t cy1, bool self_in) {
    const uint32_t xa = nocx[cx0], xb = nocx[cx1];
    const uint32_t ya = nocy[cy0], yb = nocy[cy1];
    const uint32_t area = (cx1 - cx0 + 1) * (cy1 - cy0 + 1);
    return {
        (xa < xb) ? xa : xb,
        (ya < yb) ? ya : yb,
        (xa < xb) ? xb : xa,
        (ya < yb) ? yb : ya,
        area - (self_in ? 1u : 0u),
    };
}

// Linked multicast (100% safe because all concurrent band rectangles are DISJOINT and all Hubs are in Row 9!)
FORCE_INLINE void mcast_round(
    const Rect& r, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src_w, uint32_t flg_w, uint32_t val) {
    if (bytes) {
        noc_async_write_multicast(src, mcast_addr(r.x0, r.y0, r.x1, r.y1, dst), bytes, r.n, true);
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(r.x0, r.y0, r.x1, r.y1, s_addr(flg_w)), r.n);
    noc_async_writes_flushed();
}

FORCE_INLINE uint32_t flg_addr(uint32_t off, uint32_t idx = 0) { return cbase(CB_SYNC) + off + (idx << 4); }
FORCE_INLINE void wait_flgs(uint32_t off, uint32_t i0, uint32_t i1, uint32_t v) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC) + off);
    for (uint32_t i = i0; i < i1; ++i) {
        while (true) {
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
            if (p[i << 2] >= v) break;
        }
    }
}

// Ordered unicast write + 4B flag write on SAME NoC VC (ZERO noc_async_write_barrier, ZERO atomics!)
FORCE_INLINE void unicast_flag(
    uint32_t nx, uint32_t ny, uint32_t src_l1, uint32_t dst_l1, uint32_t bytes, uint32_t f_addr, uint32_t v) {
    *s_ptr(S_SRC_U) = v;
    noc_async_write(src_l1, get_noc_addr(nx, ny, dst_l1), bytes);
    noc_async_write(s_addr(S_SRC_U), get_noc_addr(nx, ny, f_addr), 4);
    noc_async_writes_flushed();
}

// Send ONLY Face 0 row 0 (64 B = tokens 0..9!) of fp32 tile -> row `row_idx` of HUB0's B_H_STAT + ordered 4B flag!
FORCE_INLINE void write_fp32_stat64_flag(
    uint32_t src_tile, uint32_t hx, uint32_t hy, uint32_t dst_tile, uint32_t row_idx, uint32_t v) {
    const uint32_t f_lo = (row_idx >= 16) ? 2 : 0;
    const uint32_t off0 = f_lo * 1024 + (row_idx & 15) * 64;
    *s_ptr(S_SRC_U) = v;
    noc_async_write(src_tile, get_noc_addr(hx, hy, dst_tile + off0), 64);
    noc_async_write(s_addr(S_SRC_U), get_noc_addr(hx, hy, flg_addr(STAT_FLG_OFF, row_idx)), 4);
    noc_async_writes_flushed();
}

FORCE_INLINE void cb_repoint(uint32_t cb, uint32_t addr, uint32_t pages, uint32_t page_bytes) {
    while (cb_free(cb) < get_local_cb_interface(cb).fifo_num_pages) {
    }
    cb_point(cb, addr, pages, page_bytes);
}

FORCE_INLINE void copy_vec64_to_row0(uint32_t src_64, uint32_t dst_tile) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_64);
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_tile);
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst_tile + 512);
    for (uint32_t i = 0; i < 8; ++i) {
        d0[i] = s[i];
        d1[i] = s[8 + i];
    }
    asm volatile("fence" ::: "memory");
}

MO_OS void wait_pop_o32(uint32_t addr) {
    cb_point(CB_O32, addr, 1, T32);
    cb_wait_front(CB_O32, 1);
    cb_pop_front(CB_O32, 1);
}

struct BState {
    uint32_t mr = 0;
    uint32_t xn_rdy = 0;
    uint32_t act_rdy = 0;
    uint32_t h_rdy = 0;
    uint32_t xt_rdy = 0;
};

// Ship 3 bfp8 attention output tiles O_h[0..2] (head h in 0..7) to HUB0, HUB1, hub_s2 via ZERO-barrier unicast_flag!
MO_HOT void ship_attn_out(
    uint32_t h,
    uint32_t src_base,
    uint32_t hub_s2_wid,
    uint32_t ACT_BASE,
    uint32_t tag,
    const uint8_t* wx,
    const uint8_t* wy) {
    const uint32_t h0x = wx[WID_HUB0], h0y = wy[WID_HUB0];
    const uint32_t h1x = wx[WID_HUB1], h1y = wy[WID_HUB1];
    const uint32_t h2x = wx[hub_s2_wid], h2y = wy[hub_s2_wid];
    const uint32_t fa = flg_addr(CTX_FLG_OFF, h);
    switch (h) {
        case 0: unicast_flag(h0x, h0y, src_base, ACT_BASE + 0 * T8, 3 * T8, fa, tag); break;
        case 1: unicast_flag(h0x, h0y, src_base, ACT_BASE + 3 * T8, 3 * T8, fa, tag); break;
        case 2:
            *s_ptr(S_SRC_U) = tag;
            noc_async_write(src_base + 0 * T8, get_noc_addr(h0x, h0y, ACT_BASE + 6 * T8), 2 * T8);
            noc_async_write(s_addr(S_SRC_U), get_noc_addr(h0x, h0y, fa), 4);
            noc_async_write(src_base + 2 * T8, get_noc_addr(h1x, h1y, ACT_BASE + 0 * T8), 1 * T8);
            noc_async_write(s_addr(S_SRC_U), get_noc_addr(h1x, h1y, fa), 4);
            noc_async_writes_flushed();
            break;
        case 3: unicast_flag(h1x, h1y, src_base, ACT_BASE + 1 * T8, 3 * T8, fa, tag); break;
        case 4: unicast_flag(h1x, h1y, src_base, ACT_BASE + 4 * T8, 3 * T8, fa, tag); break;
        case 5:
            *s_ptr(S_SRC_U) = tag;
            noc_async_write(src_base + 0 * T8, get_noc_addr(h1x, h1y, ACT_BASE + 7 * T8), 1 * T8);
            noc_async_write(s_addr(S_SRC_U), get_noc_addr(h1x, h1y, fa), 4);
            noc_async_write(src_base + 1 * T8, get_noc_addr(h2x, h2y, ACT_BASE + 0 * T8), 2 * T8);
            noc_async_write(s_addr(S_SRC_U), get_noc_addr(h2x, h2y, fa), 4);
            noc_async_writes_flushed();
            break;
        case 6: unicast_flag(h2x, h2y, src_base, ACT_BASE + 2 * T8, 3 * T8, fa, tag); break;
        case 7: unicast_flag(h2x, h2y, src_base, ACT_BASE + 5 * T8, 3 * T8, fa, tag); break;
        default: break;
    }
}

// Phase 1: 2-Row Batched Fused PreCtx (K_ALL/V_ALL -> W_ctx_k/v -> context_norm + k_norm -> L1 bfp8 CB_KV_L1)!
// Processes 2 rows/iter (PT in {16, 18, 20} always even -> 2x fewer W_ctx unpacks & 2x fewer 1D line syncs!)
MO_OS void run_prectx_brisc(
    uint32_t wid, uint32_t x, uint32_t y, uint32_t B, const uint32_t* nocx, const uint32_t* nocy) {
    if (wid >= 96) {
        return;
    }
    const bool horiz = (wid < 72);
    const uint32_t grp = horiz ? y : (9u + (x - 8u));
    const uint32_t h = horiz ? x : y;
    const Rect line = horiz ? make_rect(nocx, nocy, 0, y, 7, y, true) : make_rect(nocx, nocy, x, 0, x, 7, true);
    const uint32_t l0 = grp * 3;
    constexpr uint32_t N_PAIRS = (3 * PT) / 2;
    uint32_t pin_cnt = 0;
    uint32_t psq_cnt = 0;

    for (uint32_t pass = 0; pass < 2; ++pass) {
        cb_repoint(CB_W16, B + B_P_W, 96, T16);
        cb_reserve_back(CB_W16, 96);
        rd_bank(C_WCTX, pass ? OFF_CTX_V : OFF_CTX_K, h, 96 * T16, B + B_P_W);
        noc_async_read_barrier();
        cb_push_back(CB_W16, 96);

        const auto src_acc = dram(pass ? C_V_ALL : C_K_ALL, T8);
        auto issue_pair = [&](uint32_t pi) {
            const uint32_t row_abs = pi * 2;
            const uint32_t l = l0 + (row_abs / PT);
            const uint32_t r0 = row_abs % PT;
            const uint32_t slot = pi & 1u;
            const uint32_t in_base = B + B_P_IN0 + slot * (2 * V_NKV) * T8;
            noc_async_read_set_trid(1 + slot);
            for (uint32_t rr = 0; rr < 2; ++rr) {
                const uint32_t row_off = (l * MAX_PT + r0 + rr) * V_NKV;
                const uint32_t dst = in_base + (rr * V_NKV + h * 4) * T8;
                for (uint32_t k = 0; k < 4; ++k) {
                    noc_async_read_page(row_off + h * 4 + k, src_acc, dst + k * T8);
                }
            }
        };

        issue_pair(0);
        for (uint32_t pi = 0; pi < N_PAIRS; ++pi) {
            const uint32_t slot = pi & 1u;
            const uint32_t in_base = B + B_P_IN0 + slot * (2 * V_NKV) * T8;

            while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + slot)) {
            }
            invalidate_l1_cache();

            for (uint32_t rr = 0; rr < 2; ++rr) {
                const uint32_t my_in = in_base + (rr * V_NKV + h * 4) * T8;
                noc_async_write_multicast(
                    my_in, mcast_addr(line.x0, line.y0, line.x1, line.y1, my_in), 4 * T8, 7, false);
            }
            noc_async_write_barrier();
            for (uint32_t ph = 0; ph < 8; ++ph) {
                if (ph != h) {
                    const uint32_t px = horiz ? nocx[ph] : nocx[x];
                    const uint32_t py = horiz ? nocy[y] : nocy[ph];
                    noc_semaphore_inc(get_noc_addr(px, py, s_addr(S_P_IN)), 1);
                }
            }
            pin_cnt += 7;
            wait_ge(S_P_IN, pin_cnt);

            cb_repoint(CB_KV, in_base, 2 * V_NKV, T8);
            cb_reserve_back(CB_KV, 2 * V_NKV);
            cb_push_back(CB_KV, 2 * V_NKV);

            if (pi + 1 < N_PAIRS) {
                issue_pair(pi + 1);
            }

            const uint32_t sq_base = B + B_P_SQ + slot * 16 * T32;
            const uint32_t my_sq = sq_base + h * 2 * T32;
            cb_point(CB_O32, my_sq, 2, T32);
            cb_wait_front(CB_O32, 2);
            noc_async_write_multicast(
                my_sq, mcast_addr(line.x0, line.y0, line.x1, line.y1, my_sq), 2 * T32, 7, false);
            noc_async_write_barrier();
            cb_pop_front(CB_O32, 2);

            for (uint32_t ph = 0; ph < 8; ++ph) {
                if (ph != h) {
                    const uint32_t px = horiz ? nocx[ph] : nocx[x];
                    const uint32_t py = horiz ? nocy[y] : nocy[ph];
                    noc_semaphore_inc(get_noc_addr(px, py, s_addr(S_P_SQ)), 1);
                }
            }
            psq_cnt += 7;
            wait_ge(S_P_SQ, psq_cnt);

            cb_repoint(CB_STAT, sq_base, 16, T32);
            cb_reserve_back(CB_STAT, 16);
            cb_push_back(CB_STAT, 16);
        }
        noc_async_read_set_trid(0);
        wait_pop_o32(B + B_P_PF);
    }
}

// 1-Hop 64B Transposed Stat ADANORM + 2KB Face-0/1 rstd mcast + ZERO-barrier unicast_flag XN gather!
MO_HOT void do_adanorm_brisc(
    BState& st,
    uint32_t wid,
    uint32_t B,
    uint32_t XN_BASE,
    uint32_t s1_ptr,
    uint32_t sh_ptr,
    uint32_t tag,
    bool do_mcast,
    const Rect& r_b0,
    const Rect& r_all96,
    const uint8_t* wx,
    const uint8_t* wy) {
    const uint32_t h0x = wx[WID_HUB0], h0y = wy[WID_HUB0];
    if (wid < E_D) {
        // Overlap S16 vector staging BEFORE waiting for TRISC stat tile!
        cb_repoint(CB_S16, B + B_S16, 2, T16);
        cb_reserve_back(CB_S16, 2);
        copy_vec64_to_row0(s1_ptr, B + B_S16);
        copy_vec64_to_row0(sh_ptr, B + B_S16 + T16);
        cb_push_back(CB_S16, 2);

        cb_point(CB_O32, B + B_O32, 1, T32);
        cb_wait_front(CB_O32, 1);
        write_fp32_stat64_flag(get_read_ptr(CB_O32), h0x, h0y, B + B_H_STAT, wid, tag);
        cb_pop_front(CB_O32, 1);

        cb_repoint(CB_MR, B + B_MR, 1, T32);
        cb_reserve_back(CB_MR, 1);
        ++st.mr;
        wait_ge(S_MR, st.mr);
        cb_push_back(CB_MR, 1);

        // Send bfp8 normalized tile -> HUB0 XN_BASE via zero-barrier unicast_flag!
        cb_point(CB_O8, B + B_O16, 1, T8);
        cb_wait_front(CB_O8, 1);
        unicast_flag(h0x, h0y, get_read_ptr(CB_O8), XN_BASE + wid * T8, T8, flg_addr(GATH_FLG_OFF, wid), tag);
        cb_pop_front(CB_O8, 1);
    } else if (wid == WID_HUB0) {
        cb_repoint(CB_STAT, B + B_H_STAT, 1, T32);
        cb_reserve_back(CB_STAT, 1);
        wait_flgs(STAT_FLG_OFF, 0, E_D, tag);
        cb_push_back(CB_STAT, 1);

        // Only Faces 0 & 1 (2048 B = rows 0..15) of rstd are needed for CHUNK_SIZE=10!
        cb_point(CB_O32, B + B_O32, 1, T32);
        cb_wait_front(CB_O32, 1);
        ++st.mr;
        mcast_round(r_b0, get_read_ptr(CB_O32), B + B_MR, 2048, S_SRC_MR, S_MR, st.mr);
        cb_pop_front(CB_O32, 1);

        wait_flgs(GATH_FLG_OFF, 0, E_D, tag);
        if (do_mcast) {
            ++st.xn_rdy;
            mcast_round(r_all96, XN_BASE, XN_BASE, E_D * T8, S_SRC_BC, S_XN_RDY, st.xn_rdy);
        }
        return;
    }

    if (do_mcast && wid < 96) {
        ++st.xn_rdy;
        wait_ge(S_XN_RDY, st.xn_rdy);
    }
}

// Generic 3-band or 4-band K-split residual projection (2KB Face-0/1 fp32 partials + ZERO-barrier unicast_flag!)
MO_HOT void do_res_proj_brisc(
    uint32_t band,
    uint32_t n,
    bool active,
    uint32_t part_slot,
    uint32_t n_peers,
    uint32_t k_slice,
    uint32_t B,
    uint32_t ACT_BASE,
    uint32_t bias_ptr,
    uint32_t gate_ptr,
    uint32_t tag,
    const uint8_t* wx,
    const uint8_t* wy) {
    if (!active) {
        return;
    }
    cb_repoint(CB_ACT, ACT_BASE, k_slice, T8);
    cb_reserve_back(CB_ACT, k_slice);
    cb_push_back(CB_ACT, k_slice);

    if (band == 0) {
        cb_repoint(CB_S16, B + B_S16, 2, T16);
        cb_reserve_back(CB_S16, 2);
        copy_vec64_to_row0(bias_ptr, B + B_S16);
        copy_vec64_to_row0(gate_ptr, B + B_S16 + T16);
        cb_push_back(CB_S16, 2);

        cb_repoint(CB_PART, B + B_PART, n_peers, T32);
        cb_reserve_back(CB_PART, n_peers);
        wait_flgs(WFLG_PART, 0, n_peers, tag);
        cb_push_back(CB_PART, n_peers);
    } else {
        cb_point(CB_O32, B + B_O32, 1, T32);
        cb_wait_front(CB_O32, 1);
        // CHUNK_SIZE=10 valid rows live only in Faces 0 & 1 (2048 B -> 2x less partial NoC traffic!)
        unicast_flag(
            wx[n], wy[n], get_read_ptr(CB_O32), B + B_PART + part_slot * T32, 2048, flg_addr(WFLG_PART, part_slot), tag);
        cb_pop_front(CB_O32, 1);
    }
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    const uint32_t x = rta(R_X);
    const uint32_t y = rta(R_Y);
    const uint32_t wid = rta(R_WID);
    const uint32_t gx0 = rta(R_GX0), gy0 = rta(R_GY0), gx1 = rta(R_GX1), gy1 = rta(R_GY1);
    uint32_t nocx[NCOL], nocy[GRID_Y];
    for (uint32_t i = 0; i < NCOL; ++i) nocx[i] = rta(R_NOCX0 + i);
    for (uint32_t i = 0; i < GRID_Y; ++i) nocy[i] = rta(R_NOCY0 + i);

    const bool is_hub0 = (wid == WID_HUB0);
    const bool is_hub1 = (wid == WID_HUB1);
    const bool is_hub2 = (wid == WID_HUB2);
    const bool is_hub3 = (wid == WID_HUB3);
    const uint32_t band = wid / E_D;
    const uint32_t n = wid % E_D;
    const uint32_t h = n / E_HD;
    const uint32_t d = n % E_HD;

    const uint32_t B = cbase(CB_BIG);
    const uint32_t KV_BASE = cbase(CB_KV_L1);
    const uint32_t XN_BASE = cbase(CB_XN);
    const uint32_t ACT_BASE = cbase(CB_ACT);
    const uint32_t VEC_L1 = cbase(CB_VECL1);
    const uint32_t SM_L1 = VEC_L1 + VEC_BYTES;

    // 100% DISJOINT 4-Band rectangles (all Hubs are on Row 9 -> NEVER inside Bands 0..3 or (0,0)..(10,8)!)
    const Rect r_b0    = make_rect(nocx, nocy, 0, 0, 7, 2, false);   // 24 cores: Band 0
    const Rect r_b1    = make_rect(nocx, nocy, 0, 3, 7, 5, false);   // 24 cores: Band 1
    const Rect r_b2    = make_rect(nocx, nocy, 0, 6, 7, 8, false);   // 24 cores: Band 2
    const Rect r_b3    = make_rect(nocx, nocy, 8, 0, 10, 7, false);  // 24 cores: Band 3
    const Rect r_all96 = make_rect(nocx, nocy, 0, 0, 10, 8, false);  // 99 cores: all 96 workers + 3 spares!

    // Clear CB_SYNC (including per-sender 4B flag arrays at 832..1280!)
    volatile tt_l1_ptr uint32_t* sb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC));
    for (uint32_t i = 0; i < (SYNC_BYTES >> 2); ++i) sb[i] = 0;
    asm volatile("fence" ::: "memory");

    // Release NCRISC to read ctrl & IMMEDIATELY start 128-tile depth-4 weight prefetching during PreCtx!
    noc_semaphore_inc(get_noc_addr(get_semaphore(1)), 1);

    // Load constants, wid_xy table, ROPE96, masks, compact VEC, and W_act_in/W_act_out ONCE at boot!
    cb_reserve_back(CB_CONST, CST_N_EXP);
    for (uint32_t i = 0; i < CST_N_EXP; ++i) rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    rdp(C_WIDXY, 256, 0, cbase(CB_SYNC) + WIDXY_OFF);
    if (wid <= WID_HUB0) {
        rdp(C_VEC, VEC_BYTES, wid, VEC_L1);
    }
    if ((band == 1 || band == 2) && d == 0) {
        cb_reserve_back(CB_ROPE96, 15);
        for (uint32_t i = 0; i < 15; ++i) rdp(C_ROPE96, T16, i, get_write_ptr(CB_ROPE96) + i * T16);
    }
    if (band == 0 || (band == 1 && d == 0)) {
        cb_reserve_back(CB_MSK, PT + 1);
        const uint32_t am = get_write_ptr(CB_MSK);
        if (band == 0) {
            for (uint32_t t = 0; t < PT; ++t) rdp(C_PMASK, T16, t, am + t * T16);
        }
        if (band == 1 && d == 0) {
            rdp(C_SMASK, T16, 0, am + PT * T16);
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    cb_push_back(CB_CONST, CST_N_EXP);
    if ((band == 1 || band == 2) && d == 0) cb_push_back(CB_ROPE96, 15);
    if (band == 0 || (band == 1 && d == 0)) cb_push_back(CB_MSK, PT + 1);

    // Wait for NCRISC ctrl -> forward to TRISC
    wait_ge(S_BOOT, 1);
    const uint32_t ctrl_src = cbase(CB_SYNC) + CTRL_SYNC_OFF;
    const uint32_t num_steps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_src)[0];
    cb_reserve_back(CB_CTRL, 1);
    {
        const volatile tt_l1_ptr uint32_t* cs = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ctrl_src);
        volatile tt_l1_ptr uint32_t* cd = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_CTRL));
        for (uint32_t i = 0; i < (CTRL_BYTES >> 2); ++i) cd[i] = cs[i];
    }
    cb_push_back(CB_CTRL, 1);

    // ---- Phase 1: Fused PreCtx directly into permanent L1 bfp8 CB_KV_L1! ----
    run_prectx_brisc(wid, x, y, B, nocx, nocy);

    // Prepare Phase 2 static scratch in CB_BIG (now that PreCtx is 100% finished on this core!):
    //   - Zero-init B_S16 (4 tiles) on workers + HUB0 (rows 1..31 stay 0 forever for CST_E0!)
    //   - Zero-init B_H_STAT (rows 24..31 stay 0 forever!) & load W_act_out[24] + ACT_MASK + NOISE on HUB0!
    //   - Load W_act_in[n] on Band 0!
    if (wid <= WID_HUB0) {
        volatile tt_l1_ptr uint32_t* s16z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(B + B_S16);
        for (uint32_t i = 0; i < (4 * T16) >> 2; ++i) s16z[i] = 0;
    }
    if (band == 0) {
        rdp(C_WIN, T16, n, B + B_WIN);
        noc_async_read_barrier();
    } else if (is_hub0) {
        volatile tt_l1_ptr uint32_t* hz = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(B + B_H_STAT);
        for (uint32_t i = 0; i < (T32 >> 2); ++i) hz[i] = 0;
        for (uint32_t i = 0; i < E_D; ++i) rdp(C_WOUT, T16, i, B + B_WIN + i * T16);
        rdp(C_ACT_MASK, T16, 0, B + B_AMASK);
        cb_repoint(CB_MR, B + B_MR, 1, T32);
        cb_reserve_back(CB_MR, 1);
        rdp(C_NOISE, T32, 0, B + B_MR);
        noc_async_read_barrier();
        cb_push_back(CB_MR, 1);
    }
    asm volatile("fence" ::: "memory");

    const uint8_t* wx = reinterpret_cast<const uint8_t*>(cbase(CB_SYNC) + WIDXY_OFF);
    const uint8_t* wy = wx + 128;

    // ---- ONE SINGLE POST-PRECTX BOOT BARRIER (guarantees ALL 96 cores' CB_KV_L1 is ready!) ----
    if (is_hub0) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), NCORES - 1);
        *s_ptr(S_SRC_GO) = 1;
        noc_semaphore_set_multicast(s_addr(S_SRC_GO), mcast_addr(gx0, gy0, gx1, gy1, s_addr(S_GO)), NCORES - 1);
        noc_async_writes_flushed();
    } else {
        noc_semaphore_inc(get_noc_addr(wx[WID_HUB0], wy[WID_HUB0], get_semaphore(0)), 1);
        wait_ge(S_GO, 1);
    }

    if (wid == WID_IDLE) {
        return;
    }

    BState st;
    const uint32_t my_hub_wid = WID_HUB0 + band;

    // ================================================================
    // PHASE 2: ZERO-GLOBAL-BARRIER N-STEP x 36-LAYER DENOISING LOOP!
    // ================================================================
    for (uint32_t s = 0; s < num_steps; ++s) {
        // ---- Step op 0: K_IN (HUB0 -> Band 0 x_t, Band 0 loads compact step_mod + runs action_embed) ----
        if (is_hub0) {
            cb_point(CB_O16, B + B_O16, 1, T16);
            cb_wait_front(CB_O16, 1);
            ++st.xt_rdy;
            mcast_round(r_b0, get_read_ptr(CB_O16), B + B_XT16, T16, S_SRC_BC, S_XT_RDY, st.xt_rdy);
            cb_pop_front(CB_O16, 1);
        } else if (band == 0) {
            // Overlap 20.8 KB step_mod DRAM read with HUB0's x_t multicast!
            rdp(C_MOD_TAB, SM_BYTES, s * E_D + n, SM_L1);
            cb_repoint(CB_W16, B + B_WIN, 1, T16);
            cb_repoint(CB_S16, B + B_S16, 1, T16);
            cb_reserve_back(CB_W16, 1);
            cb_reserve_back(CB_S16, 1);
            copy_vec64_to_row0(VEC_L1 + VS_ACT_IN * 64, B + B_S16);
            cb_push_back(CB_W16, 1);
            cb_push_back(CB_S16, 1);

            cb_repoint(CB_Q_PEER, B + B_XT16, 1, T16);
            cb_reserve_back(CB_Q_PEER, 1);
            ++st.xt_rdy;
            wait_ge(S_XT_RDY, st.xt_rdy);
            cb_push_back(CB_Q_PEER, 1);
            noc_async_read_barrier();
            invalidate_l1_cache();
        }

        // ---- 36 ActionExpertBlock layers ----
        for (uint32_t l = 0; l < E_L; ++l) {
            const uint32_t v_l = VEC_L1 + l * VS_PER_L * 64;
            const uint32_t sm_l = SM_L1 + l * 9 * 64;
            const uint32_t sl = s * E_L + l;
            const uint32_t ada_base = s * (E_L * 4 + 1) + l * 4;
            const uint32_t tag_ada0 = ada_base + 1;
            const uint32_t tag_ada1 = ada_base + 2;
            const uint32_t tag_ada2 = ada_base + 3;
            const uint32_t tag_h    = ada_base + 4;  // shares GATH_FLG_OFF with ada0/1/2 on HUB0 (strictly > tag_ada2!)
            const uint32_t tag_p0   = sl * 4 + 1;  // SELF_O
            const uint32_t tag_p1   = sl * 4 + 2;  // CROSS_Q
            const uint32_t tag_p2   = sl * 4 + 3;  // CROSS_O
            const uint32_t tag_p3   = sl * 4 + 4;  // DOWN
            const uint32_t tag_ctx0 = sl * 2 + 1;  // SELF_ATTN
            const uint32_t tag_ctx1 = sl * 2 + 2;  // CROSS_ATTN
            const uint32_t tag_l    = sl + 1;

            // 1. ADANORM(msa) -> HUB0 linked-mcasts CB_XN to ALL 96 workers
            do_adanorm_brisc(st, wid, B, XN_BASE, sm_l + 0 * 64, sm_l + 1 * 64, tag_ada0, true, r_b0, r_all96, wx, wy);
            // 2. SELF_QKV (Bands 1,2,3 = 72 cores) + SELF_ATTN (Band 1 y=3 = 8 Q-leaders) -> HUB0/1/2 bfp8 CTX mcast!
            if (band >= 1 && band <= 3) {
                cb_repoint(CB_XN, XN_BASE, E_D, T8);
                cb_reserve_back(CB_XN, E_D);
                cb_push_back(CB_XN, E_D);

                cb_repoint(CB_S16, B + B_S16, 1, T16);
                cb_reserve_back(CB_S16, 1);
                copy_vec64_to_row0(v_l + VS_SO_QKV * 64, B + B_S16);
                cb_push_back(CB_S16, 1);

                const uint32_t q_lead_wid = 24 + h * 3;
                const uint32_t k_lead_wid = 48 + h * 3;
                if (band == 3) {
                    cb_point(CB_O16, B + B_O16, 1, T16);
                    cb_wait_front(CB_O16, 1);
                    unicast_flag(
                        wx[q_lead_wid], wy[q_lead_wid], get_read_ptr(CB_O16), B + B_PEER_V + d * T16, T16,
                        flg_addr(WFLG_SAKV, 1 + d), tag_l);
                    cb_pop_front(CB_O16, 1);
                } else if (d > 0) {
                    const uint32_t lead = (band == 1) ? q_lead_wid : k_lead_wid;
                    cb_point(CB_O16, B + B_O16, 1, T16);
                    cb_wait_front(CB_O16, 1);
                    unicast_flag(
                        wx[lead], wy[lead], get_read_ptr(CB_O16), B + B_HEAD + d * T16, T16,
                        flg_addr(WFLG_QK, d - 1), tag_l);
                    cb_pop_front(CB_O16, 1);
                } else {
                    cb_repoint(CB_Q_PEER, B + B_HEAD + T16, 2, T16);
                    cb_reserve_back(CB_Q_PEER, 2);
                    wait_flgs(WFLG_QK, 0, 2, tag_l);
                    cb_push_back(CB_Q_PEER, 2);

                    if (band == 2) {
                        cb_point(CB_O16, B + B_O16, E_HD, T16);
                        cb_wait_front(CB_O16, E_HD);
                        unicast_flag(
                            wx[q_lead_wid], wy[q_lead_wid], get_read_ptr(CB_O16), B + B_PEER_K, E_HD * T16,
                            flg_addr(WFLG_SAKV, 0), tag_l);
                        cb_pop_front(CB_O16, E_HD);
                    } else {
                        cb_repoint(CB_Q_PEER, B + B_PEER_K, 2 * E_HD, T16);
                        cb_reserve_back(CB_Q_PEER, 2 * E_HD);
                        wait_flgs(WFLG_SAKV, 0, 4, tag_l);
                        cb_push_back(CB_Q_PEER, 2 * E_HD);

                        cb_point(CB_O8, B + B_O16, E_HD, T8);
                        cb_wait_front(CB_O8, E_HD);
                        ship_attn_out(h, get_read_ptr(CB_O8), WID_HUB2, ACT_BASE, tag_ctx0, wx, wy);
                        cb_pop_front(CB_O8, E_HD);
                    }
                }
            } else if (is_hub0 || is_hub1 || is_hub2) {
                wait_flgs(CTX_FLG_OFF, is_hub0 ? 0u : (is_hub1 ? 2u : 5u), is_hub0 ? 3u : (is_hub1 ? 6u : 8u), tag_ctx0);
                ++st.act_rdy;
                mcast_round(
                    is_hub0 ? r_b0 : (is_hub1 ? r_b1 : r_b2),
                    ACT_BASE, ACT_BASE, 8 * T8, S_SRC_BC, S_ACT_RDY, st.act_rdy);
            }
            if (band <= 2) {
                ++st.act_rdy;
                wait_ge(S_ACT_RDY, st.act_rdy);
            }

            // 3. SELF_O (Bands 0, 1, 2 = 72 cores, k_slice = 8 bfp8)
            do_res_proj_brisc(
                band, n, (band <= 2), (band == 1) ? 0u : 1u, 2, 8,
                B, ACT_BASE, v_l + VS_SO_QKV * 64, sm_l + 2 * 64, tag_p0, wx, wy);

            // 4. ADANORM(mca) -> HUB0 linked-mcasts bfp8 CB_XN to ALL 96 workers
            do_adanorm_brisc(st, wid, B, XN_BASE, sm_l + 3 * 64, sm_l + 4 * 64, tag_ada1, true, r_b0, r_all96, wx, wy);
            // 5. CROSS_Q (Bands 0, 2, 3 = 72 cores) + 24-Core 3-Way Split-K CROSS_ATTN (Band 0) -> HUB0/1/3 bfp8!
            if (band == 0 || band == 2 || band == 3) {
                const uint32_t ca_t0_ = ca_t0(PT, d);
                const uint32_t ca_n_ = ca_n(PT, d);
                if (band == 0) {
                    const uint32_t kvo = kv_owner_wid(l, h);
                    const uint32_t kvl = KV_BASE + (l % 3) * KV_L_BYTES;
                    const uint32_t ox = wx[kvo], oy = wy[kvo];
                    for (uint32_t dd = 0; dd < E_HD; ++dd) {
                        noc_async_read(
                            get_noc_addr(ox, oy, kvl + (dd * PT + ca_t0_) * T8),
                            B + B_KV + dd * ca_n_ * T8,
                            ca_n_ * T8);
                    }
                    noc_async_read(
                        get_noc_addr(ox, oy, kvl + (E_HD * PT + ca_t0_ * E_HD) * T8),
                        B + B_KV + E_HD * ca_n_ * T8,
                        ca_n_ * E_HD * T8);
                }

                cb_repoint(CB_XN, XN_BASE, E_D, T8);
                cb_reserve_back(CB_XN, E_D);
                cb_push_back(CB_XN, E_D);

                if (band != 0) {
                    const uint32_t pslot = (band == 2) ? 0u : 1u;
                    cb_point(CB_O32, B + B_O32, 1, T32);
                    cb_wait_front(CB_O32, 1);
                    unicast_flag(
                        wx[n], wy[n], get_read_ptr(CB_O32), B + B_PART + pslot * T32, 2048,
                        flg_addr(WFLG_PART, pslot), tag_p1);
                    cb_pop_front(CB_O32, 1);
                } else {
                    cb_repoint(CB_S16, B + B_S16, 1, T16);
                    cb_reserve_back(CB_S16, 1);
                    copy_vec64_to_row0(v_l + VS_CQ * 64, B + B_S16);
                    cb_push_back(CB_S16, 1);

                    cb_repoint(CB_PART, B + B_PART, 2, T32);
                    cb_reserve_back(CB_PART, 2);
                    wait_flgs(WFLG_PART, 0, 2, tag_p1);
                    cb_push_back(CB_PART, 2);

                    const uint32_t q_lead_wid = h * 3;
                    if (d > 0) {
                        cb_point(CB_O16, B + B_O16, 1, T16);
                        cb_wait_front(CB_O16, 1);
                        unicast_flag(
                            wx[q_lead_wid], wy[q_lead_wid], get_read_ptr(CB_O16), B + B_HEAD + d * T16, T16,
                            flg_addr(WFLG_QK, d - 1), tag_l);
                        cb_pop_front(CB_O16, 1);

                        // Push CB_KV early while waiting for Q from d=0!
                        cb_repoint(CB_KV, B + B_KV, 2 * E_HD * ca_n_, T8);
                        cb_reserve_back(CB_KV, 2 * E_HD * ca_n_);
                        noc_async_read_barrier();
                        cb_push_back(CB_KV, 2 * E_HD * ca_n_);

                        cb_repoint(CB_Q_PEER, B + B_Q, E_HD, T16);
                        cb_reserve_back(CB_Q_PEER, E_HD);
                        wait_flgs(WFLG_CAQ, 0, 1, tag_l);
                        cb_push_back(CB_Q_PEER, E_HD);

                        cb_point(CB_O16, B + B_O16, E_HD + 1, T16);
                        cb_point(CB_O32, B + B_O32, 1, T32);
                        cb_wait_front(CB_O16, E_HD + 1);
                        cb_wait_front(CB_O32, 1);
                        const uint32_t l16 = get_read_ptr(CB_O16);
                        const uint32_t lx = wx[q_lead_wid], ly = wy[q_lead_wid];
                        *s_ptr(S_SRC_U) = tag_l;
                        noc_async_write(l16, get_noc_addr(lx, ly, B + B_PEER_CA + (d - 1) * E_HD * T16), E_HD * T16);
                        noc_async_write(
                            l16 + E_HD * T16, get_noc_addr(lx, ly, B + B_PEER_CA + (6 + d - 1) * T16), T16);
                        noc_async_write(
                            get_read_ptr(CB_O32), get_noc_addr(lx, ly, B + B_PART + (d - 1) * T32), T32);
                        noc_async_write(s_addr(S_SRC_U), get_noc_addr(lx, ly, flg_addr(WFLG_CAMRG, d - 1)), 4);
                        noc_async_writes_flushed();
                        cb_pop_front(CB_O16, E_HD + 1);
                        cb_pop_front(CB_O32, 1);
                    } else {
                        cb_repoint(CB_Q_PEER, B + B_HEAD + T16, 2, T16);
                        cb_reserve_back(CB_Q_PEER, 2);
                        wait_flgs(WFLG_QK, 0, 2, tag_l);
                        cb_push_back(CB_Q_PEER, 2);

                        // Push CB_KV BEFORE waiting for Q_norm so TRISC immediately enters CROSS_ATTN!
                        cb_repoint(CB_KV, B + B_KV, 2 * E_HD * ca_n_, T8);
                        cb_reserve_back(CB_KV, 2 * E_HD * ca_n_);
                        noc_async_read_barrier();
                        cb_push_back(CB_KV, 2 * E_HD * ca_n_);

                        cb_point(CB_O16, B + B_O16, E_HD, T16);
                        cb_wait_front(CB_O16, E_HD);
                        const uint32_t qsrc = get_read_ptr(CB_O16);
                        *s_ptr(S_SRC_U) = tag_l;
                        noc_async_write(qsrc, get_noc_addr(wx[q_lead_wid + 1], wy[q_lead_wid + 1], B + B_Q), E_HD * T16);
                        noc_async_write(
                            s_addr(S_SRC_U), get_noc_addr(wx[q_lead_wid + 1], wy[q_lead_wid + 1], flg_addr(WFLG_CAQ, 0)), 4);
                        noc_async_write(qsrc, get_noc_addr(wx[q_lead_wid + 2], wy[q_lead_wid + 2], B + B_Q), E_HD * T16);
                        noc_async_write(
                            s_addr(S_SRC_U), get_noc_addr(wx[q_lead_wid + 2], wy[q_lead_wid + 2], flg_addr(WFLG_CAQ, 0)), 4);
                        noc_async_writes_flushed();
                        cb_pop_front(CB_O16, E_HD);

                        cb_repoint(CB_Q_PEER, B + B_PEER_CA, 8, T16);
                        cb_repoint(CB_PART, B + B_PART, 2, T32);
                        cb_reserve_back(CB_Q_PEER, 8);
                        cb_reserve_back(CB_PART, 2);
                        wait_flgs(WFLG_CAMRG, 0, 2, tag_l);
                        cb_push_back(CB_Q_PEER, 8);
                        cb_push_back(CB_PART, 2);

                        // Ship merged bfp8 O_h[0..2] -> HUB0, HUB1, HUB3 via zero-barrier unicast_flag!
                        cb_point(CB_O8, B + B_O16, E_HD, T8);
                        cb_wait_front(CB_O8, E_HD);
                        ship_attn_out(h, get_read_ptr(CB_O8), WID_HUB3, ACT_BASE, tag_ctx1, wx, wy);
                        cb_pop_front(CB_O8, E_HD);
                    }
                }
            } else if (is_hub0 || is_hub1 || is_hub3) {
                wait_flgs(CTX_FLG_OFF, is_hub0 ? 0u : (is_hub1 ? 2u : 5u), is_hub0 ? 3u : (is_hub1 ? 6u : 8u), tag_ctx1);
                ++st.act_rdy;
                mcast_round(
                    is_hub0 ? r_b0 : (is_hub1 ? r_b1 : r_b3),
                    ACT_BASE, ACT_BASE, 8 * T8, S_SRC_BC, S_ACT_RDY, st.act_rdy);
            }
            if (band == 0 || band == 1 || band == 3) {
                ++st.act_rdy;
                wait_ge(S_ACT_RDY, st.act_rdy);
            }

            // 6. CROSS_O (Bands 0, 1, 3 = 72 cores, k_slice = 8 bfp8)
            do_res_proj_brisc(
                band, n, (band == 0 || band == 1 || band == 3), (band == 1) ? 0u : 1u, 2, 8,
                B, ACT_BASE, v_l + VS_CO * 64, sm_l + 5 * 64, tag_p2, wx, wy);

            // 7. ADANORM(mlp) -> HUB0 linked-mcasts bfp8 CB_XN to ALL 96 workers
            do_adanorm_brisc(st, wid, B, XN_BASE, sm_l + 6 * 64, sm_l + 7 * 64, tag_ada2, true, r_b0, r_all96, wx, wy);
            // 8. GU (ALL 96 workers -> 4 DISJOINT bfp8 H gathers & linked mcasts via HUB0..3!)
            if (wid < 96) {
                cb_repoint(CB_XN, XN_BASE, E_D, T8);
                cb_reserve_back(CB_XN, E_D);
                cb_push_back(CB_XN, E_D);

                cb_repoint(CB_S16, B + B_S16, 2, T16);
                cb_reserve_back(CB_S16, 2);
                copy_vec64_to_row0(v_l + VS_UP * 64, B + B_S16);
                copy_vec64_to_row0(v_l + VS_GATE * 64, B + B_S16 + T16);
                cb_push_back(CB_S16, 2);

                cb_point(CB_O8, B + B_O16, 1, T8);
                cb_wait_front(CB_O8, 1);
                unicast_flag(
                    wx[my_hub_wid], wy[my_hub_wid], get_read_ptr(CB_O8), ACT_BASE + n * T8, T8,
                    flg_addr(GATH_FLG_OFF, n), tag_h);
                cb_pop_front(CB_O8, 1);

                ++st.h_rdy;
                wait_ge(S_H_RDY, st.h_rdy);
            } else if (is_hub0 || is_hub1 || is_hub2 || is_hub3) {
                wait_flgs(GATH_FLG_OFF, 0, E_D, tag_h);
                ++st.h_rdy;
                mcast_round(
                    is_hub0 ? r_b0 : (is_hub1 ? r_b1 : (is_hub2 ? r_b2 : r_b3)),
                    ACT_BASE, ACT_BASE, E_D * T8, S_SRC_BC, S_H_RDY, st.h_rdy);
            }

            // 9. DOWN (ALL 96 workers, bfp8 H slice k_slice = 24!)
            do_res_proj_brisc(
                band, n, (wid < 96), (band > 0) ? (band - 1u) : 0u, 3, E_D,
                B, ACT_BASE, v_l + VS_DOWN * 64, sm_l + 8 * 64, tag_p3, wx, wy);
        }  // end 36 layers

        // ---- Step op final: ADANORM(final) -> HUB0 runs K_OUT + Euler x_t += dt * v_t directly in L1! ----
        const uint32_t tag_fin = s * (E_L * 4 + 1) + E_L * 4 + 1;
        do_adanorm_brisc(
            st, wid, B, XN_BASE, SM_L1 + (E_L * 9 + 0) * 64, SM_L1 + (E_L * 9 + 1) * 64,
            tag_fin, false, r_b0, r_all96, wx, wy);

        if (is_hub0) {
            cb_repoint(CB_W16, B + B_WIN, E_D, T16);
            cb_repoint(CB_Q_PEER, B + B_AMASK, 1, T16);
            cb_repoint(CB_S16, B + B_S16, 1, T16);
            cb_repoint(CB_XN, XN_BASE, E_D, T8);
            cb_reserve_back(CB_W16, E_D);
            cb_reserve_back(CB_Q_PEER, 1);
            cb_reserve_back(CB_S16, 1);
            cb_reserve_back(CB_XN, E_D);
            copy_vec64_to_row0(VEC_L1, B + B_S16);
            cb_push_back(CB_W16, E_D);
            cb_push_back(CB_Q_PEER, 1);
            cb_push_back(CB_S16, 1);
            cb_push_back(CB_XN, E_D);

            if (s + 1 == num_steps) {
                cb_point(CB_O32, B + B_O32, 1, T32);
                cb_wait_front(CB_O32, 1);
                noc_async_write_page(0, dram(C_OUT, T32), get_read_ptr(CB_O32));
                noc_async_write_barrier();
                cb_pop_front(CB_O32, 1);
            }
        }
    }  // end num_steps
    noc_async_full_barrier();
}
