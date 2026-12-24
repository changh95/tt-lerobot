// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (FASTWAM_ACTION_LOOP) BRISC (NoC 1) — 3-Band Disjoint Linked Multi-Hub + 1-Hop 256B Transposed Stats!
//   - Band 0 (y=0..2, wid 0..31), Band 1 (y=3..5, wid 32..63), Band 2 (y=6..8, wid 64..95), Row 9 (HUB0/1/2)
//   - ALL 3 Bands are 100% disjoint -> 100% linked=true mcast_round everywhere with ZERO overlap & ZERO contention!
//   - 1-hop 256B transposed stat gather in A_NORM (8 KB total vs 256 KB!) and 128B in CA_Q (3 KB vs 96 KB!)
#include "api/dataflow/dataflow_api.h"
#include "fa_defs.hpp"

using namespace fw;
using namespace fa;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
FW_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, dram(arg, z), l1);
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

FORCE_INLINE Rect make_row_rect(uint32_t gx0, uint32_t gx1, const uint32_t* nocy, uint32_t r0, uint32_t r1, bool self_in = false) {
    const uint32_t ya = nocy[r0], yb = nocy[r1];
    const uint32_t nrows = r1 - r0 + 1;
    return {gx0, (ya < yb) ? ya : yb, gx1, (ya < yb) ? yb : ya, nrows * NCOL - (self_in ? 1u : 0u)};
}

// Linked multicast: data then flag on one NoC-1 path! (100% safe because all concurrent rects are DISJOINT!)
FORCE_INLINE void mcast_round(
    const Rect& r, uint32_t src, uint32_t dst, uint32_t bytes,
    uint32_t src_w, uint32_t flg_w, uint32_t val) {
    if (bytes) {
        noc_async_write_multicast(src, mcast_addr(r.x0, r.y0, r.x1, r.y1, dst), bytes, r.n, true);
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(r.x0, r.y0, r.x1, r.y1, s_addr(flg_w)), r.n);
    noc_async_writes_flushed();
}

FW_OS void send_and_inc(uint32_t src_l1, uint32_t nx, uint32_t ny, uint32_t dst_l1, uint32_t bytes, uint32_t sem_w) {
    noc_async_write(src_l1, get_noc_addr(nx, ny, dst_l1), bytes);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(nx, ny, s_addr(sem_w)), 1);
}

// Send row 0 (128 B = 64 B face0 + 64 B face1) of fp32 tile `src_tile` -> row `row_idx` of Hub's fp32 `dst_tile`!
FORCE_INLINE void write_fp32_row0_to_row(uint32_t src_tile, uint32_t hx, uint32_t hy, uint32_t dst_tile, uint32_t row_idx) {
    const uint32_t f_lo = (row_idx >= 16) ? 2 : 0;
    const uint32_t rr = row_idx & 15;
    const uint32_t off0 = f_lo * 1024 + rr * 64;
    const uint32_t off1 = (f_lo + 1) * 1024 + rr * 64;
    noc_async_write(src_tile + 0, get_noc_addr(hx, hy, dst_tile + off0), 64);
    noc_async_write(src_tile + 1024, get_noc_addr(hx, hy, dst_tile + off1), 64);
}

FORCE_INLINE void cb_repoint(uint32_t cb, uint32_t addr, uint32_t pages, uint32_t page_bytes) {
    while (cb_free(cb) < get_local_cb_interface(cb).fifo_num_pages) {
    }
    cb_point(cb, addr, pages, page_bytes);
}

FORCE_INLINE void copy_vec64_to_row0(uint32_t src_64, uint32_t dst_tile) {
    const volatile tt_l1_ptr uint32_t* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_64);
    volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile);
    volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + 512);
    for (uint32_t i = 0; i < 8; ++i) d0[i] = s[i];
    for (uint32_t i = 0; i < 8; ++i) d1[i] = s[8 + i];
    asm volatile("fence" ::: "memory");
}

struct BState {
    uint32_t stat = 0;
    uint32_t mr_q = 0;
    uint32_t mr_k = 0;
    uint32_t kv_arr = 0;
    uint32_t caq_arr = 0;
    uint32_t part = 0;
    uint32_t gath = 0;
    uint32_t xn_rdy = 0;
    uint32_t xn01_rdy = 0;
    uint32_t act_rdy = 0;
    uint32_t h_rdy = 0;
    uint32_t xt_rdy = 0;
};

FW_OS void wait_pop_o32(uint32_t addr) {
    cb_point(CB_O32, addr, 1, T32);
    cb_wait_front(CB_O32, 1);
    cb_pop_front(CB_O32, 1);
}

FORCE_INLINE void fetch_kv_l1(
    uint32_t l, uint32_t h, bool is_cross, uint32_t B,
    const uint8_t* wx, const uint8_t* wy) {
    const uint32_t owner_wid = (l >> 3) * A_H + h;
    const uint32_t lslot = l & 7;
    const uint32_t base_off = B + B_KV_L1 + lslot * KV_L_BYTES;
    const uint32_t ox = wx[owner_wid], oy = wy[owner_wid];
    if (!is_cross) {
        noc_async_read(get_noc_addr(ox, oy, base_off + 0 * T8), B + B_K, 16 * T8);
        noc_async_read(get_noc_addr(ox, oy, base_off + 16 * T8), B + B_V, 16 * T8);
    } else {
        noc_async_read(get_noc_addr(ox, oy, base_off + 32 * T8), B + B_K, 20 * T8);
        noc_async_read(get_noc_addr(ox, oy, base_off + 52 * T8), B + B_V, 20 * T8);
    }
}

// 1-Hop 256B Transposed Stat A_NORM + Linked CB_XN Multicast!
//   - wid 0..31 send 256B ([sum_x, sum_x2] row 0 -> row wid of HUB0's 2-tile CB_STAT!)
//   - HUB0 runs 2 FPU MMs + fused mu/rstd + transpose_dest -> linked mcast_round to Band 0!
//   - wid 0..31 send O16 -> HUB0 -> linked mcast_round CB_XN to `r_xn_dst` (r_top9 or r_b01)!
FW_HOT void do_norm_brisc(
    BState& st, uint32_t wid, uint32_t B, uint32_t XN_BASE,
    uint32_t v_ptr0, uint32_t v_ptr1,
    const Rect& r_b0, const Rect& r_xn_dst, uint32_t max_xn_wid,
    const uint8_t* wx, const uint8_t* wy) {
    const uint32_t h0x = wx[WID_HUB0], h0y = wy[WID_HUB0];
    if (wid < A_D) {
        cb_repoint(CB_S16, B + B_S16, 2, T16);
        cb_reserve_back(CB_S16, 2);
        copy_vec64_to_row0(v_ptr0, B + B_S16);
        copy_vec64_to_row0(v_ptr1, B + B_S16 + T16);
        cb_push_back(CB_S16, 2);

        // Send ONLY 256 bytes (row 0 of sum_x & sum_x2) -> row `wid` of HUB0's 2-tile B_H_NORM!
        cb_point(CB_O32, B + B_O32, 2, T32);
        cb_wait_front(CB_O32, 2);
        const uint32_t src = get_read_ptr(CB_O32);
        write_fp32_row0_to_row(src, h0x, h0y, B + B_H_NORM, wid);
        write_fp32_row0_to_row(src + T32, h0x, h0y, B + B_H_NORM + T32, wid);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(h0x, h0y, s_addr(S_STAT)), 1);
        cb_pop_front(CB_O32, 2);

        // Wait for HUB0 linked mcast of [mu, rstd] -> push CB_MR
        cb_repoint(CB_MR, B + B_MR_Q, 2, T32);
        cb_reserve_back(CB_MR, 2);
        ++st.mr_q;
        wait_ge(S_MR_Q, st.mr_q);
        cb_push_back(CB_MR, 2);

        // Send normalized tile -> HUB0 XN_BASE
        cb_point(CB_O16, B + B_O16, 1, T16);
        cb_wait_front(CB_O16, 1);
        send_and_inc(get_read_ptr(CB_O16), h0x, h0y, XN_BASE + wid * T16, T16, S_GATH);
        cb_pop_front(CB_O16, 1);
    } else if (wid == WID_HUB0) {
        cb_repoint(CB_STAT, B + B_H_NORM, 2, T32);
        cb_reserve_back(CB_STAT, 2);
        st.stat += A_D;
        wait_ge(S_STAT, st.stat);
        cb_push_back(CB_STAT, 2);

        cb_point(CB_O32, B + B_H_O32, 2, T32);
        cb_wait_front(CB_O32, 2);
        ++st.mr_q;
        mcast_round(r_b0, get_read_ptr(CB_O32), B + B_MR_Q, 2 * T32, S_SRC_MR, S_MR_Q, st.mr_q);
        cb_pop_front(CB_O32, 2);

        st.gath += A_D;
        wait_ge(S_GATH, st.gath);
        if (max_xn_wid == 96) {
            ++st.xn_rdy;
            mcast_round(r_xn_dst, XN_BASE, XN_BASE, A_D * T16, S_SRC_BC, S_XN_RDY, st.xn_rdy);
        } else {
            ++st.xn01_rdy;
            mcast_round(r_xn_dst, XN_BASE, XN_BASE, A_D * T16, S_SRC_BC, S_XN01_RDY, st.xn01_rdy);
        }
        return;
    }

    if (wid < max_xn_wid) {
        if (max_xn_wid == 96) {
            ++st.xn_rdy;
            wait_ge(S_XN_RDY, st.xn_rdy);
        } else {
            ++st.xn01_rdy;
            wait_ge(S_XN01_RDY, st.xn01_rdy);
        }
    }
}

FW_HOT void do_oproj_brisc(
    BState& st, uint32_t wid, uint32_t max_wid, uint32_t n_peers, uint32_t k_slice,
    bool gated, uint32_t B, uint32_t ACT_BASE, uint32_t bias_ptr, uint32_t gate_ptr,
    const uint8_t* wx, const uint8_t* wy) {
    if (wid < max_wid) {
        const uint32_t kg = wid / A_D;
        const uint32_t n = wid - kg * A_D;
        // Every band receives its OWN K-slice directly at ACT_BASE + 0!
        cb_repoint(CB_ACT, ACT_BASE, k_slice, T16);
        cb_reserve_back(CB_ACT, k_slice);
        cb_push_back(CB_ACT, k_slice);

        if (kg == 0) {
            const uint32_t s16_n = gated ? 2 : 1;
            cb_repoint(CB_S16, B + B_S16, s16_n, T16);
            cb_reserve_back(CB_S16, s16_n);
            copy_vec64_to_row0(bias_ptr, B + B_S16);
            if (gated) copy_vec64_to_row0(gate_ptr, B + B_S16 + T16);
            cb_push_back(CB_S16, s16_n);

            cb_repoint(CB_PART, B + B_PART, n_peers, T32);
            cb_reserve_back(CB_PART, n_peers);
            st.part += n_peers;
            wait_ge(S_PART, st.part);
            cb_push_back(CB_PART, n_peers);

            wait_pop_o32(B + B_O32);
        } else {
            cb_point(CB_O32, B + B_O32, 1, T32);
            cb_wait_front(CB_O32, 1);
            send_and_inc(get_read_ptr(CB_O32), wx[n], wy[n], B + B_PART + (kg - 1) * T32, T32, S_PART);
            cb_pop_front(CB_O32, 1);
        }
    }
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    const uint32_t wid = rta(R_WID);
    const uint32_t gx0 = rta(R_GX0), gy0 = rta(R_GY0), gx1 = rta(R_GX1), gy1 = rta(R_GY1);
    uint32_t nocy[GRID_Y];
    for (uint32_t i = 0; i < GRID_Y; ++i) nocy[i] = rta(R_NOCY0 + i);

    const bool is_hub0 = (wid == WID_HUB0);
    const bool is_hub1 = (wid == WID_HUB1);
    const bool is_hub2 = (wid == WID_HUB2);
    const uint32_t B = cbase(CB_BIG);
    const uint32_t XN_BASE = cbase(CB_XN);
    const uint32_t ACT_BASE = cbase(CB_ACT);
    const uint32_t VEC_L1 = cbase(CB_VECL1);
    const uint32_t SM_L1 = VEC_L1 + VEC_BYTES;

    // 100% DISJOINT 3-Band multicast rectangles (all Hubs in Row 9 -> NEVER inside rows 0..8!):
    const Rect r_b0       = make_row_rect(gx0, gx1, nocy, 0, 2, false);  // Band 0: wid 0..31  (rows 0..2)
    const Rect r_b0_from0 = make_row_rect(gx0, gx1, nocy, 0, 2, true);   // Band 0 from wid 0
    const Rect r_b1       = make_row_rect(gx0, gx1, nocy, 3, 5, false);  // Band 1: wid 32..63 (rows 3..5)
    const Rect r_b2       = make_row_rect(gx0, gx1, nocy, 6, 8, false);  // Band 2: wid 64..95 (rows 6..8)
    const Rect r_b01      = make_row_rect(gx0, gx1, nocy, 0, 5, false);  // Bands 0+1: wid 0..63 (for A_FF0!)
    const Rect r_top9     = make_row_rect(gx0, gx1, nocy, 0, 8, false);  // Bands 0+1+2: all wid 0..95!

    // Clear CB_SYNC, zero-init CB_S16 on workers, and zero-init B_H_CAQ (rows 24..31 stay 0 forever!) on HUB0!
    volatile tt_l1_ptr uint32_t* sb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC));
    for (uint32_t i = 0; i < (WIDXY_OFF >> 2); ++i) sb[i] = 0;
    if (wid < 96) {
        volatile tt_l1_ptr uint32_t* s16z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(B + B_S16);
        for (uint32_t i = 0; i < (8 * T16) >> 2; ++i) s16z[i] = 0;
    } else if (is_hub0) {
        volatile tt_l1_ptr uint32_t* caz = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(B + B_H_CAQ);
        for (uint32_t i = 0; i < (T32 >> 2); ++i) caz[i] = 0;
    }
    asm volatile("fence" ::: "memory");

    // Release NCRISC to read ctrl & immediately begin 128-tile depth-4 weight streaming!
    noc_semaphore_inc(get_noc_addr(get_semaphore(1)), 1);

    // Load constants, 1D RoPE, masks, wid_xy table, and compact VEC (38 KB on wid 0..95)
    cb_reserve_back(CB_CONST, CST_N);
    for (uint32_t i = 0; i < CST_N; ++i) rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    cb_reserve_back(CB_ROPE, 4);
    for (uint32_t i = 0; i < 4; ++i) rdp(C_ROPE, T16, i, get_write_ptr(CB_ROPE) + i * T16);
    cb_reserve_back(CB_MSK, 2);
    for (uint32_t i = 0; i < 2; ++i) rdp(C_MSK, T16, i, get_write_ptr(CB_MSK) + i * T16);
    rdp(C_WIDXY, 256, 0, cbase(CB_SYNC) + WIDXY_OFF);
    if (wid < 96) {
        rdp(C_VEC, VEC_BYTES, wid, VEC_L1);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    cb_push_back(CB_CONST, CST_N);
    cb_push_back(CB_ROPE, 4);
    cb_push_back(CB_MSK, 2);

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

    // ---- Boot Distributed L1 bfp8 KV Cache Load on wid 0..95 ----
    if (wid < 96) {
        const uint32_t h = wid % A_H;
        const uint32_t grp = wid / A_H;
        const uint32_t l0 = grp * 8;
        const uint32_t l1 = (l0 + 8 < A_L) ? (l0 + 8) : A_L;
        const auto acc_kv = dram(C_KV_ALL, T16);
        const auto acc_vv = dram(C_VV_ALL, T16);
        const auto acc_kac = dram(C_KAC_ALL, T16);
        const auto acc_vac = dram(C_VAC_ALL, T16);

        for (uint32_t l = l0; l < l1; ++l) {
            cb_repoint(CB_W16, B + B_W16, 16, T16);
            cb_reserve_back(CB_W16, 16);
            uint32_t dst = get_write_ptr(CB_W16);
            for (uint32_t kt = 0; kt < 4; ++kt)
                for (uint32_t d = 0; d < 4; ++d)
                    noc_async_read_page((l * 4 + kt) * 96 + h * 4 + d, acc_kv, dst + (kt * 4 + d) * T16);
            noc_async_read_barrier();
            cb_push_back(CB_W16, 16);

            cb_repoint(CB_W16, B + B_W16, 16, T16);
            cb_reserve_back(CB_W16, 16);
            dst = get_write_ptr(CB_W16);
            for (uint32_t kt = 0; kt < 4; ++kt)
                for (uint32_t d = 0; d < 4; ++d)
                    noc_async_read_page((l * 4 + kt) * 96 + h * 4 + d, acc_vv, dst + (kt * 4 + d) * T16);
            noc_async_read_barrier();
            cb_push_back(CB_W16, 16);

            cb_repoint(CB_W16, B + B_W16, 20, T16);
            cb_reserve_back(CB_W16, 20);
            dst = get_write_ptr(CB_W16);
            for (uint32_t kt = 0; kt < 5; ++kt)
                for (uint32_t d = 0; d < 4; ++d)
                    noc_async_read_page((l * 5 + kt) * 96 + h * 4 + d, acc_kac, dst + (kt * 4 + d) * T16);
            noc_async_read_barrier();
            cb_push_back(CB_W16, 20);

            cb_repoint(CB_W16, B + B_W16, 20, T16);
            cb_reserve_back(CB_W16, 20);
            dst = get_write_ptr(CB_W16);
            for (uint32_t kt = 0; kt < 5; ++kt)
                for (uint32_t d = 0; d < 4; ++d)
                    noc_async_read_page((l * 5 + kt) * 96 + h * 4 + d, acc_vac, dst + (kt * 4 + d) * T16);
            noc_async_read_barrier();
            cb_push_back(CB_W16, 20);
        }
        wait_pop_o32(B + B_O32);
    }

    const uint8_t* wx = reinterpret_cast<const uint8_t*>(cbase(CB_SYNC) + WIDXY_OFF);
    const uint8_t* wy = wx + 128;

    // ---- ONE SINGLE BOOT BARRIER ----
    if (is_hub0) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), NCORES - 1);
        *s_ptr(S_SRC_GO) = 1;
        noc_semaphore_set_multicast(s_addr(S_SRC_GO), mcast_addr(gx0, gy0, gx1, gy1, s_addr(S_GO)), NCORES - 1);
        noc_async_writes_flushed();
    } else {
        noc_semaphore_inc(get_noc_addr(wx[WID_HUB0], wy[WID_HUB0], get_semaphore(0)), 1);
        wait_ge(S_GO, 1);
    }

    // Spare cores exit cleanly immediately after boot barrier!
    if (wid == WID_IDLE) {
        return;
    }

    BState st;
    const uint32_t h0x = wx[WID_HUB0], h0y = wy[WID_HUB0];
    const uint32_t h1x = wx[WID_HUB1], h1y = wy[WID_HUB1];
    const uint32_t ctx_hub_wid[3] = {WID_HUB0, WID_HUB1, WID_HUB2};

    // ================================================================
    // ZERO-BARRIER 3-BAND LINKED MULTI-HUB LOOP!
    // ================================================================
    for (uint32_t s = 0; s < num_steps; ++s) {
        // ---- Step op 0: A_ENC (Band 0: wid 0..31) ----
        if (wid < A_D) {
            cb_repoint(CB_W16, B + B_W16, 1, T16);
            cb_repoint(CB_S16, B + B_S16, 1, T16);
            cb_reserve_back(CB_W16, 1);
            cb_reserve_back(CB_S16, 1);
            rdp(C_STEPMOD, SM_BYTES, s * A_D + wid, SM_L1);
            rdp(C_WENC, T16, wid, get_write_ptr(CB_W16));
            if (wid == 0 && s == 0) {
                cb_repoint(CB_MR, B + B_NOISE, 1, T32);
                cb_reserve_back(CB_MR, 1);
                rdp(C_NOISE, T32, 0, get_write_ptr(CB_MR));
            }
            copy_vec64_to_row0(VEC_L1 + VS_ENC_B * 64, B + B_S16);
            noc_async_read_barrier();
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
            if (wid == 0 && s == 0) cb_push_back(CB_MR, 1);
            cb_push_back(CB_W16, 1);
            cb_push_back(CB_S16, 1);

            if (wid == 0) {
                cb_point(CB_O16, B + B_O16, 1, T16);
                cb_wait_front(CB_O16, 1);
                invalidate_l1_cache();
                asm volatile("" ::: "memory");
                const uint32_t src_xt = get_read_ptr(CB_O16);
                const volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_xt);
                volatile tt_l1_ptr uint32_t* dp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(XN_BASE);
                for (uint32_t i = 0; i < (T16 >> 2); ++i) dp[i] = sp[i];
                asm volatile("fence" ::: "memory");
                ++st.xt_rdy;
                mcast_round(r_b0_from0, src_xt, XN_BASE, T16, S_SRC_BC, S_XT_RDY, st.xt_rdy);
                cb_pop_front(CB_O16, 1);
            } else {
                ++st.xt_rdy;
                wait_ge(S_XT_RDY, st.xt_rdy);
            }
            cb_repoint(CB_XN, XN_BASE, 1, T16);
            cb_reserve_back(CB_XN, 1);
            cb_push_back(CB_XN, 1);
            wait_pop_o32(B + B_O32);
        }

        // ---- 30 ActionDiT layers ----
        for (uint32_t l = 0; l < A_L; ++l) {
            const uint32_t v_l = VEC_L1 + l * VS_PER_L * 64;
            const uint32_t sm_l = SM_L1 + l * 6 * 64;

            // 1. A_NORM (norm1 + mod_msa -> 256B stats -> HUB0 linked-mcasts CB_XN to all 3 bands!)
            do_norm_brisc(st, wid, B, XN_BASE, sm_l + 0 * 64, sm_l + 1 * 64, r_b0, r_top9, 96, wx, wy);

            // 2. A_SA_ALL: Band 0 Q (0..23), Band 1 K (32..55), Band 2 V (64..87)
            //              -> 3 DISJOINT linked CTX mcasts (HUB0->Band0, HUB1->Band1, HUB2->Band2)!
            {
                const uint32_t band = wid >> 5;   // 0, 1, 2 (or 3 for Hubs)
                const uint32_t h = wid & 31;
                if (wid < 96 && h < A_H) {
                    cb_repoint(CB_XN, XN_BASE, A_D, T16);
                    cb_reserve_back(CB_XN, A_D);
                    cb_push_back(CB_XN, A_D);

                    const uint32_t s16_n = (band < 2) ? 8 : 4;
                    cb_repoint(CB_S16, B + B_S16, s16_n, T16);
                    cb_reserve_back(CB_S16, s16_n);
                    for (uint32_t d = 0; d < 4; ++d) copy_vec64_to_row0(v_l + (VS_SA_QKV_B + d) * 64, B + B_S16 + d * T16);
                    if (band < 2) {
                        for (uint32_t d = 0; d < 4; ++d) copy_vec64_to_row0(v_l + (VS_SA_NW + d) * 64, B + B_S16 + (4 + d) * T16);
                    }
                    cb_push_back(CB_S16, s16_n);

                    if (band == 0) {
                        // Q core (Band 0): overlap L1 K_v/V_v fetch with Q proj!
                        cb_repoint(CB_K, B + B_K, 20, T8);
                        cb_repoint(CB_V, B + B_V, 20, T8);
                        cb_reserve_back(CB_K, 20);
                        cb_reserve_back(CB_V, 20);
                        fetch_kv_l1(l, h, false, B, wx, wy);

                        cb_point(CB_O32, B + B_O32, 1, T32);
                        cb_wait_front(CB_O32, 1);
                        send_and_inc(get_read_ptr(CB_O32), h0x, h0y, B + B_H_SAQ + h * T32, T32, S_STAT);
                        cb_pop_front(CB_O32, 1);

                        cb_repoint(CB_MR, B + B_MR_Q, 1, T32);
                        cb_reserve_back(CB_MR, 1);
                        ++st.mr_q;
                        wait_ge(S_MR_Q, st.mr_q);
                        cb_push_back(CB_MR, 1);

                        noc_async_read_barrier();
                        st.kv_arr += 2;
                        wait_ge(S_KV_ARR, st.kv_arr);
                        cb_push_back(CB_K, 20);
                        cb_push_back(CB_V, 20);

                        // Send O_h[0..3] to band hub (h>>3 -> HUB0/HUB1/HUB2) at local offset (h&7)*4*T16!
                        const uint32_t chw = ctx_hub_wid[h >> 3];
                        cb_point(CB_O16, B + B_O16, 4, T16);
                        cb_wait_front(CB_O16, 4);
                        send_and_inc(get_read_ptr(CB_O16), wx[chw], wy[chw], ACT_BASE + (h & 7) * 4 * T16, 4 * T16, S_GATH);
                        cb_pop_front(CB_O16, 4);
                    } else if (band == 1) {
                        // K core (Band 1)
                        cb_point(CB_O32, B + B_O32, 1, T32);
                        cb_wait_front(CB_O32, 1);
                        send_and_inc(get_read_ptr(CB_O32), h1x, h1y, B + B_H_SAQ + h * T32, T32, S_STAT);
                        cb_pop_front(CB_O32, 1);

                        cb_repoint(CB_MR, B + B_MR_K, 1, T32);
                        cb_reserve_back(CB_MR, 1);
                        ++st.mr_k;
                        wait_ge(S_MR_K, st.mr_k);
                        cb_push_back(CB_MR, 1);

                        cb_point(CB_O8, B + B_O16, 4, T8);
                        cb_wait_front(CB_O8, 4);
                        send_and_inc(get_read_ptr(CB_O8), wx[h], wy[h], B + B_K + 16 * T8, 4 * T8, S_KV_ARR);
                        cb_pop_front(CB_O8, 4);
                    } else {
                        // V core (Band 2)
                        cb_point(CB_O8, B + B_O16, 4, T8);
                        cb_wait_front(CB_O8, 4);
                        send_and_inc(get_read_ptr(CB_O8), wx[h], wy[h], B + B_V + 16 * T8, 4 * T8, S_KV_ARR);
                        cb_pop_front(CB_O8, 4);
                    }
                } else if (is_hub0 || is_hub1) {
                    // HUB0 (Q_rms -> r_b0) & HUB1 (K_rms -> r_b1): 100% DISJOINT -> BOTH linked=true!!
                    cb_repoint(CB_STAT, B + B_H_SAQ, A_H, T32);
                    cb_reserve_back(CB_STAT, A_H);
                    st.stat += A_H;
                    wait_ge(S_STAT, st.stat);
                    cb_push_back(CB_STAT, A_H);

                    cb_point(CB_O32, B + B_H_O32, 1, T32);
                    cb_wait_front(CB_O32, 1);
                    if (is_hub0) {
                        ++st.mr_q;
                        mcast_round(r_b0, get_read_ptr(CB_O32), B + B_MR_Q, T32, S_SRC_MR, S_MR_Q, st.mr_q);
                    } else {
                        ++st.mr_k;
                        mcast_round(r_b1, get_read_ptr(CB_O32), B + B_MR_K, T32, S_SRC_MR, S_MR_K, st.mr_k);
                    }
                    cb_pop_front(CB_O32, 1);

                    // Linked mcast 64 KB CTX slice -> our disjoint Band!
                    st.gath += 8;
                    wait_ge(S_GATH, st.gath);
                    ++st.act_rdy;
                    mcast_round(is_hub0 ? r_b0 : r_b1, ACT_BASE, ACT_BASE, 32 * T16, S_SRC_BC, S_ACT_RDY, st.act_rdy);
                } else if (is_hub2) {
                    st.gath += 8;
                    wait_ge(S_GATH, st.gath);
                    ++st.act_rdy;
                    mcast_round(r_b2, ACT_BASE, ACT_BASE, 32 * T16, S_SRC_BC, S_ACT_RDY, st.act_rdy);
                }

                if (wid < 96) {
                    if (band == 0 && h >= A_H) ++st.mr_q;  // wid 24..31 in Band 0
                    if (band == 1 && h >= A_H) ++st.mr_k;  // wid 56..63 in Band 1
                    ++st.act_rdy;
                    wait_ge(S_ACT_RDY, st.act_rdy);
                }
            }

            // 3. A_O_PROJ (self_attn.o, 96 cores = 3 disjoint bands, gated)
            do_oproj_brisc(st, wid, 96, 2, 32, true, B, ACT_BASE, v_l + VS_SA_O_B * 64, sm_l + 2 * 64, wx, wy);

            // 4. A_NORM (norm3 affine -> 256B stats -> HUB0 linked-mcasts CB_XN to all 3 bands!)
            do_norm_brisc(st, wid, B, XN_BASE, v_l + VS_N3_W * 64, v_l + VS_N3_B * 64, r_b0, r_top9, 96, wx, wy);

            // 5. A_CA_ALL: 96-core cross_attn.q + 128B transposed Q_rms -> 3 DISJOINT linked CTX mcasts!
            if (wid < 96) {
                const uint32_t h = wid % A_H;
                const uint32_t d = wid / A_H;
                cb_repoint(CB_XN, XN_BASE, A_D, T16);
                cb_reserve_back(CB_XN, A_D);
                cb_push_back(CB_XN, A_D);

                const uint32_t s16_n = (d == 0) ? 5 : 1;
                cb_repoint(CB_S16, B + B_S16, s16_n, T16);
                cb_reserve_back(CB_S16, s16_n);
                copy_vec64_to_row0(v_l + VS_CA_Q_B * 64, B + B_S16);
                if (d == 0) {
                    for (uint32_t j = 0; j < 4; ++j) {
                        copy_vec64_to_row0(v_l + (VS_CA_NQ + j) * 64, B + B_S16 + (1 + j) * T16);
                    }
                }
                cb_push_back(CB_S16, s16_n);

                if (d > 0) {
                    cb_point(CB_O16, B + B_O16, 1, T16);
                    cb_point(CB_O32, B + B_O32, 1, T32);
                    cb_wait_front(CB_O16, 1);
                    cb_wait_front(CB_O32, 1);
                    const uint32_t hx = wx[h], hy = wy[h];
                    noc_async_write(get_read_ptr(CB_O16), get_noc_addr(hx, hy, B + B_Q_PEER + (d - 1) * T16), T16);
                    noc_async_write(get_read_ptr(CB_O32), get_noc_addr(hx, hy, B + B_CA_SQP + (d - 1) * T32), T32);
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(hx, hy, s_addr(S_CAQ_ARR)), 1);
                    cb_pop_front(CB_O16, 1);
                    cb_pop_front(CB_O32, 1);
                } else {
                    cb_repoint(CB_K, B + B_K, 20, T8);
                    cb_repoint(CB_V, B + B_V, 20, T8);
                    cb_reserve_back(CB_K, 20);
                    cb_reserve_back(CB_V, 20);
                    fetch_kv_l1(l, h, true, B, wx, wy);

                    cb_repoint(CB_Q_PEER, B + B_Q_PEER, 3, T16);
                    cb_repoint(CB_STAT, B + B_CA_SQP, 3, T32);
                    cb_reserve_back(CB_Q_PEER, 3);
                    cb_reserve_back(CB_STAT, 3);
                    st.caq_arr += 3;
                    wait_ge(S_CAQ_ARR, st.caq_arr);
                    cb_push_back(CB_Q_PEER, 3);
                    cb_push_back(CB_STAT, 3);

                    // Send ONLY 128 bytes (row 0 of transposed sum_sq) -> row `h` of HUB0's 1-tile B_H_CAQ!
                    cb_point(CB_O32, B + B_O32, 1, T32);
                    cb_wait_front(CB_O32, 1);
                    write_fp32_row0_to_row(get_read_ptr(CB_O32), h0x, h0y, B + B_H_CAQ, h);
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(h0x, h0y, s_addr(S_STAT)), 1);
                    cb_pop_front(CB_O32, 1);

                    noc_async_read_barrier();
                    cb_push_back(CB_K, 20);
                    cb_push_back(CB_V, 20);

                    cb_repoint(CB_MR, B + B_MR_Q, 1, T32);
                    cb_reserve_back(CB_MR, 1);
                    ++st.mr_q;
                    wait_ge(S_MR_Q, st.mr_q);
                    cb_push_back(CB_MR, 1);

                    const uint32_t chw = ctx_hub_wid[h >> 3];
                    cb_point(CB_O16, B + B_O16, 4, T16);
                    cb_wait_front(CB_O16, 4);
                    send_and_inc(get_read_ptr(CB_O16), wx[chw], wy[chw], ACT_BASE + (h & 7) * 4 * T16, 4 * T16, S_GATH);
                    cb_pop_front(CB_O16, 4);
                }
            } else if (is_hub0) {
                cb_repoint(CB_STAT, B + B_H_CAQ, 1, T32);
                cb_reserve_back(CB_STAT, 1);
                st.stat += A_H;
                wait_ge(S_STAT, st.stat);
                cb_push_back(CB_STAT, 1);

                cb_point(CB_O32, B + B_H_O32, 1, T32);
                cb_wait_front(CB_O32, 1);
                ++st.mr_q;
                mcast_round(r_b0, get_read_ptr(CB_O32), B + B_MR_Q, T32, S_SRC_MR, S_MR_Q, st.mr_q);
                cb_pop_front(CB_O32, 1);

                st.gath += 8;
                wait_ge(S_GATH, st.gath);
                ++st.act_rdy;
                mcast_round(r_b0, ACT_BASE, ACT_BASE, 32 * T16, S_SRC_BC, S_ACT_RDY, st.act_rdy);
            } else if (is_hub1) {
                st.gath += 8;
                wait_ge(S_GATH, st.gath);
                ++st.act_rdy;
                mcast_round(r_b1, ACT_BASE, ACT_BASE, 32 * T16, S_SRC_BC, S_ACT_RDY, st.act_rdy);
            } else if (is_hub2) {
                st.gath += 8;
                wait_ge(S_GATH, st.gath);
                ++st.act_rdy;
                mcast_round(r_b2, ACT_BASE, ACT_BASE, 32 * T16, S_SRC_BC, S_ACT_RDY, st.act_rdy);
            }
            if (wid < 96) {
                if (wid >= A_H && wid < A_D) ++st.mr_q;
                ++st.act_rdy;
                wait_ge(S_ACT_RDY, st.act_rdy);
            }

            // 6. A_O_PROJ (cross_attn.o, 96 cores = 3 disjoint bands, ungated)
            do_oproj_brisc(st, wid, 96, 2, 32, false, B, ACT_BASE, v_l + VS_CA_O_B * 64, 0, wx, wy);

            // 7. A_NORM (norm2 + mod_mlp -> only Bands 0 & 1 need CB_XN -> r_b01!)
            do_norm_brisc(st, wid, B, XN_BASE, sm_l + 3 * 64, sm_l + 4 * 64, r_b0, r_b01, 64, wx, wy);

            // 8. A_FF0 (64 cores in Bands 0 & 1 -> 2 DISJOINT linked H mcasts: HUB0->Band0, HUB1->Band1!)
            if (wid < 64) {
                cb_repoint(CB_XN, XN_BASE, A_D, T16);
                cb_reserve_back(CB_XN, A_D);
                cb_push_back(CB_XN, A_D);

                cb_repoint(CB_S16, B + B_S16, 2, T16);
                cb_reserve_back(CB_S16, 2);
                copy_vec64_to_row0(v_l + (VS_FF0_B + 0) * 64, B + B_S16);
                copy_vec64_to_row0(v_l + (VS_FF0_B + 1) * 64, B + B_S16 + T16);
                cb_push_back(CB_S16, 2);

                const bool is_b1 = (wid >= A_D);
                const uint32_t fh_x = is_b1 ? h1x : h0x;
                const uint32_t fh_y = is_b1 ? h1y : h0y;
                const uint32_t lslot = wid & 31;
                cb_point(CB_O16, B + B_O16, 2, T16);
                cb_wait_front(CB_O16, 2);
                send_and_inc(get_read_ptr(CB_O16), fh_x, fh_y, ACT_BASE + lslot * 2 * T16, 2 * T16, S_GATH);
                cb_pop_front(CB_O16, 2);

                ++st.h_rdy;
                wait_ge(S_H_RDY, st.h_rdy);
            } else if (is_hub0 || is_hub1) {
                st.gath += A_D;
                wait_ge(S_GATH, st.gath);
                ++st.h_rdy;
                mcast_round(is_hub0 ? r_b0 : r_b1, ACT_BASE, ACT_BASE, 64 * T16, S_SRC_BC, S_H_RDY, st.h_rdy);
            }

            // 9. A_FF2 (64 cores in Bands 0 & 1, bias + gate_mlp -> CB_XRES!)
            do_oproj_brisc(st, wid, 64, 1, 64, true, B, ACT_BASE, v_l + VS_FF2_B * 64, sm_l + 5 * 64, wx, wy);
        }  // end 30 layers

        // ---- Step op final: A_HEAD ----
        if (wid < A_D) {
            cb_point(CB_O16, B + B_O16, 1, T16);
            cb_wait_front(CB_O16, 1);
            send_and_inc(get_read_ptr(CB_O16), wx[0], wy[0], XN_BASE + wid * T16, T16, S_GATH);
            cb_pop_front(CB_O16, 1);
        }
        if (wid == 0) {
            cb_repoint(CB_W16, B + B_W16, A_D, T16);
            cb_repoint(CB_S16, B + B_S16, 1, T16);
            cb_reserve_back(CB_W16, A_D);
            cb_reserve_back(CB_S16, 1);
            const uint32_t wd = get_write_ptr(CB_W16);
            for (uint32_t k = 0; k < A_D; ++k) rdp(C_WHEAD, T16, k, wd + k * T16);
            copy_vec64_to_row0(VEC_L1 + VS_HEAD_B * 64, B + B_S16);
            noc_async_read_barrier();
            cb_push_back(CB_W16, A_D);
            cb_push_back(CB_S16, 1);

            st.gath += A_D;
            wait_ge(S_GATH, st.gath);
            cb_repoint(CB_XN, XN_BASE, A_D, T16);
            cb_reserve_back(CB_XN, A_D);
            cb_push_back(CB_XN, A_D);

            cb_point(CB_O32, B + B_O32, 1, T32);
            cb_wait_front(CB_O32, 1);
            if (s + 1 == num_steps) {
                noc_async_write_page(0, dram(C_OUT, T32), get_read_ptr(CB_O32));
                noc_async_write_barrier();
            }
            cb_pop_front(CB_O32, 1);
        }
    }  // end num_steps
    noc_async_write_barrier();
}
