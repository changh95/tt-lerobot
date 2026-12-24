// SPDX-License-Identifier: Apache-2.0
//
// Stage 4 (LW_ACTION_LOOP) BRISC (NoC 1) — Zero-Barrier 3-Band Disjoint Linked Multi-Hub
// + 1-Hop Transposed Stats + 72-Core (Band, Head) bfp8 Self-Attn + 96-Core Cross-Attn:
//   - Band 0 (y=0..2, wid 0..31), Band 1 (y=3..5, wid 32..63), Band 2 (y=6..8, wid 64..95), Row 9 (HUB0/1/2)
//   - ALL 3 Bands are 100% disjoint -> 100% linked=true mcast_round with ZERO global barriers inside 30 x N!
#include "api/dataflow/dataflow_api.h"
#include "la_defs.hpp"

using namespace lw;
using namespace la;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
LW_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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

LW_OS void send_and_inc(uint32_t src_l1, uint32_t nx, uint32_t ny, uint32_t dst_l1, uint32_t bytes, uint32_t sem_w) {
    noc_async_write(src_l1, get_noc_addr(nx, ny, dst_l1), bytes);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(nx, ny, s_addr(sem_w)), 1);
}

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

LW_OS void wait_pop_o32(uint32_t addr) {
    cb_point(CB_O32, addr, 1, T32);
    cb_wait_front(CB_O32, 1);
    cb_pop_front(CB_O32, 1);
}

// 1-Hop 768B Transposed Stat A_NORM (M_T=3) + Linked bfp8 CB_ACT8 (XN = 102 KB!) Multicast!
LW_NOINL void do_norm_brisc(
    BState& st, uint32_t wid, uint32_t B, uint32_t ACT_BASE,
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

        // Send 6 x 128 B = 768 B (row 0 of transposed [sum_x(0..2), sum_x2(3..5)]) -> row `wid` of HUB0 B_H_NORM!
        cb_point(CB_O32, B + B_O32, A_MT * 2, T32);
        cb_wait_front(CB_O32, A_MT * 2);
        const uint32_t src = get_read_ptr(CB_O32);
        for (uint32_t i = 0; i < A_MT * 2; ++i) {
            write_fp32_row0_to_row(src + i * T32, h0x, h0y, B + B_H_NORM + i * T32, wid);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(h0x, h0y, s_addr(S_STAT)), 1);
        cb_pop_front(CB_O32, A_MT * 2);

        cb_repoint(CB_MR, B + B_MR_Q, A_MT * 2, T32);
        cb_reserve_back(CB_MR, A_MT * 2);
        ++st.mr_q;
        wait_ge(S_MR_Q, st.mr_q);
        cb_push_back(CB_MR, A_MT * 2);

        // Send 3 normalized bfp8 tiles -> HUB0 ACT_BASE[(r * 32 + wid) * T8]!
        cb_point(CB_O8, B + B_O16, A_MT, T8);
        cb_wait_front(CB_O8, A_MT);
        const uint32_t rd = get_read_ptr(CB_O8);
        for (uint32_t r = 0; r < A_MT; ++r) {
            noc_async_write(rd + r * T8, get_noc_addr(h0x, h0y, ACT_BASE + (r * A_D + wid) * T8), T8);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(h0x, h0y, s_addr(S_GATH)), 1);
        cb_pop_front(CB_O8, A_MT);
    } else if (wid == WID_HUB0) {
        cb_repoint(CB_STAT, B + B_H_NORM, A_MT * 2, T32);
        cb_reserve_back(CB_STAT, A_MT * 2);
        st.stat += A_D;
        wait_ge(S_STAT, st.stat);
        cb_push_back(CB_STAT, A_MT * 2);

        cb_point(CB_O32, B + B_H_O32, A_MT * 2, T32);
        cb_wait_front(CB_O32, A_MT * 2);
        ++st.mr_q;
        mcast_round(r_b0, get_read_ptr(CB_O32), B + B_MR_Q, A_MT * 2 * T32, S_SRC_MR, S_MR_Q, st.mr_q);
        cb_pop_front(CB_O32, A_MT * 2);

        st.gath += A_D;
        wait_ge(S_GATH, st.gath);
        if (max_xn_wid == 96) {
            ++st.xn_rdy;
            mcast_round(r_xn_dst, ACT_BASE, ACT_BASE, A_MT * A_D * T8, S_SRC_BC, S_XN_RDY, st.xn_rdy);
        } else {
            ++st.xn01_rdy;
            mcast_round(r_xn_dst, ACT_BASE, ACT_BASE, A_MT * A_D * T8, S_SRC_BC, S_XN01_RDY, st.xn01_rdy);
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

LW_NOINL void do_oproj_brisc(
    BState& st, uint32_t wid, uint32_t max_wid, uint32_t n_peers, uint32_t k_slice,
    bool gated, uint32_t B, uint32_t ACT_BASE, uint32_t bias_ptr, uint32_t gate_ptr,
    const uint8_t* wx, const uint8_t* wy) {
    if (wid < max_wid) {
        const uint32_t kg = wid / A_D;
        const uint32_t n = wid - kg * A_D;
        cb_repoint(CB_ACT8, ACT_BASE, A_MT * k_slice, T8);
        cb_reserve_back(CB_ACT8, A_MT * k_slice);
        cb_push_back(CB_ACT8, A_MT * k_slice);

        if (kg == 0) {
            const uint32_t s16_n = gated ? 2 : 1;
            cb_repoint(CB_S16, B + B_S16, s16_n, T16);
            cb_reserve_back(CB_S16, s16_n);
            copy_vec64_to_row0(bias_ptr, B + B_S16);
            if (gated) copy_vec64_to_row0(gate_ptr, B + B_S16 + T16);
            cb_push_back(CB_S16, s16_n);

            cb_repoint(CB_PART, B + B_PART, n_peers * A_MT, T32);
            cb_reserve_back(CB_PART, n_peers * A_MT);
            st.part += n_peers;
            wait_ge(S_PART, st.part);
            cb_push_back(CB_PART, n_peers * A_MT);

            wait_pop_o32(B + B_O32);
        } else {
            cb_point(CB_O32, B + B_O32, A_MT, T32);
            cb_wait_front(CB_O32, A_MT);
            send_and_inc(
                get_read_ptr(CB_O32), wx[n], wy[n],
                B + B_PART + (kg - 1) * A_MT * T32, A_MT * T32, S_PART);
            cb_pop_front(CB_O32, A_MT);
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
    const uint32_t ACT_BASE = cbase(CB_ACT);
    const uint32_t VEC_L1 = cbase(CB_VECL1);
    const uint32_t SM_L1 = VEC_L1 + VEC_BYTES;

    const Rect r_b0       = make_row_rect(gx0, gx1, nocy, 0, 2, false);
    const Rect r_b0_from0 = make_row_rect(gx0, gx1, nocy, 0, 2, true);
    const Rect r_b1       = make_row_rect(gx0, gx1, nocy, 3, 5, false);
    const Rect r_b2       = make_row_rect(gx0, gx1, nocy, 6, 8, false);
    const Rect r_b01      = make_row_rect(gx0, gx1, nocy, 0, 5, false);
    const Rect r_top9     = make_row_rect(gx0, gx1, nocy, 0, 8, false);

    // Clear CB_SYNC, zero-init CB_S16 on workers, and zero-init B_H_CAQ + B_H_SAQ (rows 24..31 stay 0!) on HUB0/HUB1!
    volatile tt_l1_ptr uint32_t* sb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC));
    for (uint32_t i = 0; i < (WIDXY_OFF >> 2); ++i) sb[i] = 0;
    if (wid < 96) {
        volatile tt_l1_ptr uint32_t* s16z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(B + B_S16);
        for (uint32_t i = 0; i < (8 * T16) >> 2; ++i) s16z[i] = 0;
    } else if (is_hub0 || is_hub1) {
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(B + B_H_CAQ);
        for (uint32_t i = 0; i < (6 * T32) >> 2; ++i) z[i] = 0;  // zeroes B_H_CAQ[3] + B_H_SAQ[3]
    }
    asm volatile("fence" ::: "memory");

    // Release NCRISC to read ctrl & immediately begin 128-tile depth-4 weight streaming!
    noc_semaphore_inc(get_noc_addr(get_semaphore(1)), 1);

    // Load constants, 1D Action RoPE (12t), masks (4t), wid_xy table, and compact VEC (38.9 KB on wid 0..95)
    cb_reserve_back(CB_CONST, CST_N);
    for (uint32_t i = 0; i < CST_N; ++i) rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    cb_reserve_back(CB_ROPE, A_MT * 4);
    for (uint32_t i = 0; i < A_MT * 4; ++i) rdp(C_ROPE, T16, i, get_write_ptr(CB_ROPE) + i * T16);
    cb_reserve_back(CB_MSK, 4);
    for (uint32_t i = 0; i < 4; ++i) rdp(C_MSK, T16, i, get_write_ptr(CB_MSK) + i * T16);
    rdp(C_WIDXY, 256, 0, cbase(CB_SYNC) + WIDXY_OFF);
    if (wid < 96) {
        rdp(C_VEC, VEC_BYTES, wid, VEC_L1);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    cb_push_back(CB_CONST, CST_N);
    cb_push_back(CB_ROPE, A_MT * 4);
    cb_push_back(CB_MSK, 4);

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

    if (wid == WID_IDLE) {
        return;
    }

    BState st;
    const uint32_t h0x = wx[WID_HUB0], h0y = wy[WID_HUB0];
    const uint32_t h1x = wx[WID_HUB1], h1y = wy[WID_HUB1];
    const uint32_t ctx_hub_wid[3] = {WID_HUB0, WID_HUB1, WID_HUB2};
    const auto acc_kv = dram(C_KV_ALL, T8);
    const auto acc_vv = dram(C_VV_ALL, T8);
    const auto acc_kac = dram(C_KAC_ALL, T8);
    const auto acc_vac = dram(C_VAC_ALL, T8);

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
                cb_repoint(CB_MR, B + B_NOISE, A_MT, T32);
                cb_reserve_back(CB_MR, A_MT);
                const uint32_t nd = get_write_ptr(CB_MR);
                for (uint32_t r = 0; r < A_MT; ++r) rdp(C_NOISE, T32, r, nd + r * T32);
            }
            copy_vec64_to_row0(VEC_L1 + VS_ENC_B * 64, B + B_S16);
            noc_async_read_barrier();
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
            if (wid == 0 && s == 0) cb_push_back(CB_MR, A_MT);
            cb_push_back(CB_W16, 1);
            cb_push_back(CB_S16, 1);

            if (wid == 0) {
                cb_point(CB_O16, B + B_O16, A_MT, T16);
                cb_wait_front(CB_O16, A_MT);
                invalidate_l1_cache();
                asm volatile("" ::: "memory");
                const uint32_t src_xt = get_read_ptr(CB_O16);
                const volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_xt);
                volatile tt_l1_ptr uint32_t* dp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ACT_BASE);
                for (uint32_t i = 0; i < (A_MT * T16) >> 2; ++i) dp[i] = sp[i];
                asm volatile("fence" ::: "memory");
                ++st.xt_rdy;
                mcast_round(r_b0_from0, src_xt, ACT_BASE, A_MT * T16, S_SRC_BC, S_XT_RDY, st.xt_rdy);
                cb_pop_front(CB_O16, A_MT);
            } else {
                ++st.xt_rdy;
                wait_ge(S_XT_RDY, st.xt_rdy);
            }
            cb_repoint(CB_ACT, ACT_BASE, A_MT, T16);
            cb_reserve_back(CB_ACT, A_MT);
            cb_push_back(CB_ACT, A_MT);
            wait_pop_o32(B + B_O32);
        }

        // ---- 30 ActionExpert layers ----
        for (uint32_t l = 0; l < A_L; ++l) {
            const uint32_t v_l = VEC_L1 + l * VS_PER_L * 64;
            const uint32_t sm_l = SM_L1 + l * 6 * 64;

            // 1. A_NORM (norm1 + mod_msa):
            //    Band 1 (wid 32..55) prefetches & distributes K_v[l] FOR FREE while Band 0/HUB0 run NORM1!
            //    Band 2 (wid 64..87) prefetches & distributes V_v[l] FOR FREE while Band 0/HUB0 run NORM1!
            if (wid >= 32 && wid < 32 + A_H) {
                const uint32_t h = wid - 32;
                const uint32_t kl1 = B + B_K;
                for (uint32_t kt = 0; kt < KV_VID; ++kt) {
                    const uint32_t kti = (kt + h) % KV_VID;
                    const uint32_t pg0 = (l * KV_VID + kti) * A_ATT + h * 4;
                    for (uint32_t d = 0; d < 4; ++d) {
                        const uint32_t di = (d + (h & 3u)) & 3u;
                        noc_async_read_page(pg0 + di, acc_kv, kl1 + (kti * 4 + di) * T8);
                    }
                }
                noc_async_read_barrier();
                if (l > 0) {
                    // On l > 0, A_ENC did not run so Band 0's B_K is 100% free during NORM1!
                    const uint32_t p0 = h, p2 = 64 + h;
                    noc_async_write(kl1, get_noc_addr(wx[p0], wy[p0], kl1), KV_VID * 4 * T8);
                    noc_async_write(kl1, get_noc_addr(wx[p2], wy[p2], kl1), KV_VID * 4 * T8);
                }
            } else if (wid >= 64 && wid < 64 + A_H) {
                const uint32_t h = wid - 64;
                const uint32_t vl1 = B + B_V;
                for (uint32_t kt = 0; kt < KV_VID; ++kt) {
                    const uint32_t kti = (kt + h) % KV_VID;
                    const uint32_t pg0 = (l * KV_VID + kti) * A_ATT + h * 4;
                    for (uint32_t d = 0; d < 4; ++d) {
                        const uint32_t di = (d + (h & 3u)) & 3u;
                        noc_async_read_page(pg0 + di, acc_vv, vl1 + (kti * 4 + di) * T8);
                    }
                }
                noc_async_read_barrier();
                const uint32_t p0 = h, p1 = 32 + h;
                noc_async_write(vl1, get_noc_addr(wx[p0], wy[p0], vl1), KV_VID * 4 * T8);
                noc_async_write(vl1, get_noc_addr(wx[p1], wy[p1], vl1), KV_VID * 4 * T8);
            }
            do_norm_brisc(st, wid, B, ACT_BASE, sm_l + 0 * 64, sm_l + 1 * 64, r_b0, r_top9, 96, wx, wy);

            // 2. A_SA_ALL: 72-core Q/K/V + 100% prefetched K_v/V_v + 1-row 23-tile bfp8 SDPA!
            {
                const uint32_t band = wid >> 5;
                const uint32_t h = wid & 31;
                if (wid < 96 && h < A_H) {
                    cb_repoint(CB_ACT8, ACT_BASE, A_MT * A_D, T8);
                    cb_reserve_back(CB_ACT8, A_MT * A_D);
                    cb_push_back(CB_ACT8, A_MT * A_D);

                    const uint32_t s16_n = (band < 2) ? 8 : 4;
                    cb_repoint(CB_S16, B + B_S16, s16_n, T16);
                    cb_reserve_back(CB_S16, s16_n);
                    for (uint32_t d = 0; d < 4; ++d) copy_vec64_to_row0(v_l + (VS_SA_QKV_B + d) * 64, B + B_S16 + d * T16);
                    if (band < 2) {
                        for (uint32_t d = 0; d < 4; ++d) copy_vec64_to_row0(v_l + (VS_SA_NW + d) * 64, B + B_S16 + (4 + d) * T16);
                    }
                    cb_push_back(CB_S16, s16_n);

                    if (band == 0) {
                        // Band 0 (Q core, r=0 SDPA): ZERO DRAM reads & ZERO 87 KB K_v copies!
                        cb_repoint(CB_K, B + B_K, KV_MIX * 4, T8);
                        cb_repoint(CB_V, B + B_V, KV_MIX * 4, T8);
                        cb_reserve_back(CB_K, KV_MIX * 4);
                        cb_reserve_back(CB_V, KV_MIX * 4);

                        // Send 384B transposed Q sum_sq -> HUB0 B_H_SAQ!
                        cb_point(CB_O32, B + B_O32, A_MT, T32);
                        cb_wait_front(CB_O32, A_MT);
                        const uint32_t sq_src = get_read_ptr(CB_O32);
                        for (uint32_t r = 0; r < A_MT; ++r) {
                            write_fp32_row0_to_row(sq_src + r * T32, h0x, h0y, B + B_H_SAQ + r * T32, h);
                        }
                        noc_async_write_barrier();
                        noc_semaphore_inc(get_noc_addr(h0x, h0y, s_addr(S_STAT)), 1);
                        cb_pop_front(CB_O32, A_MT);

                        // Wait Q rstd[0..2] from HUB0
                        cb_repoint(CB_MR, B + B_MR_Q, A_MT, T32);
                        cb_reserve_back(CB_MR, A_MT);
                        ++st.mr_q;
                        wait_ge(S_MR_Q, st.mr_q);
                        cb_push_back(CB_MR, A_MT);

                        // Wait Q[r=1..2] from TRISC -> send ONLY 8 KB Q[r] to Band 1 & Band 2!
                        const uint32_t p1 = 32 + h, p2 = 64 + h;
                        cb_point(CB_O16, B + B_O16, 8, T16);
                        cb_wait_front(CB_O16, 8);
                        const uint32_t q12_src = get_read_ptr(CB_O16);
                        noc_async_write(q12_src, get_noc_addr(wx[p1], wy[p1], B + B_Q), 4 * T16);
                        noc_async_write(q12_src + 4 * T16, get_noc_addr(wx[p2], wy[p2], B + B_Q), 4 * T16);
                        noc_async_write_barrier();
                        noc_semaphore_inc(get_noc_addr(wx[p1], wy[p1], s_addr(S_KV_ARR)), 1);
                        noc_semaphore_inc(get_noc_addr(wx[p2], wy[p2], s_addr(S_KV_ARR)), 1);
                        cb_pop_front(CB_O16, 8);

                        // Wait K_v+K_a (Band 1) & V_v+V_a (Band 2) -> run 1-row SDPA (r=0)!
                        st.kv_arr += 2;
                        wait_ge(S_KV_ARR, st.kv_arr);
                        cb_push_back(CB_K, KV_MIX * 4);
                        cb_push_back(CB_V, KV_MIX * 4);

                        const uint32_t chw = ctx_hub_wid[h >> 3];
                        cb_point(CB_O8, B + B_O16, 4, T8);
                        cb_wait_front(CB_O8, 4);
                        send_and_inc(
                            get_read_ptr(CB_O8), wx[chw], wy[chw],
                            ACT_BASE + (0 * 32 + (h & 7) * 4) * T8, 4 * T8, S_GATH);
                        cb_pop_front(CB_O8, 4);
                    } else if (band == 1) {
                        const uint32_t p0 = h, p2 = 64 + h;
                        if (l == 0) {
                            // On l == 0, A_ENC just finished before S_XN_RDY -> stream prefetched K_v[0] now!
                            const uint32_t kl1 = B + B_K;
                            noc_async_write(kl1, get_noc_addr(wx[p0], wy[p0], kl1), KV_VID * 4 * T8);
                            noc_async_write(kl1, get_noc_addr(wx[p2], wy[p2], kl1), KV_VID * 4 * T8);
                        }
                        // Band 1 (K core, r=1 SDPA): send 384B K sum_sq -> HUB1 B_H_SAQ!
                        cb_point(CB_O32, B + B_O32, A_MT, T32);
                        cb_wait_front(CB_O32, A_MT);
                        const uint32_t sq_src = get_read_ptr(CB_O32);
                        for (uint32_t r = 0; r < A_MT; ++r) {
                            write_fp32_row0_to_row(sq_src + r * T32, h1x, h1y, B + B_H_SAQ + r * T32, h);
                        }
                        noc_async_write_barrier();
                        noc_semaphore_inc(get_noc_addr(h1x, h1y, s_addr(S_STAT)), 1);
                        cb_pop_front(CB_O32, A_MT);

                        // Wait K rstd[0..2] from HUB1
                        cb_repoint(CB_MR, B + B_MR_K, A_MT, T32);
                        cb_reserve_back(CB_MR, A_MT);
                        ++st.mr_k;
                        wait_ge(S_MR_K, st.mr_k);
                        cb_push_back(CB_MR, A_MT);

                        // Wait K_a (12 bfp8t packed directly into B_K + 80*T8!) -> send to Band 0 & Band 2!
                        const uint32_t ka_l1 = B + B_K + KV_VID * 4 * T8;
                        cb_point(CB_O8, ka_l1, A_MT * 4, T8);
                        cb_wait_front(CB_O8, A_MT * 4);
                        noc_async_write(ka_l1, get_noc_addr(wx[p0], wy[p0], ka_l1), A_MT * 4 * T8);
                        noc_async_write(ka_l1, get_noc_addr(wx[p2], wy[p2], ka_l1), A_MT * 4 * T8);
                        noc_async_write_barrier();
                        noc_semaphore_inc(get_noc_addr(wx[p0], wy[p0], s_addr(S_KV_ARR)), 1);
                        noc_semaphore_inc(get_noc_addr(wx[p2], wy[p2], s_addr(S_KV_ARR)), 1);
                        cb_pop_front(CB_O8, A_MT * 4);

                        // Wait Q[r=1] (Band 0) & V_v+V_a (Band 2) -> run 1-row SDPA (r=1)!
                        st.kv_arr += 2;
                        wait_ge(S_KV_ARR, st.kv_arr);
                        cb_repoint(CB_Q, B + B_Q, 4, T16);
                        cb_repoint(CB_K, B + B_K, KV_MIX * 4, T8);
                        cb_repoint(CB_V, B + B_V, KV_MIX * 4, T8);
                        cb_reserve_back(CB_Q, 4);
                        cb_reserve_back(CB_K, KV_MIX * 4);
                        cb_reserve_back(CB_V, KV_MIX * 4);
                        cb_push_back(CB_Q, 4);
                        cb_push_back(CB_K, KV_MIX * 4);
                        cb_push_back(CB_V, KV_MIX * 4);

                        const uint32_t chw = ctx_hub_wid[h >> 3];
                        cb_point(CB_O8, B + B_O16, 4, T8);
                        cb_wait_front(CB_O8, 4);
                        send_and_inc(
                            get_read_ptr(CB_O8), wx[chw], wy[chw],
                            ACT_BASE + (1 * 32 + (h & 7) * 4) * T8, 4 * T8, S_GATH);
                        cb_pop_front(CB_O8, 4);
                    } else {
                        // Band 2 (V core, r=2 SDPA): V_v[l, h] was ALREADY read & sent during 1_NORM1!
                        const uint32_t vl1 = B + B_V;
                        const uint32_t p0 = h, p1 = 32 + h;
                        const uint32_t va_l1 = vl1 + KV_VID * 4 * T8;
                        cb_point(CB_O8, va_l1, A_MT * 4, T8);
                        cb_wait_front(CB_O8, A_MT * 4);
                        noc_async_write(va_l1, get_noc_addr(wx[p0], wy[p0], va_l1), A_MT * 4 * T8);
                        noc_async_write(va_l1, get_noc_addr(wx[p1], wy[p1], va_l1), A_MT * 4 * T8);
                        noc_async_write_barrier();
                        noc_semaphore_inc(get_noc_addr(wx[p0], wy[p0], s_addr(S_KV_ARR)), 1);
                        noc_semaphore_inc(get_noc_addr(wx[p1], wy[p1], s_addr(S_KV_ARR)), 1);
                        cb_pop_front(CB_O8, A_MT * 4);

                        // Wait Q[r=2] (Band 0) & K_v+K_a (Band 1) -> run 1-row SDPA (r=2)!
                        st.kv_arr += 2;
                        wait_ge(S_KV_ARR, st.kv_arr);
                        cb_repoint(CB_Q, B + B_Q, 4, T16);
                        cb_repoint(CB_K, B + B_K, KV_MIX * 4, T8);
                        cb_repoint(CB_V, B + B_V, KV_MIX * 4, T8);
                        cb_reserve_back(CB_Q, 4);
                        cb_reserve_back(CB_K, KV_MIX * 4);
                        cb_reserve_back(CB_V, KV_MIX * 4);
                        cb_push_back(CB_Q, 4);
                        cb_push_back(CB_K, KV_MIX * 4);
                        cb_push_back(CB_V, KV_MIX * 4);

                        const uint32_t chw = ctx_hub_wid[h >> 3];
                        cb_point(CB_O8, B + B_O16, 4, T8);
                        cb_wait_front(CB_O8, 4);
                        send_and_inc(
                            get_read_ptr(CB_O8), wx[chw], wy[chw],
                            ACT_BASE + (2 * 32 + (h & 7) * 4) * T8, 4 * T8, S_GATH);
                        cb_pop_front(CB_O8, 4);
                    }
                } else if (is_hub0 || is_hub1) {
                    cb_repoint(CB_STAT, B + B_H_SAQ, A_MT, T32);
                    cb_reserve_back(CB_STAT, A_MT);
                    st.stat += A_H;
                    wait_ge(S_STAT, st.stat);
                    cb_push_back(CB_STAT, A_MT);

                    cb_point(CB_O32, B + B_H_O32, A_MT, T32);
                    cb_wait_front(CB_O32, A_MT);
                    if (is_hub0) {
                        ++st.mr_q;
                        mcast_round(r_b0, get_read_ptr(CB_O32), B + B_MR_Q, A_MT * T32, S_SRC_MR, S_MR_Q, st.mr_q);
                    } else {
                        ++st.mr_k;
                        mcast_round(r_b1, get_read_ptr(CB_O32), B + B_MR_K, A_MT * T32, S_SRC_MR, S_MR_K, st.mr_k);
                    }
                    cb_pop_front(CB_O32, A_MT);

                    // Wait 8 heads x 3 rows = 24 senders -> linked mcast 102 KB bfp8 CTX -> our disjoint Band!
                    st.gath += 24;
                    wait_ge(S_GATH, st.gath);
                    ++st.act_rdy;
                    mcast_round(is_hub0 ? r_b0 : r_b1, ACT_BASE, ACT_BASE, A_MT * 32 * T8, S_SRC_BC, S_ACT_RDY, st.act_rdy);
                } else if (is_hub2) {
                    st.gath += 24;
                    wait_ge(S_GATH, st.gath);
                    ++st.act_rdy;
                    mcast_round(r_b2, ACT_BASE, ACT_BASE, A_MT * 32 * T8, S_SRC_BC, S_ACT_RDY, st.act_rdy);
                }

                if (wid < 96) {
                    if (band == 0 && h >= A_H) ++st.mr_q;
                    if (band == 1 && h >= A_H) ++st.mr_k;
                    ++st.act_rdy;
                    wait_ge(S_ACT_RDY, st.act_rdy);
                }
            }

            // 3. A_O_PROJ (self_attn.o, 96 cores = 3 disjoint bands, gated)
            do_oproj_brisc(st, wid, 96, 2, 32, true, B, ACT_BASE, v_l + VS_SA_O_B * 64, sm_l + 2 * 64, wx, wy);

            // 4. A_NORM (norm2 affine):
            //    Band 1 (wid 32..55) prefetches & distributes K_ac[l] FOR FREE during NORM2!
            //    Band 2 (wid 64..87) prefetches & distributes V_ac[l] FOR FREE during NORM2!
            if (wid >= 32 && wid < 32 + A_H) {
                const uint32_t hs = wid - 32;
                const uint32_t kl1 = B + B_K;
                for (uint32_t kt = 0; kt < KV_CTX; ++kt) {
                    const uint32_t kti = (kt + hs) % KV_CTX;
                    const uint32_t pg0 = (l * KV_CTX + kti) * A_ATT + hs * 4;
                    for (uint32_t j = 0; j < 4; ++j) {
                        const uint32_t ji = (j + (hs & 3u)) & 3u;
                        noc_async_read_page(pg0 + ji, acc_kac, kl1 + (kti * 4 + ji) * T8);
                    }
                }
                noc_async_read_barrier();
                const uint32_t p0 = hs, p2 = 64 + hs;
                noc_async_write(kl1, get_noc_addr(wx[p0], wy[p0], kl1), KV_CTX * 4 * T8);
                noc_async_write(kl1, get_noc_addr(wx[p2], wy[p2], kl1), KV_CTX * 4 * T8);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(wx[p0], wy[p0], s_addr(S_KV_ARR)), 1);
                noc_semaphore_inc(get_noc_addr(wx[p2], wy[p2], s_addr(S_KV_ARR)), 1);
            } else if (wid >= 64 && wid < 64 + A_H) {
                const uint32_t hs = wid - 64;
                const uint32_t vl1 = B + B_V;
                for (uint32_t kt = 0; kt < KV_CTX; ++kt) {
                    const uint32_t kti = (kt + hs) % KV_CTX;
                    const uint32_t pg0 = (l * KV_CTX + kti) * A_ATT + hs * 4;
                    for (uint32_t j = 0; j < 4; ++j) {
                        const uint32_t ji = (j + (hs & 3u)) & 3u;
                        noc_async_read_page(pg0 + ji, acc_vac, vl1 + (kti * 4 + ji) * T8);
                    }
                }
                noc_async_read_barrier();
                const uint32_t p0 = hs, p1 = 32 + hs;
                noc_async_write(vl1, get_noc_addr(wx[p0], wy[p0], vl1), KV_CTX * 4 * T8);
                noc_async_write(vl1, get_noc_addr(wx[p1], wy[p1], vl1), KV_CTX * 4 * T8);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(wx[p0], wy[p0], s_addr(S_KV_ARR)), 1);
                noc_semaphore_inc(get_noc_addr(wx[p1], wy[p1], s_addr(S_KV_ARR)), 1);
            }
            do_norm_brisc(st, wid, B, ACT_BASE, v_l + VS_N2_W * 64, v_l + VS_N2_B * 64, r_b0, r_top9, 96, wx, wy);

            // 5. A_CA_ALL: 96-core cross_attn.q + 100% prefetched K_ac/V_ac + 72-core 1-row 5-tile bfp8 SDPA!
            if (wid < 96) {
                const uint32_t h_q = wid % A_H;
                const uint32_t d_q = wid / A_H;
                cb_repoint(CB_ACT8, ACT_BASE, A_MT * A_D, T8);
                cb_reserve_back(CB_ACT8, A_MT * A_D);
                cb_push_back(CB_ACT8, A_MT * A_D);

                const uint32_t s16_n = (d_q == 0) ? 5 : 1;
                cb_repoint(CB_S16, B + B_S16, s16_n, T16);
                cb_reserve_back(CB_S16, s16_n);
                copy_vec64_to_row0(v_l + VS_CA_Q_B * 64, B + B_S16);
                if (d_q == 0) {
                    for (uint32_t j = 0; j < 4; ++j) {
                        copy_vec64_to_row0(v_l + (VS_CA_NQ + j) * 64, B + B_S16 + (1 + j) * T16);
                    }
                }
                cb_push_back(CB_S16, s16_n);

                if (d_q > 0) {
                    cb_point(CB_O16, B + B_O16, A_MT, T16);
                    cb_point(CB_O32, B + B_O32, A_MT, T32);
                    cb_wait_front(CB_O16, A_MT);
                    cb_wait_front(CB_O32, A_MT);
                    const uint32_t hx = wx[h_q], hy = wy[h_q];
                    noc_async_write(get_read_ptr(CB_O16), get_noc_addr(hx, hy, B + B_Q_PEER + (d_q - 1) * A_MT * T16), A_MT * T16);
                    noc_async_write(get_read_ptr(CB_O32), get_noc_addr(hx, hy, B + B_CA_SQP + (d_q - 1) * A_MT * T32), A_MT * T32);
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(hx, hy, s_addr(S_CAQ_ARR)), 1);
                    cb_pop_front(CB_O16, A_MT);
                    cb_pop_front(CB_O32, A_MT);

                    const uint32_t band = wid >> 5;
                    const uint32_t hs = wid & 31;
                    if ((band == 1 || band == 2) && hs < A_H) {
                        // Band 1 waits Q[r=1]+V_ac; Band 2 waits Q[r=2]+K_ac (BOTH KV already prefetched during NORM2!)
                        st.kv_arr += 2;
                        wait_ge(S_KV_ARR, st.kv_arr);
                        cb_repoint(CB_Q, B + B_Q, 4, T16);
                        cb_repoint(CB_K, B + B_K, KV_CTX * 4, T8);
                        cb_repoint(CB_V, B + B_V, KV_CTX * 4, T8);
                        cb_reserve_back(CB_Q, 4);
                        cb_reserve_back(CB_K, KV_CTX * 4);
                        cb_reserve_back(CB_V, KV_CTX * 4);
                        cb_push_back(CB_Q, 4);
                        cb_push_back(CB_K, KV_CTX * 4);
                        cb_push_back(CB_V, KV_CTX * 4);

                        const uint32_t chw = ctx_hub_wid[hs >> 3];
                        cb_point(CB_O8, B + B_O16, 4, T8);
                        cb_wait_front(CB_O8, 4);
                        send_and_inc(
                            get_read_ptr(CB_O8), wx[chw], wy[chw],
                            ACT_BASE + (band * 32 + (hs & 7) * 4) * T8, 4 * T8, S_GATH);
                        cb_pop_front(CB_O8, 4);
                    }
                } else {
                    // Band 0 (wid = h_q < 24, r=0 CA SDPA): ZERO DRAM reads & ZERO K_ac copies!
                    cb_repoint(CB_K, B + B_K, KV_CTX * 4, T8);
                    cb_repoint(CB_V, B + B_V, KV_CTX * 4, T8);
                    cb_reserve_back(CB_K, KV_CTX * 4);
                    cb_reserve_back(CB_V, KV_CTX * 4);

                    cb_repoint(CB_Q_PEER, B + B_Q_PEER, 3 * A_MT, T16);
                    cb_repoint(CB_STAT, B + B_CA_SQP, 3 * A_MT, T32);
                    cb_reserve_back(CB_Q_PEER, 3 * A_MT);
                    cb_reserve_back(CB_STAT, 3 * A_MT);
                    st.caq_arr += 3;
                    wait_ge(S_CAQ_ARR, st.caq_arr);
                    cb_push_back(CB_Q_PEER, 3 * A_MT);
                    cb_push_back(CB_STAT, 3 * A_MT);

                    // Send 384B transposed sum_sq[0..2] -> row `h_q` of HUB0 B_H_CAQ[0..2]!
                    cb_point(CB_O32, B + B_O32, A_MT, T32);
                    cb_wait_front(CB_O32, A_MT);
                    const uint32_t sq_src = get_read_ptr(CB_O32);
                    for (uint32_t r = 0; r < A_MT; ++r) {
                        write_fp32_row0_to_row(sq_src + r * T32, h0x, h0y, B + B_H_CAQ + r * T32, h_q);
                    }
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(h0x, h0y, s_addr(S_STAT)), 1);
                    cb_pop_front(CB_O32, A_MT);

                    cb_repoint(CB_MR, B + B_MR_Q, A_MT, T32);
                    cb_reserve_back(CB_MR, A_MT);
                    ++st.mr_q;
                    wait_ge(S_MR_Q, st.mr_q);
                    cb_push_back(CB_MR, A_MT);

                    // Send ONLY 8 KB Q[r=1..2] to Band 1 & Band 2!
                    const uint32_t p1 = 32 + h_q, p2 = 64 + h_q;
                    cb_point(CB_O16, B + B_O16, 8, T16);
                    cb_wait_front(CB_O16, 8);
                    const uint32_t q12_src = get_read_ptr(CB_O16);
                    noc_async_write(q12_src, get_noc_addr(wx[p1], wy[p1], B + B_Q), 4 * T16);
                    noc_async_write(q12_src + 4 * T16, get_noc_addr(wx[p2], wy[p2], B + B_Q), 4 * T16);
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(wx[p1], wy[p1], s_addr(S_KV_ARR)), 1);
                    noc_semaphore_inc(get_noc_addr(wx[p2], wy[p2], s_addr(S_KV_ARR)), 1);
                    cb_pop_front(CB_O16, 8);

                    // Wait K_ac (Band 1) & V_ac (Band 2) -> ALREADY READY! Run 1-row CA SDPA (r=0)!
                    st.kv_arr += 2;
                    wait_ge(S_KV_ARR, st.kv_arr);
                    cb_push_back(CB_K, KV_CTX * 4);
                    cb_push_back(CB_V, KV_CTX * 4);

                    const uint32_t chw = ctx_hub_wid[h_q >> 3];
                    cb_point(CB_O8, B + B_O16, 4, T8);
                    cb_wait_front(CB_O8, 4);
                    send_and_inc(
                        get_read_ptr(CB_O8), wx[chw], wy[chw],
                        ACT_BASE + (0 * 32 + (h_q & 7) * 4) * T8, 4 * T8, S_GATH);
                    cb_pop_front(CB_O8, 4);
                }
            } else if (is_hub0) {
                cb_repoint(CB_STAT, B + B_H_CAQ, A_MT, T32);
                cb_reserve_back(CB_STAT, A_MT);
                st.stat += A_H;
                wait_ge(S_STAT, st.stat);
                cb_push_back(CB_STAT, A_MT);

                cb_point(CB_O32, B + B_H_O32, A_MT, T32);
                cb_wait_front(CB_O32, A_MT);
                ++st.mr_q;
                mcast_round(r_b0, get_read_ptr(CB_O32), B + B_MR_Q, A_MT * T32, S_SRC_MR, S_MR_Q, st.mr_q);
                cb_pop_front(CB_O32, A_MT);

                st.gath += 24;
                wait_ge(S_GATH, st.gath);
                ++st.act_rdy;
                mcast_round(r_b0, ACT_BASE, ACT_BASE, A_MT * 32 * T8, S_SRC_BC, S_ACT_RDY, st.act_rdy);
            } else if (is_hub1) {
                st.gath += 24;
                wait_ge(S_GATH, st.gath);
                ++st.act_rdy;
                mcast_round(r_b1, ACT_BASE, ACT_BASE, A_MT * 32 * T8, S_SRC_BC, S_ACT_RDY, st.act_rdy);
            } else if (is_hub2) {
                st.gath += 24;
                wait_ge(S_GATH, st.gath);
                ++st.act_rdy;
                mcast_round(r_b2, ACT_BASE, ACT_BASE, A_MT * 32 * T8, S_SRC_BC, S_ACT_RDY, st.act_rdy);
            }
            if (wid < 96) {
                if (wid >= A_H && wid < A_D) ++st.mr_q;
                ++st.act_rdy;
                wait_ge(S_ACT_RDY, st.act_rdy);
            }

            // 6. A_O_PROJ (cross_attn.o, 96 cores = 3 disjoint bands, ungated)
            do_oproj_brisc(st, wid, 96, 2, 32, false, B, ACT_BASE, v_l + VS_CA_O_B * 64, 0, wx, wy);

            // 7. A_NORM (norm3 + mod_mlp -> only Bands 0 & 1 need XN -> r_b01!)
            do_norm_brisc(st, wid, B, ACT_BASE, sm_l + 3 * 64, sm_l + 4 * 64, r_b0, r_b01, 64, wx, wy);

            // 8. A_FF0 (64 cores in Bands 0 & 1 -> 2 DISJOINT linked bfp8 H [192t = 204 KB] mcasts!)
            if (wid < 64) {
                cb_repoint(CB_ACT8, ACT_BASE, A_MT * A_D, T8);
                cb_reserve_back(CB_ACT8, A_MT * A_D);
                cb_push_back(CB_ACT8, A_MT * A_D);

                cb_repoint(CB_S16, B + B_S16, 2, T16);
                cb_reserve_back(CB_S16, 2);
                copy_vec64_to_row0(v_l + (VS_FF0_B + 0) * 64, B + B_S16);
                copy_vec64_to_row0(v_l + (VS_FF0_B + 1) * 64, B + B_S16 + T16);
                cb_push_back(CB_S16, 2);

                const bool is_b1 = (wid >= A_D);
                const uint32_t fh_x = is_b1 ? h1x : h0x;
                const uint32_t fh_y = is_b1 ? h1y : h0y;
                const uint32_t lslot = wid & 31;
                cb_point(CB_O8, B + B_O16, A_MT * 2, T8);
                cb_wait_front(CB_O8, A_MT * 2);
                const uint32_t out_rd = get_read_ptr(CB_O8);
                for (uint32_t r = 0; r < A_MT; ++r) {
                    noc_async_write(
                        out_rd + r * 2 * T8,
                        get_noc_addr(fh_x, fh_y, ACT_BASE + (r * 64 + lslot * 2) * T8),
                        2 * T8);
                }
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(fh_x, fh_y, s_addr(S_GATH)), 1);
                cb_pop_front(CB_O8, A_MT * 2);

                ++st.h_rdy;
                wait_ge(S_H_RDY, st.h_rdy);
            } else if (is_hub0 || is_hub1) {
                st.gath += A_D;
                wait_ge(S_GATH, st.gath);
                ++st.h_rdy;
                mcast_round(is_hub0 ? r_b0 : r_b1, ACT_BASE, ACT_BASE, A_MT * 64 * T8, S_SRC_BC, S_H_RDY, st.h_rdy);
            }

            // 9. A_FF2 (64 cores in Bands 0 & 1, bias + gate_mlp -> CB_XRES!)
            do_oproj_brisc(st, wid, 64, 1, 64, true, B, ACT_BASE, v_l + VS_FF2_B * 64, sm_l + 5 * 64, wx, wy);
        }  // end 30 layers

        // ---- Step op final: A_HEAD ----
        if (wid < A_D) {
            cb_point(CB_O16, B + B_O16, A_MT, T16);
            cb_wait_front(CB_O16, A_MT);
            const uint32_t rd = get_read_ptr(CB_O16);
            for (uint32_t r = 0; r < A_MT; ++r) {
                noc_async_write(rd + r * T16, get_noc_addr(wx[0], wy[0], ACT_BASE + (r * A_D + wid) * T16), T16);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(wx[0], wy[0], s_addr(S_GATH)), 1);
            cb_pop_front(CB_O16, A_MT);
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
            cb_repoint(CB_ACT, ACT_BASE, A_MT * A_D, T16);
            cb_reserve_back(CB_ACT, A_MT * A_D);
            cb_push_back(CB_ACT, A_MT * A_D);

            cb_point(CB_O32, B + B_O32, A_MT, T32);
            cb_wait_front(CB_O32, A_MT);
            if (s + 1 == num_steps) {
                const uint32_t rd = get_read_ptr(CB_O32);
                const auto acc_out = dram(C_OUT, T32);
                for (uint32_t r = 0; r < A_MT; ++r) {
                    noc_async_write_page(r, acc_out, rd + r * T32);
                }
                noc_async_write_barrier();
            }
            cb_pop_front(CB_O32, A_MT);
        }
    }  // end num_steps
    noc_async_write_barrier();
}
