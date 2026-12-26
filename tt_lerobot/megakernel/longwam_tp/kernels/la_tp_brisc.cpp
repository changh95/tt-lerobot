// SPDX-License-Identifier: Apache-2.0
//
// Stage 4 (LW_ACTION_LOOP_TP) BRISC (NoC 1) — Multi-Chip TP (TP=2 & TP=4):
//   - Direct HUB0=Sender0 & HUB1=Sender1 (ZERO HUB<->Sender hops on TP=2!)
//   - Lightweight 192 KB bf16 L1-to-L1 AllReduce + 1-Sync Hub RMS-Stat Exchange via CST_E0/E1/E2!
//   - FORCE_INLINE hot helpers matching 1-chip speed!
#include "api/dataflow/dataflow_api.h"
#include "la_tp_defs.hpp"
#include "lw_tp_fabric.hpp"

using namespace lw;
using namespace la_tp;

namespace {

constexpr uint32_t MY_COORD = get_compile_time_arg_val(CT_MY_COORD);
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
FORCE_INLINE void inc_w(uint32_t x, uint32_t y, uint32_t w, uint32_t n = 1) {
    noc_semaphore_inc(get_noc_addr(x, y, s_addr(w)), n);
}
FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    while (s_read(w) < v) {}
}

struct Rect { uint32_t x0, y0, x1, y1, n; };

LW_OS Rect make_row_rect(uint32_t gx0, uint32_t gx1, const uint32_t* nocy, uint32_t r0, uint32_t r1, bool self_in = false) {
    const uint32_t ya = nocy[r0], yb = nocy[r1];
    const uint32_t nrows = r1 - r0 + 1u;
    return {gx0, (ya < yb) ? ya : yb, gx1, (ya < yb) ? yb : ya, nrows * NCOL - (self_in ? 1u : 0u)};
}

FORCE_INLINE void mcast_round(
    const Rect& r, uint32_t src, uint32_t dst, uint32_t bytes,
    uint32_t src_w, uint32_t flg_w, uint32_t val) {
    if (bytes) noc_async_write_multicast(src, mcast_addr(r.x0, r.y0, r.x1, r.y1, dst), bytes, r.n, true);
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(r.x0, r.y0, r.x1, r.y1, s_addr(flg_w)), r.n);
    noc_async_writes_flushed();
}

LW_OS void send_and_inc(uint32_t src_l1, uint32_t nx, uint32_t ny, uint32_t dst_l1, uint32_t bytes, uint32_t sem_w) {
    noc_async_write(src_l1, get_noc_addr(nx, ny, dst_l1), bytes);
    noc_async_write_barrier();
    inc_w(nx, ny, sem_w);
}

FORCE_INLINE void write_fp32_row0_to_row(uint32_t src_tile, uint32_t hx, uint32_t hy, uint32_t dst_tile, uint32_t row_idx) {
    const uint32_t f_lo = (row_idx >= 16) ? 2 : 0;
    const uint32_t rr = row_idx & 15;
    noc_async_write(src_tile + 0, get_noc_addr(hx, hy, dst_tile + f_lo * 1024 + rr * 64), 64);
    noc_async_write(src_tile + 1024, get_noc_addr(hx, hy, dst_tile + (f_lo + 1) * 1024 + rr * 64), 64);
}

FORCE_INLINE void copy_fp32_row0_to_row_local(uint32_t src_tile, uint32_t dst_tile, uint32_t dr) {
    const volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_tile);
    const volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_tile + 1024u);
    volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + dr * 64u);
    volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + 1024u + dr * 64u);
    for (uint32_t i = 0; i < 16u; ++i) d0[i] = s0[i];
    for (uint32_t i = 0; i < 16u; ++i) d1[i] = s1[i];
}

FORCE_INLINE void cb_repoint(uint32_t cb, uint32_t addr, uint32_t pages, uint32_t page_bytes) {
    while (cb_free(cb) < get_local_cb_interface(cb).fifo_num_pages) {}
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
    uint32_t stat = 0, mr_q = 0, mr_k = 0, kv_arr = 0, caq_arr = 0;
    uint32_t part = 0, gath = 0, xn_rdy = 0, xn01_rdy = 0, act_rdy = 0, h_rdy = 0, xt_rdy = 0;
    uint32_t ar_seq = 0, ar_done = 0, stat_seq = 0, tp_stat_rdy = 0;
};

LW_OS void wait_pop_o32(uint32_t addr) {
    cb_point(CB_O32, addr, 1, T32);
    cb_wait_front(CB_O32, 1);
    cb_pop_front(CB_O32, 1);
}

LW_NOINL void prefetch_kv_brisc(
    uint32_t c_arg, uint32_t l, uint32_t h, uint32_t kv_mt, uint32_t dst_l1,
    uint32_t p_a, uint32_t p_b, bool do_send, bool do_inc, const uint8_t* wx, const uint8_t* wy) {
    const auto acc = dram(c_arg, T8);
    for (uint32_t kt = 0; kt < kv_mt; ++kt) {
        const uint32_t kti = (kt + h) % kv_mt;
        const uint32_t pg0 = (l * kv_mt + kti) * ATT_TP + h * 4u;
        for (uint32_t d = 0; d < 4u; ++d) {
            const uint32_t di = (d + (h & 3u)) & 3u;
            noc_async_read_page(pg0 + di, acc, dst_l1 + (kti * 4u + di) * T8);
        }
    }
    noc_async_read_barrier();
    if (do_send) {
        const uint32_t bytes = kv_mt * 4u * T8;
        noc_async_write(dst_l1, get_noc_addr(wx[p_a], wy[p_a], dst_l1), bytes);
        noc_async_write(dst_l1, get_noc_addr(wx[p_b], wy[p_b], dst_l1), bytes);
        if (do_inc) {
            noc_async_write_barrier();
            inc_w(wx[p_a], wy[p_a], S_KV_ARR);
            inc_w(wx[p_b], wy[p_b], S_KV_ARR);
        }
    }
}

LW_NOINL void finish_sdpa_send_ctx(
    uint32_t band, uint32_t h, uint32_t kv_mt, uint32_t B, uint32_t ACT_BASE,
    const uint32_t* ctx_hub_wid, const uint8_t* wx, const uint8_t* wy, bool push_q) {
    if (push_q) {
        cb_repoint(CB_Q, B + B_Q, 4, T16);
        cb_reserve_back(CB_Q, 4);
        cb_push_back(CB_Q, 4);
    }
    cb_repoint(CB_K, B + B_K, kv_mt * 4u, T8);
    cb_repoint(CB_V, B + B_V, kv_mt * 4u, T8);
    cb_reserve_back(CB_K, kv_mt * 4u); cb_reserve_back(CB_V, kv_mt * 4u);
    cb_push_back(CB_K, kv_mt * 4u); cb_push_back(CB_V, kv_mt * 4u);

    const uint32_t chw = ctx_hub_wid[h / H_PER_HUB];
    const uint32_t lh = h % H_PER_HUB;
    cb_point(CB_O8, B + B_O16, 4, T8);
    cb_wait_front(CB_O8, 4);
    send_and_inc(
        get_read_ptr(CB_O8), wx[chw], wy[chw],
        ACT_BASE + (band * K_SLICE_O + lh * 4u) * T8, 4u * T8, S_GATH);
    cb_pop_front(CB_O8, 4);
}

// Direct HUB0/HUB1 exact full-width RMSNorm(3072) exchange (ZERO HUB<->Sender hops & ZERO 3rd TRISC round-trip!)
LW_NOINL void do_hub_rms_tp_direct(
    BState& st, bool is_hub0, uint32_t stat_off, uint32_t n_senders, uint32_t B,
    const Rect& r_dst, const uint8_t* wx, const uint8_t* wy, lw_tp_fab::LwBriscFabState& fab_st) {
    ++st.stat_seq;
    const uint32_t stat_slot = st.stat_seq & 1u;
    const uint32_t my_w = is_hub0 ? WID_HUB0 : WID_HUB1;
    const uint32_t cw = is_hub0 ? lw_tp_fab::FT_STAT_Q_CNT : lw_tp_fab::FT_STAT_K_CNT;
    const uint32_t bw = is_hub0 ? lw_tp_fab::FT_STAT_Q_BASE : lw_tp_fab::FT_STAT_K_BASE;

    // 1. Reduce local workers' sum_sq -> B_H_O32[0..2] -> pack rows 0..2 into B_H_STAT_LOC
    cb_repoint(CB_STAT, B + stat_off, A_MT, T32);
    cb_reserve_back(CB_STAT, A_MT);
    st.stat += n_senders;
    wait_ge(S_STAT, st.stat);
    cb_push_back(CB_STAT, A_MT);

    cb_point(CB_O32, B + B_H_O32, A_MT, T32);
    cb_wait_front(CB_O32, A_MT);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    const uint32_t lo32 = get_read_ptr(CB_O32);
    for (uint32_t r = 0; r < A_MT; ++r) copy_fp32_row0_to_row_local(lo32 + r * T32, B + B_H_STAT_LOC, r);
    asm volatile("fence" ::: "memory");
    cb_pop_front(CB_O32, A_MT);

    // 2. Direct Fabric exchange right from HUB0/HUB1 (and SENDER2/3 on TP=4)!
    if constexpr (TP_SIZE == 4u) {
        const uint32_t sw = is_hub0 ? WID_SENDER2 : WID_SENDER3;
        noc_async_write(B + B_H_STAT_LOC, get_noc_addr(wx[sw], wy[sw], B + SENDER_STAT_OFF), STAT_PKT_BYTES);
        noc_async_write_barrier();
        inc_w(wx[sw], wy[sw], S_TP_STAT_SEND);
    }
    lw_tp_fab::lw_stat_brisc_exchange(
        fab_st, B + B_H_STAT_LOC, wx[my_w], wy[my_w],
        B + B_H_STAT_PEER + stat_slot * (TP_SIZE - 1u) * T32,
        STAT_PKT_BYTES, cw, bw);
    if constexpr (TP_SIZE == 4u) {
        ++st.tp_stat_rdy;
        wait_ge(S_TP_STAT_RDY, st.tp_stat_rdy);
    }

    // 3. Push local (CB_PART=UnpackToDestFp32!) + peer stats (CB_MR) -> 1-sync rstd + CST_E0/E1/E2 expansion!
    cb_repoint(CB_PART, B + B_H_STAT_LOC, 1, T32);
    cb_repoint(CB_MR, B + B_H_STAT_PEER + stat_slot * (TP_SIZE - 1u) * T32, TP_SIZE - 1u, T32);
    cb_reserve_back(CB_PART, 1); cb_reserve_back(CB_MR, TP_SIZE - 1u);
    cb_push_back(CB_PART, 1); cb_push_back(CB_MR, TP_SIZE - 1u);

    cb_point(CB_O32, B + B_H_O32, A_MT, T32);
    cb_wait_front(CB_O32, A_MT);
    if (is_hub0) {
        ++st.mr_q;
        mcast_round(r_dst, get_read_ptr(CB_O32), B + B_MR_Q, A_MT * T32, S_SRC_MR, S_MR_Q, st.mr_q);
    } else {
        ++st.mr_k;
        mcast_round(r_dst, get_read_ptr(CB_O32), B + B_MR_K, A_MT * T32, S_SRC_MR, S_MR_K, st.mr_k);
    }
    cb_pop_front(CB_O32, A_MT);
}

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

        cb_point(CB_O32, B + B_O32, A_MT * 2, T32);
        cb_wait_front(CB_O32, A_MT * 2);
        const uint32_t src = get_read_ptr(CB_O32);
        for (uint32_t i = 0; i < A_MT * 2; ++i) write_fp32_row0_to_row(src + i * T32, h0x, h0y, B + B_H_NORM + i * T32, wid);
        noc_async_write_barrier();
        inc_w(h0x, h0y, S_STAT);
        cb_pop_front(CB_O32, A_MT * 2);

        cb_repoint(CB_MR, B + B_MR_Q, A_MT * 2, T32);
        cb_reserve_back(CB_MR, A_MT * 2);
        ++st.mr_q;
        wait_ge(S_MR_Q, st.mr_q);
        cb_push_back(CB_MR, A_MT * 2);

        cb_point(CB_O8, B + B_O16, A_MT, T8);
        cb_wait_front(CB_O8, A_MT);
        const uint32_t rd = get_read_ptr(CB_O8);
        for (uint32_t r = 0; r < A_MT; ++r)
            noc_async_write(rd + r * T8, get_noc_addr(h0x, h0y, ACT_BASE + (r * A_D + wid) * T8), T8);
        noc_async_write_barrier();
        inc_w(h0x, h0y, S_GATH);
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
        if (max_xn_wid == 96) { ++st.xn_rdy; wait_ge(S_XN_RDY, st.xn_rdy); }
        else                  { ++st.xn01_rdy; wait_ge(S_XN01_RDY, st.xn01_rdy); }
    }
}

// Row-Parallel O_PROJ / FF2 with Direct HUB0/HUB1 192 KB bf16 Fabric AllReduce!
LW_NOINL void do_oproj_tp_brisc(
    BState& st, uint32_t wid, uint32_t max_wid, uint32_t n_peers, uint32_t k_slice,
    bool gated, uint32_t B, uint32_t ACT_BASE, uint32_t AR_BASE,
    uint32_t bias_ptr, uint32_t gate_ptr, const Rect& r_b0,
    const uint8_t* wx, const uint8_t* wy, lw_tp_fab::LwBriscFabState& fab_st) {
    ++st.ar_seq;
    const uint32_t ar_slot = st.ar_seq & 1u;

    if (wid < max_wid) {
        const uint32_t kg = wid / A_D;
        const uint32_t n = wid - kg * A_D;
        cb_repoint(CB_ACT8, ACT_BASE, A_MT * k_slice, T8);
        cb_reserve_back(CB_ACT8, A_MT * k_slice);
        cb_push_back(CB_ACT8, A_MT * k_slice);

        if (kg == 0) {
            const uint32_t s16_n = gated ? 2u : 1u;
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

            // Wait chip-local partial P_c[0..2] in CB_AR -> signal HUB0 (0..15) or HUB1 (16..31) directly!
            const uint32_t ar_loc = ar_local_addr(AR_BASE);
            constexpr uint32_t AR_OUT_CB = ACT_AR_BFP8 ? CB_O8 : CB_O16;
            constexpr uint32_t AR_LOC_CB = ACT_AR_BFP8 ? CB_K : CB_W16;
            constexpr uint32_t AR_PEER_CB = ACT_AR_BFP8 ? CB_V : CB_Q_PEER;
            cb_point(AR_OUT_CB, ar_loc, A_MT, AR_TILE_B);
            cb_wait_front(AR_OUT_CB, A_MT);
            cb_pop_front(AR_OUT_CB, A_MT);
            const uint32_t hw = (wid < 16u) ? WID_HUB0 : WID_HUB1;
            inc_w(wx[hw], wy[hw], S_AR_LOCAL_RDY);
            if constexpr (TP_SIZE == 4u) {
                const uint32_t sw = (wid < 16u) ? WID_SENDER2 : WID_SENDER3;
                inc_w(wx[sw], wy[sw], S_AR_LOCAL_RDY);
            }

            // Wait HUB0 S_AR_GO -> push local (AR_LOC_CB) + peer partials (AR_PEER_CB)!
            wait_ge(S_AR_GO, st.ar_seq);
            cb_repoint(AR_LOC_CB, ar_loc, A_MT, AR_TILE_B);
            cb_repoint(AR_PEER_CB, ar_peer_addr(AR_BASE, ar_slot), (TP_SIZE - 1u) * A_MT, AR_TILE_B);
            cb_reserve_back(AR_LOC_CB, A_MT);
            cb_reserve_back(AR_PEER_CB, (TP_SIZE - 1u) * A_MT);
            cb_push_back(AR_LOC_CB, A_MT);
            cb_push_back(AR_PEER_CB, (TP_SIZE - 1u) * A_MT);

            wait_pop_o32(B + B_O32);
        } else {
            cb_point(CB_O32, B + B_O32, A_MT, T32);
            cb_wait_front(CB_O32, A_MT);
            send_and_inc(
                get_read_ptr(CB_O32), wx[n], wy[n],
                B + B_PART + (kg - 1u) * A_MT * T32, A_MT * T32, S_PART);
            cb_pop_front(CB_O32, A_MT);
        }
    } else if (wid == WID_HUB0 || wid == WID_HUB1) {
        lw_tp_fab::act_ar_brisc_send_and_wait_bf16(
            fab_st, ar_peer_addr(AR_BASE, ar_slot), AR_PEER_STRIDE,
            B + SENDER_STAGE_OFF, wx, wy, s_ptr(S_AR_PROD), s_ptr(S_AR_CONS));
        if (wid == WID_HUB1) {
            inc_w(wx[WID_HUB0], wy[WID_HUB0], S_AR_DONE);
        } else {
            st.ar_done += (N_SENDERS - 1u);
            wait_ge(S_AR_DONE, st.ar_done);
            mcast_round(r_b0, 0, 0, 0, S_SRC_AR, S_AR_GO, st.ar_seq);
        }
    }
}

#if LW_TP_SIZE == 4
// TP=4 extra -1 direction Row-9 senders (WID_SENDER2 / WID_SENDER3)
LW_OS void run_tp4_extra_sender_brisc(
    uint32_t sender_k, uint32_t num_steps, uint32_t B, uint32_t AR_BASE,
    const uint8_t* wx, const uint8_t* wy, lw_tp_fab::LwBriscFabState& fab_st) {
    const bool is_k2 = (sender_k == 2u);
    const uint32_t hx = wx[is_k2 ? WID_HUB0 : WID_HUB1];
    const uint32_t hy = wy[is_k2 ? WID_HUB0 : WID_HUB1];
    const uint32_t cw = is_k2 ? lw_tp_fab::FT_STAT_Q_CNT : lw_tp_fab::FT_STAT_K_CNT;
    const uint32_t bw = is_k2 ? lw_tp_fab::FT_STAT_Q_BASE : lw_tp_fab::FT_STAT_K_BASE;
    uint32_t ar_seq = 0u, stat_seq = 0u;
    auto do_ar = [&]() {
        ++ar_seq;
        lw_tp_fab::act_ar_brisc_send_and_wait_bf16(
            fab_st, ar_peer_addr(AR_BASE, ar_seq & 1u), AR_PEER_STRIDE,
            B + SENDER_STAGE_OFF, wx, wy, s_ptr(S_AR_PROD), s_ptr(S_AR_CONS));
        inc_w(wx[WID_HUB0], wy[WID_HUB0], S_AR_DONE);
    };
    auto do_stat = [&]() {
        ++stat_seq;
        wait_ge(S_TP_STAT_SEND, stat_seq);
        lw_tp_fab::lw_stat_brisc_exchange(
            fab_st, B + SENDER_STAT_OFF, hx, hy,
            B + B_H_STAT_PEER + (stat_seq & 1u) * (TP_SIZE - 1u) * T32,
            STAT_PKT_BYTES, cw, bw);
        inc_w(hx, hy, S_TP_STAT_RDY);
    };
    for (uint32_t s = 0; s < num_steps; ++s) {
        for (uint32_t l = 0; l < A_L; ++l) {
            do_stat();
            do_ar();
            if (is_k2) do_stat();
            do_ar();
            do_ar();
        }
    }
}
#endif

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
    const uint32_t sender_k = sender_k_of_wid(wid);
    const bool is_sender = (sender_k < N_SENDERS);
    const uint32_t B = cbase(CB_BIG);
    const uint32_t ACT_BASE = cbase(CB_ACT);
    const uint32_t AR_BASE = cbase(CB_AR);
    const uint32_t VEC_L1 = cbase(CB_VECL1);
    const uint32_t SM_L1 = VEC_L1 + VEC_BYTES;

    const Rect r_b0       = make_row_rect(gx0, gx1, nocy, 0, 2, false);
    const Rect r_b0_from0 = make_row_rect(gx0, gx1, nocy, 0, 2, true);
    const Rect r_b1       = make_row_rect(gx0, gx1, nocy, 3, 5, false);
    const Rect r_b2       = make_row_rect(gx0, gx1, nocy, 6, 8, false);
    const Rect r_b01      = make_row_rect(gx0, gx1, nocy, 0, 5, false);
    const Rect r_top9     = make_row_rect(gx0, gx1, nocy, 0, 8, false);

    volatile tt_l1_ptr uint32_t* sb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC));
    for (uint32_t i = 0; i < (WIDXY_OFF >> 2); ++i) sb[i] = 0;
    if (wid < 96u) {
        volatile tt_l1_ptr uint32_t* s16z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(B + B_S16);
        for (uint32_t i = 0; i < (8u * T16) >> 2; ++i) s16z[i] = 0;
    } else if (is_hub0 || is_hub1) {
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(B + B_H_CAQ);
        for (uint32_t i = 0; i < (SENDER_STAGE_OFF - B_H_CAQ) >> 2; ++i) z[i] = 0;
    }
    asm volatile("fence" ::: "memory");

    noc_semaphore_inc(get_noc_addr(get_semaphore(1)), 1);

    lw_tp_fab::LwBriscFabState fab_st;
    if (is_sender) {
        lw_tp_fab::lw_fab_brisc_open(
            fab_st, TP_SIZE, MY_COORD, sender_k, A_D,
            rta(R_CNT_BASE), rta(R_PEER_X), rta(R_PEER_Y), B + SENDER_STAGE_OFF, R_FAB0);
    }

    cb_reserve_back(CB_CONST, LA_CST_N);
    for (uint32_t i = 0; i < LA_CST_N; ++i) rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    cb_reserve_back(CB_ROPE, A_MT * 4u);
    for (uint32_t i = 0; i < A_MT * 4u; ++i) rdp(C_ROPE, T16, i, get_write_ptr(CB_ROPE) + i * T16);
    cb_reserve_back(CB_MSK, 4);
    for (uint32_t i = 0; i < 4u; ++i) rdp(C_MSK, T16, i, get_write_ptr(CB_MSK) + i * T16);
    rdp(C_WIDXY, 256, 0, cbase(CB_SYNC) + WIDXY_OFF);
    if (wid < 96u) rdp(C_VEC, VEC_BYTES, wid, VEC_L1);
    noc_async_read_barrier();
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    cb_push_back(CB_CONST, LA_CST_N);
    cb_push_back(CB_ROPE, A_MT * 4u);
    cb_push_back(CB_MSK, 4);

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
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), NCORES - 1u);
        *s_ptr(S_SRC_GO) = 1;
        *s_ptr(S_GO) = 1;  // Wake HUB0's own NCRISC (direct Fabric Sender k=0)!
        asm volatile("fence" ::: "memory");
        noc_semaphore_set_multicast(s_addr(S_SRC_GO), mcast_addr(gx0, gy0, gx1, gy1, s_addr(S_GO)), NCORES - 1u);
        noc_async_writes_flushed();
    } else {
        noc_semaphore_inc(get_noc_addr(wx[WID_HUB0], wy[WID_HUB0], get_semaphore(0)), 1);
        wait_ge(S_GO, 1);
    }

#if LW_TP_SIZE == 4
    if (wid == WID_SENDER2 || wid == WID_SENDER3) {
        run_tp4_extra_sender_brisc(sender_k, num_steps, B, AR_BASE, wx, wy, fab_st);
        lw_tp_fab::lw_fab_brisc_close(fab_st);
        return;
    }
#endif
    if (wid == WID_IDLE) return;

    BState st;
    const uint32_t h0x = wx[WID_HUB0], h0y = wy[WID_HUB0];
    const uint32_t h1x = wx[WID_HUB1], h1y = wy[WID_HUB1];
    const uint32_t ctx_hub_wid[3] = {WID_HUB0, WID_HUB1, WID_HUB2};
#ifdef LW_PROF
    uint32_t ap[12] = {};
    uint32_t at0 = 0;
#endif

    for (uint32_t s = 0; s < num_steps; ++s) {
        if (wid < A_D) {
            cb_repoint(CB_W16, B + B_W16, 1, T16);
            cb_repoint(CB_S16, B + B_S16, 1, T16);
            cb_reserve_back(CB_W16, 1); cb_reserve_back(CB_S16, 1);
            rdp(C_STEPMOD, SM_BYTES, s * A_D + wid, SM_L1);
            rdp(C_WENC, T16, wid, get_write_ptr(CB_W16));
            if (wid == 0 && s == 0) {
                cb_repoint(CB_MR, B + B_NOISE, A_MT, T32);
                cb_reserve_back(CB_MR, A_MT);
                const uint32_t nd = get_write_ptr(CB_MR);
                for (uint32_t r = 0; r < A_MT; ++r) rdp(C_NOISE, T32, r, nd + r * T32);
            }
            copy_vec64_to_row0(VEC_L1 + VS_ENC_B * 64u, B + B_S16);
            noc_async_read_barrier();
            invalidate_l1_cache(); asm volatile("" ::: "memory");
            if (wid == 0 && s == 0) cb_push_back(CB_MR, A_MT);
            cb_push_back(CB_W16, 1); cb_push_back(CB_S16, 1);

            if (wid == 0) {
                cb_point(CB_O16, B + B_O16, A_MT, T16);
                cb_wait_front(CB_O16, A_MT);
                invalidate_l1_cache(); asm volatile("" ::: "memory");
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
            cb_reserve_back(CB_ACT, A_MT); cb_push_back(CB_ACT, A_MT);
            wait_pop_o32(B + B_O32);
        }

        for (uint32_t l = 0; l < A_L; ++l) {
            const uint32_t v_l = VEC_L1 + l * VS_PER_L * 64u;
            const uint32_t sm_l = SM_L1 + l * 6u * 64u;

#ifdef LW_PROF
            if (is_hub0 && s == 0) at0 = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
            if (wid >= 32u && wid < 32u + H_TP) {
                const uint32_t h = wid - 32u;
                prefetch_kv_brisc(C_KV_ALL, l, h, KV_VID, B + B_K, h, 64u + h, (l > 0), false, wx, wy);
            } else if (wid >= 64u && wid < 64u + H_TP) {
                const uint32_t h = wid - 64u;
                prefetch_kv_brisc(C_VV_ALL, l, h, KV_VID, B + B_V, h, 32u + h, true, false, wx, wy);
            }
            do_norm_brisc(st, wid, B, ACT_BASE, sm_l + 0u * 64u, sm_l + 1u * 64u, r_b0, r_top9, 96u, wx, wy);
#ifdef LW_PROF
            if (is_hub0 && s == 0) { uint32_t t = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L); ap[0] += t - at0; at0 = t; }
#endif

            // 2. A_SA_ALL
            {
                const uint32_t band = wid >> 5;
                const uint32_t loc = wid & 31u;
                if (wid < 96u && loc < A_H) {
                    const uint32_t sub = loc / H_TP;
                    const uint32_t h = loc - sub * H_TP;
                    cb_repoint(CB_ACT8, ACT_BASE, A_MT * A_D, T8);
                    cb_reserve_back(CB_ACT8, A_MT * A_D); cb_push_back(CB_ACT8, A_MT * A_D);

                    const uint32_t s16_n = (band < 2u && sub == 0u) ? (D_PC + 4u) : D_PC;
                    cb_repoint(CB_S16, B + B_S16, s16_n, T16);
                    cb_reserve_back(CB_S16, s16_n);
                    for (uint32_t d = 0; d < D_PC; ++d) copy_vec64_to_row0(v_l + (VS_SA_QKV_B + d) * 64u, B + B_S16 + d * T16);
                    if (band < 2u && sub == 0u) {
                        for (uint32_t d = 0; d < 4u; ++d) copy_vec64_to_row0(v_l + (VS_SA_NW + d) * 64u, B + B_S16 + (D_PC + d) * T16);
                    }
                    cb_push_back(CB_S16, s16_n);

                    if (band == 2u) {
                        const uint32_t p0 = h, p1 = 32u + h, p2 = 64u + h;
                        const uint32_t va_base = B + B_V + KV_VID * 4u * T8;
                        cb_point(CB_O8, B + B_O16, A_MT * D_PC, T8);
                        cb_wait_front(CB_O8, A_MT * D_PC);
                        const uint32_t rd = get_read_ptr(CB_O8);
                        for (uint32_t r = 0; r < A_MT; ++r) {
                            const uint32_t src = rd + r * D_PC * T8;
                            const uint32_t dst = va_base + (r * 4u + sub * D_PC) * T8;
                            noc_async_write(src, get_noc_addr(wx[p0], wy[p0], dst), D_PC * T8);
                            noc_async_write(src, get_noc_addr(wx[p1], wy[p1], dst), D_PC * T8);
                            noc_async_write(src, get_noc_addr(wx[p2], wy[p2], dst), D_PC * T8);
                        }
                        noc_async_write_barrier();
                        inc_w(wx[p0], wy[p0], S_KV_ARR);
                        inc_w(wx[p1], wy[p1], S_KV_ARR);
                        if (sub > 0u) inc_w(wx[p2], wy[p2], S_KV_ARR);
                        cb_pop_front(CB_O8, A_MT * D_PC);

                        if (sub == 0u) {
                            st.kv_arr += 1u + S_H;
                            wait_ge(S_KV_ARR, st.kv_arr);
                            finish_sdpa_send_ctx(2u, h, KV_MIX, B, ACT_BASE, ctx_hub_wid, wx, wy, true);
                        }
                    } else {
                        if (band == 1u && sub == 0u && l == 0u) {
                            const uint32_t kl1 = B + B_K;
                            noc_async_write(kl1, get_noc_addr(wx[h], wy[h], kl1), KV_VID * 4u * T8);
                            noc_async_write(kl1, get_noc_addr(wx[64u + h], wy[64u + h], kl1), KV_VID * 4u * T8);
                        }
                        const uint32_t hx = (band == 0u) ? h0x : h1x, hy = (band == 0u) ? h0y : h1y;
                        cb_point(CB_O32, B + B_O32, A_MT, T32);
                        cb_wait_front(CB_O32, A_MT);
                        const uint32_t sq_src = get_read_ptr(CB_O32);
                        for (uint32_t r = 0; r < A_MT; ++r)
                            write_fp32_row0_to_row(sq_src + r * T32, hx, hy, B + B_H_SAQ + r * T32, loc);
                        noc_async_write_barrier();
                        inc_w(hx, hy, S_STAT);
                        cb_pop_front(CB_O32, A_MT);

                        if (sub > 0u) {
                            const uint32_t dst_w = band * 32u + h;
                            cb_point(CB_O16, B + B_O16, A_MT * D_PC, T16);
                            cb_wait_front(CB_O16, A_MT * D_PC);
                            send_and_inc(
                                get_read_ptr(CB_O16), wx[dst_w], wy[dst_w],
                                B + B_Q_PEER + (sub - 1u) * A_MT * D_PC * T16, A_MT * D_PC * T16, S_CAQ_ARR);
                            cb_pop_front(CB_O16, A_MT * D_PC);
                            if (band == 0u) ++st.mr_q; else ++st.mr_k;
                        } else {
                            cb_repoint(CB_Q_PEER, B + B_Q_PEER, (S_H - 1u) * A_MT * D_PC, T16);
                            cb_reserve_back(CB_Q_PEER, (S_H - 1u) * A_MT * D_PC);
                            st.caq_arr += (S_H - 1u);
                            wait_ge(S_CAQ_ARR, st.caq_arr);
                            cb_push_back(CB_Q_PEER, (S_H - 1u) * A_MT * D_PC);

                            if (band == 0u) {
                                cb_repoint(CB_MR, B + B_MR_Q, A_MT, T32);
                                cb_reserve_back(CB_MR, A_MT);
                                ++st.mr_q; wait_ge(S_MR_Q, st.mr_q);
                                cb_push_back(CB_MR, A_MT);

                                const uint32_t p1 = 32u + h, p2 = 64u + h;
                                cb_point(CB_O16, B + B_O16, 8, T16);
                                cb_wait_front(CB_O16, 8);
                                const uint32_t q12_src = get_read_ptr(CB_O16);
                                noc_async_write(q12_src, get_noc_addr(wx[p1], wy[p1], B + B_Q), 4u * T16);
                                noc_async_write(q12_src + 4u * T16, get_noc_addr(wx[p2], wy[p2], B + B_Q), 4u * T16);
                                noc_async_write_barrier();
                                inc_w(wx[p1], wy[p1], S_KV_ARR); inc_w(wx[p2], wy[p2], S_KV_ARR);
                                cb_pop_front(CB_O16, 8);

                                st.kv_arr += 1u + S_H;
                                wait_ge(S_KV_ARR, st.kv_arr);
                                finish_sdpa_send_ctx(0u, h, KV_MIX, B, ACT_BASE, ctx_hub_wid, wx, wy, false);
                            } else {
                                cb_repoint(CB_MR, B + B_MR_K, A_MT, T32);
                                cb_reserve_back(CB_MR, A_MT);
                                ++st.mr_k; wait_ge(S_MR_K, st.mr_k);
                                cb_push_back(CB_MR, A_MT);

                                const uint32_t p0 = h, p2 = 64u + h;
                                const uint32_t ka_l1 = B + B_K + KV_VID * 4u * T8;
                                cb_point(CB_O8, ka_l1, A_MT * 4u, T8);
                                cb_wait_front(CB_O8, A_MT * 4u);
                                noc_async_write(ka_l1, get_noc_addr(wx[p0], wy[p0], ka_l1), A_MT * 4u * T8);
                                noc_async_write(ka_l1, get_noc_addr(wx[p2], wy[p2], ka_l1), A_MT * 4u * T8);
                                noc_async_write_barrier();
                                inc_w(wx[p0], wy[p0], S_KV_ARR); inc_w(wx[p2], wy[p2], S_KV_ARR);
                                cb_pop_front(CB_O8, A_MT * 4u);

                                st.kv_arr += 1u + S_H;
                                wait_ge(S_KV_ARR, st.kv_arr);
                                finish_sdpa_send_ctx(1u, h, KV_MIX, B, ACT_BASE, ctx_hub_wid, wx, wy, true);
                            }
                        }
                    }
                } else if (is_hub0 || is_hub1) {
                    do_hub_rms_tp_direct(st, is_hub0, B_H_SAQ, A_H, B, is_hub0 ? r_b0 : r_b1, wx, wy, fab_st);
                    st.gath += H_TP;
                    wait_ge(S_GATH, st.gath);
                    ++st.act_rdy;
                    mcast_round(is_hub0 ? r_b0 : r_b1, ACT_BASE, ACT_BASE, A_MT * K_SLICE_O * T8, S_SRC_BC, S_ACT_RDY, st.act_rdy);
                } else if (is_hub2) {
                    st.gath += H_TP;
                    wait_ge(S_GATH, st.gath);
                    ++st.act_rdy;
                    mcast_round(r_b2, ACT_BASE, ACT_BASE, A_MT * K_SLICE_O * T8, S_SRC_BC, S_ACT_RDY, st.act_rdy);
                }

                if (wid < 96u) {
                    if (band == 0u && loc >= A_H) ++st.mr_q;
                    if (band == 1u && loc >= A_H) ++st.mr_k;
                    ++st.act_rdy;
                    wait_ge(S_ACT_RDY, st.act_rdy);
                }
            }

#ifdef LW_PROF
            if (is_hub0 && s == 0) { uint32_t t = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L); ap[1] += t - at0; at0 = t; }
#endif
            // 3. A_O_PROJ (self_attn.o + Direct 192 KB bf16 AllReduce!)
            do_oproj_tp_brisc(
                st, wid, 96u, 2u, K_SLICE_O, true, B, ACT_BASE, AR_BASE,
                v_l + VS_SA_O_B * 64u, sm_l + 2u * 64u, r_b0, wx, wy, fab_st);
#ifdef LW_PROF
            if (is_hub0 && s == 0) { uint32_t t = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L); ap[2] += t - at0; at0 = t; }
#endif

            // 4. A_NORM (norm2 affine) + K_ac/V_ac prefetch
            if (wid >= 32u && wid < 32u + H_TP) {
                const uint32_t hs = wid - 32u;
                prefetch_kv_brisc(C_KAC_ALL, l, hs, KV_CTX, B + B_K, hs, 64u + hs, true, true, wx, wy);
            } else if (wid >= 64u && wid < 64u + H_TP) {
                const uint32_t hs = wid - 64u;
                prefetch_kv_brisc(C_VAC_ALL, l, hs, KV_CTX, B + B_V, hs, 32u + hs, true, true, wx, wy);
            }
            do_norm_brisc(st, wid, B, ACT_BASE, v_l + VS_N2_W * 64u, v_l + VS_N2_B * 64u, r_b0, r_top9, 96u, wx, wy);
#ifdef LW_PROF
            if (is_hub0 && s == 0) { uint32_t t = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L); ap[3] += t - at0; at0 = t; }
#endif

            // 5. A_CA_ALL
            if (wid < 96u) {
                if (wid < ATT_TP) {
                    const uint32_t h_q = wid % H_TP, d_q = wid / H_TP;
                    cb_repoint(CB_ACT8, ACT_BASE, A_MT * A_D, T8);
                    cb_reserve_back(CB_ACT8, A_MT * A_D); cb_push_back(CB_ACT8, A_MT * A_D);

                    const uint32_t s16_n = (d_q == 0u) ? 5u : 1u;
                    cb_repoint(CB_S16, B + B_S16, s16_n, T16);
                    cb_reserve_back(CB_S16, s16_n);
                    copy_vec64_to_row0(v_l + VS_CA_Q_B * 64u, B + B_S16);
                    if (d_q == 0u) {
                        for (uint32_t j = 0; j < 4u; ++j)
                            copy_vec64_to_row0(v_l + (VS_CA_NQ + j) * 64u, B + B_S16 + (1u + j) * T16);
                    }
                    cb_push_back(CB_S16, s16_n);

                    if (d_q > 0u) {
                        cb_point(CB_O16, B + B_O16, A_MT, T16); cb_point(CB_O32, B + B_O32, A_MT, T32);
                        cb_wait_front(CB_O16, A_MT); cb_wait_front(CB_O32, A_MT);
                        const uint32_t hx = wx[h_q], hy = wy[h_q];
                        noc_async_write(get_read_ptr(CB_O16), get_noc_addr(hx, hy, B + B_Q_PEER + (d_q - 1u) * A_MT * T16), A_MT * T16);
                        noc_async_write(get_read_ptr(CB_O32), get_noc_addr(hx, hy, B + B_CA_SQP + (d_q - 1u) * A_MT * T32), A_MT * T32);
                        noc_async_write_barrier();
                        inc_w(hx, hy, S_CAQ_ARR);
                        cb_pop_front(CB_O16, A_MT); cb_pop_front(CB_O32, A_MT);
                    } else {
                        cb_repoint(CB_Q_PEER, B + B_Q_PEER, 3u * A_MT, T16);
                        cb_repoint(CB_STAT, B + B_CA_SQP, 3u * A_MT, T32);
                        cb_reserve_back(CB_Q_PEER, 3u * A_MT); cb_reserve_back(CB_STAT, 3u * A_MT);
                        st.caq_arr += 3u; wait_ge(S_CAQ_ARR, st.caq_arr);
                        cb_push_back(CB_Q_PEER, 3u * A_MT); cb_push_back(CB_STAT, 3u * A_MT);

                        cb_point(CB_O32, B + B_O32, A_MT, T32);
                        cb_wait_front(CB_O32, A_MT);
                        const uint32_t sq_src = get_read_ptr(CB_O32);
                        for (uint32_t r = 0; r < A_MT; ++r)
                            write_fp32_row0_to_row(sq_src + r * T32, h0x, h0y, B + B_H_CAQ + r * T32, h_q);
                        noc_async_write_barrier();
                        inc_w(h0x, h0y, S_STAT);
                        cb_pop_front(CB_O32, A_MT);

                        cb_repoint(CB_MR, B + B_MR_Q, A_MT, T32);
                        cb_reserve_back(CB_MR, A_MT);
                        ++st.mr_q; wait_ge(S_MR_Q, st.mr_q);
                        cb_push_back(CB_MR, A_MT);

                        const uint32_t p1 = 32u + h_q, p2 = 64u + h_q;
                        cb_point(CB_O16, B + B_O16, 8, T16);
                        cb_wait_front(CB_O16, 8);
                        const uint32_t q12_src = get_read_ptr(CB_O16);
                        noc_async_write(q12_src, get_noc_addr(wx[p1], wy[p1], B + B_Q), 4u * T16);
                        noc_async_write(q12_src + 4u * T16, get_noc_addr(wx[p2], wy[p2], B + B_Q), 4u * T16);
                        noc_async_write_barrier();
                        inc_w(wx[p1], wy[p1], S_KV_ARR); inc_w(wx[p2], wy[p2], S_KV_ARR);
                        cb_pop_front(CB_O16, 8);

                        st.kv_arr += 2u; wait_ge(S_KV_ARR, st.kv_arr);
                        finish_sdpa_send_ctx(0u, h_q, KV_CTX, B, ACT_BASE, ctx_hub_wid, wx, wy, false);
                    }
                }
                const uint32_t band = wid >> 5, hs = wid & 31u;
                if ((band == 1u || band == 2u) && hs < H_TP) {
                    st.kv_arr += 2u; wait_ge(S_KV_ARR, st.kv_arr);
                    finish_sdpa_send_ctx(band, hs, KV_CTX, B, ACT_BASE, ctx_hub_wid, wx, wy, true);
                }
            } else if (is_hub0) {
                do_hub_rms_tp_direct(st, true, B_H_CAQ, H_TP, B, r_b0, wx, wy, fab_st);
                st.gath += H_TP; wait_ge(S_GATH, st.gath);
                ++st.act_rdy;
                mcast_round(r_b0, ACT_BASE, ACT_BASE, A_MT * K_SLICE_O * T8, S_SRC_BC, S_ACT_RDY, st.act_rdy);
            } else if (is_hub1 || is_hub2) {
                st.gath += H_TP; wait_ge(S_GATH, st.gath);
                ++st.act_rdy;
                mcast_round(is_hub1 ? r_b1 : r_b2, ACT_BASE, ACT_BASE, A_MT * K_SLICE_O * T8, S_SRC_BC, S_ACT_RDY, st.act_rdy);
            }
            if (wid < 96u) {
                if (wid >= H_TP && wid < A_D) ++st.mr_q;
                ++st.act_rdy; wait_ge(S_ACT_RDY, st.act_rdy);
            }

#ifdef LW_PROF
            if (is_hub0 && s == 0) { uint32_t t = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L); ap[4] += t - at0; at0 = t; }
#endif
            // 6. A_O_PROJ (cross_attn.o + Direct 192 KB bf16 AllReduce!)
            do_oproj_tp_brisc(
                st, wid, 96u, 2u, K_SLICE_O, false, B, ACT_BASE, AR_BASE,
                v_l + VS_CA_O_B * 64u, 0, r_b0, wx, wy, fab_st);
#ifdef LW_PROF
            if (is_hub0 && s == 0) { uint32_t t = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L); ap[5] += t - at0; at0 = t; }
#endif

            // 7. A_NORM (norm3)
            do_norm_brisc(st, wid, B, ACT_BASE, sm_l + 3u * 64u, sm_l + 4u * 64u, r_b0, r_b01, 64u, wx, wy);
#ifdef LW_PROF
            if (is_hub0 && s == 0) { uint32_t t = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L); ap[6] += t - at0; at0 = t; }
#endif

            // 8. A_FF0
            if (wid < F_TP) {
                cb_repoint(CB_ACT8, ACT_BASE, A_MT * A_D, T8);
                cb_reserve_back(CB_ACT8, A_MT * A_D); cb_push_back(CB_ACT8, A_MT * A_D);
                cb_repoint(CB_S16, B + B_S16, 1, T16);
                cb_reserve_back(CB_S16, 1);
                copy_vec64_to_row0(v_l + VS_FF0_B * 64u, B + B_S16);
                cb_push_back(CB_S16, 1);

                const bool is_b1 = (wid >= K_SLICE_F);
                const uint32_t fh_x = is_b1 ? h1x : h0x, fh_y = is_b1 ? h1y : h0y;
                const uint32_t lslot = is_b1 ? (wid - K_SLICE_F) : wid;
                cb_point(CB_O8, B + B_O16, A_MT, T8);
                cb_wait_front(CB_O8, A_MT);
                const uint32_t out_rd = get_read_ptr(CB_O8);
                for (uint32_t r = 0; r < A_MT; ++r)
                    noc_async_write(out_rd + r * T8, get_noc_addr(fh_x, fh_y, ACT_BASE + (r * K_SLICE_F + lslot) * T8), T8);
                noc_async_write_barrier();
                inc_w(fh_x, fh_y, S_GATH);
                cb_pop_front(CB_O8, A_MT);
            } else if (is_hub0 || is_hub1) {
                st.gath += K_SLICE_F; wait_ge(S_GATH, st.gath);
                ++st.h_rdy;
                mcast_round(is_hub0 ? r_b0 : r_b1, ACT_BASE, ACT_BASE, A_MT * K_SLICE_F * T8, S_SRC_BC, S_H_RDY, st.h_rdy);
            }
            if (wid < 64u) { ++st.h_rdy; wait_ge(S_H_RDY, st.h_rdy); }

#ifdef LW_PROF
            if (is_hub0 && s == 0) { uint32_t t = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L); ap[7] += t - at0; at0 = t; }
#endif
            // 9. A_FF2 (+ Direct 192 KB bf16 AllReduce!)
            do_oproj_tp_brisc(
                st, wid, 64u, 1u, K_SLICE_F, true, B, ACT_BASE, AR_BASE,
                v_l + VS_FF2_B * 64u, sm_l + 5u * 64u, r_b0, wx, wy, fab_st);
#ifdef LW_PROF
            if (is_hub0 && s == 0) { uint32_t t = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L); ap[8] += t - at0; at0 = t; }
#endif
        }

        // ---- Step op final: A_HEAD ----
        if (wid < A_D) {
            cb_point(CB_O16, B + B_O16, A_MT, T16);
            cb_wait_front(CB_O16, A_MT);
            const uint32_t rd = get_read_ptr(CB_O16);
            for (uint32_t r = 0; r < A_MT; ++r)
                noc_async_write(rd + r * T16, get_noc_addr(wx[0], wy[0], ACT_BASE + (r * A_D + wid) * T16), T16);
            noc_async_write_barrier();
            inc_w(wx[0], wy[0], S_GATH);
            cb_pop_front(CB_O16, A_MT);
        }
        if (wid == 0) {
            cb_repoint(CB_W16, B + B_W16, A_D, T16); cb_repoint(CB_S16, B + B_S16, 1, T16);
            cb_reserve_back(CB_W16, A_D); cb_reserve_back(CB_S16, 1);
            const uint32_t wd = get_write_ptr(CB_W16);
            for (uint32_t k = 0; k < A_D; ++k) rdp(C_WHEAD, T16, k, wd + k * T16);
            copy_vec64_to_row0(VEC_L1 + VS_HEAD_B * 64u, B + B_S16);
            noc_async_read_barrier();
            cb_push_back(CB_W16, A_D); cb_push_back(CB_S16, 1);

            st.gath += A_D; wait_ge(S_GATH, st.gath);
            cb_repoint(CB_ACT, ACT_BASE, A_MT * A_D, T16);
            cb_reserve_back(CB_ACT, A_MT * A_D); cb_push_back(CB_ACT, A_MT * A_D);

            cb_point(CB_O32, B + B_O32, A_MT, T32);
            cb_wait_front(CB_O32, A_MT);
            if (s + 1 == num_steps) {
                const uint32_t rd = get_read_ptr(CB_O32);
                const auto acc_out = dram(C_OUT, T32);
                for (uint32_t r = 0; r < A_MT; ++r) noc_async_write_page(r, acc_out, rd + r * T32);
                noc_async_write_barrier();
            }
            cb_pop_front(CB_O32, A_MT);
        }
    }
#ifdef LW_PROF
    if (is_hub0) {
        volatile tt_l1_ptr uint32_t* cp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC) + CTRL_SYNC_OFF);
        for (uint32_t i = 0; i < 9u; ++i) cp[17u + i] = ap[i];
        asm volatile("fence" ::: "memory");
        noc_async_write_page(0, dram(C_CTRL, CTRL_BYTES), cbase(CB_SYNC) + CTRL_SYNC_OFF);
    }
#endif
    noc_async_write_barrier();
    if (is_sender) lw_tp_fab::lw_fab_brisc_close(fab_st);
}
