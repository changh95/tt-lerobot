// SPDX-License-Identifier: Apache-2.0
//
// LingBot-VA Multi-Chip Fabric AllReduce & 1-Packet Hub RMS-Stat Exchange atop fabric_tp.hpp.
// Zero-division inner loops, pre-initialized rotating packet headers, and cached stateful cmd bufs!
#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../../fabric_tp/kernels/fabric_tp.hpp"

namespace lva_tp_fab {

constexpr uint32_t FT_STAT_CNT = 4;
constexpr uint32_t FT_STAT_BASE = 5;

struct OwnSeg {
    uint32_t hops;
    uint32_t dst_coord;
    uint32_t n_lo;
    uint32_t n_hi;
    uint32_t x0;  // n_lo % NCOL (precomputed -> ZERO divisions in hot packet loops!)
    uint32_t y0;  // n_lo / NCOL
};

__attribute__((noinline, optimize("Os"))) inline uint32_t build_owner_segs(
    uint32_t tp_size, uint32_t my_coord, uint32_t k, uint32_t ncol, OwnSeg out[2]) {
    if (tp_size == 2u) {
        const uint32_t lo = (k == 0u) ? 0u : 48u;
        out[0] = OwnSeg{1u, my_coord ^ 1u, lo, lo + 48u, lo % ncol, lo / ncol};
        return 1u;
    }
    const uint32_t d = (k < 2u) ? 1u : 3u;
    const uint32_t h_base = (k & 1u) ? 48u : 0u;
    const uint32_t far_lo = h_base + ((k < 2u) ? 0u : 24u);
    out[0] = OwnSeg{2u, (my_coord + 2u) & 3u, far_lo, far_lo + 24u, far_lo % ncol, far_lo / ncol};
    out[1] = OwnSeg{1u, (my_coord + d) & 3u, h_base, h_base + 48u, h_base % ncol, h_base / ncol};
    return 2u;
}

// ------------------------------------------------------------------ NCRISC (NoC-0) Local Owner Gather (ZERO divisions!)
struct LvaArNcriscState {
    uint32_t n_segs;
    OwnSeg segs[2];
    uint32_t prod_seq;
};

__attribute__((noinline, optimize("Os"))) inline void lva_ar_ncrisc_init(
    LvaArNcriscState& st, uint32_t tp_size, uint32_t my_coord, uint32_t sender_k, uint32_t ncol) {
    st.n_segs = build_owner_segs(tp_size, my_coord, sender_k, ncol, st.segs);
    st.prod_seq = 0u;
}

template <uint32_t NCOL, uint32_t PKTS_PER_OWN, uint32_t PKT_BYTES>
__attribute__((noinline, flatten)) inline void lva_ar_ncrisc_gather(
    LvaArNcriscState& st,
    uint32_t local_base,
    uint32_t stage_addr,
    const uint32_t* nocx,
    const uint32_t* nocy,
    volatile tt_l1_ptr uint32_t* prod_ptr,
    volatile tt_l1_ptr uint32_t* cons_ptr) {
    for (uint32_t s = 0; s < st.n_segs; ++s) {
        const uint32_t n_cnt = st.segs[s].n_hi - st.segs[s].n_lo;
        const uint32_t total_pkts = n_cnt * PKTS_PER_OWN;
        const uint32_t base = st.prod_seq;
        uint32_t issued = 0u, completed = 0u;
        uint32_t cx = st.segs[s].x0, cy = st.segs[s].y0, cur_p = 0u;
        uint32_t sx = nocx[cx], sy = nocy[cy];
        uint32_t cons_seen = 0u;

        while (completed < total_pkts) {
            while (issued < total_pkts && (issued - completed) < fabric_tp::AR_RING_SLOTS) {
                if (base + issued >= fabric_tp::AR_RING_SLOTS) {
                    const uint32_t need = base + issued + 1u - fabric_tp::AR_RING_SLOTS;
                    if (cons_seen < need) {
                        invalidate_l1_cache();
                        asm volatile("" ::: "memory");
                        cons_seen = *cons_ptr;
                        if (cons_seen < need) break;
                    }
                }
                const uint32_t slot = (base + issued) & (fabric_tp::AR_RING_SLOTS - 1u);
                constexpr uint32_t SLOT_STRIDE = (PKT_BYTES > fabric_tp::AR_PKT_BYTES) ? PKT_BYTES : fabric_tp::AR_PKT_BYTES;
                noc_async_read_set_trid(1u + slot);
                noc_async_read(
                    get_noc_addr(sx, sy, local_base + cur_p * PKT_BYTES),
                    stage_addr + slot * SLOT_STRIDE,
                    PKT_BYTES);
                ++issued;
                if (++cur_p == PKTS_PER_OWN) {
                    cur_p = 0u;
                    if (++cx == NCOL) {
                        cx = 0u;
                        ++cy;
                        sy = nocy[cy];
                    }
                    sx = nocx[cx];
                }
            }
            const uint32_t cslot = (base + completed) & (fabric_tp::AR_RING_SLOTS - 1u);
            if (completed < issued && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + cslot)) {
                invalidate_l1_cache();
                asm volatile("fence" ::: "memory");
                *prod_ptr = base + completed + 1u;
                ++completed;
            }
        }
        noc_async_read_set_trid(0);
        st.prod_seq = base + total_pkts;
    }
}

#if defined(COMPILE_FOR_BRISC)
// ------------------------------------------------------------------ BRISC (NoC-1) Fabric Sender & Waiter (ZERO divisions!)
struct LvaArBriscState {
    tt::tt_fabric::WorkerToFabricEdmSender conn;
    volatile tt_l1_ptr PACKET_HEADER_TYPE* h[2];
    uint32_t tp_size;
    uint32_t my_coord;
    uint32_t sender_k;
    uint32_t cnt_base;
    uint32_t peer_cnt_x;
    uint32_t peer_cnt_y;
    uint32_t n_segs;
    OwnSeg segs[2];
    uint32_t cons_seq;
    bool hello_done;
};

__attribute__((noinline, optimize("Os"))) inline void lva_ar_brisc_open(
    LvaArBriscState& st,
    uint32_t tp_size,
    uint32_t my_coord,
    uint32_t sender_k,
    uint32_t ncol,
    uint32_t cnt_base,
    uint32_t peer_cnt_x,
    uint32_t peer_cnt_y,
    size_t fab_arg_idx) {
    st.tp_size = tp_size;
    st.my_coord = my_coord;
    st.sender_k = sender_k;
    st.cnt_base = cnt_base;
    st.peer_cnt_x = peer_cnt_x;
    st.peer_cnt_y = peer_cnt_y;
    st.cons_seq = 0u;
    st.hello_done = false;
    st.n_segs = build_owner_segs(tp_size, my_coord, sender_k, ncol, st.segs);

    PacketHeaderPool::reset();
    size_t idx = fab_arg_idx;
    st.conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(idx);
    st.conn.open_start();
    const uint32_t max_hops = (tp_size == 2u) ? 1u : 2u;
    const bool dir_plus = (tp_size == 2u) ? true : (sender_k < 2u);
    for (uint32_t hh = 0; hh < max_hops; ++hh) {
        st.h[hh] = PacketHeaderPool::allocate_header();
        fabric_tp::ft_set_route(st.h[hh], dir_plus, hh + 1u);
    }
    st.conn.open_finish();

    const uint64_t peer_hello =
        get_noc_addr(peer_cnt_x, peer_cnt_y, fabric_tp::ft_cnt_addr(cnt_base, fabric_tp::FT_HELLO));
    for (uint32_t hh = 0; hh < max_hops; ++hh) {
        st.h[hh]->to_noc_unicast_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{peer_hello, 1u, true});
        fabric_tp::ar_brisc_pkt(st.conn, st.h[hh], 0, 0);
    }
}

__attribute__((noinline, optimize("Os"))) inline void lva_ar_brisc_wait_hello(LvaArBriscState& st) {
    if (st.hello_done) return;
    const uint32_t expect = (st.tp_size == 2u) ? 1u : 2u;
    volatile tt_l1_ptr uint32_t* cnt = fabric_tp::ft_cnt_ptr(st.cnt_base, fabric_tp::FT_HELLO);
    volatile tt_l1_ptr uint32_t* base = fabric_tp::ft_cnt_ptr(st.cnt_base, fabric_tp::FT_HBASE);
    const uint32_t target = *base + expect;
    fabric_tp::ft_spin_ge(cnt, target);
    *base = target;
    st.hello_done = true;
}

template <uint32_t NCOL, uint32_t PKTS_PER_OWN, uint32_t PKT_BYTES>
__attribute__((noinline, flatten)) inline void lva_ar_brisc_send_and_wait(
    LvaArBriscState& st,
    uint32_t peer_dst_base,
    uint32_t stage_addr,
    const uint32_t* nocx,
    const uint32_t* nocy,
    volatile tt_l1_ptr uint32_t* prod_ptr,
    volatile tt_l1_ptr uint32_t* cons_ptr) {
    if (!st.hello_done) lva_ar_brisc_wait_hello(st);

    constexpr uint32_t SLOT_STRIDE = (PKT_BYTES > fabric_tp::AR_PKT_BYTES) ? PKT_BYTES : fabric_tp::AR_PKT_BYTES;
    const uint64_t peer_ar_cnt =
        get_noc_addr(st.peer_cnt_x, st.peer_cnt_y, fabric_tp::ft_cnt_addr(st.cnt_base, fabric_tp::FT_AR_CNT));
    const uint32_t hdr_base = stage_addr + fabric_tp::AR_RING_SLOTS * SLOT_STRIDE;
    st.conn.setup_stateful_send_cmd_bufs<false>();

    for (uint32_t s = 0; s < st.n_segs; ++s) {
        const uint32_t n_cnt = st.segs[s].n_hi - st.segs[s].n_lo;
        const uint32_t total_pkts = n_cnt * PKTS_PER_OWN;
        const uint32_t base = st.cons_seq;
        uint32_t prod_seen = base;

        const bool dir_plus = (st.tp_size == 2u) ? true : (st.sender_k < 2u);
        for (uint32_t q = 0; q < fabric_tp::AR_RING_SLOTS; ++q) {
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hq =
                reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(hdr_base + q * fabric_tp::FT_HDR_STRIDE);
            fabric_tp::ft_set_route(hq, dir_plus, st.segs[s].hops);
        }

        uint32_t cx = st.segs[s].x0, cy = st.segs[s].y0;
        uint32_t dx = nocx[cx], dy = nocy[cy];
        uint32_t j = 0u;
        for (uint32_t ni = 0; ni < n_cnt; ++ni) {
            for (uint32_t p = 0; p < PKTS_PER_OWN; ++p, ++j) {
                const uint32_t want = base + j + 1u;
                while (prod_seen < want) {
                    invalidate_l1_cache();
                    asm volatile("" ::: "memory");
                    prod_seen = *prod_ptr;
                }
                if (j >= 4u && (j & 3u) == 0u) {
                    noc_async_writes_flushed();
                    asm volatile("fence" ::: "memory");
                    *cons_ptr = base + j;
                }
                const uint64_t dst_noc = get_noc_addr(dx, dy, peer_dst_base + p * PKT_BYTES);
                const uint32_t slot = (base + j) & (fabric_tp::AR_RING_SLOTS - 1u);
                const uint32_t src_l1 = stage_addr + slot * SLOT_STRIDE;
                volatile tt_l1_ptr PACKET_HEADER_TYPE* h =
                    reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(
                        hdr_base + slot * fabric_tp::FT_HDR_STRIDE);
                if (j + 1u == total_pkts) {
                    h->to_noc_fused_unicast_write_atomic_inc(
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst_noc, peer_ar_cnt, 1u, true},
                        PKT_BYTES);
                } else {
                    h->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst_noc}, PKT_BYTES);
                }
                st.conn.wait_for_empty_write_slot();
                st.conn.send_current_slot_stateful_non_blocking<false>(
                    src_l1, PKT_BYTES, reinterpret_cast<uint32_t>(h));
            }
            if (++cx == NCOL) {
                cx = 0u;
                ++cy;
                dy = nocy[cy];
            }
            dx = nocx[cx];
        }
        noc_async_writes_flushed();
        asm volatile("fence" ::: "memory");
        *cons_ptr = base + total_pkts;
        st.cons_seq = base + total_pkts;
    }

    const uint32_t expect = (st.tp_size == 2u) ? 1u : 2u;
    volatile tt_l1_ptr uint32_t* cnt = fabric_tp::ft_cnt_ptr(st.cnt_base, fabric_tp::FT_AR_CNT);
    volatile tt_l1_ptr uint32_t* base = fabric_tp::ft_cnt_ptr(st.cnt_base, fabric_tp::FT_AR_BASE);
    const uint32_t target = *base + expect;
    fabric_tp::ft_spin_ge(cnt, target);
    *base = target;
}

__attribute__((noinline, optimize("Os"))) inline void lva_stat_brisc_exchange(
    LvaArBriscState& st,
    uint32_t src_stage_l1,
    uint32_t peer_hub_x,
    uint32_t peer_hub_y,
    uint32_t peer_hub_dst_l1,
    uint32_t stat_bytes) {
    if (!st.hello_done) lva_ar_brisc_wait_hello(st);

    const uint64_t dst_noc = get_noc_addr(peer_hub_x, peer_hub_y, peer_hub_dst_l1);
    const uint64_t peer_stat_cnt =
        get_noc_addr(st.peer_cnt_x, st.peer_cnt_y, fabric_tp::ft_cnt_addr(st.cnt_base, FT_STAT_CNT));

    if (st.tp_size == 2u) {
        st.h[0]->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst_noc, peer_stat_cnt, 1u, true},
            stat_bytes);
        fabric_tp::ar_brisc_pkt(st.conn, st.h[0], src_stage_l1, stat_bytes);
    } else if (st.sender_k == 0u) {
        st.h[1]->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst_noc, peer_stat_cnt, 1u, true},
            stat_bytes);
        fabric_tp::ar_brisc_pkt(st.conn, st.h[1], src_stage_l1, stat_bytes);
        st.h[0]->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst_noc, peer_stat_cnt, 1u, true},
            stat_bytes);
        fabric_tp::ar_brisc_pkt(st.conn, st.h[0], src_stage_l1, stat_bytes);
    } else {
        st.h[0]->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst_noc, peer_stat_cnt, 1u, true},
            stat_bytes);
        fabric_tp::ar_brisc_pkt(st.conn, st.h[0], src_stage_l1, stat_bytes);
    }
    noc_async_writes_flushed();

    const uint32_t expect = (st.tp_size == 2u) ? 1u : ((st.sender_k == 0u) ? 1u : 2u);
    volatile tt_l1_ptr uint32_t* cnt = fabric_tp::ft_cnt_ptr(st.cnt_base, FT_STAT_CNT);
    volatile tt_l1_ptr uint32_t* base = fabric_tp::ft_cnt_ptr(st.cnt_base, FT_STAT_BASE);
    const uint32_t target = *base + expect;
    fabric_tp::ft_spin_ge(cnt, target);
    *base = target;
}

__attribute__((noinline, optimize("Os"))) inline void lva_ar_brisc_close(LvaArBriscState& st) {
    if (!st.hello_done) lva_ar_brisc_wait_hello(st);
    st.conn.close();
}
#endif  // COMPILE_FOR_BRISC

}  // namespace lva_tp_fab
