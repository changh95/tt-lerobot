// SPDX-License-Identifier: Apache-2.0
//
// Long-WAM Multi-Chip Fabric TP Primitives (TP=2 1x2 FABRIC_1D & TP=4 1x4 FABRIC_1D_RING)
// atop fabric_tp.hpp:
//   - Per-vc Reverse-Order Pipelined L1-to-L1 AllReduce for Video DiT (overlaps AR with np=5 stragglers!)
//   - Lightweight 192 KB bf16 L1-to-L1 AllReduce for ActionExpert (2 pkts/core: 4096B + 2048B = 2x less traffic!)
//   - 1-packet (2048 B) Hub RMS-stat exchange supporting concurrent Q (link 0) || K (link 1)!
//   - Compact NOINL / Os helpers to keep all 5-RISC ELFs strictly < 128 KiB!
#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../../fabric_tp/kernels/fabric_tp.hpp"

namespace lw_tp_fab {

constexpr uint32_t FT_STAT_Q_CNT  = 4;
constexpr uint32_t FT_STAT_Q_BASE = 5;
constexpr uint32_t FT_STAT_K_CNT  = 6;
constexpr uint32_t FT_STAT_K_BASE = 7;
constexpr uint32_t FT_HALO_CNT    = 8;
constexpr uint32_t FT_HALO_BASE   = 9;

struct RangeSeg {
    uint32_t hops;
    uint32_t lo;
    uint32_t hi;
    uint32_t peer_slot;
};

__attribute__((noinline, optimize("Os"))) inline uint32_t build_range_segs(
    uint32_t tp_size, uint32_t k, uint32_t total, RangeSeg out[2]) {
    uint32_t q1, q2, q3;
    if (total == 22u) {
        q1 = 5u; q2 = 10u; q3 = 16u;
    } else {
        q1 = total >> 2;
        q2 = total >> 1;
        q3 = q2 + q1;
    }
    if (tp_size == 2u) {
        out[0] = (k == 0u) ? RangeSeg{1u, 0u, q2, 0u} : RangeSeg{1u, q2, total, 0u};
        return 1u;
    }
    const bool is_east = (k & 1u) != 0u;
    const bool is_plus = (k < 2u);
    const uint32_t h_lo = is_east ? q2 : 0u;
    const uint32_t h_hi = is_east ? total : q2;
    const uint32_t f_lo = is_east ? (is_plus ? q2 : q3) : (is_plus ? 0u : q1);
    const uint32_t f_hi = is_east ? (is_plus ? q3 : total) : (is_plus ? q1 : q2);
    out[0] = RangeSeg{2u, f_lo, f_hi, 1u};
    out[1] = RangeSeg{1u, h_lo, h_hi, is_plus ? 2u : 0u};
    return 2u;
}

// ------------------------------------------------------------------ Video DiT Balanced-Parity 4352-B bfp8 AR (NoC-0)
// Blackhole 1D Fabric max payload = 4352 B = EXACTLY 4 bfp8 tiles (4 * 1088 B = 1.88x less traffic & 2x fewer pkts!).
// MF_SINGLE (96 cols / 22 vcols -> 8 stragglers vc=0..7 with np=5, 14 fast vc=8..21 with np=4) + even/odd parity split
// puts EXACTLY 4 stragglers + 7 fast vcols on EACH link (48 cols/link) and scans fast vcols FIRST!
constexpr uint32_t VID_AR_PKT_BYTES  = 4352u;                           // 4 * 1088 B (exact BH 1D fabric max payload!)
constexpr uint32_t VID_AR_RING_BYTES = fabric_tp::AR_RING_SLOTS * VID_AR_PKT_BYTES;  // 34,816 B

struct VidSeg {
    uint32_t hops;
    uint32_t vc_start;  // first vc (0, 1, 2, or 3)
    uint32_t vc_step;   // 2 (all even/odd) or 4 (TP=4 2-hop half)
    uint32_t peer_slot;
};

__attribute__((noinline, optimize("Os"))) inline uint32_t build_vid_segs(
    uint32_t tp_size, uint32_t k, VidSeg out[2]) {
    if (tp_size == 2u) {
        out[0] = VidSeg{1u, k & 1u, 2u, 0u};
        return 1u;
    }
    const uint32_t par = k & 1u;
    const bool is_plus = (k < 2u);
    out[0] = VidSeg{2u, par + (is_plus ? 0u : 2u), 4u, 1u};
    out[1] = VidSeg{1u, par, 2u, is_plus ? 2u : 0u};
    return 2u;
}

struct VidArNcriscState {
    uint32_t n_segs;
    VidSeg segs[2];
    uint32_t prod_seq;
};

__attribute__((noinline, optimize("Os"))) inline void vid_ar_ncrisc_init(
    VidArNcriscState& st, uint32_t tp_size, uint32_t sender_k, uint32_t) {
    st.n_segs = build_vid_segs(tp_size, sender_k, st.segs);
    st.prod_seq = 0u;
}

template <uint32_t NCOL>
__attribute__((noinline, optimize("Os"))) inline uint32_t vid_seg_total_pkts(
    uint32_t vc_start, uint32_t vc_step, uint32_t m_t) {
    constexpr uint32_t N_VCOLS = 2u * NCOL;
    constexpr uint32_t BASE = 96u / N_VCOLS;
    constexpr uint32_t REM = 96u - BASE * N_VCOLS;
    uint32_t tot = 0u;
    for (uint32_t vc = vc_start; vc < N_VCOLS; vc += vc_step) {
        const uint32_t np = BASE + ((vc < REM) ? 1u : 0u);
        for (uint32_t rs = 0u; rs < 4u; ++rs) {
            if (m_t <= rs) continue;
            const uint32_t r_cnt = ((m_t - 1u - rs) >> 2) + 1u;
            tot += (r_cnt * np + 3u) >> 2;  // ceil(n_tiles / 4) 4352-B bfp8 packets!
        }
    }
    return tot;
}

template <uint32_t NCOL>
__attribute__((noinline)) inline void vid_ar_ncrisc_gather_pipelined(
    VidArNcriscState& st,
    uint32_t m_t,
    uint32_t local_base,
    uint32_t stage_addr,
    const uint32_t* nocx,
    const uint32_t* nocy,
    volatile tt_l1_ptr uint32_t* prod_ptr,
    volatile tt_l1_ptr uint32_t* cons_ptr,
    volatile tt_l1_ptr uint32_t* vc_rdy_base,
    uint32_t vc_rdy_stride_u32,
    uint32_t vc_rdy_target) {
    constexpr uint32_t N_VCOLS = 2u * NCOL;
    constexpr uint32_t BASE = 96u / N_VCOLS;
    constexpr uint32_t REM = 96u - BASE * N_VCOLS;
    uint32_t vc_ready_mask = 0u;

    for (uint32_t s = 0u; s < st.n_segs; ++s) {
        const uint32_t vc_start = st.segs[s].vc_start;
        const uint32_t vc_step = st.segs[s].vc_step;
        const uint32_t total_pkts = vid_seg_total_pkts<NCOL>(vc_start, vc_step, m_t);
        const uint32_t base = st.prod_seq;
        uint32_t issued = 0u, completed = 0u;
        uint32_t cons_seen = 0u;

        auto drain_avail = [&]() {
            while (completed < issued) {
                const uint32_t cslot = (base + completed) & (fabric_tp::AR_RING_SLOTS - 1u);
                if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + cslot)) break;
                invalidate_l1_cache();
                asm volatile("fence" ::: "memory");
                *prod_ptr = base + completed + 1u;
                ++completed;
            }
        };

        // Highest vc in segment down to vc_start: 7 fast np=4 vcols FIRST, ONLY 4 stragglers (vc=0..7) LAST!
        const uint32_t vc_last = vc_start + ((N_VCOLS - 1u - vc_start) / vc_step) * vc_step;
        for (int32_t vci = static_cast<int32_t>(vc_last); vci >= static_cast<int32_t>(vc_start);
             vci -= static_cast<int32_t>(vc_step)) {
            const uint32_t vc = static_cast<uint32_t>(vci);
            const uint32_t rel_vc = vc >> 1;
            if ((vc_ready_mask & (1u << rel_vc)) == 0u) {
                while (true) {
                    drain_avail();
                    invalidate_l1_cache();
                    asm volatile("" ::: "memory");
                    if (vc_rdy_base[rel_vc * vc_rdy_stride_u32] >= vc_rdy_target) break;
                }
                vc_ready_mask |= (1u << rel_vc);
            }
            const uint32_t grp = (vc < NCOL) ? 1u : 0u;
            const uint32_t lx = (vc < NCOL) ? vc : (vc - NCOL);
            const uint32_t sx = nocx[lx];
            const uint32_t np = BASE + ((vc < REM) ? 1u : 0u);
            for (uint32_t rs = 4u; rs-- > 0u;) {
                if (m_t <= rs) continue;
                const uint32_t r_cnt = ((m_t - 1u - rs) >> 2) + 1u;
                const uint32_t sy = nocy[(grp == 1u) ? (5u + rs) : rs];
                const uint32_t n_tiles = r_cnt * np;
                const uint32_t npkts = (n_tiles + 3u) >> 2;
                for (uint32_t p = 0u; p < npkts; ++p) {
                    const uint32_t rem_t = n_tiles - (p << 2);
                    const uint32_t pkt_b = ((rem_t >= 4u) ? 4u : rem_t) * 1088u;
                    while ((issued - completed) >= fabric_tp::AR_RING_SLOTS) drain_avail();
                    if (base + issued >= fabric_tp::AR_RING_SLOTS) {
                        const uint32_t need = base + issued + 1u - fabric_tp::AR_RING_SLOTS;
                        while (cons_seen < need) {
                            drain_avail();
                            invalidate_l1_cache();
                            asm volatile("" ::: "memory");
                            cons_seen = *cons_ptr;
                        }
                    }
                    const uint32_t slot = (base + issued) & (fabric_tp::AR_RING_SLOTS - 1u);
                    noc_async_read_set_trid(1u + slot);
                    noc_async_read(
                        get_noc_addr(sx, sy, local_base + p * VID_AR_PKT_BYTES),
                        stage_addr + slot * VID_AR_PKT_BYTES,
                        pkt_b);
                    ++issued;
                    drain_avail();
                }
            }
        }
        while (completed < total_pkts) drain_avail();
        noc_async_read_set_trid(0);
        st.prod_seq = base + total_pkts;
    }
}

// ------------------------------------------------------------------ ActionExpert NCRISC Gather (NoC-0)
// TP=2: 3 bf16 tiles (6,144 B) -> 2 pkts/core (4096 B + 2048 B)
// TP=4: 3 bfp8 tiles (3,264 B) -> 1 SINGLE pkt/core (3264 B <= 4352 B -> 2x fewer pkts & 1.88x less traffic!)
struct ActArNcriscState {
    uint32_t tp_size;
    uint32_t n_segs;
    RangeSeg segs[2];
    uint32_t prod_seq;
};

__attribute__((noinline, optimize("Os"))) inline void act_ar_ncrisc_init(
    ActArNcriscState& st, uint32_t tp_size, uint32_t sender_k) {
    st.tp_size = tp_size;
    st.n_segs = build_range_segs(tp_size, sender_k, 32u, st.segs);
    st.prod_seq = 0u;
}

__attribute__((noinline)) inline void act_ar_ncrisc_gather_bf16(
    ActArNcriscState& st,
    uint32_t local_base,
    uint32_t stage_addr,
    const uint8_t* wx,
    const uint8_t* wy,
    volatile tt_l1_ptr uint32_t* prod_ptr,
    volatile tt_l1_ptr uint32_t* cons_ptr) {
    const uint32_t pkts_per_w = (st.tp_size == 4u) ? 1u : 2u;
    for (uint32_t s = 0u; s < st.n_segs; ++s) {
        const uint32_t w_lo = st.segs[s].lo;
        const uint32_t w_hi = st.segs[s].hi;
        const uint32_t total_pkts = (w_hi - w_lo) * pkts_per_w;
        const uint32_t base = st.prod_seq;
        uint32_t issued = 0u, completed = 0u;
        uint32_t cons_seen = 0u;

        auto drain_avail = [&]() {
            while (completed < issued) {
                const uint32_t cslot = (base + completed) & (fabric_tp::AR_RING_SLOTS - 1u);
                if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + cslot)) break;
                invalidate_l1_cache();
                asm volatile("fence" ::: "memory");
                *prod_ptr = base + completed + 1u;
                ++completed;
            }
        };

        for (uint32_t w = w_lo; w < w_hi; ++w) {
            const uint32_t sx = wx[w], sy = wy[w];
            for (uint32_t p = 0u; p < pkts_per_w; ++p) {
                const uint32_t pkt_b = (pkts_per_w == 1u) ? 3264u : ((p == 0u) ? 4096u : 2048u);
                while ((issued - completed) >= fabric_tp::AR_RING_SLOTS) drain_avail();
                if (base + issued >= fabric_tp::AR_RING_SLOTS) {
                    const uint32_t need = base + issued + 1u - fabric_tp::AR_RING_SLOTS;
                    while (cons_seen < need) {
                        drain_avail();
                        invalidate_l1_cache();
                        asm volatile("" ::: "memory");
                        cons_seen = *cons_ptr;
                    }
                }
                const uint32_t slot = (base + issued) & (fabric_tp::AR_RING_SLOTS - 1u);
                noc_async_read_set_trid(1u + slot);
                noc_async_read(
                    get_noc_addr(sx, sy, local_base + p * 4096u),
                    stage_addr + slot * fabric_tp::AR_PKT_BYTES,
                    pkt_b);
                ++issued;
                drain_avail();
            }
        }
        while (completed < total_pkts) drain_avail();
        noc_async_read_set_trid(0);
        st.prod_seq = base + total_pkts;
    }
}

#if defined(COMPILE_FOR_BRISC)
// ------------------------------------------------------------------ Shared BRISC EDM Sender State (NoC-1)
struct LwBriscFabState {
    tt::tt_fabric::WorkerToFabricEdmSender conn;
    volatile tt_l1_ptr PACKET_HEADER_TYPE* h[2];
    uint32_t tp_size;
    uint32_t my_coord;
    uint32_t sender_k;
    uint32_t cnt_base;
    uint32_t peer_cnt_x;
    uint32_t peer_cnt_y;
    uint32_t n_segs;
    RangeSeg segs[2];
    uint32_t cons_seq;
    bool hello_done;
};

__attribute__((noinline, optimize("Os"))) inline void init_rot_hdrs(
    uint32_t hdr_base, bool dir_plus, uint32_t hops) {
    for (uint32_t q = 0u; q < fabric_tp::AR_RING_SLOTS; ++q) {
        volatile tt_l1_ptr PACKET_HEADER_TYPE* hq =
            reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(hdr_base + q * fabric_tp::FT_HDR_STRIDE);
        fabric_tp::ft_set_route(hq, dir_plus, hops);
    }
}

__attribute__((noinline, optimize("Os"))) inline void lw_fab_brisc_open(
    LwBriscFabState& st,
    uint32_t tp_size,
    uint32_t my_coord,
    uint32_t sender_k,
    uint32_t total_items,
    uint32_t cnt_base,
    uint32_t peer_cnt_x,
    uint32_t peer_cnt_y,
    uint32_t stage_addr,
    size_t fab_arg_idx) {
    st.tp_size = tp_size;
    st.my_coord = my_coord;
    st.sender_k = sender_k;
    st.cnt_base = cnt_base;
    st.peer_cnt_x = peer_cnt_x;
    st.peer_cnt_y = peer_cnt_y;
    st.cons_seq = 0u;
    st.hello_done = false;
    st.n_segs = build_range_segs(tp_size, sender_k, total_items, st.segs);

    PacketHeaderPool::reset();
    size_t idx = fab_arg_idx;
    st.conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(idx);
    st.conn.open_start();
    const uint32_t max_hops = (tp_size == 2u) ? 1u : 2u;
    const bool dir_plus = (tp_size == 2u) ? (my_coord == 0u) : (sender_k < 2u);
    for (uint32_t hh = 0u; hh < max_hops; ++hh) {
        st.h[hh] = PacketHeaderPool::allocate_header();
        fabric_tp::ft_set_route(st.h[hh], dir_plus, hh + 1u);
    }
    if (tp_size == 2u) {
        init_rot_hdrs(stage_addr + fabric_tp::AR_RING_BYTES, dir_plus, 1u);
    }
    st.conn.open_finish();

    const uint64_t peer_hello =
        get_noc_addr(peer_cnt_x, peer_cnt_y, fabric_tp::ft_cnt_addr(cnt_base, fabric_tp::FT_HELLO));
    for (uint32_t hh = 0u; hh < max_hops; ++hh) {
        st.h[hh]->to_noc_unicast_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{peer_hello, 1u, true});
        fabric_tp::ar_brisc_pkt(st.conn, st.h[hh], 0, 0);
    }
}

__attribute__((noinline, optimize("Os"))) inline void lw_fab_brisc_wait_hello(LwBriscFabState& st) {
    if (st.hello_done) return;
    const uint32_t expect = (st.tp_size == 2u) ? 1u : 2u;
    volatile tt_l1_ptr uint32_t* cnt = fabric_tp::ft_cnt_ptr(st.cnt_base, fabric_tp::FT_HELLO);
    volatile tt_l1_ptr uint32_t* base = fabric_tp::ft_cnt_ptr(st.cnt_base, fabric_tp::FT_HBASE);
    const uint32_t target = *base + expect;
    fabric_tp::ft_spin_ge(cnt, target);
    *base = target;
    st.hello_done = true;
}

__attribute__((noinline, optimize("Os"))) inline void lw_fab_brisc_close(LwBriscFabState& st) {
    if (!st.hello_done) lw_fab_brisc_wait_hello(st);
    st.conn.close();
}

FORCE_INLINE void emit_ring_pkt_sz(
    LwBriscFabState& st,
    uint32_t base,
    uint32_t j,
    uint32_t total_pkts,
    uint32_t stage_addr,
    uint32_t slot_stride,
    uint32_t hdr_base,
    uint64_t dst_noc,
    uint64_t peer_ar_cnt,
    uint32_t pkt_bytes,
    uint32_t& prod_seen,
    volatile tt_l1_ptr uint32_t* prod_ptr,
    volatile tt_l1_ptr uint32_t* cons_ptr) {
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
    const uint32_t slot = (base + j) & (fabric_tp::AR_RING_SLOTS - 1u);
    const uint32_t src_l1 = stage_addr + slot * slot_stride;
    volatile tt_l1_ptr PACKET_HEADER_TYPE* h =
        reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(hdr_base + slot * fabric_tp::FT_HDR_STRIDE);
    if (j + 1u == total_pkts) {
        h->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst_noc, peer_ar_cnt, 1u, true},
            pkt_bytes);
    } else {
        h->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst_noc}, pkt_bytes);
    }
    st.conn.wait_for_empty_write_slot();
    st.conn.send_current_slot_stateful_non_blocking<false>(
        src_l1, pkt_bytes, reinterpret_cast<uint32_t>(h));
}

__attribute__((noinline, optimize("Os"))) inline void wait_ar_epoch(LwBriscFabState& st) {
    const uint32_t expect = (st.tp_size == 2u) ? 1u : 2u;
    volatile tt_l1_ptr uint32_t* cnt = fabric_tp::ft_cnt_ptr(st.cnt_base, fabric_tp::FT_AR_CNT);
    volatile tt_l1_ptr uint32_t* base = fabric_tp::ft_cnt_ptr(st.cnt_base, fabric_tp::FT_AR_BASE);
    const uint32_t target = *base + expect;
    fabric_tp::ft_spin_ge(cnt, target);
    *base = target;
}

// Video DiT BRISC balanced-parity 4352-B bfp8 pipelined AllReduce streamer + epoch wait
template <uint32_t NCOL>
__attribute__((noinline)) inline void vid_ar_brisc_send_and_wait_pipelined(
    LwBriscFabState& st,
    uint32_t m_t,
    uint32_t peer_slot_base,
    uint32_t peer_stride,
    uint32_t stage_addr,
    const uint32_t* nocx,
    const uint32_t* nocy,
    volatile tt_l1_ptr uint32_t* prod_ptr,
    volatile tt_l1_ptr uint32_t* cons_ptr) {
    constexpr uint32_t N_VCOLS = 2u * NCOL;
    constexpr uint32_t BASE = 96u / N_VCOLS;
    constexpr uint32_t REM = 96u - BASE * N_VCOLS;
    if (!st.hello_done) lw_fab_brisc_wait_hello(st);

    VidSeg vsegs[2];
    const uint32_t nvsegs = build_vid_segs(st.tp_size, st.sender_k, vsegs);
    const uint64_t peer_ar_cnt =
        get_noc_addr(st.peer_cnt_x, st.peer_cnt_y, fabric_tp::ft_cnt_addr(st.cnt_base, fabric_tp::FT_AR_CNT));
    const uint32_t hdr_base = stage_addr + VID_AR_RING_BYTES;
    st.conn.setup_stateful_send_cmd_bufs<false>();

    const bool dir_plus = (st.tp_size == 2u) ? true : (st.sender_k < 2u);
    for (uint32_t s = 0u; s < nvsegs; ++s) {
        const uint32_t vc_start = vsegs[s].vc_start;
        const uint32_t vc_step = vsegs[s].vc_step;
        const uint32_t total_pkts = vid_seg_total_pkts<NCOL>(vc_start, vc_step, m_t);
        const uint32_t dst_base = peer_slot_base + vsegs[s].peer_slot * peer_stride;
        const uint32_t base = st.cons_seq;
        uint32_t prod_seen = base;
        init_rot_hdrs(hdr_base, dir_plus, vsegs[s].hops);

        uint32_t j = 0u;
        const uint32_t vc_last = vc_start + ((N_VCOLS - 1u - vc_start) / vc_step) * vc_step;
        for (int32_t vci = static_cast<int32_t>(vc_last); vci >= static_cast<int32_t>(vc_start);
             vci -= static_cast<int32_t>(vc_step)) {
            const uint32_t vc = static_cast<uint32_t>(vci);
            const uint32_t grp = (vc < NCOL) ? 1u : 0u;
            const uint32_t lx = (vc < NCOL) ? vc : (vc - NCOL);
            const uint32_t dx = nocx[lx];
            const uint32_t np = BASE + ((vc < REM) ? 1u : 0u);
            for (uint32_t rs = 4u; rs-- > 0u;) {
                if (m_t <= rs) continue;
                const uint32_t r_cnt = ((m_t - 1u - rs) >> 2) + 1u;
                const uint32_t dy = nocy[(grp == 1u) ? (5u + rs) : rs];
                const uint32_t n_tiles = r_cnt * np;
                const uint32_t npkts = (n_tiles + 3u) >> 2;
                for (uint32_t p = 0u; p < npkts; ++p, ++j) {
                    const uint32_t rem_t = n_tiles - (p << 2);
                    const uint32_t pkt_b = ((rem_t >= 4u) ? 4u : rem_t) * 1088u;
                    const uint64_t dst_noc = get_noc_addr(dx, dy, dst_base + p * VID_AR_PKT_BYTES);
                    emit_ring_pkt_sz(
                        st, base, j, total_pkts, stage_addr, VID_AR_PKT_BYTES, hdr_base, dst_noc, peer_ar_cnt,
                        pkt_b, prod_seen, prod_ptr, cons_ptr);
                }
            }
        }
        noc_async_writes_flushed();
        asm volatile("fence" ::: "memory");
        *cons_ptr = base + total_pkts;
        st.cons_seq = base + total_pkts;
    }
    wait_ar_epoch(st);
}

// ActionExpert BRISC 192 KB bf16 AllReduce streamer (4096B + 2048B = 2 pkts/core) + epoch wait
__attribute__((noinline)) inline void act_ar_brisc_send_and_wait_bf16(
    LwBriscFabState& st,
    uint32_t peer_slot_base,
    uint32_t peer_stride,
    uint32_t stage_addr,
    const uint8_t* wx,
    const uint8_t* wy,
    volatile tt_l1_ptr uint32_t* prod_ptr,
    volatile tt_l1_ptr uint32_t* cons_ptr) {
    if (!st.hello_done) lw_fab_brisc_wait_hello(st);

    const uint64_t peer_ar_cnt =
        get_noc_addr(st.peer_cnt_x, st.peer_cnt_y, fabric_tp::ft_cnt_addr(st.cnt_base, fabric_tp::FT_AR_CNT));
    const uint32_t hdr_base = stage_addr + fabric_tp::AR_RING_BYTES;
    st.conn.setup_stateful_send_cmd_bufs<false>();

    const bool dir_plus = (st.tp_size == 2u) ? true : (st.sender_k < 2u);
    const uint32_t pkts_per_w = (st.tp_size == 4u) ? 1u : 2u;
    for (uint32_t s = 0u; s < st.n_segs; ++s) {
        const uint32_t w_lo = st.segs[s].lo;
        const uint32_t w_hi = st.segs[s].hi;
        const uint32_t total_pkts = (w_hi - w_lo) * pkts_per_w;
        const uint32_t dst_base = peer_slot_base + st.segs[s].peer_slot * peer_stride;
        const uint32_t base = st.cons_seq;
        uint32_t prod_seen = base;
        init_rot_hdrs(hdr_base, dir_plus, st.segs[s].hops);

        uint32_t j = 0u;
        for (uint32_t w = w_lo; w < w_hi; ++w) {
            const uint32_t dx = wx[w], dy = wy[w];
            for (uint32_t p = 0u; p < pkts_per_w; ++p, ++j) {
                const uint32_t pkt_b = (pkts_per_w == 1u) ? 3264u : ((p == 0u) ? 4096u : 2048u);
                const uint64_t dst_noc = get_noc_addr(dx, dy, dst_base + p * 4096u);
                emit_ring_pkt_sz(
                    st, base, j, total_pkts, stage_addr, fabric_tp::AR_PKT_BYTES, hdr_base, dst_noc, peer_ar_cnt,
                    pkt_b, prod_seen, prod_ptr, cons_ptr);
            }
        }
        noc_async_writes_flushed();
        asm volatile("fence" ::: "memory");
        *cons_ptr = base + total_pkts;
        st.cons_seq = base + total_pkts;
    }
    wait_ar_epoch(st);
}

// 1-packet (2048 B) Hub RMS-stat exchange supporting concurrent Q (link 0: k=0/2) and K (link 1: k=1/3)!
__attribute__((noinline, optimize("Os"))) inline void lw_stat_brisc_exchange(
    LwBriscFabState& st,
    uint32_t src_stage_l1,
    uint32_t peer_hub_x,
    uint32_t peer_hub_y,
    uint32_t peer_hub_slot_base,
    uint32_t stat_bytes,
    uint32_t cnt_word,
    uint32_t base_word) {
    if (!st.hello_done) lw_fab_brisc_wait_hello(st);

    const uint64_t peer_stat_cnt =
        get_noc_addr(st.peer_cnt_x, st.peer_cnt_y, fabric_tp::ft_cnt_addr(st.cnt_base, cnt_word));

    if (st.tp_size == 2u) {
        const uint64_t dst0 = get_noc_addr(peer_hub_x, peer_hub_y, peer_hub_slot_base);
        st.h[0]->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst0, peer_stat_cnt, 1u, true},
            stat_bytes);
        fabric_tp::ar_brisc_pkt(st.conn, st.h[0], src_stage_l1, stat_bytes);
    } else if (st.sender_k < 2u) {
        const uint64_t dst_far = get_noc_addr(peer_hub_x, peer_hub_y, peer_hub_slot_base + 1u * 4096u);
        const uint64_t dst_near = get_noc_addr(peer_hub_x, peer_hub_y, peer_hub_slot_base + 2u * 4096u);
        st.h[1]->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst_far, peer_stat_cnt, 1u, true},
            stat_bytes);
        fabric_tp::ar_brisc_pkt(st.conn, st.h[1], src_stage_l1, stat_bytes);
        st.h[0]->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst_near, peer_stat_cnt, 1u, true},
            stat_bytes);
        fabric_tp::ar_brisc_pkt(st.conn, st.h[0], src_stage_l1, stat_bytes);
    } else {
        const uint64_t dst_near = get_noc_addr(peer_hub_x, peer_hub_y, peer_hub_slot_base + 0u * 4096u);
        st.h[0]->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst_near, peer_stat_cnt, 1u, true},
            stat_bytes);
        fabric_tp::ar_brisc_pkt(st.conn, st.h[0], src_stage_l1, stat_bytes);
    }
    noc_async_writes_flushed();

    const uint32_t expect = (st.tp_size == 2u) ? 1u : ((st.sender_k < 2u) ? 1u : 2u);
    volatile tt_l1_ptr uint32_t* cnt = fabric_tp::ft_cnt_ptr(st.cnt_base, cnt_word);
    volatile tt_l1_ptr uint32_t* base = fabric_tp::ft_cnt_ptr(st.cnt_base, base_word);
    const uint32_t target = *base + expect;
    fabric_tp::ft_spin_ge(cnt, target);
    *base = target;
}
#endif  // COMPILE_FOR_BRISC

}  // namespace lw_tp_fab
