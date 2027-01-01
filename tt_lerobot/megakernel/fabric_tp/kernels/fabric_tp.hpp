// SPDX-License-Identifier: Apache-2.0
//
// Reusable Blackhole Multi-Chip Persistent Megakernel Fabric AllReduce Library (TP=2 1x2 & TP=4 1x4 Ring).
//
// Architecture:
//   - Zero-DRAM L1-to-L1 AllReduce over Blackhole 1D Fabric (FABRIC_1D for TP=2, FABRIC_1D_RING for TP=4):
//     * TP=2: 2 Row-WF_Y sender cores (k=0 link 0 -> West half, k=1 link 1 -> East half), 1-hop full-duplex.
//     * TP=4: 4 Row-WF_Y sender cores (k=0/1 +1 link 0/1, k=2/3 -1 link 0/1), 1-hop + 2-hop direct all-to-all.
//   - Dual-NoC pipeline on each sender core:
//     * NCRISC (NoC-0): trid-pipelined (depth 8) L1 reads of 4096 B tile pairs from local compute cores into
//       an 8-slot staging ring at A + stage_off, advancing S_AR_PROD.
//     * BRISC (NoC-1): streams 4096 B packets from the staging ring to the EDM router directly into each peer
//       chip's exact destination owner core L1 (handling QuietBox 2's Chip 2 east_x=5 vs Chip 3 east_x=6
//       asymmetry via per-chip PairMap LUTs with ZERO extra copies!).
//   - Strict monotonic wrap-safe epoch counters in persistent L1 shard (never reset; survives infinite Metal
//     trace replays!) + boot HELLO handshake + double-buffered peer partial slots (slot = ar_idx & 1).
#pragma once

#include <cstdint>
#include <type_traits>
#include "api/dataflow/dataflow_api.h"
#if defined(COMPILE_FOR_BRISC)
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#endif

namespace fabric_tp {

constexpr uint32_t FT_STRIDE = 16;  // 16B stride per counter word (L1 atomic safe)
constexpr uint32_t FT_HELLO = 0;    // monotonic boot handshake counter
constexpr uint32_t FT_HBASE = 1;    // boot handshake epoch base
constexpr uint32_t FT_AR_CNT = 2;   // monotonic AllReduce arrival counter
constexpr uint32_t FT_AR_BASE = 3;  // AllReduce arrival epoch base

constexpr uint32_t AR_RING_SLOTS = 8;
constexpr uint32_t AR_PKT_BYTES = 4096;  // 2 bf16 tiles = 4096 B <= 4352 B max 1D fabric payload!
constexpr uint32_t AR_RING_BYTES = AR_RING_SLOTS * AR_PKT_BYTES;  // 32,768 B
constexpr uint32_t AR_BFP8_PAIR_BYTES = 2176;  // 2 bfp8 tiles = 2 * 1088 B
constexpr uint32_t AR_BFP8_PKT_BYTES = 4352;   // 4 bfp8 tiles = 4 * 1088 B (exact BH fabric max payload!)
constexpr uint32_t AR_BFP8_RING_BYTES = AR_RING_SLOTS * AR_BFP8_PKT_BYTES;  // 34,816 B
constexpr uint32_t AR_MAX_PAIRS = 128;   // supports hidden size up to 8192 (D_T=256, 128 pairs)

// Compute 50/50 West/East split owner column & local pair offset for any (n_pairs, ncol, east_x).
struct PairMap {
    uint8_t col[AR_MAX_PAIRS];
    uint8_t off[AR_MAX_PAIRS];  // local pair index within col (byte offset = off * 4096)
};

__attribute__((noinline, optimize("Os"))) inline void build_pair_map(
    PairMap& pm, uint32_t n_pairs, uint32_t ncol, uint32_t east_x) {
    const uint32_t half = n_pairs >> 1;
    uint32_t p = 0;
    for (uint32_t x = 0; x < ncol; ++x) {
        uint32_t np = 0;
        if (x < east_x) {
            np = half / east_x + (x < (half % east_x) ? 1u : 0u);
        } else {
            const uint32_t ne = ncol - east_x;
            const uint32_t lx = x - east_x;
            np = half / ne + (lx < (half % ne) ? 1u : 0u);
        }
        for (uint32_t j = 0; j < np; ++j, ++p) {
            pm.col[p] = static_cast<uint8_t>(x);
            pm.off[p] = static_cast<uint8_t>(j);
        }
    }
}

// Segment descriptor for one (destination hop, pair range [p_lo, p_hi)) stream of a sender core.
struct ArSeg {
    uint32_t hops;       // 1 or 2
    uint32_t dst_coord;  // destination chip coord (0..TP-1)
    uint32_t p_lo;       // inclusive start pair index
    uint32_t p_hi;       // exclusive end pair index
};

// Build sender k's transmission segments for TP=2 (1 segment) or TP=4 (2 segments: 2-hop first, then 1-hop).
__attribute__((noinline, optimize("Os"))) inline uint32_t build_sender_segs(
    uint32_t tp_size, uint32_t my_coord, uint32_t k, uint32_t n_pairs, ArSeg out[2]) {
    const uint32_t half = n_pairs >> 1;
    const uint32_t qtr = n_pairs >> 2;
    if (tp_size == 2) {
        const uint32_t p_lo = (k == 0) ? 0u : half;
        out[0] = ArSeg{1u, my_coord ^ 1u, p_lo, p_lo + half};
        return 1u;
    }
    // TP=4 ring:
    //   k=0 (+1, L0): West 1-hop to (c+1)%4, West-lo [0..qtr) 2-hop to (c+2)%4
    //   k=1 (+1, L1): East 1-hop to (c+1)%4, East-lo [half..half+qtr) 2-hop to (c+2)%4
    //   k=2 (-1, L0): West 1-hop to (c+3)%4, West-hi [qtr..half) 2-hop to (c+2)%4
    //   k=3 (-1, L1): East 1-hop to (c+3)%4, East-hi [half+qtr..n_pairs) 2-hop to (c+2)%4
    const uint32_t d = (k < 2) ? 1u : 3u;  // +1 or -1 mod 4
    const uint32_t h_base = (k & 1u) ? half : 0u;
    const uint32_t far_lo = h_base + ((k < 2) ? 0u : qtr);
    out[0] = ArSeg{2u, (my_coord + 2u) & 3u, far_lo, far_lo + qtr};
    out[1] = ArSeg{1u, (my_coord + d) & 3u, h_base, h_base + half};
    return 2u;
}

FORCE_INLINE uint32_t ft_cnt_addr(uint32_t cnt_base, uint32_t w) { return cnt_base + w * FT_STRIDE; }
FORCE_INLINE volatile tt_l1_ptr uint32_t* ft_cnt_ptr(uint32_t cnt_base, uint32_t w) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ft_cnt_addr(cnt_base, w));
}

FORCE_INLINE void ft_spin_ge(volatile tt_l1_ptr uint32_t* p, uint32_t target) {
    while (true) {
        invalidate_l1_cache();
        asm volatile("" ::: "memory");
        if (static_cast<int32_t>(*p - target) >= 0) {
            return;
        }
    }
}

// ------------------------------------------------------------------ NCRISC (NoC-0) Local L1 Gather
struct ArNcriscState {
    uint32_t tp_size;
    uint32_t my_coord;
    uint32_t sender_k;
    uint32_t n_segs;
    ArSeg segs[2];
    PairMap src_pm;
    PairMap dst_pm[2];
    uint32_t prod_seq;
};

__attribute__((noinline, optimize("Os"))) inline void ar_ncrisc_init(
    ArNcriscState& st,
    uint32_t tp_size,
    uint32_t my_coord,
    uint32_t sender_k,
    uint32_t n_pairs,
    uint32_t ncol,
    uint32_t my_east_x) {
    st.tp_size = tp_size;
    st.my_coord = my_coord;
    st.sender_k = sender_k;
    st.n_segs = build_sender_segs(tp_size, my_coord, sender_k, n_pairs, st.segs);
    build_pair_map(st.src_pm, n_pairs, ncol, my_east_x);
    st.prod_seq = 0;
}

__attribute__((noinline, optimize("Os"))) inline void ar_ncrisc_init_bfp8(
    ArNcriscState& st,
    uint32_t tp_size,
    uint32_t my_coord,
    uint32_t sender_k,
    uint32_t n_pairs,
    uint32_t ncol,
    const uint32_t* all_east_x) {
    ar_ncrisc_init(st, tp_size, my_coord, sender_k, n_pairs, ncol, all_east_x[my_coord]);
    for (uint32_t s = 0; s < st.n_segs; ++s) {
        build_pair_map(st.dst_pm[s], n_pairs, ncol, all_east_x[st.segs[s].dst_coord]);
    }
}

__attribute__((noinline, optimize("Os"))) inline uint32_t ar_bfp8_seg_groups(
    const PairMap& src_pm, const PairMap& dst_pm, uint32_t p_lo, uint32_t p_hi) {
    uint32_t n_grps = 0u;
    uint32_t p = p_hi;
    while (p > p_lo) {
        const bool pair2 = (p >= p_lo + 2u) &&
                           (src_pm.col[p - 2u] == src_pm.col[p - 1u]) &&
                           (dst_pm.col[p - 2u] == dst_pm.col[p - 1u]);
        p = pair2 ? (p - 2u) : (p - 1u);
        ++n_grps;
    }
    return n_grps;
}

// Gather all local partial pairs for rows [0..n_rows) into 8-slot staging ring `stage_addr` (zero divisions!).
__attribute__((noinline, flatten)) inline void ar_ncrisc_gather(
    ArNcriscState& st,
    uint32_t n_rows,
    uint32_t local_base,
    uint32_t stage_addr,
    const uint32_t* nocx,
    const uint32_t* nocy,
    volatile tt_l1_ptr uint32_t* prod_ptr,
    volatile tt_l1_ptr uint32_t* cons_ptr) {
    for (uint32_t s = 0; s < st.n_segs; ++s) {
        const uint32_t p_lo = st.segs[s].p_lo;
        const uint32_t p_hi = st.segs[s].p_hi;
        const uint32_t total_pkts = n_rows * (p_hi - p_lo);
        const uint32_t base = st.prod_seq;
        uint32_t issued = 0, completed = 0;
        uint32_t cur_row = 0, cur_p = p_lo;
        uint32_t cons_seen = 0u;

        while (completed < total_pkts) {
            while (issued < total_pkts && (issued - completed) < AR_RING_SLOTS) {
                if (base + issued >= AR_RING_SLOTS) {
                    const uint32_t need = base + issued + 1u - AR_RING_SLOTS;
                    if (cons_seen < need) {
                        invalidate_l1_cache();
                        asm volatile("" ::: "memory");
                        cons_seen = *cons_ptr;
                        if (cons_seen < need) {
                            break;
                        }
                    }
                }
                const uint32_t sx = nocx[st.src_pm.col[cur_p]];
                const uint32_t sy = nocy[cur_row];
                const uint32_t src_l1 = local_base + static_cast<uint32_t>(st.src_pm.off[cur_p]) * AR_PKT_BYTES;
                const uint32_t slot = (base + issued) & (AR_RING_SLOTS - 1u);
                noc_async_read_set_trid(1u + slot);
                noc_async_read(get_noc_addr(sx, sy, src_l1), stage_addr + slot * AR_PKT_BYTES, AR_PKT_BYTES);
                ++issued;
                if (++cur_p == p_hi) {
                    cur_p = p_lo;
                    ++cur_row;
                }
            }
            const uint32_t cslot = (base + completed) & (AR_RING_SLOTS - 1u);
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

// Per-column pipelined gather (reverse pair order: 5/6-pair fast columns FIRST, 7-pair stragglers LAST!).
// Waits on `col_rdy_ptr[col * stride_words] >= col_rdy_target` ONLY once per column before reading that column,
// overlapping ~50-60% of Fabric AllReduce with the straggler columns' matmul!
__attribute__((noinline, flatten)) inline void ar_ncrisc_gather_pipelined(
    ArNcriscState& st,
    uint32_t n_rows,
    uint32_t local_base,
    uint32_t stage_addr,
    const uint32_t* nocx,
    const uint32_t* nocy,
    volatile tt_l1_ptr uint32_t* prod_ptr,
    volatile tt_l1_ptr uint32_t* cons_ptr,
    volatile tt_l1_ptr uint32_t* col_rdy_base,
    uint32_t col_rdy_stride_u32,
    uint32_t col_rdy_target) {
    uint32_t col_ready_mask = 0u;
    for (uint32_t s = 0; s < st.n_segs; ++s) {
        const uint32_t p_lo = st.segs[s].p_lo;
        const uint32_t p_hi = st.segs[s].p_hi;
        const uint32_t total_pkts = n_rows * (p_hi - p_lo);
        const uint32_t base = st.prod_seq;
        uint32_t issued = 0, completed = 0;
        uint32_t cur_p = p_hi - 1u;
        uint32_t cur_row = 0;
        uint32_t cons_seen = 0u;

        while (completed < total_pkts) {
            while (issued < total_pkts && (issued - completed) < AR_RING_SLOTS) {
                if (base + issued >= AR_RING_SLOTS) {
                    const uint32_t need = base + issued + 1u - AR_RING_SLOTS;
                    if (cons_seen < need) {
                        invalidate_l1_cache();
                        asm volatile("" ::: "memory");
                        cons_seen = *cons_ptr;
                        if (cons_seen < need) {
                            break;
                        }
                    }
                }
                const uint32_t col = st.src_pm.col[cur_p];
                if ((col_ready_mask & (1u << col)) == 0u) {
                    invalidate_l1_cache();
                    asm volatile("" ::: "memory");
                    if (col_rdy_base[col * col_rdy_stride_u32] < col_rdy_target) {
                        break;  // keep draining completed trids to BRISC while straggler column finishes!
                    }
                    col_ready_mask |= (1u << col);
                }
                const uint32_t sx = nocx[col];
                const uint32_t sy = nocy[cur_row];
                const uint32_t src_l1 = local_base + static_cast<uint32_t>(st.src_pm.off[cur_p]) * AR_PKT_BYTES;
                const uint32_t slot = (base + issued) & (AR_RING_SLOTS - 1u);
                noc_async_read_set_trid(1u + slot);
                noc_async_read(get_noc_addr(sx, sy, src_l1), stage_addr + slot * AR_PKT_BYTES, AR_PKT_BYTES);
                ++issued;
                if (++cur_row == n_rows) {
                    cur_row = 0;
                    if (cur_p > p_lo) --cur_p;
                }
            }
            const uint32_t cslot = (base + completed) & (AR_RING_SLOTS - 1u);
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

// Per-column pipelined bfp8 4352-B coalesced gather (1.88x less wire traffic, ~1.85x fewer pkts!).
__attribute__((noinline)) inline void ar_ncrisc_gather_pipelined_bfp8(
    ArNcriscState& st,
    uint32_t n_rows,
    uint32_t local_base,
    uint32_t stage_addr,
    const uint32_t* nocx,
    const uint32_t* nocy,
    volatile tt_l1_ptr uint32_t* prod_ptr,
    volatile tt_l1_ptr uint32_t* cons_ptr,
    volatile tt_l1_ptr uint32_t* col_rdy_base,
    uint32_t col_rdy_stride_u32,
    uint32_t col_rdy_target) {
    uint32_t col_ready_mask = 0u;
    for (uint32_t s = 0; s < st.n_segs; ++s) {
        const uint32_t p_lo = st.segs[s].p_lo;
        const uint32_t p_hi = st.segs[s].p_hi;
        const uint32_t total_pkts = n_rows * ar_bfp8_seg_groups(st.src_pm, st.dst_pm[s], p_lo, p_hi);
        const uint32_t base = st.prod_seq;
        uint32_t issued = 0u, completed = 0u;
        uint32_t cons_seen = 0u;

        auto drain = [&]() {
            while (completed < issued) {
                const uint32_t cslot = (base + completed) & (AR_RING_SLOTS - 1u);
                if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + cslot)) break;
                invalidate_l1_cache();
                asm volatile("fence" ::: "memory");
                *prod_ptr = base + completed + 1u;
                ++completed;
            }
        };

        uint32_t p = p_hi;
        while (p > p_lo) {
            const bool pair2 = (p >= p_lo + 2u) &&
                               (st.src_pm.col[p - 2u] == st.src_pm.col[p - 1u]) &&
                               (st.dst_pm[s].col[p - 2u] == st.dst_pm[s].col[p - 1u]);
            const uint32_t p_use = pair2 ? (p - 2u) : (p - 1u);
            const uint32_t pkt_b = pair2 ? AR_BFP8_PKT_BYTES : AR_BFP8_PAIR_BYTES;
            p = p_use;

            const uint32_t col = st.src_pm.col[p_use];
            if ((col_ready_mask & (1u << col)) == 0u) {
                while (true) {
                    drain();
                    invalidate_l1_cache();
                    asm volatile("" ::: "memory");
                    if (col_rdy_base[col * col_rdy_stride_u32] >= col_rdy_target) break;
                }
                col_ready_mask |= (1u << col);
            }
            const uint32_t sx = nocx[col];
            const uint32_t src_l1 = local_base + static_cast<uint32_t>(st.src_pm.off[p_use]) * AR_BFP8_PAIR_BYTES;
            for (uint32_t row = 0u; row < n_rows; ++row) {
                while ((issued - completed) >= AR_RING_SLOTS) drain();
                if (base + issued >= AR_RING_SLOTS) {
                    const uint32_t need = base + issued + 1u - AR_RING_SLOTS;
                    while (cons_seen < need) {
                        drain();
                        invalidate_l1_cache();
                        asm volatile("" ::: "memory");
                        cons_seen = *cons_ptr;
                    }
                }
                const uint32_t slot = (base + issued) & (AR_RING_SLOTS - 1u);
                noc_async_read_set_trid(1u + slot);
                noc_async_read(get_noc_addr(sx, nocy[row], src_l1), stage_addr + slot * AR_BFP8_PKT_BYTES, pkt_b);
                ++issued;
                drain();
            }
        }
        while (completed < total_pkts) drain();
        noc_async_read_set_trid(0);
        st.prod_seq = base + total_pkts;
    }
}

#if defined(COMPILE_FOR_BRISC)
// ------------------------------------------------------------------ BRISC (NoC-1) Fabric Sender + Epoch Wait
constexpr uint32_t FT_HDR_STRIDE = sizeof(PACKET_HEADER_TYPE);

template <typename RT, typename = void>
struct ft_has_2d_codec : std::false_type {};
template <typename RT>
struct ft_has_2d_codec<RT, std::void_t<decltype(std::declval<const RT*>()->mesh_x_size)>> : std::true_type {};

template <typename RT, typename HDR>
__attribute__((noinline, optimize("Os"))) inline void ft_set_route_2d_impl(
    const tt_l1_ptr RT* rt,
    volatile tt_l1_ptr HDR* hdr,
    bool dir_plus,
    uint32_t hops) {
    if constexpr (ft_has_2d_codec<RT>::value) {
        // Newer tt-metal: coordinate-indexed 2D route map (Routing2DCodec)
        const uint32_t y_sz = rt->mesh_y_size;
        const uint32_t x_sz = rt->mesh_x_size;
        const uint32_t my_x = rt->my_mesh_coord_x;
        const uint32_t map_bytes = y_sz + x_sz;
        for (uint32_t i = 0u; i < map_bytes; ++i) {
            hdr->route_buffer[i] = 0u;
        }
        const uint32_t step = dir_plus ? 1u : (x_sz - 1u);
        const uint8_t fwd_act = dir_plus ? 0x01u : 0x02u;  // ACTION_EAST / ACTION_WEST
        uint32_t cur_x = my_x;
        for (uint32_t h = 1u; h < hops; ++h) {
            cur_x = (cur_x + step) % x_sz;
            hdr->route_buffer[y_sz + cur_x] = fwd_act;
        }
        cur_x = (cur_x + step) % x_sz;
        hdr->route_buffer[y_sz + cur_x] = 0x20u;  // ACTION_LOCAL_DELIVER
        hdr->dst_start_node_id = (static_cast<uint32_t>(rt->my_mesh_id) << 16) | cur_x;
        hdr->mcast_params_64 = 0u;
        hdr->routing_fields.value = 0u;
    } else {
        // tt-metal 668c290: hop-indexed 2D HybridMeshPacketHeader route_buffer
        const uint32_t my_dev = static_cast<uint32_t>(rt->my_device_id);
        const uint32_t dst_dev = (my_dev + (dir_plus ? hops : (4u - (hops & 3u)))) & 3u;
        hdr->dst_start_node_id = (static_cast<uint32_t>(rt->my_mesh_id) << 16) | dst_dev;
        hdr->mcast_params_64 = 0u;
        hdr->is_mcast_active = 0u;
        hdr->routing_fields.value = 0u;
        if (dir_plus) {
            hdr->routing_fields.branch_east_offset = 1u;
        } else {
            hdr->routing_fields.branch_west_offset = 1u;
        }
        const uint8_t fwd_cmd = dir_plus ? 0x01u : 0x02u;   // FORWARD_EAST / FORWARD_WEST
        const uint8_t stop_cmd = dir_plus ? 0x02u : 0x01u;  // opposite direction terminates at dst
        for (uint32_t i = 0u; i + 1u < hops; ++i) {
            hdr->route_buffer[i] = fwd_cmd;
        }
        hdr->route_buffer[hops - 1u] = stop_cmd;
        for (uint32_t i = hops; i < sizeof(hdr->route_buffer); ++i) {
            hdr->route_buffer[i] = 0u;
        }
    }
}

// Program unicast route on either 1D LowLatencyPacketHeader (TP=2 FABRIC_1D) or 2D HybridMeshPacketHeader
// (TP=4 1x4 FABRIC_2D_TORUS_X ring, giving explicit +1 EAST vs -1 WEST directional control for 2-hop balance).
__attribute__((noinline, optimize("Os"))) inline void ft_set_route(
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr,
    bool dir_plus,
    uint32_t hops) {
#if defined(FABRIC_2D)
    const auto* rt = reinterpret_cast<const tt_l1_ptr routing_l1_info_t*>(ROUTING_TABLE_BASE);
    ft_set_route_2d_impl(rt, hdr, dir_plus, hops);
#else
    (void)dir_plus;
    fabric_set_unicast_route<false>(
        reinterpret_cast<volatile tt_l1_ptr tt::tt_fabric::LowLatencyPacketHeader*>(hdr),
        static_cast<uint16_t>(hops));
#endif
}

struct ArBriscState {
    tt::tt_fabric::WorkerToFabricEdmSender conn;
    volatile tt_l1_ptr PACKET_HEADER_TYPE* h[2];  // h[0]=1-hop, h[1]=2-hop
    uint32_t tp_size;
    uint32_t my_coord;
    uint32_t sender_k;
    uint32_t cnt_base;
    uint32_t peer_cnt_x;
    uint32_t peer_cnt_y;
    uint32_t n_segs;
    ArSeg segs[2];
    PairMap src_pm;
    PairMap dst_pm[2];  // destination chip's PairMap for seg 0 (and seg 1 on TP=4)
    uint32_t cons_seq;
    bool hello_done;
};

FORCE_INLINE void ar_brisc_pkt(
    tt::tt_fabric::WorkerToFabricEdmSender& conn,
    volatile tt_l1_ptr PACKET_HEADER_TYPE* h,
    uint32_t src_addr,
    uint32_t bytes) {
    conn.wait_for_empty_write_slot();
    if (bytes) {
        conn.send_payload_without_header_non_blocking_from_address(src_addr, bytes);
    }
    conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(h), sizeof(PACKET_HEADER_TYPE));
}

// Open EDM fabric connection, allocate 1-hop (+ 2-hop for TP=4) headers, build per-peer PairMaps,
// and immediately send boot HELLO atomic increment(s) to peer sender core(s).
__attribute__((noinline, optimize("Os"))) inline void ar_brisc_open(
    ArBriscState& st,
    uint32_t tp_size,
    uint32_t my_coord,
    uint32_t sender_k,
    uint32_t n_pairs,
    uint32_t ncol,
    const uint32_t* all_east_x,  // [tp_size] east_x per mesh coord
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
    st.cons_seq = 0;
    st.hello_done = false;
    st.n_segs = build_sender_segs(tp_size, my_coord, sender_k, n_pairs, st.segs);
    build_pair_map(st.src_pm, n_pairs, ncol, all_east_x[my_coord]);
    for (uint32_t s = 0; s < st.n_segs; ++s) {
        build_pair_map(st.dst_pm[s], n_pairs, ncol, all_east_x[st.segs[s].dst_coord]);
    }

    PacketHeaderPool::reset();
    size_t idx = fab_arg_idx;
    st.conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(idx);
    st.conn.open_start();
    const uint32_t max_hops = (tp_size == 2) ? 1u : 2u;
    const bool dir_plus = (tp_size == 2) ? true : (sender_k < 2u);
    for (uint32_t hh = 0; hh < max_hops; ++hh) {
        st.h[hh] = PacketHeaderPool::allocate_header();
        ft_set_route(st.h[hh], dir_plus, hh + 1u);
    }
    st.conn.open_finish();

    const uint64_t peer_hello = get_noc_addr(peer_cnt_x, peer_cnt_y, ft_cnt_addr(cnt_base, FT_HELLO));
    for (uint32_t hh = 0; hh < max_hops; ++hh) {
        st.h[hh]->to_noc_unicast_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{peer_hello, 1u, true});
        ar_brisc_pkt(st.conn, st.h[hh], 0, 0);
    }
}

__attribute__((noinline, optimize("Os"))) inline void ar_brisc_wait_hello(ArBriscState& st) {
    if (st.hello_done) {
        return;
    }
    const uint32_t expect = (st.tp_size == 2) ? 1u : 2u;
    volatile tt_l1_ptr uint32_t* cnt = ft_cnt_ptr(st.cnt_base, FT_HELLO);
    volatile tt_l1_ptr uint32_t* base = ft_cnt_ptr(st.cnt_base, FT_HBASE);
    const uint32_t target = *base + expect;
    ft_spin_ge(cnt, target);
    *base = target;
    st.hello_done = true;
}

// Stream all packets for this AllReduce from `stage_addr` directly into peer compute cores' L1 at
// `peer_dst_base + dst_pm.off[p] * 4096`, fuse atomic inc on each segment's last packet, and wait
// for all peer segments targeting this sender core to land in our local L1!
__attribute__((noinline, flatten)) inline void ar_brisc_send_and_wait(
    ArBriscState& st,
    uint32_t n_rows,
    uint32_t peer_dst_base,
    uint32_t stage_addr,
    const uint32_t* nocx,
    const uint32_t* nocy,
    volatile tt_l1_ptr uint32_t* prod_ptr,
    volatile tt_l1_ptr uint32_t* cons_ptr) {
    if (!st.hello_done) {
        ar_brisc_wait_hello(st);
    }
    const uint64_t peer_ar_cnt = get_noc_addr(st.peer_cnt_x, st.peer_cnt_y, ft_cnt_addr(st.cnt_base, FT_AR_CNT));

#ifdef FT_STATEFUL_NONBLOCK
#ifdef FT_POSTED
    constexpr bool FT_POST = true;
#else
    constexpr bool FT_POST = false;
#endif
    // Rotating headers in local L1 (stage_addr + AR_RING_BYTES, 8 * 64 B = 512 B) for non-blocking pipelining!
    const uint32_t hdr_base = stage_addr + AR_RING_BYTES;
    st.conn.setup_stateful_send_cmd_bufs<FT_POST>();
#endif

    for (uint32_t s = 0; s < st.n_segs; ++s) {
        const uint32_t p_lo = st.segs[s].p_lo;
        const uint32_t p_hi = st.segs[s].p_hi;
        const uint32_t total_pkts = n_rows * (p_hi - p_lo);
        const uint32_t base = st.cons_seq;
        uint32_t prod_seen = base;
        volatile tt_l1_ptr PACKET_HEADER_TYPE* h_tmpl = st.h[st.segs[s].hops - 1u];

#ifdef FT_STATEFUL_NONBLOCK
        const bool dir_plus = (st.tp_size == 2u) ? true : (st.sender_k < 2u);
        for (uint32_t q = 0; q < AR_RING_SLOTS; ++q) {
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hq =
                reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(hdr_base + q * FT_HDR_STRIDE);
            ft_set_route(hq, dir_plus, st.segs[s].hops);
        }
#endif

        uint32_t j = 0;
        for (uint32_t row = 0; row < n_rows; ++row) {
            const uint32_t dy = nocy[row];
            for (uint32_t p = p_lo; p < p_hi; ++p, ++j) {
                const uint32_t want = base + j + 1u;
                while (prod_seen < want) {
                    invalidate_l1_cache();
                    asm volatile("" ::: "memory");
                    prod_seen = *prod_ptr;
                }
                const uint32_t dx = nocx[st.dst_pm[s].col[p]];
                const uint32_t dst_l1 = peer_dst_base + static_cast<uint32_t>(st.dst_pm[s].off[p]) * AR_PKT_BYTES;
                const uint64_t dst_noc = get_noc_addr(dx, dy, dst_l1);
                const uint32_t slot = (base + j) & (AR_RING_SLOTS - 1u);
                const uint32_t src_l1 = stage_addr + slot * AR_PKT_BYTES;

#ifdef FT_STATEFUL_NONBLOCK
                if (j >= 4u && (j & 3u) == 0u) {
                    if constexpr (FT_POST) {
                        noc_async_posted_writes_flushed();
                    } else {
                        noc_async_writes_flushed();
                    }
                    asm volatile("fence" ::: "memory");
                    *cons_ptr = base + j;
                }
                volatile tt_l1_ptr PACKET_HEADER_TYPE* h =
                    reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(hdr_base + slot * FT_HDR_STRIDE);
                if (j + 1u == total_pkts) {
                    h->to_noc_fused_unicast_write_atomic_inc(
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst_noc, peer_ar_cnt, 1u, true},
                        AR_PKT_BYTES);
                } else {
                    h->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst_noc}, AR_PKT_BYTES);
                }
                st.conn.wait_for_empty_write_slot();
                st.conn.send_current_slot_stateful_non_blocking<FT_POST>(
                    src_l1, AR_PKT_BYTES, reinterpret_cast<uint32_t>(h));
#else
                if (j + 1u == total_pkts) {
                    h_tmpl->to_noc_fused_unicast_write_atomic_inc(
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst_noc, peer_ar_cnt, 1u, true},
                        AR_PKT_BYTES);
                } else {
                    h_tmpl->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst_noc}, AR_PKT_BYTES);
                }
                ar_brisc_pkt(st.conn, h_tmpl, src_l1, AR_PKT_BYTES);
                asm volatile("fence" ::: "memory");
                *cons_ptr = want;
#endif
            }
        }
#ifdef FT_STATEFUL_NONBLOCK
        if constexpr (FT_POST) {
            noc_async_posted_writes_flushed();
        }
        noc_async_writes_flushed();
        asm volatile("fence" ::: "memory");
        *cons_ptr = base + total_pkts;
#endif
        st.cons_seq = base + total_pkts;
    }

    // Wait for remote peer(s) to finish delivering all segments (flush=true guarantees writes landed!)
    const uint32_t expect = (st.tp_size == 2) ? 1u : 2u;
    volatile tt_l1_ptr uint32_t* cnt = ft_cnt_ptr(st.cnt_base, FT_AR_CNT);
    volatile tt_l1_ptr uint32_t* base = ft_cnt_ptr(st.cnt_base, FT_AR_BASE);
    const uint32_t target = *base + expect;
    ft_spin_ge(cnt, target);
    *base = target;
}

// Matching reverse-pair / column-major BRISC streamer paired with `ar_ncrisc_gather_pipelined`.
__attribute__((noinline, flatten)) inline void ar_brisc_send_and_wait_pipelined(
    ArBriscState& st,
    uint32_t n_rows,
    uint32_t peer_dst_base,
    uint32_t stage_addr,
    const uint32_t* nocx,
    const uint32_t* nocy,
    volatile tt_l1_ptr uint32_t* prod_ptr,
    volatile tt_l1_ptr uint32_t* cons_ptr) {
    if (!st.hello_done) {
        ar_brisc_wait_hello(st);
    }
    const uint64_t peer_ar_cnt = get_noc_addr(st.peer_cnt_x, st.peer_cnt_y, ft_cnt_addr(st.cnt_base, FT_AR_CNT));
    const uint32_t hdr_base = stage_addr + AR_RING_BYTES;
    st.conn.setup_stateful_send_cmd_bufs<false>();

    for (uint32_t s = 0; s < st.n_segs; ++s) {
        const uint32_t p_lo = st.segs[s].p_lo;
        const uint32_t p_hi = st.segs[s].p_hi;
        const uint32_t total_pkts = n_rows * (p_hi - p_lo);
        const uint32_t base = st.cons_seq;
        uint32_t prod_seen = base;

        const bool dir_plus = (st.tp_size == 2u) ? true : (st.sender_k < 2u);
        for (uint32_t q = 0; q < AR_RING_SLOTS; ++q) {
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hq =
                reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(hdr_base + q * FT_HDR_STRIDE);
            ft_set_route(hq, dir_plus, st.segs[s].hops);
        }

        uint32_t j = 0;
        for (uint32_t p = p_hi; p-- > p_lo;) {
            const uint32_t dx = nocx[st.dst_pm[s].col[p]];
            const uint32_t dst_l1 = peer_dst_base + static_cast<uint32_t>(st.dst_pm[s].off[p]) * AR_PKT_BYTES;
            for (uint32_t row = 0; row < n_rows; ++row, ++j) {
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
                const uint64_t dst_noc = get_noc_addr(dx, nocy[row], dst_l1);
                const uint32_t slot = (base + j) & (AR_RING_SLOTS - 1u);
                const uint32_t src_l1 = stage_addr + slot * AR_PKT_BYTES;
                volatile tt_l1_ptr PACKET_HEADER_TYPE* h =
                    reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(hdr_base + slot * FT_HDR_STRIDE);
                if (j + 1u == total_pkts) {
                    h->to_noc_fused_unicast_write_atomic_inc(
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst_noc, peer_ar_cnt, 1u, true},
                        AR_PKT_BYTES);
                } else {
                    h->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst_noc}, AR_PKT_BYTES);
                }
                st.conn.wait_for_empty_write_slot();
                st.conn.send_current_slot_stateful_non_blocking<false>(
                    src_l1, AR_PKT_BYTES, reinterpret_cast<uint32_t>(h));
            }
        }
        noc_async_writes_flushed();
        asm volatile("fence" ::: "memory");
        *cons_ptr = base + total_pkts;
        st.cons_seq = base + total_pkts;
    }

    const uint32_t expect = (st.tp_size == 2) ? 1u : 2u;
    volatile tt_l1_ptr uint32_t* cnt = ft_cnt_ptr(st.cnt_base, FT_AR_CNT);
    volatile tt_l1_ptr uint32_t* base = ft_cnt_ptr(st.cnt_base, FT_AR_BASE);
    const uint32_t target = *base + expect;
    ft_spin_ge(cnt, target);
    *base = target;
}

// Matching bfp8 4352-B coalesced BRISC streamer paired with `ar_ncrisc_gather_pipelined_bfp8`.
__attribute__((noinline)) inline void ar_brisc_send_and_wait_pipelined_bfp8(
    ArBriscState& st,
    uint32_t n_rows,
    uint32_t peer_dst_base,
    uint32_t stage_addr,
    const uint32_t* nocx,
    const uint32_t* nocy,
    volatile tt_l1_ptr uint32_t* prod_ptr,
    volatile tt_l1_ptr uint32_t* cons_ptr) {
    if (!st.hello_done) {
        ar_brisc_wait_hello(st);
    }
    const uint64_t peer_ar_cnt = get_noc_addr(st.peer_cnt_x, st.peer_cnt_y, ft_cnt_addr(st.cnt_base, FT_AR_CNT));
    const uint32_t hdr_base = stage_addr + AR_BFP8_RING_BYTES;
    st.conn.setup_stateful_send_cmd_bufs<false>();
    const bool dir_plus = (st.tp_size == 2u) ? true : (st.sender_k < 2u);

    for (uint32_t s = 0; s < st.n_segs; ++s) {
        const uint32_t p_lo = st.segs[s].p_lo;
        const uint32_t p_hi = st.segs[s].p_hi;
        const uint32_t total_pkts = n_rows * ar_bfp8_seg_groups(st.src_pm, st.dst_pm[s], p_lo, p_hi);
        const uint32_t base = st.cons_seq;
        uint32_t prod_seen = base;

        for (uint32_t q = 0; q < AR_RING_SLOTS; ++q) {
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hq =
                reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(hdr_base + q * FT_HDR_STRIDE);
            ft_set_route(hq, dir_plus, st.segs[s].hops);
        }

        uint32_t j = 0u;
        uint32_t p = p_hi;
        while (p > p_lo) {
            const bool pair2 = (p >= p_lo + 2u) &&
                               (st.src_pm.col[p - 2u] == st.src_pm.col[p - 1u]) &&
                               (st.dst_pm[s].col[p - 2u] == st.dst_pm[s].col[p - 1u]);
            const uint32_t p_use = pair2 ? (p - 2u) : (p - 1u);
            const uint32_t pkt_b = pair2 ? AR_BFP8_PKT_BYTES : AR_BFP8_PAIR_BYTES;
            p = p_use;

            const uint32_t dx = nocx[st.dst_pm[s].col[p_use]];
            const uint32_t dst_l1 = peer_dst_base + static_cast<uint32_t>(st.dst_pm[s].off[p_use]) * AR_BFP8_PAIR_BYTES;
            for (uint32_t row = 0u; row < n_rows; ++row, ++j) {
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
                const uint64_t dst_noc = get_noc_addr(dx, nocy[row], dst_l1);
                const uint32_t slot = (base + j) & (AR_RING_SLOTS - 1u);
                const uint32_t src_l1 = stage_addr + slot * AR_BFP8_PKT_BYTES;
                volatile tt_l1_ptr PACKET_HEADER_TYPE* h =
                    reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(hdr_base + slot * FT_HDR_STRIDE);
                if (j + 1u == total_pkts) {
                    h->to_noc_fused_unicast_write_atomic_inc(
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst_noc, peer_ar_cnt, 1u, true},
                        pkt_b);
                } else {
                    h->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst_noc}, pkt_b);
                }
                st.conn.wait_for_empty_write_slot();
                st.conn.send_current_slot_stateful_non_blocking<false>(
                    src_l1, pkt_b, reinterpret_cast<uint32_t>(h));
            }
        }
        noc_async_writes_flushed();
        asm volatile("fence" ::: "memory");
        *cons_ptr = base + total_pkts;
        st.cons_seq = base + total_pkts;
    }

    const uint32_t expect = (st.tp_size == 2) ? 1u : 2u;
    volatile tt_l1_ptr uint32_t* cnt = ft_cnt_ptr(st.cnt_base, FT_AR_CNT);
    volatile tt_l1_ptr uint32_t* base = ft_cnt_ptr(st.cnt_base, FT_AR_BASE);
    const uint32_t target = *base + expect;
    ft_spin_ge(cnt, target);
    *base = target;
}

__attribute__((noinline, optimize("Os"))) inline void ar_brisc_close(ArBriscState& st) {
    if (!st.hello_done) {
        ar_brisc_wait_hello(st);
    }
    st.conn.close();
}
#endif  // COMPILE_FOR_BRISC

}  // namespace fabric_tp
