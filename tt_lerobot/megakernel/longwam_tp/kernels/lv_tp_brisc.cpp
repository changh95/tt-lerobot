// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (LW_VAE_ENC_TP) BRISC (NoC 1) — 1-Row H-Halo Spatial-Height-Parallel 3D Causal T=13 Wan2.2 VAE Encoder!
#include "api/dataflow/dataflow_api.h"
#include "lv_tp_defs.hpp"
#if LW_VAE_TP == 1
#include "lw_tp_fabric.hpp"
#endif

using namespace lw;
using namespace lv;

namespace {

constexpr uint32_t NOPS     = get_compile_time_arg_val(CT_NOPS);
constexpr uint32_t MY_COORD = get_compile_time_arg_val(CT_MY_COORD);
constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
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
    while (s_read(w) < v) {}
}

LW_OS void barrier(
    uint32_t gen, bool is_hub, uint32_t hubx, uint32_t huby,
    uint32_t gx0, uint32_t gy0, uint32_t gx1, uint32_t gy1) {
    noc_async_write_barrier();
    if (is_hub) {
        wait_ge(S_ARR, (gen - 1) * (NCORES - 1));
        *s_ptr(S_SRC_GO) = gen;
        noc_semaphore_set_multicast(s_addr(S_SRC_GO), mcast_addr(gx0, gy0, gx1, gy1, s_addr(S_GO)), NCORES - 1);
        noc_async_writes_flushed();
    } else {
        noc_semaphore_inc(get_noc_addr(hubx, huby, s_addr(S_ARR)), 1);
        wait_ge(S_GO, gen);
    }
}

#if LW_VAE_TP == 1
// Unified 2-link Fabric exchange (BRISC NoC-1): streams from 8-slot ring -> peer A + XCHG_RX_OFF -> writes dst_buf!
LW_OS void run_xchg_brisc(
    const VaeOp& op, uint32_t sender_k, uint32_t A, lw_tp_fab::LwBriscFabState& fab_st) {
    if (!fab_st.hello_done) lw_tp_fab::lw_fab_brisc_wait_hello(fab_st);

    // Cross-chip RDY handshake: guarantees peer sender exited previous op before we write peer's XCHG_RX_OFF!
    const uint64_t peer_rdy_cnt = get_noc_addr(
        fab_st.peer_cnt_x, fab_st.peer_cnt_y, fabric_tp::ft_cnt_addr(fab_st.cnt_base, lw_tp_fab::FT_HALO_CNT));
    fab_st.h[0]->to_noc_unicast_atomic_inc(
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{peer_rdy_cnt, 1u, true});
    fabric_tp::ar_brisc_pkt(fab_st.conn, fab_st.h[0], 0, 0);
    {
        volatile tt_l1_ptr uint32_t* rcnt = fabric_tp::ft_cnt_ptr(fab_st.cnt_base, lw_tp_fab::FT_HALO_CNT);
        volatile tt_l1_ptr uint32_t* rbase = fabric_tp::ft_cnt_ptr(fab_st.cnt_base, lw_tp_fab::FT_HALO_BASE);
        const uint32_t rtarget = *rbase + 1u;
        fabric_tp::ft_spin_ge(rcnt, rtarget);
        *rbase = rtarget;
    }

    const uint32_t row_tiles = op.w_in_t * op.c_in_t;
    const bool is_ag = (op.kind == OP_ALLGATHER_H);
    const uint32_t n_rows = is_ag ? op.h_in : 1u;
    const uint32_t frame_n_tiles = n_rows * row_tiles;
    const uint32_t total_tiles = op.t_in * frame_n_tiles;
    const uint32_t mid_t = ((total_tiles >> 1) + 1u) & ~1u;
    const uint32_t t_lo = (sender_k == 0u) ? 0u : mid_t;
    const uint32_t t_hi = (sender_k == 0u) ? mid_t : total_tiles;
    const uint32_t my_tiles = t_hi - t_lo;
    const uint32_t total_pkts = (my_tiles + 1u) >> 1;

    const uint32_t stage_addr = A + XCHG_STAGE_OFF;
    const uint32_t hdr_base = stage_addr + fabric_tp::AR_RING_BYTES;
    const uint32_t rx_addr = A + XCHG_RX_OFF;
    const uint64_t peer_ar_cnt = get_noc_addr(
        fab_st.peer_cnt_x, fab_st.peer_cnt_y, fabric_tp::ft_cnt_addr(fab_st.cnt_base, fabric_tp::FT_AR_CNT));

    volatile tt_l1_ptr uint32_t* prod_ptr = s_ptr(S_AR_PROD);
    volatile tt_l1_ptr uint32_t* cons_ptr = s_ptr(S_AR_CONS);

    fab_st.conn.setup_stateful_send_cmd_bufs<false>();
    lw_tp_fab::init_rot_hdrs(hdr_base, MY_COORD == 0u, 1u);

    const uint32_t base = fab_st.cons_seq;
    uint32_t prod_seen = base;
    for (uint32_t j = 0u; j < total_pkts; ++j) {
        const uint32_t ti0 = t_lo + (j << 1);
        const uint32_t pkt_b = (ti0 + 2u <= t_hi) ? 4096u : 2048u;
        const uint64_t dst_noc = get_noc_addr(fab_st.peer_cnt_x, fab_st.peer_cnt_y, rx_addr + j * 4096u);
        lw_tp_fab::emit_ring_pkt_sz(
            fab_st, base, j, total_pkts, stage_addr, fabric_tp::AR_PKT_BYTES, hdr_base,
            dst_noc, peer_ar_cnt, pkt_b, prod_seen, prod_ptr, cons_ptr);
    }
    noc_async_writes_flushed();
    asm volatile("fence" ::: "memory");
    *cons_ptr = base + total_pkts;
    fab_st.cons_seq = base + total_pkts;

    lw_tp_fab::wait_ar_epoch(fab_st);

    // Drain received tiles from rx_addr into dst_buf (BUF_HALO for OP_HALO_EXCH, or full H=14 dst for OP_ALLGATHER_H)
    const auto acc_dst = dram(C_BUF0 + op.dst_buf, T16);
    if (!is_ag) {
        const uint32_t slot_off = (MY_COORD == 0u) ? (op.t_in * row_tiles) : 0u;
        for (uint32_t i = 0u; i < my_tiles; ++i) {
            noc_async_write_page(slot_off + t_lo + i, acc_dst, rx_addr + i * T16);
        }
    } else {
        const uint32_t full_frame_tiles = 2u * op.h_in * row_tiles;
        const uint32_t peer_y_off = (MY_COORD == 0u) ? op.h_in : 0u;
        for (uint32_t i = 0u; i < my_tiles; ++i) {
            const uint32_t ti = t_lo + i;
            const uint32_t f = ti / frame_n_tiles;
            const uint32_t rem = ti - f * frame_n_tiles;
            const uint32_t ry = rem / row_tiles;
            const uint32_t rt = rem - ry * row_tiles;
            const uint32_t pg = f * full_frame_tiles + (peer_y_off + ry) * row_tiles + rt;
            noc_async_write_page(pg, acc_dst, rx_addr + i * T16);
        }
    }
    noc_async_write_barrier();
}
#endif

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    const uint32_t x = rta(R_X), y = rta(R_Y), lin = rta(R_LIN);
    const uint32_t hubx = rta(R_HUBX), huby = rta(R_HUBY);
    const uint32_t gx0 = rta(R_GX0), gy0 = rta(R_GY0), gx1 = rta(R_GX1), gy1 = rta(R_GY1);
    const bool is_hub = (x == HUB_X && y == HUB_Y);
    const uint32_t A = cbase(CB_ARENA);

    volatile tt_l1_ptr uint32_t* sb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC));
    for (uint32_t i = 0; i < (OPTAB_OFF >> 2); ++i) sb[i] = 0;
    asm volatile("fence" ::: "memory");

    noc_semaphore_inc(get_noc_addr(get_semaphore(1)), 1);

#if LW_VAE_TP == 1
    const uint32_t sender_k = sender_k_of(x, y);
    const bool is_sender = (sender_k < N_SENDERS);
    lw_tp_fab::LwBriscFabState fab_st;
    if (is_sender) {
        lw_tp_fab::lw_fab_brisc_open(
            fab_st, TP_SIZE, MY_COORD, sender_k, 32u,
            rta(R_CNT_BASE), rta(R_PEER_X), rta(R_PEER_Y), A + XCHG_STAGE_OFF, R_FAB0);
    }
#endif

    wait_ge(S_NCDONE, 1);

    if (is_hub) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), NCORES - 1);
        *s_ptr(S_SRC_GO) = 1;
        noc_semaphore_set_multicast(s_addr(S_SRC_GO), mcast_addr(gx0, gy0, gx1, gy1, s_addr(S_GO)), NCORES - 1);
        noc_async_writes_flushed();
    } else {
        noc_semaphore_inc(get_noc_addr(hubx, huby, get_semaphore(0)), 1);
        wait_ge(S_GO, 1);
    }
    *s_ptr(S_BRDONE) = 1;
    asm volatile("fence" ::: "memory");

    const VaeOp* ops = reinterpret_cast<const VaeOp*>(cbase(CB_SYNC) + OPTAB_OFF);

    for (uint32_t oi = 0; oi < NOPS; ++oi) {
        const VaeOp op = ops[oi];

        if (op.kind == OP_CONV) {
            const uint32_t mode = op.flags & CF_MODE_MASK;
            const bool add_res = (op.flags & CF_ADD_RES) != 0;
            const uint32_t n_cg = op.c_out_t / op.c_blk;
            const ConvGrid g = make_conv_grid(n_cg, x, y);
            if (g.active) {
                const uint32_t total_rows = (mode == CF_TIME_S2) ? ((op.t_out - 1) * op.h_out) : (op.t_out * op.h_out);
                const uint32_t base_r = total_rows / g.grp_cnt;
                const uint32_t rem_r = total_rows - base_r * g.grp_cnt;
                const uint32_t nwork = base_r + (g.grp_id < rem_r ? 1u : 0u);
                const uint32_t row_start = g.grp_id * base_r + (g.grp_id < rem_r ? g.grp_id : rem_r);
                if (nwork > 0) {
                    const ConvLayout L = make_conv_layout(
                        mode, add_res, op.w_in_t, op.c_in_t, op.w_out_t, op.c_blk, op.aux3, op.aux2);
                    const uint32_t out_row_tiles = op.w_out_t * op.c_blk;
                    const uint32_t c0_t = g.cg * op.c_blk;
                    const uint32_t frame_out_tiles = op.h_out * op.w_out_t * op.c_out_t;
                    const auto acc_dst = dram(C_BUF0 + op.dst_buf, T16);
                    cb_point(CB_OUT, A + L.out_off, L.out_slots * out_row_tiles, T16);

                    for (uint32_t w = 0; w < nwork; ++w) {
                        const uint32_t r_id = row_start + w;
                        const uint32_t f_rel = r_id / op.h_out;
                        const uint32_t oy = r_id - f_rel * op.h_out;
                        const uint32_t ot = (mode == CF_TIME_S2) ? (f_rel + 1u) : f_rel;
                        const uint32_t row_pg0 = ot * frame_out_tiles + oy * op.w_out_t * op.c_out_t;
                        cb_wait_front(CB_OUT, out_row_tiles);
                        const uint32_t rd = get_read_ptr(CB_OUT);
                        for (uint32_t tx = 0; tx < op.w_out_t; ++tx) {
                            const uint32_t pg0 = row_pg0 + tx * op.c_out_t + c0_t;
                            for (uint32_t j = 0; j < op.c_blk; ++j)
                                noc_async_write_page(pg0 + j, acc_dst, rd + (tx * op.c_blk + j) * T16);
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(CB_OUT, out_row_tiles);
                    }
                }
            }
        } else if (op.kind == OP_RMS) {
            const uint32_t n_mt = op.t_in * op.h_in * op.w_in_t;
            const auto acc_dst = dram(C_BUF0 + op.dst_buf, T16);
            uint32_t nwork = 0;
            for (uint32_t mt = lin; mt < n_mt; mt += NCORES) ++nwork;
            if (nwork > 0) {
                cb_point(CB_OUT, A + RM_OUT, 2 * op.c_in_t, T16);
                for (uint32_t mt = lin; mt < n_mt; mt += NCORES) {
                    cb_wait_front(CB_OUT, op.c_in_t);
                    const uint32_t rd = get_read_ptr(CB_OUT);
                    const uint32_t pg0 = mt * op.c_in_t;
                    for (uint32_t k = 0; k < op.c_in_t; ++k) noc_async_write_page(pg0 + k, acc_dst, rd + k * T16);
                    noc_async_writes_flushed();
                    cb_pop_front(CB_OUT, op.c_in_t);
                }
            }
        } else if (op.kind == OP_AVGDOWN) {
            const uint32_t ft = op.flags;
            const uint32_t frame_out_sp = op.h_out * op.w_out_t;
            const uint32_t total_items = op.t_out * frame_out_sp * op.c_in_t;
            const uint32_t row_out_t = op.w_out_t * op.c_out_t;
            const uint32_t frame_out_t = op.h_out * row_out_t;
            const auto acc_dst = dram(C_BUF0 + op.dst_buf, T16);
            uint32_t nwork = 0;
            for (uint32_t it = lin; it < total_items; it += NCORES) ++nwork;
            if (nwork > 0) {
                cb_point(CB_OUT, A + AD_OUT, 2 * ft, T16);
                for (uint32_t it = lin; it < total_items; it += NCORES) {
                    const uint32_t sp = it / op.c_in_t, ct = it - sp * op.c_in_t;
                    const uint32_t ot = sp / frame_out_sp, rem = sp - ot * frame_out_sp;
                    const uint32_t oy = rem / op.w_out_t, tx = rem - oy * op.w_out_t;
                    const uint32_t pg_base = ot * frame_out_t + oy * row_out_t + tx * op.c_out_t;
                    cb_wait_front(CB_OUT, ft);
                    const uint32_t rd = get_read_ptr(CB_OUT);
                    if (ft == 1) noc_async_write_page(pg_base + ct, acc_dst, rd);
                    else {
                        noc_async_write_page(pg_base + 2u * ct + 0u, acc_dst, rd + 0 * T16);
                        noc_async_write_page(pg_base + 2u * ct + 1u, acc_dst, rd + 1 * T16);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(CB_OUT, ft);
                }
            }
        } else if (op.kind == OP_MID_ATTN) {
            if (lin < 56) {
                cb_point(CB_OUT, A + MA_OUT, 20, T16);
                const auto acc_dst = dram(C_BUF0 + op.dst_buf, T16);
                for (uint32_t d0 = 0; d0 < 20; d0 += 5) {
                    cb_wait_front(CB_OUT, 5);
                    const uint32_t rd = get_read_ptr(CB_OUT);
                    for (uint32_t j = 0; j < 5; ++j) noc_async_write_page(lin * 20 + d0 + j, acc_dst, rd + j * T16);
                    noc_async_writes_flushed();
                    cb_pop_front(CB_OUT, 5);
                }
            }
        } else if (op.kind == OP_PATCH4) {
            const uint32_t n_cg = 24, n_mt = 13;
            const uint32_t cg = lin % n_cg, rank = lin / n_cg;
            const uint32_t stride = (NCORES + n_cg - 1 - cg) / n_cg;
            const uint32_t c0_t = cg * 4;
            const auto acc_dst = dram(C_BUF0 + op.dst_buf, T16);
            cb_point(CB_OUT, A + PT_OUT, 8, T16);
            for (uint32_t mt = rank; mt < n_mt; mt += stride) {
                cb_wait_front(CB_OUT, 4);
                const uint32_t rd = get_read_ptr(CB_OUT);
                for (uint32_t j = 0; j < 4; ++j) noc_async_write_page(mt * 96 + c0_t + j, acc_dst, rd + j * T16);
                noc_async_writes_flushed();
                cb_pop_front(CB_OUT, 4);
            }
        }
#if LW_VAE_TP == 1
        else if (op.kind == OP_HALO_EXCH || op.kind == OP_ALLGATHER_H) {
            if (is_sender) run_xchg_brisc(op, sender_k, A, fab_st);
        }
#endif

        wait_ge(S_NCDONE, oi + 2);
        barrier(oi + 2, is_hub, hubx, huby, gx0, gy0, gx1, gy1);
        *s_ptr(S_BRDONE) = oi + 2;
        asm volatile("fence" ::: "memory");
    }

#if LW_VAE_TP == 1
    if (is_sender) lw_tp_fab::lw_fab_brisc_close(fab_st);
#endif
}
