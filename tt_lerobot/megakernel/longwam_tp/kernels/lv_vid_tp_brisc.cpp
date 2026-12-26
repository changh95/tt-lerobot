// SPDX-License-Identifier: Apache-2.0
//
// Stages 2 & 3 (LW_CLEAN_PREFILL_TP & LW_VIDEO_IMAGINE_TP) BRISC (NoC 1) — Multi-Chip TP (TP=2 & TP=4):
//   - Per-vc Reverse-Order Pipelined Fabric AllReduce + Pipelined 2-Col Epilogue DRAM Drain
//   - Fused Parallel norm_k (link 0) || norm_q (link 1) Hub RMS-Stat Exchange (NF_TP_RMS_QK)
#include "api/dataflow/dataflow_api.h"
#include "lv_vid_tp_defs.hpp"
#include "lw_tp_fabric.hpp"

using namespace lw;
using namespace lvv_tp;

namespace {

constexpr uint32_t NOPS     = get_compile_time_arg_val(CT_NOPS);
constexpr uint32_t MY_COORD = get_compile_time_arg_val(CT_MY_COORD);
constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
LW_NOINL void wrp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_write_page(page, dram(arg, z), l1);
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
FORCE_INLINE void wait_credits(uint32_t word0, uint32_t n, const uint32_t* base, uint32_t add) {
    for (uint32_t r = 0; r < n; ++r) {
        while (s_read(word0 + r) < base[r] + add) {}
    }
}

LW_NOINL void mcast_round(
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t ndst,
    uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src_w, uint32_t flg_w, uint32_t val) {
    if (bytes) noc_async_write_multicast(src, mcast_addr(x0, y0, x1, y1, dst), bytes, ndst, true);
    *s_ptr(src_w) = val;
    asm volatile("fence" ::: "memory");
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(x0, y0, x1, y1, s_addr(flg_w)), ndst);
    noc_async_writes_flushed();
}

LW_NOINL void write_fp32_row0_to_row(uint32_t src_tile, uint32_t lx, uint32_t ly, uint32_t dst_tile, uint32_t row_idx) {
    const uint32_t f_lo = (row_idx >= 16) ? 2 : 0;
    const uint32_t rr = row_idx & 15;
    noc_async_write(src_tile + 0, get_noc_addr(lx, ly, dst_tile + f_lo * 1024 + rr * 64), 64);
    noc_async_write(src_tile + 1024, get_noc_addr(lx, ly, dst_tile + (f_lo + 1) * 1024 + rr * 64), 64);
}

LW_NOINL void write_fp32_row_r_to_row0(uint32_t src_tile, uint32_t r, uint32_t lx, uint32_t ly, uint32_t dst_tile) {
    noc_async_write(src_tile + r * 64u, get_noc_addr(lx, ly, dst_tile + 0u), 64u);
    noc_async_write(src_tile + 1024u + r * 64u, get_noc_addr(lx, ly, dst_tile + 1024u), 64u);
}

LW_OS void zero_fp32_tail_rows(uint32_t tile_addr, uint32_t ng) {
    for (uint32_t row = ng; row < 32; ++row) {
        const uint32_t f_lo = (row >= 16) ? 2 : 0;
        const uint32_t rr = row & 15;
        volatile tt_l1_ptr uint32_t* p0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_addr + f_lo * 1024 + rr * 64);
        volatile tt_l1_ptr uint32_t* p1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_addr + (f_lo + 1) * 1024 + rr * 64);
        for (uint32_t i = 0; i < 16; ++i) p0[i] = 0;
        for (uint32_t i = 0; i < 16; ++i) p1[i] = 0;
    }
    asm volatile("fence" ::: "memory");
}

LW_OS void barrier(
    uint32_t gen, bool is_hub, uint32_t hubx, uint32_t huby,
    uint32_t gx0, uint32_t gy0, uint32_t gx1, uint32_t gy1) {
    noc_async_write_barrier();
    if (is_hub) {
        wait_ge(S_ARR, (gen - 1u) * (NCORES - 1u));
        *s_ptr(S_SRC_GO) = gen;
        noc_semaphore_set_multicast(s_addr(S_SRC_GO), mcast_addr(gx0, gy0, gx1, gy1, s_addr(S_GO)), NCORES - 1u);
        noc_async_writes_flushed();
    } else {
        inc_w(hubx, huby, S_ARR);
        wait_ge(S_GO, gen);
    }
}

LW_NOINL void write_mm_col(const VidOp& op, uint32_t r, uint32_t col, uint32_t l1, uint32_t tile_bytes) {
    if (op.split_nt > 0) {
        const uint32_t which = col / op.split_nt;
        const uint32_t lcol = col - which * op.split_nt;
        const uint32_t buf = (which == 0) ? op.dst0_buf : ((which == 1) ? op.dst1_buf : op.dst2_buf);
        const uint32_t r0 = (which == 0) ? op.dst0_r0 : ((which == 1) ? op.dst1_r0 : op.dst2_r0);
        wrp(C_BUF0 + buf, tile_bytes, (r0 + r) * op.split_nt + lcol, l1);
    } else {
        wrp(C_BUF0 + op.dst0_buf, tile_bytes, (op.dst0_r0 + r) * op.n_t + col, l1);
    }
}

LW_OS void feed_weights_brisc(
    const VidOp& op, uint32_t x, uint32_t colx, const uint32_t* nocy,
    uint32_t A, uint32_t oi, uint32_t grp, uint32_t& fbase, uint32_t* wbase) {
    const bool single = (op.flags & MF_SINGLE) != 0;
    const uint32_t col_w = single ? 1u : 2u;
    const uint32_t n_items = single ? op.n_t : (op.n_t >> 1);
    const uint32_t vc = (1u - grp) * NCOL + x;
    const uint32_t np = vcol_np(n_items, vc, 2u * NCOL);
    if (np == 0) return;
    const bool largek = (op.flags & MF_LARGEK) != 0;
    const bool wbf16 = (op.flags & MF_WBF16) != 0;
    const bool in0_bfp8 = (op.flags & MF_IN0_BFP8) != 0;
    const uint32_t piece = mm_piece_of(op.k_t);
    const uint32_t nq = op.k_t / piece;
    const uint32_t pages = np * nq;
    const uint32_t pb = col_w * piece * (wbf16 ? T16 : T8);
    const uint32_t w_slots = mm_w_slots(largek, wbf16, single);
    const uint32_t nr = (op.m_t < 4u) ? op.m_t : 4u;
    const uint32_t dst = A + (largek ? mmb_w_off(op.m_t) : make_mma_lay(op.m_t, in0_bfp8).w);
    const uint32_t r_lo = (grp == 1u) ? 5u : 0u;
    const uint32_t ya = nocy[r_lo], yb = nocy[r_lo + nr - 1u];
    const uint32_t y0 = (ya < yb) ? ya : yb, y1 = (ya < yb) ? yb : ya;

    uint32_t w_slot = 0;
    for (uint32_t j = 0; j < pages; ++j) {
        wait_ge(S_F_PROD, fbase + j + 1u);
        wait_credits(S_W_RDY0, nr, wbase, j + 1u);
        mcast_round(
            colx, y0, colx, y1, nr,
            A + (j & (F_SLOTS - 1u)) * pb, dst + w_slot * pb, pb,
            S_SRC_W, S_W_VAL, (oi << 16) + j + 1u);
        *s_ptr(S_F_CONS) = fbase + j + 1u;
        asm volatile("fence" ::: "memory");
        if (++w_slot == w_slots) w_slot = 0;
    }
    fbase += pages;
    for (uint32_t r = 0; r < nr; ++r) wbase[r] += pages;
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    const uint32_t x = rta(R_X), y = rta(R_Y), lin = rta(R_LIN);
    const uint32_t hubx = rta(R_HUBX), huby = rta(R_HUBY);
    const uint32_t colx = rta(R_COLX), rowy = rta(R_ROWY);
    const uint32_t gx0 = rta(R_GX0), gy0 = rta(R_GY0), gx1 = rta(R_GX1), gy1 = rta(R_GY1);
    uint32_t nocx[12], nocy[GRID_Y];
    for (uint32_t i = 0; i < 12u; ++i) nocx[i] = rta(R_NOCX0 + i);
    for (uint32_t i = 0; i < GRID_Y; ++i) nocy[i] = rta(R_NOCY0 + i);
    const bool is_hub = (x == HUB_X && y == HUB_Y);
    const uint32_t sender_k = sender_k_of(x, y);
    const bool is_sender = (sender_k < N_SENDERS);
    const uint32_t A = cbase(CB_ARENA);

    volatile tt_l1_ptr uint32_t* sb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC));
    for (uint32_t i = 0; i < (COREXY_OFF >> 2); ++i) sb[i] = 0;
    if (is_hub) {
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(A + HUB_STAT_LOCAL);
        const uint32_t zw = (HUB_STAT_O32 - HUB_STAT_LOCAL) >> 2;
        for (uint32_t i = 0; i < zw; ++i) z[i] = 0;
    }
    asm volatile("fence" ::: "memory");

    if (is_hub) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), NCORES - 1u);
        *s_ptr(S_SRC_GO) = 1;
        noc_semaphore_set_multicast(s_addr(S_SRC_GO), mcast_addr(gx0, gy0, gx1, gy1, s_addr(S_GO)), NCORES - 1u);
        noc_async_writes_flushed();
    } else {
        noc_semaphore_inc(get_noc_addr(hubx, huby, get_semaphore(0)), 1);
        wait_ge(S_GO, 1);
    }

    noc_semaphore_inc(get_noc_addr(get_semaphore(1)), 1);

    lw_tp_fab::LwBriscFabState fab_st;
    if (is_sender) {
        lw_tp_fab::lw_fab_brisc_open(
            fab_st, TP_SIZE, MY_COORD, sender_k, 2u * NCOL,
            rta(R_CNT_BASE), rta(R_PEER_X), rta(R_PEER_Y), A + AR_STAGE_OFF, R_FAB0);
    }

    if constexpr (LW_IS_IMAGINE == 0) wait_ge(S_NCDONE, 1);

    const uint8_t* core_x = reinterpret_cast<const uint8_t*>(cbase(CB_SYNC) + COREXY_OFF);
    const uint8_t* core_y = core_x + 128;
    const VidOp* optab = reinterpret_cast<const VidOp*>(cbase(CB_OPTAB));
    const uint32_t curop_l1 = cbase(CB_SYNC) + CUROP_OFF;

    uint32_t fbase = 0;
    uint32_t wbase[4] = {0, 0, 0, 0};
    uint32_t ar_seq = 0, ar_done = 0, stat_seq = 0, tp_stat_arr = 0, q_stat_send = 0;
#ifdef LW_PROF
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC) + CTRL_OFF);
    uint32_t p_acc[16] = {};
    uint32_t p_t0 = 0;
#endif

    for (uint32_t oi = 0;; ++oi) {
        VidOp op;
        if constexpr (LW_IS_IMAGINE == 0) {
            if (oi >= NOPS) break;
            op = optab[oi];
        } else {
            wait_ge(S_NCDONE, 2u * oi + 1u);
            if (s_read(S_NCDONE) == 0xFFFFFFFFu) break;
            op = *reinterpret_cast<const VidOp*>(curop_l1);
        }
#ifdef LW_PROF
        if (is_hub) p_t0 = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif

        if (op.kind == OP_CAST_16_32 || op.kind == OP_CAST_32_16) {
            const uint32_t total = op.m_t * op.n_t;
            uint32_t n = 0;
            for (uint32_t t = lin; t < total; t += NCORES) ++n;
            if (n > 0) {
                const bool to32 = (op.kind == OP_CAST_16_32);
                const uint32_t cb = to32 ? CB_O32 : CB_O16;
                const uint32_t tb = to32 ? T32 : T16;
                cb_point(cb, A + (to32 ? NM_O32 : NM_O16), n, tb);
                cb_wait_front(cb, n);
                const uint32_t rd = get_read_ptr(cb);
                uint32_t idx = 0;
                for (uint32_t t = lin; t < total; t += NCORES, ++idx) wrp(C_BUF0 + op.dst0_buf, tb, t, rd + idx * tb);
                noc_async_writes_flushed();
                cb_pop_front(cb, n);
            }
        } else if (op.kind == OP_MM) {
            const bool do_ar = (op.flags & MF_TP_AR) != 0;
            if (do_ar) ++ar_seq;
            const uint32_t ar_slot = ar_seq & 1u;

            if (y == WF0_Y || y == WF1_Y) {
                const uint32_t grp = (y == WF1_Y) ? 1u : 0u;
                feed_weights_brisc(op, x, colx, nocy, A, oi, grp, fbase, wbase);
                if (do_ar) {
                    if (is_sender) {
                        lw_tp_fab::vid_ar_brisc_send_and_wait_pipelined<NCOL>(
                            fab_st, op.m_t,
                            A + AR_PEER_BASE + ar_slot * (TP_SIZE - 1u) * AR_CORE_BYTES,
                            AR_CORE_BYTES, A + AR_STAGE_OFF, nocx, nocy,
                            s_ptr(S_AR_PROD), s_ptr(S_AR_CONS));
                        inc_w(hubx, huby, S_AR_DONE);
                    } else if (is_hub) {
                        ar_done += N_SENDERS;
                        wait_ge(S_AR_DONE, ar_done);
                        mcast_round(gx0, gy0, gx1, gy1, NCORES - 1u, 0, 0, 0, S_SRC_AR_GO, S_AR_GO, ar_seq);
                    }
                }
            } else {
                const uint32_t grp = (y >= 5u) ? 1u : 0u;
                const uint32_t r_slot = (y >= 5u) ? (y - 5u) : y;
                const uint32_t r_cnt = mm_r_cnt(op.m_t, r_slot);
                const bool single = (op.flags & MF_SINGLE) != 0;
                const uint32_t n_items = single ? op.n_t : (op.n_t >> 1);
                const uint32_t vc = (1u - grp) * NCOL + x;
                const uint32_t np = vcol_np(n_items, vc, 2u * NCOL);
                const uint32_t p0 = vcol_p0(n_items, vc, 2u * NCOL);
                const bool largek = (op.flags & MF_LARGEK) != 0;
                const bool has_euler = (op.flags & MF_EULER) != 0;
                const bool out_fp32 = has_euler || ((op.flags & MF_OUT_FP32) != 0);
                const uint32_t bfp8_col = (op.flags & MF_LAST_BFP8) ? (op.n_t - op.split_nt) : 0xFFFFu;

                if (r_cnt > 0 && np > 0) {
                    if (do_ar) {
                        // Phase A: signal balanced parity vc ready to Sender(s) (bfp8 CB_ARLOC!)
                        const uint32_t n_out = r_cnt * np;
                        cb_point(CB_ARLOC, A + AR_LOCAL_OFF, n_out, T8);
                        cb_wait_front(CB_ARLOC, n_out);
                        cb_pop_front(CB_ARLOC, n_out);
                        const uint32_t half = vc & 1u;
                        const uint32_t rel_vc = vc >> 1;
                        inc_w(nocx[SENDER_X0 + half], nocy[WF1_Y], S_AR_VC0 + rel_vc);
                        if constexpr (TP_SIZE == 4u) {
                            inc_w(nocx[SENDER_X0 + 2u + half], nocy[WF1_Y], S_AR_VC0 + rel_vc);
                        }
                        // Phase C: pipelined per-batch DRAM write of post-AR B_XV tiles!
                        const uint32_t obase = A + (largek ? mmb_o16_off(op.m_t) : make_mma_lay(op.m_t, true).o16);
                        const uint32_t e_batch = (r_cnt <= 2u) ? 2u : 1u;
                        cb_point(CB_O16, obase, n_out, T16);
                        for (uint32_t j0 = 0; j0 < np; j0 += e_batch) {
                            const uint32_t jc = (j0 + e_batch <= np) ? e_batch : (np - j0);
                            const uint32_t nb = jc * r_cnt;
                            cb_wait_front(CB_O16, nb);
                            const uint32_t rd = get_read_ptr(CB_O16);
                            for (uint32_t dj = 0; dj < jc; ++dj) {
                                for (uint32_t ri = 0; ri < r_cnt; ++ri)
                                    write_mm_col(op, r_slot + ri * 4u, p0 + j0 + dj, rd + (dj * r_cnt + ri) * T16, T16);
                            }
                            noc_async_writes_flushed();
                            cb_pop_front(CB_O16, nb);
                        }
                    } else if (!largek) {
                        const bool in0_bfp8 = (op.flags & MF_IN0_BFP8) != 0;
                        const MmaLay L = make_mma_lay(op.m_t, in0_bfp8);
                        if (single) {
                            const uint32_t batch = (r_cnt <= 2u) ? 3u : ((r_cnt == 3u) ? 2u : 1u);
                            cb_point(CB_O16, A + L.o16, r_cnt * np, T16);
                            for (uint32_t g_lo = 0; g_lo < np; g_lo += batch) {
                                const uint32_t g_cnt = (g_lo + batch <= np) ? batch : (np - g_lo);
                                const uint32_t n_out = r_cnt * g_cnt;
                                cb_wait_front(CB_O16, n_out);
                                const uint32_t rd = get_read_ptr(CB_O16);
                                for (uint32_t j = 0; j < g_cnt; ++j) {
                                    for (uint32_t ri = 0; ri < r_cnt; ++ri)
                                        write_mm_col(op, r_slot + ri * 4u, p0 + g_lo + j, rd + (j * r_cnt + ri) * T16, T16);
                                }
                                noc_async_writes_flushed();
                                cb_pop_front(CB_O16, n_out);
                            }
                        } else if (out_fp32) {
                            cb_point(CB_O32, A + L.o32, (op.m_t <= 7u) ? 8u : 4u, T32);
                            for (uint32_t p = 0; p < np; ++p) {
                                const uint32_t c0 = 2u * (p0 + p);
                                cb_wait_front(CB_O32, r_cnt * 2u);
                                const uint32_t rd = get_read_ptr(CB_O32);
                                for (uint32_t ri = 0; ri < r_cnt; ++ri) {
                                    const uint32_t r = r_slot + ri * 4u;
                                    write_mm_col(op, r, c0 + 0u, rd + (ri * 2u + 0u) * T32, T32);
                                    write_mm_col(op, r, c0 + 1u, rd + (ri * 2u + 1u) * T32, T32);
                                }
                                noc_async_writes_flushed();
                                cb_pop_front(CB_O32, r_cnt * 2u);
                            }
                        } else {
                            const uint32_t cap = (op.m_t <= 7u) ? 8u : 12u;
                            cb_point(CB_O16, A + L.o16, cap, T16);
                            cb_point(CB_O8, A + L.o8, cap, T8);
                            const bool all_bfp8 = (op.flags & MF_OUT_BFP8) != 0;
                            for (uint32_t p = 0; p < np; ++p) {
                                const uint32_t c0 = 2u * (p0 + p);
                                const bool is8 = all_bfp8 || (c0 >= bfp8_col);
                                const uint32_t ocb = is8 ? CB_O8 : CB_O16;
                                const uint32_t tb = is8 ? T8 : T16;
                                if (r_cnt == 4u) {
                                    for (uint32_t rh = 0; rh < 2u; ++rh) {
                                        cb_wait_front(ocb, 4);
                                        const uint32_t rd = get_read_ptr(ocb);
                                        for (uint32_t dri = 0; dri < 2u; ++dri) {
                                            const uint32_t r = r_slot + (rh * 2u + dri) * 4u;
                                            write_mm_col(op, r, c0 + 0u, rd + (dri * 2u + 0u) * tb, tb);
                                            write_mm_col(op, r, c0 + 1u, rd + (dri * 2u + 1u) * tb, tb);
                                        }
                                        noc_async_writes_flushed();
                                        cb_pop_front(ocb, 4);
                                    }
                                } else {
                                    cb_wait_front(ocb, r_cnt * 2u);
                                    const uint32_t rd = get_read_ptr(ocb);
                                    for (uint32_t ri = 0; ri < r_cnt; ++ri) {
                                        const uint32_t r = r_slot + ri * 4u;
                                        write_mm_col(op, r, c0 + 0u, rd + (ri * 2u + 0u) * tb, tb);
                                        write_mm_col(op, r, c0 + 1u, rd + (ri * 2u + 1u) * tb, tb);
                                    }
                                    noc_async_writes_flushed();
                                    cb_pop_front(ocb, r_cnt * 2u);
                                }
                            }
                        }
                    }
                }
            }
        } else if (op.kind == OP_NORM) {
            const bool is_tp_rms = (op.flags & NF_TP_RMS) != 0;
            const bool is_qk = (op.flags & NF_TP_RMS_QK) != 0;
            const uint32_t n_qk = is_qk ? 2u : 1u;
            uint32_t stat_slot = 0u;
            if (is_tp_rms) {
                ++stat_seq;
                stat_slot = stat_seq & 1u;
                if (is_qk) ++q_stat_send;
            }
            const uint32_t ng = op.aux0, tg = op.aux1;
            const uint32_t tot_ng = n_qk * ng;
            const bool row_map = (op.m_t <= 10u && tot_ng <= NCOL);
            uint32_t r = 0, g = 0;
            bool active = false, is_q = false;
            if (row_map) {
                active = (y < op.m_t && x < tot_ng);
                is_q = is_qk && (x >= ng);
                r = y; g = is_q ? (x - ng) : x;
            } else {
                const uint32_t half_c = op.m_t * ng;
                active = (lin < n_qk * half_c);
                is_q = is_qk && (lin >= half_c);
                const uint32_t idx = is_q ? (lin - half_c) : lin;
                r = idx / ng; g = idx - r * ng;
            }

            if (active) {
                const bool is_rms = (op.flags & NF_RMS) != 0;
                const bool out_bfp8 = (!is_q) && ((op.flags & NF_OUT_BFP8) != 0);
                const uint32_t n_stat = is_rms ? 1u : 2u;
                const uint32_t leader = (is_q ? (op.m_t * ng) : 0u) + r * ng;
                const uint32_t lx = row_map ? nocx[is_q ? ng : 0u] : core_x[leader];
                const uint32_t ly = row_map ? rowy : core_y[leader];

                if (g == 0) {
                    zero_fp32_tail_rows(A + NM_STAT, ng);
                    if (n_stat == 2u) zero_fp32_tail_rows(A + NM_STAT + T32, ng);
                    else if (is_tp_rms) zero_fp32_tail_rows(A + NM_STAT + T32, 1u);
                }

                cb_point(CB_O32, A + NM_O32, n_stat, T32);
                cb_wait_front(CB_O32, n_stat);
                const uint32_t st_src = get_read_ptr(CB_O32);
                write_fp32_row0_to_row(st_src, lx, ly, A + NM_STAT, g);
                if (n_stat == 2u) write_fp32_row0_to_row(st_src + T32, lx, ly, A + NM_STAT + T32, g);
                noc_async_write_barrier();
                inc_w(lx, ly, S_NR_ARR);
                cb_pop_front(CB_O32, n_stat);

                if (g == 0) {
                    if (is_tp_rms) {
                        cb_wait_front(CB_O32, 1);
                        write_fp32_row0_to_row(
                            get_read_ptr(CB_O32), hubx, huby, A + HUB_STAT_LOCAL + (is_q ? T32 : 0u), r);
                        noc_async_write_barrier();
                        inc_w(hubx, huby, S_TP_STAT_ARR);
                        cb_pop_front(CB_O32, 1);
                    }
                    cb_wait_front(CB_O32, n_stat);
                    const uint32_t mr_src = get_read_ptr(CB_O32);
                    if (row_map) {
                        const uint32_t x_lo = is_q ? ng : 0u;
                        const uint32_t xa = nocx[x_lo], xb = nocx[x_lo + ng - 1u];
                        const uint32_t mx0 = (xa < xb) ? xa : xb, mx1 = (xa < xb) ? xb : xa;
                        noc_async_write(mr_src, get_noc_addr(colx, rowy, A + NM_MR), n_stat * T32);
                        noc_async_write_barrier();
                        *s_ptr(S_NR_RDY_MC) = oi + 1u;
                        asm volatile("fence" ::: "memory");
                        mcast_round(mx0, rowy, mx1, rowy, ng - 1u, mr_src, A + NM_MR, n_stat * T32,
                                    S_SRC_MR, S_NR_RDY_MC, oi + 1u);
                    } else {
                        for (uint32_t j = 0; j < ng; ++j)
                            noc_async_write(mr_src, get_noc_addr(core_x[leader + j], core_y[leader + j], A + NM_MR), n_stat * T32);
                        noc_async_write_barrier();
                        for (uint32_t j = 0; j < ng; ++j) inc_w(core_x[leader + j], core_y[leader + j], S_NR_RDY);
                    }
                    cb_pop_front(CB_O32, n_stat);
                }

                const uint32_t ocb = out_bfp8 ? CB_O8 : CB_O16;
                const uint32_t tb = out_bfp8 ? T8 : T16;
                const uint32_t dst_buf = is_q ? op.dst2_buf : op.dst0_buf;
                const uint32_t dst_r0 = is_q ? 0u : op.dst0_r0;
                cb_point(ocb, A + NM_O16, tg, tb);
                cb_wait_front(ocb, tg);
                const uint32_t out_rd = get_read_ptr(ocb);
                const uint32_t c0 = g * tg;
                const auto acc_dst = dram(C_BUF0 + dst_buf, tb);
                for (uint32_t i = 0; i < tg; ++i)
                    noc_async_write_page((dst_r0 + r) * op.n_t + c0 + i, acc_dst, out_rd + i * tb);
                noc_async_writes_flushed();
                cb_pop_front(ocb, tg);
            } else if (is_tp_rms) {
                if (is_hub) {
                    tp_stat_arr += n_qk * op.m_t;
                    wait_ge(S_TP_STAT_ARR, tp_stat_arr);
                    const uint32_t sy = nocy[WF1_Y];
                    const uint32_t s0x = nocx[SENDER_X0];
                    noc_async_write(A + HUB_STAT_LOCAL, get_noc_addr(s0x, sy, A + AR_STAT_STAGE), STAT_PKT_BYTES);
                    if constexpr (TP_SIZE == 4u)
                        noc_async_write(A + HUB_STAT_LOCAL, get_noc_addr(nocx[SENDER_X0 + 2u], sy, A + AR_STAT_STAGE), STAT_PKT_BYTES);
                    if (is_qk) {
                        const uint32_t s1x = nocx[SENDER_X0 + 1u];
                        noc_async_write(A + HUB_STAT_LOCAL + T32, get_noc_addr(s1x, sy, A + AR_STAT_STAGE), STAT_PKT_BYTES);
                        if constexpr (TP_SIZE == 4u)
                            noc_async_write(A + HUB_STAT_LOCAL + T32, get_noc_addr(nocx[SENDER_X0 + 3u], sy, A + AR_STAT_STAGE), STAT_PKT_BYTES);
                    }
                    noc_async_write_barrier();
                    inc_w(s0x, sy, S_TP_STAT_SEND);
                    if constexpr (TP_SIZE == 4u) inc_w(nocx[SENDER_X0 + 2u], sy, S_TP_STAT_SEND);
                    if (is_qk) {
                        inc_w(nocx[SENDER_X0 + 1u], sy, S_TP_STAT_SEND);
                        if constexpr (TP_SIZE == 4u) inc_w(nocx[SENDER_X0 + 3u], sy, S_TP_STAT_SEND);
                    }

                    cb_point(CB_O32, A + HUB_STAT_O32, n_qk, T32);
                    cb_wait_front(CB_O32, n_qk);
                    const uint32_t rstd_l1 = get_read_ptr(CB_O32);
                    for (uint32_t qki = 0; qki < n_qk; ++qki) {
                        const uint32_t base_l = qki * op.m_t * ng;
                        for (uint32_t rr = 0; rr < op.m_t; ++rr) {
                            const uint32_t lx = row_map ? nocx[qki * ng] : core_x[base_l + rr * ng];
                            const uint32_t ly = row_map ? nocy[rr] : core_y[base_l + rr * ng];
                            write_fp32_row_r_to_row0(rstd_l1 + qki * T32, rr, lx, ly, A + NM_STAT + T32);
                        }
                    }
                    noc_async_write_barrier();
                    for (uint32_t qki = 0; qki < n_qk; ++qki) {
                        const uint32_t base_l = qki * op.m_t * ng;
                        for (uint32_t rr = 0; rr < op.m_t; ++rr) {
                            const uint32_t lx = row_map ? nocx[qki * ng] : core_x[base_l + rr * ng];
                            const uint32_t ly = row_map ? nocy[rr] : core_y[base_l + rr * ng];
                            inc_w(lx, ly, S_TP_STAT_BACK);
                        }
                    }
                    cb_pop_front(CB_O32, n_qk);
                } else if (is_sender) {
                    const bool is_link0 = (sender_k == 0u || (TP_SIZE == 4u && sender_k == 2u));
                    const bool is_link1 = (sender_k == 1u || (TP_SIZE == 4u && sender_k == 3u));
                    if (is_link0) {
                        wait_ge(S_TP_STAT_SEND, stat_seq);
                        lw_tp_fab::lw_stat_brisc_exchange(
                            fab_st, A + AR_STAT_STAGE, hubx, huby,
                            A + HUB_STAT_PEER_K + stat_slot * (TP_SIZE - 1u) * T32,
                            STAT_PKT_BYTES, lw_tp_fab::FT_STAT_Q_CNT, lw_tp_fab::FT_STAT_Q_BASE);
                        inc_w(hubx, huby, S_TP_STAT_RDY);
                    } else if (is_qk && is_link1) {
                        wait_ge(S_TP_STAT_SEND, q_stat_send);
                        lw_tp_fab::lw_stat_brisc_exchange(
                            fab_st, A + AR_STAT_STAGE, hubx, huby,
                            A + HUB_STAT_PEER_Q + stat_slot * (TP_SIZE - 1u) * T32,
                            STAT_PKT_BYTES, lw_tp_fab::FT_STAT_K_CNT, lw_tp_fab::FT_STAT_K_BASE);
                        inc_w(hubx, huby, S_TP_STAT_RDY);
                    }
                }
            }
        } else if (op.kind == OP_ATTN) {
            const uint32_t nr = 7u;
            uint32_t r_slot = 0, n_heads_me = 0, h_base = 0;
            if (y < nr && x < H_TP) { r_slot = y; h_base = x; n_heads_me = 1u; }
            else if constexpr (H_TP > NCOL) {
                if (y == 7u && x < nr) { r_slot = x; h_base = NCOL; n_heads_me = 1u; }
            }
            if (n_heads_me > 0) {
                const uint32_t r_cnt = (r_slot + 7u < op.m_t) ? 2u : 1u;
                const uint32_t d_stride = op.n_t;
                const auto acc_dst = dram(C_BUF0 + op.dst2_buf, T8);
                cb_point(CB_O8, A + AT_O8, r_cnt * 4u, T8);
                cb_wait_front(CB_O8, r_cnt * 4u);
                const uint32_t rd = get_read_ptr(CB_O8);
                for (uint32_t ri = 0; ri < r_cnt; ++ri) {
                    const uint32_t r = r_slot + ri * 7u;
                    for (uint32_t d = 0; d < 4u; ++d)
                        noc_async_write_page(r * d_stride + h_base * 4u + d, acc_dst, rd + (ri * 4u + d) * T8);
                }
                noc_async_writes_flushed();
                cb_pop_front(CB_O8, r_cnt * 4u);
            }
        }

        if constexpr (LW_IS_IMAGINE == 0) wait_ge(S_NCDONE, oi + 2u);
        else                              wait_ge(S_NCDONE, 2u * oi + 2u);
        barrier(oi + 2u, is_hub, hubx, huby, gx0, gy0, gx1, gy1);
#ifdef LW_PROF
        if constexpr (LW_IS_IMAGINE != 0) {
            if (is_hub && oi >= 3u && oi < 3u + 29u * 13u) {
                p_acc[(oi - 3u) % 13u] += reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) - p_t0;
            }
        }
#endif
        *s_ptr(S_BRDONE) = oi + 1u;
        asm volatile("fence" ::: "memory");
    }
#ifdef LW_PROF
    if constexpr (LW_IS_IMAGINE != 0) {
        if (is_hub) {
            for (uint32_t i = 0; i < 13u; ++i) prof[16u + i] = p_acc[i];
            asm volatile("fence" ::: "memory");
            wrp(C_CTRL, 128, 0, cbase(CB_SYNC) + CTRL_OFF);
            noc_async_write_barrier();
        }
    }
#endif

    if (is_sender) lw_tp_fab::lw_fab_brisc_close(fab_st);
}
