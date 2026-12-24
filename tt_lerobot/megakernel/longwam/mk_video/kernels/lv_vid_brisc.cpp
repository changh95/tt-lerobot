// SPDX-License-Identifier: Apache-2.0
//
// Stages 2 & 3 (LW_CLEAN_PREFILL & LW_VIDEO_IMAGINE) BRISC (NoC 1) — Dual-Group 88-Core + 22 Weight Feeders:
//   - WF0 (y=4) & WF1 (y=9): 22 pure NoC-1 -Y 4-hop disjoint vertical linked multicasts (ZERO wraparound!)
//   - Compute cores (y=0..3, 5..8): drain outputs to DRAM with noc_async_writes_flushed()!
//   - OP_NORM: 1-hop 256B transposed stat gather + leader broadcast!
#include "api/dataflow/dataflow_api.h"
#include "lv_vid_defs.hpp"

using namespace lw;
using namespace lvv;

namespace {

constexpr uint32_t NOPS = get_compile_time_arg_val(CT_NOPS);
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
FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    while (s_read(w) < v) {
    }
}
FORCE_INLINE void wait_credits(uint32_t word0, uint32_t n, const uint32_t* base, uint32_t add) {
    for (uint32_t r = 0; r < n; ++r) {
        while (s_read(word0 + r) < base[r] + add) {
        }
    }
}

FORCE_INLINE void mcast_round(
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t ndst,
    uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src_w, uint32_t flg_w, uint32_t val) {
    if (bytes) {
        noc_async_write_multicast(src, mcast_addr(x0, y0, x1, y1, dst), bytes, ndst, true);
    }
    *s_ptr(src_w) = val;
    asm volatile("fence" ::: "memory");
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(x0, y0, x1, y1, s_addr(flg_w)), ndst);
    noc_async_writes_flushed();
}

FORCE_INLINE void write_fp32_row0_to_row(uint32_t src_tile, uint32_t lx, uint32_t ly, uint32_t dst_tile, uint32_t row_idx) {
    const uint32_t f_lo = (row_idx >= 16) ? 2 : 0;
    const uint32_t rr = row_idx & 15;
    const uint32_t off0 = f_lo * 1024 + rr * 64;
    const uint32_t off1 = (f_lo + 1) * 1024 + rr * 64;
    noc_async_write(src_tile + 0, get_noc_addr(lx, ly, dst_tile + off0), 64);
    noc_async_write(src_tile + 1024, get_noc_addr(lx, ly, dst_tile + off1), 64);
}

FORCE_INLINE void zero_fp32_tail_rows(uint32_t tile_addr, uint32_t ng) {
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

LW_NOINL void barrier(
    uint32_t gen, bool is_hub, uint32_t hubx, uint32_t huby,
    uint32_t gx0, uint32_t gy0, uint32_t gx1, uint32_t gy1) {
    noc_async_write_barrier();
    if (is_hub) {
        wait_ge(S_ARR, (gen - 1u) * (NCORES - 1u));
        *s_ptr(S_SRC_GO) = gen;
        noc_semaphore_set_multicast(
            s_addr(S_SRC_GO), mcast_addr(gx0, gy0, gx1, gy1, s_addr(S_GO)), NCORES - 1u);
        noc_async_writes_flushed();
    } else {
        noc_semaphore_inc(get_noc_addr(hubx, huby, s_addr(S_ARR)), 1);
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

LW_NOINL void feed_weights_brisc(
    const VidOp& op, uint32_t x, uint32_t colx, const uint32_t* nocy,
    uint32_t A, uint32_t oi, uint32_t grp, uint32_t& fbase, uint32_t* wbase) {
    const bool single = (op.flags & MF_SINGLE) != 0;
    const uint32_t col_w = single ? 1u : 2u;
    const uint32_t n_items = single ? op.n_t : (op.n_t >> 1);
    const uint32_t n_vcols = 2u * NCOL;
    const uint32_t vc = (1u - grp) * NCOL + x;
    const uint32_t np = vcol_np(n_items, vc, n_vcols);
    if (np == 0) return;
    const bool largek = (op.flags & MF_LARGEK) != 0;
    const bool wbf16 = (op.flags & MF_WBF16) != 0;
    const bool has_res = (op.flags & (MF_RES_ADD | MF_RES_GATE | MF_EULER)) != 0;
    const bool in0_bfp8 = (op.flags & MF_IN0_BFP8) != 0;
    const uint32_t piece = (op.k_t < PIECE) ? op.k_t : PIECE;
    const uint32_t nq = op.k_t / piece;
    const uint32_t pages = np * nq;
    const uint32_t pb = col_w * piece * (wbf16 ? T16 : T8);
    const uint32_t w_slots = mm_w_slots(largek, wbf16, single);
    const uint32_t nr = (op.m_t < 4u) ? op.m_t : 4u;
    const uint32_t dst = A + (largek ? MMB_W : make_mma_lay(op.m_t, has_res, in0_bfp8).w);
    const uint32_t r_lo = (grp == 1u) ? 5u : 0u;
    const uint32_t ya = nocy[r_lo], yb = nocy[r_lo + nr - 1u];
    const uint32_t y0 = (ya < yb) ? ya : yb;
    const uint32_t y1 = (ya < yb) ? yb : ya;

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
    const uint32_t rowx0 = rta(R_ROWX0), rowx1 = rta(R_ROWX1);
    const uint32_t gx0 = rta(R_GX0), gy0 = rta(R_GY0), gx1 = rta(R_GX1), gy1 = rta(R_GY1);
    uint32_t nocx[12];
    uint32_t nocy[GRID_Y];
    for (uint32_t i = 0; i < 12u; ++i) nocx[i] = rta(R_NOCX0 + i);
    for (uint32_t i = 0; i < GRID_Y; ++i) nocy[i] = rta(R_NOCY0 + i);
    const bool is_hub = (x == HUB_X && y == HUB_Y);

    volatile tt_l1_ptr uint32_t* sb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC));
    for (uint32_t i = 0; i < (COREXY_OFF >> 2); ++i) sb[i] = 0;
    asm volatile("fence" ::: "memory");

    if (is_hub) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), NCORES - 1u);
        *s_ptr(S_SRC_GO) = 1;
        noc_semaphore_set_multicast(
            s_addr(S_SRC_GO), mcast_addr(gx0, gy0, gx1, gy1, s_addr(S_GO)), NCORES - 1u);
        noc_async_writes_flushed();
    } else {
        noc_semaphore_inc(get_noc_addr(hubx, huby, get_semaphore(0)), 1);
        wait_ge(S_GO, 1);
    }

    noc_semaphore_inc(get_noc_addr(get_semaphore(1)), 1);

    if constexpr (LW_IS_IMAGINE == 0) {
        wait_ge(S_NCDONE, 1);
    }

    const uint8_t* core_x = reinterpret_cast<const uint8_t*>(cbase(CB_SYNC) + COREXY_OFF);
    const uint8_t* core_y = core_x + 128;
    const VidOp* optab = reinterpret_cast<const VidOp*>(cbase(CB_OPTAB));
    const uint32_t curop_l1 = cbase(CB_SYNC) + CUROP_OFF;
    const uint32_t A = cbase(CB_ARENA);

    uint32_t fbase = 0;
    uint32_t wbase[4] = {0, 0, 0, 0};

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

        if (op.kind == OP_CAST_16_32 || op.kind == OP_CAST_32_16) {
            const uint32_t total = op.m_t * op.n_t;
            uint32_t n = 0;
            for (uint32_t t = lin; t < total; t += NCORES) ++n;
            if (n > 0) {
                if (op.kind == OP_CAST_16_32) {
                    cb_point(CB_O32, A + NM_O32, n, T32);
                    cb_wait_front(CB_O32, n);
                    const uint32_t rd = get_read_ptr(CB_O32);
                    uint32_t idx = 0;
                    for (uint32_t t = lin; t < total; t += NCORES, ++idx) wrp(C_BUF0 + op.dst0_buf, T32, t, rd + idx * T32);
                    noc_async_writes_flushed();
                    cb_pop_front(CB_O32, n);
                } else {
                    cb_point(CB_O16, A + NM_O16, n, T16);
                    cb_wait_front(CB_O16, n);
                    const uint32_t rd = get_read_ptr(CB_O16);
                    uint32_t idx = 0;
                    for (uint32_t t = lin; t < total; t += NCORES, ++idx) wrp(C_BUF0 + op.dst0_buf, T16, t, rd + idx * T16);
                    noc_async_writes_flushed();
                    cb_pop_front(CB_O16, n);
                }
            }
        } else if (op.kind == OP_MM) {
            if (y == WF0_Y || y == WF1_Y) {
                const uint32_t grp = (y == WF1_Y) ? 1u : 0u;
                feed_weights_brisc(op, x, colx, nocy, A, oi, grp, fbase, wbase);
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
                const bool has_res = (op.flags & (MF_RES_ADD | MF_RES_GATE | MF_EULER)) != 0;
                const bool out_fp32 = has_euler || ((op.flags & MF_OUT_FP32) != 0);
                const uint32_t bfp8_col = (op.flags & MF_LAST_BFP8) ? (op.n_t - op.split_nt) : 0xFFFFu;

                if (r_cnt > 0 && np > 0) {
                    if (!largek) {
                        const bool in0_bfp8 = (op.flags & MF_IN0_BFP8) != 0;
                        const MmaLay L = make_mma_lay(op.m_t, has_res, in0_bfp8);
                        if (single) {
                            const uint32_t batch = (r_cnt <= 2u) ? 3u : ((r_cnt == 3u) ? 2u : 1u);
                            const uint32_t cap = r_cnt * np;
                            const uint32_t ocb = out_fp32 ? CB_O32 : CB_O16;
                            const uint32_t obase = out_fp32 ? (A + L.o32) : (A + L.o16);
                            const uint32_t tb = out_fp32 ? T32 : T16;
                            cb_point(ocb, obase, cap, tb);
                            for (uint32_t g_lo = 0; g_lo < np; g_lo += batch) {
                                const uint32_t g_cnt = (g_lo + batch <= np) ? batch : (np - g_lo);
                                const uint32_t n_out = r_cnt * g_cnt;
                                cb_wait_front(ocb, n_out);
                                const uint32_t rd = get_read_ptr(ocb);
                                for (uint32_t j = 0; j < g_cnt; ++j) {
                                    for (uint32_t ri = 0; ri < r_cnt; ++ri) {
                                        write_mm_col(op, r_slot + ri * 4u, p0 + g_lo + j, rd + (j * r_cnt + ri) * tb, tb);
                                    }
                                }
                                noc_async_writes_flushed();
                                cb_pop_front(ocb, n_out);
                            }
                        } else if (out_fp32) {
                            const uint32_t cap = (op.m_t <= 7u) ? 8u : 4u;
                            cb_point(CB_O32, A + L.o32, cap, T32);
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
                            const uint32_t cap16 = (op.m_t <= 7u) ? 8u : 12u;
                            const uint32_t cap8 = (op.m_t <= 7u) ? 8u : 12u;
                            cb_point(CB_O16, A + L.o16, cap16, T16);
                            cb_point(CB_O8, A + L.o8, cap8, T8);
                            const bool all_bfp8 = (op.flags & MF_OUT_BFP8) != 0;
                            for (uint32_t p = 0; p < np; ++p) {
                                const uint32_t c0 = 2u * (p0 + p);
                                const bool is8 = all_bfp8 || (c0 >= bfp8_col);
                                const uint32_t ocb = is8 ? CB_O8 : CB_O16;
                                const uint32_t tb = is8 ? T8 : T16;
                                if (r_cnt == 4u) {
                                    // Two 2-row sub-passes (rows 0,4 then rows 8,12)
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
                    } else {
                        // Case B (FFN.2): pure bf16 B_XV output drain on BRISC!
                        const uint32_t n_pass = mm_ffn2_passes(op.m_t);
                        cb_point(CB_O16, A + MMB_O32, 20, T16);
                        for (uint32_t p = 0; p < n_pass; ++p) {
                            uint32_t g_lo = 0;
                            const uint32_t g_cnt = mm_ffn2_gcnt(op.m_t, np, p, g_lo);
                            if (g_cnt == 0) continue;
                            const uint32_t n_out = r_cnt * g_cnt;
                            cb_wait_front(CB_O16, n_out);
                            const uint32_t rd = get_read_ptr(CB_O16);
                            for (uint32_t j = 0; j < g_cnt; ++j) {
                                for (uint32_t ri = 0; ri < r_cnt; ++ri) {
                                    write_mm_col(op, r_slot + ri * 4u, p0 + g_lo + j, rd + (j * r_cnt + ri) * T16, T16);
                                }
                            }
                            noc_async_writes_flushed();
                            cb_pop_front(CB_O16, n_out);
                        }
                    }
                }
            }
        } else if (op.kind == OP_NORM) {
            const uint32_t ng = op.aux0;
            const uint32_t tg = op.aux1;
            const bool row_map = (op.m_t <= 10u && ng <= NCOL);
            uint32_t r = 0, g = 0;
            bool active = false;
            if (row_map) {
                active = (y < op.m_t && x < ng);
                r = y;
                g = x;
            } else {
                active = (lin < op.m_t * ng);
                r = lin / ng;
                g = lin - r * ng;
            }
            if (active) {
                const bool is_rms = (op.flags & NF_RMS) != 0;
                const bool out_bfp8 = (op.flags & NF_OUT_BFP8) != 0;
                const uint32_t n_stat = is_rms ? 1u : 2u;
                const uint32_t leader = r * ng;
                const uint32_t lx = row_map ? nocx[0] : core_x[leader];
                const uint32_t ly = row_map ? rowy : core_y[leader];

                if (g == 0) {
                    zero_fp32_tail_rows(A + NM_STAT, ng);
                    if (n_stat == 2u) zero_fp32_tail_rows(A + NM_STAT + T32, ng);
                }

                cb_point(CB_O32, A + NM_O32, n_stat, T32);
                cb_wait_front(CB_O32, n_stat);
                const uint32_t st_src = get_read_ptr(CB_O32);
                write_fp32_row0_to_row(st_src, lx, ly, A + NM_STAT, g);
                if (n_stat == 2u) write_fp32_row0_to_row(st_src + T32, lx, ly, A + NM_STAT + T32, g);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(lx, ly, s_addr(S_NR_ARR)), 1);
                cb_pop_front(CB_O32, n_stat);

                if (g == 0) {
                    cb_wait_front(CB_O32, n_stat);
                    const uint32_t mr_src = get_read_ptr(CB_O32);
                    if (row_map) {
                        const uint32_t xa = nocx[0], xb = nocx[ng - 1u];
                        const uint32_t mx0 = (xa < xb) ? xa : xb;
                        const uint32_t mx1 = (xa < xb) ? xb : xa;
                        noc_async_write(mr_src, get_noc_addr(colx, rowy, A + NM_MR), n_stat * T32);
                        noc_async_write_barrier();
                        *s_ptr(S_NR_RDY_MC) = oi + 1u;
                        asm volatile("fence" ::: "memory");
                        mcast_round(
                            mx0, rowy, mx1, rowy, ng - 1u,
                            mr_src, A + NM_MR, n_stat * T32,
                            S_SRC_MR, S_NR_RDY_MC, oi + 1u);
                    } else {
                        for (uint32_t j = 0; j < ng; ++j) {
                            const uint32_t px = core_x[leader + j], py = core_y[leader + j];
                            noc_async_write(mr_src, get_noc_addr(px, py, A + NM_MR), n_stat * T32);
                        }
                        noc_async_write_barrier();
                        for (uint32_t j = 0; j < ng; ++j) {
                            const uint32_t px = core_x[leader + j], py = core_y[leader + j];
                            noc_semaphore_inc(get_noc_addr(px, py, s_addr(S_NR_RDY)), 1);
                        }
                    }
                    cb_pop_front(CB_O32, n_stat);
                }

                const uint32_t ocb = out_bfp8 ? CB_O8 : CB_O16;
                const uint32_t tb = out_bfp8 ? T8 : T16;
                cb_point(ocb, A + NM_O16, tg, tb);
                cb_wait_front(ocb, tg);
                const uint32_t out_rd = get_read_ptr(ocb);
                const uint32_t c0 = g * tg;
                const auto acc_dst = dram(C_BUF0 + op.dst0_buf, tb);
                for (uint32_t i = 0; i < tg; ++i) {
                    noc_async_write_page((op.dst0_r0 + r) * V_DT + c0 + i, acc_dst, out_rd + i * tb);
                }
                noc_async_writes_flushed();
                cb_pop_front(ocb, tg);
            }
        } else if (op.kind == OP_ATTN) {
            const uint32_t nr = 7u;
            uint32_t r_slot = 0, n_heads_me = 0, h_base = 0;
            if (y < nr) {
                r_slot = y;
                h_base = x;
                n_heads_me = (x + NCOL < 24u) ? 2u : 1u;
            } else if constexpr (NCOL == 11) {
                if ((y == 7u || y == 8u) && x < nr) {
                    r_slot = x;
                    h_base = (y == 7u) ? 22u : 23u;
                    n_heads_me = 1u;
                }
            }
            if (n_heads_me > 0) {
                const uint32_t r_cnt = (r_slot + 7u < op.m_t) ? 2u : 1u;
                const uint32_t ns = (n_heads_me > 1u) ? 2u : 1u;
                const auto acc_dst = dram(C_BUF0 + op.dst2_buf, T8);
                cb_point(CB_O8, A + AT_O8, ns * r_cnt * 4u, T8);
                for (uint32_t bi = 0; bi < n_heads_me; ++bi) {
                    const uint32_t h = h_base + bi * NCOL;
                    cb_wait_front(CB_O8, r_cnt * 4u);
                    const uint32_t rd = get_read_ptr(CB_O8);
                    for (uint32_t ri = 0; ri < r_cnt; ++ri) {
                        const uint32_t r = r_slot + ri * 7u;
                        for (uint32_t d = 0; d < 4u; ++d) {
                            noc_async_write_page(r * V_DT + h * 4u + d, acc_dst, rd + (ri * 4u + d) * T8);
                        }
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(CB_O8, r_cnt * 4u);
                }
            }
        }

        if constexpr (LW_IS_IMAGINE == 0) {
            wait_ge(S_NCDONE, oi + 2u);
        } else {
            wait_ge(S_NCDONE, 2u * oi + 2u);
        }
        barrier(oi + 2u, is_hub, hubx, huby, gx0, gy0, gx1, gy1);
        *s_ptr(S_BRDONE) = oi + 1u;
        asm volatile("fence" ::: "memory");
    }
}
