// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (FASTWAM_VIDEO_PREFILL) BRISC (NoC 1, Y-first) — v4 Pure Vertical Weight Mcast + Output Drain:
//   - Weight feeders (WF0=y4, WF1=y9, WF_Y=y8): 100% pure -Y disjoint vertical linked multicast (4 hops, 0 wrap!)
//   - Compute cores: ONLY drain output tiles to DRAM (ZERO horizontal IN0 multicasts on NoC-1!)
//   - OP_NORM: 1-hop 256B stat gather + disjoint linked mcast for [mu, rstd] / [rstd]!
#include "api/dataflow/dataflow_api.h"
#include "fp_defs.hpp"

using namespace fw;
using namespace fp;

namespace {

constexpr uint32_t NOPS = get_compile_time_arg_val(CT_NOPS);
constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
FW_NOINL void wrp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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

FW_NOINL void barrier(
    uint32_t gen, bool is_hub, uint32_t hubx, uint32_t huby,
    uint32_t gx0, uint32_t gy0, uint32_t gx1, uint32_t gy1) {
    noc_async_write_barrier();
    if (is_hub) {
        wait_ge(S_ARR, gen * (NCORES - 1));
        *s_ptr(S_SRC_GO) = gen;
        noc_semaphore_set_multicast(
            s_addr(S_SRC_GO), mcast_addr(gx0, gy0, gx1, gy1, s_addr(S_GO)), NCORES - 1);
        noc_async_writes_flushed();
    } else {
        noc_semaphore_inc(get_noc_addr(hubx, huby, s_addr(S_ARR)), 1);
        wait_ge(S_GO, gen);
    }
}

FW_NOINL void write_mm_col(const VidOp& op, uint32_t r, uint32_t col, uint32_t l1, uint32_t tile_bytes) {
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

// Dual-NoC Weight Feeder (BRISC half = pure NoC-1 -Y vertical linked multicast, ZERO horizontal interference!):
FW_HOT void feed_weights_brisc(
    const VidOp& op, uint32_t x, uint32_t colx, const uint32_t* nocy,
    uint32_t A, uint32_t oi, uint32_t grp, bool dual, uint32_t& fbase, uint32_t* wbase) {
    const bool single = (op.flags & MF_SINGLE) != 0;
    const uint32_t col_w = single ? 1 : 2;
    const uint32_t n_items = single ? op.n_t : (op.n_t >> 1);
    const uint32_t n_vcols = dual ? (2 * NCOL) : NCOL;
    const uint32_t vc = (dual ? (1 - grp) : grp) * NCOL + x;
    const uint32_t np = vcol_np(n_items, vc, n_vcols);
    if (np == 0) return;
    const bool largek = (op.flags & MF_LARGEK) != 0;
    const bool wbf16 = (op.flags & MF_WBF16) != 0;
    const uint32_t piece = (op.k_t < PIECE) ? op.k_t : PIECE;
    const uint32_t nq = op.k_t / piece;
    const uint32_t pages = np * nq;
    const uint32_t pb = col_w * piece * (wbf16 ? T16 : T8);
    const uint32_t w_slots = mm_w_slots(largek, wbf16, single);
    const uint32_t nr = op.m_t;
    const uint32_t s0 = A;
    const uint32_t dst = A + (largek ? MMB_W : MMA_W);
    const uint32_t r_lo = (dual && grp == 1) ? 5 : 0;
    const uint32_t ya = nocy[r_lo], yb = nocy[r_lo + nr - 1];
    const uint32_t y0 = (ya < yb) ? ya : yb;
    const uint32_t y1 = (ya < yb) ? yb : ya;

    uint32_t w_slot = 0;
    for (uint32_t j = 0; j < pages; ++j) {
        wait_ge(S_F_PROD, fbase + j + 1);
        wait_credits(S_W_RDY0, nr, wbase, j + 1);
        mcast_round(
            colx, y0, colx, y1, nr,
            s0 + (j & (F_SLOTS - 1)) * pb, dst + w_slot * pb, pb,
            S_SRC_W, S_W_VAL, (oi << 16) + j + 1);
        *s_ptr(S_F_CONS) = fbase + j + 1;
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
    const uint32_t colx = rta(R_COLX);
    const uint32_t rowx0 = rta(R_ROWX0), rowx1 = rta(R_ROWX1);
    const uint32_t gx0 = rta(R_GX0), gy0 = rta(R_GY0), gx1 = rta(R_GX1), gy1 = rta(R_GY1);
    uint32_t nocy[GRID_Y];
    for (uint32_t i = 0; i < GRID_Y; ++i) nocy[i] = rta(R_NOCY0 + i);
    const bool is_hub = (x == HUB_X && y == HUB_Y);

    volatile tt_l1_ptr uint32_t* sb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC));
    for (uint32_t i = 0; i < (COREXY_OFF >> 2); ++i) sb[i] = 0;
    asm volatile("fence" ::: "memory");

    noc_semaphore_inc(get_noc_addr(get_semaphore(1)), 1);
    wait_ge(S_NCDONE, 1);

    const uint8_t* core_x = reinterpret_cast<const uint8_t*>(cbase(CB_SYNC) + COREXY_OFF);
    const uint8_t* core_y = core_x + 128;
    const VidOp* ops = reinterpret_cast<const VidOp*>(cbase(CB_OPTAB));
    const uint32_t A = cbase(CB_ARENA);

    uint32_t fbase = 0;
    uint32_t wbase[5] = {0, 0, 0, 0, 0};

    for (uint32_t oi = 0; oi < NOPS; ++oi) {
        const VidOp op = ops[oi];

        if (op.kind == OP_INIT_X) {
            if (lin < 96) {
                const uint32_t r = lin / 24;
                const uint32_t g = lin - r * 24;
                cb_point(CB_O32, A + NM_O32, 4, T32);
                cb_wait_front(CB_O32, 4);
                const uint32_t rd = get_read_ptr(CB_O32);
                for (uint32_t i = 0; i < 4; ++i) wrp(C_BUF0 + op.dst0_buf, T32, r * 96 + g * 4 + i, rd + i * T32);
                noc_async_writes_flushed();
                cb_pop_front(CB_O32, 4);
            }
        } else if (op.kind == OP_MM) {
            const bool dual = (op.m_t == 4);
            const bool single = (op.flags & MF_SINGLE) != 0;
            const uint32_t col_w = single ? 1 : 2;
            const bool largek = (op.flags & MF_LARGEK) != 0;
            const bool out_fp32 = (op.flags & (MF_RES_ADD | MF_RES_GATE)) != 0;

            if (dual && (y == WF0_Y || y == WF1_Y)) {
                const uint32_t grp = (y == WF1_Y) ? 1 : 0;
                feed_weights_brisc(op, x, colx, nocy, A, oi, grp, true, fbase, wbase);
            } else if (!dual && y == WF_Y) {
                feed_weights_brisc(op, x, colx, nocy, A, oi, 0, false, fbase, wbase);
            } else {
                const bool is_comp = dual ? true : (y < op.m_t);
                if (is_comp) {
                    const uint32_t grp = (dual && y >= 5) ? 1 : 0;
                    const uint32_t r = (dual && y >= 5) ? (y - 5) : y;
                    const uint32_t n_vcols = dual ? (2 * NCOL) : NCOL;
                    const uint32_t vc = (dual ? (1 - grp) : grp) * NCOL + x;
                    const uint32_t n_items = single ? op.n_t : (op.n_t >> 1);
                    const uint32_t np = vcol_np(n_items, vc, n_vcols);
                    const uint32_t p0 = vcol_p0(n_items, vc, n_vcols);
                    if (np > 0) {
                        if (!largek) {
                            if (single) {
                                // Split 2 + (np-2) pipelined drain so first 2 tiles write to DRAM while remaining compute!
                                const uint32_t ocb = out_fp32 ? CB_O32 : CB_O16;
                                const uint32_t obase = out_fp32 ? (A + MMA_O32) : (A + MMA_O16);
                                const uint32_t tb = out_fp32 ? T32 : T16;
                                cb_point(ocb, obase, 6, tb);
                                const uint32_t n0 = (np > 2) ? 2 : np;
                                cb_wait_front(ocb, n0);
                                const uint32_t rd0 = get_read_ptr(ocb);
                                for (uint32_t j = 0; j < n0; ++j) write_mm_col(op, r, p0 + j, rd0 + j * tb, tb);
                                noc_async_writes_flushed();
                                cb_pop_front(ocb, n0);
                                if (np > n0) {
                                    const uint32_t n1 = np - n0;
                                    cb_wait_front(ocb, n1);
                                    const uint32_t rd1 = get_read_ptr(ocb);
                                    for (uint32_t j = 0; j < n1; ++j) write_mm_col(op, r, p0 + n0 + j, rd1 + j * tb, tb);
                                    noc_async_writes_flushed();
                                    cb_pop_front(ocb, n1);
                                }
                            } else if (out_fp32) {
                                cb_point(CB_O32, A + MMA_O32, 8, T32);
                                for (uint32_t p = 0; p < np; ++p) {
                                    cb_wait_front(CB_O32, 2);
                                    const uint32_t rd = get_read_ptr(CB_O32);
                                    const uint32_t c0 = 2 * (p0 + p);
                                    write_mm_col(op, r, c0 + 0, rd, T32);
                                    write_mm_col(op, r, c0 + 1, rd + T32, T32);
                                    noc_async_writes_flushed();
                                    cb_pop_front(CB_O32, 2);
                                }
                            } else {
                                cb_point(CB_O16, A + MMA_O16, 8, T16);
                                for (uint32_t p = 0; p < np; ++p) {
                                    cb_wait_front(CB_O16, 2);
                                    const uint32_t rd = get_read_ptr(CB_O16);
                                    const uint32_t c0 = 2 * (p0 + p);
                                    write_mm_col(op, r, c0 + 0, rd, T16);
                                    write_mm_col(op, r, c0 + 1, rd + T16, T16);
                                    noc_async_writes_flushed();
                                    cb_pop_front(CB_O16, 2);
                                }
                            }
                        } else {
                            const uint32_t nt = col_w * np;
                            cb_point(CB_O32, A + MMB_O32, nt, T32);
                            cb_wait_front(CB_O32, nt);
                            const uint32_t rd = get_read_ptr(CB_O32);
                            const uint32_t c0 = col_w * p0;
                            for (uint32_t j = 0; j < nt; ++j) write_mm_col(op, r, c0 + j, rd + j * T32, T32);
                            noc_async_writes_flushed();
                            cb_pop_front(CB_O32, nt);
                        }
                    }
                }
            }
        } else if (op.kind == OP_NORM) {
            uint32_t r = 0, g = 0;
            if (norm_role(op.m_t, x, y, lin, r, g)) {
                const uint32_t ng = op.aux0;
                const uint32_t tg = op.aux1;
                const bool is_rms = (op.flags & NF_RMS) != 0;
                const uint32_t n_stat = is_rms ? 1 : 2;
                const uint32_t ly_log = (op.m_t == 4) ? (2 * r) : r;
                const uint32_t leader = ly_log * NCOL;
                const uint32_t lx = core_x[leader], ly = core_y[leader];

                if (g == 0) {
                    zero_fp32_tail_rows(A + NM_STAT, ng);
                    if (n_stat == 2) zero_fp32_tail_rows(A + NM_STAT + T32, ng);
                }

                cb_point(CB_O32, A + NM_O32, n_stat, T32);
                cb_wait_front(CB_O32, n_stat);
                const uint32_t st_src = get_read_ptr(CB_O32);
                write_fp32_row0_to_row(st_src, lx, ly, A + NM_STAT, g);
                if (n_stat == 2) write_fp32_row0_to_row(st_src + T32, lx, ly, A + NM_STAT + T32, g);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(lx, ly, s_addr(S_NR_ARR)), 1);
                cb_pop_front(CB_O32, n_stat);

                if (g == 0) {
                    cb_wait_front(CB_O32, n_stat);
                    const uint32_t mr_src = get_read_ptr(CB_O32);
                    const uint32_t mr_bytes = n_stat * T32;
                    const uint32_t flag_v = oi + 1;
                    noc_async_write(mr_src, get_noc_addr(lx, ly, A + NM_MR), mr_bytes);
                    noc_async_write_barrier();
                    *s_ptr(S_NR_RDY) = flag_v;
                    asm volatile("fence" ::: "memory");
                    if (op.m_t == 4) {
                        const uint32_t ya = nocy[2 * r], yb = nocy[2 * r + 1];
                        const uint32_t ry0 = (ya < yb) ? ya : yb;
                        const uint32_t ry1 = (ya < yb) ? yb : ya;
                        mcast_round(rowx0, ry0, rowx1, ry1, 2 * NCOL - 1, mr_src, A + NM_MR, mr_bytes, S_SRC_NR, S_NR_RDY, flag_v);
                        for (uint32_t j = 0; j < 2; ++j) {
                            const uint32_t plin = 8 * NCOL + 2 * r + j;
                            noc_async_write(mr_src, get_noc_addr(core_x[plin], core_y[plin], A + NM_MR), mr_bytes);
                        }
                        noc_async_write_barrier();
                        for (uint32_t j = 0; j < 2; ++j) {
                            const uint32_t plin = 8 * NCOL + 2 * r + j;
                            noc_async_write(s_addr(S_SRC_NR), get_noc_addr(core_x[plin], core_y[plin], s_addr(S_NR_RDY)), 4);
                        }
                        noc_async_writes_flushed();
                    } else {
                        const uint32_t ry = nocy[r];
                        mcast_round(rowx0, ry, rowx1, ry, NCOL - 1, mr_src, A + NM_MR, mr_bytes, S_SRC_NR, S_NR_RDY, flag_v);
                        for (uint32_t j = 0; j < 5; ++j) {
                            const uint32_t plin = 5 * NCOL + 5 * r + j;
                            noc_async_write(mr_src, get_noc_addr(core_x[plin], core_y[plin], A + NM_MR), mr_bytes);
                        }
                        noc_async_write_barrier();
                        for (uint32_t j = 0; j < 5; ++j) {
                            const uint32_t plin = 5 * NCOL + 5 * r + j;
                            noc_async_write(s_addr(S_SRC_NR), get_noc_addr(core_x[plin], core_y[plin], s_addr(S_NR_RDY)), 4);
                        }
                        noc_async_writes_flushed();
                    }
                    cb_pop_front(CB_O32, n_stat);
                }

                cb_point(CB_O16, A + NM_O16, tg, T16);
                cb_wait_front(CB_O16, tg);
                const uint32_t out_rd = get_read_ptr(CB_O16);
                const uint32_t c0 = g * tg;
                for (uint32_t i = 0; i < tg; ++i) wrp(C_BUF0 + op.dst0_buf, T16, (op.dst0_r0 + r) * 96 + c0 + i, out_rd + i * T16);
                noc_async_writes_flushed();
                cb_pop_front(CB_O16, tg);
            }
        } else if (op.kind == OP_ATTN) {
            uint32_t r = 0, h = 0;
            if (attn_role(x, y, r, h)) {
                cb_point(CB_O16, A + AT_O16, 4, T16);
                cb_wait_front(CB_O16, 4);
                const uint32_t rd = get_read_ptr(CB_O16);
                for (uint32_t d = 0; d < 4; ++d) wrp(C_BUF0 + op.dst2_buf, T16, r * 96 + h * 4 + d, rd + d * T16);
                noc_async_writes_flushed();
                cb_pop_front(CB_O16, 4);
            }
        }

        wait_ge(S_NCDONE, oi + 2);
        barrier(oi + 1, is_hub, hubx, huby, gx0, gy0, gx1, gy1);
        *s_ptr(S_BRDONE) = oi + 1;
        asm volatile("fence" ::: "memory");
    }
}
