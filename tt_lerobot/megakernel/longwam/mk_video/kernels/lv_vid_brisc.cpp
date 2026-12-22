// SPDX-License-Identifier: Apache-2.0
//
// Stages 2 & 3 (LW_CLEAN_PREFILL & LW_VIDEO_IMAGINE) BRISC (NoC 1):
//   - Hardware-zeroed boot barrier + per-op Hub global barrier
//   - Drains TRISC outputs to DRAM (OP_MM w/ r_cnt in {1,2}, OP_NORM, OP_ATTN, OP_CAST)
//   - Executes row-leader stats gather & [mu, rstd]/[rstd] unicast broadcast during OP_NORM
#include "api/dataflow/dataflow_api.h"
#include "lv_vid_defs.hpp"

using namespace lw;
using namespace lvv;

namespace {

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

LW_NOINL void barrier(uint32_t gen, bool is_hub, uint32_t hubx, uint32_t huby, uint32_t gx0, uint32_t gy0, uint32_t gx1, uint32_t gy1) {
    noc_async_write_barrier();
    if (is_hub) {
        wait_ge(S_ARR, (gen - 1) * (NCORES - 1));
        *s_ptr(S_SRC_GO) = gen;
        noc_semaphore_set_multicast(
            s_addr(S_SRC_GO), mcast_addr(gx0, gy0, gx1, gy1, s_addr(S_GO)), NCORES - 1);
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

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    const uint32_t x = rta(R_X), y = rta(R_Y), lin = rta(R_LIN);
    const uint32_t hubx = rta(R_HUBX), huby = rta(R_HUBY);
    const uint32_t gx0 = rta(R_GX0), gy0 = rta(R_GY0), gx1 = rta(R_GX1), gy1 = rta(R_GY1);
    const bool is_hub = (x == HUB_X && y == HUB_Y);

    volatile tt_l1_ptr uint32_t* sb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC));
    for (uint32_t i = 0; i < (COREXY_OFF >> 2); ++i) sb[i] = 0;
    asm volatile("fence" ::: "memory");

    // Hardware-zeroed boot barrier BEFORE releasing NCRISC so all 110 cores zeroed CB_SYNC!
    if (is_hub) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), NCORES - 1);
        *s_ptr(S_SRC_GO) = 1;
        noc_semaphore_set_multicast(
            s_addr(S_SRC_GO), mcast_addr(gx0, gy0, gx1, gy1, s_addr(S_GO)), NCORES - 1);
        noc_async_writes_flushed();
    } else {
        noc_semaphore_inc(get_noc_addr(hubx, huby, get_semaphore(0)), 1);
        wait_ge(S_GO, 1);
    }

    noc_semaphore_inc(get_noc_addr(get_semaphore(1)), 1);

    const uint8_t* core_x = reinterpret_cast<const uint8_t*>(cbase(CB_SYNC) + COREXY_OFF);
    const uint8_t* core_y = core_x + 128;
    const uint32_t curop_l1 = cbase(CB_SYNC) + CUROP_OFF;
    const uint32_t A = cbase(CB_ARENA);

    for (uint32_t oi = 0;; ++oi) {
        wait_ge(S_NCDONE, 2 * oi + 1);
        if (s_read(S_NCDONE) == 0xFFFFFFFFu) break;
        const VidOp op = *reinterpret_cast<const VidOp*>(curop_l1);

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
                    for (uint32_t t = lin; t < total; t += NCORES, ++idx) {
                        wrp(C_BUF0 + op.dst0_buf, T32, t, rd + idx * T32);
                    }
                    noc_async_write_barrier();
                    cb_pop_front(CB_O32, n);
                } else {
                    cb_point(CB_O16, A + NM_O16, n, T16);
                    cb_wait_front(CB_O16, n);
                    const uint32_t rd = get_read_ptr(CB_O16);
                    uint32_t idx = 0;
                    for (uint32_t t = lin; t < total; t += NCORES, ++idx) {
                        wrp(C_BUF0 + op.dst0_buf, T16, t, rd + idx * T16);
                    }
                    noc_async_write_barrier();
                    cb_pop_front(CB_O16, n);
                }
            }
        } else if (op.kind == OP_MM) {
            const uint32_t nr = (op.m_t > 7) ? 7 : op.m_t;
            if (y < nr) {
                const uint32_t n_pairs = op.n_t >> 1;
                const uint32_t np = col_np(n_pairs, x);
                const uint32_t p0 = col_p0(n_pairs, x);
                const uint32_t r_cnt = (y + 7 < op.m_t) ? 2 : 1;
                const bool largek = (op.flags & MF_LARGEK) != 0;
                const bool out_fp32 = (op.flags & (MF_RES_ADD | MF_RES_GATE | MF_EULER | MF_OUT_FP32)) != 0;
                if (np > 0) {
                    if (!largek) {
                        const uint32_t ocb = out_fp32 ? CB_O32 : CB_O16;
                        const uint32_t obase = out_fp32 ? (A + MMA_O32) : (A + MMA_O16);
                        const uint32_t tb = out_fp32 ? T32 : T16;
                        cb_point(ocb, obase, r_cnt * 2, tb);
                        for (uint32_t p = 0; p < np; ++p) {
                            cb_wait_front(ocb, r_cnt * 2);
                            const uint32_t rd = get_read_ptr(ocb);
                            const uint32_t c0 = 2 * (p0 + p);
                            write_mm_col(op, y, c0, rd, tb);
                            write_mm_col(op, y, c0 + 1, rd + tb, tb);
                            if (r_cnt == 2) {
                                write_mm_col(op, y + 7, c0, rd + 2 * tb, tb);
                                write_mm_col(op, y + 7, c0 + 1, rd + 3 * tb, tb);
                            }
                            noc_async_write_barrier();
                            cb_pop_front(ocb, r_cnt * 2);
                        }
                    } else {
                        const uint32_t nt = 2 * np;
                        const uint32_t tot = r_cnt * nt;
                        cb_point(CB_O32, A + MMB_O32, tot, T32);
                        cb_wait_front(CB_O32, tot);
                        const uint32_t rd = get_read_ptr(CB_O32);
                        const uint32_t c0 = 2 * p0;
                        for (uint32_t j = 0; j < nt; ++j) {
                            write_mm_col(op, y, c0 + j, rd + j * T32, T32);
                            if (r_cnt == 2) {
                                write_mm_col(op, y + 7, c0 + j, rd + (nt + j) * T32, T32);
                            }
                        }
                        noc_async_write_barrier();
                        cb_pop_front(CB_O32, tot);
                    }
                }
            }
        } else if (op.kind == OP_NORM) {
            const uint32_t ng = op.aux0;
            const uint32_t tg = op.aux1;
            const uint32_t active = op.m_t * ng;
            if (lin < active) {
                const uint32_t r = lin / ng;
                const uint32_t g = lin - r * ng;
                const bool is_rms = (op.flags & NF_RMS) != 0;
                const uint32_t n_stat = is_rms ? 1 : 2;
                const uint32_t leader = r * ng;

                cb_point(CB_O32, A + NM_O32, n_stat, T32);
                cb_wait_front(CB_O32, n_stat);
                const uint32_t st_src = get_read_ptr(CB_O32);
                const uint32_t lx = core_x[leader], ly = core_y[leader];
                noc_async_write(st_src, get_noc_addr(lx, ly, A + NM_STAT + g * n_stat * T32), n_stat * T32);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(lx, ly, s_addr(S_NR_ARR)), 1);
                cb_pop_front(CB_O32, n_stat);

                if (g == 0) {
                    cb_wait_front(CB_O32, n_stat);
                    const uint32_t mr_src = get_read_ptr(CB_O32);
                    for (uint32_t j = 0; j < ng; ++j) {
                        const uint32_t px = core_x[leader + j], py = core_y[leader + j];
                        noc_async_write(mr_src, get_noc_addr(px, py, A + NM_MR), n_stat * T32);
                    }
                    noc_async_write_barrier();
                    for (uint32_t j = 0; j < ng; ++j) {
                        const uint32_t px = core_x[leader + j], py = core_y[leader + j];
                        noc_semaphore_inc(get_noc_addr(px, py, s_addr(S_NR_RDY)), 1);
                    }
                    cb_pop_front(CB_O32, n_stat);
                }

                cb_point(CB_O16, A + NM_O16, tg, T16);
                cb_wait_front(CB_O16, tg);
                const uint32_t out_rd = get_read_ptr(CB_O16);
                const uint32_t c0 = g * tg;
                for (uint32_t i = 0; i < tg; ++i) {
                    wrp(C_BUF0 + op.dst0_buf, T16, (op.dst0_r0 + r) * V_DT + c0 + i, out_rd + i * T16);
                }
                noc_async_write_barrier();
                cb_pop_front(CB_O16, tg);
            }
        } else if (op.kind == OP_ATTN) {
            const uint32_t total_items = op.m_t * 24;
            cb_point(CB_O16, A + AT_O16, 4, T16);
            for (uint32_t it = lin; it < total_items; it += NCORES) {
                const uint32_t r = it / 24;
                const uint32_t h = it - r * 24;
                cb_wait_front(CB_O16, 4);
                const uint32_t rd = get_read_ptr(CB_O16);
                for (uint32_t d = 0; d < 4; ++d) {
                    wrp(C_BUF0 + op.dst2_buf, T16, r * V_DT + h * 4 + d, rd + d * T16);
                }
                noc_async_write_barrier();
                cb_pop_front(CB_O16, 4);
            }
        }

        wait_ge(S_NCDONE, 2 * oi + 2);
        barrier(oi + 2, is_hub, hubx, huby, gx0, gy0, gx1, gy1);
        *s_ptr(S_BRDONE) = oi + 1;
        asm volatile("fence" ::: "memory");
    }
}
