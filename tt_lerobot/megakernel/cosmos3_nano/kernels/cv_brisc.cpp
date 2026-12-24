// SPDX-License-Identifier: Apache-2.0
//
// Stage 0 (C3N_VAE_ENC) BRISC (NoC 1):
//   - Zeroes CB_SYNC + global boot barrier across all 110 cores (zero startup race!)
//   - Coordinates hub barrier between VAE ops
//   - Drains CB_OUT (bf16) and CB_OUT32 (fp32 X_VID splice) directly to TILE_LAYOUT DRAM!
#include "api/dataflow/dataflow_api.h"
#include "cv_defs.hpp"

using namespace c3n;
using namespace cv;

namespace {

constexpr uint32_t NOPS = get_compile_time_arg_val(CT_NOPS);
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
    while (s_read(w) < v) {
    }
}

C3_NOINL void barrier(
    uint32_t gen, bool is_hub, uint32_t hubx, uint32_t huby,
    uint32_t gx0, uint32_t gy0, uint32_t gx1, uint32_t gy1) {
    noc_async_write_barrier();
    noc_async_atomic_barrier();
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

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    const uint32_t x = rta(R_X), y = rta(R_Y), lin = rta(R_LIN);
    const uint32_t hubx = rta(R_HUBX), huby = rta(R_HUBY);
    const uint32_t gx0 = rta(R_GX0), gy0 = rta(R_GY0), gx1 = rta(R_GX1), gy1 = rta(R_GY1);
    const bool is_hub = (x == HUB_X && y == HUB_Y);

    volatile tt_l1_ptr uint32_t* sb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC));
    for (uint32_t i = 0; i < (OPTAB_OFF >> 2); ++i) sb[i] = 0;
    asm volatile("fence" ::: "memory");

    // Global boot barrier before releasing NCRISC (guarantees ALL 110 cores zeroed CB_SYNC!)
    const uint32_t sem_arr = get_semaphore(0), sem_go = get_semaphore(1);
    noc_semaphore_inc(get_noc_addr(hubx, huby, sem_arr), 1);
    if (is_hub) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr), NCORES);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go) = 1;
        noc_semaphore_set_multicast(sem_go, mcast_addr(gx0, gy0, gx1, gy1, sem_go), NCORES - 1);
        noc_async_writes_flushed();
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go), 1);

    wait_ge(S_NCDONE, 1);

    const uint32_t A = cbase(CB_ARENA);
    const VaeOp* ops = reinterpret_cast<const VaeOp*>(cbase(CB_SYNC) + OPTAB_OFF);

    for (uint32_t oi = 0; oi < NOPS; ++oi) {
        const VaeOp op = ops[oi];

        if (op.kind == OP_CONV) {
            const uint32_t n_cg = op.c_out_t / op.c_blk;
            const uint32_t rows_per_cg = GRID_Y / n_cg;
            if (y < n_cg * rows_per_cg) {
                const uint32_t cg = y / rows_per_cg;
                const uint32_t y0 = cg * rows_per_cg;
                const uint32_t grp_size = rows_per_cg * NCOL;
                const uint32_t grp_rank = (y - y0) * NCOL + x;
                const uint32_t base_r = op.h_out / grp_size;
                const uint32_t rem_r = op.h_out - base_r * grp_size;
                const uint32_t nwork = base_r + (grp_rank < rem_r ? 1 : 0);
                const uint32_t oy0 = grp_rank * base_r + (grp_rank < rem_r ? grp_rank : rem_r);
                const uint32_t c0_t = cg * op.c_blk;
                const uint32_t out_row_tiles = op.w_out_t * op.c_blk;
                const auto acc_dst = dram(C_BUF0 + op.dst_buf, T16);

                if (nwork > 0) {
                    cb_point(CB_OUT, A + CV_OUT, 2 * out_row_tiles, T16);
                    for (uint32_t w = 0; w < nwork; ++w) {
                        const uint32_t oy = oy0 + w;
                        cb_wait_front(CB_OUT, out_row_tiles);
                        const uint32_t rd = get_read_ptr(CB_OUT);
                        for (uint32_t tx = 0; tx < op.w_out_t; ++tx) {
                            const uint32_t pg0 = (oy * op.w_out_t + tx) * op.c_out_t + c0_t;
                            for (uint32_t j = 0; j < op.c_blk; ++j) {
                                noc_async_write_page(pg0 + j, acc_dst, rd + (tx * op.c_blk + j) * T16);
                            }
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(CB_OUT, out_row_tiles);
                    }
                }
            }
        } else if (op.kind == OP_RMS) {
            const uint32_t n_mt = op.h_in * op.w_in_t;
            const auto acc_dst = dram(C_BUF0 + op.dst_buf, T16);
            uint32_t nwork = 0;
            for (uint32_t mt = lin; mt < n_mt; mt += NCORES) ++nwork;
            if (nwork > 0) {
                cb_point(CB_OUT, A + RM_OUT, 2 * op.c_in_t, T16);
                for (uint32_t mt = lin; mt < n_mt; mt += NCORES) {
                    cb_wait_front(CB_OUT, op.c_in_t);
                    const uint32_t rd = get_read_ptr(CB_OUT);
                    const uint32_t pg0 = mt * op.c_in_t;
                    for (uint32_t k = 0; k < op.c_in_t; ++k) {
                        noc_async_write_page(pg0 + k, acc_dst, rd + k * T16);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(CB_OUT, op.c_in_t);
                }
            }
        } else if (op.kind == OP_AVGDOWN) {
            const uint32_t ft = op.flags;
            const uint32_t total_items = op.h_out * op.w_out_t * op.c_in_t;
            const uint32_t row_out_t = op.w_out_t * op.c_out_t;
            const auto acc_dst = dram(C_BUF0 + op.dst_buf, T16);
            uint32_t nwork = 0;
            for (uint32_t it = lin; it < total_items; it += NCORES) ++nwork;
            if (nwork > 0) {
                cb_point(CB_OUT, A + AD_OUT, 2 * ft, T16);
                for (uint32_t it = lin; it < total_items; it += NCORES) {
                    const uint32_t sp = it / op.c_in_t;
                    const uint32_t ct = it - sp * op.c_in_t;
                    const uint32_t oy = sp / op.w_out_t;
                    const uint32_t tx = sp - oy * op.w_out_t;
                    cb_wait_front(CB_OUT, ft);
                    const uint32_t rd = get_read_ptr(CB_OUT);
                    if (ft == 1) {
                        noc_async_write_page(oy * row_out_t + tx * op.c_out_t + ct, acc_dst, rd);
                    } else {
                        noc_async_write_page(oy * row_out_t + tx * op.c_out_t + 2 * ct + 0, acc_dst, rd + 0 * T16);
                        noc_async_write_page(oy * row_out_t + tx * op.c_out_t + 2 * ct + 1, acc_dst, rd + 1 * T16);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(CB_OUT, ft);
                }
            }
        } else if (op.kind == OP_MID_ATTN) {
            if (lin < MA_ROWS) {
                cb_point(CB_OUT, A + MA_OUT, 20, T16);
                const auto acc_dst = dram(C_BUF0 + op.dst_buf, T16);
                for (uint32_t d0 = 0; d0 < 20; d0 += 5) {
                    cb_wait_front(CB_OUT, 5);
                    const uint32_t rd = get_read_ptr(CB_OUT);
                    for (uint32_t j = 0; j < 5; ++j) {
                        noc_async_write_page(lin * 20 + d0 + j, acc_dst, rd + j * T16);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(CB_OUT, 5);
                }
            }
        } else if (op.kind == OP_QUANT_PATCH) {
            if (lin < 12) {
                cb_point(CB_OUT32, A + QP_OUT32, 1, T32);
                const uint32_t mt = lin / 6;
                const uint32_t ct = lin % 6;
                const auto acc_dst = dram(C_BUF0 + op.dst_buf, T32);
                cb_wait_front(CB_OUT32, 1);
                noc_async_write_page(mt * 6 + ct, acc_dst, get_read_ptr(CB_OUT32));
                noc_async_writes_flushed();
                cb_pop_front(CB_OUT32, 1);
            }
        }

        wait_ge(S_NCDONE, oi + 2);
        barrier(oi + 1, is_hub, hubx, huby, gx0, gy0, gx1, gy1);
        *s_ptr(S_BRDONE) = oi + 1;
        asm volatile("fence" ::: "memory");
    }
    noc_async_full_barrier();
}
