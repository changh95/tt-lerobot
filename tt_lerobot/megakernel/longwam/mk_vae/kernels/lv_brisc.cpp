// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (LW_VAE_ENC) BRISC (NoC 1):
//   - Zeroes CB_SYNC & executes hardware-zeroed boot barrier + inter-op hub barriers
//   - Drains CB_OUT tiles directly to Row-Aligned TILE_LAYOUT DRAM (ZERO scalar unpack_tiles_to_rm!)
#include "api/dataflow/dataflow_api.h"
#include "lv_defs.hpp"

using namespace lw;
using namespace lv;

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

LW_NOINL void barrier(
    uint32_t gen, bool is_hub, uint32_t hubx, uint32_t huby,
    uint32_t gx0, uint32_t gy0, uint32_t gx1, uint32_t gy1) {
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

    noc_semaphore_inc(get_noc_addr(get_semaphore(1)), 1);
    wait_ge(S_NCDONE, 1);

    // Hardware-zeroed boot barrier: guarantees ALL 110 cores zeroed CB_SYNC before op 0!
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
    *s_ptr(S_BRDONE) = 1;
    asm volatile("fence" ::: "memory");

    const uint32_t A = cbase(CB_ARENA);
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
                    for (uint32_t k = 0; k < op.c_in_t; ++k) {
                        noc_async_write_page(pg0 + k, acc_dst, rd + k * T16);
                    }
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
                    const uint32_t sp = it / op.c_in_t;
                    const uint32_t ct = it - sp * op.c_in_t;
                    const uint32_t ot = sp / frame_out_sp;
                    const uint32_t rem = sp - ot * frame_out_sp;
                    const uint32_t oy = rem / op.w_out_t;
                    const uint32_t tx = rem - oy * op.w_out_t;
                    const uint32_t pg_base = ot * frame_out_t + oy * row_out_t + tx * op.c_out_t;
                    cb_wait_front(CB_OUT, ft);
                    const uint32_t rd = get_read_ptr(CB_OUT);
                    if (ft == 1) {
                        noc_async_write_page(pg_base + ct, acc_dst, rd);
                    } else {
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
                    for (uint32_t j = 0; j < 5; ++j) {
                        noc_async_write_page(lin * 20 + d0 + j, acc_dst, rd + j * T16);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(CB_OUT, 5);
                }
            }
        } else if (op.kind == OP_PATCH4) {
            const uint32_t n_cg = 24;
            const uint32_t n_mt = 13;
            const uint32_t cg = lin % n_cg;
            const uint32_t rank = lin / n_cg;
            const uint32_t stride = (NCORES + n_cg - 1 - cg) / n_cg;
            const uint32_t c0_t = cg * 4;
            const auto acc_dst = dram(C_BUF0 + op.dst_buf, T16);
            cb_point(CB_OUT, A + PT_OUT, 8, T16);
            for (uint32_t mt = rank; mt < n_mt; mt += stride) {
                cb_wait_front(CB_OUT, 4);
                const uint32_t rd = get_read_ptr(CB_OUT);
                for (uint32_t j = 0; j < 4; ++j) {
                    noc_async_write_page(mt * 96 + c0_t + j, acc_dst, rd + j * T16);
                }
                noc_async_writes_flushed();
                cb_pop_front(CB_OUT, 4);
            }
        }

        wait_ge(S_NCDONE, oi + 2);
        barrier(oi + 2, is_hub, hubx, huby, gx0, gy0, gx1, gy1);
        *s_ptr(S_BRDONE) = oi + 2;
        asm volatile("fence" ::: "memory");
    }
}
