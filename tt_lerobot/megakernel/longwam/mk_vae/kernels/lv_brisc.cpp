// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (LW_VAE_ENC) BRISC (NoC 1):
//   - Zeroes CB_SYNC & coordinates global hub barrier between VAE ops
//   - Drains CB_OUT tiles from TRISC -> unpacks to ROW_MAJOR or writes directly to TILE_LAYOUT DRAM
#include "api/dataflow/dataflow_api.h"
#include "lv_defs.hpp"

using namespace lw;
using namespace lv;

namespace {

constexpr uint32_t NOPS = get_compile_time_arg_val(CT_NOPS);
constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
LW_NOINL void wrp(uint32_t arg, uint32_t page_sz, uint32_t page, uint32_t l1) {
    noc_async_write_page(page, dram(arg, page_sz), l1);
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

LW_HOT void unpack_tiles_to_rm(uint32_t src_tiles, uint32_t dst_rm, uint32_t c_t, uint32_t row_stride_u64) {
    const uint64_t* src_base = reinterpret_cast<const uint64_t*>(src_tiles);
    uint64_t* dst_base = reinterpret_cast<uint64_t*>(dst_rm);
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t f_lo = (r >= 16) ? 2 : 0;
        const uint32_t rr = r & 15;
        uint64_t* drow = dst_base + r * row_stride_u64;
        const uint32_t off0 = f_lo * 64 + rr * 4;
        const uint32_t off1 = (f_lo + 1) * 64 + rr * 4;
        for (uint32_t ct = 0; ct < c_t; ++ct) {
            const uint64_t* st = src_base + ct * 256;
            uint64_t* dc = drow + ct * 8;
            dc[0] = st[off0 + 0];
            dc[1] = st[off0 + 1];
            dc[2] = st[off0 + 2];
            dc[3] = st[off0 + 3];
            dc[4] = st[off1 + 0];
            dc[5] = st[off1 + 1];
            dc[6] = st[off1 + 2];
            dc[7] = st[off1 + 3];
        }
    }
}

LW_NOINL void wr_rm_slice(
    uint32_t buf_arg, uint32_t full_pix_bytes, uint32_t c0_t, uint32_t c_blk,
    uint32_t p0, uint32_t total_pix, uint32_t src_rm) {
    const uint32_t slice_bytes = c_blk * 64;
    const uint32_t byte_off = c0_t * 64;
    const auto acc = dram(buf_arg, full_pix_bytes);
    uint32_t src = src_rm;
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t p = p0 + i;
        if (p < total_pix) {
            noc_async_write(src, acc.get_noc_addr(p, byte_off), slice_bytes);
        }
        src += slice_bytes;
    }
    noc_async_write_barrier();
}

LW_NOINL void wr_frame_rm_slice(
    uint32_t buf_arg, uint32_t full_pix_bytes, uint32_t c0_t, uint32_t c_blk,
    uint32_t f, uint32_t frame_pix, uint32_t lp0, uint32_t src_rm) {
    const uint32_t slice_bytes = c_blk * 64;
    const uint32_t byte_off = c0_t * 64;
    const auto acc = dram(buf_arg, full_pix_bytes);
    uint32_t src = src_rm;
    const uint32_t fbase = f * frame_pix;
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t lp = lp0 + i;
        if (lp < frame_pix) {
            noc_async_write(src, acc.get_noc_addr(fbase + lp, byte_off), slice_bytes);
        }
        src += slice_bytes;
    }
    noc_async_write_barrier();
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

    // Hardware-zeroed boot barrier: ensures all 110 cores zeroed CB_SYNC before op 0!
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

    const VaeOp* ops = reinterpret_cast<const VaeOp*>(cbase(CB_SYNC) + OPTAB_OFF);
    const uint32_t br_scr = cbase(CB_SCR) + BRISC_SCR_OFF;

    for (uint32_t oi = 0; oi < NOPS; ++oi) {
        const VaeOp op = ops[oi];
        if (op.kind == OP_CONV) {
            const uint32_t mode = op.flags & CF_MODE_MASK;
            const bool out_tile = (op.flags & CF_OUT_TILE) != 0;
            const bool in_tile = (op.flags & CF_IN_TILE) != 0;
            const bool per_frame_tile = in_tile || out_tile;
            const uint32_t n_cg = op.c_out_t / op.c_blk;
            const uint32_t frame_out_pix = op.h_out * op.w_out;
            const uint32_t total_out_pix = (mode == CF_TIME_S2) ? ((op.t_out - 1) * frame_out_pix) : (op.t_out * frame_out_pix);
            const uint32_t n_mt_per_frame = ceil_div(frame_out_pix, 32);
            const uint32_t n_mt = per_frame_tile ? (op.t_out * n_mt_per_frame) : ceil_div(total_out_pix, 32);
            const uint32_t cg = lin % n_cg;
            const uint32_t rank = lin / n_cg;
            const uint32_t stride = (NCORES + n_cg - 1 - cg) / n_cg;
            const uint32_t c0_t = cg * op.c_blk;
            const uint32_t dst_arg = C_BUF0 + op.dst_buf;
            const uint32_t full_pix_bytes = op.c_out_t * 64;
            cb_point(CB_OUT, cbase(CB_OUT), (20 / op.c_blk) * op.c_blk, T16);

            for (uint32_t mt = rank; mt < n_mt; mt += stride) {
                cb_wait_front(CB_OUT, op.c_blk);
                const uint32_t rd = get_read_ptr(CB_OUT);
                if (out_tile) {
                    for (uint32_t j = 0; j < op.c_blk; ++j) {
                        wrp(dst_arg, T16, mt * op.c_out_t + c0_t + j, rd + j * T16);
                    }
                    noc_async_write_barrier();
                } else if (per_frame_tile) {
                    const uint32_t f = mt / n_mt_per_frame;
                    const uint32_t lmt = mt - f * n_mt_per_frame;
                    unpack_tiles_to_rm(rd, br_scr, op.c_blk, (op.c_blk * 64) >> 3);
                    wr_frame_rm_slice(dst_arg, full_pix_bytes, c0_t, op.c_blk, f, frame_out_pix, lmt * 32, br_scr);
                } else {
                    const uint32_t p_dst = (mode == CF_TIME_S2) ? (frame_out_pix + mt * 32) : (mt * 32);
                    unpack_tiles_to_rm(rd, br_scr, op.c_blk, (op.c_blk * 64) >> 3);
                    wr_rm_slice(dst_arg, full_pix_bytes, c0_t, op.c_blk, p_dst, op.t_out * frame_out_pix, br_scr);
                }
                cb_pop_front(CB_OUT, op.c_blk);
            }
        } else if (op.kind == OP_RMS) {
            const uint32_t total_pix = op.t_in * op.h_in * op.w_in;
            const uint32_t n_mt = ceil_div(total_pix, 32);
            const uint32_t dst_arg = C_BUF0 + op.dst_buf;
            const uint32_t pix_bytes = op.c_in_t * 64;
            cb_point(CB_OUT, cbase(CB_OUT), op.c_in_t, T16);
            for (uint32_t mt = lin; mt < n_mt; mt += NCORES) {
                cb_wait_front(CB_OUT, op.c_in_t);
                const uint32_t rd = get_read_ptr(CB_OUT);
                for (uint32_t c0 = 0; c0 < op.c_in_t; c0 += 5) {
                    const uint32_t nb = (c0 + 5 <= op.c_in_t) ? 5 : (op.c_in_t - c0);
                    unpack_tiles_to_rm(rd + c0 * T16, br_scr, nb, (nb * 64) >> 3);
                    wr_rm_slice(dst_arg, pix_bytes, c0, nb, mt * 32, total_pix, br_scr);
                }
                cb_pop_front(CB_OUT, op.c_in_t);
            }
        } else if (op.kind == OP_MID_ATTN) {
            if (lin < 52) {
                cb_point(CB_OUT, cbase(CB_OUT), 20, T16);
                const uint32_t dst_arg = C_BUF0 + op.dst_buf;
                for (uint32_t d0 = 0; d0 < 20; d0 += 5) {
                    cb_wait_front(CB_OUT, 5);
                    const uint32_t rd = get_read_ptr(CB_OUT);
                    for (uint32_t j = 0; j < 5; ++j) {
                        wrp(dst_arg, T16, lin * 20 + d0 + j, rd + j * T16);
                    }
                    noc_async_write_barrier();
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
            const uint32_t dst_arg = C_BUF0 + op.dst_buf;
            cb_point(CB_OUT, cbase(CB_OUT), 20, T16);
            for (uint32_t mt = rank; mt < n_mt; mt += stride) {
                cb_wait_front(CB_OUT, 4);
                const uint32_t rd = get_read_ptr(CB_OUT);
                for (uint32_t j = 0; j < 4; ++j) {
                    wrp(dst_arg, T16, mt * 96 + c0_t + j, rd + j * T16);
                }
                noc_async_write_barrier();
                cb_pop_front(CB_OUT, 4);
            }
        }

        wait_ge(S_NCDONE, oi + 2);
        barrier(oi + 2, is_hub, hubx, huby, gx0, gy0, gx1, gy1);
        *s_ptr(S_BRDONE) = oi + 1;
        asm volatile("fence" ::: "memory");
    }
}
