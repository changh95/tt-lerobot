// SPDX-License-Identifier: Apache-2.0
//
// Stage 0 (C3E_VAE_ENC) NCRISC (NoC 0):
//   - Row-Aligned TILE_LAYOUT Wan2.2 2D VAE Encoder (192x320 -> 10x20x48) + Direct x_vid[0..49] Merge!
#include "api/dataflow/dataflow_api.h"
#include "cv_defs.hpp"

using namespace c3e;
using namespace cv;

namespace {

constexpr uint32_t NOPS = get_compile_time_arg_val(CT_NOPS);
constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
C3_NOINL void rdp(uint32_t arg, uint32_t page_sz, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, dram(arg, page_sz), l1);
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

struct Core {
    uint32_t x, y, lin, gx0, gx1;
    uint32_t nocy[GRID_Y];
};

C3_OS void push_opd(
    uint32_t kind, uint32_t flags, uint32_t cin_t, uint32_t cblk,
    uint32_t wint, uint32_t woutt, uint32_t hin, uint32_t oy0,
    uint32_t nwork, uint32_t aux0, uint32_t aux1, uint32_t A) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    d[OD_KIND]  = kind;
    d[OD_FLAGS] = flags;
    d[OD_CIN_T] = cin_t;
    d[OD_CBLK]  = cblk;
    d[OD_WINT]  = wint;
    d[OD_WOUTT] = woutt;
    d[OD_HIN]   = hin;
    d[OD_OY0]   = oy0;
    d[OD_NWORK] = nwork;
    d[OD_AUX0]  = aux0;
    d[OD_AUX1]  = aux1;
    d[OD_ABASE] = A;
    cb_push_back(CB_OPD, 1);
}

FORCE_INLINE uint32_t f32_tile_idx(uint32_t r, uint32_t c) {
    const uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return face * 256u + (r & 15u) * 16u + (c & 15u);
}

C3_HOT void run_conv(const VaeOp& op, const Core& c, uint32_t A, uint32_t& wm_gen) {
    const uint32_t mode = op.flags & CF_MODE_MASK;
    const bool add_res = (op.flags & CF_ADD_RES) != 0;
    const uint32_t n_cg = op.c_out_t / op.c_blk;
    const uint32_t rows_per_cg = GRID_Y / n_cg;
    const uint32_t active_rows = n_cg * rows_per_cg;

    if (c.y >= active_rows) {
        push_opd(OP_CONV, op.flags, op.c_in_t, op.c_blk, op.w_in_t, op.w_out_t, op.h_in, 0, 0, 0, 0, A);
        return;
    }

    const uint32_t cg = c.y / rows_per_cg;
    const uint32_t y0 = cg * rows_per_cg;
    const uint32_t y1 = y0 + rows_per_cg - 1;
    const uint32_t grp_size = rows_per_cg * NCOL;
    const uint32_t grp_rank = (c.y - y0) * NCOL + c.x;

    const uint32_t base_r = op.h_out / grp_size;
    const uint32_t rem_r = op.h_out - base_r * grp_size;
    const uint32_t nwork = base_r + (grp_rank < rem_r ? 1 : 0);
    const uint32_t oy0 = grp_rank * base_r + (grp_rank < rem_r ? grp_rank : rem_r);

    const uint32_t chunk_t = op.aux1;
    const uint32_t w_tiles_pad = 8 * chunk_t;
    const uint32_t chunk_bytes = chunk_t * T8;

    push_opd(
        OP_CONV, op.flags, op.c_in_t, op.c_blk,
        op.w_in_t, op.w_out_t, op.h_in, oy0, nwork, op.aux0, w_tiles_pad, A);

    ++wm_gen;
    const uint32_t w_base = A + CV_W;
    const uint32_t ny0 = c.nocy[y0];
    const uint32_t ny1 = c.nocy[y1];
    const uint32_t min_y = (ny0 < ny1) ? ny0 : ny1;
    const uint32_t max_y = (ny0 < ny1) ? ny1 : ny0;
    const uint32_t ndst = grp_size - 1;
    const bool is_w_sender = (c.y == y0 && c.x < N_BANKS);

    if (is_w_sender) {
        const uint32_t my_off = c.x * chunk_bytes;
        noc_async_read(
            get_noc_addr_from_bank_id<true>(c.x, cra(C_WARENA) + op.w_off + cg * chunk_bytes),
            w_base + my_off, chunk_bytes);
    }

    const uint32_t c0_t = cg * op.c_blk;
    if (nwork > 0) {
        cb_point(CB_W, w_base, w_tiles_pad, T8);
        cb_point(CB_BIAS, A + CV_BIAS, op.c_blk, T16);
        cb_reserve_back(CB_W, w_tiles_pad);
        cb_reserve_back(CB_BIAS, op.c_blk);
        const uint32_t b_l1 = get_write_ptr(CB_BIAS);
        for (uint32_t j = 0; j < op.c_blk; ++j) {
            rdp(C_VEC, T16, op.vec_off + c0_t + j, b_l1 + j * T16);
        }
    }

    noc_async_read_barrier();
    if (nwork > 0) cb_push_back(CB_BIAS, op.c_blk);

    if (is_w_sender) {
        const uint32_t l1_src = w_base + c.x * chunk_bytes;
        noc_async_write_multicast(
            l1_src, mcast_addr(c.gx0, min_y, c.gx1, max_y, l1_src), chunk_bytes, ndst, false);
        noc_async_write_barrier();
        *s_ptr(S_SRC_WM) = wm_gen;
        noc_semaphore_set_multicast(
            s_addr(S_SRC_WM), mcast_addr(c.gx0, min_y, c.gx1, max_y, s_addr(S_WM0 + c.x)), ndst);
        noc_async_writes_flushed();
    }

    for (uint32_t b = 0; b < N_BANKS; ++b) {
        if (!(is_w_sender && b == c.x)) wait_ge(S_WM0 + b, wm_gen);
    }
    if (nwork == 0) return;

    cb_push_back(CB_W, w_tiles_pad);

    const uint32_t row_tiles = op.w_in_t * op.c_in_t;
    const uint32_t res_row_tiles = op.w_out_t * op.c_blk;
    cb_point(CB_IN0, A + CV_IN0, 4 * row_tiles, T16);
    if (add_res) cb_point(CB_RES, A + CV_RES, 2 * res_row_tiles, T16);

    uint32_t r_first, r_last;
    if (mode == CF_3X3_S1) {
        r_first = (oy0 > 0) ? (oy0 - 1) : 0;
        r_last = (oy0 + nwork < op.h_in) ? (oy0 + nwork) : (op.h_in - 1);
    } else if (mode == CF_3X3_S2) {
        r_first = 2 * oy0;
        const uint32_t last_need = 2 * (oy0 + nwork - 1) + 2;
        r_last = (last_need < op.h_in) ? last_need : (op.h_in - 1);
    } else {
        r_first = oy0;
        r_last = oy0 + nwork - 1;
    }
    const uint32_t n_in_rows = r_last - r_first + 1;
    const auto acc_in = dram(C_BUF0 + op.src_buf, T16);
    const auto acc_res = dram(C_BUF0 + op.res_buf, T16);

    auto issue_in_row = [&](uint32_t r_idx) {
        const uint32_t iy = r_first + r_idx;
        const uint32_t dst = A + CV_IN0 + (r_idx & 3) * row_tiles * T16;
        const uint32_t base_pg = iy * row_tiles;
        noc_async_read_set_trid(1 + (r_idx & 1));
        for (uint32_t t = 0; t < row_tiles; ++t) {
            noc_async_read_page(base_pg + t, acc_in, dst + t * T16);
        }
    };

    uint32_t res_issued = 0, res_pushed = 0;
    auto try_issue_res = [&]() {
        if (!add_res || res_issued >= nwork || res_issued > res_pushed) return;
        if (cb_free(CB_RES) < res_row_tiles) return;
        cb_reserve_back(CB_RES, res_row_tiles);
        const uint32_t rdst = get_write_ptr(CB_RES);
        const uint32_t oy = oy0 + res_issued;
        noc_async_read_set_trid(3);
        for (uint32_t tx = 0; tx < op.w_out_t; ++tx) {
            const uint32_t pg0 = (oy * op.w_out_t + tx) * op.c_out_t + c0_t;
            for (uint32_t j = 0; j < op.c_blk; ++j) {
                noc_async_read_page(pg0 + j, acc_res, rdst + (tx * op.c_blk + j) * T16);
            }
        }
        ++res_issued;
    };
    auto try_complete_res = [&]() {
        if (res_pushed < res_issued && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 3)) {
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
            cb_push_back(CB_RES, res_row_tiles);
            ++res_pushed;
        }
    };

    uint32_t in_issued = 0, in_pushed = 0;
    while (in_pushed < n_in_rows || (add_res && res_pushed < nwork)) {
        while (in_issued < n_in_rows && (in_issued - in_pushed) < 2 && cb_free(CB_ROWRDY) >= (in_issued - in_pushed) + 1) {
            issue_in_row(in_issued);
            ++in_issued;
        }
        if (in_pushed < in_issued && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (in_pushed & 1))) {
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
            cb_reserve_back(CB_ROWRDY, 1);
            cb_push_back(CB_ROWRDY, 1);
            ++in_pushed;
        }
        try_complete_res();
        try_issue_res();
    }
    noc_async_read_set_trid(0);
}

C3_HOT void run_rms(const VaeOp& op, uint32_t lin, uint32_t A) {
    const uint32_t n_mt = op.h_in * op.w_in_t;
    uint32_t nwork = 0;
    for (uint32_t mt = lin; mt < n_mt; mt += NCORES) ++nwork;

    push_opd(OP_RMS, op.flags, op.c_in_t, 0, op.w_in_t, op.w_out_t, op.h_in, 0, nwork, op.aux0, op.aux1, A);
    if (nwork == 0) return;

    cb_point(CB_GAM, A + RM_GAM, op.c_in_t, T16);
    cb_point(CB_IN0, A + RM_IN0, 2 * op.c_in_t, T16);

    cb_reserve_back(CB_GAM, op.c_in_t);
    const uint32_t g_l1 = get_write_ptr(CB_GAM);
    for (uint32_t k = 0; k < op.c_in_t; ++k) {
        rdp(C_VEC, T16, op.vec_off + k, g_l1 + k * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_GAM, op.c_in_t);

    const auto acc_in = dram(C_BUF0 + op.src_buf, T16);
    auto issue_mt = [&](uint32_t wi) {
        const uint32_t mt = lin + wi * NCORES;
        const uint32_t dst = A + RM_IN0 + (wi & 1) * op.c_in_t * T16;
        noc_async_read_set_trid(1 + (wi & 1));
        for (uint32_t k = 0; k < op.c_in_t; ++k) {
            noc_async_read_page(mt * op.c_in_t + k, acc_in, dst + k * T16);
        }
    };

    uint32_t issued = 0, pushed = 0;
    while (pushed < nwork) {
        while (issued < nwork && (issued - pushed) < 2 && cb_free(CB_IN0) >= ((issued - pushed) + 1) * op.c_in_t) {
            issue_mt(issued);
            ++issued;
        }
        if (pushed < issued && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (pushed & 1))) {
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
            cb_reserve_back(CB_IN0, op.c_in_t);
            cb_push_back(CB_IN0, op.c_in_t);
            ++pushed;
        }
    }
    noc_async_read_set_trid(0);
}

C3_HOT void run_avgdown(const VaeOp& op, uint32_t lin, uint32_t A) {
    const uint32_t ft = op.flags;
    const uint32_t fs = op.aux0;
    const uint32_t total_items = op.h_out * op.w_out_t * op.c_in_t;
    uint32_t nwork = 0;
    for (uint32_t it = lin; it < total_items; it += NCORES) ++nwork;

    push_opd(OP_AVGDOWN, ft, op.c_in_t, 0, op.w_in_t, op.w_out_t, op.h_in, lin, nwork, fs, op.h_out, A);
    if (nwork == 0) return;

    const uint32_t in_per = (fs == 2) ? 4 : 1;
    const uint32_t res_per = ft;
    cb_point(CB_IN0, A + AD_IN0, 2 * in_per, T16);
    cb_point(CB_RES, A + AD_RES, 2 * res_per, T16);

    const auto acc_x = dram(C_BUF0 + op.res_buf, T16);
    const auto acc_m = dram(C_BUF0 + op.src_buf, T16);
    const uint32_t row_in_t = op.w_in_t * op.c_in_t;
    const uint32_t row_out_t = op.w_out_t * op.c_out_t;

    auto issue_item = [&](uint32_t wi) {
        const uint32_t it = lin + wi * NCORES;
        const uint32_t sp = it / op.c_in_t;
        const uint32_t ct = it - sp * op.c_in_t;
        const uint32_t oy = sp / op.w_out_t;
        const uint32_t tx = sp - oy * op.w_out_t;

        const uint32_t in_dst = A + AD_IN0 + (wi & 1) * in_per * T16;
        const uint32_t m_dst = A + AD_RES + (wi & 1) * res_per * T16;
        noc_async_read_set_trid(1 + (wi & 1));
        if (fs == 1) {
            noc_async_read_page(oy * row_in_t + tx * op.c_in_t + ct, acc_x, in_dst);
            noc_async_read_page(oy * row_out_t + tx * op.c_out_t + ct, acc_m, m_dst);
        } else {
            const uint32_t y0 = 2 * oy;
            const uint32_t u0 = 2 * tx;
            noc_async_read_page(y0 * row_in_t + u0 * op.c_in_t + ct, acc_x, in_dst + 0 * T16);
            noc_async_read_page((y0 + 1) * row_in_t + u0 * op.c_in_t + ct, acc_x, in_dst + 1 * T16);
            if (u0 + 1 < op.w_in_t) {
                noc_async_read_page(y0 * row_in_t + (u0 + 1) * op.c_in_t + ct, acc_x, in_dst + 2 * T16);
                noc_async_read_page((y0 + 1) * row_in_t + (u0 + 1) * op.c_in_t + ct, acc_x, in_dst + 3 * T16);
            }
            if (ft == 1) {
                noc_async_read_page(oy * row_out_t + tx * op.c_out_t + ct, acc_m, m_dst);
            } else {
                noc_async_read_page(oy * row_out_t + tx * op.c_out_t + 2 * ct + 0, acc_m, m_dst + 0 * T16);
                noc_async_read_page(oy * row_out_t + tx * op.c_out_t + 2 * ct + 1, acc_m, m_dst + 1 * T16);
            }
        }
    };

    uint32_t issued = 0, pushed = 0;
    while (pushed < nwork) {
        while (issued < nwork && (issued - pushed) < 2 &&
               cb_free(CB_IN0) >= ((issued - pushed) + 1) * in_per &&
               cb_free(CB_RES) >= ((issued - pushed) + 1) * res_per) {
            issue_item(issued);
            ++issued;
        }
        if (pushed < issued && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (pushed & 1))) {
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
            cb_reserve_back(CB_IN0, in_per);
            cb_reserve_back(CB_RES, res_per);
            cb_push_back(CB_IN0, in_per);
            cb_push_back(CB_RES, res_per);
            ++pushed;
        }
    }
    noc_async_read_set_trid(0);
}

C3_HOT void run_mid_attn(const VaeOp& op, uint32_t lin, uint32_t A) {
    // 12 Q-rows (each 20 valid + 12 masked padding pixels), 1 head of dim 640 (20 tiles) -> cores 0..11!
    const uint32_t nwork = (lin < MA_H) ? 1 : 0;
    push_opd(OP_MID_ATTN, 0, 20, MA_H, 1, 1, MA_H, lin, nwork, 0, 0, A);
    if (nwork == 0) return;

    cb_point(CB_Q, A + MA_Q, 20, T16);
    cb_point(CB_K, A + MA_K, 40, T16);
    cb_point(CB_V, A + MA_V, MA_H * 20, T16);

    const auto acc_qkv = dram(C_BUF0 + op.src_buf, T16);
    cb_reserve_back(CB_Q, 20);
    const uint32_t q_l1 = get_write_ptr(CB_Q);
    noc_async_read_set_trid(1);
    for (uint32_t d = 0; d < 20; ++d) {
        noc_async_read_page(lin * 60 + d, acc_qkv, q_l1 + d * T16);
    }
    noc_async_read_set_trid(2);
    for (uint32_t d = 0; d < 20; ++d) {
        noc_async_read_page(0 * 60 + 20 + d, acc_qkv, A + MA_K + d * T16);
    }
    while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1)) {}
    invalidate_l1_cache();
    cb_push_back(CB_Q, 20);

    uint32_t k_issued = 1, k_pushed = 0;
    while (k_pushed < MA_H) {
        if (k_issued < MA_H && (k_issued - k_pushed) < 2 && cb_free(CB_K) >= ((k_issued - k_pushed) + 1) * 20) {
            const uint32_t dst = A + MA_K + (k_issued & 1) * 20 * T16;
            noc_async_read_set_trid(2 + (k_issued & 1));
            for (uint32_t d = 0; d < 20; ++d) {
                noc_async_read_page(k_issued * 60 + 20 + d, acc_qkv, dst + d * T16);
            }
            ++k_issued;
        }
        if (k_pushed < k_issued && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 2 + (k_pushed & 1))) {
            invalidate_l1_cache();
            cb_reserve_back(CB_K, 20);
            cb_push_back(CB_K, 20);
            ++k_pushed;
        }
    }
    noc_async_read_set_trid(0);

    cb_reserve_back(CB_V, MA_H * 20);
    const uint32_t v_l1 = get_write_ptr(CB_V);
    for (uint32_t kt = 0; kt < MA_H; ++kt) {
        for (uint32_t d = 0; d < 20; ++d) {
            noc_async_read_page(kt * 60 + 40 + d, acc_qkv, v_l1 + (kt * 20 + d) * T16);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_V, MA_H * 20);
}

C3_OS void run_quant(const VaeOp& op, uint32_t lin, uint32_t A) {
    // 10 rows (y = 0..9), each row computes s3[y] [3t bf16] @ quant_w [3x2 bf16] + quant_b [2 bf16] -> 2 fp32 tiles!
    const uint32_t nwork = (lin < 10) ? 1 : 0;
    push_opd(OP_QUANT, 0, 3, 2, 1, 1, 10, lin, nwork, op.aux0, 0, A);
    if (nwork == 0) return;

    cb_point(CB_IN0, A + QN_IN0, 3, T16);
    cb_point(CB_RES, A + QN_W, 6, T16);     // bf16 quant_w tiles!
    cb_point(CB_BIAS, A + QN_BIAS, 2, T16);
    cb_reserve_back(CB_IN0, 3);
    cb_reserve_back(CB_RES, 6);
    cb_reserve_back(CB_BIAS, 2);

    const auto acc_s3 = dram(C_BUF0 + op.src_buf, T16);
    const uint32_t a_in = get_write_ptr(CB_IN0);
    const uint32_t a_w  = get_write_ptr(CB_RES);
    const uint32_t a_b  = get_write_ptr(CB_BIAS);
    for (uint32_t k = 0; k < 3; ++k) noc_async_read_page(lin * 3 + k, acc_s3, a_in + k * T16);
    for (uint32_t k = 0; k < 6; ++k) rdp(C_VEC, T16, op.w_off + k, a_w + k * T16);
    for (uint32_t j = 0; j < 2; ++j) rdp(C_VEC, T16, op.vec_off + j, a_b + j * T16);
    noc_async_read_barrier();
    cb_push_back(CB_IN0, 3);
    cb_push_back(CB_RES, 6);
    cb_push_back(CB_BIAS, 2);
}

C3_OS void run_patch_xvid(const VaeOp& op, uint32_t lin, uint32_t A) {
    // Pure data-movement op: core 0 builds x_vid tile row 0 (tokens 0..31); core 1 merges tokens 32..49 into tile row 1!
    if (lin >= 2) return;
    const auto acc_lat = dram(C_BUF0 + op.src_buf, T32);
    const auto acc_xv  = dram(C_BUF0 + op.dst_buf, T32);
    const uint32_t lat_base = A + PX_LAT;
    const uint32_t xv_base  = A + PX_XVID;

    // Read all 10x2 = 20 fp32 tiles of cond_lat [10*32, 64]
    for (uint32_t pg = 0; pg < 20; ++pg) {
        noc_async_read_page(pg, acc_lat, lat_base + pg * T32);
    }
    if (lin == 1) {
        // Read existing x_vid tile row 1 (pages 6..11) to preserve noisy frame-1 rows 18..31!
        for (uint32_t col = 0; col < 6; ++col) {
            noc_async_read_page(6 + col, acc_xv, xv_base + col * T32);
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t tok0 = lin * 32;
    const uint32_t n_tok = (lin == 0) ? 32u : 18u;  // 32 + 18 = 50 clean frame-0 patches
    for (uint32_t r = 0; r < n_tok; ++r) {
        const uint32_t tok = tok0 + r;
        const uint32_t gh = tok / 10u;
        const uint32_t gw = tok - gh * 10u;
        for (uint32_t dy = 0; dy < 2; ++dy) {
            const uint32_t iy = 2 * gh + dy;
            for (uint32_t dx = 0; dx < 2; ++dx) {
                const uint32_t ix = 2 * gw + dx;
                const uint32_t p_base = (dy * 2 + dx) * 48u;
                for (uint32_t ch = 0; ch < 48; ++ch) {
                    const uint32_t src_pg = iy * 2 + (ch >> 5);
                    const uint32_t src_i = f32_tile_idx(ix, ch & 31u);
                    const volatile tt_l1_ptr uint32_t* sp =
                        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(lat_base + src_pg * T32);
                    const uint32_t p = p_base + ch;
                    const uint32_t dst_col = p >> 5;
                    const uint32_t dst_i = f32_tile_idx(r, p & 31u);
                    volatile tt_l1_ptr uint32_t* dp =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xv_base + dst_col * T32);
                    dp[dst_i] = sp[src_i];
                }
            }
        }
    }
    asm volatile("fence" ::: "memory");
    for (uint32_t col = 0; col < 6; ++col) {
        noc_async_write_page(lin * 6 + col, acc_xv, xv_base + col * T32);
    }
    noc_async_write_barrier();
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    Core c;
    c.x = rta(R_X);
    c.y = rta(R_Y);
    c.lin = rta(R_LIN);
    c.gx0 = rta(R_GX0);
    c.gx1 = rta(R_GX1);
    for (uint32_t i = 0; i < GRID_Y; ++i) c.nocy[i] = rta(R_NOCY0 + i);

    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    cb_reserve_back(CB_CONST, VC_N);
    const uint32_t cst_l1 = get_write_ptr(CB_CONST);
    const auto acc_cst = dram(C_CONST, T16);
    for (uint32_t i = 0; i < VC_N; ++i) noc_async_read_page(i, acc_cst, cst_l1 + i * T16);

    const uint32_t optab_l1 = cbase(CB_SYNC) + OPTAB_OFF;
    const auto acc_op = dram(C_OPTAB, sizeof(VaeOp));
    for (uint32_t i = 0; i < NOPS; ++i) noc_async_read_page(i, acc_op, optab_l1 + i * sizeof(VaeOp));
    noc_async_read_barrier();
    cb_push_back(CB_CONST, VC_N);

    *s_ptr(S_NCDONE) = 1;
    asm volatile("fence" ::: "memory");

    const uint32_t A = cbase(CB_ARENA);
    const VaeOp* ops = reinterpret_cast<const VaeOp*>(optab_l1);
    uint32_t wm_gen = 0;

    for (uint32_t oi = 0; oi < NOPS; ++oi) {
        const VaeOp op = ops[oi];
        switch (op.kind) {
            case OP_CONV:       run_conv(op, c, A, wm_gen); break;
            case OP_RMS:        run_rms(op, c.lin, A); break;
            case OP_AVGDOWN:    run_avgdown(op, c.lin, A); break;
            case OP_MID_ATTN:   run_mid_attn(op, c.lin, A); break;
            case OP_QUANT:      run_quant(op, c.lin, A); break;
            case OP_PATCH_XVID: run_patch_xvid(op, c.lin, A); break;
            default: break;
        }
        *s_ptr(S_NCDONE) = oi + 2;
        asm volatile("fence" ::: "memory");
        wait_ge(S_BRDONE, oi + 1);
    }
    push_opd(OP_DONE, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, A);
}
