// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (FASTWAM_VAE_ENC) NCRISC (NoC 0):
//   - Row-Aligned TILE_LAYOUT everywhere (ZERO scalar pack_rm_to_tiles!)
//   - 8-bank parallel bfp8 weight read + horizontal/2D multicast (1.0x DRAM read, 8 banks balanced!)
//   - 4-row rolling L1 input ring buffer with trid pipelining (zero wraparound, zero halo re-read!)
//   - Pure-FPU OP_AVGDOWN, pipelined OP_RMS, double-buffered K + overlapped V in OP_MID_ATTN, fast OP_PATCH!
#include "api/dataflow/dataflow_api.h"
#include "fv_defs.hpp"

using namespace fw;
using namespace fv;

namespace {

constexpr uint32_t NOPS = get_compile_time_arg_val(CT_NOPS);
constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
FW_NOINL void rdp(uint32_t arg, uint32_t page_sz, uint32_t page, uint32_t l1) {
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

FW_OS void push_opd(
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

// Helper: copy row `sr` (0..31) of bf16 tile `src_tile` -> row `dr` (0..31) of bf16 tile `dst_tile`
FORCE_INLINE void copy_tile_row(uint32_t src_tile, uint32_t sr, uint32_t dst_tile, uint32_t dr) {
    const uint32_t sf_lo = (sr >= 16) ? 2 : 0;
    const uint32_t df_lo = (dr >= 16) ? 2 : 0;
    const uint32_t s_off0 = (sf_lo * 16 + (sr & 15)) * 8;
    const uint32_t s_off1 = ((sf_lo + 1) * 16 + (sr & 15)) * 8;
    const uint32_t d_off0 = (df_lo * 16 + (dr & 15)) * 8;
    const uint32_t d_off1 = ((df_lo + 1) * 16 + (dr & 15)) * 8;
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_tile);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_tile);
    for (uint32_t i = 0; i < 8; ++i) d[d_off0 + i] = s[s_off0 + i];
    for (uint32_t i = 0; i < 8; ++i) d[d_off1 + i] = s[s_off1 + i];
}

FORCE_INLINE void zero_tile_row(uint32_t dst_tile, uint32_t dr) {
    const uint32_t df_lo = (dr >= 16) ? 2 : 0;
    const uint32_t d_off0 = (df_lo * 16 + (dr & 15)) * 8;
    const uint32_t d_off1 = ((df_lo + 1) * 16 + (dr & 15)) * 8;
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_tile);
    for (uint32_t i = 0; i < 8; ++i) d[d_off0 + i] = 0;
    for (uint32_t i = 0; i < 8; ++i) d[d_off1 + i] = 0;
}

FW_HOT void run_conv(const VaeOp& op, const Core& c, uint32_t A, uint32_t& wm_gen) {
    const uint32_t mode = op.flags & CF_MODE_MASK;
    const bool add_res = (op.flags & CF_ADD_RES) != 0;
    const uint32_t n_cg = op.c_out_t / op.c_blk;
    const uint32_t rows_per_cg = GRID_Y / n_cg;  // 1 (n_cg=10), 2 (n_cg=5), or 3 (n_cg=3)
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

    // Assign consecutive spatial rows to maximize L1 rolling-ring row reuse!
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

    // 1) 8-bank parallel bfp8 weight load + deadlock-free non-linked multicast across the cg rectangle!
    //    Cores (0..7, y0) each read chunk `x` from bank `x` and multicast to the rest of the cg rect!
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
        const uint32_t l1_dst = w_base + my_off;
        noc_async_read(
            get_noc_addr_from_bank_id<true>(c.x, cra(C_WARENA) + op.w_off + cg * chunk_bytes),
            l1_dst, chunk_bytes);
    }

    // Simultaneously read bias tiles (only c_blk <= 6 tiles) if nwork > 0!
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
    if (nwork > 0) {
        cb_push_back(CB_BIAS, op.c_blk);
    }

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

    // Wait for all other chunks (0..7) to land in our local CV_W
    for (uint32_t b = 0; b < N_BANKS; ++b) {
        if (!(is_w_sender && b == c.x)) {
            wait_ge(S_WM0 + b, wm_gen);
        }
    }
    if (nwork == 0) return;

    cb_push_back(CB_W, w_tiles_pad);

    // 2) Stream input rows into 4-row rolling L1 ring (CB_IN0 fixed at A + CV_IN0, synced via CB_ROWRDY)
    //    with depth-2 trid pipelining! Also stream residual rows into double-buffered CB_RES if add_res!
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

    // Helper: issue reading input row `r_first + r_idx` into slot `(r_idx & 3)` with trid `1 + (r_idx & 1)`
    auto issue_in_row = [&](uint32_t r_idx) {
        const uint32_t iy = r_first + r_idx;
        const uint32_t dst = A + CV_IN0 + (r_idx & 3) * row_tiles * T16;
        const uint32_t base_pg = iy * row_tiles;
        noc_async_read_set_trid(1 + (r_idx & 1));
        for (uint32_t t = 0; t < row_tiles; ++t) {
            noc_async_read_page(base_pg + t, acc_in, dst + t * T16);
        }
    };

    // Issue residual row `res_w` (for output row `oy0 + res_w`) with trid 3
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

    // Depth-2 trid pipelined input row streaming + overlapped residual reads!
    uint32_t in_issued = 0, in_pushed = 0;
    while (in_pushed < n_in_rows || (add_res && res_pushed < nwork)) {
        // Issue up to 2 in-flight input rows whenever CB_ROWRDY has space
        while (in_issued < n_in_rows && (in_issued - in_pushed) < 2 && cb_free(CB_ROWRDY) >= (in_issued - in_pushed) + 1) {
            issue_in_row(in_issued);
            ++in_issued;
        }
        // Complete oldest in-flight input row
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

FW_HOT void run_rms(const VaeOp& op, uint32_t lin, uint32_t A) {
    const uint32_t n_mt = op.h_in * op.w_in_t;
    uint32_t nwork = 0;
    for (uint32_t mt = lin; mt < n_mt; mt += NCORES) ++nwork;

    push_opd(OP_RMS, op.flags, op.c_in_t, 0, op.w_in_t, op.w_out_t, op.h_in, 0, nwork, op.aux0, op.aux1, A);
    if (nwork == 0) return;

    cb_point(CB_GAM, A + RM_GAM, op.c_in_t, T16);
    cb_point(CB_IN0, A + RM_IN0, 2 * op.c_in_t, T16);

    // Load gamma tiles ONCE
    cb_reserve_back(CB_GAM, op.c_in_t);
    const uint32_t g_l1 = get_write_ptr(CB_GAM);
    for (uint32_t k = 0; k < op.c_in_t; ++k) {
        rdp(C_VEC, T16, op.vec_off + k, g_l1 + k * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_GAM, op.c_in_t);

    // Depth-2 trid pipelined TILE_LAYOUT reads (ZERO pack_rm_to_tiles!)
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

FW_HOT void run_avgdown(const VaeOp& op, uint32_t lin, uint32_t A) {
    // Pure-FPU AvgDown3D! Parallelize across (oy, tx, ct) = h_out * w_out_t * c_in_t items!
    const uint32_t ft = op.flags;  // 1 or 2
    const uint32_t fs = op.aux0;   // 1 or 2
    const uint32_t total_items = op.h_out * op.w_out_t * op.c_in_t;
    uint32_t nwork = 0;
    for (uint32_t it = lin; it < total_items; it += NCORES) ++nwork;

    push_opd(OP_AVGDOWN, ft, op.c_in_t, 0, op.w_in_t, op.w_out_t, op.h_in, lin, nwork, fs, op.h_out, A);
    if (nwork == 0) return;

    const uint32_t in_per = (fs == 2) ? 4 : 1;
    const uint32_t res_per = ft;  // 1 or 2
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

FW_HOT void run_mid_attn(const VaeOp& op, uint32_t lin, uint32_t A) {
    // 14 Q-rows (each 28 valid + 4 masked padding pixels), 1 head of dim 640 (20 tiles) -> cores 0..13!
    const uint32_t nwork = (lin < 14) ? 1 : 0;
    push_opd(OP_MID_ATTN, 0, 20, 14, 1, 1, 14, lin, nwork, 0, 0, A);
    if (nwork == 0) return;

    cb_point(CB_Q, A + MA_Q, 20, T16);
    cb_point(CB_K, A + MA_K, 40, T16);   // double-buffered 20+20!
    cb_point(CB_V, A + MA_V, 280, T16);

    const auto acc_qkv = dram(C_BUF0 + op.src_buf, T16);
    // 1) Read Q row `lin` (20t) + first K row (20t) concurrently!
    cb_reserve_back(CB_Q, 20);
    const uint32_t q_l1 = get_write_ptr(CB_Q);
    noc_async_read_set_trid(1);
    for (uint32_t d = 0; d < 20; ++d) {
        noc_async_read_page(lin * 60 + d, acc_qkv, q_l1 + d * T16);
    }
    // Issue K[0] on trid 2
    noc_async_read_set_trid(2);
    for (uint32_t d = 0; d < 20; ++d) {
        noc_async_read_page(0 * 60 + 20 + d, acc_qkv, A + MA_K + d * T16);
    }
    while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1)) {}
    invalidate_l1_cache();
    cb_push_back(CB_Q, 20);

    // 2) Pipelined K[0..13] streaming (depth-2 trid 2 & 3)
    uint32_t k_issued = 1, k_pushed = 0;
    while (k_pushed < 14) {
        if (k_issued < 14 && (k_issued - k_pushed) < 2 && cb_free(CB_K) >= ((k_issued - k_pushed) + 1) * 20) {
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

    // 3) Read ALL 14 V rows (280 tiles) while TRISC runs softmax!
    cb_reserve_back(CB_V, 280);
    const uint32_t v_l1 = get_write_ptr(CB_V);
    for (uint32_t kt = 0; kt < 14; ++kt) {
        for (uint32_t d = 0; d < 20; ++d) {
            noc_async_read_page(kt * 60 + 40 + d, acc_qkv, v_l1 + (kt * 20 + d) * T16);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_V, 280);
}

FW_HOT void run_patch(const VaeOp& op, uint32_t lin, uint32_t A) {
    // 4 M-tiles x 24 cgs = 96 work items across 110 cores (lin < 96 -> mt = lin / 24, cg = lin % 24)!
    const uint32_t nwork = (lin < 96) ? 1 : 0;
    const uint32_t chunk_t = op.aux1;  // 6 (6 * 8 = 48 tiles)
    push_opd(OP_PATCH, op.flags, 12, 4, 1, 1, 1, 0, nwork, 0, 8 * chunk_t, A);
    if (nwork == 0) return;

    const uint32_t mt = lin / 24;
    const uint32_t cg = lin % 24;
    const uint32_t c0_t = cg * 4;
    const uint32_t chunk_bytes = chunk_t * T8;

    // 1) Read 48 bfp8 weight tiles across all 8 banks + 4 bias tiles + needed rows of s3 [14, 1, 3]!
    cb_point(CB_W, A + PT_W, 48, T8);
    cb_point(CB_IN0, A + PT_IN0, 12, T16);
    cb_point(CB_BIAS, A + PT_BIAS, 4, T16);
    cb_reserve_back(CB_W, 48);
    cb_reserve_back(CB_BIAS, 4);
    const uint32_t wl1 = get_write_ptr(CB_W);
    for (uint32_t b = 0; b < N_BANKS; ++b) {
        noc_async_read(
            get_noc_addr_from_bank_id<true>(b, cra(C_WARENA) + op.w_off + cg * chunk_bytes),
            wl1 + b * chunk_bytes, chunk_bytes);
    }
    const uint32_t bl1 = get_write_ptr(CB_BIAS);
    for (uint32_t j = 0; j < 4; ++j) {
        rdp(C_VEC, T16, op.vec_off + c0_t + j, bl1 + j * T16);
    }

    // Needed input rows of s3 [14, 1, 3] for this mt:
    const uint32_t tok0 = mt * 32;
    const uint32_t tok1 = (tok0 + 31 < 98) ? (tok0 + 31) : 97;
    const uint32_t y_min = 2 * (tok0 / 14);
    const uint32_t y_max = 2 * (tok1 / 14) + 1;
    const auto acc_s3 = dram(C_BUF0 + op.src_buf, T16);
    const uint32_t scr = A + PT_SCR;
    for (uint32_t iy = y_min; iy <= y_max; ++iy) {
        for (uint32_t ct = 0; ct < 3; ++ct) {
            noc_async_read_page(iy * 3 + ct, acc_s3, scr + ((iy - y_min) * 3 + ct) * T16);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_W, 48);
    cb_push_back(CB_BIAS, 4);

    // 2) Direct tile-row to tile-row 2x2 patch gather into CB_IN0[0..11] (only 24 KB, zero col scatter!)
    cb_reserve_back(CB_IN0, 12);
    const uint32_t in_l1 = get_write_ptr(CB_IN0);
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t tok = tok0 + i;
        if (tok < 98) {
            const uint32_t ph = tok / 14;
            const uint32_t pw = tok - ph * 14;
            const uint32_t ry0 = 2 * ph - y_min;
            const uint32_t ry1 = ry0 + 1;
            const uint32_t rx0 = 2 * pw;
            const uint32_t rx1 = rx0 + 1;
            for (uint32_t ct = 0; ct < 3; ++ct) {
                copy_tile_row(scr + (ry0 * 3 + ct) * T16, rx0, in_l1 + (0 + ct) * T16, i);
                copy_tile_row(scr + (ry0 * 3 + ct) * T16, rx1, in_l1 + (3 + ct) * T16, i);
                copy_tile_row(scr + (ry1 * 3 + ct) * T16, rx0, in_l1 + (6 + ct) * T16, i);
                copy_tile_row(scr + (ry1 * 3 + ct) * T16, rx1, in_l1 + (9 + ct) * T16, i);
            }
        } else {
            for (uint32_t t = 0; t < 12; ++t) zero_tile_row(in_l1 + t * T16, i);
        }
    }
    cb_push_back(CB_IN0, 12);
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

    // Wait for BRISC to zero CB_SYNC
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    // Load 20 resident constant tiles + VaeOp table in ONE batch
    cb_reserve_back(CB_CONST, VC_N);
    const uint32_t cst_l1 = get_write_ptr(CB_CONST);
    const auto acc_cst = dram(C_CONST, T16);
    for (uint32_t i = 0; i < VC_N; ++i) {
        noc_async_read_page(i, acc_cst, cst_l1 + i * T16);
    }
    const uint32_t optab_l1 = cbase(CB_SYNC) + OPTAB_OFF;
    const auto acc_op = dram(C_OPTAB, sizeof(VaeOp));
    for (uint32_t i = 0; i < NOPS; ++i) {
        noc_async_read_page(i, acc_op, optab_l1 + i * sizeof(VaeOp));
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, VC_N);

    // Signal BRISC that VaeOp table is ready in L1 (S_NCDONE = 1)
    *s_ptr(S_NCDONE) = 1;
    asm volatile("fence" ::: "memory");

    const uint32_t A = cbase(CB_ARENA);
    const VaeOp* ops = reinterpret_cast<const VaeOp*>(optab_l1);
    uint32_t wm_gen = 0;

    for (uint32_t oi = 0; oi < NOPS; ++oi) {
        const VaeOp op = ops[oi];
        switch (op.kind) {
            case OP_CONV:     run_conv(op, c, A, wm_gen); break;
            case OP_RMS:      run_rms(op, c.lin, A); break;
            case OP_AVGDOWN:  run_avgdown(op, c.lin, A); break;
            case OP_MID_ATTN: run_mid_attn(op, c.lin, A); break;
            case OP_PATCH:    run_patch(op, c.lin, A); break;
            default: break;
        }
        *s_ptr(S_NCDONE) = oi + 2;
        asm volatile("fence" ::: "memory");
        wait_ge(S_BRDONE, oi + 1);
    }
    push_opd(OP_DONE, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, A);
}
