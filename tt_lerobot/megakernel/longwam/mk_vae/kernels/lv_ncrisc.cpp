// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (LW_VAE_ENC) NCRISC (NoC 0):
//   - 100% Row-Aligned TILE_LAYOUT (ZERO scalar pack_rm_to_tiles!)
//   - 2D Multicast OP_CONV: vertical 8-bank bfp8 weight mcast along columns + horizontal input mcast
//     across cgs (5x-10x fewer input DRAM reads!) + global-monotonic 3D rolling L1 ring (S=2,3,4)!
//   - Pure-FPU 3D OP_AVGDOWN (ft=1|2, fs=1|2), pipelined OP_RMS, 56-core 4-frame OP_MID_ATTN, fast OP_PATCH4!
#include "api/dataflow/dataflow_api.h"
#include "lv_defs.hpp"

using namespace lw;
using namespace lv;

namespace {

constexpr uint32_t NOPS = get_compile_time_arg_val(CT_NOPS);
constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
LW_NOINL void rdp(uint32_t arg, uint32_t page_sz, uint32_t page, uint32_t l1) {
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
    uint32_t x, y, lin;
    uint32_t nocx[12];
    uint32_t nocy[GRID_Y];
};

LW_OS void push_opd(
    uint32_t kind, uint32_t flags, uint32_t cin_t, uint32_t cblk,
    uint32_t wint, uint32_t woutt, uint32_t hin, uint32_t hout,
    uint32_t row0, uint32_t nwork, uint32_t aux0, uint32_t aux1, uint32_t aux2, uint32_t A) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    d[OD_KIND]  = kind;
    d[OD_FLAGS] = flags;
    d[OD_CIN_T] = cin_t;
    d[OD_CBLK]  = cblk;
    d[OD_WINT]  = wint;
    d[OD_WOUTT] = woutt;
    d[OD_HIN]   = hin;
    d[OD_HOUT]  = hout;
    d[OD_ROW0]  = row0;
    d[OD_NWORK] = nwork;
    d[OD_AUX0]  = aux0;
    d[OD_AUX1]  = aux1;
    d[OD_AUX2]  = aux2;
    d[OD_ABASE] = A;
    cb_push_back(CB_OPD, 1);
}

// Direct tile-row copy for OP_PATCH4 (only 392 tokens total)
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

LW_HOT void run_conv(const VaeOp& op, const Core& c, uint32_t A) {
    const uint32_t mode = op.flags & CF_MODE_MASK;
    const bool add_res = (op.flags & CF_ADD_RES) != 0;
    const uint32_t n_cg = op.c_out_t / op.c_blk;

    // For CF_TIME_S2, stripe-copy frame 0 (out[0] = in[0]) across ALL 110 cores directly in TILE_LAYOUT!
    // Use high end of CB_ARENA (completely disjoint from CF_TIME_S2 buffers <= 385 KB!) so early weight mcasts never collide!
    if (mode == CF_TIME_S2) {
        const uint32_t frame_tiles = op.h_out * op.w_out_t * op.c_out_t;
        const auto acc_s = dram(C_BUF0 + op.src_buf, T16);
        const auto acc_d = dram(C_BUF0 + op.dst_buf, T16);
        const uint32_t tmp_l1 = A + ARENA_BYTES - 8 * T16;
        uint32_t t = c.lin;
        while (t < frame_tiles) {
            uint32_t n = 0;
            uint32_t pgs[8];
            while (n < 8 && t < frame_tiles) {
                pgs[n] = t;
                noc_async_read_page(t, acc_s, tmp_l1 + n * T16);
                t += NCORES;
                ++n;
            }
            noc_async_read_barrier();
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_write_page(pgs[i], acc_d, tmp_l1 + i * T16);
            }
            noc_async_write_barrier();
        }
    }

    const ConvGrid g = make_conv_grid(n_cg, c.x, c.y);
    if (!g.active) {
        push_opd(OP_CONV, op.flags, op.c_in_t, op.c_blk, op.w_in_t, op.w_out_t, op.h_in, op.h_out, 0, 0, 0, 0, 0, A);
        return;
    }

    const uint32_t total_rows = (mode == CF_TIME_S2) ? ((op.t_out - 1) * op.h_out) : (op.t_out * op.h_out);
    const uint32_t base_r = total_rows / g.grp_cnt;
    const uint32_t rem_r = total_rows - base_r * g.grp_cnt;
    const uint32_t nwork = base_r + (g.grp_id < rem_r ? 1u : 0u);
    const uint32_t row_start = g.grp_id * base_r + (g.grp_id < rem_r ? g.grp_id : rem_r);

    const uint32_t chunk_t = op.aux1;
    const uint32_t ring_s = op.aux2;
    const uint32_t w_tiles_l1 = op.aux3;
    const ConvLayout L = make_conv_layout(
        mode, add_res, op.w_in_t, op.c_in_t, op.w_out_t, op.c_blk, w_tiles_l1, ring_s);

    push_opd(
        OP_CONV, op.flags, op.c_in_t, op.c_blk,
        op.w_in_t, op.w_out_t, op.h_in, op.h_out,
        row_start, nwork, op.aux0, w_tiles_l1, ring_s, A);

    // ------------------------------------------------------------------
    // 1) Vertical 8-bank bfp8 weight load + multicast along column x (y = g.y0 .. g.y0+g.v_len-1)!
    // ------------------------------------------------------------------
    const uint32_t wm_gen = 1u;
    uint32_t seg_gen = 0u;
    uint32_t seg_arr_tot = 0u;
    const uint32_t w_base = A + L.w_off;
    const uint32_t colx = c.nocx[c.x];
    const uint32_t nya = c.nocy[g.y0];
    const uint32_t nyb = c.nocy[g.y0 + g.v_len - 1];
    const uint32_t vy0 = (nya < nyb) ? nya : nyb;
    const uint32_t vy1 = (nya < nyb) ? nyb : nya;
    const uint32_t v_ndst = g.v_len - 1;
    const uint32_t chunk_bytes = chunk_t * T8;
    const uint32_t n_ws = (n_cg == 20) ? 4u : 8u;
    const bool is_w_sender = (g.ly < n_ws);

    uint32_t my_w_src = 0, my_w_bytes = 0;
    if (is_w_sender) {
        if (n_cg == 20) {
            // Exact 4-way split of 540 tiles: sender ly reads 68t from bank 2*ly + 67t from bank 2*ly+1 = 135t!
            const uint32_t pair_t = w_tiles_l1 >> 2;  // 135
            const uint32_t c0 = chunk_t;              // 68
            const uint32_t c1 = pair_t - c0;          // 67
            my_w_src = w_base + g.ly * pair_t * T8;
            my_w_bytes = pair_t * T8;
            const uint32_t dram_off = cra(C_WARENA) + op.w_off + g.cg * chunk_bytes;
            noc_async_read(get_noc_addr_from_bank_id<true>(2 * g.ly, dram_off), my_w_src, c0 * T8);
            noc_async_read(get_noc_addr_from_bank_id<true>(2 * g.ly + 1, dram_off), my_w_src + c0 * T8, c1 * T8);
        } else {
            my_w_src = w_base + g.ly * chunk_bytes;
            my_w_bytes = chunk_bytes;
            noc_async_read(
                get_noc_addr_from_bank_id<true>(g.ly, cra(C_WARENA) + op.w_off + g.cg * chunk_bytes),
                my_w_src, chunk_bytes);
        }
    }

    // Simultaneously read bias tiles (static CB_BIAS, only c_blk <= 6 tiles!)
    const uint32_t c0_t = g.cg * op.c_blk;
    if (nwork > 0) {
        cb_point(CB_W, w_base, w_tiles_l1, T8);
        cb_point(CB_BIAS, cbase(CB_BIAS), op.c_blk, T16);
        cb_reserve_back(CB_W, w_tiles_l1);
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
        noc_async_write_multicast(
            my_w_src, mcast_addr(colx, vy0, colx, vy1, my_w_src), my_w_bytes, v_ndst, false);
        noc_async_write_barrier();
        *s_ptr(S_SRC_WM) = wm_gen;
        noc_semaphore_set_multicast(
            s_addr(S_SRC_WM), mcast_addr(colx, vy0, colx, vy1, s_addr(S_WM0 + g.ly)), v_ndst);
        noc_async_writes_flushed();
    }

    for (uint32_t b = 0; b < n_ws; ++b) {
        if (!(is_w_sender && b == g.ly)) {
            wait_ge(S_WM0 + b, wm_gen);
        }
    }
    if (nwork == 0) return;

    cb_push_back(CB_W, w_tiles_l1);

    // ------------------------------------------------------------------
    // 2) Stream input rows into global-monotonic rolling L1 ring via horizontal input multicast!
    // ------------------------------------------------------------------
    const uint32_t row_tiles = op.w_in_t * op.c_in_t;
    const uint32_t res_row_tiles = op.w_out_t * op.c_blk;
    const uint32_t nf = (mode == CF_3X3X3 || mode == CF_TIME_S2) ? 3u : 1u;
    const uint32_t bundle_tiles = nf * row_tiles;

    cb_point(CB_IN0, A + L.in0_off, L.in0_tiles, T16);
    cb_point(CB_ROWRDY, cbase(CB_ROWRDY), ring_s, 16);
    if (add_res) cb_point(CB_RES, A + L.res_off, L.res_slots * res_row_tiles, T16);

    const uint32_t rowy = c.nocy[c.y];
    const uint32_t nxa = c.nocx[g.x0];
    const uint32_t nxb = c.nocx[g.x0 + g.seg_len - 1];
    const uint32_t hx0 = (nxa < nxb) ? nxa : nxb;
    const uint32_t hx1 = (nxa < nxb) ? nxb : nxa;
    const uint32_t h_ndst = g.seg_len - 1;
    const uint32_t seg_ldr_x = c.nocx[g.x0];

    // Split `row_tiles` evenly across `g.seg_len` horizontal peers (lx = 0..seg_len-1)
    const uint32_t t_base = row_tiles / g.seg_len;
    const uint32_t t_rem = row_tiles - t_base * g.seg_len;
    const uint32_t my_nt = t_base + (g.lx < t_rem ? 1u : 0u);
    const uint32_t my_t0 = g.lx * t_base + (g.lx < t_rem ? g.lx : t_rem);
    const uint32_t my_bytes = my_nt * T16;

    const auto acc_in = dram(C_BUF0 + op.src_buf, T16);
    const auto acc_res = dram(C_BUF0 + op.res_buf, T16);
    const uint32_t frame_in_tiles = op.h_in * row_tiles;
    const uint32_t frame_out_tiles = op.h_out * op.w_out_t * op.c_out_t;

    uint32_t g_slot = 0;  // global monotonic ring slot mod ring_s (ZERO cross-frame slot collision!)

    // Fetch one bundle (1 frame for s2/1x1, or 3 frames for 3x3x3/time_s2) into ring slot `g_slot`
    auto fetch_bundle = [&](int32_t it0, int32_t it1, int32_t it2, uint32_t iy) {
        // 1) Wait until local TRISC freed slot, then 1-row segment barrier so ALL peers freed slot!
        while (cb_free(CB_ROWRDY) < 1) {
        }
        ++seg_gen;
        if (g.seg_len > 1) {
            if (g.lx == 0) {
                seg_arr_tot += h_ndst;
                wait_ge(S_SEG_FREE, seg_arr_tot);
                *s_ptr(S_SRC_SEG) = seg_gen;
                noc_semaphore_set_multicast(
                    s_addr(S_SRC_SEG), mcast_addr(hx0, rowy, hx1, rowy, s_addr(S_SEG_GO)), h_ndst);
                noc_async_writes_flushed();
            } else {
                noc_semaphore_inc(get_noc_addr(seg_ldr_x, rowy, s_addr(S_SEG_FREE)), 1);
                wait_ge(S_SEG_GO, seg_gen);
            }
        }

        // 2) Each peer reads ONLY its 1/seg_len slice of each valid frame in the bundle from DRAM!
        const uint32_t slot_addr = A + L.in0_off + g_slot * bundle_tiles * T16;
        const int32_t its[3] = {it0, it1, it2};
        if (my_nt > 0) {
            for (uint32_t f = 0; f < nf; ++f) {
                if (its[f] < 0) continue;
                const uint32_t dst = slot_addr + (f * row_tiles + my_t0) * T16;
                const uint32_t pg0 = (uint32_t)its[f] * frame_in_tiles + iy * row_tiles + my_t0;
                for (uint32_t t = 0; t < my_nt; ++t) {
                    noc_async_read_page(pg0 + t, acc_in, dst + t * T16);
                }
            }
            noc_async_read_barrier();
        }

        // 3) Horizontally multicast our slice(s) to all other peers in our row segment!
        if (g.seg_len > 1) {
            if (my_nt > 0) {
                for (uint32_t f = 0; f < nf; ++f) {
                    if (its[f] < 0) continue;
                    const uint32_t src = slot_addr + (f * row_tiles + my_t0) * T16;
                    noc_async_write_multicast(
                        src, mcast_addr(hx0, rowy, hx1, rowy, src), my_bytes, h_ndst, false);
                }
                noc_async_write_barrier();
            }
            *s_ptr(S_SRC_IN) = seg_gen;
            noc_semaphore_set_multicast(
                s_addr(S_SRC_IN), mcast_addr(hx0, rowy, hx1, rowy, s_addr(S_IN0 + g.lx)), h_ndst);
            noc_async_writes_flushed();

            for (uint32_t p = 0; p < g.seg_len; ++p) {
                if (p != g.lx) {
                    wait_ge(S_IN0 + p, seg_gen);
                }
            }
        }

        cb_reserve_back(CB_ROWRDY, 1);
        cb_push_back(CB_ROWRDY, 1);
        if (++g_slot == ring_s) g_slot = 0;
    };

    auto push_res_row = [&](uint32_t ot, uint32_t oy) {
        if (!add_res) return;
        cb_reserve_back(CB_RES, res_row_tiles);
        const uint32_t rdst = get_write_ptr(CB_RES);
        const uint32_t row_pg0 = ot * frame_out_tiles + oy * op.w_out_t * op.c_out_t;
        for (uint32_t tx = 0; tx < op.w_out_t; ++tx) {
            const uint32_t pg0 = row_pg0 + tx * op.c_out_t + c0_t;
            for (uint32_t j = 0; j < op.c_blk; ++j) {
                noc_async_read_page(pg0 + j, acc_res, rdst + (tx * op.c_blk + j) * T16);
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_RES, res_row_tiles);
    };

    // Process assigned output rows split into per-frame runs (matches TRISC & BRISC!)
    uint32_t rem = nwork;
    uint32_t cur_row = row_start;
    while (rem > 0) {
        const uint32_t f_rel = cur_row / op.h_out;
        const uint32_t oy0 = cur_row - f_rel * op.h_out;
        const uint32_t ot = (mode == CF_TIME_S2) ? (f_rel + 1u) : f_rel;
        const uint32_t left_in_frame = op.h_out - oy0;
        const uint32_t run_len = (rem < left_in_frame) ? rem : left_in_frame;

        if (mode == CF_3X3X3) {
            const uint32_t r_first = (oy0 > 0) ? (oy0 - 1u) : 0u;
            uint32_t b_pushed = 0;
            const int32_t it0 = (int32_t)ot - 2;
            const int32_t it1 = (int32_t)ot - 1;
            const int32_t it2 = (int32_t)ot;
            for (uint32_t w = 0; w < run_len; ++w) {
                const uint32_t oy = oy0 + w;
                const uint32_t max_iy = (oy + 1u < op.h_in) ? (oy + 1u) : (op.h_in - 1u);
                const uint32_t need_b = max_iy - r_first + 1u;
                while (b_pushed < need_b) {
                    fetch_bundle(it0, it1, it2, r_first + b_pushed);
                    ++b_pushed;
                }
                push_res_row(ot, oy);
            }
        } else if (mode == CF_3X3_S2) {
            const uint32_t r_first = 2u * oy0;
            uint32_t b_pushed = 0;
            for (uint32_t w = 0; w < run_len; ++w) {
                const uint32_t oy = oy0 + w;
                const uint32_t max_iy = (2u * oy + 2u < op.h_in) ? (2u * oy + 2u) : (op.h_in - 1u);
                const uint32_t need_b = max_iy - r_first + 1u;
                while (b_pushed < need_b) {
                    fetch_bundle((int32_t)ot, -1, -1, r_first + b_pushed);
                    ++b_pushed;
                }
            }
        } else if (mode == CF_TIME_S2) {
            const int32_t it0 = (int32_t)(2u * (ot - 1u));
            for (uint32_t w = 0; w < run_len; ++w) {
                fetch_bundle(it0, it0 + 1, it0 + 2, oy0 + w);
            }
        } else {
            // CF_1X1
            for (uint32_t w = 0; w < run_len; ++w) {
                const uint32_t oy = oy0 + w;
                fetch_bundle((int32_t)ot, -1, -1, oy);
                push_res_row(ot, oy);
            }
        }

        cur_row += run_len;
        rem -= run_len;
    }
}

LW_HOT void run_rms(const VaeOp& op, uint32_t lin, uint32_t A) {
    const uint32_t n_mt = op.t_in * op.h_in * op.w_in_t;
    uint32_t nwork = 0;
    for (uint32_t mt = lin; mt < n_mt; mt += NCORES) ++nwork;

    push_opd(OP_RMS, op.flags, op.c_in_t, 0, op.w_in_t, op.w_out_t, op.h_in, op.h_out, 0, nwork, op.aux0, op.aux1, 0, A);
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

LW_HOT void run_avgdown(const VaeOp& op, uint32_t lin, uint32_t A) {
    // 100% Pure-FPU 3D AvgDown3D! Parallelize across (ot, oy, tx, ct) = t_out * h_out * w_out_t * c_in_t!
    const uint32_t ft = op.flags;  // 1 or 2
    const uint32_t fs = op.aux0;   // 1 or 2
    const uint32_t frame_out_sp = op.h_out * op.w_out_t;
    const uint32_t total_items = op.t_out * frame_out_sp * op.c_in_t;
    uint32_t nwork = 0;
    for (uint32_t it = lin; it < total_items; it += NCORES) ++nwork;

    push_opd(OP_AVGDOWN, ft, op.c_in_t, 0, op.w_in_t, op.w_out_t, op.h_in, op.h_out, lin, nwork, fs, op.t_out, 0, A);
    if (nwork == 0) return;

    const uint32_t in_per = (fs == 1) ? 1u : ((ft == 1) ? 4u : 8u);
    const uint32_t res_per = ft;  // 1 or 2
    cb_point(CB_IN0, A + AD_IN0, 2 * in_per, T16);
    cb_point(CB_RES, A + AD_RES, 2 * res_per, T16);

    const auto acc_x = dram(C_BUF0 + op.res_buf, T16);
    const auto acc_m = dram(C_BUF0 + op.src_buf, T16);
    const uint32_t row_in_t = op.w_in_t * op.c_in_t;
    const uint32_t frame_in_t = op.h_in * row_in_t;
    const uint32_t row_out_t = op.w_out_t * op.c_out_t;
    const uint32_t frame_out_t = op.h_out * row_out_t;

    auto issue_item = [&](uint32_t wi) {
        const uint32_t it = lin + wi * NCORES;
        const uint32_t sp = it / op.c_in_t;
        const uint32_t ct = it - sp * op.c_in_t;
        const uint32_t ot = sp / frame_out_sp;
        const uint32_t rem = sp - ot * frame_out_sp;
        const uint32_t oy = rem / op.w_out_t;
        const uint32_t tx = rem - oy * op.w_out_t;

        const uint32_t in_dst = A + AD_IN0 + (wi & 1) * in_per * T16;
        const uint32_t m_dst = A + AD_RES + (wi & 1) * res_per * T16;
        const uint32_t m_base = ot * frame_out_t + oy * row_out_t + tx * op.c_out_t;
        noc_async_read_set_trid(1 + (wi & 1));
        if (fs == 1) {
            noc_async_read_page(ot * frame_in_t + oy * row_in_t + tx * op.c_in_t + ct, acc_x, in_dst);
            noc_async_read_page(m_base + ct, acc_m, m_dst);
        } else {
            const uint32_t y0 = 2u * oy;
            const uint32_t u0 = 2u * tx;
            const bool has_r = (u0 + 1u < op.w_in_t);
            auto rd4 = [&](uint32_t in_f, uint32_t dst_off) {
                const uint32_t fb = in_f * frame_in_t;
                noc_async_read_page(fb + y0 * row_in_t + u0 * op.c_in_t + ct, acc_x, dst_off + 0 * T16);
                noc_async_read_page(fb + (y0 + 1u) * row_in_t + u0 * op.c_in_t + ct, acc_x, dst_off + 1 * T16);
                if (has_r) {
                    noc_async_read_page(fb + y0 * row_in_t + (u0 + 1u) * op.c_in_t + ct, acc_x, dst_off + 2 * T16);
                    noc_async_read_page(fb + (y0 + 1u) * row_in_t + (u0 + 1u) * op.c_in_t + ct, acc_x, dst_off + 3 * T16);
                }
            };
            if (ft == 1) {
                rd4(ot, in_dst);
                noc_async_read_page(m_base + ct, acc_m, m_dst);
            } else {
                if (ot == 0) {
                    rd4(0, in_dst);
                } else {
                    rd4(2u * ot - 1u, in_dst);
                    rd4(2u * ot, in_dst + 4 * T16);
                }
                noc_async_read_page(m_base + 2u * ct + 0u, acc_m, m_dst + 0 * T16);
                noc_async_read_page(m_base + 2u * ct + 1u, acc_m, m_dst + 1 * T16);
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

LW_HOT void run_mid_attn(const VaeOp& op, uint32_t lin, uint32_t A) {
    // 4 frames x 14 Q-rows = 56 parallel cores (lin = 0..55)!
    const uint32_t nwork = (lin < 56) ? 1u : 0u;
    push_opd(OP_MID_ATTN, 0, 20, 14, 1, 1, 14, 14, lin, nwork, 0, 0, 0, A);
    if (nwork == 0) return;

    const uint32_t f = lin / 14u;
    const uint32_t rq = lin - f * 14u;
    const uint32_t f_row_base = f * 14u;

    cb_point(CB_Q, A + MA_Q, 20, T16);
    cb_point(CB_K, A + MA_K, 40, T16);
    cb_point(CB_V, A + MA_V, 280, T16);

    const auto acc_qkv = dram(C_BUF0 + op.src_buf, T16);
    cb_reserve_back(CB_Q, 20);
    const uint32_t q_l1 = get_write_ptr(CB_Q);
    noc_async_read_set_trid(1);
    for (uint32_t d = 0; d < 20; ++d) {
        noc_async_read_page((f_row_base + rq) * 60 + d, acc_qkv, q_l1 + d * T16);
    }
    noc_async_read_set_trid(2);
    for (uint32_t d = 0; d < 20; ++d) {
        noc_async_read_page((f_row_base + 0) * 60 + 20 + d, acc_qkv, A + MA_K + d * T16);
    }
    while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1)) {}
    invalidate_l1_cache();
    cb_push_back(CB_Q, 20);

    uint32_t k_issued = 1, k_pushed = 0;
    while (k_pushed < 14) {
        if (k_issued < 14 && (k_issued - k_pushed) < 2 && cb_free(CB_K) >= ((k_issued - k_pushed) + 1) * 20) {
            const uint32_t dst = A + MA_K + (k_issued & 1) * 20 * T16;
            noc_async_read_set_trid(2 + (k_issued & 1));
            for (uint32_t d = 0; d < 20; ++d) {
                noc_async_read_page((f_row_base + k_issued) * 60 + 20 + d, acc_qkv, dst + d * T16);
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

    cb_reserve_back(CB_V, 280);
    const uint32_t v_l1 = get_write_ptr(CB_V);
    for (uint32_t kt = 0; kt < 14; ++kt) {
        for (uint32_t d = 0; d < 20; ++d) {
            noc_async_read_page((f_row_base + kt) * 60 + 40 + d, acc_qkv, v_l1 + (kt * 20 + d) * T16);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_V, 280);
}

LW_HOT void run_patch4(const VaeOp& op, uint32_t lin, uint32_t A) {
    // 13 M-tiles (392 tokens across 4 frames) x 24 cgs -> stripe mt across cores sharing cg!
    const uint32_t n_cg = 24;
    const uint32_t n_mt = 13;
    const uint32_t cg = lin % n_cg;
    const uint32_t rank = lin / n_cg;
    const uint32_t stride = (NCORES + n_cg - 1 - cg) / n_cg;
    uint32_t nwork = 0;
    for (uint32_t mt = rank; mt < n_mt; mt += stride) ++nwork;

    const uint32_t chunk_t = op.aux1;  // 6 (6 * 8 = 48 bfp8 tiles)
    push_opd(OP_PATCH4, op.flags, 12, 4, 1, 1, 1, 1, 0, nwork, 0, 8 * chunk_t, 0, A);
    if (nwork == 0) return;

    const uint32_t c0_t = cg * 4;
    const uint32_t chunk_bytes = chunk_t * T8;
    cb_point(CB_W, A + PT_W, 48, T8);
    cb_point(CB_IN0, A + PT_IN0, 24, T16);
    cb_point(CB_BIAS, cbase(CB_BIAS), 4, T16);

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
    noc_async_read_barrier();
    cb_push_back(CB_W, 48);
    cb_push_back(CB_BIAS, 4);

    const auto acc_s3 = dram(C_BUF0 + op.src_buf, T16);
    const uint32_t scr = A + PT_SCR;
    for (uint32_t mt = rank; mt < n_mt; mt += stride) {
        const uint32_t tok0 = mt * 32;
        const uint32_t tok1 = (tok0 + 31 < 392) ? (tok0 + 31) : 391;
        const uint32_t gph_min = tok0 / 14u;
        const uint32_t gph_max = tok1 / 14u;
        const uint32_t row_min = 2u * gph_min;
        const uint32_t row_max = 2u * gph_max + 1u;
        for (uint32_t gr = row_min; gr <= row_max; ++gr) {
            for (uint32_t ct = 0; ct < 3; ++ct) {
                noc_async_read_page(gr * 3 + ct, acc_s3, scr + ((gr - row_min) * 3 + ct) * T16);
            }
        }
        noc_async_read_barrier();

        cb_reserve_back(CB_IN0, 12);
        const uint32_t in_l1 = get_write_ptr(CB_IN0);
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t tok = tok0 + i;
            if (tok < 392) {
                const uint32_t gph = tok / 14u;
                const uint32_t pw = tok - gph * 14u;
                const uint32_t ry0 = 2u * gph - row_min;
                const uint32_t ry1 = ry0 + 1u;
                const uint32_t rx0 = 2u * pw;
                const uint32_t rx1 = rx0 + 1u;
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
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    Core c;
    c.x = rta(R_X);
    c.y = rta(R_Y);
    c.lin = rta(R_LIN);
    for (uint32_t i = 0; i < 12; ++i) c.nocx[i] = rta(R_NOCX0 + i);
    for (uint32_t i = 0; i < GRID_Y; ++i) c.nocy[i] = rta(R_NOCY0 + i);

    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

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

    *s_ptr(S_NCDONE) = 1;
    asm volatile("fence" ::: "memory");

    // Wait for BRISC hardware-zeroed boot barrier BEFORE starting op 0 (guarantees all 110 cores zeroed CB_SYNC!)
    wait_ge(S_BRDONE, 1);

    const uint32_t A = cbase(CB_ARENA);
    const VaeOp* ops = reinterpret_cast<const VaeOp*>(optab_l1);

    for (uint32_t oi = 0; oi < NOPS; ++oi) {
        const VaeOp op = ops[oi];
        switch (op.kind) {
            case OP_CONV:     run_conv(op, c, A); break;
            case OP_RMS:      run_rms(op, c.lin, A); break;
            case OP_AVGDOWN:  run_avgdown(op, c.lin, A); break;
            case OP_MID_ATTN: run_mid_attn(op, c.lin, A); break;
            case OP_PATCH4:   run_patch4(op, c.lin, A); break;
            default: break;
        }
        // Reset per-op mcast/segment sync flags BEFORE global barrier so every core starts next op clean!
        if (op.kind == OP_CONV) {
            *s_ptr(S_SEG_FREE) = 0;
            *s_ptr(S_SEG_GO) = 0;
            for (uint32_t b = 0; b < 8; ++b) *s_ptr(S_WM0 + b) = 0;
            for (uint32_t p = 0; p < 10; ++p) *s_ptr(S_IN0 + p) = 0;
        }
        *s_ptr(S_NCDONE) = oi + 2;
        asm volatile("fence" ::: "memory");
        wait_ge(S_BRDONE, oi + 2);
    }
    push_opd(OP_DONE, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, A);
}
