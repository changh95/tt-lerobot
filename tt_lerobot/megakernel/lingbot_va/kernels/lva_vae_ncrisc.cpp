// SPDX-License-Identifier: Apache-2.0
//
// LVA_VAE_ENC NCRISC (NoC 0):
//   - Reads dynamic CTRL [n_frames, is_first] from DRAM bank 0 (ONE Metal trace for F=1, 4, 12, 16!)
//   - 2D Multicast OP_CONV: vertical 8-bank bfp8 weight mcast + horizontal input mcast across cgs
//   - Exact streaming causal 3D feature cache reads (BUF_CACHE) & parallel OP_CACHE_UPD across 110 cores!
//   - Pure-FPU 3D OP_AVGDOWN (ft=1|2, fs=1|2), pipelined OP_RMS, parallel 8x8 OP_MID_ATTN!
#include "api/dataflow/dataflow_api.h"
#include "lva_vae_defs.hpp"

using namespace lva;
using namespace lvav;

namespace {

constexpr uint32_t NOPS = get_compile_time_arg_val(CT_NOPS);
constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
LVA_NOINL void rdp(uint32_t arg, uint32_t page_sz, uint32_t page, uint32_t l1) {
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

LVA_OS void push_opd(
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

LVA_NOINL void run_conv(
    const VaeOp& op, const Core& c, uint32_t A, uint32_t n_frames, uint32_t is_first) {
    const uint32_t mode = op.flags & CF_MODE_MASK;
    const bool add_res = (op.flags & CF_ADD_RES) != 0;
    const uint32_t n_cg = op.c_out_t / op.c_blk;
    const uint32_t t_in = resolve_t(n_frames, is_first, op.t_div_in);
    const uint32_t t_out = resolve_t(n_frames, is_first, op.t_div_out);

    // CF_TIME_S2 on chunk 0 (is_first==1, T=1): identity copy src_buf -> dst_buf across all 110 cores!
    if (mode == CF_TIME_S2 && is_first) {
        const uint32_t total_t = B_CAMS * op.h_out * op.w_out_t * op.c_out_t;
        const auto acc_s = dram(C_BUF0 + op.src_buf, T16);
        const auto acc_d = dram(C_BUF0 + op.dst_buf, T16);
        for (uint32_t t = c.lin; t < total_t; t += NCORES) {
            noc_async_read_page(t, acc_s, A);
            noc_async_read_barrier();
            noc_async_write_page(t, acc_d, A);
            noc_async_write_barrier();
        }
        push_opd(OP_CONV, op.flags, op.c_in_t, op.c_blk, op.w_in_t, op.w_out_t, op.h_in, op.h_out, 0, 0, 0, 0, 0, A);
        return;
    }

    const ConvGrid g = make_conv_grid(n_cg, c.x, c.y);
    if (!g.active) {
        push_opd(OP_CONV, op.flags, op.c_in_t, op.c_blk, op.w_in_t, op.w_out_t, op.h_in, op.h_out, 0, 0, 0, 0, 0, A);
        return;
    }

    const uint32_t total_rows = B_CAMS * t_out * op.h_out;
    const uint32_t base_r = total_rows / g.grp_cnt;
    const uint32_t rem_r = total_rows - base_r * g.grp_cnt;
    const uint32_t nwork = base_r + (g.grp_id < rem_r ? 1u : 0u);
    const uint32_t row_start = g.grp_id * base_r + (g.grp_id < rem_r ? g.grp_id : rem_r);

    const uint32_t chunk_t = op.aux1;
    const uint32_t ring_s = op.aux2;
    const uint32_t w_tiles_l1 = op.aux3;
    const ConvLayout L = make_conv_layout(
        mode, add_res, op.w_in_t, op.c_in_t, op.w_out_t, op.c_blk, w_tiles_l1, ring_s);

    const uint32_t trisc_flags = op.flags | (is_first ? CF_IS_FIRST : 0u);
    push_opd(
        OP_CONV, trisc_flags, op.c_in_t, op.c_blk,
        op.w_in_t, op.w_out_t, op.h_in, op.h_out,
        row_start, nwork, op.aux0, w_tiles_l1, ring_s, A);

    // 1) Vertical 8-bank bfp8 weight load + multicast along column x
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
    if (nwork > 0) cb_push_back(CB_BIAS, op.c_blk);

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
        if (!(is_w_sender && b == g.ly)) wait_ge(S_WM0 + b, wm_gen);
    }
    if (nwork == 0) return;

    cb_push_back(CB_W, w_tiles_l1);

    // 2) Stream input rows into global-monotonic rolling L1 ring via horizontal input multicast!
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

    const uint32_t t_base = row_tiles / g.seg_len;
    const uint32_t t_rem = row_tiles - t_base * g.seg_len;
    const uint32_t my_nt = t_base + (g.lx < t_rem ? 1u : 0u);
    const uint32_t my_t0 = g.lx * t_base + (g.lx < t_rem ? g.lx : t_rem);
    const uint32_t my_bytes = my_nt * T16;

    const auto acc_in = dram(C_BUF0 + op.src_buf, T16);
    const auto acc_cache = dram(C_BUF0 + BUF_CACHE, T16);
    const auto acc_res = dram(C_BUF0 + op.res_buf, T16);
    const uint32_t frame_in_tiles = op.h_in * row_tiles;
    const uint32_t frame_out_tiles = op.h_out * op.w_out_t * op.c_out_t;
    const uint32_t cache_slots = (mode == CF_TIME_S2) ? 1u : 2u;

    uint32_t g_slot = 0;

    // Fetch bundle for camera `cam`, temporal indices `its[0..nf-1]` (negative = from BUF_CACHE unless skipped!), row `iy`
    // Pass it_skip = -99 to skip unused frames (e.g., dt=0,1 on is_first==1, or unused slots in 2D/1x1)!
    auto fetch_bundle = [&](uint32_t cam, int32_t it0, int32_t it1, int32_t it2, uint32_t iy) {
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

        const uint32_t slot_addr = A + L.in0_off + g_slot * bundle_tiles * T16;
        const int32_t its[3] = {it0, it1, it2};
        if (my_nt > 0) {
            for (uint32_t f = 0; f < nf; ++f) {
                const int32_t it = its[f];
                if (it == -99) continue;
                const uint32_t dst = slot_addr + (f * row_tiles + my_t0) * T16;
                if (it < 0) {
                    // Read from persistent DRAM causal cache!
                    // For 2-slot cache: it=-2 -> slot 0, it=-1 -> slot 1 (slot = it + 2).
                    // For 1-slot cache (TIME_S2): it=-1 -> slot 0 (slot = it + 1).
                    const uint32_t cslot = (uint32_t)(it + (int32_t)cache_slots);
                    const uint32_t pg0 = op.cache_off + (cam * cache_slots + cslot) * frame_in_tiles + iy * row_tiles + my_t0;
                    for (uint32_t t = 0; t < my_nt; ++t) {
                        noc_async_read_page(pg0 + t, acc_cache, dst + t * T16);
                    }
                } else {
                    const uint32_t pg0 = (cam * t_in + (uint32_t)it) * frame_in_tiles + iy * row_tiles + my_t0;
                    for (uint32_t t = 0; t < my_nt; ++t) {
                        noc_async_read_page(pg0 + t, acc_in, dst + t * T16);
                    }
                }
            }
            noc_async_read_barrier();
        }

        if (g.seg_len > 1) {
            if (my_nt > 0) {
                for (uint32_t f = 0; f < nf; ++f) {
                    if (its[f] == -99) continue;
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
                if (p != g.lx) wait_ge(S_IN0 + p, seg_gen);
            }
        }

        cb_reserve_back(CB_ROWRDY, 1);
        cb_push_back(CB_ROWRDY, 1);
        if (++g_slot == ring_s) g_slot = 0;
    };

    auto push_res_row = [&](uint32_t bf, uint32_t oy) {
        if (!add_res) return;
        cb_reserve_back(CB_RES, res_row_tiles);
        const uint32_t rdst = get_write_ptr(CB_RES);
        const uint32_t row_pg0 = bf * frame_out_tiles + oy * op.w_out_t * op.c_out_t;
        for (uint32_t tx = 0; tx < op.w_out_t; ++tx) {
            const uint32_t pg0 = row_pg0 + tx * op.c_out_t + c0_t;
            for (uint32_t j = 0; j < op.c_blk; ++j) {
                noc_async_read_page(pg0 + j, acc_res, rdst + (tx * op.c_blk + j) * T16);
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_RES, res_row_tiles);
    };

    uint32_t rem = nwork;
    uint32_t cur_row = row_start;
    while (rem > 0) {
        const uint32_t bf = cur_row / op.h_out;
        const uint32_t cam = bf / t_out;
        const uint32_t ot = bf - cam * t_out;
        const uint32_t oy0 = cur_row - bf * op.h_out;
        const uint32_t left_in_frame = op.h_out - oy0;
        const uint32_t run_len = (rem < left_in_frame) ? rem : left_in_frame;

        if (mode == CF_3X3X3) {
            const uint32_t r_first = (oy0 > 0) ? (oy0 - 1u) : 0u;
            uint32_t b_pushed = 0;
            const int32_t it0 = is_first ? -99 : ((int32_t)ot - 2);
            const int32_t it1 = is_first ? -99 : ((int32_t)ot - 1);
            const int32_t it2 = (int32_t)ot;
            for (uint32_t w = 0; w < run_len; ++w) {
                const uint32_t oy = oy0 + w;
                const uint32_t max_iy = (oy + 1u < op.h_in) ? (oy + 1u) : (op.h_in - 1u);
                const uint32_t need_b = max_iy - r_first + 1u;
                while (b_pushed < need_b) {
                    fetch_bundle(cam, it0, it1, it2, r_first + b_pushed);
                    ++b_pushed;
                }
                push_res_row(bf, oy);
            }
        } else if (mode == CF_3X3_S2) {
            const uint32_t r_first = 2u * oy0;
            uint32_t b_pushed = 0;
            for (uint32_t w = 0; w < run_len; ++w) {
                const uint32_t oy = oy0 + w;
                const uint32_t max_iy = (2u * oy + 2u < op.h_in) ? (2u * oy + 2u) : (op.h_in - 1u);
                const uint32_t need_b = max_iy - r_first + 1u;
                while (b_pushed < need_b) {
                    fetch_bundle(cam, (int32_t)ot, -99, -99, r_first + b_pushed);
                    ++b_pushed;
                }
            }
        } else if (mode == CF_TIME_S2) {
            // Streaming chunk >= 1: out[ot] uses [2*ot - 1, 2*ot, 2*ot + 1] (2*ot-1 == -1 reads BUF_CACHE!)
            const int32_t it0 = (int32_t)(2u * ot) - 1;
            for (uint32_t w = 0; w < run_len; ++w) {
                fetch_bundle(cam, it0, it0 + 1, it0 + 2, oy0 + w);
            }
        } else {
            // CF_1X1
            for (uint32_t w = 0; w < run_len; ++w) {
                const uint32_t oy = oy0 + w;
                fetch_bundle(cam, (int32_t)ot, -99, -99, oy);
                push_res_row(bf, oy);
            }
        }

        cur_row += run_len;
        rem -= run_len;
    }
}

LVA_HOT void run_cache_upd(const VaeOp& op, uint32_t lin, uint32_t A, uint32_t n_frames, uint32_t is_first) {
    push_opd(OP_CACHE_UPD, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, A);
    const uint32_t n_slots = op.flags;  // 1 or 2
    const uint32_t t_in = resolve_t(n_frames, is_first, op.t_div_in);
    const uint32_t frame_tiles = op.h_in * op.w_in_t * op.c_in_t;
    const auto acc_src = dram(C_BUF0 + op.src_buf, T16);
    const auto acc_cache = dram(C_BUF0 + BUF_CACHE, T16);

    // Zero tile at A + 0 (for is_first==1 slot 0), scratch tile at A + T16
    if (is_first && n_slots == 2) {
        uint32_t* zp = reinterpret_cast<uint32_t*>(A);
        for (uint32_t i = 0; i < (T16 >> 2); ++i) zp[i] = 0;
        asm volatile("fence" ::: "memory");
    }

    const uint32_t total_per_slot = B_CAMS * frame_tiles;
    for (uint32_t idx = lin; idx < total_per_slot; idx += NCORES) {
        const uint32_t cam = idx / frame_tiles;
        const uint32_t ft = idx - cam * frame_tiles;
        const uint32_t c_base = op.cache_off + cam * n_slots * frame_tiles + ft;
        if (n_slots == 1) {
            const uint32_t s_pg = (cam * t_in + (t_in - 1u)) * frame_tiles + ft;
            noc_async_read_page(s_pg, acc_src, A + T16);
            noc_async_read_barrier();
            noc_async_write_page(c_base, acc_cache, A + T16);
            noc_async_write_barrier();
        } else if (is_first) {
            // Chunk 0 (T=1): slot 0 <- ZERO, slot 1 <- src[0]
            const uint32_t s_pg = (cam * t_in + 0u) * frame_tiles + ft;
            noc_async_read_page(s_pg, acc_src, A + T16);
            noc_async_write_page(c_base, acc_cache, A);  // zeros!
            noc_async_read_barrier();
            noc_async_write_page(c_base + frame_tiles, acc_cache, A + T16);
            noc_async_write_barrier();
        } else if (t_in == 1) {
            // Streaming chunk with T_in == 1 (e.g. F=4 at db3/mid/conv_out): slot 0 <- old slot 1, slot 1 <- src[0]
            const uint32_t s_pg = (cam * t_in + 0u) * frame_tiles + ft;
            noc_async_read_page(c_base + frame_tiles, acc_cache, A);
            noc_async_read_page(s_pg, acc_src, A + T16);
            noc_async_read_barrier();
            noc_async_write_page(c_base, acc_cache, A);
            noc_async_write_page(c_base + frame_tiles, acc_cache, A + T16);
            noc_async_write_barrier();
        } else {
            // General T_in >= 2: slot 0 <- src[T-2], slot 1 <- src[T-1]
            const uint32_t s0 = (cam * t_in + (t_in - 2u)) * frame_tiles + ft;
            const uint32_t s1 = (cam * t_in + (t_in - 1u)) * frame_tiles + ft;
            noc_async_read_page(s0, acc_src, A);
            noc_async_read_page(s1, acc_src, A + T16);
            noc_async_read_barrier();
            noc_async_write_page(c_base, acc_cache, A);
            noc_async_write_page(c_base + frame_tiles, acc_cache, A + T16);
            noc_async_write_barrier();
        }
    }
}

LVA_HOT void run_rms(const VaeOp& op, uint32_t lin, uint32_t A, uint32_t n_frames, uint32_t is_first) {
    const uint32_t t_in = resolve_t(n_frames, is_first, op.t_div_in);
    const uint32_t n_mt = B_CAMS * t_in * op.h_in * op.w_in_t;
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

LVA_HOT void run_avgdown(const VaeOp& op, uint32_t lin, uint32_t A, uint32_t n_frames, uint32_t is_first) {
    const uint32_t ft = op.flags;  // 1 or 2
    const uint32_t fs = op.aux0;   // 1 or 2
    const uint32_t t_in = resolve_t(n_frames, is_first, op.t_div_in);
    const uint32_t t_out = resolve_t(n_frames, is_first, op.t_div_out);
    const uint32_t frame_out_sp = op.h_out * op.w_out_t;
    const uint32_t total_items = B_CAMS * t_out * frame_out_sp * op.c_in_t;
    uint32_t nwork = 0;
    for (uint32_t it = lin; it < total_items; it += NCORES) ++nwork;

    const uint32_t trisc_flags = ft | (is_first ? CF_IS_FIRST : 0u);
    push_opd(OP_AVGDOWN, trisc_flags, op.c_in_t, 0, op.w_in_t, op.w_out_t, op.h_in, op.h_out, lin, nwork, fs, t_out, 0, A);
    if (nwork == 0) return;

    const uint32_t in_per = (fs == 1) ? 1u : ((ft == 1) ? 4u : 8u);
    const uint32_t res_per = ft;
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
        const uint32_t bf = sp / frame_out_sp;
        const uint32_t cam = bf / t_out;
        const uint32_t ot = bf - cam * t_out;
        const uint32_t rem = sp - bf * frame_out_sp;
        const uint32_t oy = rem / op.w_out_t;
        const uint32_t tx = rem - oy * op.w_out_t;

        const uint32_t in_dst = A + AD_IN0 + (wi & 1) * in_per * T16;
        const uint32_t m_dst = A + AD_RES + (wi & 1) * res_per * T16;
        const uint32_t m_base = bf * frame_out_t + oy * row_out_t + tx * op.c_out_t;
        noc_async_read_set_trid(1 + (wi & 1));
        if (fs == 1) {
            noc_async_read_page((cam * t_in + ot) * frame_in_t + oy * row_in_t + tx * op.c_in_t + ct, acc_x, in_dst);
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
                rd4(cam * t_in + ot, in_dst);
                noc_async_read_page(m_base + ct, acc_m, m_dst);
            } else {
                if (is_first) {
                    // Chunk 0 (T=1): pad_t=1 -> [0, x[0]]
                    rd4(cam * t_in + 0u, in_dst);
                } else {
                    // Chunk >= 1 (even T): pad_t=0 -> [x[2*ot], x[2*ot+1]]!
                    rd4(cam * t_in + 2u * ot, in_dst);
                    rd4(cam * t_in + 2u * ot + 1u, in_dst + 4 * T16);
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

LVA_HOT void run_mid_attn(const VaeOp& op, uint32_t lin, uint32_t A, uint32_t n_frames, uint32_t is_first) {
    // 2*t_out frames x 8 Q-rows = 16, 48, or 64 parallel cores!
    const uint32_t t_out = resolve_t(n_frames, is_first, op.t_div_out);
    const uint32_t n_qrows = B_CAMS * t_out * 8u;
    const uint32_t nwork = (lin < n_qrows) ? 1u : 0u;
    push_opd(OP_MID_ATTN, 0, 20, 8, 1, 1, 8, 8, lin, nwork, 0, 0, 0, A);
    if (nwork == 0) return;

    const uint32_t bf = lin >> 3u;
    const uint32_t rq = lin & 7u;
    const uint32_t f_row_base = bf << 3u;

    cb_point(CB_Q, A + MA_Q, 20, T16);
    cb_point(CB_K, A + MA_K, 40, T16);
    cb_point(CB_V, A + MA_V, 160, T16);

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
    while (k_pushed < 8) {
        if (k_issued < 8 && (k_issued - k_pushed) < 2 && cb_free(CB_K) >= ((k_issued - k_pushed) + 1) * 20) {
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

    cb_reserve_back(CB_V, 160);
    const uint32_t v_l1 = get_write_ptr(CB_V);
    for (uint32_t kt = 0; kt < 8; ++kt) {
        for (uint32_t d = 0; d < 20; ++d) {
            noc_async_read_page((f_row_base + kt) * 60 + 40 + d, acc_qkv, v_l1 + (kt * 20 + d) * T16);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_V, 160);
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

    // Load CTRL_BUF (256 B from bank 0), 19 resident constant tiles, and VaeOp table in ONE batch!
    const uint32_t ctrl_l1 = cbase(CB_SYNC) + CTRL_OFF;
    noc_async_read(get_noc_addr_from_bank_id<true>(0, cra(C_CTRL)), ctrl_l1, 256);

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
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    cb_push_back(CB_CONST, VC_N);

    *s_ptr(S_NCDONE) = 1;
    asm volatile("fence" ::: "memory");
    wait_ge(S_BRDONE, 1);

    const volatile tt_l1_ptr uint32_t* ctrl = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ctrl_l1);
    const uint32_t n_frames = ctrl[0];
    const uint32_t is_first = ctrl[1];

    const uint32_t A = cbase(CB_ARENA);
    const VaeOp* ops = reinterpret_cast<const VaeOp*>(optab_l1);

    for (uint32_t oi = 0; oi < NOPS; ++oi) {
        const VaeOp op = ops[oi];
        switch (op.kind) {
            case OP_CONV:      run_conv(op, c, A, n_frames, is_first); break;
            case OP_RMS:       run_rms(op, c.lin, A, n_frames, is_first); break;
            case OP_AVGDOWN:   run_avgdown(op, c.lin, A, n_frames, is_first); break;
            case OP_MID_ATTN:  run_mid_attn(op, c.lin, A, n_frames, is_first); break;
            case OP_CACHE_UPD: run_cache_upd(op, c.lin, A, n_frames, is_first); break;
            default: break;
        }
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
