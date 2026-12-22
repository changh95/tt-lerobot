// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (LW_VAE_ENC) NCRISC (NoC 0):
//   - Loads VaeOp[NOPS] table into L1 CB_SYNC + OPTAB_OFF
//   - Executes exact 3D causal OP_CONV (3x3x3 27-tap, 3x3 t-slice 9-tap, 3x3 s2, 1x1, 3x1x1 time_s2),
//     OP_RMS, OP_AVGDOWN (3D AvgDown3D over T frames), OP_MID_ATTN (4 frames parallel), OP_PATCH4 (392 tokens).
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
LW_NOINL void rd_bank(uint32_t arena_arg, uint32_t reg_off, uint32_t item, uint32_t item_bytes, uint32_t l1) {
    const uint32_t bank = item % N_BANKS;
    const uint32_t slot = item / N_BANKS;
    noc_async_read(get_noc_addr_from_bank_id<true>(bank, cra(arena_arg) + reg_off + slot * item_bytes), l1, item_bytes);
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

FORCE_INLINE void zero_u64(uint32_t dst, uint32_t n_u64) {
    uint64_t* z = reinterpret_cast<uint64_t*>(dst);
    for (uint32_t q = 0; q < n_u64; ++q) z[q] = 0;
}

LW_HOT void pack_rm_to_tiles(uint32_t src_rm, uint32_t dst_tiles, uint32_t c_t, uint32_t row_stride_u64) {
    const uint64_t* src_base = reinterpret_cast<const uint64_t*>(src_rm);
    uint64_t* dst_base = reinterpret_cast<uint64_t*>(dst_tiles);
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t f_lo = (r >= 16) ? 2 : 0;
        const uint32_t rr = r & 15;
        const uint64_t* srow = src_base + r * row_stride_u64;
        const uint32_t off0 = f_lo * 64 + rr * 4;
        const uint32_t off1 = (f_lo + 1) * 64 + rr * 4;
        for (uint32_t ct = 0; ct < c_t; ++ct) {
            uint64_t* dt = dst_base + ct * 256;
            const uint64_t* sc = srow + ct * 8;
            dt[off0 + 0] = sc[0];
            dt[off0 + 1] = sc[1];
            dt[off0 + 2] = sc[2];
            dt[off0 + 3] = sc[3];
            dt[off1 + 0] = sc[4];
            dt[off1 + 1] = sc[5];
            dt[off1 + 2] = sc[6];
            dt[off1 + 3] = sc[7];
        }
    }
}

LW_NOINL void rd_pixels_rm(uint32_t buf_arg, uint32_t pix_bytes, uint32_t p0, uint32_t n_pix, uint32_t total_pix, uint32_t l1) {
    const auto acc = dram(buf_arg, pix_bytes);
    uint32_t dst = l1;
    const uint32_t row_u64 = pix_bytes >> 3;
    for (uint32_t i = 0; i < n_pix; ++i) {
        const uint32_t p = p0 + i;
        if (p < total_pix) {
            noc_async_read_page(p, acc, dst);
        } else {
            zero_u64(dst, row_u64);
        }
        dst += pix_bytes;
    }
}

// Read 32 pixels from frame `f` starting at local pixel `lp0` (clamped to `frame_pix`) for per-frame padded ops
LW_NOINL void rd_frame_pixels_rm(
    uint32_t buf_arg, uint32_t pix_bytes, uint32_t f, uint32_t frame_pix, uint32_t lp0, uint32_t l1) {
    const auto acc = dram(buf_arg, pix_bytes);
    uint32_t dst = l1;
    const uint32_t row_u64 = pix_bytes >> 3;
    const uint32_t fbase = f * frame_pix;
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t lp = lp0 + i;
        if (lp < frame_pix) {
            noc_async_read_page(fbase + lp, acc, dst);
        } else {
            zero_u64(dst, row_u64);
        }
        dst += pix_bytes;
    }
}

LW_NOINL void rd_res_tiles(
    uint32_t buf_arg, uint32_t full_pix_bytes, uint32_t c0_t, uint32_t c_blk,
    uint32_t p0, uint32_t total_pix, uint32_t scr_l1, uint32_t dst_tiles) {
    const uint32_t slice_bytes = c_blk * 64;
    const uint32_t byte_off = c0_t * 64;
    const auto acc = dram(buf_arg, full_pix_bytes);
    uint32_t dst = scr_l1;
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t p = p0 + i;
        if (p < total_pix) {
            noc_async_read(acc.get_noc_addr(p, byte_off), dst, slice_bytes);
        } else {
            zero_u64(dst, slice_bytes >> 3);
        }
        dst += slice_bytes;
    }
    noc_async_read_barrier();
    pack_rm_to_tiles(scr_l1, dst_tiles, c_blk, slice_bytes >> 3);
}

LW_NOINL void rd_frame_res_tiles(
    uint32_t buf_arg, uint32_t full_pix_bytes, uint32_t c0_t, uint32_t c_blk,
    uint32_t f, uint32_t frame_pix, uint32_t lp0, uint32_t scr_l1, uint32_t dst_tiles) {
    const uint32_t slice_bytes = c_blk * 64;
    const uint32_t byte_off = c0_t * 64;
    const auto acc = dram(buf_arg, full_pix_bytes);
    uint32_t dst = scr_l1;
    const uint32_t fbase = f * frame_pix;
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t lp = lp0 + i;
        if (lp < frame_pix) {
            noc_async_read(acc.get_noc_addr(fbase + lp, byte_off), dst, slice_bytes);
        } else {
            zero_u64(dst, slice_bytes >> 3);
        }
        dst += slice_bytes;
    }
    noc_async_read_barrier();
    pack_rm_to_tiles(scr_l1, dst_tiles, c_blk, slice_bytes >> 3);
}

LW_OS void push_opd(
    uint32_t kind, uint32_t flags, uint32_t cin_t, uint32_t cblk,
    uint32_t ntaps, uint32_t nwork, uint32_t invc, uint32_t eps) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    d[OD_KIND] = kind;
    d[OD_FLAGS] = flags;
    d[OD_CIN_T] = cin_t;
    d[OD_CBLK] = cblk;
    d[OD_NTAPS] = ntaps;
    d[OD_NWORK] = nwork;
    d[OD_INVC] = invc;
    d[OD_EPS] = eps;
    d[OD_WBASE] = cbase(CB_W);
    cb_push_back(CB_OPD, 1);
}

// Feed one spatial 3x3 slice (9 taps) at temporal index `it` (with `it < 0` -> zero tiles!)
// Reads ONE dy row (34 pixels <= 43.5 KB <= 96 KB even for C=640!) at a time!
template <typename Acc>
LW_HOT void feed_spatial_3x3_fast_slice(
    const Acc& acc_in, int32_t it,
    uint32_t hin, uint32_t win, uint32_t oy0, uint32_t ox0,
    uint32_t c_in_t, uint32_t pix_in_bytes, uint32_t scr_base) {
    const uint32_t row_u64 = pix_in_bytes >> 3;
    if (it < 0) {
        zero_u64(scr_base, 32 * row_u64);
        for (uint32_t tap = 0; tap < 9; ++tap) {
            cb_reserve_back(CB_IN0, c_in_t);
            pack_rm_to_tiles(scr_base, get_write_ptr(CB_IN0), c_in_t, row_u64);
            cb_push_back(CB_IN0, c_in_t);
        }
        return;
    }
    const uint32_t frame_base = (uint32_t)it * hin * win;
    for (int32_t dy = 0; dy < 3; ++dy) {
        const int32_t iy = (int32_t)oy0 + dy - 1;
        if (iy < 0 || iy >= (int32_t)hin) {
            zero_u64(scr_base, 34 * row_u64);
        } else {
            const uint32_t row_p = frame_base + (uint32_t)iy * win;
            for (uint32_t j = 0; j < 34; ++j) {
                const int32_t ix = (int32_t)ox0 + (int32_t)j - 1;
                if (ix >= 0 && ix < (int32_t)win) {
                    noc_async_read_page(row_p + (uint32_t)ix, acc_in, scr_base + j * pix_in_bytes);
                } else {
                    zero_u64(scr_base + j * pix_in_bytes, row_u64);
                }
            }
            noc_async_read_barrier();
        }
        for (uint32_t dx = 0; dx < 3; ++dx) {
            cb_reserve_back(CB_IN0, c_in_t);
            pack_rm_to_tiles(scr_base + dx * pix_in_bytes, get_write_ptr(CB_IN0), c_in_t, row_u64);
            cb_push_back(CB_IN0, c_in_t);
        }
    }
}

LW_HOT void run_conv(const VaeOp& op, uint32_t lin) {
    const uint32_t mode = op.flags & CF_MODE_MASK;
    const bool add_res = (op.flags & CF_ADD_RES) != 0;
    const bool has_bias = (op.flags & CF_NO_BIAS) == 0;
    const bool in_tile = (op.flags & CF_IN_TILE) != 0;
    const bool out_tile = (op.flags & CF_OUT_TILE) != 0;
    const bool per_frame_tile = in_tile || out_tile;  // MidAttn QKV / Proj use 13 padded tiles per frame!

    const uint32_t n_taps = (mode == CF_3X3X3) ? 27 : ((mode == CF_1X1) ? 1 : ((mode == CF_TIME_S2) ? 3 : 9));
    const uint32_t n_cg = op.c_out_t / op.c_blk;
    const uint32_t frame_out_pix = op.h_out * op.w_out;
    const uint32_t frame_in_pix = op.h_in * op.w_in;
    const uint32_t total_out_pix = (mode == CF_TIME_S2) ? ((op.t_out - 1) * frame_out_pix) : (op.t_out * frame_out_pix);

    // For CF_TIME_S2, copy frame 0 directly (out[0] = in[0]) striped across all 110 cores BEFORE TRISC conv!
    if (mode == CF_TIME_S2) {
        const uint32_t pix_bytes = op.c_out_t * 64;
        const auto acc_s = dram(C_BUF0 + op.src_buf, pix_bytes);
        const auto acc_d = dram(C_BUF0 + op.dst_buf, pix_bytes);
        const uint32_t l1 = cbase(CB_SCR);
        for (uint32_t p = lin; p < frame_out_pix; p += NCORES) {
            noc_async_read_page(p, acc_s, l1);
            noc_async_read_barrier();
            noc_async_write_page(p, acc_d, l1);
            noc_async_write_barrier();
        }
    }

    const uint32_t n_mt_per_frame = ceil_div(frame_out_pix, 32);
    const uint32_t n_mt = per_frame_tile ? (op.t_out * n_mt_per_frame) : ceil_div(total_out_pix, 32);

    const uint32_t cg = lin % n_cg;
    const uint32_t rank = lin / n_cg;
    const uint32_t stride = (NCORES + n_cg - 1 - cg) / n_cg;
    uint32_t nwork = 0;
    for (uint32_t mt = rank; mt < n_mt; mt += stride) ++nwork;

    push_opd(OP_CONV, op.flags, op.c_in_t, op.c_blk, n_taps, nwork, 0, 0);
    if (nwork == 0) return;

    const bool is_w8 = (op.flags & CF_W8) != 0;
    const uint32_t wcb = is_w8 ? CB_W8 : CB_W;
    const uint32_t wt_bytes = is_w8 ? T8 : T16;
    const uint32_t w_arena_arg = is_w8 ? C_WARENA8 : C_WARENA;
    const uint32_t w_tiles_cg = n_taps * op.c_in_t * op.c_blk;
    const uint32_t w_bytes_cg = w_tiles_cg * wt_bytes;
    cb_point(wcb, cbase(CB_W), w_tiles_cg, wt_bytes);
    cb_point(CB_IN0, cbase(CB_IN0), 2 * op.c_in_t, T16);
    if (has_bias) cb_point(CB_BIAS, cbase(CB_BIAS), op.c_blk, T16);
    if (add_res) cb_point(CB_RES, cbase(CB_RES), op.c_blk, T16);

    cb_reserve_back(wcb, w_tiles_cg);
    rd_bank(w_arena_arg, op.w_off, cg, w_bytes_cg, get_write_ptr(wcb));

    const uint32_t c0_t = cg * op.c_blk;
    if (has_bias) {
        cb_reserve_back(CB_BIAS, op.c_blk);
        const uint32_t b_l1 = get_write_ptr(CB_BIAS);
        for (uint32_t j = 0; j < op.c_blk; ++j) {
            rdp(C_VEC, T16, op.vec_off + c0_t + j, b_l1 + j * T16);
        }
    }
    noc_async_read_barrier();
    cb_push_back(wcb, w_tiles_cg);
    if (has_bias) cb_push_back(CB_BIAS, op.c_blk);

    const uint32_t src_arg = C_BUF0 + op.src_buf;
    const uint32_t res_arg = C_BUF0 + op.res_buf;
    const uint32_t pix_in_bytes = op.c_in_t * 64;
    const uint32_t pix_out_bytes = op.c_out_t * 64;
    const uint32_t row_u64 = pix_in_bytes >> 3;
    const uint32_t scr_base = cbase(CB_SCR);
    const auto acc_in = dram(src_arg, pix_in_bytes);

    for (uint32_t mt = rank; mt < n_mt; mt += stride) {
        if (in_tile) {
            // 1x1 conv reading directly from per-frame TILE_LAYOUT [t_out * n_mt_per_frame, c_in_t]
            cb_reserve_back(CB_IN0, op.c_in_t);
            const uint32_t dst = get_write_ptr(CB_IN0);
            for (uint32_t k = 0; k < op.c_in_t; ++k) {
                rdp(src_arg, T16, mt * op.c_in_t + k, dst + k * T16);
            }
            noc_async_read_barrier();
            cb_push_back(CB_IN0, op.c_in_t);
        } else if (mode == CF_1X1) {
            if (per_frame_tile) {
                const uint32_t f = mt / n_mt_per_frame;
                const uint32_t lmt = mt - f * n_mt_per_frame;
                rd_frame_pixels_rm(src_arg, pix_in_bytes, f, frame_in_pix, lmt * 32, scr_base);
            } else {
                rd_pixels_rm(src_arg, pix_in_bytes, mt * 32, 32, op.t_in * frame_in_pix, scr_base);
            }
            noc_async_read_barrier();
            cb_reserve_back(CB_IN0, op.c_in_t);
            pack_rm_to_tiles(scr_base, get_write_ptr(CB_IN0), op.c_in_t, row_u64);
            cb_push_back(CB_IN0, op.c_in_t);
        } else if (mode == CF_TIME_S2) {
            // mt indexes over frames ot = 1 .. t_out-1 (pixel offset p_rel = mt*32)
            // For each output pixel p_rel: k = p_rel / frame_out_pix (0..t_out-2 -> ot = k + 1), sp = p_rel % frame_out_pix
            // 3 temporal taps: it = 2*k + dt (dt = 0, 1, 2) -> input pixel = (2*k + dt)*frame_in_pix + sp!
            const uint32_t p0 = mt * 32;
            uint32_t k_arr[32], sp_arr[32];
            uint32_t ck = p0 / frame_out_pix;
            uint32_t csp = p0 - ck * frame_out_pix;
            for (uint32_t i = 0; i < 32; ++i) {
                k_arr[i] = ck;
                sp_arr[i] = csp;
                if (++csp == frame_out_pix) {
                    csp = 0;
                    ++ck;
                }
            }
            for (uint32_t dt = 0; dt < 3; ++dt) {
                uint32_t dst = scr_base;
                for (uint32_t i = 0; i < 32; ++i) {
                    if (p0 + i < total_out_pix) {
                        const uint32_t it = 2 * k_arr[i] + dt;
                        noc_async_read_page(it * frame_in_pix + sp_arr[i], acc_in, dst);
                    } else {
                        zero_u64(dst, row_u64);
                    }
                    dst += pix_in_bytes;
                }
                noc_async_read_barrier();
                cb_reserve_back(CB_IN0, op.c_in_t);
                pack_rm_to_tiles(scr_base, get_write_ptr(CB_IN0), op.c_in_t, row_u64);
                cb_push_back(CB_IN0, op.c_in_t);
            }
        } else {
            // Spatial 3x3 (CF_3X3X3, CF_3X3_TSLICE, or CF_3X3_S2)
            const uint32_t p0 = mt * 32;
            const uint32_t ot0 = p0 / frame_out_pix;
            const uint32_t rem0 = p0 - ot0 * frame_out_pix;
            const uint32_t oy0 = rem0 / op.w_out;
            const uint32_t ox0 = rem0 - oy0 * op.w_out;
            const bool same_row = (ox0 + 32 <= op.w_out) && (34 * pix_in_bytes <= BRISC_SCR_OFF);

            if (mode == CF_3X3X3 && same_row) {
                for (int32_t dt = 0; dt < 3; ++dt) {
                    feed_spatial_3x3_fast_slice(
                        acc_in, (int32_t)ot0 + dt - 2, op.h_in, op.w_in, oy0, ox0,
                        op.c_in_t, pix_in_bytes, scr_base);
                }
            } else if (mode == CF_3X3_TSLICE && same_row) {
                feed_spatial_3x3_fast_slice(
                    acc_in, (int32_t)ot0 + op.t_shift, op.h_in, op.w_in, oy0, ox0,
                    op.c_in_t, pix_in_bytes, scr_base);
            } else {
                // General multi-row / stride-2 path: precompute 32 (ot, oy, ox) ONCE
                uint32_t ots[32], oys[32], oxs[32];
                uint32_t ct = ot0, cy = oy0, cx = ox0;
                for (uint32_t i = 0; i < 32; ++i) {
                    ots[i] = ct;
                    oys[i] = cy;
                    oxs[i] = cx;
                    if (++cx == op.w_out) {
                        cx = 0;
                        if (++cy == op.h_out) {
                            cy = 0;
                            ++ct;
                        }
                    }
                }
                const int32_t st = (mode == CF_3X3_S2) ? 2 : 1;
                const int32_t pd = (mode == CF_3X3_S2) ? 0 : 1;
                const int32_t hin = (int32_t)op.h_in;
                const int32_t win = (int32_t)op.w_in;
                const uint32_t n_dt = (mode == CF_3X3X3) ? 3 : 1;
                const int32_t dt_base = (mode == CF_3X3X3) ? -2 : ((mode == CF_3X3_TSLICE) ? op.t_shift : 0);

                for (uint32_t dt = 0; dt < n_dt; ++dt) {
                    const int32_t t_off = dt_base + (int32_t)dt;
                    for (int32_t dy = 0; dy < 3; ++dy) {
                        for (int32_t dx = 0; dx < 3; ++dx) {
                            uint32_t dst = scr_base;
                            for (uint32_t i = 0; i < 32; ++i) {
                                const uint32_t p = p0 + i;
                                if (p < total_out_pix) {
                                    const int32_t it = (int32_t)ots[i] + t_off;
                                    const int32_t iy = (int32_t)oys[i] * st + dy - pd;
                                    const int32_t ix = (int32_t)oxs[i] * st + dx - pd;
                                    if (it >= 0 && it < (int32_t)op.t_in && iy >= 0 && iy < hin && ix >= 0 && ix < win) {
                                        noc_async_read_page(
                                            (uint32_t)it * frame_in_pix + (uint32_t)iy * op.w_in + (uint32_t)ix,
                                            acc_in, dst);
                                    } else {
                                        zero_u64(dst, row_u64);
                                    }
                                } else {
                                    zero_u64(dst, row_u64);
                                }
                                dst += pix_in_bytes;
                            }
                            noc_async_read_barrier();
                            cb_reserve_back(CB_IN0, op.c_in_t);
                            pack_rm_to_tiles(scr_base, get_write_ptr(CB_IN0), op.c_in_t, row_u64);
                            cb_push_back(CB_IN0, op.c_in_t);
                        }
                    }
                }
            }
        }

        if (add_res) {
            cb_reserve_back(CB_RES, op.c_blk);
            if (per_frame_tile) {
                const uint32_t f = mt / n_mt_per_frame;
                const uint32_t lmt = mt - f * n_mt_per_frame;
                rd_frame_res_tiles(res_arg, pix_out_bytes, c0_t, op.c_blk, f, frame_out_pix, lmt * 32, scr_base, get_write_ptr(CB_RES));
            } else {
                const uint32_t p_res = (mode == CF_TIME_S2) ? (frame_out_pix + mt * 32) : (mt * 32);
                rd_res_tiles(res_arg, pix_out_bytes, c0_t, op.c_blk, p_res, op.t_out * frame_out_pix, scr_base, get_write_ptr(CB_RES));
            }
            cb_push_back(CB_RES, op.c_blk);
        }
    }
}

LW_HOT void run_rms(const VaeOp& op, uint32_t lin) {
    const uint32_t total_pix = op.t_in * op.h_in * op.w_in;
    const uint32_t n_mt = ceil_div(total_pix, 32);
    uint32_t nwork = 0;
    for (uint32_t mt = lin; mt < n_mt; mt += NCORES) ++nwork;

    push_opd(OP_RMS, op.flags, op.c_in_t, 0, 0, nwork, op.inv_c, op.eps);
    if (nwork == 0) return;

    cb_point(CB_GAM, cbase(CB_GAM), op.c_in_t, T16);
    cb_point(CB_IN0, cbase(CB_IN0), 2 * op.c_in_t, T16);
    cb_reserve_back(CB_GAM, op.c_in_t);
    const uint32_t g_l1 = get_write_ptr(CB_GAM);
    for (uint32_t k = 0; k < op.c_in_t; ++k) {
        rdp(C_VEC, T16, op.vec_off + k, g_l1 + k * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_GAM, op.c_in_t);

    const uint32_t src_arg = C_BUF0 + op.src_buf;
    const uint32_t pix_bytes = op.c_in_t * 64;
    const uint32_t scr_base = cbase(CB_SCR);

    for (uint32_t mt = lin; mt < n_mt; mt += NCORES) {
        rd_pixels_rm(src_arg, pix_bytes, mt * 32, 32, total_pix, scr_base);
        noc_async_read_barrier();
        cb_reserve_back(CB_IN0, op.c_in_t);
        pack_rm_to_tiles(scr_base, get_write_ptr(CB_IN0), op.c_in_t, pix_bytes >> 3);
        cb_push_back(CB_IN0, op.c_in_t);
    }
}

FORCE_INLINE float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}
FORCE_INLINE uint16_t f32_to_bf16(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + rounding) >> 16);
}

LW_HOT void run_avgdown(const VaeOp& op, uint32_t lin) {
    push_opd(OP_AVGDOWN, 0, 0, 0, 0, 0, 0, 0);
    const uint32_t ft = op.aux0;   // 1 or 2
    const uint32_t fs = op.inv_c;  // 1 or 2
    const uint32_t cin = op.c_in_t * 32;
    const uint32_t cout = op.c_out_t * 32;
    const uint32_t cin_bytes = cin * 2;
    const uint32_t cout_bytes = cout * 2;
    const uint32_t frame_in = op.h_in * op.w_in;
    const uint32_t frame_out = op.h_out * op.w_out;
    const uint32_t total_out = op.t_out * frame_out;
    const auto acc_x = dram(C_BUF0 + op.res_buf, cin_bytes);
    const auto acc_m = dram(C_BUF0 + op.src_buf, cout_bytes);
    const auto acc_d = dram(C_BUF0 + op.dst_buf, cout_bytes);

    // Scratch in NCRISC 96 KB CB_SCR:
    //   p0..p7: up to 8 input pixels (2 frames x 2x2) of cin_bytes (<= 8 * 640 = 5120 B)
    const uint32_t buf_p0 = cbase(CB_SCR);
    const uint32_t buf_m = buf_p0 + 8 * 2048;
    const uint32_t buf_o = buf_m + 2048;

    for (uint32_t p = lin; p < total_out; p += NCORES) {
        const uint32_t ot = p / frame_out;
        const uint32_t rem = p - ot * frame_out;
        const uint32_t oy = rem / op.w_out;
        const uint32_t ox = rem - oy * op.w_out;
        noc_async_read_page(p, acc_m, buf_m);
        if (fs == 1) {
            noc_async_read_page(p, acc_x, buf_p0);
            noc_async_read_barrier();
            const uint16_t* px = reinterpret_cast<const uint16_t*>(buf_p0);
            const uint16_t* pm = reinterpret_cast<const uint16_t*>(buf_m);
            uint16_t* po = reinterpret_cast<uint16_t*>(buf_o);
            for (uint32_t c = 0; c < cout; ++c) {
                po[c] = f32_to_bf16(bf16_to_f32(pm[c]) + bf16_to_f32(px[c]));
            }
        } else {
            const uint32_t y0 = 2 * oy, x0 = 2 * ox;
            if (ft == 1) {
                const uint32_t fb = ot * frame_in;
                noc_async_read_page(fb + y0 * op.w_in + x0, acc_x, buf_p0 + 0 * cin_bytes);
                noc_async_read_page(fb + y0 * op.w_in + x0 + 1, acc_x, buf_p0 + 1 * cin_bytes);
                noc_async_read_page(fb + (y0 + 1) * op.w_in + x0, acc_x, buf_p0 + 2 * cin_bytes);
                noc_async_read_page(fb + (y0 + 1) * op.w_in + x0 + 1, acc_x, buf_p0 + 3 * cin_bytes);
                noc_async_read_barrier();
                const uint16_t* p0 = reinterpret_cast<const uint16_t*>(buf_p0 + 0 * cin_bytes);
                const uint16_t* p1 = reinterpret_cast<const uint16_t*>(buf_p0 + 1 * cin_bytes);
                const uint16_t* p2 = reinterpret_cast<const uint16_t*>(buf_p0 + 2 * cin_bytes);
                const uint16_t* p3 = reinterpret_cast<const uint16_t*>(buf_p0 + 3 * cin_bytes);
                const uint16_t* pm = reinterpret_cast<const uint16_t*>(buf_m);
                uint16_t* po = reinterpret_cast<uint16_t*>(buf_o);
                for (uint32_t c = 0; c < cin; ++c) {
                    float avg = 0.25f * (bf16_to_f32(p0[c]) + bf16_to_f32(p1[c]) + bf16_to_f32(p2[c]) + bf16_to_f32(p3[c]));
                    po[c] = f32_to_bf16(bf16_to_f32(pm[c]) + avg);
                }
            } else if (ot == 0) {
                // ft == 2, ot == 0: even channels add 0, odd channels add 2x2 avg of frame 0!
                noc_async_read_page(y0 * op.w_in + x0, acc_x, buf_p0 + 0 * cin_bytes);
                noc_async_read_page(y0 * op.w_in + x0 + 1, acc_x, buf_p0 + 1 * cin_bytes);
                noc_async_read_page((y0 + 1) * op.w_in + x0, acc_x, buf_p0 + 2 * cin_bytes);
                noc_async_read_page((y0 + 1) * op.w_in + x0 + 1, acc_x, buf_p0 + 3 * cin_bytes);
                noc_async_read_barrier();
                const uint16_t* p0 = reinterpret_cast<const uint16_t*>(buf_p0 + 0 * cin_bytes);
                const uint16_t* p1 = reinterpret_cast<const uint16_t*>(buf_p0 + 1 * cin_bytes);
                const uint16_t* p2 = reinterpret_cast<const uint16_t*>(buf_p0 + 2 * cin_bytes);
                const uint16_t* p3 = reinterpret_cast<const uint16_t*>(buf_p0 + 3 * cin_bytes);
                const uint16_t* pm = reinterpret_cast<const uint16_t*>(buf_m);
                uint16_t* po = reinterpret_cast<uint16_t*>(buf_o);
                for (uint32_t c = 0; c < cin; ++c) {
                    float avg = 0.25f * (bf16_to_f32(p0[c]) + bf16_to_f32(p1[c]) + bf16_to_f32(p2[c]) + bf16_to_f32(p3[c]));
                    po[2 * c] = pm[2 * c];
                    po[2 * c + 1] = f32_to_bf16(bf16_to_f32(pm[2 * c + 1]) + avg);
                }
            } else {
                // ft == 2, ot >= 1: even channels add avg2x2(frame 2*ot-1), odd channels add avg2x2(frame 2*ot)!
                const uint32_t fb_a = (2 * ot - 1) * frame_in;
                const uint32_t fb_b = (2 * ot) * frame_in;
                noc_async_read_page(fb_a + y0 * op.w_in + x0, acc_x, buf_p0 + 0 * cin_bytes);
                noc_async_read_page(fb_a + y0 * op.w_in + x0 + 1, acc_x, buf_p0 + 1 * cin_bytes);
                noc_async_read_page(fb_a + (y0 + 1) * op.w_in + x0, acc_x, buf_p0 + 2 * cin_bytes);
                noc_async_read_page(fb_a + (y0 + 1) * op.w_in + x0 + 1, acc_x, buf_p0 + 3 * cin_bytes);
                noc_async_read_page(fb_b + y0 * op.w_in + x0, acc_x, buf_p0 + 4 * cin_bytes);
                noc_async_read_page(fb_b + y0 * op.w_in + x0 + 1, acc_x, buf_p0 + 5 * cin_bytes);
                noc_async_read_page(fb_b + (y0 + 1) * op.w_in + x0, acc_x, buf_p0 + 6 * cin_bytes);
                noc_async_read_page(fb_b + (y0 + 1) * op.w_in + x0 + 1, acc_x, buf_p0 + 7 * cin_bytes);
                noc_async_read_barrier();
                const uint16_t* a0 = reinterpret_cast<const uint16_t*>(buf_p0 + 0 * cin_bytes);
                const uint16_t* a1 = reinterpret_cast<const uint16_t*>(buf_p0 + 1 * cin_bytes);
                const uint16_t* a2 = reinterpret_cast<const uint16_t*>(buf_p0 + 2 * cin_bytes);
                const uint16_t* a3 = reinterpret_cast<const uint16_t*>(buf_p0 + 3 * cin_bytes);
                const uint16_t* b0 = reinterpret_cast<const uint16_t*>(buf_p0 + 4 * cin_bytes);
                const uint16_t* b1 = reinterpret_cast<const uint16_t*>(buf_p0 + 5 * cin_bytes);
                const uint16_t* b2 = reinterpret_cast<const uint16_t*>(buf_p0 + 6 * cin_bytes);
                const uint16_t* b3 = reinterpret_cast<const uint16_t*>(buf_p0 + 7 * cin_bytes);
                const uint16_t* pm = reinterpret_cast<const uint16_t*>(buf_m);
                uint16_t* po = reinterpret_cast<uint16_t*>(buf_o);
                for (uint32_t c = 0; c < cin; ++c) {
                    float avga = 0.25f * (bf16_to_f32(a0[c]) + bf16_to_f32(a1[c]) + bf16_to_f32(a2[c]) + bf16_to_f32(a3[c]));
                    float avgb = 0.25f * (bf16_to_f32(b0[c]) + bf16_to_f32(b1[c]) + bf16_to_f32(b2[c]) + bf16_to_f32(b3[c]));
                    po[2 * c] = f32_to_bf16(bf16_to_f32(pm[2 * c]) + avga);
                    po[2 * c + 1] = f32_to_bf16(bf16_to_f32(pm[2 * c + 1]) + avgb);
                }
            }
        }
        noc_async_write_page(p, acc_d, buf_o);
        noc_async_write_barrier();
    }
}

LW_HOT void run_mid_attn(const VaeOp& op, uint32_t lin) {
    // 4 frames x 13 Q-row tiles = 52 parallel work items across cores 0..51!
    const uint32_t nwork = (lin < 52) ? 1 : 0;
    push_opd(OP_MID_ATTN, 0, 20, 13, 0, nwork, 0, 0);
    if (nwork == 0) return;

    const uint32_t f = lin / 13;
    const uint32_t rq = lin - f * 13;
    const uint32_t f_row_base = f * 13;

    const uint32_t wb = cbase(CB_W);
    cb_point(CB_Q, wb + MA_Q, 20, T16);
    cb_point(CB_K, wb + MA_K, 20, T16);
    cb_point(CB_V, wb + MA_V, 260, T16);
    cb_point(CB_MSK, wb + MA_MSK, 1, T16);

    const uint32_t qkv_arg = C_BUF0 + op.src_buf;
    cb_reserve_back(CB_Q, 20);
    cb_reserve_back(CB_MSK, 1);
    const uint32_t q_l1 = get_write_ptr(CB_Q);
    for (uint32_t d = 0; d < 20; ++d) {
        rdp(qkv_arg, T16, (f_row_base + rq) * 60 + d, q_l1 + d * T16);
    }
    rdp(C_MSK, T16, 0, get_write_ptr(CB_MSK));
    noc_async_read_barrier();
    cb_push_back(CB_Q, 20);
    cb_push_back(CB_MSK, 1);

    for (uint32_t kt = 0; kt < 13; ++kt) {
        cb_reserve_back(CB_K, 20);
        const uint32_t k_l1 = get_write_ptr(CB_K);
        for (uint32_t d = 0; d < 20; ++d) {
            rdp(qkv_arg, T16, (f_row_base + kt) * 60 + 20 + d, k_l1 + d * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_K, 20);
    }

    cb_reserve_back(CB_V, 260);
    const uint32_t v_l1 = get_write_ptr(CB_V);
    for (uint32_t kt = 0; kt < 13; ++kt) {
        for (uint32_t d = 0; d < 20; ++d) {
            rdp(qkv_arg, T16, (f_row_base + kt) * 60 + 40 + d, v_l1 + (kt * 20 + d) * T16);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_V, 260);
}

LW_HOT void run_patch4(const VaeOp& op, uint32_t lin) {
    // Fused 2x2 patchify of [4, 14, 28, 96] -> [392, 384] (13 M-tiles) x [384, 3072] (96 N-tiles, c_blk=4 -> 24 cgs)
    // Assign cg = lin % 24, stripe mt in 0..12 across cores sharing cg -> weights read ONCE per core!
    const uint32_t n_cg = 24;
    const uint32_t n_mt = 13;
    const uint32_t cg = lin % n_cg;
    const uint32_t rank = lin / n_cg;
    const uint32_t stride = (NCORES + n_cg - 1 - cg) / n_cg;
    uint32_t nwork = 0;
    for (uint32_t mt = rank; mt < n_mt; mt += stride) ++nwork;

    push_opd(OP_PATCH4, op.flags, 12, 4, 1, nwork, 0, 0);
    if (nwork == 0) return;

    const uint32_t c0_t = cg * 4;
    cb_point(CB_W, cbase(CB_W), 48, T16);
    cb_point(CB_IN0, cbase(CB_IN0), 24, T16);
    cb_point(CB_BIAS, cbase(CB_BIAS), 4, T16);
    cb_reserve_back(CB_W, 48);
    rd_bank(C_WARENA, op.w_off, cg, 48 * T16, get_write_ptr(CB_W));
    cb_reserve_back(CB_BIAS, 4);
    const uint32_t b_l1 = get_write_ptr(CB_BIAS);
    for (uint32_t j = 0; j < 4; ++j) {
        rdp(C_VEC, T16, op.vec_off + c0_t + j, b_l1 + j * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_W, 48);
    cb_push_back(CB_BIAS, 4);

    const uint32_t src_arg = C_BUF0 + op.src_buf;
    const uint32_t p96_bytes = 96 * 2;
    const uint32_t p384_bytes = 384 * 2;
    const auto acc_in = dram(src_arg, p96_bytes);
    const uint32_t scr_base = cbase(CB_SCR);

    for (uint32_t mt = rank; mt < n_mt; mt += stride) {
        uint32_t dst = scr_base;
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t tok = mt * 32 + i;
            if (tok < 392) {
                const uint32_t f = tok / 98;
                const uint32_t loc = tok - f * 98;
                const uint32_t ph = loc / 14;
                const uint32_t pw = loc - ph * 14;
                const uint32_t y0 = 2 * ph, x0 = 2 * pw;
                const uint32_t fbase = f * 392;  // 14 * 28 = 392 pixels/frame!
                noc_async_read_page(fbase + y0 * 28 + x0, acc_in, dst + 0 * p96_bytes);
                noc_async_read_page(fbase + y0 * 28 + x0 + 1, acc_in, dst + 1 * p96_bytes);
                noc_async_read_page(fbase + (y0 + 1) * 28 + x0, acc_in, dst + 2 * p96_bytes);
                noc_async_read_page(fbase + (y0 + 1) * 28 + x0 + 1, acc_in, dst + 3 * p96_bytes);
            } else {
                zero_u64(dst, p384_bytes >> 3);
            }
            dst += p384_bytes;
        }
        noc_async_read_barrier();
        cb_reserve_back(CB_IN0, 12);
        pack_rm_to_tiles(scr_base, get_write_ptr(CB_IN0), 12, p384_bytes >> 3);
        cb_push_back(CB_IN0, 12);
    }
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    const uint32_t lin = rta(R_LIN);

    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    cb_reserve_back(CB_CONST, CST_N);
    for (uint32_t i = 0; i < CST_N; ++i) {
        rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    }

    const uint32_t optab_l1 = cbase(CB_SYNC) + OPTAB_OFF;
    const auto acc_op = dram(C_OPTAB, sizeof(VaeOp));
    for (uint32_t i = 0; i < NOPS; ++i) {
        noc_async_read_page(i, acc_op, optab_l1 + i * sizeof(VaeOp));
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, CST_N);

    *s_ptr(S_NCDONE) = 1;
    asm volatile("fence" ::: "memory");

    const VaeOp* ops = reinterpret_cast<const VaeOp*>(optab_l1);
    for (uint32_t oi = 0; oi < NOPS; ++oi) {
        const VaeOp op = ops[oi];
        switch (op.kind) {
            case OP_CONV: run_conv(op, lin); break;
            case OP_RMS: run_rms(op, lin); break;
            case OP_AVGDOWN: run_avgdown(op, lin); break;
            case OP_MID_ATTN: run_mid_attn(op, lin); break;
            case OP_PATCH4: run_patch4(op, lin); break;
            default: break;
        }
        *s_ptr(S_NCDONE) = oi + 2;
        asm volatile("fence" ::: "memory");
        wait_ge(S_BRDONE, oi + 1);
    }
    push_opd(OP_DONE, 0, 0, 0, 0, 0, 0, 0);
}
