// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (FASTWAM_VAE_ENC) NCRISC (NoC 0):
//   - Loads VaeOp[NOPS] table into L1 CB_SYNC + OPTAB_OFF
//   - Executes OP_CONV (cg-resident L1 weights + fast row-span cache + face-pack), OP_RMS,
//     OP_AVGDOWN (exact T=1 AvgDown3D + add), OP_MID_ATTN (392-tok 1-head SDPA), OP_PATCH.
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
FW_NOINL void rd_bank(uint32_t arena_arg, uint32_t reg_off, uint32_t item, uint32_t item_bytes, uint32_t l1) {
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

// Fast face-pack: row-major [32, c_t * 32] bf16 -> c_t standard 32x32 bf16 tiles in L1.
// Each row r in [0..31], col tile ct in [0..c_t-1]:
//   face (r>=16?2:0) row (r&15) = cols [ct*32 .. ct*32+15] (32 B = 4 uint64_t)
//   face (r>=16?3:1) row (r&15) = cols [ct*32+16 .. ct*32+31] (32 B = 4 uint64_t)
FW_HOT void pack_rm_to_tiles(uint32_t src_rm, uint32_t dst_tiles, uint32_t c_t, uint32_t row_stride_u64) {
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

// Read row-major [32, c_t*32] slice (at col offset c0_t tiles) from DRAM buffer `buf_arg`
// stored as ROW_MAJOR pages of `total_c_bytes` per pixel (1 pixel = 1 page!).
// Wait: DRAM interleaved ROW_MAJOR with page = `pix_bytes` puts pixel `p` on page `p`!
// Reading 32 pixels for `mt`: pages `mt*32 .. mt*32+31` (clamped to `h*w`).
FW_NOINL void rd_pixels_rm(uint32_t buf_arg, uint32_t pix_bytes, uint32_t p0, uint32_t n_pix, uint32_t total_pix, uint32_t l1) {
    const auto acc = dram(buf_arg, pix_bytes);
    uint32_t dst = l1;
    for (uint32_t i = 0; i < n_pix; ++i) {
        const uint32_t p = p0 + i;
        if (p < total_pix) {
            noc_async_read_page(p, acc, dst);
        } else {
            uint64_t* z = reinterpret_cast<uint64_t*>(dst);
            for (uint32_t q = 0; q < (pix_bytes >> 3); ++q) z[q] = 0;
        }
        dst += pix_bytes;
    }
}

// Read 1 row of 32 output pixels' residual slice [c0_t*32 .. (c0_t+c_blk)*32] from full ROW_MAJOR buffer
FW_NOINL void rd_res_tiles(
    uint32_t buf_arg, uint32_t full_pix_bytes, uint32_t c0_t, uint32_t c_blk,
    uint32_t mt, uint32_t total_pix, uint32_t scr_l1, uint32_t dst_tiles) {
    const uint32_t slice_bytes = c_blk * 64;  // c_blk * 32 bf16 = c_blk * 64 B
    const uint32_t byte_off = c0_t * 64;
    const auto acc = dram(buf_arg, full_pix_bytes);
    uint32_t dst = scr_l1;
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t p = mt * 32 + i;
        if (p < total_pix) {
            noc_async_read(acc.get_noc_addr(p, byte_off), dst, slice_bytes);
        } else {
            uint64_t* z = reinterpret_cast<uint64_t*>(dst);
            for (uint32_t q = 0; q < (slice_bytes >> 3); ++q) z[q] = 0;
        }
        dst += slice_bytes;
    }
    noc_async_read_barrier();
    pack_rm_to_tiles(scr_l1, dst_tiles, c_blk, slice_bytes >> 3);
}

FW_OS void push_opd(uint32_t kind, uint32_t flags, uint32_t cin_t, uint32_t cblk, uint32_t ntaps, uint32_t nwork, uint32_t invc, uint32_t eps) {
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

FW_HOT void run_conv(const VaeOp& op, uint32_t lin) {
    const uint32_t mode = op.flags & CF_MODE_MASK;
    const bool add_res = (op.flags & CF_ADD_RES) != 0;
    const bool in_tile = (op.flags & CF_IN_TILE) != 0;
    const uint32_t n_taps = (mode == CF_1X1) ? 1 : 9;
    const uint32_t n_cg = op.c_out_t / op.c_blk;
    const uint32_t total_out_pix = op.h_out * op.w_out;
    const uint32_t n_mt = ceil_div(total_out_pix, 32);

    // Assign core `lin` to channel group `cg = lin % n_cg` and stripe `mt` across cores sharing `cg`!
    const uint32_t cg = lin % n_cg;
    const uint32_t rank = lin / n_cg;
    const uint32_t stride = (NCORES + n_cg - 1 - cg) / n_cg;
    uint32_t nwork = 0;
    for (uint32_t mt = rank; mt < n_mt; mt += stride) ++nwork;

    push_opd(OP_CONV, op.flags, op.c_in_t, op.c_blk, n_taps, nwork, 0, 0);
    if (nwork == 0) return;

    // 1) Load cg-resident weights ONCE into CB_W (reset CB pointers to base -> zero wraparound!)
    const uint32_t w_tiles_cg = n_taps * op.c_in_t * op.c_blk;
    const uint32_t w_bytes_cg = w_tiles_cg * T16;
    cb_point(CB_W, cbase(CB_W), w_tiles_cg, T16);
    cb_point(CB_IN0, cbase(CB_IN0), 2 * op.c_in_t, T16);
    cb_point(CB_BIAS, cbase(CB_BIAS), op.c_blk, T16);
    if (add_res) cb_point(CB_RES, cbase(CB_RES), op.c_blk, T16);
    cb_reserve_back(CB_W, w_tiles_cg);
    rd_bank(C_WARENA, op.w_off, cg, w_bytes_cg, get_write_ptr(CB_W));

    // 2) Load cg-resident bias tiles ONCE into CB_BIAS
    const uint32_t c0_t = cg * op.c_blk;
    cb_reserve_back(CB_BIAS, op.c_blk);
    const uint32_t b_l1 = get_write_ptr(CB_BIAS);
    for (uint32_t j = 0; j < op.c_blk; ++j) {
        rdp(C_VEC, T16, op.vec_off + c0_t + j, b_l1 + j * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_W, w_tiles_cg);
    cb_push_back(CB_BIAS, op.c_blk);

    const uint32_t src_arg = C_BUF0 + op.src_buf;
    const uint32_t res_arg = C_BUF0 + op.res_buf;
    const uint32_t pix_in_bytes = op.c_in_t * 64;   // C_in * 2 B
    const uint32_t pix_out_bytes = op.c_out_t * 64; // C_out * 2 B
    const uint32_t scr_base = cbase(CB_SCR);        // 96 KB exclusively owned by NCRISC!
    const auto acc_in = dram(src_arg, pix_in_bytes);

    for (uint32_t mt = rank; mt < n_mt; mt += stride) {
        if (in_tile) {
            // 1x1 conv reading directly from TILE_LAYOUT [n_mt, c_in_t]
            cb_reserve_back(CB_IN0, op.c_in_t);
            const uint32_t dst = get_write_ptr(CB_IN0);
            for (uint32_t k = 0; k < op.c_in_t; ++k) {
                rdp(src_arg, T16, mt * op.c_in_t + k, dst + k * T16);
            }
            noc_async_read_barrier();
            cb_push_back(CB_IN0, op.c_in_t);
        } else if (mode == CF_1X1) {
            rd_pixels_rm(src_arg, pix_in_bytes, mt * 32, 32, op.h_in * op.w_in, scr_base);
            noc_async_read_barrier();
            cb_reserve_back(CB_IN0, op.c_in_t);
            pack_rm_to_tiles(scr_base, get_write_ptr(CB_IN0), op.c_in_t, pix_in_bytes >> 3);
            cb_push_back(CB_IN0, op.c_in_t);
        } else {
            // 3x3 s1p1 (pad=1, stride=1) or 3x3 s2p01 (pad=0 top/left, +1 bottom/right, stride=2)
            const int32_t st = (mode == CF_3X3_S2) ? 2 : 1;
            const int32_t pd = (mode == CF_3X3_S2) ? 0 : 1;
            const int32_t hin = (int32_t)op.h_in;
            const int32_t win = (int32_t)op.w_in;
            const uint32_t wout = op.w_out;
            const uint32_t row_u64 = pix_in_bytes >> 3;
            const uint32_t p0 = mt * 32;
            const uint32_t oy0 = p0 / wout;
            const uint32_t ox0 = p0 - oy0 * wout;

            // Fast path: 3x3 s1p1 with all 32 output pixels on ONE row (100% of 112x224! 34x3 <= 96KB!)
            if (mode == CF_3X3_S1 && ox0 + 32 <= wout && (3 * 34 * pix_in_bytes) <= BRISC_SCR_OFF) {
                const uint32_t row_span_bytes = 34 * pix_in_bytes;
                for (int32_t dy = 0; dy < 3; ++dy) {
                    const int32_t iy = (int32_t)oy0 + dy - 1;
                    uint32_t rdst = scr_base + (uint32_t)dy * row_span_bytes;
                    if (iy < 0 || iy >= hin) {
                        uint64_t* z = reinterpret_cast<uint64_t*>(rdst);
                        for (uint32_t q = 0; q < 34 * row_u64; ++q) z[q] = 0;
                    } else {
                        const uint32_t row_p = (uint32_t)iy * op.w_in;
                        for (uint32_t j = 0; j < 34; ++j) {
                            const int32_t ix = (int32_t)ox0 + (int32_t)j - 1;
                            if (ix >= 0 && ix < win) {
                                noc_async_read_page(row_p + (uint32_t)ix, acc_in, rdst + j * pix_in_bytes);
                            } else {
                                uint64_t* z = reinterpret_cast<uint64_t*>(rdst + j * pix_in_bytes);
                                for (uint32_t q = 0; q < row_u64; ++q) z[q] = 0;
                            }
                        }
                    }
                }
                noc_async_read_barrier();
                for (uint32_t dy = 0; dy < 3; ++dy) {
                    const uint32_t rbase = scr_base + dy * row_span_bytes;
                    for (uint32_t dx = 0; dx < 3; ++dx) {
                        cb_reserve_back(CB_IN0, op.c_in_t);
                        pack_rm_to_tiles(rbase + dx * pix_in_bytes, get_write_ptr(CB_IN0), op.c_in_t, row_u64);
                        cb_push_back(CB_IN0, op.c_in_t);
                    }
                }
            } else {
                // General path (multi-row tile or stride 2): precompute 32 (oy, ox) ONCE (no inner div!)
                uint32_t oys[32], oxs[32];
                uint32_t cy = oy0, cx = ox0;
                for (uint32_t i = 0; i < 32; ++i) {
                    oys[i] = cy;
                    oxs[i] = cx;
                    if (++cx == wout) {
                        cx = 0;
                        ++cy;
                    }
                }
                for (int32_t dy = 0; dy < 3; ++dy) {
                    for (int32_t dx = 0; dx < 3; ++dx) {
                        uint32_t dst = scr_base;
                        for (uint32_t i = 0; i < 32; ++i) {
                            const uint32_t p = p0 + i;
                            if (p < total_out_pix) {
                                const int32_t iy = (int32_t)oys[i] * st + dy - pd;
                                const int32_t ix = (int32_t)oxs[i] * st + dx - pd;
                                if (iy >= 0 && iy < hin && ix >= 0 && ix < win) {
                                    noc_async_read_page((uint32_t)iy * op.w_in + (uint32_t)ix, acc_in, dst);
                                } else {
                                    uint64_t* z = reinterpret_cast<uint64_t*>(dst);
                                    for (uint32_t q = 0; q < row_u64; ++q) z[q] = 0;
                                }
                            } else {
                                uint64_t* z = reinterpret_cast<uint64_t*>(dst);
                                for (uint32_t q = 0; q < row_u64; ++q) z[q] = 0;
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

        if (add_res) {
            cb_reserve_back(CB_RES, op.c_blk);
            rd_res_tiles(res_arg, pix_out_bytes, c0_t, op.c_blk, mt, total_out_pix, scr_base, get_write_ptr(CB_RES));
            cb_push_back(CB_RES, op.c_blk);
        }
    }
}

FW_HOT void run_rms(const VaeOp& op, uint32_t lin) {
    const uint32_t total_pix = op.h_in * op.w_in;
    const uint32_t n_mt = ceil_div(total_pix, 32);
    uint32_t nwork = 0;
    for (uint32_t mt = lin; mt < n_mt; mt += NCORES) ++nwork;

    push_opd(OP_RMS, op.flags, op.c_in_t, 0, 0, nwork, op.inv_c, op.eps);
    if (nwork == 0) return;

    // Load gamma tiles ONCE into CB_GAM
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

// Pure data-movement exact AvgDown3D (T=1) + add to main (bf16 <-> fp32 on NCRISC; <0.15ms across 110 cores!)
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

FW_HOT void run_avgdown(const VaeOp& op, uint32_t lin) {
    push_opd(OP_AVGDOWN, 0, 0, 0, 0, 0, 0, 0);
    const uint32_t ft = op.flags;  // 1 or 2
    const uint32_t fs = op.inv_c;  // 1 or 2
    const uint32_t cin = op.c_in_t * 32;
    const uint32_t cout = op.c_out_t * 32;
    const uint32_t cin_bytes = cin * 2;
    const uint32_t cout_bytes = cout * 2;
    const uint32_t total_out = op.h_out * op.w_out;
    const auto acc_x = dram(C_BUF0 + op.res_buf, cin_bytes);
    const auto acc_m = dram(C_BUF0 + op.src_buf, cout_bytes);
    const auto acc_d = dram(C_BUF0 + op.dst_buf, cout_bytes);

    // Scratch layout in NCRISC's 96 KB CB_SCR:
    //   p0..p3: 4 input pixels of cin_bytes (<= 4 * 1280 = 5120 B)
    //   main:   1 output pixel of cout_bytes (<= 1280 B)
    //   out:    1 output pixel of cout_bytes (<= 1280 B)
    const uint32_t buf_p0 = cbase(CB_SCR);
    const uint32_t buf_m = buf_p0 + 4 * 2048;
    const uint32_t buf_o = buf_m + 2048;

    for (uint32_t p = lin; p < total_out; p += NCORES) {
        const uint32_t oy = p / op.w_out;
        const uint32_t ox = p - oy * op.w_out;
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
            if (ft == 1) {
                for (uint32_t c = 0; c < cin; ++c) {
                    float avg = 0.25f * (bf16_to_f32(p0[c]) + bf16_to_f32(p1[c]) + bf16_to_f32(p2[c]) + bf16_to_f32(p3[c]));
                    po[c] = f32_to_bf16(bf16_to_f32(pm[c]) + avg);
                }
            } else {
                // ft == 2, cout == 2 * cin: even channels add 0, odd channels add 2x2 avg!
                for (uint32_t c = 0; c < cin; ++c) {
                    float avg = 0.25f * (bf16_to_f32(p0[c]) + bf16_to_f32(p1[c]) + bf16_to_f32(p2[c]) + bf16_to_f32(p3[c]));
                    po[2 * c] = pm[2 * c];
                    po[2 * c + 1] = f32_to_bf16(bf16_to_f32(pm[2 * c + 1]) + avg);
                }
            }
        }
        noc_async_write_page(p, acc_d, buf_o);
        noc_async_write_barrier();
    }
}

FW_HOT void run_mid_attn(const VaeOp& op, uint32_t lin) {
    // 13 Q-row tiles (14*28 = 392 tokens), 1 head of dim 640 (20 tiles) -> cores 0..12!
    const uint32_t nwork = (lin < 13) ? 1 : 0;
    push_opd(OP_MID_ATTN, 0, 20, 13, 0, nwork, 0, 0);
    if (nwork == 0) return;

    const uint32_t wb = cbase(CB_W);
    cb_point(CB_Q, wb + MA_Q, 20, T16);
    cb_point(CB_K, wb + MA_K, 20, T16);
    cb_point(CB_V, wb + MA_V, 260, T16);
    cb_point(CB_MSK, wb + MA_MSK, 1, T16);

    const uint32_t qkv_arg = C_BUF0 + op.src_buf;  // TILE_LAYOUT [13*32, 60*32] = [Q(20)|K(20)|V(20)]
    // 1) Read Q row `lin` (20 tiles) + mask tile (1 tile)
    cb_reserve_back(CB_Q, 20);
    cb_reserve_back(CB_MSK, 1);
    const uint32_t q_l1 = get_write_ptr(CB_Q);
    for (uint32_t d = 0; d < 20; ++d) {
        rdp(qkv_arg, T16, lin * 60 + d, q_l1 + d * T16);
    }
    rdp(C_MSK, T16, 0, get_write_ptr(CB_MSK));
    noc_async_read_barrier();
    cb_push_back(CB_Q, 20);
    cb_push_back(CB_MSK, 1);

    // 2) Stream K rows 0..12 (20 tiles each)
    for (uint32_t kt = 0; kt < 13; ++kt) {
        cb_reserve_back(CB_K, 20);
        const uint32_t k_l1 = get_write_ptr(CB_K);
        for (uint32_t d = 0; d < 20; ++d) {
            rdp(qkv_arg, T16, kt * 60 + 20 + d, k_l1 + d * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_K, 20);
    }

    // 3) Read ALL 13 V rows (260 tiles) into CB_V once!
    cb_reserve_back(CB_V, 260);
    const uint32_t v_l1 = get_write_ptr(CB_V);
    for (uint32_t kt = 0; kt < 13; ++kt) {
        for (uint32_t d = 0; d < 20; ++d) {
            rdp(qkv_arg, T16, kt * 60 + 40 + d, v_l1 + (kt * 20 + d) * T16);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_V, 260);
}

FW_HOT void run_patch(const VaeOp& op, uint32_t lin) {
    // Fused 2x2 patchify of [14, 28, 96] -> [98, 384] (4 M-tiles) x [384, 3072] (96 N-tiles, c_blk=4 -> 24 cgs)
    // 4 * 24 = 96 work items across 110 cores (lin < 96 -> mt = lin / 24, cg = lin % 24)!
    const uint32_t nwork = (lin < 96) ? 1 : 0;
    push_opd(OP_PATCH, op.flags, 12, 4, 1, nwork, 0, 0);
    if (nwork == 0) return;

    const uint32_t mt = lin / 24;
    const uint32_t cg = lin % 24;
    const uint32_t c0_t = cg * 4;

    // 1) Load 12 * 4 = 48 weight tiles + 4 bias tiles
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

    // 2) Gather 32 patches (mt*32 .. mt*32+31, valid < 98) of 4 pixels x 96 bf16 (192 B each -> 768 B/patch)
    const uint32_t src_arg = C_BUF0 + op.src_buf;
    const uint32_t p96_bytes = 96 * 2;   // 192 B
    const uint32_t p384_bytes = 384 * 2; // 768 B
    const auto acc_in = dram(src_arg, p96_bytes);
    const uint32_t scr_base = cbase(CB_SCR);
    uint32_t dst = scr_base;
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t tok = mt * 32 + i;
        if (tok < 98) {
            const uint32_t ph = tok / 14;
            const uint32_t pw = tok - ph * 14;
            const uint32_t y0 = 2 * ph, x0 = 2 * pw;
            noc_async_read_page(y0 * 28 + x0, acc_in, dst + 0 * p96_bytes);
            noc_async_read_page(y0 * 28 + x0 + 1, acc_in, dst + 1 * p96_bytes);
            noc_async_read_page((y0 + 1) * 28 + x0, acc_in, dst + 2 * p96_bytes);
            noc_async_read_page((y0 + 1) * 28 + x0 + 1, acc_in, dst + 3 * p96_bytes);
        } else {
            uint64_t* z = reinterpret_cast<uint64_t*>(dst);
            for (uint32_t q = 0; q < (p384_bytes >> 3); ++q) z[q] = 0;
        }
        dst += p384_bytes;
    }
    noc_async_read_barrier();
    cb_reserve_back(CB_IN0, 12);
    pack_rm_to_tiles(scr_base, get_write_ptr(CB_IN0), 12, p384_bytes >> 3);
    cb_push_back(CB_IN0, 12);
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    const uint32_t lin = rta(R_LIN);

    // Wait for BRISC to zero CB_SYNC
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    // Load resident constants (4 tiles)
    cb_reserve_back(CB_CONST, CST_N);
    for (uint32_t i = 0; i < CST_N; ++i) {
        rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    }

    // Load VaeOp table into CB_SYNC + OPTAB_OFF
    const uint32_t optab_l1 = cbase(CB_SYNC) + OPTAB_OFF;
    const auto acc_op = dram(C_OPTAB, sizeof(VaeOp));
    for (uint32_t i = 0; i < NOPS; ++i) {
        noc_async_read_page(i, acc_op, optab_l1 + i * sizeof(VaeOp));
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, CST_N);

    // Signal BRISC that VaeOp table is ready in L1 (S_NCDONE = 1)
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
            case OP_PATCH: run_patch(op, lin); break;
            default: break;
        }
        // Tell BRISC NCRISC is done with op `oi`, wait for global barrier after op `oi`
        *s_ptr(S_NCDONE) = oi + 2;
        asm volatile("fence" ::: "memory");
        wait_ge(S_BRDONE, oi + 1);
    }
    push_opd(OP_DONE, 0, 0, 0, 0, 0, 0, 0);
}
