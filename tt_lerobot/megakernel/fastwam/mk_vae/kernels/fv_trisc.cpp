// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (FASTWAM_VAE_ENC) TRISC:
//   - OP_CONV (3x3 s1p1, 3x3 s2p01, 1x1): ct_dim block matmuls @ HiFi2 on bfp8 + Associative FPU Shift
//     (zero RV32 packing/shifting!) + 4-row rolling ring + exact padding row masks
//   - OP_RMS: 4-tile batched RMSNorm + optional SiLU (4x fewer DST sync stalls!)
//   - OP_AVGDOWN: 100% Pure-FPU 2x2 spatial average + ft=2 channel interleaving + residual add!
//   - OP_MID_ATTN: 14-row x 28-valid-token SDPA with batched softmax (6 tiles/sync) + ct_dim=5 P@V!
//   - OP_PATCH: ct_dim=4 bfp8 linear projection
#include <cstdint>
#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "fv_defs.hpp"

using namespace fw;
using namespace fv;

namespace {

#ifdef FV_CONV_FID
constexpr MathFidelity CONV_FID = static_cast<MathFidelity>(FV_CONV_FID);
#else
constexpr MathFidelity CONV_FID = MathFidelity::HiFi2;
#endif

template <MathFidelity FID>
ALWI void mm_init_f(uint32_t in0, uint32_t in1, uint32_t transpose = 0) {
    reconfig_data_format(in1, in0);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE>(in0, in1, transpose)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose)));
}
template <MathFidelity FID>
ALWI void mm_f(uint32_t in0, uint32_t in1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, t0, t1)));
    MATH((llk_math_matmul<FID, MM_THROTTLE>(dst)));
}

// Block matmul init & step for rt_dim=1, dynamic ct_dim in {1, 2, 3, 4, 5, 6}!
template <MathFidelity FID>
ALWI void mm_blk_init(uint32_t in0, uint32_t in1, uint32_t ct_dim, uint32_t kt_dim = 1) {
    reconfig_data_format(in1, in0);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE>(in0, in1, 0, ct_dim, 1)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0, ct_dim, 1, kt_dim)));
}
template <MathFidelity FID>
ALWI void mm_blk_step(uint32_t in0, uint32_t in1, uint32_t t0, uint32_t t1, uint32_t ct_dim, uint32_t kt_dim = 1) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, t0, t1, ct_dim, 1, kt_dim)));
    MATH((llk_math_matmul<FID, MM_THROTTLE>(0, ct_dim, 1)));
}

ALWI void mul_acc_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi4>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void mul_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}
FW_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
FW_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) { mul_binary_tile_init(); mul_binary_tile(a, b, o); }
FW_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) { add_binary_tile_init(); add_binary_tile(a, b, o); }
FW_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) { sub_binary_tile_init(); sub_binary_tile(a, b, o); }
FW_NOINL void fscale(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); mul_unary_tile(a, bits); }
FW_NOINL void faddc(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); add_unary_tile(a, bits); }
FW_NOINL void frsqrt(uint32_t a) { rsqrt_tile_init(); rsqrt_tile(a); }
FW_NOINL void fexp(uint32_t a) { exp_tile_init<false>(); exp_tile<false>(a); }
FW_NOINL void frecip(uint32_t a) { recip_tile_init(); recip_tile(a); }
FW_NOINL void fsilu(uint32_t a) { silu_tile_init(); silu_tile(a); }
FW_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

struct TOp {
    uint32_t kind, flags, cin_t, cblk, wint, woutt, hin, oy0, nwork, aux0, aux1, A;
};

FW_OS void read_opd(TOp& o) {
    cb_wait_front(CB_OPD, 1);
    uint32_t* f = &o.kind;
    for (uint32_t i = 0; i < OD_N; ++i) {
        f[i] = read_tile_value(CB_OPD, 0, i);
    }
    cb_pop_front(CB_OPD, 1);
}

FW_HOT void run_conv(const TOp& o) {
    if (o.nwork == 0) return;
    const uint32_t mode = o.flags & CF_MODE_MASK;
    const bool add_res = (o.flags & CF_ADD_RES) != 0;
    const uint32_t pad_mask = o.aux0;       // 0 or VC_M16 / VC_M24 / VC_M28
    const uint32_t w_tiles_pad = o.aux1;
    const uint32_t row_tiles = o.wint * o.cin_t;
    const uint32_t out_row_tiles = o.woutt * o.cblk;
    const uint32_t A = o.A;

    cb_point(CB_W, A + CV_W, w_tiles_pad, T8);
    cb_point(CB_IN0, A + CV_IN0, 4 * row_tiles, T16);
    cb_point(CB_BIAS, A + CV_BIAS, o.cblk, T16);
    if (add_res) cb_point(CB_RES, A + CV_RES, 2 * out_row_tiles, T16);
    cb_point(CB_OUT, A + CV_OUT, 2 * out_row_tiles, T16);

    cb_wait_front(CB_W, w_tiles_pad);
    cb_wait_front(CB_BIAS, o.cblk);

    if (mode == CF_1X1) {
        for (uint32_t w = 0; w < o.nwork; ++w) {
            cb_wait_front(CB_ROWRDY, 1);
            if (add_res) cb_wait_front(CB_RES, out_row_tiles);
            cb_reserve_back(CB_OUT, out_row_tiles);

            const uint32_t slot_base = (w & 3) * row_tiles;
            for (uint32_t tx = 0; tx < o.woutt; ++tx) {
                tile_regs_acquire();
                mm_blk_init<CONV_FID>(CB_IN0, CB_W, o.cblk, o.cin_t);
                const uint32_t t0_base = slot_base + tx * o.cin_t;
                for (uint32_t k = 0; k < o.cin_t; ++k) {
                    mm_blk_step<CONV_FID>(CB_IN0, CB_W, t0_base + k, k * o.cblk, o.cblk, o.cin_t);
                }
                for (uint32_t j = 0; j < o.cblk; ++j) {
                    load(CB_BIAS, j, 6);
                    fadd(j, 6, j);
                }
                if (add_res) {
                    for (uint32_t j = 0; j < o.cblk; ++j) {
                        load(CB_RES, tx * o.cblk + j, 6);
                        fadd(j, 6, j);
                    }
                }
                if (pad_mask != 0 && tx + 1 == o.woutt) {
                    load(CB_CONST, pad_mask, 7);
                    for (uint32_t j = 0; j < o.cblk; ++j) fmul(j, 7, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < o.cblk; ++j) pack_to(j, CB_OUT, tx * o.cblk + j);
                tile_regs_release();
            }

            cb_push_back(CB_OUT, out_row_tiles);
            if (add_res) cb_pop_front(CB_RES, out_row_tiles);
            cb_pop_front(CB_ROWRDY, 1);
        }
    } else {
        // 3x3 s1p1 or 3x3 s2p01: Unified Associative FPU Shift!
        // W is packed as [dy=0..2][k=0..cin_t-1][col=0..3*cblk-1]:
        //   For s1: cols 0..cblk-1 = dx=0, cblk..2*cblk-1 = dx=-1, 2*cblk..3*cblk-1 = dx=+1
        //   For s2: cols 0..cblk-1 = dx=0, cblk..2*cblk-1 = dx=1,  2*cblk..3*cblk-1 = dx=2
        const uint32_t ct3 = 3 * o.cblk;  // 3 or 6 (always <= 6 <= 8 fp32 DST regs!)
        const uint32_t n_acc = o.wint * ct3;  // <= 7*3=21 or 4*6=24!
        cb_point(CB_ACC, A + CV_ACC, n_acc, T32);

        const uint32_t r_first = (mode == CF_3X3_S1) ? ((o.oy0 > 0) ? (o.oy0 - 1) : 0) : (2 * o.oy0);
        const uint32_t r_last = (mode == CF_3X3_S1)
            ? ((o.oy0 + o.nwork < o.hin) ? (o.oy0 + o.nwork) : (o.hin - 1))
            : (((2 * (o.oy0 + o.nwork - 1) + 2) < o.hin) ? (2 * (o.oy0 + o.nwork - 1) + 2) : (o.hin - 1));
        const uint32_t total_in_rows = r_last - r_first + 1;
        uint32_t popped = 0;

        for (uint32_t w = 0; w < o.nwork; ++w) {
            const uint32_t oy = o.oy0 + w;
            uint32_t n_need;
            int32_t dy_slot[3] = {-1, -1, -1};
            if (mode == CF_3X3_S1) {
                if (oy == 0) {
                    n_need = (1 < o.hin) ? 2 : 1;
                    dy_slot[1] = 0;
                    if (1 < o.hin) dy_slot[2] = 1;
                } else {
                    n_need = (oy + 1 < o.hin) ? 3 : 2;
                    dy_slot[0] = (int32_t)((oy - 1 - r_first) & 3);
                    dy_slot[1] = (int32_t)((oy - r_first) & 3);
                    if (oy + 1 < o.hin) dy_slot[2] = (int32_t)((oy + 1 - r_first) & 3);
                }
            } else {
                const uint32_t iy0 = 2 * oy;
                n_need = (iy0 + 2 < o.hin) ? 3 : 2;
                dy_slot[0] = (int32_t)((iy0 - r_first) & 3);
                dy_slot[1] = (int32_t)((iy0 + 1 - r_first) & 3);
                if (iy0 + 2 < o.hin) dy_slot[2] = (int32_t)((iy0 + 2 - r_first) & 3);
            }

            cb_wait_front(CB_ROWRDY, n_need);

            // Pass 1: Accumulate A_0 / A_m1 / A_p1 (or B_0 / B_1 / B_2) into fp32 CB_ACC[wint * 3 * cblk]
            //         using ONE mm_blk_init<ct3> per spatial tile u (unpacking each input tile ONCE!)
            cb_reserve_back(CB_ACC, n_acc);
            for (uint32_t u = 0; u < o.wint; ++u) {
                tile_regs_acquire();
                mm_blk_init<CONV_FID>(CB_IN0, CB_W, ct3, o.cin_t);
                for (uint32_t dy = 0; dy < 3; ++dy) {
                    if (dy_slot[dy] < 0) continue;
                    const uint32_t in_base = (uint32_t)dy_slot[dy] * row_tiles + u * o.cin_t;
                    const uint32_t w_base = dy * o.cin_t * ct3;
                    for (uint32_t k = 0; k < o.cin_t; ++k) {
                        mm_blk_step<CONV_FID>(CB_IN0, CB_W, in_base + k, w_base + k * ct3, ct3, o.cin_t);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t c = 0; c < ct3; ++c) {
                    pack_to(c, CB_ACC, u * ct3 + c);
                }
                tile_regs_release();
            }
            cb_push_back(CB_ACC, n_acc);

            // Pop consumed input rows immediately so NCRISC can prefetch the next row during Pass 2!
            if (mode == CF_3X3_S1) {
                if (oy > 0) {
                    cb_pop_front(CB_ROWRDY, 1);
                    ++popped;
                }
            } else {
                if (w + 1 < o.nwork) {
                    cb_pop_front(CB_ROWRDY, 2);
                    popped += 2;
                }
            }

            // Pass 2: Associative FPU Horizontal Shift + Bias + Residual + Padding Mask -> CB_OUT!
            cb_wait_front(CB_ACC, n_acc);
            if (add_res) cb_wait_front(CB_RES, out_row_tiles);
            cb_reserve_back(CB_OUT, out_row_tiles);

            for (uint32_t tx = 0; tx < o.woutt; ++tx) {
                tile_regs_acquire();
                mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC);
                if (mode == CF_3X3_S1) {
                    for (uint32_t j = 0; j < o.cblk; ++j) {
                        // dx = 0: direct
                        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC, VC_IDENT, tx * ct3 + j, j);
                        // dx = -1: shift down 1 + row 31 from left tile
                        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC, VC_S_DN, tx * ct3 + o.cblk + j, j);
                        if (tx > 0) {
                            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC, VC_E_0_31, (tx - 1) * ct3 + o.cblk + j, j);
                        }
                        // dx = +1: shift up 1 + row 0 from right tile
                        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC, VC_S_UP, tx * ct3 + 2 * o.cblk + j, j);
                        if (tx + 1 < o.wint) {
                            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC, VC_E_31_0, (tx + 1) * ct3 + 2 * o.cblk + j, j);
                        }
                    }
                } else {
                    // CF_3X3_S2: combine B_0, B_1, B_2 from u0 = 2*tx, u1 = 2*tx+1, u2 = 2*tx+2!
                    const uint32_t u0 = 2 * tx;
                    const uint32_t u1 = u0 + 1;
                    const uint32_t u2 = u0 + 2;
                    for (uint32_t j = 0; j < o.cblk; ++j) {
                        // dx = 0
                        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC, VC_D_EV0, u0 * ct3 + j, j);
                        if (u1 < o.wint) {
                            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC, VC_D_EV1, u1 * ct3 + j, j);
                        }
                        // dx = 1
                        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC, VC_D_OD0, u0 * ct3 + o.cblk + j, j);
                        if (u1 < o.wint) {
                            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC, VC_D_OD1, u1 * ct3 + o.cblk + j, j);
                        }
                        // dx = 2
                        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC, VC_D2_A, u0 * ct3 + 2 * o.cblk + j, j);
                        if (u1 < o.wint) {
                            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC, VC_D2_B, u1 * ct3 + 2 * o.cblk + j, j);
                        }
                        if (u2 < o.wint) {
                            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC, VC_E_31_0, u2 * ct3 + 2 * o.cblk + j, j);
                        }
                    }
                }
                for (uint32_t j = 0; j < o.cblk; ++j) {
                    load(CB_BIAS, j, 6);
                    fadd(j, 6, j);
                }
                if (add_res) {
                    for (uint32_t j = 0; j < o.cblk; ++j) {
                        load(CB_RES, tx * o.cblk + j, 6);
                        fadd(j, 6, j);
                    }
                }
                if (pad_mask != 0 && tx + 1 == o.woutt) {
                    load(CB_CONST, pad_mask, 7);
                    for (uint32_t j = 0; j < o.cblk; ++j) fmul(j, 7, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < o.cblk; ++j) pack_to(j, CB_OUT, tx * o.cblk + j);
                tile_regs_release();
            }

            cb_push_back(CB_OUT, out_row_tiles);
            if (add_res) cb_pop_front(CB_RES, out_row_tiles);
            cb_pop_front(CB_ACC, n_acc);
        }

        // Drain any remaining rows in CB_ROWRDY
        if (popped < total_in_rows) {
            cb_pop_front(CB_ROWRDY, total_in_rows - popped);
        }
    }

    cb_pop_front(CB_W, w_tiles_pad);
    cb_pop_front(CB_BIAS, o.cblk);
}

FW_HOT void run_rms(const TOp& o) {
    if (o.nwork == 0) return;
    const bool do_silu = (o.flags != 0);
    const uint32_t A = o.A;
    cb_point(CB_GAM, A + RM_GAM, o.cin_t, T16);
    cb_point(CB_IN0, A + RM_IN0, 2 * o.cin_t, T16);
    cb_point(CB_SQ, A + RM_SQ, 1, T32);
    cb_point(CB_RSTD, A + RM_RSTD, 1, T32);
    cb_point(CB_OUT, A + RM_OUT, 2 * o.cin_t, T16);
    cb_wait_front(CB_GAM, o.cin_t);

    for (uint32_t w = 0; w < o.nwork; ++w) {
        cb_wait_front(CB_IN0, o.cin_t);

        // 1) sum_k x[k]^2 -> CB_SQ
        cb_reserve_back(CB_SQ, 1);
        tile_regs_acquire();
        mul_acc_init(CB_IN0, CB_IN0);
        for (uint32_t k = 0; k < o.cin_t; ++k) {
            mul_acc(CB_IN0, CB_IN0, k, k, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_SQ, 0);
        tile_regs_release();
        cb_push_back(CB_SQ, 1);

        // 2) Row-reduce -> rstd -> CB_RSTD
        cb_wait_front(CB_SQ, 1);
        cb_reserve_back(CB_RSTD, 1);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_SQ, CB_CONST);
        mm_f<MathFidelity::HiFi4>(CB_SQ, CB_CONST, 0, VC_ONES, 0);
        fscale(0, o.aux0);
        faddc(0, o.aux1);
        frsqrt(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_RSTD, 0);
        tile_regs_release();
        cb_push_back(CB_RSTD, 1);
        cb_pop_front(CB_SQ, 1);

        // 3) Normalize 5 tiles per tile_regs_acquire() (DST[0..4] = x, DST[5] = rstd, DST[6] = gamma)!
        cb_wait_front(CB_RSTD, 1);
        cb_reserve_back(CB_OUT, o.cin_t);
        for (uint32_t k0 = 0; k0 < o.cin_t; k0 += 5) {
            const uint32_t nb = (k0 + 5 <= o.cin_t) ? 5 : (o.cin_t - k0);
            tile_regs_acquire();
            load(CB_RSTD, 0, 5);
            for (uint32_t j = 0; j < nb; ++j) {
                load(CB_IN0, k0 + j, j);
                load(CB_GAM, k0 + j, 6);
                fmul(j, 5, j);
                fmul(j, 6, j);
                if (do_silu) fsilu(j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < nb; ++j) pack_to(j, CB_OUT, k0 + j);
            tile_regs_release();
        }
        cb_push_back(CB_OUT, o.cin_t);
        cb_pop_front(CB_RSTD, 1);
        cb_pop_front(CB_IN0, o.cin_t);
    }

    cb_pop_front(CB_GAM, o.cin_t);
}

FW_HOT void run_avgdown(const TOp& o) {
    if (o.nwork == 0) return;
    const uint32_t ft = o.flags;
    const uint32_t fs = o.aux0;
    const uint32_t in_per = (fs == 2) ? 4 : 1;
    const uint32_t A = o.A;

    cb_point(CB_IN0, A + AD_IN0, 2 * in_per, T16);
    cb_point(CB_RES, A + AD_RES, 2 * ft, T16);
    cb_point(CB_M, A + AD_AVG, 1, T16);
    cb_point(CB_OUT, A + AD_OUT, 2 * ft, T16);

    for (uint32_t wi = 0; wi < o.nwork; ++wi) {
        const uint32_t it = o.oy0 + wi * NCORES;
        const uint32_t sp = it / o.cin_t;
        const uint32_t oy = sp / o.woutt;
        const uint32_t tx = sp - oy * o.woutt;
        const bool has_right = (2 * tx + 1 < o.wint);

        cb_wait_front(CB_IN0, in_per);
        cb_wait_front(CB_RES, ft);

        if (fs == 1) {
            cb_reserve_back(CB_OUT, 1);
            tile_regs_acquire();
            load(CB_IN0, 0, 0);
            load(CB_RES, 0, 1);
            fadd(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_OUT, 0);
            tile_regs_release();
            cb_push_back(CB_OUT, 1);
        } else if (ft == 1) {
            cb_reserve_back(CB_OUT, 1);
            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0);
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG0, 0, 0);
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG0, 1, 0);
            if (has_right) {
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG1, 2, 0);
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG1, 3, 0);
            }
            load(CB_RES, 0, 1);
            fadd(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_OUT, 0);
            tile_regs_release();
            cb_push_back(CB_OUT, 1);
        } else {
            // ft == 2: avg -> CB_M[0] (bf16, TRISC2->TRISC0 only!), then expand via avg @ VC_D_OD0/1 + main!
            cb_reserve_back(CB_M, 1);
            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0);
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG0, 0, 0);
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG0, 1, 0);
            if (has_right) {
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG1, 2, 0);
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG1, 3, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_M, 0);
            tile_regs_release();
            cb_push_back(CB_M, 1);

            cb_wait_front(CB_M, 1);
            cb_reserve_back(CB_OUT, 2);
            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_M, CB_CONST);
            mm_f<MathFidelity::HiFi4>(CB_M, CB_CONST, 0, VC_D_OD0, 0);
            mm_f<MathFidelity::HiFi4>(CB_M, CB_CONST, 0, VC_D_OD1, 1);
            load(CB_RES, 0, 2);
            load(CB_RES, 1, 3);
            fadd(0, 2, 0);
            fadd(1, 3, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_OUT, 0);
            pack_to(1, CB_OUT, 1);
            tile_regs_release();
            cb_push_back(CB_OUT, 2);
            cb_pop_front(CB_M, 1);
        }

        cb_pop_front(CB_IN0, in_per);
        cb_pop_front(CB_RES, ft);
    }
}

FW_HOT void run_mid_attn(const TOp& o) {
    if (o.nwork == 0) return;
    const uint32_t A = o.A;
    cb_point(CB_Q, A + MA_Q, 20, T16);
    cb_point(CB_K, A + MA_K, 40, T16);
    cb_point(CB_V, A + MA_V, 280, T16);
    cb_point(CB_SC, A + MA_SC, 14, T16);
    cb_point(CB_M, A + MA_M, 1, T16);
    cb_point(CB_MF, A + MA_MF, 1, T32);
    cb_point(CB_PF, A + MA_PF, 14, T32);
    cb_point(CB_OUT, A + MA_OUT, 20, T16);

    cb_wait_front(CB_Q, 20);

    // 1) Scores: S[kt] = Q @ K[kt]^T + VC_MSK28 for kt = 0..13 -> CB_SC[0..13]
    cb_reserve_back(CB_SC, 14);
    for (uint32_t kt = 0; kt < 14; ++kt) {
        cb_wait_front(CB_K, 20);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi3>(CB_Q, CB_K, 1);
        for (uint32_t d = 0; d < 20; ++d) {
            mm_f<MathFidelity::HiFi3>(CB_Q, CB_K, d, d, 0);
        }
        load(CB_CONST, VC_MSK28, 1);
        fadd(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_SC, kt);
        tile_regs_release();
        cb_pop_front(CB_K, 20);
    }
    cb_push_back(CB_SC, 14);
    cb_pop_front(CB_Q, 20);

    // 2) Exact row max over 14 tiles -> CB_M -> broadcast col 0 -> CB_MF
    cb_wait_front(CB_SC, 14);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_SC, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(CB_SC, CB_CONST, CB_M);
    for (uint32_t kt = 0; kt < 14; ++kt) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(CB_SC, CB_CONST, kt, VC_ONES, 0);
    }
    reduce_uninit();
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    cb_push_back(CB_M, 1);

    cb_wait_front(CB_M, 1);
    cb_reserve_back(CB_MF, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_M, CB_CONST, 1);
    mm_f<MathFidelity::HiFi4>(CB_M, CB_CONST, 0, VC_E0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_MF, 0);
    tile_regs_release();
    cb_push_back(CB_MF, 1);
    cb_pop_front(CB_M, 1);

    // 3) Batched P_unnorm[0..13] = exp(S - m) (7 tiles per tile_regs_acquire!)
    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_PF, 14);
    for (uint32_t k0 = 0; k0 < 14; k0 += 7) {
        tile_regs_acquire();
        load(CB_MF, 0, 7);
        for (uint32_t j = 0; j < 7; ++j) {
            load(CB_SC, k0 + j, j);
            fsub(j, 7, j);
            fexp(j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 7; ++j) pack_to(j, CB_PF, k0 + j);
        tile_regs_release();
    }
    cb_push_back(CB_PF, 14);
    cb_pop_front(CB_MF, 1);
    cb_pop_front(CB_SC, 14);

    // 4) Row sum -> recip -> CB_MF
    cb_wait_front(CB_PF, 14);
    cb_reserve_back(CB_MF, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_PF, CB_CONST);
    for (uint32_t kt = 0; kt < 14; ++kt) {
        mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, kt, VC_ONES, 0);
    }
    frecip(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_MF, 0);
    tile_regs_release();
    cb_push_back(CB_MF, 1);

    // 5) Batched P[0..13] = P_unnorm * inv_l (7 tiles per tile_regs_acquire!)
    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_SC, 14);
    for (uint32_t k0 = 0; k0 < 14; k0 += 7) {
        tile_regs_acquire();
        load(CB_MF, 0, 7);
        for (uint32_t j = 0; j < 7; ++j) {
            load(CB_PF, k0 + j, j);
            fmul(j, 7, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 7; ++j) pack_to(j, CB_SC, k0 + j);
        tile_regs_release();
    }
    cb_push_back(CB_SC, 14);
    cb_pop_front(CB_MF, 1);
    cb_pop_front(CB_PF, 14);

    // 6) O = P @ V: 4 chunks of ct_dim=5 block matmuls!
    cb_wait_front(CB_SC, 14);
    cb_wait_front(CB_V, 280);
    for (uint32_t d0 = 0; d0 < 20; d0 += 5) {
        tile_regs_acquire();
        mm_blk_init<MathFidelity::HiFi3>(CB_SC, CB_V, 5, 14);
        for (uint32_t kt = 0; kt < 14; ++kt) {
            mm_blk_step<MathFidelity::HiFi3>(CB_SC, CB_V, kt, kt * 20 + d0, 5, 14);
        }
        tile_regs_commit();
        cb_reserve_back(CB_OUT, 5);
        tile_regs_wait();
        for (uint32_t j = 0; j < 5; ++j) pack_to(j, CB_OUT, j);
        tile_regs_release();
        cb_push_back(CB_OUT, 5);
    }
    cb_pop_front(CB_V, 280);
    cb_pop_front(CB_SC, 14);
}

FW_HOT void run_patch(const TOp& o) {
    if (o.nwork == 0) return;
    const uint32_t A = o.A;
    cb_point(CB_W, A + PT_W, 48, T8);
    cb_point(CB_IN0, A + PT_IN0, 12, T16);
    cb_point(CB_BIAS, A + PT_BIAS, 4, T16);
    cb_point(CB_OUT, A + PT_OUT, 4, T16);

    cb_wait_front(CB_W, 48);
    cb_wait_front(CB_BIAS, 4);
    cb_wait_front(CB_IN0, 12);

    tile_regs_acquire();
    mm_blk_init<CONV_FID>(CB_IN0, CB_W, 4, 12);
    for (uint32_t k = 0; k < 12; ++k) {
        mm_blk_step<CONV_FID>(CB_IN0, CB_W, k, k * 4, 4, 12);
    }
    for (uint32_t j = 0; j < 4; ++j) {
        load(CB_BIAS, j, 5);
        fadd(j, 5, j);
    }
    tile_regs_commit();
    cb_reserve_back(CB_OUT, 4);
    tile_regs_wait();
    for (uint32_t j = 0; j < 4; ++j) pack_to(j, CB_OUT, j);
    tile_regs_release();
    cb_push_back(CB_OUT, 4);

    cb_pop_front(CB_IN0, 12);
    cb_pop_front(CB_BIAS, 4);
    cb_pop_front(CB_W, 48);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_IN0, CB_W, CB_OUT);
    cb_wait_front(CB_CONST, VC_N);

    while (true) {
        TOp o;
        read_opd(o);
        if (o.kind == OP_DONE) break;
        switch (o.kind) {
            case OP_CONV:     run_conv(o); break;
            case OP_RMS:      run_rms(o); break;
            case OP_AVGDOWN:  run_avgdown(o); break;
            case OP_MID_ATTN: run_mid_attn(o); break;
            case OP_PATCH:    run_patch(o); break;
            default: break;
        }
    }
}
