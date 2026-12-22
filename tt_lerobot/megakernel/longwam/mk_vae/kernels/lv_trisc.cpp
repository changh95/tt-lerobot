// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (LW_VAE_ENC) TRISC:
//   - OP_CONV / OP_PATCH4: cg-resident L1 weights (up to 27 taps!), fp32 DST accumulation + optional bias + residual
//   - OP_RMS: WanRMS_norm(C) + optional SiLU
//   - OP_MID_ATTN: 4-frame 1-head 392-tok fp32-softmax SDPA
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
#include "lv_defs.hpp"

using namespace lw;
using namespace lv;

namespace {

constexpr MathFidelity FID = MathFidelity::HiFi2;

ALWI void mm_init_f(uint32_t in0, uint32_t in1, uint32_t transpose = 0) {
    reconfig_data_format(in1, in0);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE>(in0, in1, transpose)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose)));
}
ALWI void mm_f(uint32_t in0, uint32_t in1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, t0, t1)));
    MATH((llk_math_matmul<FID, MM_THROTTLE>(dst)));
}
LW_HOT void mm_tap_blk(uint32_t wcb, uint32_t cin_t, uint32_t cblk, uint32_t wbase) {
    for (uint32_t k = 0; k < cin_t; ++k) {
        UNPACK((llk_unpack_AB_matmul(CB_IN0, wcb, k, wbase + k * cblk, cblk, 1, cin_t)));
        MATH((llk_math_matmul<FID, MM_THROTTLE>(0, cblk, 1)));
    }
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
LW_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
LW_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) { mul_binary_tile_init(); mul_binary_tile(a, b, o); }
LW_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) { add_binary_tile_init(); add_binary_tile(a, b, o); }
LW_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) { sub_binary_tile_init(); sub_binary_tile(a, b, o); }
LW_NOINL void fscale(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); mul_unary_tile(a, bits); }
LW_NOINL void faddc(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); add_unary_tile(a, bits); }
LW_NOINL void frsqrt(uint32_t a) { rsqrt_tile_init(); rsqrt_tile(a); }
LW_NOINL void fexp(uint32_t a) { exp_tile_init<false>(); exp_tile<false>(a); }
LW_NOINL void frecip(uint32_t a) { recip_tile_init(); recip_tile(a); }
LW_NOINL void fsilu(uint32_t a) { silu_tile_init(); silu_tile(a); }
LW_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

struct TOp {
    uint32_t kind, flags, cin_t, cblk, ntaps, nwork, invc, eps, wbase;
};

LW_OS void read_opd(TOp& o) {
    cb_wait_front(CB_OPD, 1);
    uint32_t* f = &o.kind;
    for (uint32_t i = 0; i < OD_N; ++i) {
        f[i] = read_tile_value(CB_OPD, 0, i);
    }
    cb_pop_front(CB_OPD, 1);
}

LW_HOT void run_conv(const TOp& o) {
    if (o.nwork == 0) return;
    const bool add_res = (o.flags & CF_ADD_RES) != 0;
    const bool has_bias = (o.flags & CF_NO_BIAS) == 0;
    const bool is_w8 = (o.flags & CF_W8) != 0;
    const uint32_t wcb = is_w8 ? CB_W8 : CB_W;
    const uint32_t wt_bytes = is_w8 ? T8 : T16;
    const uint32_t w_tiles = o.ntaps * o.cin_t * o.cblk;
    cb_point(wcb, o.wbase, w_tiles, wt_bytes);
    cb_point(CB_IN0, cbase(CB_IN0), 2 * o.cin_t, T16);
    if (has_bias) cb_point(CB_BIAS, cbase(CB_BIAS), o.cblk, T16);
    if (add_res) cb_point(CB_RES, cbase(CB_RES), o.cblk, T16);
    cb_point(CB_OUT, cbase(CB_OUT), (20 / o.cblk) * o.cblk, T16);
    cb_wait_front(wcb, w_tiles);
    if (has_bias) cb_wait_front(CB_BIAS, o.cblk);

    for (uint32_t w = 0; w < o.nwork; ++w) {
        tile_regs_acquire();
        reconfig_data_format(wcb, CB_IN0);
        MATH((llk_math_matmul_init<FID, MM_THROTTLE>(CB_IN0, wcb, 0, o.cblk, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_IN0, wcb, 0, o.cblk, 1, o.cin_t)));
        for (uint32_t tap = 0; tap < o.ntaps; ++tap) {
            cb_wait_front(CB_IN0, o.cin_t);
            mm_tap_blk(wcb, o.cin_t, o.cblk, tap * o.cin_t * o.cblk);
            cb_pop_front(CB_IN0, o.cin_t);
        }
        if (has_bias) {
            for (uint32_t j = 0; j < o.cblk; ++j) {
                load(CB_BIAS, j, 7);
                fadd(j, 7, j);
            }
        }
        if (add_res) {
            cb_wait_front(CB_RES, o.cblk);
            for (uint32_t j = 0; j < o.cblk; ++j) {
                load(CB_RES, j, 7);
                fadd(j, 7, j);
            }
            cb_pop_front(CB_RES, o.cblk);
        }
        tile_regs_commit();
        cb_reserve_back(CB_OUT, o.cblk);
        tile_regs_wait();
        for (uint32_t j = 0; j < o.cblk; ++j) {
            pack_to(j, CB_OUT, j);
        }
        tile_regs_release();
        cb_push_back(CB_OUT, o.cblk);
    }

    cb_pop_front(wcb, w_tiles);
    if (has_bias) cb_pop_front(CB_BIAS, o.cblk);
}

LW_HOT void run_rms(const TOp& o) {
    if (o.nwork == 0) return;
    const bool do_silu = (o.flags != 0);
    cb_point(CB_GAM, cbase(CB_GAM), o.cin_t, T16);
    cb_point(CB_IN0, cbase(CB_IN0), 2 * o.cin_t, T16);
    cb_point(CB_OUT, cbase(CB_OUT), o.cin_t, T16);
    cb_wait_front(CB_GAM, o.cin_t);

    for (uint32_t w = 0; w < o.nwork; ++w) {
        cb_wait_front(CB_IN0, o.cin_t);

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

        cb_wait_front(CB_SQ, 1);
        cb_reserve_back(CB_RSTD, 1);
        tile_regs_acquire();
        mm_init_f(CB_SQ, CB_CONST);
        mm_f(CB_SQ, CB_CONST, 0, CST_ONES, 0);
        fscale(0, o.invc);
        faddc(0, o.eps);
        frsqrt(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_RSTD, 0);
        tile_regs_release();
        cb_push_back(CB_RSTD, 1);
        cb_pop_front(CB_SQ, 1);

        cb_wait_front(CB_RSTD, 1);
        cb_reserve_back(CB_OUT, o.cin_t);
        for (uint32_t k = 0; k < o.cin_t; ++k) {
            tile_regs_acquire();
            load(CB_IN0, k, 0);
            load(CB_RSTD, 0, 1);
            load(CB_GAM, k, 2);
            fmul(0, 1, 0);
            fmul(0, 2, 0);
            if (do_silu) {
                fsilu(0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_OUT, k);
            tile_regs_release();
        }
        cb_push_back(CB_OUT, o.cin_t);
        cb_pop_front(CB_RSTD, 1);
        cb_pop_front(CB_IN0, o.cin_t);
    }

    cb_pop_front(CB_GAM, o.cin_t);
}

LW_HOT void run_mid_attn(const TOp& o) {
    if (o.nwork == 0) return;
    const uint32_t wb = o.wbase;
    cb_point(CB_Q, wb + MA_Q, 20, T16);
    cb_point(CB_K, wb + MA_K, 20, T16);
    cb_point(CB_V, wb + MA_V, 260, T16);
    cb_point(CB_SC, wb + MA_SC, 13, T16);
    cb_point(CB_M, wb + MA_M, 1, T16);
    cb_point(CB_MF, wb + MA_MF, 1, T32);
    cb_point(CB_PF, wb + MA_PF, 13, T32);
    cb_point(CB_MSK, wb + MA_MSK, 1, T16);
    cb_point(CB_OUT, cbase(CB_OUT), 20, T16);

    cb_wait_front(CB_Q, 20);
    cb_wait_front(CB_MSK, 1);

    cb_reserve_back(CB_SC, 13);
    for (uint32_t kt = 0; kt < 13; ++kt) {
        cb_wait_front(CB_K, 20);
        tile_regs_acquire();
        mm_init_f(CB_Q, CB_K, 1);
        for (uint32_t d = 0; d < 20; ++d) {
            mm_f(CB_Q, CB_K, d, d, 0);
        }
        if (kt == 12) {
            load(CB_MSK, 0, 1);
            fadd(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_SC, kt);
        tile_regs_release();
        cb_pop_front(CB_K, 20);
    }
    cb_push_back(CB_SC, 13);
    cb_pop_front(CB_Q, 20);
    cb_pop_front(CB_MSK, 1);

    cb_wait_front(CB_SC, 13);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_SC, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(CB_SC, CB_CONST, CB_M);
    for (uint32_t kt = 0; kt < 13; ++kt) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(CB_SC, CB_CONST, kt, CST_ONES, 0);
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
    mm_init_f(CB_M, CB_CONST, 1);
    mm_f(CB_M, CB_CONST, 0, CST_E0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_MF, 0);
    tile_regs_release();
    cb_push_back(CB_MF, 1);
    cb_pop_front(CB_M, 1);

    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_PF, 13);
    for (uint32_t kt = 0; kt < 13; ++kt) {
        tile_regs_acquire();
        load(CB_SC, kt, 0);
        load(CB_MF, 0, 1);
        fsub(0, 1, 0);
        fexp(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_PF, kt);
        tile_regs_release();
    }
    cb_push_back(CB_PF, 13);
    cb_pop_front(CB_MF, 1);
    cb_pop_front(CB_SC, 13);

    cb_wait_front(CB_PF, 13);
    cb_reserve_back(CB_MF, 1);
    tile_regs_acquire();
    mm_init_f(CB_PF, CB_CONST);
    for (uint32_t kt = 0; kt < 13; ++kt) {
        mm_f(CB_PF, CB_CONST, kt, CST_ONES, 0);
    }
    frecip(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_MF, 0);
    tile_regs_release();
    cb_push_back(CB_MF, 1);

    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_SC, 13);
    for (uint32_t kt = 0; kt < 13; ++kt) {
        tile_regs_acquire();
        load(CB_PF, kt, 0);
        load(CB_MF, 0, 1);
        fmul(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_SC, kt);
        tile_regs_release();
    }
    cb_push_back(CB_SC, 13);
    cb_pop_front(CB_MF, 1);
    cb_pop_front(CB_PF, 13);

    cb_wait_front(CB_SC, 13);
    cb_wait_front(CB_V, 260);
    for (uint32_t d0 = 0; d0 < 20; d0 += 5) {
        tile_regs_acquire();
        mm_init_f(CB_SC, CB_V);
        for (uint32_t kt = 0; kt < 13; ++kt) {
            for (uint32_t j = 0; j < 5; ++j) {
                mm_f(CB_SC, CB_V, kt, kt * 20 + d0 + j, j);
            }
        }
        tile_regs_commit();
        cb_reserve_back(CB_OUT, 5);
        tile_regs_wait();
        for (uint32_t j = 0; j < 5; ++j) {
            pack_to(j, CB_OUT, j);
        }
        tile_regs_release();
        cb_push_back(CB_OUT, 5);
    }
    cb_pop_front(CB_V, 260);
    cb_pop_front(CB_SC, 13);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_IN0, CB_W, CB_OUT);
    cb_wait_front(CB_CONST, CST_N);

    while (true) {
        TOp o;
        read_opd(o);
        if (o.kind == OP_DONE) break;
        switch (o.kind) {
            case OP_CONV:
            case OP_PATCH4:
                run_conv(o);
                break;
            case OP_RMS:
                run_rms(o);
                break;
            case OP_MID_ATTN:
                run_mid_attn(o);
                break;
            default:
                break;
        }
    }
}
