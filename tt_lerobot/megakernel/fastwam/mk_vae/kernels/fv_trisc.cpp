// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (FASTWAM_VAE_ENC) TRISC:
//   - OP_CONV / OP_PATCH: cg-resident L1 weights, fp32 DST accumulation across all 9 taps + bias + residual
//   - OP_RMS: WanRMS_norm(C) + optional SiLU (zero cross-core comms, C <= 640 fits 100% in 1 core!)
//   - OP_MID_ATTN: 1-head 392-tok fp32-softmax SDPA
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

constexpr MathFidelity FID = MathFidelity::HiFi3;

ALWI void mm_init_f(uint32_t in0, uint32_t in1, uint32_t transpose = 0) {
    reconfig_data_format(in1, in0);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE>(in0, in1, transpose)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose)));
}
ALWI void mm_f(uint32_t in0, uint32_t in1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, t0, t1)));
    MATH((llk_math_matmul<FID, MM_THROTTLE>(dst)));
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
    uint32_t kind, flags, cin_t, cblk, ntaps, nwork, invc, eps, wbase;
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
    const bool add_res = (o.flags & CF_ADD_RES) != 0;
    const uint32_t w_tiles = o.ntaps * o.cin_t * o.cblk;
    cb_point(CB_W, o.wbase, w_tiles, T16);
    cb_point(CB_IN0, cbase(CB_IN0), 2 * o.cin_t, T16);
    cb_point(CB_BIAS, cbase(CB_BIAS), o.cblk, T16);
    if (add_res) cb_point(CB_RES, cbase(CB_RES), o.cblk, T16);
    cb_point(CB_OUT, cbase(CB_OUT), (20 / o.cblk) * o.cblk, T16);
    cb_wait_front(CB_W, w_tiles);
    cb_wait_front(CB_BIAS, o.cblk);

    for (uint32_t w = 0; w < o.nwork; ++w) {
        tile_regs_acquire();
        // Accumulate all taps directly into fp32 DST[0..cblk-1]!
        for (uint32_t tap = 0; tap < o.ntaps; ++tap) {
            cb_wait_front(CB_IN0, o.cin_t);
            mm_init_f(CB_IN0, CB_W);
            const uint32_t wbase = tap * o.cin_t * o.cblk;
            for (uint32_t k = 0; k < o.cin_t; ++k) {
                const uint32_t wk = wbase + k * o.cblk;
                for (uint32_t j = 0; j < o.cblk; ++j) {
                    mm_f(CB_IN0, CB_W, k, wk + j, j);
                }
            }
            cb_pop_front(CB_IN0, o.cin_t);
        }
        // Add row-broadcast bias (CB_BIAS[j] has identical rows == bias[j]; use DST add!)
        for (uint32_t j = 0; j < o.cblk; ++j) {
            load(CB_BIAS, j, 7);
            fadd(j, 7, j);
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

    cb_pop_front(CB_W, w_tiles);
    cb_pop_front(CB_BIAS, o.cblk);
}

FW_HOT void run_rms(const TOp& o) {
    if (o.nwork == 0) return;
    const bool do_silu = (o.flags != 0);
    cb_point(CB_GAM, cbase(CB_GAM), o.cin_t, T16);
    cb_point(CB_IN0, cbase(CB_IN0), 2 * o.cin_t, T16);
    cb_point(CB_OUT, cbase(CB_OUT), o.cin_t, T16);
    cb_wait_front(CB_GAM, o.cin_t);

    for (uint32_t w = 0; w < o.nwork; ++w) {
        cb_wait_front(CB_IN0, o.cin_t);

        // 1) sum_k x[k]^2 into DST[0] -> pack to CB_SQ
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

        // 2) Row-reduce via CB_SQ @ CST_ONES -> mean_sq = sum * invc + eps -> rsqrt -> CB_RSTD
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

        // 3) Normalize each tile: y = x * rstd * gamma, optional SiLU -> CB_OUT[0..cin_t-1]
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

FW_HOT void run_mid_attn(const TOp& o) {
    if (o.nwork == 0) return;
    // Re-point MidAttn CBs inside CB_W's 720 KB L1 region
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

    // 1) Scores: S[kt] = Q @ K[kt]^T for kt = 0..12 (+ mask on kt == 12) -> CB_SC[0..12]
    cb_reserve_back(CB_SC, 13);
    for (uint32_t kt = 0; kt < 13; ++kt) {
        cb_wait_front(CB_K, 20);
        tile_regs_acquire();
        mm_init_f(CB_Q, CB_K, 1);  // transpose B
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

    // 2) Exact row max over 13 tiles -> CB_M[0]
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

    // Broadcast col 0 of CB_M across all 32 cols via M @ CST_E0^T -> CB_MF (fp32)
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

    // 3) P_unnorm[kt] = exp(S[kt] - m) -> CB_PF[0..12] (fp32)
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

    // 4) Row sum l = sum_kt (P_unnorm[kt] @ CST_ONES) -> inv_l = recip(l) -> CB_MF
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

    // 5) Normalize P[kt] = P_unnorm[kt] * inv_l -> CB_SC[0..12] (bf16)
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

    // 6) O = P @ V: 4 chunks of 5 D-tiles (total 20 D-tiles) using all-resident CB_V[260]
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
            case OP_PATCH:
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
