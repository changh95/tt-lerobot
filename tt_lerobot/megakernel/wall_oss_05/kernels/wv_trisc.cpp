// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (W05_VISION) TRISC:
//   - 100% DST fill (8/8 tiles) across PATCH, QKV, O, GU, DOWN0, DOWN1, M0, M2!
//   - 2-row fused Window Attention (ZERO masks!) & 4-chunk blocked Full Attention (ZERO masks!)
//   - Fast hoisted-LREG12-14 SFPU SiLU/exp21/recip/rsqrt + hardware BroadcastType::ROW bias add!
#include <cstdint>
#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "wv_defs.hpp"

using namespace w05;
using namespace wv;

namespace {

constexpr uint32_t EPS_V = get_compile_time_arg_val(CT_EPS_V);
constexpr uint32_t INV_VD = get_compile_time_arg_val(CT_INV_VD);
constexpr uint32_t OFF_O = get_compile_time_arg_val(CT_OFF_O);
constexpr uint32_t OFF_GU = get_compile_time_arg_val(CT_OFF_GU);
constexpr uint32_t OFF_DOWN0 = get_compile_time_arg_val(CT_OFF_DOWN0);
constexpr uint32_t OFF_DOWN1 = get_compile_time_arg_val(CT_OFF_DOWN1);
constexpr uint32_t OFF_M2 = get_compile_time_arg_val(CT_OFF_M2);

#ifdef W05_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(W05_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
#ifdef W05_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(W05_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif
#ifdef W05_MLP_FID
constexpr MathFidelity MLP_FID = static_cast<MathFidelity>(W05_MLP_FID);
#else
constexpr MathFidelity MLP_FID = MM_FID;
#endif

ALWI void fast_swiglu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::w5_silu_fast_init)); }
ALWI void fast_swiglu(uint32_t up_dst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, w5_swiglu_fast, (DST_ACCUM_MODE), up_dst, VectorMode::RC));
}
ALWI void fast_exp21_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::w5_exp21_fast_init)); }
ALWI void fast_exp21(uint32_t idst, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, w5_exp21_fast, (DST_ACCUM_MODE), idst, vm));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::w5_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, w5_recip_fast, (DST_ACCUM_MODE), idst, vm));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::w5_rsqrt_fast_init)); }
template <uint32_t SCALE_BITS, uint32_t EPS_BITS>
ALWI void fast_rms_rsqrt(uint32_t idst, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, w5_rms_rsqrt_fast, (SCALE_BITS, EPS_BITS, DST_ACCUM_MODE), idst, vm));
}

template <MathFidelity FID = MathFidelity::HiFi4>
ALWI void mul_acc_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, FID>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
template <MathFidelity FID = MathFidelity::HiFi4>
ALWI void mul_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, FID,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}
ALWI void load_row_bcast_init(uint32_t cb) {
    reconfig_data_format(cb, cb);
    unary_bcast_init<BroadcastType::ROW>(cb);
}
ALWI void load_row_bcast(uint32_t cb, uint32_t tile, uint32_t dst) {
    unary_bcast<BroadcastType::ROW>(cb, tile, dst);
}
ALWI void add_bcast_rows_acc_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::ROW, MathFidelity::LoFi>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::ROW>(a, b)));
}
ALWI void add_bcast_rows_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB<BroadcastType::ROW>(a, b, ta, tb, 0)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWADD, BroadcastType::ROW, DST_ACCUM_MODE, MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}
ALWI void mul_bcast_cols_acc2_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, MathFidelity::HiFi2>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::COL>(a, b)));
}
ALWI void mul_bcast_cols_acc2(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB<BroadcastType::COL>(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::COL, DST_ACCUM_MODE, MathFidelity::HiFi2,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}
ALWI void sub_bcast_cols_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWSUB, BroadcastType::COL, MathFidelity::LoFi>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::COL>(a, b)));
}
ALWI void sub_bcast_cols(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB<BroadcastType::COL>(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWSUB, BroadcastType::COL, DST_ACCUM_MODE, MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, true)));
}
template <MathFidelity FID>
ALWI void mm_f_init(uint32_t a, uint32_t b, uint32_t trans = 0) {
    reconfig_data_format(b, a);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE>(a, b, trans, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(a, b, trans, 1, 1)));
}
template <MathFidelity FID>
ALWI void mm_f(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(a, b, ta, tb, 1, 1)));
    MATH((llk_math_matmul<FID, MM_THROTTLE>(dst, 1, 1)));
}

template <MathFidelity FID>
W5_NOINL void mm_k(uint32_t icb, uint32_t wcb, uint32_t ct, uint32_t rp, uint32_t kt, uint32_t pc, uint32_t nq) {
    reconfig_data_format(wcb, icb);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(icb, wcb, 0, ct, rp)));
    UNPACK((llk_unpack_AB_matmul_init(icb, wcb, 0, ct, rp, kt)));
    const uint32_t pt = ct * pc;
    for (uint32_t q = 0; q < nq; ++q) {
        cb_wait_front(wcb, pt);
        UNPACK(({
            for (uint32_t k = 0; k < pc; ++k) {
                llk_unpack_AB_matmul(icb, wcb, q * pc + k, ct * k, ct, rp, kt);
            }
        }));
        MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, ct, rp, pc)));
        cb_pop_front(wcb, pt);
    }
}

// Fast 1-acquire FPU sq_sum + hoisted gamma fused RMSNorm for V_RPB = 8 rows!
W5_HOT void run_fused_rms(uint32_t n_own, uint32_t xbase, bool to_dram, uint32_t A) {
    cb_point(CB_STAT, A + L1_RMS_STAT, V_RPB, T32);
    cb_point(CB_R, A + L1_RMS_R, V_RPB * NCOL, T32);
    cb_point(CB_BIAS, A + L1_BIAS, 8, T16);

    // 1. ALL 8 rows local sq_sum in ONE single 8-tile FPU acquire!
    cb_point(CB_OACC, xbase, V_RPB * n_own, T32);
    cb_reserve_back(CB_OACC, V_RPB * n_own);
    cb_push_back(CB_OACC, V_RPB * n_own);
    cb_wait_front(CB_OACC, V_RPB * n_own);

    cb_reserve_back(CB_STAT, V_RPB);
    tile_regs_acquire();
    mul_acc_init(CB_OACC, CB_OACC);
    for (uint32_t r = 0; r < V_RPB; ++r) {
        for (uint32_t ci = 0; ci < n_own; ++ci) {
            const uint32_t idx = ci * V_RPB + r;
            mul_acc(CB_OACC, CB_OACC, idx, idx, r);
        }
    }
    tile_regs_commit();
    cb_pop_front(CB_OACC, V_RPB * n_own);
    tile_regs_wait();
    pack_reconfig_data_format(CB_STAT);
    for (uint32_t r = 0; r < V_RPB; ++r) pack_tile<true>(r, CB_STAT, r);
    tile_regs_release();
    cb_push_back(CB_STAT, V_RPB);

    // 2. ALL 8 rows row-sum + VectorMode::C rsqrt in ONE single 8-tile acquire! (CST_ONES is exact 1.0 -> LoFi bit-exact!)
    cb_point(CB_M, A + L1_RMS_SCR, V_RPB, T16);
    cb_wait_front(CB_R, V_RPB * NCOL);
    cb_reserve_back(CB_M, V_RPB);
    tile_regs_acquire();
    mm_f_init<MathFidelity::LoFi>(CB_R, CB_CONST);
    for (uint32_t r = 0; r < V_RPB; ++r) {
        for (uint32_t u = 0; u < NCOL; ++u) {
            mm_f<MathFidelity::LoFi>(CB_R, CB_CONST, u * V_RPB + r, CST_ONES, r);
        }
    }
    fast_rsqrt_init();
    for (uint32_t r = 0; r < V_RPB; ++r) fast_rms_rsqrt<INV_VD, EPS_V>(r, VectorMode::C);
    tile_regs_commit();
    cb_pop_front(CB_R, V_RPB * NCOL);
    tile_regs_wait();
    pack_reconfig_data_format(CB_M);
    for (uint32_t r = 0; r < V_RPB; ++r) pack_tile<true>(r, CB_M, r);
    tile_regs_release();
    cb_push_back(CB_M, V_RPB);
    cb_wait_front(CB_M, V_RPB);

    // 3. FPU mul_bcast_cols (XRES * rstd) + hoisted gamma mul (2 halves of 4 rows per col, gamma in DST 4)
    cb_point(CB_OACC, xbase, V_RPB * n_own, T32);
    cb_reserve_back(CB_OACC, V_RPB * n_own);
    cb_push_back(CB_OACC, V_RPB * n_own);
    cb_wait_front(CB_OACC, V_RPB * n_own);

    cb_wait_front(CB_BIAS, n_own);
    const uint32_t ocb = CB_O16;
    const uint32_t otb = T16;
    (void)to_dram;
    cb_point(ocb, A + L1_RMS_O16, V_RPB * n_own, otb);
    cb_reserve_back(ocb, V_RPB * n_own);
    for (uint32_t ci = 0; ci < n_own; ++ci) {
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t r0 = h * 4;
            tile_regs_acquire();
            mul_bcast_cols_acc2_init(CB_OACC, CB_M);
            for (uint32_t rr = 0; rr < 4; ++rr) {
                mul_bcast_cols_acc2(CB_OACC, CB_M, ci * V_RPB + r0 + rr, r0 + rr, rr);
            }
            load_row_bcast_init(CB_BIAS);
            load_row_bcast(CB_BIAS, ci, 4);
            mul_binary_tile_init();
            for (uint32_t rr = 0; rr < 4; ++rr) mul_binary_tile(rr, 4, rr);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(ocb);
            for (uint32_t rr = 0; rr < 4; ++rr) pack_tile<true>(rr, ocb, (r0 + rr) * n_own + ci);
            tile_regs_release();
        }
    }
    cb_pop_front(CB_OACC, V_RPB * n_own);
    cb_pop_front(CB_M, V_RPB);
    cb_pop_front(CB_BIAS, n_own);
    cb_push_back(ocb, V_RPB * n_own);
}

// 100% DST-fill (rp=8, ct=1 -> 8/8 DST!) MM_PATCH / MM_O / MM_DOWN0 / MM_DOWN1 updating permanent fp32 CB_XRES
template <MathFidelity FID>
W5_HOT void run_xres_mm(uint32_t which, uint32_t x, uint32_t A, bool accum_res, bool has_bias, bool do_rms, bool to_dram) {
    const MmSpec sp = mm_spec(which, x, OFF_O, OFF_GU, OFF_DOWN0, OFF_DOWN1, OFF_M2);
    const bool in0_8 = (which == MM_O || which == MM_DOWN0 || which == MM_DOWN1);
    const uint32_t icb = in0_8 ? CB_IN08 : CB_IN0;
    const uint32_t wcb = sp.w_bf16 ? CB_W16 : CB_W8;
    const uint32_t itb = in0_8 ? T8 : T16;
    const uint32_t wtb = sp.w_bf16 ? T16 : T8;

    cb_point(icb, A + L1_IN0, V_RPB * sp.kt, itb);
    cb_point(wcb, A + sp.dst_off, sp.w_slots * sp.piece, wtb);
    cb_wait_front(icb, V_RPB * sp.kt);
    if (has_bias) {
        cb_point(CB_BIAS, A + L1_BIAS, 8, T16);
        cb_wait_front(CB_BIAS, sp.np);
    }

    const uint32_t xbase = cbase(CB_XRES);
    for (uint32_t ci = 0; ci < sp.np; ++ci) {
        const uint32_t col_addr = xbase + ci * V_RPB * T32;
        if (accum_res) {
            cb_point(CB_XRES, col_addr, V_RPB, T32);
            cb_reserve_back(CB_XRES, V_RPB);
            cb_push_back(CB_XRES, V_RPB);
            cb_wait_front(CB_XRES, V_RPB);
        }
        tile_regs_acquire();
        if (accum_res) {
            reconfig_data_format_srca(CB_XRES);
            copy_init(CB_XRES);
            for (uint32_t r = 0; r < V_RPB; ++r) copy_tile(CB_XRES, r, r);
            cb_pop_front(CB_XRES, V_RPB);
            mm_k<FID>(icb, wcb, 1, V_RPB, sp.kt, sp.piece, sp.nq);
            if (has_bias) {
                add_bcast_rows_acc_init(CB_CONST, CB_BIAS);
                for (uint32_t r = 0; r < V_RPB; ++r) add_bcast_rows_acc(CB_CONST, CB_BIAS, CST_ZERO, ci, r);
            }
        } else {
            load_row_bcast_init(CB_BIAS);
            for (uint32_t r = 0; r < V_RPB; ++r) load_row_bcast(CB_BIAS, ci, r);
            mm_k<FID>(icb, wcb, 1, V_RPB, sp.kt, sp.piece, sp.nq);
        }
        tile_regs_commit();

        cb_point(CB_XRES, col_addr, V_RPB, T32);
        cb_reserve_back(CB_XRES, V_RPB);
        tile_regs_wait();
        pack_reconfig_data_format(CB_XRES);
        for (uint32_t r = 0; r < V_RPB; ++r) pack_tile<true>(r, CB_XRES, r);
        tile_regs_release();
        cb_push_back(CB_XRES, V_RPB);
        cb_wait_front(CB_XRES, V_RPB);
        cb_pop_front(CB_XRES, V_RPB);
    }
    if (has_bias) cb_pop_front(CB_BIAS, sp.np);
    cb_pop_front(icb, V_RPB * sp.kt);

    // ALWAYS restore CB_XRES base back to xbase before returning!
    cb_point(CB_XRES, xbase, V_RPB * sp.np, T32);
    if (do_rms) {
        cb_reserve_back(CB_XRES, V_RPB * sp.np);
        cb_push_back(CB_XRES, V_RPB * sp.np);
        cb_wait_front(CB_XRES, V_RPB * sp.np);
        run_fused_rms(sp.np, xbase, to_dram, A);
        cb_pop_front(CB_XRES, V_RPB * sp.np);
    }
}

// 100% DST-fill (rp=8, ct=1) MM_QKV (bf16 IN0!) + Fused A|B|C 2D RoPE -> CB_O8 (bfp8)
W5_HOT void run_qkv(uint32_t x, uint32_t A) {
    const MmSpec sp = mm_spec(MM_QKV, x, OFF_O, OFF_GU, OFF_DOWN0, OFF_DOWN1, OFF_M2);
    cb_point(CB_IN0, A + L1_IN0, V_RPB * V_D, T16);
    cb_point(CB_W8, A + L1_W_QKV, sp.w_slots * sp.piece, T8);
    cb_point(CB_BIAS, A + L1_BIAS, 6, T16);
    cb_point(CB_QKV_R, A + L1_QKV_RAW, V_RPB * V_HD, T16);
    cb_point(CB_O8, A + L1_QKV_O8, 2 * V_RPB * V_HD, T8);
    cb_wait_front(CB_IN0, V_RPB * V_D);

    for (uint32_t ui = 0; ui < sp.np; ++ui) {
        const uint32_t u = sp.p0 + ui;
        const bool do_rope = (u < 2 * V_HEADS);
        cb_wait_front(CB_BIAS, V_HD);

        if (!do_rope) {
            cb_reserve_back(CB_O8, V_RPB * V_HD);
            for (uint32_t d = 0; d < V_HD; ++d) {
                tile_regs_acquire();
                load_row_bcast_init(CB_BIAS);
                for (uint32_t r = 0; r < V_RPB; ++r) load_row_bcast(CB_BIAS, d, r);
                mm_k<MM_FID>(CB_IN0, CB_W8, 1, V_RPB, V_D, sp.piece, sp.nq);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_O8);
                for (uint32_t r = 0; r < V_RPB; ++r) pack_tile<true>(r, CB_O8, r * V_HD + d);
                tile_regs_release();
            }
            cb_pop_front(CB_BIAS, V_HD);
            cb_push_back(CB_O8, V_RPB * V_HD);
        } else {
            cb_reserve_back(CB_QKV_R, V_RPB * V_HD);
            for (uint32_t d = 0; d < V_HD; ++d) {
                tile_regs_acquire();
                load_row_bcast_init(CB_BIAS);
                for (uint32_t r = 0; r < V_RPB; ++r) load_row_bcast(CB_BIAS, d, r);
                mm_k<MM_FID>(CB_IN0, CB_W8, 1, V_RPB, V_D, sp.piece, sp.nq);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_QKV_R);
                for (uint32_t r = 0; r < V_RPB; ++r) pack_tile<true>(r, CB_QKV_R, d * V_RPB + r);
                tile_regs_release();
            }
            cb_pop_front(CB_BIAS, V_HD);
            cb_push_back(CB_QKV_R, V_RPB * V_HD);
            cb_wait_front(CB_QKV_R, V_RPB * V_HD);

            cb_reserve_back(CB_O8, V_RPB * V_HD);
            // A_rot = A * cos_ab + B * (-sin_ab) (ALL 8 rows in ONE 8-tile acquire!)
            tile_regs_acquire();
            mul_acc_init<MathFidelity::HiFi2>(CB_QKV_R, CB_ROPE);
            for (uint32_t r = 0; r < V_RPB; ++r) {
                mul_acc<MathFidelity::HiFi2>(CB_QKV_R, CB_ROPE, r, r * 5 + 0, r);
                mul_acc<MathFidelity::HiFi2>(CB_QKV_R, CB_ROPE, V_RPB + r, r * 5 + 1, r);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_O8);
            for (uint32_t r = 0; r < V_RPB; ++r) pack_tile<true>(r, CB_O8, r * V_HD + 0);
            tile_regs_release();

            // B_rot = B * cos_ab + A * (+sin_ab)
            tile_regs_acquire();
            mul_acc_init<MathFidelity::HiFi2>(CB_QKV_R, CB_ROPE);
            for (uint32_t r = 0; r < V_RPB; ++r) {
                mul_acc<MathFidelity::HiFi2>(CB_QKV_R, CB_ROPE, V_RPB + r, r * 5 + 0, r);
                mul_acc<MathFidelity::HiFi2>(CB_QKV_R, CB_ROPE, r, r * 5 + 2, r);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_O8);
            for (uint32_t r = 0; r < V_RPB; ++r) pack_tile<true>(r, CB_O8, r * V_HD + 1);
            tile_regs_release();

            // C_rot = C * cos_c + (C @ P_ROPE) * sin_c_s
            cb_point(CB_G_TMP, A + L1_G_TMP, V_RPB, T16);
            cb_reserve_back(CB_G_TMP, V_RPB);
            tile_regs_acquire();
            mm_f_init<MathFidelity::LoFi>(CB_QKV_R, CB_CONST);
            for (uint32_t r = 0; r < V_RPB; ++r) {
                mm_f<MathFidelity::LoFi>(CB_QKV_R, CB_CONST, 2 * V_RPB + r, CST_ROPE_P, r);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_G_TMP);
            for (uint32_t r = 0; r < V_RPB; ++r) pack_tile<true>(r, CB_G_TMP, r);
            tile_regs_release();
            cb_push_back(CB_G_TMP, V_RPB);
            cb_wait_front(CB_G_TMP, V_RPB);

            tile_regs_acquire();
            mul_acc_init<MathFidelity::HiFi2>(CB_QKV_R, CB_ROPE);
            for (uint32_t r = 0; r < V_RPB; ++r) {
                mul_acc<MathFidelity::HiFi2>(CB_QKV_R, CB_ROPE, 2 * V_RPB + r, r * 5 + 3, r);
            }
            mul_acc_init<MathFidelity::HiFi2>(CB_G_TMP, CB_ROPE);
            for (uint32_t r = 0; r < V_RPB; ++r) {
                mul_acc<MathFidelity::HiFi2>(CB_G_TMP, CB_ROPE, r, r * 5 + 4, r);
            }
            tile_regs_commit();
            cb_pop_front(CB_G_TMP, V_RPB);
            cb_pop_front(CB_QKV_R, V_RPB * V_HD);
            tile_regs_wait();
            pack_reconfig_data_format(CB_O8);
            for (uint32_t r = 0; r < V_RPB; ++r) pack_tile<true>(r, CB_O8, r * V_HD + 2);
            tile_regs_release();
            cb_push_back(CB_O8, V_RPB * V_HD);
        }
    }
    cb_pop_front(CB_IN0, V_RPB * V_D);
}

// 100% DST-fill MM_GU (bf16 IN0!): ct=2 [up, gate], rp=4 (2 halves = 8 rows, pc=40, nq=1 -> 1 page/pair, ZERO G_TMP!)
W5_HOT void run_gu(uint32_t x, uint32_t A) {
    const MmSpec sp = mm_spec(MM_GU, x, OFF_O, OFF_GU, OFF_DOWN0, OFF_DOWN1, OFF_M2);
    const uint32_t pt = sp.ct * sp.piece;  // 80 tiles/page
    cb_point(CB_IN0, A + L1_IN0, V_RPB * V_D, T16);
    cb_point(CB_W8, A + L1_W_GU, sp.w_slots * pt, T8);
    cb_point(CB_BIAS, A + L1_BIAS, 8, T16);
    cb_wait_front(CB_IN0, V_RPB * V_D);

    cb_reserve_back(CB_HOWN, V_RPB * sp.np);
    for (uint32_t pi = 0; pi < sp.np; ++pi) {
        cb_wait_front(CB_BIAS, 2);
        cb_wait_front(CB_W8, pt);

        for (uint32_t h = 0; h < 2; ++h) {
            tile_regs_acquire();
            load_row_bcast_init(CB_BIAS);
            for (uint32_t rr = 0; rr < 4; ++rr) {
                load_row_bcast(CB_BIAS, 0, rr * 2 + 0);
                load_row_bcast(CB_BIAS, 1, rr * 2 + 1);
            }
            reconfig_data_format(CB_W8, CB_IN0);
            MATH((llk_math_matmul_init<MLP_FID, MM_THROTTLE, true>(CB_IN0, CB_W8, 0, 2, 4)));
            UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W8, 0, 2, 4, V_D)));
            UNPACK(({
                const uint32_t rbase = h * 4 * V_D;
                for (uint32_t k = 0; k < V_D; ++k) {
                    llk_unpack_AB_matmul(CB_IN0, CB_W8, rbase + k, 2 * k, 2, 4, V_D);
                }
            }));
            MATH((llk_math_matmul<MLP_FID, MM_THROTTLE, true>(0, 2, 4, V_D)));
            fast_swiglu_init();
            fast_swiglu(0); fast_swiglu(2); fast_swiglu(4); fast_swiglu(6);
            tile_regs_commit();
            if (h == 1) {
                cb_pop_front(CB_W8, pt);
                cb_pop_front(CB_BIAS, 2);
            }
            tile_regs_wait();
            pack_reconfig_data_format(CB_HOWN);
            for (uint32_t rr = 0; rr < 4; ++rr) {
                pack_tile<true>(rr * 2, CB_HOWN, (h * 4 + rr) * sp.np + pi);
            }
            tile_regs_release();
        }
    }
    cb_push_back(CB_HOWN, V_RPB * sp.np);
    cb_pop_front(CB_IN0, V_RPB * V_D);
}

// 96-core 2-Row Fused Window Attention (28 blocks): ZERO mask tiles, 2 rows x 2 keys per window!
W5_HOT void run_win_attn(uint32_t nqr, uint32_t A) {
    const uint32_t kv_tiles = 2 * nqr * V_HD;
    const uint32_t v_base = nqr * V_HD;
    const uint32_t n_win = nqr >> 1;  // 5 or 6 exact 64-patch windows

    cb_point(CB_Q8, A + L1_ATT_Q8, nqr * V_HD, T8);
    cb_point(CB_KV8, A + L1_ATT_KV8, kv_tiles, T8);
    cb_point(CB_SS, A + L1_WIN_SS, 6, T16);
    cb_point(CB_M, A + L1_WIN_M, 2, T16);
    cb_point(CB_OP, A + L1_WIN_OP, 4, T16);
    cb_point(CB_O8, A + L1_WIN_O8, nqr * V_HD, T8);

    cb_wait_front(CB_Q8, nqr * V_HD);
    cb_wait_front(CB_KV8, kv_tiles);
    cb_reserve_back(CB_O8, nqr * V_HD);

    for (uint32_t w = 0; w < n_win; ++w) {
        const uint32_t r0 = w * 2;

        // 1. 2-row x 2-key ROW_MOP S = Q[r0..r0+1] @ K[r0..r0+1]^T -> CB_SS[0..3] (NO mask!)
        cb_point(CB_SS, A + L1_WIN_SS, 4, T16);
        cb_reserve_back(CB_SS, 4);
        tile_regs_acquire();
        reconfig_data_format(CB_KV8, CB_Q8);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q8, CB_KV8, 1, 2, 2)));
        UNPACK((llk_unpack_AB_matmul_init(CB_Q8, CB_KV8, 1, 2, 2, V_HD)));
        UNPACK(({
            for (uint32_t d = 0; d < V_HD; ++d) {
                llk_unpack_AB_matmul(CB_Q8, CB_KV8, r0 * V_HD + d, d * nqr + r0, 2, 2, V_HD);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 2, 2, V_HD)));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_SS);
        for (uint32_t j = 0; j < 4; ++j) pack_tile<true>(j, CB_SS, j);
        tile_regs_release();
        cb_push_back(CB_SS, 4);
        cb_wait_front(CB_SS, 4);

        // 2. Both rows' RowMax -> CB_M[0..1]
        reconfig_data_format(CB_SS, CB_CONST);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
        cb_reserve_back(CB_M, 2);
        tile_regs_acquire();
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, 0, CST_ONES, 0);
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, 1, CST_ONES, 0);
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, 2, CST_ONES, 1);
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, 3, CST_ONES, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_M);
        pack_tile<true>(0, CB_M, 0);
        pack_tile<true>(1, CB_M, 1);
        tile_regs_release();
        reduce_uninit();
        cb_push_back(CB_M, 2);
        cb_wait_front(CB_M, 2);

        // 3. P = exp(S - m) for both rows -> CB_OP[0..3]
        cb_reserve_back(CB_OP, 4);
        tile_regs_acquire();
        sub_bcast_cols_init(CB_SS, CB_M);
        sub_bcast_cols(CB_SS, CB_M, 0, 0, 0);
        sub_bcast_cols(CB_SS, CB_M, 1, 0, 1);
        sub_bcast_cols(CB_SS, CB_M, 2, 1, 2);
        sub_bcast_cols(CB_SS, CB_M, 3, 1, 3);
        fast_exp21_init();
        fast_exp21(0); fast_exp21(1); fast_exp21(2); fast_exp21(3);
        tile_regs_commit();
        cb_pop_front(CB_SS, 4);
        cb_pop_front(CB_M, 2);
        tile_regs_wait();
        pack_reconfig_data_format(CB_OP);
        for (uint32_t j = 0; j < 4; ++j) pack_tile<true>(j, CB_OP, j);
        tile_regs_release();
        cb_push_back(CB_OP, 4);
        cb_wait_front(CB_OP, 4);

        // 4. Fused 2-row P @ V (DST 0..5) + P @ ONES + recip (DST 6..7) in ONE 8-tile acquire!
        cb_point(CB_SS, A + L1_WIN_SS, 6, T16);
        cb_reserve_back(CB_SS, 6);
        cb_reserve_back(CB_M, 2);
        tile_regs_acquire();
        reconfig_data_format(CB_KV8, CB_OP);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_OP, CB_KV8, 0, V_HD, 2)));
        UNPACK((llk_unpack_AB_matmul_init(CB_OP, CB_KV8, 0, V_HD, 2, 2)));
        UNPACK(({
            for (uint32_t j = 0; j < 2; ++j) {
                llk_unpack_AB_matmul(CB_OP, CB_KV8, j, v_base + (r0 + j) * V_HD, V_HD, 2, 2);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, V_HD, 2, 2)));
        mm_f_init<MathFidelity::LoFi>(CB_OP, CB_CONST);
        mm_f<MathFidelity::LoFi>(CB_OP, CB_CONST, 0, CST_ONES, 6);
        mm_f<MathFidelity::LoFi>(CB_OP, CB_CONST, 1, CST_ONES, 6);
        mm_f<MathFidelity::LoFi>(CB_OP, CB_CONST, 2, CST_ONES, 7);
        mm_f<MathFidelity::LoFi>(CB_OP, CB_CONST, 3, CST_ONES, 7);
        fast_recip_init();
        fast_recip(6, VectorMode::C);
        fast_recip(7, VectorMode::C);
        tile_regs_commit();
        cb_pop_front(CB_OP, 4);
        tile_regs_wait();
        pack_reconfig_data_format(CB_SS);
        for (uint32_t i = 0; i < 6; ++i) pack_tile<true>(i, CB_SS, i);
        pack_reconfig_data_format(CB_M);
        pack_tile<true>(6, CB_M, 0);
        pack_tile<true>(7, CB_M, 1);
        tile_regs_release();
        cb_push_back(CB_SS, 6);
        cb_push_back(CB_M, 2);
        cb_wait_front(CB_SS, 6);
        cb_wait_front(CB_M, 2);

        // 5. O * inv_l for both rows -> CB_O8[r0*3 .. (r0+2)*3 - 1]!
        tile_regs_acquire();
        mul_bcast_cols_acc2_init(CB_SS, CB_M);
        for (uint32_t d = 0; d < V_HD; ++d) {
            mul_bcast_cols_acc2(CB_SS, CB_M, d, 0, d);
            mul_bcast_cols_acc2(CB_SS, CB_M, V_HD + d, 1, V_HD + d);
        }
        tile_regs_commit();
        cb_pop_front(CB_SS, 6);
        cb_pop_front(CB_M, 2);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O8);
        for (uint32_t i = 0; i < 6; ++i) pack_tile<true>(i, CB_O8, r0 * V_HD + i);
        tile_regs_release();
    }

    cb_push_back(CB_O8, nqr * V_HD);
    cb_pop_front(CB_Q8, nqr * V_HD);
    cb_pop_front(CB_KV8, kv_tiles);
}

// 96-core 4-Row Blocked Full Attention (4 blocks {7, 15, 23, 31}): 4 chunks x 8 keys/cam, ZERO masks!
W5_HOT void run_full_attn(uint32_t nqr, uint32_t A) {
    constexpr uint32_t CH_T = 2 * FULL_KC * V_HD;  // 48 bfp8 tiles/chunk
    constexpr uint32_t V_BASE = FULL_KC * V_HD;    // 24

    cb_point(CB_Q8, A + L1_ATT_Q8, nqr * V_HD, T8);
    cb_point(CB_KV8, A + L1_ATT_KV8, 2 * CH_T, T8);
    cb_point(CB_SS, A + L1_FA_SS, 4 * FULL_KC, T16);
    cb_point(CB_M, A + L1_FA_M, FULL_CH * nqr, T16);
    cb_point(CB_PL, A + L1_FA_PL, FULL_CH * nqr, T32);
    cb_point(CB_OP, A + L1_FA_OP, FULL_CH * nqr * V_HD, T16);
    cb_point(CB_O8, A + L1_FA_O8, nqr * V_HD, T8);
    cb_point(CB_G_TMP, A + L1_FA_D, FULL_CH, T16);

    cb_wait_front(CB_Q8, nqr * V_HD);
    cb_reserve_back(CB_PL, FULL_CH * nqr);
    cb_reserve_back(CB_OP, FULL_CH * nqr * V_HD);

    for (uint32_t ch = 0; ch < FULL_CH; ++ch) {
        cb_wait_front(CB_KV8, CH_T);

        for (uint32_t rq0 = 0; rq0 < nqr; rq0 += 4) {
            const uint32_t br = (rq0 + 4 <= nqr) ? 4u : (nqr - rq0);  // 4 or 2
            cb_point(CB_SS, A + L1_FA_SS, br * FULL_KC, T16);
            cb_reserve_back(CB_SS, br * FULL_KC);
            for (uint32_t j0 = 0; j0 < FULL_KC; j0 += 2) {
                tile_regs_acquire();
                reconfig_data_format(CB_KV8, CB_Q8);
                MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q8, CB_KV8, 1, 2, br)));
                UNPACK((llk_unpack_AB_matmul_init(CB_Q8, CB_KV8, 1, 2, br, V_HD)));
                UNPACK(({
                    for (uint32_t d = 0; d < V_HD; ++d) {
                        llk_unpack_AB_matmul(CB_Q8, CB_KV8, rq0 * V_HD + d, d * FULL_KC + j0, 2, br, V_HD);
                    }
                }));
                MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 2, br, V_HD)));
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_SS);
                for (uint32_t rr = 0; rr < br; ++rr) {
                    pack_tile<true>(rr * 2 + 0, CB_SS, rr * FULL_KC + j0 + 0);
                    pack_tile<true>(rr * 2 + 1, CB_SS, rr * FULL_KC + j0 + 1);
                }
                tile_regs_release();
            }
            cb_push_back(CB_SS, br * FULL_KC);
            cb_wait_front(CB_SS, br * FULL_KC);

            reconfig_data_format(CB_SS, CB_CONST);
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
            cb_reserve_back(CB_M, br);
            tile_regs_acquire();
            for (uint32_t rr = 0; rr < br; ++rr) {
                for (uint32_t j = 0; j < FULL_KC; ++j) {
                    reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, rr * FULL_KC + j, CST_ONES, rr);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_M);
            for (uint32_t rr = 0; rr < br; ++rr) pack_tile<true>(rr, CB_M, rr);
            tile_regs_release();
            reduce_uninit();
            cb_push_back(CB_M, br);
            cb_wait_front(CB_M, ch * nqr + rq0 + br);

            cb_point(CB_QKV_R, A + L1_FA_P, 2 * FULL_KC, T16);
            for (uint32_t rr0 = 0; rr0 < br; rr0 += 2) {
                cb_reserve_back(CB_QKV_R, 2 * FULL_KC);
                for (uint32_t rr = 0; rr < 2; ++rr) {
                    tile_regs_acquire();
                    sub_bcast_cols_init(CB_SS, CB_M);
                    for (uint32_t j = 0; j < FULL_KC; ++j) {
                        sub_bcast_cols(CB_SS, CB_M, (rr0 + rr) * FULL_KC + j, ch * nqr + rq0 + rr0 + rr, j);
                    }
                    fast_exp21_init();
                    for (uint32_t j = 0; j < FULL_KC; ++j) fast_exp21(j);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_QKV_R);
                    for (uint32_t j = 0; j < FULL_KC; ++j) pack_tile<true>(j, CB_QKV_R, rr * FULL_KC + j);
                    tile_regs_release();
                }
                cb_push_back(CB_QKV_R, 2 * FULL_KC);
                cb_wait_front(CB_QKV_R, 2 * FULL_KC);

                tile_regs_acquire();
                reconfig_data_format(CB_KV8, CB_QKV_R);
                MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_QKV_R, CB_KV8, 0, V_HD, 2)));
                UNPACK((llk_unpack_AB_matmul_init(CB_QKV_R, CB_KV8, 0, V_HD, 2, FULL_KC)));
                UNPACK(({
                    for (uint32_t j = 0; j < FULL_KC; ++j) {
                        llk_unpack_AB_matmul(CB_QKV_R, CB_KV8, j, V_BASE + j * V_HD, V_HD, 2, FULL_KC);
                    }
                }));
                MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, V_HD, 2, FULL_KC)));
                mm_f_init<MathFidelity::LoFi>(CB_QKV_R, CB_CONST);
                for (uint32_t rr = 0; rr < 2; ++rr) {
                    for (uint32_t j = 0; j < FULL_KC; ++j) {
                        mm_f<MathFidelity::LoFi>(CB_QKV_R, CB_CONST, rr * FULL_KC + j, CST_ONES, 6 + rr);
                    }
                }
                tile_regs_commit();
                cb_pop_front(CB_QKV_R, 2 * FULL_KC);
                tile_regs_wait();
                pack_reconfig_data_format(CB_OP);
                for (uint32_t rr = 0; rr < 2; ++rr) {
                    for (uint32_t d = 0; d < V_HD; ++d) {
                        pack_tile<true>(rr * V_HD + d, CB_OP, (ch * nqr + rq0 + rr0 + rr) * V_HD + d);
                    }
                }
                pack_reconfig_data_format(CB_PL);
                for (uint32_t rr = 0; rr < 2; ++rr) {
                    pack_tile<true>(6 + rr, CB_PL, ch * nqr + rq0 + rr0 + rr);
                }
                tile_regs_release();
            }
            cb_pop_front(CB_SS, br * FULL_KC);
        }
        cb_pop_front(CB_KV8, CH_T);
    }
    cb_push_back(CB_PL, FULL_CH * nqr);
    cb_push_back(CB_OP, FULL_CH * nqr * V_HD);
    cb_wait_front(CB_PL, FULL_CH * nqr);
    cb_wait_front(CB_OP, FULL_CH * nqr * V_HD);

    // Final 4-way merge over ch = 0..3 for all nqr rows!
    cb_reserve_back(CB_O8, nqr * V_HD);
    for (uint32_t rq = 0; rq < nqr; ++rq) {
        cb_reserve_back(CB_G_TMP, FULL_CH);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_M);
        copy_init(CB_M);
        copy_tile(CB_M, rq, 0);
        for (uint32_t ch = 0; ch < FULL_CH; ++ch) copy_tile(CB_M, ch * nqr + rq, 1 + ch);
        binary_max_tile_init();
        for (uint32_t ch = 1; ch < FULL_CH; ++ch) binary_max_tile(0, 1 + ch, 0, VectorMode::C);
        sub_binary_tile_init();
        for (uint32_t ch = 0; ch < FULL_CH; ++ch) sub_binary_tile(1 + ch, 0, 1 + ch, VectorMode::C);
        fast_exp21_init();
        for (uint32_t ch = 0; ch < FULL_CH; ++ch) fast_exp21(1 + ch, VectorMode::C);

        reconfig_data_format_srca(CB_PL);
        copy_init(CB_PL);
        copy_tile(CB_PL, rq, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0, VectorMode::C);
        for (uint32_t ch = 1; ch < FULL_CH; ++ch) {
            copy_tile(CB_PL, ch * nqr + rq, 7);
            mul_binary_tile_init();
            mul_binary_tile(7, 1 + ch, 7, VectorMode::C);
            add_binary_tile_init();
            add_binary_tile(0, 7, 0, VectorMode::C);
        }
        fast_recip_init();
        fast_recip(0, VectorMode::C);
        mul_binary_tile_init();
        for (uint32_t ch = 0; ch < FULL_CH; ++ch) mul_binary_tile(1 + ch, 0, 1 + ch, VectorMode::C);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_G_TMP);
        for (uint32_t ch = 0; ch < FULL_CH; ++ch) pack_tile<true>(1 + ch, CB_G_TMP, ch);
        tile_regs_release();
        cb_push_back(CB_G_TMP, FULL_CH);
        cb_wait_front(CB_G_TMP, FULL_CH);

        tile_regs_acquire();
        mul_bcast_cols_acc2_init(CB_OP, CB_G_TMP);
        for (uint32_t ch = 0; ch < FULL_CH; ++ch) {
            for (uint32_t d = 0; d < V_HD; ++d) {
                mul_bcast_cols_acc2(CB_OP, CB_G_TMP, (ch * nqr + rq) * V_HD + d, ch, d);
            }
        }
        tile_regs_commit();
        cb_pop_front(CB_G_TMP, FULL_CH);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O8);
        for (uint32_t d = 0; d < V_HD; ++d) pack_tile<true>(d, CB_O8, rq * V_HD + d);
        tile_regs_release();
    }
    cb_push_back(CB_O8, nqr * V_HD);
    cb_pop_front(CB_M, FULL_CH * nqr);
    cb_pop_front(CB_PL, FULL_CH * nqr);
    cb_pop_front(CB_OP, FULL_CH * nqr * V_HD);
    cb_pop_front(CB_Q8, nqr * V_HD);
}

// Merger M0 (with exact erf GELU) / M2 (no act): ct=4, rpb=2 -> 8/8 DST tiles!
W5_HOT void run_merger_mm(uint32_t which, uint32_t x, uint32_t A, bool do_gelu) {
    const MmSpec sp = mm_spec(which, x, OFF_O, OFF_GU, OFF_DOWN0, OFF_DOWN1, OFF_M2);
    cb_point(CB_IN0, A + L1_IN0, M_RPB * M_D, T16);
    cb_point(CB_W8, A + L1_W_MERG, sp.w_slots * 4 * sp.piece, T8);
    cb_point(CB_BIAS, A + L1_BIAS, 8, T16);
    cb_point(CB_O16, A + L1_MERG_O16, 2 * M_RPB * 4, T16);
    cb_wait_front(CB_IN0, M_RPB * M_D);

    for (uint32_t qi = 0; qi < sp.np; ++qi) {
        cb_wait_front(CB_BIAS, 4);
        cb_reserve_back(CB_O16, M_RPB * 4);
        tile_regs_acquire();
        load_row_bcast_init(CB_BIAS);
        for (uint32_t r = 0; r < M_RPB; ++r) {
            for (uint32_t t = 0; t < 4; ++t) load_row_bcast(CB_BIAS, t, r * 4 + t);
        }
        mm_k<MM_FID>(CB_IN0, CB_W8, 4, M_RPB, M_D, sp.piece, sp.nq);
        if (do_gelu) {
            gelu_tile_init<false>();
            for (uint32_t i = 0; i < M_RPB * 4; ++i) gelu_tile<false>(i);
        }
        tile_regs_commit();
        cb_pop_front(CB_BIAS, 4);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O16);
        for (uint32_t i = 0; i < M_RPB * 4; ++i) pack_tile<true>(i, CB_O16, i);
        tile_regs_release();
        cb_push_back(CB_O16, M_RPB * 4);
    }
    cb_pop_front(CB_IN0, M_RPB * M_D);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN08, CB_W8, CB_O8);
    cb_wait_front(CB_CONST, 4);

    const uint32_t x = get_arg_val<uint32_t>(0);
    const uint32_t y = get_arg_val<uint32_t>(1);
    const uint32_t lin = y * NCOL + x;
    const uint32_t A = cbase(CB_ARENA);

    if (y < V_NB) {
        cb_wait_front(CB_ROPE, V_RPB * 5);
        run_xres_mm<MathFidelity::HiFi3>(MM_PATCH, x, A, false, true, true, false);
    }

    const uint32_t nqr = (lin < ATT_NCORES) ? att_nqr((lin % (V_HEADS * ATT_G)) % ATT_G) : 0u;
    for (uint32_t l = 0; l < V_L; ++l) {
        if (y < V_NB) run_qkv(x, A);
        if (lin < ATT_NCORES) {
            if (((FULL_MASK >> l) & 1u) != 0) {
                run_full_attn(nqr, A);
            } else {
                run_win_attn(nqr, A);
            }
        }
        if (y < V_NB) {
            run_xres_mm<MM_FID>(MM_O, x, A, true, true, true, false);
            run_gu(x, A);
            run_xres_mm<MLP_FID>(MM_DOWN0, x, A, true, false, false, false);
            run_xres_mm<MLP_FID>(MM_DOWN1, x, A, true, true, true, (l == V_L - 1));
        }
    }

    if (y < M_NB) {
        run_merger_mm(MM_M0, x, A, true);
        run_merger_mm(MM_M2, x, A, false);
    }

    if (y < V_NB) cb_pop_front(CB_ROPE, V_RPB * 5);
    cb_pop_front(CB_CONST, 4);
}
