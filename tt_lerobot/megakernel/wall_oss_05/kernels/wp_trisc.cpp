// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (W05_PREFIX) TRISC:
//   - RPB=3, ct=2 (6 DST tiles) across QKV, O, GU, DOWN0, DOWN1, KV35
//   - Exact split-half mRoPE + fp64 T_l / D_l k_bias tables
//   - 80-core 1/2/3-chunk Flash Causal Attention (up to PT=24 = 768 prefix tokens!)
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
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "wp_defs.hpp"

using namespace w05;
using namespace wp;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t EPS_L = get_compile_time_arg_val(CT_EPS_L);
constexpr uint32_t INV_LD = get_compile_time_arg_val(CT_INV_LD);
constexpr uint32_t OFF_O = get_compile_time_arg_val(CT_OFF_O);
constexpr uint32_t OFF_GU = get_compile_time_arg_val(CT_OFF_GU);
constexpr uint32_t OFF_DOWN0 = get_compile_time_arg_val(CT_OFF_DOWN0);
constexpr uint32_t OFF_DOWN1 = get_compile_time_arg_val(CT_OFF_DOWN1);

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
constexpr MathFidelity MLP_FID = (MM_FID == MathFidelity::HiFi2) ? MathFidelity::LoFi : MM_FID;
#endif
#ifdef W05_GU_FID
constexpr MathFidelity GU_FID = static_cast<MathFidelity>(W05_GU_FID);
#else
constexpr MathFidelity GU_FID = MLP_FID;
#endif
#ifdef W05_DN_FID
constexpr MathFidelity DN_FID = static_cast<MathFidelity>(W05_DN_FID);
#else
constexpr MathFidelity DN_FID = (MM_FID == MathFidelity::HiFi3) ? MathFidelity::HiFi2 : MLP_FID;
#endif
#ifdef W05_HI3_L0
constexpr uint32_t HI3_L0 = W05_HI3_L0;
#else
// Precision-roofline schedule for mm_fidelity=2: HiFi3 on late QKV/O/L35 (l>=24) & HiFi2 on late GU (l>=30)
// eliminates bf16 SrcB[0] truncation bias on late proprioception tokens while keeping early MLP at LoFi speed!
constexpr uint32_t HI3_L0 = (MM_FID == MathFidelity::HiFi2) ? 24u : 0u;
#endif
#ifdef W05_HI3_GU_FID
constexpr MathFidelity HI3_GU_FID = static_cast<MathFidelity>(W05_HI3_GU_FID);
#else
constexpr MathFidelity HI3_GU_FID = MathFidelity::HiFi2;
#endif
#ifdef W05_GU_L0
constexpr uint32_t GU_L0 = W05_GU_L0;
#else
constexpr uint32_t GU_L0 = (MM_FID == MathFidelity::HiFi2) ? 30u : HI3_L0;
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
ALWI void add_acc_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::NONE, MathFidelity::LoFi>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void add_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWADD, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}
ALWI void load_row_bcast_init(uint32_t cb) {
    reconfig_data_format(cb, cb);
    unary_bcast_init<BroadcastType::ROW>(cb);
}
ALWI void load_row_bcast(uint32_t cb, uint32_t tile, uint32_t dst) {
    unary_bcast<BroadcastType::ROW>(cb, tile, dst);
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
ALWI void mm_f_init(uint32_t a, uint32_t b) {
    reconfig_data_format(b, a);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE>(a, b, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(a, b, 0, 1, 1)));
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

W5_HOT void run_fused_rms(uint32_t np_c, uint32_t xbase, bool out_bfp8, uint32_t A) {
    const uint32_t n_own = np_c * 2;
    cb_point(CB_STAT, A + L1_RMS_STAT, RPB, T32);
    cb_point(CB_R, A + L1_RMS_R, RPB * NCOL, T32);
    cb_point(CB_BIAS, A + L1_BIAS, 16, T16);

    cb_point(CB_OACC, xbase, RPB * n_own, T32);
    cb_reserve_back(CB_OACC, RPB * n_own);
    cb_push_back(CB_OACC, RPB * n_own);
    cb_wait_front(CB_OACC, RPB * n_own);

    cb_reserve_back(CB_STAT, RPB);
    tile_regs_acquire();
    mul_acc_init(CB_OACC, CB_OACC);
    for (uint32_t r = 0; r < RPB; ++r) {
        for (uint32_t pi = 0; pi < np_c; ++pi) {
            for (uint32_t t = 0; t < 2; ++t) {
                const uint32_t idx = pi * 6 + r * 2 + t;
                mul_acc(CB_OACC, CB_OACC, idx, idx, r);
            }
        }
    }
    tile_regs_commit();
    cb_pop_front(CB_OACC, RPB * n_own);
    tile_regs_wait();
    pack_reconfig_data_format(CB_STAT);
    for (uint32_t r = 0; r < RPB; ++r) pack_tile<true>(r, CB_STAT, r);
    tile_regs_release();
    cb_push_back(CB_STAT, RPB);

    cb_point(CB_M, A + L1_RMS_SCR, RPB, T16);
    cb_wait_front(CB_R, RPB * NCOL);
    cb_reserve_back(CB_M, RPB);
    tile_regs_acquire();
    mm_f_init<MathFidelity::LoFi>(CB_R, CB_CONST);
    for (uint32_t r = 0; r < RPB; ++r) {
        for (uint32_t u = 0; u < NCOL; ++u) mm_f<MathFidelity::LoFi>(CB_R, CB_CONST, u * RPB + r, CST_ONES, r);
    }
    fast_rsqrt_init();
    for (uint32_t r = 0; r < RPB; ++r) fast_rms_rsqrt<INV_LD, EPS_L>(r, VectorMode::C);
    tile_regs_commit();
    cb_pop_front(CB_R, RPB * NCOL);
    tile_regs_wait();
    pack_reconfig_data_format(CB_M);
    for (uint32_t r = 0; r < RPB; ++r) pack_tile<true>(r, CB_M, r);
    tile_regs_release();
    cb_push_back(CB_M, RPB);
    cb_wait_front(CB_M, RPB);

    // 1-Pass FPU mul_bcast_cols (XRES * rstd) + hoisted gamma mul (3 rows x 2 cols = 6 DST tiles + 2 gammas = 8!)
    cb_point(CB_OACC, xbase, RPB * n_own, T32);
    cb_reserve_back(CB_OACC, RPB * n_own);
    cb_push_back(CB_OACC, RPB * n_own);
    cb_wait_front(CB_OACC, RPB * n_own);

    const uint32_t ocb = out_bfp8 ? CB_O8 : CB_O16;
    const uint32_t otb = out_bfp8 ? T8 : T16;
    cb_point(ocb, A + L1_RMS_O16, RPB * n_own, otb);
    cb_wait_front(CB_BIAS, n_own);
    cb_reserve_back(ocb, RPB * n_own);
    for (uint32_t pi = 0; pi < np_c; ++pi) {
        tile_regs_acquire();
        mul_bcast_cols_acc2_init(CB_OACC, CB_M);
        for (uint32_t r = 0; r < RPB; ++r) {
            mul_bcast_cols_acc2(CB_OACC, CB_M, pi * 6 + r * 2 + 0, r, r * 2 + 0);
            mul_bcast_cols_acc2(CB_OACC, CB_M, pi * 6 + r * 2 + 1, r, r * 2 + 1);
        }
        load_row_bcast_init(CB_BIAS);
        load_row_bcast(CB_BIAS, pi * 2 + 0, 6);
        load_row_bcast(CB_BIAS, pi * 2 + 1, 7);
        mul_binary_tile_init();
        for (uint32_t r = 0; r < RPB; ++r) {
            mul_binary_tile(r * 2 + 0, 6, r * 2 + 0);
            mul_binary_tile(r * 2 + 1, 7, r * 2 + 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(ocb);
        for (uint32_t r = 0; r < RPB; ++r) {
            pack_tile<true>(r * 2 + 0, ocb, r * n_own + pi * 2 + 0);
            pack_tile<true>(r * 2 + 1, ocb, r * n_own + pi * 2 + 1);
        }
        tile_regs_release();
    }
    cb_pop_front(CB_OACC, RPB * n_own);
    cb_pop_front(CB_M, RPB);
    cb_pop_front(CB_BIAS, n_own);
    cb_push_back(ocb, RPB * n_own);
}

W5_OS void run_embed_trisc(uint32_t np_c, uint32_t xbase, uint32_t A) {
    const uint32_t n_own = np_c * 2;
    cb_point(CB_EMB_IN, A + L1_RMS_O16, RPB * n_own, T16);
    cb_wait_front(CB_EMB_IN, RPB * n_own);
    for (uint32_t pi = 0; pi < np_c; ++pi) {
        tile_regs_acquire();
        reconfig_data_format_srca(CB_EMB_IN);
        copy_init(CB_EMB_IN);
        for (uint32_t i = 0; i < 6; ++i) copy_tile(CB_EMB_IN, pi * 6 + i, i);
        tile_regs_commit();
        cb_point(CB_XRES, xbase + pi * 6 * T32, 6, T32);
        cb_reserve_back(CB_XRES, 6);
        tile_regs_wait();
        pack_reconfig_data_format(CB_XRES);
        for (uint32_t i = 0; i < 6; ++i) pack_tile<true>(i, CB_XRES, i);
        tile_regs_release();
        cb_push_back(CB_XRES, 6);
        cb_wait_front(CB_XRES, 6);
        cb_pop_front(CB_XRES, 6);
    }
    cb_pop_front(CB_EMB_IN, RPB * n_own);
    cb_point(CB_XRES, xbase, RPB * n_own, T32);
    run_fused_rms(np_c, xbase, false, A);
}

// Split-half mRoPE over RPB=3 rows x 4 hd = 12 tiles (2 acquires: rows 0..1 [8 tiles], row 2 [4 tiles])
W5_HOT void apply_mrope(uint32_t dst_cb) {
    cb_wait_front(CB_QKV_R, 12);
    cb_reserve_back(dst_cb, 12);
    // Rows 0 and 1 (8 tiles)
    tile_regs_acquire();
    mul_acc_init<MathFidelity::HiFi2>(CB_QKV_R, CB_ROPE);
    for (uint32_t r = 0; r < 2; ++r) {
        const uint32_t rb = r * 4, cs = r * 8;
        for (uint32_t d = 0; d < 2; ++d) {
            mul_acc<MathFidelity::HiFi2>(CB_QKV_R, CB_ROPE, rb + d, cs + d, rb + d);
            mul_acc<MathFidelity::HiFi2>(CB_QKV_R, CB_ROPE, rb + d + 2, cs + 4 + d, rb + d);
            mul_acc<MathFidelity::HiFi2>(CB_QKV_R, CB_ROPE, rb + d + 2, cs + 2 + d, rb + d + 2);
            mul_acc<MathFidelity::HiFi2>(CB_QKV_R, CB_ROPE, rb + d, cs + 6 + d, rb + d + 2);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(dst_cb);
    for (uint32_t i = 0; i < 8; ++i) pack_tile<true>(i, dst_cb, i);
    tile_regs_release();

    // Row 2 (4 tiles)
    tile_regs_acquire();
    mul_acc_init<MathFidelity::HiFi2>(CB_QKV_R, CB_ROPE);
    {
        const uint32_t rb = 8, cs = 16;
        for (uint32_t d = 0; d < 2; ++d) {
            mul_acc<MathFidelity::HiFi2>(CB_QKV_R, CB_ROPE, rb + d, cs + d, d);
            mul_acc<MathFidelity::HiFi2>(CB_QKV_R, CB_ROPE, rb + d + 2, cs + 4 + d, d);
            mul_acc<MathFidelity::HiFi2>(CB_QKV_R, CB_ROPE, rb + d + 2, cs + 2 + d, d + 2);
            mul_acc<MathFidelity::HiFi2>(CB_QKV_R, CB_ROPE, rb + d, cs + 6 + d, d + 2);
        }
    }
    tile_regs_commit();
    cb_pop_front(CB_QKV_R, 12);
    tile_regs_wait();
    pack_reconfig_data_format(dst_cb);
    for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, dst_cb, 8 + i);
    tile_regs_release();
    cb_push_back(dst_cb, 12);
}

W5_HOT void add_12_tiles(uint32_t src_a, uint32_t src_b, uint32_t b_off, uint32_t dst_cb) {
    cb_reserve_back(dst_cb, 12);
    // Tiles 0..7
    tile_regs_acquire();
    add_acc_init(src_a, src_b);
    for (uint32_t i = 0; i < 8; ++i) add_acc(src_a, src_b, i, b_off + i, i);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(dst_cb);
    for (uint32_t i = 0; i < 8; ++i) pack_tile<true>(i, dst_cb, i);
    tile_regs_release();
    // Tiles 8..11
    tile_regs_acquire();
    add_acc_init(src_a, src_b);
    for (uint32_t i = 0; i < 4; ++i) add_acc(src_a, src_b, 8 + i, b_off + 8 + i, i);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(dst_cb);
    for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, dst_cb, 8 + i);
    tile_regs_release();
    cb_push_back(dst_cb, 12);
}

template <MathFidelity QFID>
W5_HOT void run_qkv(uint32_t x, bool kv_only, uint32_t A) {
    const MmSpec sp = mm_spec(kv_only ? MM_KV35 : MM_QKV, x, OFF_O, OFF_GU, OFF_DOWN0, OFF_DOWN1);
    cb_point(CB_IN0, A + L1_IN0, RPB * L_D, T16);
    cb_point(CB_W8, A + L1_W_STD, sp.w_slots * sp.ct * sp.piece, T8);
    cb_point(CB_BIAS, A + L1_BIAS, 16, T16);
    cb_point(CB_TD, A + L1_TD, 24, T16);
    cb_point(CB_QKV_R, A + L1_QR, 12, T16);
    cb_point(CB_K_ROT, A + L1_KR, 12, T16);
    cb_point(CB_O16, A + L1_QO16, 24, T16);
    cb_point(CB_O8, A + L1_QO8, 24, T8);
    cb_wait_front(CB_IN0, RPB * L_D);

    for (uint32_t hi = 0; hi < sp.np; ++hi) {
        const uint32_t h = sp.p0 + hi;
        const bool is_q = (!kv_only && h < L_HQ);
        const bool is_k = kv_only ? (h < L_HKV) : (h >= L_HQ && h < L_HQ + L_HKV);

        if (is_q) {
            cb_wait_front(CB_BIAS, L_HD);
            cb_reserve_back(CB_QKV_R, 12);
            for (uint32_t sb = 0; sb < 2; ++sb) {
                tile_regs_acquire();
                load_row_bcast_init(CB_BIAS);
                for (uint32_t r = 0; r < RPB; ++r) {
                    load_row_bcast(CB_BIAS, sb * 2 + 0, r * 2 + 0);
                    load_row_bcast(CB_BIAS, sb * 2 + 1, r * 2 + 1);
                }
                mm_k<QFID>(CB_IN0, CB_W8, 2, RPB, L_D, sp.piece, sp.nq);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_QKV_R);
                for (uint32_t r = 0; r < RPB; ++r) {
                    pack_tile<true>(r * 2 + 0, CB_QKV_R, r * L_HD + sb * 2 + 0);
                    pack_tile<true>(r * 2 + 1, CB_QKV_R, r * L_HD + sb * 2 + 1);
                }
                tile_regs_release();
            }
            cb_pop_front(CB_BIAS, L_HD);
            cb_push_back(CB_QKV_R, 12);
            apply_mrope(CB_O16);
        } else if (is_k) {
            cb_reserve_back(CB_QKV_R, 12);
            for (uint32_t sb = 0; sb < 2; ++sb) {
                tile_regs_acquire();
                mm_k<QFID>(CB_IN0, CB_W8, 2, RPB, L_D, sp.piece, sp.nq);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_QKV_R);
                for (uint32_t r = 0; r < RPB; ++r) {
                    pack_tile<true>(r * 2 + 0, CB_QKV_R, r * L_HD + sb * 2 + 0);
                    pack_tile<true>(r * 2 + 1, CB_QKV_R, r * L_HD + sb * 2 + 1);
                }
                tile_regs_release();
            }
            cb_push_back(CB_QKV_R, 12);
            apply_mrope(CB_K_ROT);

            const uint32_t ntd = kv_only ? 12u : 24u;
            cb_wait_front(CB_K_ROT, 12);
            cb_wait_front(CB_TD, ntd);
            add_12_tiles(CB_K_ROT, CB_TD, 0, CB_O8);
            if (!kv_only) add_12_tiles(CB_K_ROT, CB_TD, 12, CB_O16);
            cb_pop_front(CB_K_ROT, 12);
            cb_pop_front(CB_TD, ntd);
        } else {
            cb_wait_front(CB_BIAS, L_HD);
            cb_reserve_back(CB_O8, 12);
            for (uint32_t sb = 0; sb < 2; ++sb) {
                tile_regs_acquire();
                load_row_bcast_init(CB_BIAS);
                for (uint32_t r = 0; r < RPB; ++r) {
                    load_row_bcast(CB_BIAS, sb * 2 + 0, r * 2 + 0);
                    load_row_bcast(CB_BIAS, sb * 2 + 1, r * 2 + 1);
                }
                mm_k<QFID>(CB_IN0, CB_W8, 2, RPB, L_D, sp.piece, sp.nq);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_O8);
                for (uint32_t r = 0; r < RPB; ++r) {
                    pack_tile<true>(r * 2 + 0, CB_O8, r * L_HD + sb * 2 + 0);
                    pack_tile<true>(r * 2 + 1, CB_O8, r * L_HD + sb * 2 + 1);
                }
                tile_regs_release();
            }
            cb_pop_front(CB_BIAS, L_HD);
            cb_push_back(CB_O8, 12);
        }
    }
    cb_pop_front(CB_IN0, RPB * L_D);
}

template <MathFidelity FID>
W5_HOT void run_xres_mm(uint32_t which, uint32_t x, uint32_t xbase, bool do_rms, bool rms_bfp8, uint32_t A) {
    const MmSpec sp = mm_spec(which, x, OFF_O, OFF_GU, OFF_DOWN0, OFF_DOWN1);
    const uint32_t icb = sp.in0_8 ? CB_IN08 : CB_IN0;
    const uint32_t itb = sp.in0_8 ? T8 : T16;
    cb_point(icb, A + L1_IN0, RPB * sp.kt, itb);
    cb_point(CB_W8, A + sp.dst_off, sp.w_slots * sp.ct * sp.piece, T8);
    cb_wait_front(icb, RPB * sp.kt);

    for (uint32_t pi = 0; pi < sp.np; ++pi) {
        const uint32_t p_addr = xbase + pi * 6 * T32;
        cb_point(CB_XRES, p_addr, 6, T32);
        cb_reserve_back(CB_XRES, 6);
        cb_push_back(CB_XRES, 6);
        cb_wait_front(CB_XRES, 6);

        tile_regs_acquire();
        reconfig_data_format_srca(CB_XRES);
        copy_init(CB_XRES);
        for (uint32_t i = 0; i < 6; ++i) copy_tile(CB_XRES, i, i);
        cb_pop_front(CB_XRES, 6);
        mm_k<FID>(icb, CB_W8, 2, RPB, sp.kt, sp.piece, sp.nq);
        tile_regs_commit();

        cb_point(CB_XRES, p_addr, 6, T32);
        cb_reserve_back(CB_XRES, 6);
        tile_regs_wait();
        pack_reconfig_data_format(CB_XRES);
        for (uint32_t i = 0; i < 6; ++i) pack_tile<true>(i, CB_XRES, i);
        tile_regs_release();
        cb_push_back(CB_XRES, 6);
        cb_wait_front(CB_XRES, 6);
        cb_pop_front(CB_XRES, 6);
    }
    cb_pop_front(icb, RPB * sp.kt);
    cb_point(CB_XRES, xbase, RPB * sp.np * 2, T32);
    if (do_rms) run_fused_rms(sp.np, xbase, rms_bfp8, A);
}

// MM_GU: ct=2 [up, gate], rp=3 (6 DST tiles -> 1 acquire per H col!, bf16 IN0!) -> L1 CB_HOWN row-major [r(0..2), p(0..31)]
template <MathFidelity GFID>
W5_HOT void run_gu(uint32_t x, uint32_t A) {
    const MmSpec sp = mm_spec(MM_GU, x, OFF_O, OFF_GU, OFF_DOWN0, OFF_DOWN1);
    cb_point(CB_IN0, A + L1_IN0, RPB * L_D, T16);
    cb_point(CB_W8, A + sp.dst_off, sp.w_slots * sp.ct * sp.piece, T8);
    cb_wait_front(CB_IN0, RPB * L_D);

    const uint32_t pn = sp.np;  // 32
    cb_reserve_back(CB_HOWN, RPB * pn);
    for (uint32_t pi = 0; pi < pn; ++pi) {
        tile_regs_acquire();
        mm_k<GFID>(CB_IN0, CB_W8, 2, RPB, L_D, sp.piece, sp.nq);
        fast_swiglu_init();
        fast_swiglu(0); fast_swiglu(2); fast_swiglu(4);
        tile_regs_commit();

        tile_regs_wait();
        pack_reconfig_data_format(CB_HOWN);
        pack_tile<true>(0, CB_HOWN, 0 * pn + pi);
        pack_tile<true>(2, CB_HOWN, 1 * pn + pi);
        pack_tile<true>(4, CB_HOWN, 2 * pn + pi);
        tile_regs_release();
    }
    cb_push_back(CB_HOWN, RPB * pn);
    cb_pop_front(CB_IN0, RPB * L_D);
}

W5_HOT void attn_chunk(
    uint32_t rq, uint32_t kt0, uint32_t n, bool causal_last, bool single_chunk, uint32_t ch, uint32_t A) {
    cb_point(CB_SS, A + L1_ATT_SS, n, T16);
    cb_reserve_back(CB_SS, n);
    tile_regs_acquire();
    reconfig_data_format(CB_KS, CB_Q);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, CB_KS, 1, n, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KS, 1, n, 1, L_HD)));
    UNPACK(({
        for (uint32_t d = 0; d < L_HD; ++d) llk_unpack_AB_matmul(CB_Q, CB_KS, rq * L_HD + d, d * PT + kt0, n, 1, L_HD);
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, n, 1, L_HD)));
    if (causal_last) {
        add_acc_init(CB_CONST, CB_CONST);
        add_acc(CB_CONST, CB_CONST, CST_CAUSAL, CST_ZERO, n - 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t j = 0; j < n; ++j) pack_tile<true>(j, CB_SS, j);
    tile_regs_release();
    cb_push_back(CB_SS, n);
    cb_wait_front(CB_SS, n);

    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    for (uint32_t j = 0; j < n; ++j) reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, j, CST_ONES, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_M);
    pack_tile<true>(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit();
    cb_push_back(CB_M, 1);
    cb_wait_front(CB_M, ch + 1);

    cb_point(CB_QKV_R, A + L1_ATT_P, n, T16);
    cb_reserve_back(CB_QKV_R, n);
    tile_regs_acquire();
    sub_bcast_cols_init(CB_SS, CB_M);
    for (uint32_t j = 0; j < n; ++j) sub_bcast_cols(CB_SS, CB_M, j, ch, j);
    fast_exp21_init();
    for (uint32_t j = 0; j < n; ++j) fast_exp21(j);
    tile_regs_commit();
    cb_pop_front(CB_SS, n);
    tile_regs_wait();
    pack_reconfig_data_format(CB_QKV_R);
    for (uint32_t j = 0; j < n; ++j) pack_tile<true>(j, CB_QKV_R, j);
    tile_regs_release();
    cb_push_back(CB_QKV_R, n);
    cb_wait_front(CB_QKV_R, n);

    cb_reserve_back(CB_OP, L_HD);
    cb_reserve_back(CB_PL, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_V8, CB_QKV_R);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_QKV_R, CB_V8, 0, L_HD, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_QKV_R, CB_V8, 0, L_HD, 1, n)));
    UNPACK(({
        for (uint32_t j = 0; j < n; ++j) llk_unpack_AB_matmul(CB_QKV_R, CB_V8, j, (kt0 + j) * L_HD, L_HD, 1, n);
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, L_HD, 1, n)));
    mm_f_init<MathFidelity::LoFi>(CB_QKV_R, CB_CONST);
    for (uint32_t j = 0; j < n; ++j) mm_f<MathFidelity::LoFi>(CB_QKV_R, CB_CONST, j, CST_ONES, L_HD);
    if (single_chunk) {
        fast_recip_init();
        fast_recip(L_HD, VectorMode::C);
    }
    tile_regs_commit();
    cb_pop_front(CB_QKV_R, n);
    tile_regs_wait();
    pack_reconfig_data_format(CB_OP);
    for (uint32_t d = 0; d < L_HD; ++d) pack_tile<true>(d, CB_OP, d);
    pack_reconfig_data_format(CB_PL);
    pack_tile<true>(L_HD, CB_PL, 0);
    tile_regs_release();
    cb_push_back(CB_OP, L_HD);
    cb_push_back(CB_PL, 1);
}

W5_HOT void run_attn_trisc(uint32_t x, uint32_t y, uint32_t A) {
    if (y >= 8) return;
    const uint32_t slot = (y & 3u) * NCOL + x;
    if (slot >= 40) return;
    const uint32_t qg = slot % 5;
    const uint32_t r0 = attn_r0(PT, qg), r1 = attn_r1(PT, qg), nr = r1 - r0;
    const uint32_t kv_tiles = PT * L_HD;

    cb_point(CB_Q, A + L1_ATT_Q, nr * L_HD, T16);
    cb_point(CB_KS, A + L1_ATT_KS, kv_tiles, T16);
    cb_point(CB_V8, A + L1_ATT_V8, kv_tiles, T8);
    cb_point(CB_O16, A + L1_ATT_O16, nr * L_HD, T16);
    cb_wait_front(CB_Q, nr * L_HD);
    cb_wait_front(CB_KS, kv_tiles);
    cb_wait_front(CB_V8, kv_tiles);
    cb_reserve_back(CB_O16, nr * L_HD);

    for (uint32_t rq = 0; rq < nr; ++rq) {
        const uint32_t m = r0 + rq, nk = m + 1;
        const uint32_t nch = (nk <= 8) ? 1u : ((nk <= 16) ? 2u : 3u);
        cb_point(CB_M, A + L1_ATT_M, nch, T16);
        cb_point(CB_PL, A + L1_ATT_PL, nch, T32);
        cb_point(CB_OP, A + L1_ATT_OP, nch * L_HD, T16);

        if (nch == 1) {
            attn_chunk(rq, 0, nk, true, true, 0, A);
            cb_wait_front(CB_OP, L_HD);
            cb_wait_front(CB_PL, 1);
            cb_point(CB_SS, A + L1_ATT_SS, 1, T16);
            cb_reserve_back(CB_SS, 1);
            tile_regs_acquire();
            reconfig_data_format_srca(CB_PL);
            copy_init(CB_PL);
            copy_tile(CB_PL, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_SS);
            pack_tile<true>(0, CB_SS, 0);
            tile_regs_release();
            cb_push_back(CB_SS, 1);
            cb_wait_front(CB_SS, 1);

            tile_regs_acquire();
            mul_bcast_cols_acc2_init(CB_OP, CB_SS);
            for (uint32_t d = 0; d < L_HD; ++d) mul_bcast_cols_acc2(CB_OP, CB_SS, d, 0, d);
            tile_regs_commit();
            cb_pop_front(CB_SS, 1); cb_pop_front(CB_OP, L_HD); cb_pop_front(CB_M, 1); cb_pop_front(CB_PL, 1);
            tile_regs_wait();
            pack_reconfig_data_format(CB_O16);
            for (uint32_t d = 0; d < L_HD; ++d) pack_tile<true>(d, CB_O16, rq * L_HD + d);
            tile_regs_release();
        } else {
            for (uint32_t ch = 0; ch < nch; ++ch) {
                const uint32_t kt0 = ch * 8;
                const uint32_t n = (ch + 1 == nch) ? (nk - kt0) : 8u;
                attn_chunk(rq, kt0, n, (ch + 1 == nch), false, ch, A);
            }
            cb_wait_front(CB_OP, nch * L_HD); cb_wait_front(CB_M, nch); cb_wait_front(CB_PL, nch);

            // Unified 2-way or 3-way online merge in ONE acquire (DST 0=m*, DST 1..nch=w, DST 4..4+nch-1=l)!
            cb_point(CB_SS, A + L1_ATT_SS, nch, T16);
            cb_reserve_back(CB_SS, nch);
            tile_regs_acquire();
            reconfig_data_format_srca(CB_M); copy_init(CB_M);
            copy_tile(CB_M, 0, 0);
            for (uint32_t ch = 0; ch < nch; ++ch) copy_tile(CB_M, ch, 1 + ch);
            binary_max_tile_init();
            for (uint32_t ch = 1; ch < nch; ++ch) binary_max_tile(0, 1 + ch, 0, VectorMode::C);
            sub_binary_tile_init();
            for (uint32_t ch = 0; ch < nch; ++ch) sub_binary_tile(1 + ch, 0, 1 + ch, VectorMode::C);
            fast_exp21_init();
            for (uint32_t ch = 0; ch < nch; ++ch) fast_exp21(1 + ch, VectorMode::C);
            reconfig_data_format_srca(CB_PL); copy_init(CB_PL);
            for (uint32_t ch = 0; ch < nch; ++ch) copy_tile(CB_PL, ch, 4 + ch);
            mul_binary_tile_init();
            for (uint32_t ch = 0; ch < nch; ++ch) mul_binary_tile(4 + ch, 1 + ch, 4 + ch, VectorMode::C);
            add_binary_tile_init();
            for (uint32_t ch = 1; ch < nch; ++ch) add_binary_tile(4, 4 + ch, 4, VectorMode::C);
            fast_recip_init();
            fast_recip(4, VectorMode::C);
            mul_binary_tile_init();
            for (uint32_t ch = 0; ch < nch; ++ch) mul_binary_tile(1 + ch, 4, 1 + ch, VectorMode::C);
            tile_regs_commit();
            cb_pop_front(CB_M, nch); cb_pop_front(CB_PL, nch);
            tile_regs_wait();
            pack_reconfig_data_format(CB_SS);
            for (uint32_t ch = 0; ch < nch; ++ch) pack_tile<true>(1 + ch, CB_SS, ch);
            tile_regs_release();
            cb_push_back(CB_SS, nch); cb_wait_front(CB_SS, nch);

            tile_regs_acquire();
            mul_bcast_cols_acc2_init(CB_OP, CB_SS);
            for (uint32_t ch = 0; ch < nch; ++ch) {
                for (uint32_t d = 0; d < L_HD; ++d) {
                    mul_bcast_cols_acc2(CB_OP, CB_SS, ch * L_HD + d, ch, d);
                }
            }
            tile_regs_commit();
            cb_pop_front(CB_SS, nch); cb_pop_front(CB_OP, nch * L_HD);
            tile_regs_wait();
            pack_reconfig_data_format(CB_O16);
            for (uint32_t d = 0; d < L_HD; ++d) pack_tile<true>(d, CB_O16, rq * L_HD + d);
            tile_regs_release();
        }
    }
    cb_push_back(CB_O16, nr * L_HD);
    cb_pop_front(CB_Q, nr * L_HD);
    cb_pop_front(CB_KS, kv_tiles);
    cb_pop_front(CB_V8, kv_tiles);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O8);
    cb_wait_front(CB_CONST, 4);

    const uint32_t x = get_arg_val<uint32_t>(0);
    const uint32_t y = get_arg_val<uint32_t>(1);
    const uint32_t A = cbase(CB_ARENA);
    const uint32_t xbase = cbase(CB_XRES);
    const uint32_t np_c = split_we_n(L_DP, x);

    if (y < NB) {
        cb_wait_front(CB_ROPE, RPB * 8);
        run_embed_trisc(np_c, xbase, A);
    }

    for (uint32_t l = 0; l < L_FULL; ++l) {
        if constexpr (HI3_L0 > 0) {
            const bool hi3 = (l >= HI3_L0);
            const bool gu_hi = (l >= GU_L0);
            if (y < NB) {
                if (hi3) run_qkv<MathFidelity::HiFi3>(x, false, A);
                else     run_qkv<MM_FID>(x, false, A);
            }
            run_attn_trisc(x, y, A);
            if (y < NB) {
                if (hi3) run_xres_mm<MathFidelity::HiFi3>(MM_O, x, xbase, true, false, A);
                else     run_xres_mm<MM_FID>(MM_O, x, xbase, true, false, A);
                if (gu_hi) run_gu<HI3_GU_FID>(x, A);
                else       run_gu<GU_FID>(x, A);
                run_xres_mm<DN_FID>(MM_DOWN0, x, xbase, false, false, A);
                run_xres_mm<DN_FID>(MM_DOWN1, x, xbase, true, false, A);
            }
        } else {
            if (y < NB) run_qkv<MM_FID>(x, false, A);
            run_attn_trisc(x, y, A);
            if (y < NB) {
                run_xres_mm<MM_FID>(MM_O, x, xbase, true, false, A);
                run_gu<GU_FID>(x, A);
                run_xres_mm<DN_FID>(MM_DOWN0, x, xbase, false, false, A);
                run_xres_mm<DN_FID>(MM_DOWN1, x, xbase, true, false, A);
            }
        }
    }

    if (y < NB) {
        if constexpr (HI3_L0 > 0) {
            run_qkv<MathFidelity::HiFi3>(x, true, A);
        } else {
            run_qkv<MM_FID>(x, true, A);
        }
        cb_pop_front(CB_ROPE, RPB * 8);
    }
    cb_pop_front(CB_CONST, 4);
}
