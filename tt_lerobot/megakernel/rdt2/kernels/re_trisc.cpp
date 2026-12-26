// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (RDT2_EXPERT) TRISC (Full-Capacity Landing CB Invariant):
//   - Permanent L1 fp32 residual CB_XRES (UnpackToDestFp32) + permanent L1 14L bfp8 Cross-KV (CB_KV_L1)
//   - Continuous depth-4 trid bfp8 CB_W8 consumption with ROW_MOP=true + k_steps on ALL matmuls
//   - FULL-CAPACITY push/pop on EVERY landing & internal CB (CB_RED=11, CB_IN0=32, CB_O16=4, CB_O32=4, CB_SS/OP/D=4)
//     so fifo_rd_ptr & fifo_wr_ptr ALWAYS return to base 0 on every generation!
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
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "re_defs.hpp"

using namespace rdt2;
using namespace re;

namespace {

constexpr uint32_t EPS_E = get_compile_time_arg_val(CT_EPS_E);
constexpr uint32_t INV_ED = get_compile_time_arg_val(CT_INV_ED);
constexpr uint32_t INV_HD = get_compile_time_arg_val(CT_INV_HD);

#ifdef RDT2_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(RDT2_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
#ifdef RDT2_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(RDT2_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif
#ifdef RE_HIFI2_MLP
constexpr MathFidelity MLP_FID = MM_FID;
#else
constexpr MathFidelity MLP_FID = (MM_FID == MathFidelity::HiFi2 || MM_FID == MathFidelity::LoFi)
                                     ? MathFidelity::LoFi
                                     : MM_FID;
#endif

ALWI void fast_silu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::r2_silu_fast_init)); }
ALWI void fast_silu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, r2_silu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_exp21_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::r2_exp21_fast_init)); }
ALWI void fast_exp21(uint32_t idst, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, r2_exp21_fast, (DST_ACCUM_MODE), idst, vm));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::r2_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, r2_recip_fast, (DST_ACCUM_MODE), idst, vm));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::r2_rsqrt_fast_init)); }
template <uint32_t SCALE_BITS, uint32_t EPS_BITS>
ALWI void fast_rms_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, r2_rms_rsqrt_fast, (SCALE_BITS, EPS_BITS, DST_ACCUM_MODE), idst,
        VectorMode::RC));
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
ALWI void load_row_bcast(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format(cb, cb);
    unary_bcast_init<BroadcastType::ROW>(cb);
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
R2_NOINL void mm_w8_ct1(uint32_t icb, uint32_t k0, uint32_t np_pages, uint32_t dst) {
    reconfig_data_format(CB_W8, icb);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(icb, CB_W8, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(icb, CB_W8, 0, 1, 1, 1)));
    for (uint32_t p = 0; p < np_pages; ++p) {
        cb_wait_front(CB_W8, PAGE_TILES);
        UNPACK(({
            for (uint32_t k = 0; k < PAGE_TILES; ++k) {
                llk_unpack_AB_matmul(icb, CB_W8, k0 + p * PAGE_TILES + k, k, 1, 1, 1);
            }
        }));
        MATH((llk_math_matmul<FID, MM_THROTTLE, true>(dst, 1, 1, PAGE_TILES)));
        cb_pop_front(CB_W8, PAGE_TILES);
    }
}

template <MathFidelity FID>
R2_NOINL void mm_w8_ct2_k32(uint32_t icb) {
    reconfig_data_format(CB_W8, icb);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(icb, CB_W8, 0, 2, 1)));
    UNPACK((llk_unpack_AB_matmul_init(icb, CB_W8, 0, 2, 1, 1)));
    for (uint32_t p = 0; p < 8; ++p) {
        cb_wait_front(CB_W8, PAGE_TILES);
        UNPACK(({
            for (uint32_t k = 0; k < 4; ++k) {
                llk_unpack_AB_matmul(icb, CB_W8, p * 4 + k, 2 * k, 2, 1, 1);
            }
        }));
        MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, 2, 1, 4)));
        cb_pop_front(CB_W8, PAGE_TILES);
    }
}

template <MathFidelity FID>
R2_NOINL void mm_w8_ct4_k8(uint32_t icb) {
    reconfig_data_format(CB_W8, icb);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(icb, CB_W8, 0, 4, 1)));
    UNPACK((llk_unpack_AB_matmul_init(icb, CB_W8, 0, 4, 1, 1)));
    for (uint32_t p = 0; p < 4; ++p) {
        cb_wait_front(CB_W8, PAGE_TILES);
        UNPACK(({
            for (uint32_t k = 0; k < 2; ++k) {
                llk_unpack_AB_matmul(icb, CB_W8, p * 2 + k, 4 * k, 4, 1, 1);
            }
        }));
        MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, 4, 1, 2)));
        cb_pop_front(CB_W8, PAGE_TILES);
    }
}

R2_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

R2_HOT void owner_emit_xn() {
    cb_wait_front(CB_XRES, 1);
    cb_wait_front(CB_RSTD, 1);
    cb_wait_front(CB_MOD, 4);
    cb_reserve_back(CB_O16, 4);
    tile_regs_acquire();
    load_row_bcast(CB_MOD, 0, 2);
    load_row_bcast(CB_MOD, 1, 3);
    reconfig_data_format_srca(CB_XRES);
    copy_init(CB_XRES);
    copy_tile(CB_XRES, 0, 0);
    reconfig_data_format_srca(CB_RSTD);
    copy_init(CB_RSTD);
    copy_tile(CB_RSTD, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    mul_binary_tile(0, 3, 0);
    add_binary_tile_init();
    add_binary_tile(0, 2, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_O16, 0);
    tile_regs_release();
    cb_push_back(CB_O16, 4);
    cb_pop_front(CB_RSTD, 1);
    cb_pop_front(CB_MOD, 4);
}

R2_HOT void owner_gated_res_and_sq(uint32_t n_red, bool has_local_dst) {
    cb_wait_front(CB_XRES, 1);
    cb_wait_front(CB_MOD, 4);
    cb_wait_front(CB_RED, 11);
    if (has_local_dst) {
        cb_wait_front(CB_SCR, 1);
    }
    cb_reserve_back(CB_O32, 4);
    tile_regs_acquire();
    add_acc_init(CB_RED, CB_CONST);
    for (uint32_t i = 0; i < n_red; ++i) {
        add_acc(CB_RED, CB_CONST, i, CST_ZERO, 1);
    }
    if (has_local_dst) {
        add_acc_init(CB_SCR, CB_CONST);
        add_acc(CB_SCR, CB_CONST, 0, CST_ZERO, 1);
    }
    load_row_bcast(CB_MOD, 0, 2);
    reconfig_data_format_srca(CB_XRES);
    copy_init(CB_XRES);
    copy_tile(CB_XRES, 0, 0);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 1);
    tile_regs_commit();
    cb_pop_front(CB_XRES, 1);
    cb_pop_front(CB_MOD, 4);
    cb_pop_front(CB_RED, 11);
    if (has_local_dst) {
        cb_pop_front(CB_SCR, 1);
    }
    cb_reserve_back(CB_XRES, 1);
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    pack_to(1, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_XRES, 1);
    cb_push_back(CB_O32, 4);
}

R2_HOT void phub_or_h0_rms(bool is_h0) {
    const uint32_t n = is_h0 ? 4u : 8u;
    cb_wait_front(CB_RED, 11);
    cb_reserve_back(CB_O32, 4);
    tile_regs_acquire();
    if (!is_h0) {
        add_acc_init(CB_RED, CB_CONST);
        for (uint32_t i = 0; i < n; ++i) {
            add_acc(CB_RED, CB_CONST, i, CST_ZERO, 0);
        }
    } else {
        mm_f_init<MathFidelity::HiFi3>(CB_RED, CB_CONST);
        for (uint32_t i = 0; i < n; ++i) {
            mm_f<MathFidelity::HiFi3>(CB_RED, CB_CONST, i, CST_ONES, 0);
        }
        fast_rsqrt_init();
        fast_rms_rsqrt<INV_ED, EPS_E>(0);
    }
    tile_regs_commit();
    cb_pop_front(CB_RED, 11);
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_O32, 4);
}

R2_HOT void qk_norm_finish(bool is_lead) {
    cb_wait_front(CB_HEAD, 1);
    cb_reserve_back(CB_O32, 4);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_HEAD);
    copy_init(CB_HEAD);
    copy_tile(CB_HEAD, 0, 0);
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_O32, 4);

    if (is_lead) {
        cb_wait_front(CB_RED, 11);
        cb_reserve_back(CB_O32, 4);
        tile_regs_acquire();
        mm_f_init<MathFidelity::HiFi3>(CB_RED, CB_CONST);
        for (uint32_t i = 0; i < 4; ++i) {
            mm_f<MathFidelity::HiFi3>(CB_RED, CB_CONST, i, CST_ONES, 0);
        }
        fast_rsqrt_init();
        fast_rms_rsqrt<INV_HD, EPS_E>(0);
        tile_regs_commit();
        cb_pop_front(CB_RED, 11);
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_O32, 4);
    }

    cb_wait_front(CB_RSTD, 1);
    cb_wait_front(CB_MOD, 4);
    cb_reserve_back(CB_O16, 4);
    tile_regs_acquire();
    load_row_bcast(CB_MOD, 0, 2);
    reconfig_data_format_srca(CB_HEAD);
    copy_init(CB_HEAD);
    copy_tile(CB_HEAD, 0, 0);
    reconfig_data_format_srca(CB_RSTD);
    copy_init(CB_RSTD);
    copy_tile(CB_RSTD, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    mul_binary_tile(0, 2, 0);
    tile_regs_commit();
    cb_pop_front(CB_HEAD, 1);
    cb_pop_front(CB_RSTD, 1);
    cb_pop_front(CB_MOD, 4);
    tile_regs_wait();
    pack_to(0, CB_O16, 0);
    tile_regs_release();
    cb_push_back(CB_O16, 4);
}

R2_HOT void run_self_attn() {
    cb_wait_front(CB_Q, E_HD);
    cb_wait_front(CB_SA_KV, 2 * E_HD);

    cb_reserve_back(CB_SS, 4);
    tile_regs_acquire();
    reconfig_data_format(CB_SA_KV, CB_Q);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, CB_SA_KV, 1, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_SA_KV, 1, 1, 1, E_HD)));
    UNPACK(({
        for (uint32_t d = 0; d < E_HD; ++d) {
            llk_unpack_AB_matmul(CB_Q, CB_SA_KV, d, d, 1, 1, E_HD);
        }
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 1, 1, E_HD)));
    add_acc_init(CB_CONST, CB_CONST);
    add_acc(CB_CONST, CB_CONST, CST_SMASK, CST_ZERO, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_SS, 0);
    tile_regs_release();
    cb_push_back(CB_SS, 4);
    cb_wait_front(CB_SS, 4);

    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, 0, CST_ONES, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit();
    cb_push_back(CB_M, 1);
    cb_wait_front(CB_M, 1);

    cb_reserve_back(CB_OP, 4);
    tile_regs_acquire();
    sub_bcast_cols_init(CB_SS, CB_M);
    sub_bcast_cols(CB_SS, CB_M, 0, 0, 0);
    fast_exp21_init();
    fast_exp21(0);
    tile_regs_commit();
    cb_pop_front(CB_SS, 4);
    cb_pop_front(CB_M, 1);
    tile_regs_wait();
    pack_to(0, CB_OP, 0);
    tile_regs_release();
    cb_push_back(CB_OP, 4);
    cb_wait_front(CB_OP, 4);

    cb_reserve_back(CB_SS, 4);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_SA_KV, CB_OP);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_OP, CB_SA_KV, 0, E_HD, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_OP, CB_SA_KV, 0, E_HD, 1, 1)));
    UNPACK((llk_unpack_AB_matmul(CB_OP, CB_SA_KV, 0, E_HD, E_HD, 1, 1)));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, E_HD, 1, 1)));
    mm_f_init<MathFidelity::HiFi2>(CB_OP, CB_CONST);
    mm_f<MathFidelity::HiFi2>(CB_OP, CB_CONST, 0, CST_ONES, E_HD);
    fast_recip_init();
    fast_recip(E_HD, VectorMode::C);
    tile_regs_commit();
    cb_pop_front(CB_OP, 4);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t d = 0; d < E_HD; ++d) {
        pack_tile<true>(d, CB_SS, d);
    }
    pack_to(E_HD, CB_M, 0);
    tile_regs_release();
    cb_push_back(CB_SS, 4);
    cb_push_back(CB_M, 1);
    cb_wait_front(CB_SS, 4);
    cb_wait_front(CB_M, 1);

    cb_reserve_back(CB_O16, 4);
    tile_regs_acquire();
    mul_bcast_cols_acc2_init(CB_SS, CB_M);
    for (uint32_t d = 0; d < E_HD; ++d) {
        mul_bcast_cols_acc2(CB_SS, CB_M, d, 0, d);
    }
    tile_regs_commit();
    cb_pop_front(CB_SS, 4);
    cb_pop_front(CB_M, 1);
    tile_regs_wait();
    pack_reconfig_data_format(CB_O16);
    for (uint32_t d = 0; d < E_HD; ++d) {
        pack_tile<true>(d, CB_O16, d);
    }
    tile_regs_release();
    cb_push_back(CB_O16, 4);
    cb_pop_front(CB_Q, E_HD);
    cb_pop_front(CB_SA_KV, 2 * E_HD);
}

R2_HOT void run_cross_attn(uint32_t l, uint32_t nkt, bool is_lead) {
    const uint32_t k0 = l * (2 * MAX_CHT * E_HD);
    const uint32_t v0 = k0 + MAX_CHT * E_HD;
    cb_wait_front(CB_Q, E_HD);

    cb_reserve_back(CB_SS, 4);
    tile_regs_acquire();
    reconfig_data_format(CB_KV_L1, CB_Q);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, CB_KV_L1, 1, nkt, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV_L1, 1, nkt, 1, E_HD)));
    UNPACK(({
        for (uint32_t d = 0; d < E_HD; ++d) {
            llk_unpack_AB_matmul(CB_Q, CB_KV_L1, d, k0 + d * nkt, nkt, 1, E_HD);
        }
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, nkt, 1, E_HD)));
    add_acc_init(CB_MSK, CB_CONST);
    for (uint32_t i = 0; i < nkt; ++i) {
        add_acc(CB_MSK, CB_CONST, i, CST_ZERO, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < nkt; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, 4);
    cb_wait_front(CB_SS, 4);

    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < nkt; ++i) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, i, CST_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit();
    cb_push_back(CB_M, 1);
    cb_wait_front(CB_M, 1);

    cb_reserve_back(CB_D, 4);
    tile_regs_acquire();
    sub_bcast_cols_init(CB_SS, CB_M);
    for (uint32_t i = 0; i < nkt; ++i) {
        sub_bcast_cols(CB_SS, CB_M, i, 0, i);
    }
    fast_exp21_init();
    for (uint32_t i = 0; i < nkt; ++i) {
        fast_exp21(i);
    }
    tile_regs_commit();
    cb_pop_front(CB_SS, 4);
    tile_regs_wait();
    pack_reconfig_data_format(CB_D);
    for (uint32_t i = 0; i < nkt; ++i) {
        pack_tile<true>(i, CB_D, i);
    }
    tile_regs_release();
    cb_push_back(CB_D, 4);
    cb_wait_front(CB_D, 4);

    const uint32_t o_cb = is_lead ? CB_OP : CB_O16;
    const uint32_t l_cb = is_lead ? CB_PL : CB_O32;
    const uint32_t l_cap = is_lead ? 1u : 4u;
    cb_reserve_back(o_cb, 4);
    cb_reserve_back(l_cb, l_cap);
    tile_regs_acquire();
    reconfig_data_format(CB_KV_L1, CB_D);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_D, CB_KV_L1, 0, E_HD, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_D, CB_KV_L1, 0, E_HD, 1, nkt)));
    UNPACK(({
        for (uint32_t i = 0; i < nkt; ++i) {
            llk_unpack_AB_matmul(CB_D, CB_KV_L1, i, v0 + i * E_HD, E_HD, 1, nkt);
        }
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, E_HD, 1, nkt)));
    mm_f_init<MathFidelity::HiFi2>(CB_D, CB_CONST);
    for (uint32_t i = 0; i < nkt; ++i) {
        mm_f<MathFidelity::HiFi2>(CB_D, CB_CONST, i, CST_ONES, E_HD);
    }
    tile_regs_commit();
    cb_pop_front(CB_D, 4);
    tile_regs_wait();
    pack_reconfig_data_format(o_cb);
    for (uint32_t d = 0; d < E_HD; ++d) {
        pack_tile<true>(d, o_cb, d);
    }
    pack_to(E_HD, l_cb, 0);
    tile_regs_release();
    cb_push_back(o_cb, 4);
    if (!is_lead) {
        cb_reserve_back(CB_O16, 4);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_M);
        copy_init(CB_M);
        copy_tile(CB_M, 0, 0);
        tile_regs_commit();
        cb_pop_front(CB_M, 1);
        tile_regs_wait();
        pack_to(0, CB_O16, 0);
        tile_regs_release();
        cb_push_back(CB_O16, 4);
        cb_push_back(l_cb, l_cap);
        cb_pop_front(CB_Q, E_HD);
        return;
    }
    cb_push_back(l_cb, l_cap);

    cb_wait_front(CB_OP, 4);
    cb_wait_front(CB_PL, 1);
    cb_wait_front(CB_PART, 12);
    cb_wait_front(CB_PM, 3);
    cb_wait_front(CB_PL_IN, 3);

    cb_reserve_back(CB_D, 4);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_M);
    copy_init(CB_M);
    copy_tile(CB_M, 0, 0);
    copy_tile(CB_M, 0, 1);
    reconfig_data_format_srca(CB_PM);
    copy_init(CB_PM);
    for (uint32_t j = 0; j < 3; ++j) {
        copy_tile(CB_PM, j, 2 + j);
    }
    binary_max_tile_init();
    for (uint32_t j = 0; j < 3; ++j) {
        binary_max_tile(0, 2 + j, 0, VectorMode::C);
    }
    sub_binary_tile_init();
    for (uint32_t j = 0; j < 4; ++j) {
        sub_binary_tile(1 + j, 0, 1 + j, VectorMode::C);
    }
    fast_exp21_init();
    for (uint32_t j = 0; j < 4; ++j) {
        fast_exp21(1 + j, VectorMode::C);
    }
    reconfig_data_format_srca(CB_PL);
    copy_init(CB_PL);
    copy_tile(CB_PL, 0, 5);
    mul_binary_tile_init();
    mul_binary_tile(5, 1, 5, VectorMode::C);
    reconfig_data_format_srca(CB_PL_IN);
    copy_init(CB_PL_IN);
    for (uint32_t j = 0; j < 3; ++j) {
        copy_tile(CB_PL_IN, j, 6);
        mul_binary_tile_init();
        mul_binary_tile(6, 2 + j, 6, VectorMode::C);
        add_binary_tile_init();
        add_binary_tile(5, 6, 5, VectorMode::C);
    }
    fast_recip_init();
    fast_recip(5, VectorMode::C);
    mul_binary_tile_init();
    for (uint32_t j = 0; j < 4; ++j) {
        mul_binary_tile(1 + j, 5, 1 + j, VectorMode::C);
    }
    tile_regs_commit();
    cb_pop_front(CB_M, 1);
    cb_pop_front(CB_PM, 3);
    cb_pop_front(CB_PL, 1);
    cb_pop_front(CB_PL_IN, 3);
    tile_regs_wait();
    pack_reconfig_data_format(CB_D);
    for (uint32_t j = 0; j < 4; ++j) {
        pack_tile<true>(1 + j, CB_D, j);
    }
    tile_regs_release();
    cb_push_back(CB_D, 4);
    cb_wait_front(CB_D, 4);

    cb_reserve_back(CB_O16, 4);
    tile_regs_acquire();
    mul_bcast_cols_acc2_init(CB_OP, CB_D);
    for (uint32_t d = 0; d < E_HD; ++d) {
        mul_bcast_cols_acc2(CB_OP, CB_D, d, 0, d);
    }
    mul_bcast_cols_acc2_init(CB_PART, CB_D);
    for (uint32_t j = 0; j < 3; ++j) {
        for (uint32_t d = 0; d < E_HD; ++d) {
            mul_bcast_cols_acc2(CB_PART, CB_D, j * E_HD + d, 1 + j, d);
        }
    }
    tile_regs_commit();
    cb_pop_front(CB_OP, 4);
    cb_pop_front(CB_PART, 12);
    cb_pop_front(CB_D, 4);
    tile_regs_wait();
    pack_reconfig_data_format(CB_O16);
    for (uint32_t d = 0; d < E_HD; ++d) {
        pack_tile<true>(d, CB_O16, d);
    }
    tile_regs_release();
    cb_push_back(CB_O16, 4);
    cb_pop_front(CB_Q, E_HD);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t nkt = get_arg_val<uint32_t>(1);
    auto has = [role](uint32_t b) -> bool { return (role & b) != 0; };

    cb_wait_front(CB_CONST, 7);
    cb_wait_front(CB_CTRL, 1);
    const uint32_t num_steps = read_tile_value(CB_CTRL, 0, 0);
    const uint32_t dt_bits = read_tile_value(CB_CTRL, 0, 1);
    cb_pop_front(CB_CTRL, 1);

    if (has(R_COMP64)) {
        cb_wait_front(CB_BOOTW, has(R_OWNER) ? 3u : 2u);
    }
    if (has(R_OWNER)) {
        cb_wait_front(CB_CPOS, 1);
    }
    if (has(R_Q)) {
        cb_wait_front(CB_KV_L1, KV_L1_TILES);
        cb_wait_front(CB_MSK, MAX_CHT);
    }
    if (has(R_H0)) {
        cb_wait_front(CB_RSTD, 1);
        cb_wait_front(CB_CPOS, 1);
        cb_reserve_back(CB_XRES, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_RSTD);
        copy_init(CB_RSTD);
        copy_tile(CB_RSTD, 0, 0);
        tile_regs_commit();
        cb_pop_front(CB_RSTD, 1);
        tile_regs_wait();
        pack_to(0, CB_XRES, 0);
        tile_regs_release();
        cb_push_back(CB_XRES, 1);
    }

    for (uint32_t s = 0; s < num_steps; ++s) {
        // ==================== Phase 0: act_adaptor ====================
        if (has(R_H0)) {
            cb_wait_front(CB_XRES, 1);
            cb_reserve_back(CB_O16, 4);
            tile_regs_acquire();
            reconfig_data_format_srca(CB_XRES);
            copy_init(CB_XRES);
            copy_tile(CB_XRES, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_O16, 0);
            tile_regs_release();
            cb_push_back(CB_O16, 4);
        } else if (has(R_OWNER)) {
            cb_wait_front(CB_XT, 1);
            cb_wait_front(CB_MOD, 4);
            cb_reserve_back(CB_O16, 4);
            tile_regs_acquire();
            load_row_bcast(CB_MOD, 0, 0);
            mm_f_init<MathFidelity::HiFi4>(CB_XT, CB_BOOTW);
            mm_f<MathFidelity::HiFi4>(CB_XT, CB_BOOTW, 0, 2, 0);
            fast_silu_init();
            fast_silu(0);
            tile_regs_commit();
            cb_pop_front(CB_XT, 1);
            cb_pop_front(CB_MOD, 4);
            tile_regs_wait();
            pack_to(0, CB_O16, 0);
            tile_regs_release();
            cb_push_back(CB_O16, 4);
        }

        if (has(R_Q)) {
            cb_wait_front(CB_IN0, E_D);
            cb_reserve_back(CB_O32, 4);
            tile_regs_acquire();
            mm_w8_ct1<MM_FID>(CB_IN0, 0, 2, 0);
            tile_regs_commit();
            cb_pop_front(CB_IN0, E_D);
            tile_regs_wait();
            pack_to(0, CB_O32, 0);
            tile_regs_release();
            cb_push_back(CB_O32, 4);
        } else if (has(R_OWNER)) {
            cb_wait_front(CB_IN0, E_D);
            cb_wait_front(CB_MOD, 4);
            cb_wait_front(CB_RED, 11);
            cb_reserve_back(CB_O16, 4);
            tile_regs_acquire();
            load_row_bcast(CB_MOD, 0, 0);
            add_acc_init(CB_RED, CB_CONST);
            add_acc(CB_RED, CB_CONST, 0, CST_ZERO, 0);
            mm_w8_ct1<MM_FID>(CB_IN0, 16, 2, 0);
            fast_silu_init();
            fast_silu(0);
            tile_regs_commit();
            cb_pop_front(CB_IN0, E_D);
            cb_pop_front(CB_MOD, 4);
            cb_pop_front(CB_RED, 11);
            tile_regs_wait();
            pack_to(0, CB_O16, 0);
            tile_regs_release();
            cb_push_back(CB_O16, 4);
        }

        if (has(R_Q)) {
            cb_wait_front(CB_IN0, E_D);
            cb_reserve_back(CB_O32, 4);
            tile_regs_acquire();
            mm_w8_ct1<MM_FID>(CB_IN0, 0, 2, 0);
            tile_regs_commit();
            cb_pop_front(CB_IN0, E_D);
            tile_regs_wait();
            pack_to(0, CB_O32, 0);
            tile_regs_release();
            cb_push_back(CB_O32, 4);
        } else if (has(R_OWNER)) {
            cb_wait_front(CB_IN0, E_D);
            cb_wait_front(CB_MOD, 4);
            cb_wait_front(CB_RED, 11);
            cb_reserve_back(CB_XRES, 1);
            cb_reserve_back(CB_O32, 4);
            tile_regs_acquire();
            load_row_bcast(CB_MOD, 0, 0);
            add_acc_init(CB_RED, CB_CONST);
            add_acc(CB_RED, CB_CONST, 0, CST_ZERO, 0);
            mm_w8_ct1<MM_FID>(CB_IN0, 16, 2, 0);
            reconfig_data_format_srca(CB_CONST);
            copy_init(CB_CONST);
            copy_tile(CB_CONST, CST_RMASK24, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            reconfig_data_format_srca(CB_CPOS);
            copy_init(CB_CPOS);
            copy_tile(CB_CPOS, 0, 2);
            add_binary_tile_init();
            add_binary_tile(0, 2, 0);
            mul_binary_tile_init();
            mul_binary_tile(0, 0, 1);
            tile_regs_commit();
            cb_pop_front(CB_IN0, E_D);
            cb_pop_front(CB_MOD, 4);
            cb_pop_front(CB_RED, 11);
            tile_regs_wait();
            pack_to(0, CB_XRES, 0);
            pack_to(1, CB_O32, 0);
            tile_regs_release();
            cb_push_back(CB_XRES, 1);
            cb_push_back(CB_O32, 4);
            owner_emit_xn();
        } else if (has(R_PHUB) || has(R_H0)) {
            phub_or_h0_rms(has(R_H0));
        }

        // ==================== Phase 1: 14 RDT DiT Blocks ====================
        for (uint32_t l = 0; l < E_L; ++l) {
            if (has(R_COMP64)) {
                cb_wait_front(CB_IN0, E_D);
                const uint32_t ocb = has(R_V) ? CB_O16 : CB_HEAD;
                const uint32_t ocap = has(R_V) ? 4u : 1u;
                cb_reserve_back(ocb, ocap);
                tile_regs_acquire();
                mm_w8_ct1<MM_FID>(CB_IN0, 0, 4, 0);
                tile_regs_commit();
                cb_pop_front(CB_IN0, E_D);
                tile_regs_wait();
                pack_to(0, ocb, 0);
                tile_regs_release();
                cb_push_back(ocb, ocap);

                if (has(R_Q)) {
                    qk_norm_finish(has(R_QLEAD));
                    if (has(R_QLEAD)) {
                        run_self_attn();
                    }
                } else if (has(R_K)) {
                    qk_norm_finish(has(R_KLEAD));
                }
            }

            if (has(R_Q)) {
                cb_wait_front(CB_IN0, E_D);
                cb_reserve_back(CB_O32, 4);
                tile_regs_acquire();
                mm_w8_ct1<MM_FID>(CB_IN0, 0, 2, 0);
                tile_regs_commit();
                cb_pop_front(CB_IN0, E_D);
                tile_regs_wait();
                pack_to(0, CB_O32, 0);
                tile_regs_release();
                cb_push_back(CB_O32, 4);
            } else if (has(R_OWNER)) {
                cb_wait_front(CB_IN0, E_D);
                cb_reserve_back(CB_SCR, 1);
                tile_regs_acquire();
                mm_w8_ct1<MM_FID>(CB_IN0, 0, 2, 0);
                tile_regs_commit();
                cb_pop_front(CB_IN0, E_D);
                tile_regs_wait();
                pack_to(0, CB_SCR, 0);
                tile_regs_release();
                cb_push_back(CB_SCR, 1);
                owner_gated_res_and_sq(1, true);
                owner_emit_xn();
            } else if (has(R_PHUB) || has(R_H0)) {
                phub_or_h0_rms(has(R_H0));
            }

            if (has(R_OWNER)) {
                cb_wait_front(CB_IN0, E_D);
                cb_reserve_back(CB_O32, 4);
                tile_regs_acquire();
                mm_w8_ct1<MM_FID>(CB_IN0, 16, 2, 0);
                tile_regs_commit();
                cb_pop_front(CB_IN0, E_D);
                tile_regs_wait();
                pack_to(0, CB_O32, 0);
                tile_regs_release();
                cb_push_back(CB_O32, 4);
            } else if (has(R_Q)) {
                cb_wait_front(CB_IN0, E_D);
                cb_wait_front(CB_RED, 11);
                cb_reserve_back(CB_HEAD, 1);
                tile_regs_acquire();
                add_acc_init(CB_RED, CB_CONST);
                add_acc(CB_RED, CB_CONST, 0, CST_ZERO, 0);
                mm_w8_ct1<MM_FID>(CB_IN0, 0, 2, 0);
                tile_regs_commit();
                cb_pop_front(CB_IN0, E_D);
                cb_pop_front(CB_RED, 11);
                tile_regs_wait();
                pack_to(0, CB_HEAD, 0);
                tile_regs_release();
                cb_push_back(CB_HEAD, 1);

                qk_norm_finish(has(R_QLEAD));
                run_cross_attn(l, nkt, has(R_QLEAD));
            }

            if (has(R_Q)) {
                cb_wait_front(CB_IN0, E_D);
                cb_reserve_back(CB_O32, 4);
                tile_regs_acquire();
                mm_w8_ct1<MM_FID>(CB_IN0, 0, 2, 0);
                tile_regs_commit();
                cb_pop_front(CB_IN0, E_D);
                tile_regs_wait();
                pack_to(0, CB_O32, 0);
                tile_regs_release();
                cb_push_back(CB_O32, 4);
            } else if (has(R_OWNER)) {
                cb_wait_front(CB_IN0, E_D);
                cb_reserve_back(CB_SCR, 1);
                tile_regs_acquire();
                mm_w8_ct1<MM_FID>(CB_IN0, 0, 2, 0);
                tile_regs_commit();
                cb_pop_front(CB_IN0, E_D);
                tile_regs_wait();
                pack_to(0, CB_SCR, 0);
                tile_regs_release();
                cb_push_back(CB_SCR, 1);
                owner_gated_res_and_sq(1, true);
                owner_emit_xn();
            } else if (has(R_PHUB) || has(R_H0)) {
                phub_or_h0_rms(has(R_H0));
            }

            if (has(R_FFN88)) {
                cb_wait_front(CB_IN0, E_D);
                cb_reserve_back(CB_O16, 4);
                tile_regs_acquire();
                mm_w8_ct2_k32<MLP_FID>(CB_IN0);
                fast_silu_init();
                fast_silu(0);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                tile_regs_commit();
                cb_pop_front(CB_IN0, E_D);
                tile_regs_wait();
                pack_to(0, CB_O16, 0);
                tile_regs_release();
                cb_push_back(CB_O16, 4);

                cb_wait_front(CB_H, 8);
                cb_reserve_back(CB_O32, 4);
                tile_regs_acquire();
                mm_w8_ct4_k8<MLP_FID>(CB_H);
                tile_regs_commit();
                cb_pop_front(CB_H, 8);
                tile_regs_wait();
                pack_reconfig_data_format(CB_O32);
                for (uint32_t k = 0; k < 4; ++k) {
                    pack_tile<true>(k, CB_O32, k);
                }
                tile_regs_release();
                cb_push_back(CB_O32, 4);

                if (has(R_OWNER)) {
                    owner_gated_res_and_sq(11, false);
                    owner_emit_xn();
                }
            } else if (has(R_PHUB) || has(R_H0)) {
                phub_or_h0_rms(has(R_H0));
            }
        }

        // ==================== Phase 2: Fused 64-Core FC1 -> FC2 -> Exact fp32 Euler Update on H0! ====================
        if (has(R_COMP64)) {
            cb_wait_front(CB_IN0, E_D);
            cb_wait_front(CB_MOD, 4);
            cb_reserve_back(CB_FC1H, 2);
            tile_regs_acquire();
            load_row_bcast(CB_MOD, 0, 0);
            load_row_bcast(CB_MOD, 1, 1);
            mm_w8_ct2_k32<MM_FID>(CB_IN0);
            fast_silu_init();
            fast_silu(0);
            fast_silu(1);
            tile_regs_commit();
            cb_pop_front(CB_IN0, E_D);
            cb_pop_front(CB_MOD, 4);
            tile_regs_wait();
            pack_reconfig_data_format(CB_FC1H);
            pack_tile<true>(0, CB_FC1H, 0);
            pack_tile<true>(1, CB_FC1H, 1);
            tile_regs_release();
            cb_push_back(CB_FC1H, 2);
            cb_wait_front(CB_FC1H, 2);

            cb_reserve_back(CB_O32, 4);
            tile_regs_acquire();
            mm_f_init<MathFidelity::HiFi4>(CB_FC1H, CB_BOOTW);
            mm_f<MathFidelity::HiFi4>(CB_FC1H, CB_BOOTW, 0, 0, 0);
            mm_f<MathFidelity::HiFi4>(CB_FC1H, CB_BOOTW, 1, 1, 0);
            tile_regs_commit();
            cb_pop_front(CB_FC1H, 2);
            tile_regs_wait();
            pack_to(0, CB_O32, 0);
            tile_regs_release();
            cb_push_back(CB_O32, 4);

            if (has(R_QLEAD)) {
                cb_wait_front(CB_RED, 11);
                cb_reserve_back(CB_O32, 4);
                tile_regs_acquire();
                add_acc_init(CB_RED, CB_CONST);
                for (uint32_t i = 0; i < 8; ++i) {
                    add_acc(CB_RED, CB_CONST, i, CST_ZERO, 0);
                }
                tile_regs_commit();
                cb_pop_front(CB_RED, 11);
                tile_regs_wait();
                pack_to(0, CB_O32, 0);
                tile_regs_release();
                cb_push_back(CB_O32, 4);
            }
        } else if (has(R_H0)) {
            cb_wait_front(CB_RED, 11);
            cb_wait_front(CB_XRES, 1);
            tile_regs_acquire();
            add_acc_init(CB_RED, CB_CONST);
            for (uint32_t i = 0; i < 8; ++i) {
                add_acc(CB_RED, CB_CONST, i, CST_ZERO, 0);
            }
            reconfig_data_format_srca(CB_CPOS);
            copy_init(CB_CPOS);
            copy_tile(CB_CPOS, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, dt_bits);
            reconfig_data_format_srca(CB_CONST);
            copy_init(CB_CONST);
            copy_tile(CB_CONST, CST_EMASK, 2);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            reconfig_data_format_srca(CB_XRES);
            copy_init(CB_XRES);
            copy_tile(CB_XRES, 0, 3);
            add_binary_tile_init();
            add_binary_tile(3, 0, 0);
            tile_regs_commit();
            cb_pop_front(CB_RED, 11);
            cb_pop_front(CB_XRES, 1);

            const bool last = (s + 1 == num_steps);
            const uint32_t out_cb = last ? CB_O32 : CB_XRES;
            const uint32_t out_cap = last ? 4u : 1u;
            cb_reserve_back(out_cb, out_cap);
            tile_regs_wait();
            pack_to(0, out_cb, 0);
            tile_regs_release();
            cb_push_back(out_cb, out_cap);
        }

        if (has(R_OWNER)) {
            cb_wait_front(CB_XRES, 1);
            cb_pop_front(CB_XRES, 1);
        }
    }

    if (has(R_COMP64)) cb_pop_front(CB_BOOTW, has(R_OWNER) ? 3u : 2u);
    if (has(R_OWNER)) cb_pop_front(CB_CPOS, 1);
    if (has(R_Q)) {
        cb_pop_front(CB_KV_L1, KV_L1_TILES);
        cb_pop_front(CB_MSK, MAX_CHT);
    }
    if (has(R_H0)) cb_pop_front(CB_CPOS, 1);
    cb_pop_front(CB_CONST, 7);
}
