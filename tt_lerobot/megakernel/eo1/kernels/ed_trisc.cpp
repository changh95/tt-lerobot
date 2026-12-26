// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (EO1_DENOISE_LOOP) TRISC:
//   - Full-Capacity CB invariant on ALL 29 CBs!
//   - Phase 0: Folded action_in_proj + action_time_mlp_in -> SiLU -> w_time_out -> L1 fp32 CB_XRES
//   - Phase 1: 36 shared Qwen2.5-VL-3B layers (QKV + RoPE + D_act, causal FlashAttn over [PT | 1], W_O, W_GU, W_DOWN)
//   - Phase 2: Fused final_norm + folded action_out_proj -> exact fp32 Euler update on H0!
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
#include "ed_defs.hpp"

using namespace eo1;
using namespace ed;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t NKT = PT + 1;
constexpr uint32_t EPS_L = get_compile_time_arg_val(CT_EPS_L);
constexpr uint32_t INV_LD = get_compile_time_arg_val(CT_INV_LD);

#ifdef EO1_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(EO1_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
#ifdef EO1_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(EO1_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif
constexpr MathFidelity MLP_FID = MM_FID;

ALWI void fast_silu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::eo_silu_fast_init)); }
ALWI void fast_silu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, eo_silu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_exp21_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::eo_exp21_fast_init)); }
ALWI void fast_exp21(uint32_t idst, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, eo_exp21_fast, (DST_ACCUM_MODE), idst, vm));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::eo_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, eo_recip_fast, (DST_ACCUM_MODE), idst, vm));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::eo_rsqrt_fast_init)); }
template <uint32_t SCALE_BITS, uint32_t EPS_BITS>
ALWI void fast_rms_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, eo_rms_rsqrt_fast, (SCALE_BITS, EPS_BITS, DST_ACCUM_MODE), idst,
        VectorMode::RC));
}

template <MathFidelity FID = MathFidelity::HiFi2>
ALWI void mul_acc_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, FID>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
template <MathFidelity FID = MathFidelity::HiFi2>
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
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, MathFidelity::HiFi4>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::COL>(a, b)));
}
ALWI void mul_bcast_cols_acc2(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB<BroadcastType::COL>(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::COL, DST_ACCUM_MODE, MathFidelity::HiFi4,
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

// Generic ROW_MOP k-loop consuming `nq` uniform 64-tile pages from CB_W8 (ct=4 pc=16 OR ct=2 pc=32)!
template <MathFidelity FID>
EO_NOINL void mm_w8(uint32_t icb, uint32_t ct, uint32_t pc, uint32_t nq) {
    reconfig_data_format(CB_W8, icb);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(icb, CB_W8, 0, ct, 1)));
    UNPACK((llk_unpack_AB_matmul_init(icb, CB_W8, 0, ct, 1, 1)));
    for (uint32_t q = 0; q < nq; ++q) {
        cb_wait_front(CB_W8, PAGE_TILES);
        UNPACK(({
            for (uint32_t k = 0; k < pc; ++k) llk_unpack_AB_matmul(icb, CB_W8, q * pc + k, ct * k, ct, 1, 1);
        }));
        MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, ct, 1, pc)));
        cb_pop_front(CB_W8, PAGE_TILES);
    }
}

EO_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

// Owner emits 2 normalized bf16 tiles to CB_O16 (bcast_xn=true) OR computes fused v_part -> CB_O32 (bcast_xn=false)!
EO_HOT void owner_emit_xn(bool bcast_xn) {
    cb_wait_front(CB_XRES, 2);
    cb_wait_front(CB_RSTD, 1);
    cb_wait_front(CB_BIAS, 4);
    const uint32_t dst_cb = bcast_xn ? CB_O16 : CB_D;
    cb_reserve_back(dst_cb, 4);
    tile_regs_acquire();
    load_row_bcast_init(CB_BIAS);
    load_row_bcast(CB_BIAS, 0, 3);
    load_row_bcast(CB_BIAS, 1, 4);
    reconfig_data_format_srca(CB_XRES);
    copy_init(CB_XRES);
    copy_tile(CB_XRES, 0, 0);
    copy_tile(CB_XRES, 1, 1);
    reconfig_data_format_srca(CB_RSTD);
    copy_init(CB_RSTD);
    copy_tile(CB_RSTD, 0, 2);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0);
    mul_binary_tile(1, 2, 1);
    mul_binary_tile(0, 3, 0);
    mul_binary_tile(1, 4, 1);
    tile_regs_commit();
    if (!bcast_xn) cb_pop_front(CB_XRES, 2);
    cb_pop_front(CB_RSTD, 1);
    cb_pop_front(CB_BIAS, 4);
    tile_regs_wait();
    pack_reconfig_data_format(dst_cb);
    pack_tile<true>(0, dst_cb, 0);
    pack_tile<true>(1, dst_cb, 1);
    tile_regs_release();
    cb_push_back(dst_cb, 4);

    if (!bcast_xn) {
        // Fused final_norm -> folded action_out_proj partial (2 bf16 tiles @ CB_BOOTW[2..3] -> 1 fp32 tile)!
        cb_wait_front(CB_D, 4);
        cb_reserve_back(CB_O32, 4);
        tile_regs_acquire();
        mm_f_init<MathFidelity::HiFi4>(CB_D, CB_BOOTW);
        mm_f<MathFidelity::HiFi4>(CB_D, CB_BOOTW, 0, 2, 0);
        mm_f<MathFidelity::HiFi4>(CB_D, CB_BOOTW, 1, 3, 0);
        tile_regs_commit();
        cb_pop_front(CB_D, 4);
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_O32, 4);
    }
}

EO_HOT void phub_or_h0_reduce(bool is_h0, bool do_rsqrt) {
    const uint32_t n = is_h0 ? 4u : 8u;
    cb_wait_front(CB_RED, 8);
    cb_reserve_back(CB_O32, 4);
    tile_regs_acquire();
    if (!do_rsqrt) {
        add_acc_init(CB_RED, CB_CONST);
        for (uint32_t i = 0; i < n; ++i) add_acc(CB_RED, CB_CONST, i, CST_ZERO, 0);
    } else {
        mm_f_init<MathFidelity::HiFi3>(CB_RED, CB_CONST);
        for (uint32_t i = 0; i < n; ++i) mm_f<MathFidelity::HiFi3>(CB_RED, CB_CONST, i, CST_ONES, 0);
        fast_rsqrt_init();
        fast_rms_rsqrt<INV_LD, EPS_L>(0);
    }
    tile_regs_commit();
    cb_pop_front(CB_RED, 8);
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_O32, 4);
}

// Owner updates permanent L1 fp32 CB_XRES[2] via residual-accumulating matmul + emits local sq_sum -> CB_O32!
template <MathFidelity FID>
EO_HOT void owner_res_mm_and_sq(uint32_t icb, uint32_t icap, uint32_t nq, bool accum_res) {
    cb_wait_front(icb, icap);
    if (accum_res) {
        cb_wait_front(CB_XRES, 2);
    } else {
        cb_wait_front(CB_BIAS, 4);
    }
    cb_reserve_back(CB_O32, 4);
    tile_regs_acquire();
    if (accum_res) {
        reconfig_data_format_srca(CB_XRES);
        copy_init(CB_XRES);
        copy_tile(CB_XRES, 0, 0);
        copy_tile(CB_XRES, 1, 1);
    } else {
        load_row_bcast_init(CB_BIAS);
        load_row_bcast(CB_BIAS, 0, 0);
        load_row_bcast(CB_BIAS, 1, 1);
    }
    mm_w8<FID>(icb, 2, 32, nq);
    // sq_sum = x0^2 + x1^2 -> DST 2!
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 2);
    mul_binary_tile(1, 1, 3);
    add_binary_tile_init();
    add_binary_tile(2, 3, 2);
    tile_regs_commit();
    cb_pop_front(icb, icap);
    if (accum_res) {
        cb_pop_front(CB_XRES, 2);
    } else {
        cb_pop_front(CB_BIAS, 4);
    }
    cb_reserve_back(CB_XRES, 2);
    tile_regs_wait();
    pack_reconfig_data_format(CB_XRES);
    pack_tile<true>(0, CB_XRES, 0);
    pack_tile<true>(1, CB_XRES, 1);
    pack_to(2, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_XRES, 2);
    cb_push_back(CB_O32, 4);
}

EO_HOT void apply_act_rope(uint32_t dst_cb) {
    cb_wait_front(CB_D, 4);
    cb_reserve_back(dst_cb, 4);
    tile_regs_acquire();
    mul_acc_init<MathFidelity::HiFi4>(CB_D, CB_ROPE);
    for (uint32_t d = 0; d < 2; ++d) {
        mul_acc<MathFidelity::HiFi4>(CB_D, CB_ROPE, d, d, d);
        mul_acc<MathFidelity::HiFi4>(CB_D, CB_ROPE, d + 2, 4 + d, d);
        mul_acc<MathFidelity::HiFi4>(CB_D, CB_ROPE, d + 2, 2 + d, d + 2);
        mul_acc<MathFidelity::HiFi4>(CB_D, CB_ROPE, d, 6 + d, d + 2);
    }
    tile_regs_commit();
    cb_pop_front(CB_D, 4);
    tile_regs_wait();
    pack_reconfig_data_format(dst_cb);
    for (uint32_t d = 0; d < 4; ++d) pack_tile<true>(d, dst_cb, d);
    tile_regs_release();
    cb_push_back(dst_cb, 4);
}

EO_HOT void run_denoise_attn() {
    constexpr uint32_t NC = (NKT + 7u) / 8u;  // 2 for PT=8/12, 3 for PT=16!
    cb_wait_front(CB_Q, L_HD);
    cb_wait_front(CB_K_PREF, NKT * L_HD);
    cb_wait_front(CB_V_PREF, NKT * L_HD);

    cb_reserve_back(CB_M, 3);
    cb_reserve_back(CB_PL, 3);
    cb_reserve_back(CB_OP, 12);

    for (uint32_t ch = 0; ch < NC; ++ch) {
        const uint32_t kt0 = ch * 8u;
        const uint32_t n = (kt0 + 8u <= NKT) ? 8u : (NKT - kt0);

        // 1. S = Q @ K_ch^T + mask -> CB_SS
        cb_reserve_back(CB_SS, 8);
        tile_regs_acquire();
        reconfig_data_format(CB_K_PREF, CB_Q);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, CB_K_PREF, 1, n, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_K_PREF, 1, n, 1, L_HD)));
        UNPACK(({
            for (uint32_t d = 0; d < L_HD; ++d) llk_unpack_AB_matmul(CB_Q, CB_K_PREF, d, d * NKT + kt0, n, 1, L_HD);
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, n, 1, L_HD)));
        add_acc_init(CB_MSK, CB_CONST);
        for (uint32_t j = 0; j < n; ++j) add_acc(CB_MSK, CB_CONST, kt0 + j, CST_ZERO, j);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_SS);
        for (uint32_t j = 0; j < n; ++j) pack_tile<true>(j, CB_SS, j);
        tile_regs_release();
        cb_push_back(CB_SS, 8);
        cb_wait_front(CB_SS, 8);

        // 2. RowMax -> CB_D[0] AND CB_M[ch]
        reconfig_data_format(CB_SS, CB_CONST);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_D);
        cb_reserve_back(CB_D, 4);
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, j, CST_ONES, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_D);
        pack_tile<true>(0, CB_D, 0);
        pack_reconfig_data_format(CB_M);
        pack_tile<true>(0, CB_M, ch);
        tile_regs_release();
        reduce_uninit();
        cb_push_back(CB_D, 4);
        cb_wait_front(CB_D, 4);

        // 3. P = exp(S - m) -> CB_P
        cb_reserve_back(CB_P, 8);
        tile_regs_acquire();
        sub_bcast_cols_init(CB_SS, CB_D);
        for (uint32_t j = 0; j < n; ++j) sub_bcast_cols(CB_SS, CB_D, j, 0, j);
        fast_exp21_init();
        for (uint32_t j = 0; j < n; ++j) fast_exp21(j);
        tile_regs_commit();
        cb_pop_front(CB_SS, 8);
        cb_pop_front(CB_D, 4);
        tile_regs_wait();
        pack_reconfig_data_format(CB_P);
        for (uint32_t j = 0; j < n; ++j) pack_tile<true>(j, CB_P, j);
        tile_regs_release();
        cb_push_back(CB_P, 8);
        cb_wait_front(CB_P, 8);

        // 4. Fused P @ V_ch -> CB_OP[ch*4 + 0..3] & P @ ONES -> CB_PL[ch]
        tile_regs_acquire();
        reconfig_data_format(CB_V_PREF, CB_P);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_P, CB_V_PREF, 0, L_HD, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_P, CB_V_PREF, 0, L_HD, 1, n)));
        UNPACK(({
            for (uint32_t j = 0; j < n; ++j) llk_unpack_AB_matmul(CB_P, CB_V_PREF, j, (kt0 + j) * L_HD, L_HD, 1, n);
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, L_HD, 1, n)));
        mm_f_init<MathFidelity::HiFi2>(CB_P, CB_CONST);
        for (uint32_t j = 0; j < n; ++j) mm_f<MathFidelity::HiFi2>(CB_P, CB_CONST, j, CST_ONES, L_HD);
        tile_regs_commit();
        cb_pop_front(CB_P, 8);
        tile_regs_wait();
        pack_reconfig_data_format(CB_OP);
        for (uint32_t d = 0; d < L_HD; ++d) pack_tile<true>(d, CB_OP, ch * L_HD + d);
        pack_reconfig_data_format(CB_PL);
        pack_tile<true>(L_HD, CB_PL, ch);
        tile_regs_release();
    }
    cb_push_back(CB_M, 3);
    cb_push_back(CB_PL, 3);
    cb_push_back(CB_OP, 12);
    cb_wait_front(CB_M, 3);
    cb_wait_front(CB_PL, 3);
    cb_wait_front(CB_OP, 12);

    // 5. Exact NC-way (2-way or 3-way) fp32 online softmax merge -> CB_D[0..NC-1] -> CB_O16[0..3]!
    cb_reserve_back(CB_D, 4);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_M);
    copy_init(CB_M);
    copy_tile(CB_M, 0, 0);
    for (uint32_t ch = 0; ch < NC; ++ch) copy_tile(CB_M, ch, 1 + ch);
    binary_max_tile_init();
    for (uint32_t ch = 1; ch < NC; ++ch) binary_max_tile(0, 1 + ch, 0, VectorMode::C);
    sub_binary_tile_init();
    for (uint32_t ch = 0; ch < NC; ++ch) sub_binary_tile(1 + ch, 0, 1 + ch, VectorMode::C);
    fast_exp21_init();
    for (uint32_t ch = 0; ch < NC; ++ch) fast_exp21(1 + ch, VectorMode::C);
    reconfig_data_format_srca(CB_PL);
    copy_init(CB_PL);
    copy_tile(CB_PL, 0, 4);
    mul_binary_tile_init();
    mul_binary_tile(4, 1, 4, VectorMode::C);
    for (uint32_t ch = 1; ch < NC; ++ch) {
        copy_tile(CB_PL, ch, 5);
        mul_binary_tile_init();
        mul_binary_tile(5, 1 + ch, 5, VectorMode::C);
        add_binary_tile_init();
        add_binary_tile(4, 5, 4, VectorMode::C);
    }
    fast_recip_init();
    fast_recip(4, VectorMode::C);
    mul_binary_tile_init();
    for (uint32_t ch = 0; ch < NC; ++ch) mul_binary_tile(1 + ch, 4, 1 + ch, VectorMode::C);
    tile_regs_commit();
    cb_pop_front(CB_M, 3);
    cb_pop_front(CB_PL, 3);
    tile_regs_wait();
    pack_reconfig_data_format(CB_D);
    for (uint32_t ch = 0; ch < NC; ++ch) pack_tile<true>(1 + ch, CB_D, ch);
    tile_regs_release();
    cb_push_back(CB_D, 4);
    cb_wait_front(CB_D, 4);

    cb_reserve_back(CB_O16, 4);
    tile_regs_acquire();
    mul_bcast_cols_acc2_init(CB_OP, CB_D);
    for (uint32_t ch = 0; ch < NC; ++ch)
        for (uint32_t d = 0; d < L_HD; ++d) mul_bcast_cols_acc2(CB_OP, CB_D, ch * L_HD + d, ch, d);
    tile_regs_commit();
    cb_pop_front(CB_OP, 12);
    cb_pop_front(CB_D, 4);
    tile_regs_wait();
    pack_reconfig_data_format(CB_O16);
    for (uint32_t d = 0; d < L_HD; ++d) pack_tile<true>(d, CB_O16, d);
    tile_regs_release();
    cb_push_back(CB_O16, 4);

    cb_pop_front(CB_Q, L_HD);
    cb_pop_front(CB_K_PREF, NKT * L_HD);
    cb_pop_front(CB_V_PREF, NKT * L_HD);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    const uint32_t S = cbase(CB_SCRATCH);
    cb_point(CB_IN08, S + L1_S_H, L_I, T16);
    cb_point(CB_K_PREF, S + L1_S_KPREF, NKT * L_HD, T16);
    cb_point(CB_V_PREF, S + L1_S_VPREF, NKT * L_HD, T16);
    cb_point(CB_Q, S + L1_S_Q, L_HD, T16);
    cb_point(CB_SS, S + L1_S_SS, 8, T16);
    cb_point(CB_P, S + L1_S_P, 8, T16);
    cb_point(CB_M, S + L1_S_M, 3, T16);
    cb_point(CB_PL, S + L1_S_PL, 3, T32);
    cb_point(CB_OP, S + L1_S_OP, 12, T16);
    cb_point(CB_D, S + L1_S_D, 4, T16);

    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t qn_gu = get_arg_val<uint32_t>(1);
    auto has = [role](uint32_t b) -> bool { return (role & b) != 0; };

    cb_wait_front(CB_CONST, 5);
    cb_wait_front(CB_CTRL, 1);
    const uint32_t num_steps = read_tile_value(CB_CTRL, 0, 0);
    const uint32_t dt_bits = read_tile_value(CB_CTRL, 0, 1);
    cb_pop_front(CB_CTRL, 1);

    if (has(R_OWNER)) cb_wait_front(CB_BOOTW, 4);
    if (has(R_Q) || has(R_K)) cb_wait_front(CB_ROPE, 8);
    if (has(R_Q)) cb_wait_front(CB_MSK, NKT);
    if (has(R_H0)) {
        cb_wait_front(CB_RSTD, 1);
        cb_wait_front(CB_BOUT, 1);
        cb_reserve_back(CB_XRES, 2);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_RSTD);
        copy_init(CB_RSTD);
        copy_tile(CB_RSTD, 0, 0);
        tile_regs_commit();
        cb_pop_front(CB_RSTD, 1);
        tile_regs_wait();
        pack_to(0, CB_XRES, 0);
        tile_regs_release();
        cb_push_back(CB_XRES, 2);
    }

    for (uint32_t s = 0; s < num_steps; ++s) {
        // ==================== Phase 0: Folded Action+Time Embed -> RMS(ln1_0) ====================
        if (has(R_H0)) {
            cb_wait_front(CB_XRES, 2);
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
            cb_wait_front(CB_BIAS, 4);
            cb_reserve_back(CB_O16, 4);
            tile_regs_acquire();
            load_row_bcast_init(CB_BIAS);
            load_row_bcast(CB_BIAS, 0, 0);
            load_row_bcast(CB_BIAS, 1, 1);
            mm_f_init<MathFidelity::HiFi4>(CB_XT, CB_BOOTW);
            mm_f<MathFidelity::HiFi4>(CB_XT, CB_BOOTW, 0, 0, 0);
            mm_f<MathFidelity::HiFi4>(CB_XT, CB_BOOTW, 0, 1, 1);
            fast_silu_init();
            fast_silu(0);
            fast_silu(1);
            tile_regs_commit();
            cb_pop_front(CB_XT, 1);
            cb_pop_front(CB_BIAS, 4);
            tile_regs_wait();
            pack_reconfig_data_format(CB_O16);
            pack_tile<true>(0, CB_O16, 0);
            pack_tile<true>(1, CB_O16, 1);
            tile_regs_release();
            cb_push_back(CB_O16, 4);

            // w_time_out (2 pages) -> init CB_XRES[2] + sq_sum -> RMS(ln1_0)!
            owner_res_mm_and_sq<MM_FID>(CB_IN0, L_D, 2, false);
            owner_emit_xn(true);
        }
        if (has(R_PHUB) || has(R_H0)) phub_or_h0_reduce(has(R_H0), has(R_H0));

        // ==================== Phase 1: 36 Shared Qwen2.5-VL-3B Layers ====================
        for (uint32_t l = 0; l < L_DEPTH; ++l) {
            // 1a. QKV + RoPE + D_act + Causal FlashAttn
            if (has(R_Q)) {
                cb_wait_front(CB_IN0, L_D);
                cb_wait_front(CB_BIAS, 4);
                cb_reserve_back(CB_D, 4);
                tile_regs_acquire();
                load_row_bcast_init(CB_BIAS);
                for (uint32_t d = 0; d < 4; ++d) load_row_bcast(CB_BIAS, d, d);
                mm_w8<MM_FID>(CB_IN0, 4, 16, 4);
                tile_regs_commit();
                cb_pop_front(CB_IN0, L_D);
                cb_pop_front(CB_BIAS, 4);
                tile_regs_wait();
                pack_reconfig_data_format(CB_D);
                for (uint32_t d = 0; d < 4; ++d) pack_tile<true>(d, CB_D, d);
                tile_regs_release();
                cb_push_back(CB_D, 4);
                apply_act_rope(CB_Q);
                run_denoise_attn();
            } else if (has(R_K)) {
                cb_wait_front(CB_IN0, L_D);
                cb_reserve_back(CB_D, 4);
                tile_regs_acquire();
                mm_w8<MM_FID>(CB_IN0, 4, 16, 4);
                tile_regs_commit();
                cb_pop_front(CB_IN0, L_D);
                tile_regs_wait();
                pack_reconfig_data_format(CB_D);
                for (uint32_t d = 0; d < 4; ++d) pack_tile<true>(d, CB_D, d);
                tile_regs_release();
                cb_push_back(CB_D, 4);
                apply_act_rope(CB_Q);

                cb_wait_front(CB_Q, 4);
                cb_wait_front(CB_TD, 4);
                cb_reserve_back(CB_O16, 4);
                tile_regs_acquire();
                add_acc_init(CB_Q, CB_TD);
                for (uint32_t d = 0; d < 4; ++d) add_acc(CB_Q, CB_TD, d, d, d);
                tile_regs_commit();
                cb_pop_front(CB_Q, 4);
                cb_pop_front(CB_TD, 4);
                tile_regs_wait();
                pack_reconfig_data_format(CB_O16);
                for (uint32_t d = 0; d < 4; ++d) pack_tile<true>(d, CB_O16, d);
                tile_regs_release();
                cb_push_back(CB_O16, 4);
            } else if (has(R_V)) {
                cb_wait_front(CB_IN0, L_D);
                cb_wait_front(CB_BIAS, 4);
                cb_reserve_back(CB_O16, 4);
                tile_regs_acquire();
                load_row_bcast_init(CB_BIAS);
                for (uint32_t d = 0; d < 4; ++d) load_row_bcast(CB_BIAS, d, d);
                mm_w8<MM_FID>(CB_IN0, 4, 16, 4);
                tile_regs_commit();
                cb_pop_front(CB_IN0, L_D);
                cb_pop_front(CB_BIAS, 4);
                tile_regs_wait();
                pack_reconfig_data_format(CB_O16);
                for (uint32_t d = 0; d < 4; ++d) pack_tile<true>(d, CB_O16, d);
                tile_regs_release();
                cb_push_back(CB_O16, 4);
            }

            // 1b. W_O -> RMS(ln2_l) -> XN_mlp
            if (has(R_OWNER)) {
                owner_res_mm_and_sq<MM_FID>(CB_IN0, L_D, 2, true);
                owner_emit_xn(true);
            } else if (has(R_PHUB) || has(R_H0)) {
                phub_or_h0_reduce(has(R_H0), has(R_H0));
            }

            // 1c. 88-Core W_GU -> CB_O8 (full-cap 6 bfp8 tiles!)
            if (has(R_ALL88)) {
                cb_wait_front(CB_IN0, L_D);
                cb_reserve_back(CB_O8, 6);
                for (uint32_t qi = 0; qi < qn_gu; ++qi) {
                    tile_regs_acquire();
                    mm_w8<MLP_FID>(CB_IN0, 4, 16, 4);
                    fast_silu_init();
                    fast_silu(1);
                    fast_silu(3);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                    mul_binary_tile(2, 3, 2);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_O8);
                    pack_tile<true>(0, CB_O8, 2 * qi + 0);
                    pack_tile<true>(2, CB_O8, 2 * qi + 1);
                    tile_regs_release();
                }
                cb_push_back(CB_O8, 6);
                cb_pop_front(CB_IN0, L_D);
            }

            // 1d. W_DOWN -> RMS(ln1_{l+1} OR final_norm + fused action_out_proj!)
            if (has(R_OWNER)) {
                owner_res_mm_and_sq<MLP_FID>(CB_IN08, L_I, 11, true);
                owner_emit_xn(l + 1 < L_DEPTH);
            } else if (has(R_PHUB) || has(R_H0)) {
                phub_or_h0_reduce(has(R_H0), has(R_H0));
            }
        }

        // ==================== Phase 2: Action Out Reduce -> Exact fp32 Euler Update on H0! ====================
        if (has(R_PHUB)) {
            phub_or_h0_reduce(false, false);
        } else if (has(R_H0)) {
            cb_wait_front(CB_RED, 8);
            cb_wait_front(CB_XRES, 2);
            tile_regs_acquire();
            add_acc_init(CB_RED, CB_CONST);
            for (uint32_t i = 0; i < 4; ++i) add_acc(CB_RED, CB_CONST, i, CST_ZERO, 0);
            reconfig_data_format_srca(CB_BOUT);
            copy_init(CB_BOUT);
            copy_tile(CB_BOUT, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);  // v_t = sum(partials) + b_act_out_folded
            binop_with_scalar_tile_init();
            mul_unary_tile(0, dt_bits);  // dt * v_t
            reconfig_data_format_srca(CB_CONST);
            copy_init(CB_CONST);
            copy_tile(CB_CONST, CST_RMASK16, 2);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);  // mask to valid rows 0..15!
            reconfig_data_format_srca(CB_XRES);
            copy_init(CB_XRES);
            copy_tile(CB_XRES, 0, 1);
            add_binary_tile_init();
            add_binary_tile(1, 0, 0);  // x_t <- x_t + dt * v_t
            tile_regs_commit();
            cb_pop_front(CB_RED, 8);
            cb_pop_front(CB_XRES, 2);
            cb_reserve_back(CB_XRES, 2);
            tile_regs_wait();
            pack_to(0, CB_XRES, 0);
            tile_regs_release();
            cb_push_back(CB_XRES, 2);
        }
    }

    if (has(R_H0)) {
        cb_wait_front(CB_XRES, 2);
        cb_reserve_back(CB_O32, 4);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_XRES);
        copy_init(CB_XRES);
        copy_tile(CB_XRES, 0, 0);
        tile_regs_commit();
        cb_pop_front(CB_XRES, 2);
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_O32, 4);
        cb_pop_front(CB_BOUT, 1);
    }
    if (has(R_OWNER)) cb_pop_front(CB_BOOTW, 4);
    if (has(R_Q) || has(R_K)) cb_pop_front(CB_ROPE, 8);
    if (has(R_Q)) cb_pop_front(CB_MSK, NKT);
    cb_pop_front(CB_CONST, 5);
}
