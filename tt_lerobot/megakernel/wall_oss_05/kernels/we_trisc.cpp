// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (W05_EXPERT) TRISC: zero-barrier 64-core continuous dataflow compute for 36L Action Expert!
//   - ROW_MOP=true + k_steps on ALL matmuls (W3, Q, KV, O, GU, DOWN, ATTN)
//   - Exact 1D split-half RoPE on R_QLEAD (4 Q tiles) and R_KROPE (4 K_s tiles)
//   - Exact lower-triangular CAUSAL action self-attention + full prefix attention
//   - Exact fp32 permanent CB_XRES residual & exact fp32 Euler update with per-step dt[s] from CB_CTRL!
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
#include "we_defs.hpp"

using namespace w05;
using namespace we;

namespace {

constexpr uint32_t MAX_CHT = get_compile_time_arg_val(CT_MAX_CHT);
constexpr uint32_t EPS_E = get_compile_time_arg_val(CT_EPS_E);
constexpr uint32_t INV_ED = get_compile_time_arg_val(CT_INV_ED);
constexpr uint32_t KV_CAP = 2 * MAX_CHT * E_HD;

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

ALWI void fast_silu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::w5_silu_fast_init)); }
ALWI void fast_silu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, w5_silu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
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
ALWI void fast_rms_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, w5_rms_rsqrt_fast, (SCALE_BITS, EPS_BITS, DST_ACCUM_MODE), idst, VectorMode::RC));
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
W5_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
W5_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

// Page-by-page ct=1, rt=1 ROW_MOP over n_pages * 8 K-tiles from CB_IN0 starting at k_base
W5_NOINL void mm_ct1(uint32_t k_base, uint32_t n_pages) {
    reconfig_data_format(CB_W8, CB_IN0);
    MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE, true>(CB_IN0, CB_W8, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W8, 0, 1, 1, E_D)));
    for (uint32_t p = 0; p < n_pages; ++p) {
        cb_wait_front(CB_W8, PAGE_TILES);
        UNPACK(({
            for (uint32_t kk = 0; kk < 8; ++kk) {
                llk_unpack_AB_matmul(CB_IN0, CB_W8, k_base + p * 8 + kk, kk, 1, 1, E_D);
            }
        }));
        MATH((llk_math_matmul<MM_FID, MM_THROTTLE, true>(0, 1, 1, 8)));
        cb_pop_front(CB_W8, PAGE_TILES);
    }
}

// Page-by-page ct=2, rt=1 ROW_MOP over K=32 (8 pages of 8 tiles = 4 K-steps/page)
W5_NOINL void mm_k32_ct2() {
    reconfig_data_format(CB_W8, CB_IN0);
    MATH((llk_math_matmul_init<MLP_FID, MM_THROTTLE, true>(CB_IN0, CB_W8, 0, 2, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W8, 0, 2, 1, E_D)));
    for (uint32_t p = 0; p < 8; ++p) {
        cb_wait_front(CB_W8, PAGE_TILES);
        UNPACK(({
            for (uint32_t kk = 0; kk < 4; ++kk) {
                llk_unpack_AB_matmul(CB_IN0, CB_W8, p * 4 + kk, 2 * kk, 2, 1, E_D);
            }
        }));
        MATH((llk_math_matmul<MLP_FID, MM_THROTTLE, true>(0, 2, 1, 4)));
        cb_pop_front(CB_W8, PAGE_TILES);
    }
}

// Sum N fp32 CB_RED tiles into DST[dst] via bit-exact LoFi CST_IDENT matmul (IDENT is pure 0.0/1.0!)
W5_NOINL void sum_red_ident(uint32_t n, uint32_t dst = 0) {
    reconfig_data_format(CB_CONST, CB_RED);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_RED, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_RED, CB_CONST, 0, 1, 1, 1)));
    UNPACK(({
        for (uint32_t i = 0; i < n; ++i) llk_unpack_AB_matmul(CB_RED, CB_CONST, i, CST_IDENT, 1, 1, 1);
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(dst, 1, 1, n)));
}

// Apply exact 1D split-half RoPE on 4 tiles in src_cb -> CB_ROT (4 tiles) using resident CB_TAB[0..7]!
W5_NOINL void apply_rope4(uint32_t src_cb) {
    cb_wait_front(src_cb, E_HD);
    cb_reserve_back(CB_ROT, E_HD);
    tile_regs_acquire();
    mul_acc_init<MathFidelity::HiFi2>(src_cb, CB_TAB);
    for (uint32_t d = 0; d < 2; ++d) {
        mul_acc<MathFidelity::HiFi2>(src_cb, CB_TAB, d, d, d);
        mul_acc<MathFidelity::HiFi2>(src_cb, CB_TAB, d + 2, 4 + d, d);
        mul_acc<MathFidelity::HiFi2>(src_cb, CB_TAB, d + 2, 2 + d, d + 2);
        mul_acc<MathFidelity::HiFi2>(src_cb, CB_TAB, d, 6 + d, d + 2);
    }
    tile_regs_commit();
    cb_pop_front(src_cb, E_HD);
    tile_regs_wait();
    pack_reconfig_data_format(CB_ROT);
    for (uint32_t d = 0; d < E_HD; ++d) pack_tile<true>(d, CB_ROT, d);
    tile_regs_release();
    cb_push_back(CB_ROT, E_HD);
}

// ------------------------------------------------------------------ Partial RMS Hub (sum 8 fp32 -> CB_STO)
W5_OS void run_phub(uint32_t num_steps) {
    const uint32_t total = num_steps * RSTD_PER_STEP;
    for (uint32_t t = 0; t < total; ++t) {
        cb_wait_front(CB_RED, 8);
        cb_reserve_back(CB_STO, 1);
        tile_regs_acquire();
        sum_red_ident(8, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_STO, 0);
        tile_regs_release();
        cb_push_back(CB_STO, 1);
        cb_pop_front(CB_RED, 8);
    }
}

// ------------------------------------------------------------------ Hub H0 (noise boot + 73 rstd/step + K_OUT Euler)
W5_OS void run_h0(uint32_t num_steps, const uint32_t* dt_bits) {
    cb_wait_front(CB_RSTD, 1);
    tile_regs_acquire();
    load(CB_RSTD, 0, 0);
    tile_regs_commit();
    cb_reserve_back(CB_XRES, 1);
    cb_reserve_back(CB_QKVO, 1);
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    pack_to(0, CB_QKVO, 0);
    tile_regs_release();
    cb_push_back(CB_XRES, 1);
    cb_push_back(CB_QKVO, 1);
    cb_pop_front(CB_RSTD, 1);

    for (uint32_t s = 0; s < num_steps; ++s) {
        for (uint32_t t = 0; t < RSTD_PER_STEP; ++t) {
            cb_wait_front(CB_RED, 8);
            cb_reserve_back(CB_STO, 1);
            tile_regs_acquire();
            reconfig_data_format(CB_CONST, CB_RED);
            MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_RED, CB_CONST, 0, 1, 1)));
            UNPACK((llk_unpack_AB_matmul_init(CB_RED, CB_CONST, 0, 1, 1, 1)));
            UNPACK(({
                for (uint32_t i = 0; i < 4; ++i) llk_unpack_AB_matmul(CB_RED, CB_CONST, i, CST_ONES, 1, 1, 1);
            }));
            MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, 1, 1, 4)));
            fast_rsqrt_init();
            fast_rms_rsqrt<INV_ED, EPS_E>(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_STO, 0);
            tile_regs_release();
            cb_push_back(CB_STO, 1);
            cb_pop_front(CB_RED, 8);
        }

        // K_OUT: v_t = H_fin @ W_out; x_t += dt[s] * v_t (exact fp32!)
        cb_wait_front(CB_IN0, E_D);
        cb_wait_front(CB_XRES, 1);
        tile_regs_acquire();
        reconfig_data_format(CB_BIAS, CB_IN0);
        MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE, true>(CB_IN0, CB_BIAS, 0, 1, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_BIAS, 0, 1, 1, E_D)));
        UNPACK(({
            for (uint32_t k = 0; k < E_D; ++k) llk_unpack_AB_matmul(CB_IN0, CB_BIAS, k, k, 1, 1, E_D);
        }));
        MATH((llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE, true>(0, 1, 1, E_D)));
        binop_with_scalar_tile_init();
        mul_unary_tile(0, dt_bits[s]);
        load(CB_XRES, 0, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        cb_pop_front(CB_XRES, 1);
        cb_pop_front(CB_IN0, E_D);

        cb_reserve_back(CB_XRES, 1);
        const bool last = (s + 1 == num_steps);
        const uint32_t out_cb = last ? CB_STO : CB_QKVO;
        cb_reserve_back(out_cb, 1);
        tile_regs_wait();
        pack_to(0, CB_XRES, 0);
        pack_to(0, out_cb, 0);
        tile_regs_release();
        cb_push_back(CB_XRES, 1);
        cb_push_back(out_cb, 1);
    }
    cb_wait_front(CB_XRES, 1);
    cb_pop_front(CB_XRES, 1);
}

// ------------------------------------------------------------------ Owner Helpers
W5_NOINL void owner_in_silu() {
    // CB_MOD[0] = x_t, CB_MOD[1] = b_step[s] (row 0), CB_BIAS[0] = W_in[owner_n]
    cb_wait_front(CB_MOD, 2);
    cb_reserve_back(CB_XS, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_MOD, CB_MOD);
    unary_bcast_init<BroadcastType::ROW>(CB_MOD);
    unary_bcast<BroadcastType::ROW>(CB_MOD, 1, 0);  // b_step[s]
    reconfig_data_format(CB_BIAS, CB_MOD);
    MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE, true>(CB_MOD, CB_BIAS, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_MOD, CB_BIAS, 0, 1, 1, 1)));
    UNPACK((llk_unpack_AB_matmul(CB_MOD, CB_BIAS, 0, 0, 1, 1, 1)));
    MATH((llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE, true>(0, 1, 1, 1)));
    fast_silu_init();
    fast_silu(0);
    tile_regs_commit();
    cb_pop_front(CB_MOD, 2);
    tile_regs_wait();
    pack_to(0, CB_XS, 0);
    tile_regs_release();
    cb_push_back(CB_XS, 1);
}

W5_NOINL void owner_emit_xn() {
    // Plain RMSNorm: XN = XRES * rstd * gamma (exact fp32 scaling matching WallOSS05RMSNorm!)
    cb_wait_front(CB_XRES, 1);
    cb_wait_front(CB_RSTD, 1);
    cb_wait_front(CB_MOD, 2);
    cb_reserve_back(CB_XS, 1);
    tile_regs_acquire();
    load(CB_XRES, 0, 0);
    load(CB_RSTD, 0, 1);
    reconfig_data_format(CB_MOD, CB_MOD);
    unary_bcast_init<BroadcastType::ROW>(CB_MOD);
    unary_bcast<BroadcastType::ROW>(CB_MOD, 0, 2);  // gamma
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    mul_binary_tile(0, 2, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_XS, 0);
    tile_regs_release();
    cb_push_back(CB_XS, 1);
    cb_pop_front(CB_RSTD, 1);
    cb_pop_front(CB_MOD, 2);
}

W5_NOINL void core_w3(bool is_owner, bool pop_old) {
    cb_wait_front(CB_IN0, E_D);
    if (is_owner && pop_old) cb_wait_front(CB_XRES, 1);
    tile_regs_acquire();
    mm_ct1(is_owner ? 16u : 0u, 2);
    if (is_owner) {
        cb_wait_front(CB_RED, 8);
        sum_red_ident(1, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 1);  // x0^2
        tile_regs_commit();
        cb_pop_front(CB_RED, 8);
        if (pop_old) cb_pop_front(CB_XRES, 1);
        cb_reserve_back(CB_XRES, 1);
        cb_reserve_back(CB_STO, 1);
        tile_regs_wait();
        pack_to(0, CB_XRES, 0);
        pack_to(1, CB_STO, 0);
        tile_regs_release();
        cb_push_back(CB_XRES, 1);
        cb_push_back(CB_STO, 1);
    } else {
        tile_regs_commit();
        cb_reserve_back(CB_STO, 1);
        tile_regs_wait();
        pack_to(0, CB_STO, 0);
        tile_regs_release();
        cb_push_back(CB_STO, 1);
    }
    cb_pop_front(CB_IN0, E_D);
}

// ------------------------------------------------------------------ Layer Compute Helpers
W5_NOINL void core_qkv(uint32_t role, uint32_t att_c) {
    cb_wait_front(CB_IN0, E_D);
    cb_wait_front(CB_MOD, 2);

    // 1. Q_raw = IN0 @ W_q + b_q (4 pages) -> CB_QKVO[0]
    cb_reserve_back(CB_QKVO, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_MOD, CB_MOD);
    unary_bcast_init<BroadcastType::ROW>(CB_MOD);
    unary_bcast<BroadcastType::ROW>(CB_MOD, 0, 0);  // b_q
    mm_ct1(0, 4);
    tile_regs_commit();
    cb_pop_front(CB_MOD, 2);
    tile_regs_wait();
    pack_to(0, CB_QKVO, 0);
    tile_regs_release();
    cb_push_back(CB_QKVO, 1);

    // 2. KV_part = IN0[att_c*8 .. +7] @ W_kv (1 page) -> fp32 CB_STO[0]
    cb_reserve_back(CB_STO, 1);
    tile_regs_acquire();
    mm_ct1(att_c * 8, 1);
    tile_regs_commit();
    cb_pop_front(CB_IN0, E_D);
    tile_regs_wait();
    pack_to(0, CB_STO, 0);
    tile_regs_release();
    cb_push_back(CB_STO, 1);

    // 3. R_QLEAD applies exact split-half RoPE on 4 gathered Q tiles -> CB_ROT
    if (role & R_QLEAD) apply_rope4(CB_Q);

    // 4. R_LASTCH sums 4 KV partials + adds b_kv -> CB_QKVO[0]
    if (role & R_LASTCH) {
        cb_wait_front(CB_MOD, 2);
        cb_wait_front(CB_RED, 8);
        cb_reserve_back(CB_QKVO, 1);
        tile_regs_acquire();
        reconfig_data_format(CB_MOD, CB_MOD);
        unary_bcast_init<BroadcastType::ROW>(CB_MOD);
        unary_bcast<BroadcastType::ROW>(CB_MOD, 0, 0);  // b_k or b_v
        sum_red_ident(4, 0);
        tile_regs_commit();
        cb_pop_front(CB_MOD, 2);
        cb_pop_front(CB_RED, 8);
        tile_regs_wait();
        pack_to(0, CB_QKVO, 0);
        tile_regs_release();
        cb_push_back(CB_QKVO, 1);
    }

    // 5. R_KROPE applies exact split-half RoPE on 4 gathered K_s tiles -> CB_ROT
    if (role & R_KROPE) apply_rope4(CB_KVGATH);
}

W5_HOT void attn_unit(uint32_t chn, uint32_t npre, bool has_suf, bool is_merger, uint32_t ss_base, uint32_t mask_bits) {
    cb_point(CB_SS, ss_base, chn, T16);
    cb_reserve_back(CB_SS, chn);
    tile_regs_acquire();
    if (npre > 0) {
        reconfig_data_format(CB_KV, CB_Q);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, CB_KV, 1, npre, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV, 1, npre, 1, E_HD)));
        UNPACK(({
            for (uint32_t d = 0; d < E_HD; ++d) llk_unpack_AB_matmul(CB_Q, CB_KV, d, d * npre, npre, 1, E_HD);
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, npre, 1, E_HD)));
    }
    if (has_suf) {
        reconfig_data_format(CB_KSV, CB_Q);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, CB_KSV, 1, 1, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KSV, 1, 1, 1, E_HD)));
        UNPACK(({
            for (uint32_t d = 0; d < E_HD; ++d) llk_unpack_AB_matmul(CB_Q, CB_KSV, d, d, 1, 1, E_HD);
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(npre, 1, 1, E_HD)));
    }
    if (mask_bits) {
        add_acc_init(CB_MSK, CB_CONST);
        for (uint32_t i = 0; i < chn; ++i) {
            if ((mask_bits >> i) & 1u) add_acc(CB_MSK, CB_CONST, i, CST_ZERO, i);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < chn; ++i) pack_tile<true>(i, CB_SS, i);
    tile_regs_release();
    cb_push_back(CB_SS, chn);
    cb_wait_front(CB_SS, chn);

    // Rowmax -> CB_M (and CB_QKVO for non-merger BRISC!)
    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 1);
    if (!is_merger) cb_reserve_back(CB_QKVO, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < chn; ++i) reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, i, CST_ONES, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    if (!is_merger) pack_to(0, CB_QKVO, 0);
    tile_regs_release();
    reduce_uninit();
    cb_push_back(CB_M, 1);
    if (!is_merger) cb_push_back(CB_QKVO, 1);
    cb_wait_front(CB_M, 1);

    // P = exp(S - m)
    tile_regs_acquire();
    sub_bcast_cols_init(CB_SS, CB_M);
    for (uint32_t i = 0; i < chn; ++i) sub_bcast_cols(CB_SS, CB_M, i, 0, i);
    fast_exp21_init();
    for (uint32_t i = 0; i < chn; ++i) fast_exp21(i);
    tile_regs_commit();
    cb_pop_front(CB_SS, chn);
    cb_reserve_back(CB_SS, chn);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < chn; ++i) pack_tile<true>(i, CB_SS, i);
    tile_regs_release();
    cb_push_back(CB_SS, chn);
    cb_wait_front(CB_SS, chn);
    if (!is_merger) cb_pop_front(CB_M, 1);

    // Fused O = P @ V (DST 0..3) + l = P @ ONES (DST 4) in ONE acquire!
    cb_reserve_back(CB_OP, E_HD);
    cb_reserve_back(CB_PL, 1);
    tile_regs_acquire();
    if (npre > 0) {
        const uint32_t v_base = npre * E_HD;
        reconfig_data_format(CB_KV, CB_SS);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_KV, 0, E_HD, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV, 0, E_HD, 1, chn)));
        UNPACK(({
            for (uint32_t i = 0; i < npre; ++i) llk_unpack_AB_matmul(CB_SS, CB_KV, i, v_base + i * E_HD, E_HD, 1, chn);
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, E_HD, 1, npre)));
    }
    if (has_suf) {
        reconfig_data_format(CB_KSV, CB_SS);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_KSV, 0, E_HD, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KSV, 0, E_HD, 1, chn)));
        UNPACK((llk_unpack_AB_matmul(CB_SS, CB_KSV, npre, E_HD, E_HD, 1, chn)));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, E_HD, 1, 1)));
    }
    reconfig_data_format(CB_CONST, CB_SS);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_SS, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_CONST, 0, 1, 1, chn)));
    UNPACK(({
        for (uint32_t i = 0; i < chn; ++i) llk_unpack_AB_matmul(CB_SS, CB_CONST, i, CST_ONES, 1, 1, chn);
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(E_HD, 1, 1, chn)));
    tile_regs_commit();
    cb_pop_front(CB_SS, chn);
    tile_regs_wait();
    pack_reconfig_data_format(CB_OP);
    for (uint32_t d = 0; d < E_HD; ++d) pack_tile<true>(d, CB_OP, d);
    pack_to(E_HD, CB_PL, 0);
    tile_regs_release();
    cb_push_back(CB_OP, E_HD);
    cb_push_back(CB_PL, 1);
}

W5_HOT void attn_merge_4() {
    cb_wait_front(CB_OP, E_HD);
    cb_wait_front(CB_PL, 1);
    cb_wait_front(CB_PART, 3 * E_HD);
    cb_wait_front(CB_PM, 3);
    cb_wait_front(CB_PL_IN, 3);

    cb_reserve_back(CB_D, 4);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_M); copy_init(CB_M);
    copy_tile(CB_M, 0, 0); copy_tile(CB_M, 0, 1);
    reconfig_data_format_srca(CB_PM); copy_init(CB_PM);
    copy_tile(CB_PM, 0, 2); copy_tile(CB_PM, 1, 3); copy_tile(CB_PM, 2, 4);
    binary_max_tile_init();
    binary_max_tile(0, 2, 0, VectorMode::C);
    binary_max_tile(0, 3, 0, VectorMode::C);
    binary_max_tile(0, 4, 0, VectorMode::C);
    sub_binary_tile_init();
    for (uint32_t c = 0; c < 4; ++c) sub_binary_tile(1 + c, 0, 1 + c, VectorMode::C);
    fast_exp21_init();
    for (uint32_t c = 0; c < 4; ++c) fast_exp21(1 + c, VectorMode::C);
    load(CB_PL, 0, 0);
    reconfig_data_format_srca(CB_PL_IN); copy_init(CB_PL_IN);
    copy_tile(CB_PL_IN, 0, 5); copy_tile(CB_PL_IN, 1, 6); copy_tile(CB_PL_IN, 2, 7);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0, VectorMode::C);
    mul_binary_tile(5, 2, 5, VectorMode::C);
    mul_binary_tile(6, 3, 6, VectorMode::C);
    mul_binary_tile(7, 4, 7, VectorMode::C);
    add_binary_tile_init();
    add_binary_tile(0, 5, 0, VectorMode::C);
    add_binary_tile(0, 6, 0, VectorMode::C);
    add_binary_tile(0, 7, 0, VectorMode::C);
    fast_recip_init();
    fast_recip(0, VectorMode::C);
    mul_binary_tile_init();
    for (uint32_t c = 0; c < 4; ++c) mul_binary_tile(1 + c, 0, 1 + c, VectorMode::C);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_D);
    for (uint32_t c = 0; c < 4; ++c) pack_tile<true>(1 + c, CB_D, c);
    tile_regs_release();
    cb_push_back(CB_D, 4);
    cb_wait_front(CB_D, 4);

    cb_reserve_back(CB_CTXO, E_HD);
    tile_regs_acquire();
    mul_bcast_cols_acc2_init(CB_OP, CB_D);
    for (uint32_t d = 0; d < E_HD; ++d) mul_bcast_cols_acc2(CB_OP, CB_D, d, 0, d);
    mul_bcast_cols_acc2_init(CB_PART, CB_D);
    for (uint32_t i = 0; i < 3; ++i)
        for (uint32_t d = 0; d < E_HD; ++d) mul_bcast_cols_acc2(CB_PART, CB_D, i * E_HD + d, 1 + i, d);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_CTXO);
    for (uint32_t d = 0; d < E_HD; ++d) pack_tile<true>(d, CB_CTXO, d);
    tile_regs_release();
    cb_push_back(CB_CTXO, E_HD);

    cb_pop_front(CB_D, 4);
    cb_pop_front(CB_M, 1);
    cb_pop_front(CB_OP, E_HD);
    cb_pop_front(CB_PL, 1);
    cb_pop_front(CB_PART, 3 * E_HD);
    cb_pop_front(CB_PM, 3);
    cb_pop_front(CB_PL_IN, 3);
}

W5_NOINL void core_attn(uint32_t role, uint32_t chn, uint32_t npre, uint32_t ss_base, uint32_t mask_bits) {
    const bool has_suf = (role & R_LASTCH) != 0;
    const bool is_merger = (role & R_QLEAD) != 0;
    cb_wait_front(CB_Q, E_HD);
    if (npre > 0) cb_wait_front(CB_KV, KV_CAP);
    if (has_suf) cb_wait_front(CB_KSV, 2 * E_HD);
    attn_unit(chn, npre, has_suf, is_merger, ss_base, mask_bits);
    if (is_merger) attn_merge_4();
    cb_pop_front(CB_Q, E_HD);
    if (npre > 0) cb_pop_front(CB_KV, KV_CAP);
    if (has_suf) cb_pop_front(CB_KSV, 2 * E_HD);
}

W5_NOINL void core_o(bool is_owner) {
    cb_wait_front(CB_IN0, E_D);
    if (is_owner) cb_wait_front(CB_XRES, 1);
    tile_regs_acquire();
    if (is_owner) load(CB_XRES, 0, 0);
    mm_ct1(0, 4);
    if (is_owner) {
        cb_wait_front(CB_RED, 8);
        sum_red_ident(1, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 1);  // x_mid^2
        tile_regs_commit();
        cb_pop_front(CB_RED, 8);
        cb_pop_front(CB_XRES, 1);
        cb_reserve_back(CB_XRES, 1);
        cb_reserve_back(CB_STO, 1);
        tile_regs_wait();
        pack_to(0, CB_XRES, 0);
        pack_to(1, CB_STO, 0);
        tile_regs_release();
        cb_push_back(CB_XRES, 1);
        cb_push_back(CB_STO, 1);
    } else {
        tile_regs_commit();
        cb_reserve_back(CB_STO, 1);
        tile_regs_wait();
        pack_to(0, CB_STO, 0);
        tile_regs_release();
        cb_push_back(CB_STO, 1);
    }
    cb_pop_front(CB_IN0, E_D);
}

W5_NOINL void core_mlp() {
    // 1. K_GU: 1 pair [up, gate] -> SwiGLU -> bfp8 CB_H[1]
    cb_wait_front(CB_IN0, E_D);
    cb_reserve_back(CB_H, 1);
    tile_regs_acquire();
    mm_k32_ct2();
    fast_silu_init();
    fast_swiglu(0);
    tile_regs_commit();
    cb_pop_front(CB_IN0, E_D);
    tile_regs_wait();
    pack_to(0, CB_H, 0);
    tile_regs_release();
    cb_push_back(CB_H, 1);

    // 2. K_DOWN: 2 pairs of ct=2, K=8 (4 output cols in ONE acquire!) -> fp32 CB_DP[4]
    cb_wait_front(CB_HG, 8);
    cb_reserve_back(CB_DP, 4);
    tile_regs_acquire();
    reconfig_data_format(CB_W8, CB_HG);
    MATH((llk_math_matmul_init<MLP_FID, MM_THROTTLE, true>(CB_HG, CB_W8, 0, 2, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_HG, CB_W8, 0, 2, 1, 8)));
    for (uint32_t j = 0; j < 2; ++j) {
        for (uint32_t p = 0; p < 2; ++p) {
            cb_wait_front(CB_W8, PAGE_TILES);
            UNPACK(({
                for (uint32_t kk = 0; kk < 4; ++kk) {
                    llk_unpack_AB_matmul(CB_HG, CB_W8, p * 4 + kk, 2 * kk, 2, 1, 8);
                }
            }));
            MATH((llk_math_matmul<MLP_FID, MM_THROTTLE, true>(j * 2, 2, 1, 4)));
            cb_pop_front(CB_W8, PAGE_TILES);
        }
    }
    tile_regs_commit();
    cb_pop_front(CB_HG, 8);
    tile_regs_wait();
    pack_reconfig_data_format(CB_DP);
    for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, CB_DP, i);
    tile_regs_release();
    cb_push_back(CB_DP, 4);
}

W5_NOINL void owner_down_res_add() {
    cb_wait_front(CB_XRES, 1);
    cb_wait_front(CB_RED, 8);
    tile_regs_acquire();
    load(CB_XRES, 0, 0);
    sum_red_ident(8, 0);
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 1);  // x_new^2
    tile_regs_commit();
    cb_pop_front(CB_XRES, 1);
    cb_pop_front(CB_RED, 8);
    cb_reserve_back(CB_XRES, 1);
    cb_reserve_back(CB_STO, 1);
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    pack_to(1, CB_STO, 0);
    tile_regs_release();
    cb_push_back(CB_XRES, 1);
    cb_push_back(CB_STO, 1);
}

W5_OS void run_compute(uint32_t role, uint32_t att_c, uint32_t chn, uint32_t npre, uint32_t num_steps, uint32_t mask_bits) {
    const uint32_t ss_base = cbase(CB_SS);
    const bool is_owner = (role & R_OWNER) != 0;
    for (uint32_t s = 0; s < num_steps; ++s) {
        if (is_owner) owner_in_silu();
        core_w3(is_owner, s > 0);
        if (is_owner) owner_emit_xn();

        for (uint32_t l = 0; l < E_L; ++l) {
            core_qkv(role, att_c);
            core_attn(role, chn, npre, ss_base, mask_bits);
            core_o(is_owner);
            if (is_owner) owner_emit_xn();
            core_mlp();
            if (is_owner) {
                owner_down_res_add();
                owner_emit_xn();
            }
        }
    }
    if (is_owner) {
        cb_wait_front(CB_XRES, 1);
        cb_pop_front(CB_XRES, 1);
    }
}

}  // namespace

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t att_c = get_arg_val<uint32_t>(1);
    const uint32_t chn = get_arg_val<uint32_t>(2);
    const uint32_t npre = get_arg_val<uint32_t>(3);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_QKVO);

    cb_wait_front(CB_CTRL, 1);
    const uint32_t num_steps = read_tile_value(CB_CTRL, 0, 0);
    uint32_t dt_bits[MAX_STEPS];
    for (uint32_t s = 0; s < MAX_STEPS; ++s) dt_bits[s] = read_tile_value(CB_CTRL, 0, 1 + s);

    const bool computes = (role & (R_COMPUTE | R_PHUB | R_H0)) != 0;
    if (!computes) {
        cb_pop_front(CB_CTRL, 1);
        return;
    }

    cb_wait_front(CB_CONST, 4);
    if (role & (R_QLEAD | R_KROPE)) cb_wait_front(CB_TAB, 8);
    uint32_t mask_bits = 0;
    if (role & R_COMPUTE) {
        cb_wait_front(CB_MSK, MAX_CHT);
        mask_bits = read_tile_value(CB_CTRL, 0, 31);
    }
    cb_pop_front(CB_CTRL, 1);
    if (role & R_OWNER) {
        cb_wait_front(CB_BIAS, 1);
    } else if (role & R_H0) {
        cb_wait_front(CB_BIAS, E_D);
    }

    if (role & R_H0) {
        run_h0(num_steps, dt_bits);
    } else if (role & R_PHUB) {
        run_phub(num_steps);
    } else if (role & R_COMPUTE) {
        run_compute(role, att_c, chn, npre, num_steps, mask_bits);
    }

    if (role & R_OWNER) {
        cb_pop_front(CB_BIAS, 1);
    } else if (role & R_H0) {
        cb_pop_front(CB_BIAS, E_D);
    }
    if (role & R_COMPUTE) cb_pop_front(CB_MSK, MAX_CHT);
    if (role & (R_QLEAD | R_KROPE)) cb_pop_front(CB_TAB, 8);
    cb_pop_front(CB_CONST, 4);
}
