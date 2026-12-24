// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (G05_EXPERT) TRISC: zero-barrier continuous dataflow engine!
//   - ROW_MOP=true + k_steps block matmuls over depth-4 trid CB_W8
//   - Hardware BroadcastType::ROW compact L1-resident AdaRMS & QK-Norm weights
//   - Permanent L1-resident 6-layer bfp8 KV caches ([d, t] K layout -> single ct=PT ROW_MOP Q@K^T!)
//   - Fast hoisted Blackhole SFPU (SiLU, sigmoid, exp, recip, fused RMS rsqrt)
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
#include "ge_defs.hpp"

using namespace g05;
using namespace ge;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t EPS_E = get_compile_time_arg_val(CT_EPS_E);
constexpr uint32_t INV_1024 = 0x3A800000u;  // 1.0f / 1024.0f
constexpr uint32_t INV_256 = 0x3B800000u;   // 1.0f / 256.0f
constexpr uint32_t LAYER_KV_TILES = 2 * PT * E_HD;
constexpr uint32_t LAYER_KV_BYTES = LAYER_KV_TILES * T8;

#ifdef G05_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(G05_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
constexpr MathFidelity EXP_FID = (MM_FID == MathFidelity::HiFi2 || MM_FID == MathFidelity::LoFi)
                                     ? MathFidelity::LoFi
                                     : MM_FID;
#ifdef G05_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(G05_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif

ALWI void fast_silu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::g05_silu_fast_init)); }
ALWI void fast_silu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, g05_silu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_sigmoid_init() {
    MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::sigmoid>(sfpu::g05_sigmoid_fast_init));
}
ALWI void fast_sigmoid(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, g05_sigmoid_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_exp_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::g05_exp21_fast_init)); }
ALWI void fast_exp(uint32_t idst, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, g05_exp21_fast, (DST_ACCUM_MODE), idst, vm));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::g05_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, g05_recip_fast, (DST_ACCUM_MODE), idst, vm));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::g05_rsqrt_fast_init)); }
template <uint32_t SCALE_BITS, uint32_t EPS_BITS>
ALWI void fast_rms_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, g05_rms_rsqrt_fast, (SCALE_BITS, EPS_BITS, DST_ACCUM_MODE), idst,
        VectorMode::RC));
}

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

ALWI void mul_acc2_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi2>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void mul_acc2(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi2,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}
ALWI void mul_acc_lofi_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::LoFi>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void mul_acc_lofi(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}
ALWI void fpu_mul_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi2>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void fpu_mul(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi2,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, true)));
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

G05_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
G05_NOINL void load_ada(uint32_t idx, uint32_t dst) {
    reconfig_data_format(CB_CONST, CB_ADA_RAW);
    add_bcast_rows_init(CB_CONST, CB_ADA_RAW);
    add_tiles_bcast_rows(CB_CONST, CB_ADA_RAW, CST_ZERO, idx >> 5, dst, idx & 31u);
}
G05_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
G05_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
G05_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
G05_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

// Page-by-page ct=2, rt=1 ROW_MOP matmul over K=32 tiles (8 pages of 8 tiles = 4 K-steps/page) into DST[dst0..dst0+1]
G05_NOINL void mm_k32_ct2(uint32_t dst0) {
    reconfig_data_format(CB_W8, CB_IN0);
    MATH((llk_math_matmul_init<EXP_FID, MM_THROTTLE, true>(CB_IN0, CB_W8, 0, 2, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W8, 0, 2, 1, E_D)));
    for (uint32_t kb = 0; kb < 8; ++kb) {
        cb_wait_front(CB_W8, PAGE_TILES);
        UNPACK(({
            for (uint32_t kk = 0; kk < 4; ++kk) {
                llk_unpack_AB_matmul(CB_IN0, CB_W8, kb * 4 + kk, 2 * kk, 2, 1, E_D);
            }
        }));
        MATH((llk_math_matmul<EXP_FID, MM_THROTTLE, true>(dst0, 2, 1, 4)));
        cb_pop_front(CB_W8, PAGE_TILES);
    }
}

// Page-by-page ct=1, rt=1 ROW_MOP matmul over K=64 tiles (8 pages of 8 tiles) from CB_CTX into DST[0]
G05_NOINL void mm_k64_ct1_ctx() {
    reconfig_data_format(CB_W8, CB_CTX);
    MATH((llk_math_matmul_init<EXP_FID, MM_THROTTLE, true>(CB_CTX, CB_W8, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_CTX, CB_W8, 0, 1, 1, E_NQ)));
    for (uint32_t kb = 0; kb < 8; ++kb) {
        cb_wait_front(CB_W8, PAGE_TILES);
        UNPACK(({
            for (uint32_t kk = 0; kk < 8; ++kk) {
                llk_unpack_AB_matmul(CB_CTX, CB_W8, kb * 8 + kk, kk, 1, 1, E_NQ);
            }
        }));
        MATH((llk_math_matmul<EXP_FID, MM_THROTTLE, true>(0, 1, 1, 8)));
        cb_pop_front(CB_W8, PAGE_TILES);
    }
}

// Page-by-page ct=2, rt=1 ROW_MOP matmul over K=16 tiles (4 pages of 8 tiles) from CB_HG into DST[dst0..dst0+1]
G05_NOINL void mm_k16_ct2_hg(uint32_t dst0) {
    reconfig_data_format(CB_W8, CB_HG);
    MATH((llk_math_matmul_init<EXP_FID, MM_THROTTLE, true>(CB_HG, CB_W8, 0, 2, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_HG, CB_W8, 0, 2, 1, 16)));
    for (uint32_t kb = 0; kb < 4; ++kb) {
        cb_wait_front(CB_W8, PAGE_TILES);
        UNPACK(({
            for (uint32_t kk = 0; kk < 4; ++kk) {
                llk_unpack_AB_matmul(CB_HG, CB_W8, kb * 4 + kk, 2 * kk, 2, 1, 16);
            }
        }));
        MATH((llk_math_matmul<EXP_FID, MM_THROTTLE, true>(dst0, 2, 1, 4)));
        cb_pop_front(CB_W8, PAGE_TILES);
    }
}

// ------------------------------------------------------------------ H0 routines
G05_HOT void h0_rms() {
    cb_wait_front(CB_STAT, E_D);
    cb_reserve_back(CB_SCR, 1);
    tile_regs_acquire();
    mul_acc_lofi_init(CB_STAT, CB_STAT);
    for (uint32_t k = 0; k < E_D; ++k) {
        mul_acc_lofi(CB_STAT, CB_STAT, k, k, 0);
    }
    tile_regs_commit();
    cb_pop_front(CB_STAT, E_D);  // pop BEFORE pushing CB_ROUT -> guarantees CB_STAT free before next round!
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    tile_regs_release();
    cb_push_back(CB_SCR, 1);

    cb_wait_front(CB_SCR, 1);
    cb_reserve_back(CB_ROUT, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::LoFi>(CB_SCR, CB_CONST);
    mm_f<MathFidelity::LoFi>(CB_SCR, CB_CONST, 0, CST_ONES, 0);
    fast_rsqrt_init();
    fast_rms_rsqrt<INV_1024, EPS_E>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_ROUT, 0);
    tile_regs_release();
    cb_push_back(CB_ROUT, 1);
    cb_pop_front(CB_SCR, 1);
}

G05_OS void run_h0(uint32_t num_steps, uint32_t dt_bits) {
    cb_wait_front(CB_PL, 2);   // [0]=noise, [1]=dim_mask (kept resident!)
    cb_wait_front(CB_TAB, 1);  // [0]=b_out
    cb_wait_front(CB_W16, E_D);

    // Seed CB_XRES and CB_XT32 with initial fp32 noise
    tile_regs_acquire();
    load(CB_PL, 0, 0);
    tile_regs_commit();
    cb_reserve_back(CB_XRES, 1);
    cb_reserve_back(CB_XT32, 1);
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    pack_to(0, CB_XT32, 0);
    tile_regs_release();
    cb_push_back(CB_XRES, 1);
    cb_push_back(CB_XT32, 1);

    for (uint32_t s = 0; s < num_steps; ++s) {
        for (uint32_t m = 0; m < 1 + 2 * E_L; ++m) {
            h0_rms();
        }

        // K_OUT + Euler integration + action_dim_is_pad mask
        cb_wait_front(CB_IN0, E_D);
        cb_wait_front(CB_XRES, 1);
        tile_regs_acquire();
        load(CB_TAB, 0, 0);  // b_out
        reconfig_data_format(CB_W16, CB_IN0);
        MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE, true>(CB_IN0, CB_W16, 0, 1, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W16, 0, 1, 1, E_D)));
        UNPACK(({
            for (uint32_t k = 0; k < E_D; ++k) {
                llk_unpack_AB_matmul(CB_IN0, CB_W16, k, k, 1, 1, E_D);
            }
        }));
        MATH((llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE, true>(0, 1, 1, E_D)));
        fscale(0, dt_bits);
        load(CB_XRES, 0, 1);
        fadd(0, 1, 0);
        load(CB_PL, 1, 1);  // dim_valid_mask
        fmul(0, 1, 0);
        tile_regs_commit();
        cb_pop_front(CB_XRES, 1);
        cb_pop_front(CB_IN0, E_D);

        const uint32_t out_cb = (s + 1 == num_steps) ? CB_ROUT : CB_XT32;
        cb_reserve_back(CB_XRES, 1);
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
    cb_pop_front(CB_W16, E_D);
    cb_pop_front(CB_TAB, 1);
    cb_pop_front(CB_PL, 2);
}

// ------------------------------------------------------------------ Owner routines
G05_NOINL void owner_adanorm(uint32_t ada_idx, bool pop_xres) {
    cb_wait_front(CB_XRES, 1);
    cb_wait_front(CB_RSTD, 1);
    tile_regs_acquire();
    load(CB_XRES, 0, 0);
    load(CB_RSTD, 0, 1);
    fmul(0, 1, 0);
    load_ada(ada_idx + 0, 2);  // 1 + scale
    fmul(0, 2, 0);
    load_ada(ada_idx + 1, 3);  // shift (fresh zeroed DST[3]!)
    fadd(0, 3, 0);
    tile_regs_commit();
    cb_pop_front(CB_RSTD, 1);
    if (pop_xres) {
        cb_pop_front(CB_XRES, 1);
    }
    cb_reserve_back(CB_H, 1);
    tile_regs_wait();
    pack_to(0, CB_H, 0);
    tile_regs_release();
    cb_push_back(CB_H, 1);
}

G05_NOINL void owner_in(uint32_t step) {
    cb_wait_front(CB_XT32, 1);
    tile_regs_acquire();
    load(CB_TAB, 0, 0);  // b_in
    mm_init_f<MathFidelity::HiFi2>(CB_XT32, CB_TAB);
    mm_f<MathFidelity::HiFi2>(CB_XT32, CB_TAB, 0, 1, 0);  // x_t @ W_in
    tile_regs_commit();
    cb_pop_front(CB_XT32, 1);
    cb_reserve_back(CB_XRES, 1);
    cb_reserve_back(CB_H, 1);
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    pack_to(0, CB_H, 0);
    tile_regs_release();
    cb_push_back(CB_XRES, 1);
    cb_push_back(CB_H, 1);
    owner_adanorm(step * E_ADA_VECS + 0, false);
}

G05_NOINL void owner_o(uint32_t ada_base) {
    cb_wait_front(CB_CTX, E_NQ);
    cb_wait_front(CB_XRES, 1);
    tile_regs_acquire();
    mm_k64_ct1_ctx();
    load_ada(ada_base + 0, 1);  // g1
    fmul(0, 1, 0);
    load(CB_XRES, 0, 1);
    fadd(0, 1, 0);
    tile_regs_commit();
    cb_pop_front(CB_XRES, 1);
    cb_pop_front(CB_CTX, E_NQ);
    cb_reserve_back(CB_XRES, 1);
    cb_reserve_back(CB_H, 1);
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    pack_to(0, CB_H, 0);
    tile_regs_release();
    cb_push_back(CB_XRES, 1);
    cb_push_back(CB_H, 1);
    owner_adanorm(ada_base + 1, false);
}

G05_NOINL void owner_down_reduce(uint32_t ada_base, bool is_last) {
    cb_wait_front(CB_RED, 8);
    cb_wait_front(CB_XRES, 1);
    tile_regs_acquire();
    add_acc_init(CB_RED, CB_CONST);
    for (uint32_t kg = 0; kg < 8; ++kg) {
        add_acc(CB_RED, CB_CONST, kg, CST_ZERO, 0);
    }
    load_ada(ada_base + 3, 1);  // g2
    fmul(0, 1, 0);
    load(CB_XRES, 0, 1);
    fadd(0, 1, 0);
    tile_regs_commit();
    cb_pop_front(CB_XRES, 1);
    cb_pop_front(CB_RED, 8);
    cb_reserve_back(CB_XRES, 1);
    cb_reserve_back(CB_H, 1);
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    pack_to(0, CB_H, 0);
    tile_regs_release();
    cb_push_back(CB_XRES, 1);
    cb_push_back(CB_H, 1);
    owner_adanorm(ada_base + 4, is_last);
}

// ------------------------------------------------------------------ QKV + QK-Norm + FlashAttention + MLP
G05_NOINL void core_qkv() {
    cb_wait_front(CB_IN0, E_D);
    tile_regs_acquire();
    mm_k32_ct2(0);
    tile_regs_commit();
    cb_pop_front(CB_IN0, E_D);
    tile_regs_wait();
    pack_reconfig_data_format(CB_QKVO);
    cb_reserve_back(CB_QKVO, 1);
    pack_tile<true>(0, CB_QKVO, 0);
    cb_push_back(CB_QKVO, 1);
    cb_reserve_back(CB_QKVO, 1);
    pack_tile<true>(1, CB_QKVO, 0);
    cb_push_back(CB_QKVO, 1);
    tile_regs_release();
}

G05_HOT void core_qknorm(uint32_t layer, uint32_t out_cb, bool pop_q) {
    cb_wait_front(CB_Q, 16);

    // 1. rstd over 8 tiles (256 dims)
    cb_reserve_back(CB_SCR, 1);
    tile_regs_acquire();
    mul_acc2_init(CB_Q, CB_Q);
    for (uint32_t d = 0; d < E_HD; ++d) {
        mul_acc2(CB_Q, CB_Q, d, d, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    tile_regs_release();
    cb_push_back(CB_SCR, 1);
    cb_wait_front(CB_SCR, 1);

    tile_regs_acquire();
    mm_init_f<MathFidelity::LoFi>(CB_SCR, CB_CONST);
    mm_f<MathFidelity::LoFi>(CB_SCR, CB_CONST, 0, CST_ONES, 0);
    fast_rsqrt_init();
    fast_rms_rsqrt<INV_256, EPS_E>(0);
    tile_regs_commit();
    cb_pop_front(CB_SCR, 1);
    cb_reserve_back(CB_SCR, 1);
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    tile_regs_release();
    cb_push_back(CB_SCR, 1);
    cb_wait_front(CB_SCR, 1);

    // 2. First 4 tiles (0..3) * rstd * qknorm_w + partial split-half RoPE on tiles 0..1
    cb_reserve_back(out_cb, E_HD);
    tile_regs_acquire();
    fpu_mul_init(CB_Q, CB_SCR);
    for (uint32_t d = 0; d < 4; ++d) {
        fpu_mul(CB_Q, CB_SCR, d, 0, d);
    }
    reconfig_data_format(CB_CONST, CB_TAB);
    add_bcast_rows_init(CB_CONST, CB_TAB);
    for (uint32_t d = 0; d < 4; ++d) {
        const uint32_t idx = layer * 8 + d;
        add_tiles_bcast_rows(CB_CONST, CB_TAB, CST_ZERO, 4 + (idx >> 5), 4 + d, idx & 31u);
    }
    mul_binary_tile_init();
    for (uint32_t d = 0; d < 4; ++d) {
        mul_binary_tile(d, 4 + d, d);
    }
    // Split-half RoPE on DST[0], DST[1] using CB_TAB[0..3] = [cos0, sin0, cos1, sin1]
    reconfig_data_format_srca(CB_TAB);
    copy_init(CB_TAB);
    copy_tile(CB_TAB, 0, 4);  // cos0
    copy_tile(CB_TAB, 1, 5);  // sin0 (-sin)
    copy_tile(CB_TAB, 2, 6);  // cos1
    copy_tile(CB_TAB, 3, 7);  // sin1 (+sin)
    mul_binary_tile_init();
    mul_binary_tile(1, 5, 5);  // x1 * sin0
    mul_binary_tile(1, 6, 1);  // x1 * cos1
    mul_binary_tile(0, 7, 7);  // x0 * sin1
    mul_binary_tile(0, 4, 0);  // x0 * cos0
    add_binary_tile_init();
    add_binary_tile(0, 5, 0);  // out0
    add_binary_tile(1, 7, 1);  // out1
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(out_cb);
    for (uint32_t d = 0; d < 4; ++d) {
        pack_tile<true>(d, out_cb, d);
    }
    tile_regs_release();

    // 3. Last 4 tiles (4..7) * rstd * qknorm_w (unrotated)
    tile_regs_acquire();
    fpu_mul_init(CB_Q, CB_SCR);
    for (uint32_t d = 0; d < 4; ++d) {
        fpu_mul(CB_Q, CB_SCR, 4 + d, 0, d);
    }
    reconfig_data_format(CB_CONST, CB_TAB);
    add_bcast_rows_init(CB_CONST, CB_TAB);
    for (uint32_t d = 0; d < 4; ++d) {
        const uint32_t idx = layer * 8 + 4 + d;
        add_tiles_bcast_rows(CB_CONST, CB_TAB, CST_ZERO, 4 + (idx >> 5), 4 + d, idx & 31u);
    }
    mul_binary_tile_init();
    for (uint32_t d = 0; d < 4; ++d) {
        mul_binary_tile(d, 4 + d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(out_cb);
    for (uint32_t d = 0; d < 4; ++d) {
        pack_tile<true>(d, out_cb, 4 + d);
    }
    tile_regs_release();
    cb_push_back(out_cb, E_HD);
    cb_pop_front(CB_SCR, 1);
    if (pop_q) {
        cb_pop_front(CB_Q, 16);
    }
}

// Self-only (nkt=1) or single-pass Cross+Self (PT <= 7 -> nkt = PT+1 <= 8) + fused `* sigmoid(Gate)`
G05_HOT void attn_single(bool is_cross, uint32_t ss_base) {
    const uint32_t nkt = is_cross ? (PT + 1) : 1u;
    cb_point(CB_SS, ss_base, nkt, T16);
    cb_reserve_back(CB_SS, nkt);
    tile_regs_acquire();
    if (is_cross) {
        // Prefix K in [d, t] layout -> ONE single ct=PT, rt=1 ROW_MOP Q@K^T!
        reconfig_data_format(CB_KV, CB_QN);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_QN, CB_KV, 1, PT, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_QN, CB_KV, 1, PT, 1, E_HD)));
        UNPACK(({
            for (uint32_t d = 0; d < E_HD; ++d) {
                llk_unpack_AB_matmul(CB_QN, CB_KV, d, d * PT, PT, 1, E_HD);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, PT, 1, E_HD)));
        // Self K (1 tile) into DST[PT]
        mm_init_f<ATT_FID>(CB_QN, CB_KSV, 1);
        for (uint32_t d = 0; d < E_HD; ++d) {
            mm_f<ATT_FID>(CB_QN, CB_KSV, d, d, PT);
        }
        add_acc_init(CB_MSK, CB_CONST);
        for (uint32_t i = 0; i < PT; ++i) {
            add_acc(CB_MSK, CB_CONST, i, CST_ZERO, i);
        }
    } else {
        mm_init_f<ATT_FID>(CB_QN, CB_KSV, 1);
        for (uint32_t d = 0; d < E_HD; ++d) {
            mm_f<ATT_FID>(CB_QN, CB_KSV, d, d, 0);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < nkt; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, nkt);
    cb_wait_front(CB_SS, nkt);

    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 2);
    tile_regs_acquire();
    for (uint32_t i = 0; i < nkt; ++i) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, i, CST_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, 2);
    cb_wait_front(CB_M, 2);

    reconfig_data_format(CB_SS, CB_M);
    sub_bcast_cols_init(CB_SS, CB_M);
    fast_exp_init();
    tile_regs_acquire();
    for (uint32_t i = 0; i < nkt; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i, 0, i);
        fast_exp(i);
    }
    tile_regs_commit();
    cb_pop_front(CB_SS, nkt);
    cb_reserve_back(CB_SS, nkt);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < nkt; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, nkt);
    cb_wait_front(CB_SS, nkt);
    cb_pop_front(CB_M, 2);

    cb_reserve_back(CB_PL, 2);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_SS);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_SS, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_CONST, 0, 1, 1, nkt)));
    UNPACK(({
        for (uint32_t i = 0; i < nkt; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_CONST, i, CST_ONES, 1, 1, nkt);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, 1, 1, nkt)));
    fast_recip_init();
    fast_recip(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_PL, 0);
    tile_regs_release();
    cb_push_back(CB_PL, 2);
    cb_wait_front(CB_PL, 2);

    cb_reserve_back(CB_CTXO, E_HD);
    for (uint32_t d0 = 0; d0 < E_HD; d0 += 4) {
        tile_regs_acquire();
        if (is_cross) {
            reconfig_data_format(CB_KV, CB_SS);
            MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_KV, 0, 4, 1)));
            UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV, 0, 4, 1, nkt)));
            UNPACK(({
                for (uint32_t i = 0; i < PT; ++i) {
                    llk_unpack_AB_matmul(CB_SS, CB_KV, i, (PT + i) * E_HD + d0, 4, 1, nkt);
                }
            }));
            MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 4, 1, PT)));
            reconfig_data_format(CB_KSV, CB_SS);
            MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_KSV, 0, 4, 1)));
            UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KSV, 0, 4, 1, nkt)));
            UNPACK((llk_unpack_AB_matmul(CB_SS, CB_KSV, PT, E_HD + d0, 4, 1, nkt)));
            MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 4, 1, 1)));
        } else {
            reconfig_data_format(CB_KSV, CB_SS);
            MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_KSV, 0, 4, 1)));
            UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KSV, 0, 4, 1, 1)));
            UNPACK((llk_unpack_AB_matmul(CB_SS, CB_KSV, 0, E_HD + d0, 4, 1, 1)));
            MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 4, 1, 1)));
        }
        load(CB_PL, 0, 4);
        mul_binary_tile_init();
        for (uint32_t j = 0; j < 4; ++j) {
            mul_binary_tile(j, 4, j);
        }
        reconfig_data_format_srca(CB_Q);
        copy_init(CB_Q);
        for (uint32_t j = 0; j < 4; ++j) {
            copy_tile(CB_Q, E_HD + d0 + j, 4 + j);
        }
        fast_sigmoid_init();
        for (uint32_t j = 0; j < 4; ++j) {
            fast_sigmoid(4 + j);
        }
        mul_binary_tile_init();
        for (uint32_t j = 0; j < 4; ++j) {
            mul_binary_tile(j, 4 + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_CTXO);
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile<true>(j, CB_CTXO, d0 + j);
        }
        tile_regs_release();
    }
    cb_push_back(CB_CTXO, E_HD);
    cb_pop_front(CB_PL, 2);
    cb_pop_front(CB_SS, nkt);
}

// Clean 8 + 1 chunked FlashAttention for PT == 8 (l128): chunk 0 = 8 prefix tiles (CB_KV), chunk 1 = 1 self tile (CB_KSV)
G05_HOT void attn_chunk_pure(uint32_t kvcb, uint32_t v_off, uint32_t n, uint32_t ss_base, bool is_prefix) {
    cb_point(CB_SS, ss_base, n, T16);
    cb_reserve_back(CB_SS, n);
    tile_regs_acquire();
    if (is_prefix) {
        reconfig_data_format(kvcb, CB_QN);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_QN, kvcb, 1, n, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_QN, kvcb, 1, n, 1, E_HD)));
        UNPACK(({
            for (uint32_t d = 0; d < E_HD; ++d) {
                llk_unpack_AB_matmul(CB_QN, kvcb, d, d * n, n, 1, E_HD);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, n, 1, E_HD)));
        add_acc_init(CB_MSK, CB_CONST);
        for (uint32_t i = 0; i < n; ++i) {
            add_acc(CB_MSK, CB_CONST, i, CST_ZERO, i);
        }
    } else {
        mm_init_f<ATT_FID>(CB_QN, kvcb, 1);
        for (uint32_t d = 0; d < E_HD; ++d) {
            mm_f<ATT_FID>(CB_QN, kvcb, d, d, 0);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, n);
    cb_wait_front(CB_SS, n);

    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, i, CST_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, 1);
    const uint32_t m_idx = is_prefix ? 0u : 1u;
    cb_wait_front(CB_M, m_idx + 1);

    reconfig_data_format(CB_SS, CB_M);
    sub_bcast_cols_init(CB_SS, CB_M);
    fast_exp_init();
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i, m_idx, i);
        fast_exp(i);
    }
    tile_regs_commit();
    cb_pop_front(CB_SS, n);
    cb_reserve_back(CB_SS, n);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, n);
    cb_wait_front(CB_SS, n);

    cb_reserve_back(CB_PL, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_SS);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_SS, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_CONST, 0, 1, 1, n)));
    UNPACK(({
        for (uint32_t i = 0; i < n; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_CONST, i, CST_ONES, 1, 1, n);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, 1, 1, n)));
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_PL, 0);
    tile_regs_release();
    cb_push_back(CB_PL, 1);

    cb_reserve_back(CB_OP, E_HD);
    for (uint32_t d0 = 0; d0 < E_HD; d0 += 4) {
        tile_regs_acquire();
        reconfig_data_format(kvcb, CB_SS);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, kvcb, 0, 4, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_SS, kvcb, 0, 4, 1, n)));
        UNPACK(({
            for (uint32_t i = 0; i < n; ++i) {
                llk_unpack_AB_matmul(CB_SS, kvcb, i, v_off + i * E_HD + d0, 4, 1, n);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 4, 1, n)));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OP);
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile<true>(j, CB_OP, d0 + j);
        }
        tile_regs_release();
    }
    cb_push_back(CB_OP, E_HD);
    cb_pop_front(CB_SS, n);
}

G05_HOT void attn_merge_2() {
    cb_wait_front(CB_OP, 2 * E_HD);
    cb_wait_front(CB_M, 2);
    cb_wait_front(CB_PL, 2);
    cb_reserve_back(CB_D, 2);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_M);
    copy_init(CB_M);
    copy_tile(CB_M, 0, 0);
    copy_tile(CB_M, 0, 1);
    copy_tile(CB_M, 1, 2);
    binary_max_tile_init();
    binary_max_tile(0, 2, 0, VectorMode::C);
    sub_binary_tile_init();
    sub_binary_tile(1, 0, 1, VectorMode::C);
    sub_binary_tile(2, 0, 2, VectorMode::C);
    fast_exp_init();
    fast_exp(1, VectorMode::C);
    fast_exp(2, VectorMode::C);
    reconfig_data_format_srca(CB_PL);
    copy_init(CB_PL);
    copy_tile(CB_PL, 0, 0);
    copy_tile(CB_PL, 1, 7);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0, VectorMode::C);
    mul_binary_tile(7, 2, 7, VectorMode::C);
    add_binary_tile_init();
    add_binary_tile(0, 7, 0, VectorMode::C);
    fast_recip_init();
    fast_recip(0, VectorMode::C);
    mul_binary_tile_init();
    mul_binary_tile(1, 0, 1, VectorMode::C);
    mul_binary_tile(2, 0, 2, VectorMode::C);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_D);
    pack_tile<true>(1, CB_D, 0);
    pack_tile<true>(2, CB_D, 1);
    tile_regs_release();
    cb_push_back(CB_D, 2);
    cb_wait_front(CB_D, 2);

    cb_reserve_back(CB_CTXO, E_HD);
    for (uint32_t d0 = 0; d0 < E_HD; d0 += 4) {
        tile_regs_acquire();
        mul_bcast_cols_acc2_init(CB_OP, CB_D);
        for (uint32_t p = 0; p < 2; ++p) {
            for (uint32_t j = 0; j < 4; ++j) {
                mul_bcast_cols_acc2(CB_OP, CB_D, p * E_HD + d0 + j, p, j);
            }
        }
        reconfig_data_format_srca(CB_Q);
        copy_init(CB_Q);
        for (uint32_t j = 0; j < 4; ++j) {
            copy_tile(CB_Q, E_HD + d0 + j, 4 + j);
        }
        fast_sigmoid_init();
        for (uint32_t j = 0; j < 4; ++j) {
            fast_sigmoid(4 + j);
        }
        mul_binary_tile_init();
        for (uint32_t j = 0; j < 4; ++j) {
            mul_binary_tile(j, 4 + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_CTXO);
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile<true>(j, CB_CTXO, d0 + j);
        }
        tile_regs_release();
    }
    cb_push_back(CB_CTXO, E_HD);
    cb_pop_front(CB_D, 2);
    cb_pop_front(CB_OP, 2 * E_HD);
    cb_pop_front(CB_M, 2);
    cb_pop_front(CB_PL, 2);
}

G05_NOINL void core_attn(uint32_t layer, uint32_t kv_base, uint32_t ss_base) {
    const bool is_cross = is_cross_layer(layer);
    if (is_cross) {
        cb_point(CB_KV, kv_base + full_idx(layer) * LAYER_KV_BYTES, LAYER_KV_TILES, T8);
    }
    cb_wait_front(CB_QN, E_HD);
    cb_wait_front(CB_KSV, 16);
    if (!is_cross) {
        attn_single(false, ss_base);
    } else if constexpr (PT <= 7) {
        attn_single(true, ss_base);
    } else {
        attn_chunk_pure(CB_KV, PT * E_HD, PT, ss_base, true);
        attn_chunk_pure(CB_KSV, E_HD, 1, ss_base, false);
        attn_merge_2();
    }
    cb_pop_front(CB_QN, E_HD);
    cb_pop_front(CB_Q, 16);
    cb_pop_front(CB_KSV, 16);
}

G05_NOINL void core_mlp() {
    // 1. GU: 2 pairs in ONE tile_regs_acquire (DST[0..1] pair 0, DST[2..3] pair 1) + fast Horner SiLU!
    cb_wait_front(CB_IN0, E_D);
    tile_regs_acquire();
    mm_k32_ct2(0);
    mm_k32_ct2(2);
    fast_silu_init();
    fast_silu(1);
    fast_silu(3);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    mul_binary_tile(2, 3, 2);
    tile_regs_commit();
    cb_pop_front(CB_IN0, E_D);
    tile_regs_wait();
    pack_reconfig_data_format(CB_H);
    cb_reserve_back(CB_H, 1);
    pack_tile<true>(0, CB_H, 0);
    cb_push_back(CB_H, 1);
    cb_reserve_back(CB_H, 1);
    pack_tile<true>(2, CB_H, 0);
    cb_push_back(CB_H, 1);
    tile_regs_release();

    // 2. DOWN: 4 cols as 2 ct=2 pairs over K_local=16 in ONE tile_regs_acquire (DST[0..3])!
    cb_wait_front(CB_HG, 16);
    tile_regs_acquire();
    mm_k16_ct2_hg(0);
    mm_k16_ct2_hg(2);
    tile_regs_commit();
    cb_pop_front(CB_HG, 16);
    cb_reserve_back(CB_DP, 4);
    tile_regs_wait();
    pack_reconfig_data_format(CB_DP);
    for (uint32_t i = 0; i < 4; ++i) {
        pack_tile<true>(i, CB_DP, i);
    }
    tile_regs_release();
    cb_push_back(CB_DP, 4);
}

// ------------------------------------------------------------------ Top-level role loops
G05_OS void run_owner_only(uint32_t num_steps) {
    const uint32_t n_ada = (num_steps * E_ADA_VECS + 31u) >> 5;
    cb_wait_front(CB_TAB, 2);
    cb_wait_front(CB_ADA_RAW, n_ada);
    for (uint32_t s = 0; s < num_steps; ++s) {
        owner_in(s);
        for (uint32_t l = 0; l < E_L; ++l) {
            const uint32_t base = s * E_ADA_VECS + 2 + 6 * l;
            owner_o(base);
            owner_down_reduce(base, l + 1 == E_L);
        }
    }
    cb_pop_front(CB_ADA_RAW, n_ada);
    cb_pop_front(CB_TAB, 2);
}

G05_OS void run_kv_only(uint32_t role, uint32_t num_steps) {
    const bool is_knorm = (role & R_KNORM) != 0;
    if (is_knorm) {
        cb_wait_front(CB_TAB, 10);
    }
    for (uint32_t s = 0; s < num_steps; ++s) {
        for (uint32_t l = 0; l < E_L; ++l) {
            core_qkv();
            if (is_knorm) {
                core_qknorm(l, CB_KSV, true);
            }
        }
    }
    if (is_knorm) {
        cb_pop_front(CB_TAB, 10);
    }
}

G05_OS void run_mlp_core(uint32_t role, uint32_t num_steps) {
    const bool is_owner = (role & R_OWNER) != 0;
    const bool is_attn = (role & R_ATTN) != 0;
    const uint32_t n_ada = (num_steps * E_ADA_VECS + 31u) >> 5;
    const uint32_t kv_base = is_attn ? cbase(CB_KVSTORE) : 0u;
    const uint32_t ss_base = is_attn ? cbase(CB_SS) : 0u;

    if (is_attn) {
        cb_wait_front(CB_TAB, 10);
        cb_wait_front(CB_MSK, PT + 1);
    }
    if (is_owner) {
        cb_wait_front(CB_TAB, 2);
        cb_wait_front(CB_ADA_RAW, n_ada);
    }

    for (uint32_t s = 0; s < num_steps; ++s) {
        if (is_owner) {
            owner_in(s);
        }
        for (uint32_t l = 0; l < E_L; ++l) {
            core_qkv();
            if (is_attn) {
                core_qknorm(l, CB_QN, false);
                core_attn(l, kv_base, ss_base);
            }
            const uint32_t base = s * E_ADA_VECS + 2 + 6 * l;
            if (is_owner) {
                owner_o(base);
            }
            core_mlp();
            if (is_owner) {
                owner_down_reduce(base, l + 1 == E_L);
            }
        }
    }

    if (is_owner) {
        cb_pop_front(CB_ADA_RAW, n_ada);
        cb_pop_front(CB_TAB, 2);
    }
    if (is_attn) {
        cb_pop_front(CB_MSK, PT + 1);
        cb_pop_front(CB_TAB, 10);
    }
}

}  // namespace

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_QKVO);

    cb_wait_front(CB_CTRL, 1);
    const uint32_t num_steps = read_tile_value(CB_CTRL, 0, 0);
    const uint32_t dt_bits = read_tile_value(CB_CTRL, 0, 1);
    cb_pop_front(CB_CTRL, 1);

    const bool computes = (role & (R_QKV_QG | R_QKV_KV | R_OWNER | R_H0)) != 0;
    if (!computes) {
        return;
    }

    cb_wait_front(CB_CONST, CST_BASIC_N);
    if (role & R_H0) {
        run_h0(num_steps, dt_bits);
    } else if (role & R_MLP) {
        run_mlp_core(role, num_steps);
    } else if (role & R_OWNER) {
        run_owner_only(num_steps);
    } else if (role & R_QKV_KV) {
        run_kv_only(role, num_steps);
    }
    cb_pop_front(CB_CONST, CST_BASIC_N);
}
