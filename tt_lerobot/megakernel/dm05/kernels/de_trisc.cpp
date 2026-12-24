// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (DM05_EXPERT) TRISC v2: zero-barrier 64-core continuous dataflow compute!
//   - ROW_MOP=true + k_steps on ALL matmuls (K_QKV, K_O, K_GU, K_DOWN, K_ATTN)
//   - Fast hoisted-LREG12-14 Horner GELU, fast rsqrt/recip, VectorMode::C + mul_bcast_cols_acc2 merge!
//   - BroadcastType::ROW unary_bcast for 1-row compact L1-resident AdaRMSNorm & QK-Norm weights!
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
#include "de_defs.hpp"

using namespace dm05;
using namespace de;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t RT = get_compile_time_arg_val(CT_RT);
constexpr uint32_t MAX_CHT = get_compile_time_arg_val(CT_MAX_CHT);
constexpr uint32_t EPS_E = get_compile_time_arg_val(CT_EPS_E);
constexpr uint32_t INV_ED = get_compile_time_arg_val(CT_INV_ED);
constexpr uint32_t INV_HD = get_compile_time_arg_val(CT_INV_HD);
constexpr uint32_t IN0_CAP = RT * E_D;
constexpr uint32_t KV_CAP = 2 * MAX_CHT * E_HD;
constexpr uint32_t RED_CAP = 8 * RT;
constexpr uint32_t RSTD_PER_STEP = 1 + 4 * E_L;

#ifdef DM05_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(DM05_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
constexpr MathFidelity EXP_FID = (MM_FID == MathFidelity::HiFi2 || MM_FID == MathFidelity::LoFi)
                                     ? MathFidelity::LoFi
                                     : MM_FID;
#ifdef DM05_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(DM05_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif

ALWI void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::dm_gelu_deg4_init)); }
ALWI void fast_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, dm_gelu_deg4, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::dm_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, dm_recip_fast, (DST_ACCUM_MODE), idst, vm));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::dm_rsqrt_fast_init)); }
template <uint32_t SCALE_BITS, uint32_t EPS_BITS>
ALWI void fast_rms_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, dm_rms_rsqrt_fast, (SCALE_BITS, EPS_BITS, DST_ACCUM_MODE), idst,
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

DM_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
DM_NOINL void load_row_bcast(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format(cb, cb);
    unary_bcast_init<BroadcastType::ROW>(cb);
    unary_bcast<BroadcastType::ROW>(cb, tile, dst);
}
DM_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
DM_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
DM_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
DM_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

// Page-by-page ct=2, rt=RT ROW_MOP block matmul over K=32 (8 pages of 8 bfp8 tiles = 4 K-steps/page)
DM_NOINL void mm_k32_ct2() {
    reconfig_data_format(CB_W8, CB_IN0);
    MATH((llk_math_matmul_init<EXP_FID, MM_THROTTLE, true>(CB_IN0, CB_W8, 0, 2, RT)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W8, 0, 2, RT, E_D)));
    for (uint32_t kb = 0; kb < 8; ++kb) {
        cb_wait_front(CB_W8, PAGE_TILES);
        UNPACK(({
            for (uint32_t kk = 0; kk < 4; ++kk) {
                llk_unpack_AB_matmul(CB_IN0, CB_W8, kb * 4 + kk, 2 * kk, 2, RT, E_D);
            }
        }));
        MATH((llk_math_matmul<EXP_FID, MM_THROTTLE, true>(0, 2, RT, 4)));
        cb_pop_front(CB_W8, PAGE_TILES);
    }
}

// Page-by-page ct=1, rt=RT ROW_MOP block matmul over K=32 (4 pages of 8 bfp8 tiles = 8 K-steps/page)
DM_NOINL void mm_k32_ct1() {
    reconfig_data_format(CB_W8, CB_IN0);
    MATH((llk_math_matmul_init<EXP_FID, MM_THROTTLE, true>(CB_IN0, CB_W8, 0, 1, RT)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W8, 0, 1, RT, E_D)));
    for (uint32_t kb = 0; kb < 4; ++kb) {
        cb_wait_front(CB_W8, PAGE_TILES);
        UNPACK(({
            for (uint32_t kk = 0; kk < 8; ++kk) {
                llk_unpack_AB_matmul(CB_IN0, CB_W8, kb * 8 + kk, kk, 1, RT, E_D);
            }
        }));
        MATH((llk_math_matmul<EXP_FID, MM_THROTTLE, true>(0, 1, RT, 8)));
        cb_pop_front(CB_W8, PAGE_TILES);
    }
}

// ------------------------------------------------------------------ Shared rstd helper (4 tiles -> rowsum -> rsqrt)
template <uint32_t INV_BITS>
DM_HOT void reduce4_rstd() {
    cb_wait_front(CB_RED, RED_CAP);
    cb_reserve_back(CB_STO, RT);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_RED);
    MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE, true>(CB_RED, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_RED, CB_CONST, 0, 1, 1, 1)));
    for (uint32_t r = 0; r < RT; ++r) {
        UNPACK(({
            for (uint32_t i = 0; i < 4; ++i) {
                llk_unpack_AB_matmul(CB_RED, CB_CONST, i * RT + r, CST_ONES, 1, 1, 1);
            }
        }));
        MATH((llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE, true>(r, 1, 1, 4)));
    }
    fast_rsqrt_init();
    for (uint32_t r = 0; r < RT; ++r) {
        fast_rms_rsqrt<INV_BITS, EPS_E>(r);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_STO);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, CB_STO, r);
    }
    tile_regs_release();
    cb_push_back(CB_STO, RT);
    cb_pop_front(CB_RED, RED_CAP);
}

// Sum N fp32 CB_RED tiles per row into DST[0..RT-1] via HiFi2 CST_IDENT matmul (safe for FPU Float32 CB_RED!)
DM_NOINL void sum_red_ident(uint32_t n) {
    reconfig_data_format(CB_CONST, CB_RED);
    MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE, true>(CB_RED, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_RED, CB_CONST, 0, 1, 1, 1)));
    for (uint32_t r = 0; r < RT; ++r) {
        UNPACK(({
            for (uint32_t i = 0; i < n; ++i) {
                llk_unpack_AB_matmul(CB_RED, CB_CONST, i * RT + r, CST_IDENT, 1, 1, 1);
            }
        }));
        MATH((llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE, true>(r, 1, 1, n)));
    }
}

// ------------------------------------------------------------------ Partial RMS Hub (sum 8 fp32 tiles -> CB_STO)
DM_OS void run_phub(uint32_t num_steps) {
    const uint32_t total = num_steps * RSTD_PER_STEP;
    for (uint32_t t = 0; t < total; ++t) {
        cb_wait_front(CB_RED, RED_CAP);
        cb_reserve_back(CB_STO, RT);
        tile_regs_acquire();
        sum_red_ident(8);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_STO);
        for (uint32_t r = 0; r < RT; ++r) {
            pack_tile<true>(r, CB_STO, r);
        }
        tile_regs_release();
        cb_push_back(CB_STO, RT);
        cb_pop_front(CB_RED, RED_CAP);
    }
}

// ------------------------------------------------------------------ Hub H0 (noise boot + 137 rstd/step + K_OUT Euler)
DM_OS void run_h0(uint32_t num_steps, uint32_t dt_bits) {
    // Load initial fp32 noise from UnpackToDestFp32 CB_RSTD -> CB_XRES (fp32) & CB_QKVO (bf16)
    cb_wait_front(CB_RSTD, RT);
    tile_regs_acquire();
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_RSTD, r, r);
    }
    tile_regs_commit();
    cb_reserve_back(CB_XRES, RT);
    cb_reserve_back(CB_QKVO, 2 * RT);
    tile_regs_wait();
    pack_reconfig_data_format(CB_XRES);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, CB_XRES, r);
    }
    pack_reconfig_data_format(CB_QKVO);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, CB_QKVO, r);
    }
    tile_regs_release();
    cb_push_back(CB_XRES, RT);
    cb_push_back(CB_QKVO, 2 * RT);
    cb_pop_front(CB_RSTD, RT);

    for (uint32_t s = 0; s < num_steps; ++s) {
        for (uint32_t t = 0; t < RSTD_PER_STEP; ++t) {
            reduce4_rstd<INV_ED>();
        }
        // K_OUT: v_t = H_fin @ W_out + b_out; x_t += dt * v_t
        cb_wait_front(CB_IN0, IN0_CAP);
        cb_wait_front(CB_XRES, RT);
        tile_regs_acquire();
        reconfig_data_format(CB_BIAS, CB_IN0);
        MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE, true>(CB_IN0, CB_BIAS, 0, 1, RT)));
        UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_BIAS, 0, 1, RT, E_D)));
        UNPACK(({
            for (uint32_t k = 0; k < E_D; ++k) {
                llk_unpack_AB_matmul(CB_IN0, CB_BIAS, k, k, 1, RT, E_D);
            }
        }));
        MATH((llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE, true>(0, 1, RT, E_D)));
        load(CB_BIAS, E_D, 7);  // b_out
        for (uint32_t r = 0; r < RT; ++r) {
            fadd(r, 7, r);
            fscale(r, dt_bits);
            load(CB_XRES, r, RT + r);
            fadd(r, RT + r, r);
        }
        tile_regs_commit();
        cb_pop_front(CB_XRES, RT);
        cb_pop_front(CB_IN0, IN0_CAP);

        cb_reserve_back(CB_XRES, RT);
        const bool last = (s + 1 == num_steps);
        const uint32_t out_cb = last ? CB_STO : CB_QKVO;
        const uint32_t out_n = last ? RT : (2 * RT);
        cb_reserve_back(out_cb, out_n);
        tile_regs_wait();
        pack_reconfig_data_format(CB_XRES);
        for (uint32_t r = 0; r < RT; ++r) {
            pack_tile<true>(r, CB_XRES, r);
        }
        pack_reconfig_data_format(out_cb);
        for (uint32_t r = 0; r < RT; ++r) {
            pack_tile<true>(r, out_cb, r);
        }
        tile_regs_release();
        cb_push_back(CB_XRES, RT);
        cb_push_back(out_cb, out_n);
    }
    cb_wait_front(CB_XRES, RT);
    cb_pop_front(CB_XRES, RT);
}

// ------------------------------------------------------------------ Owner helpers (K_IN, AdaRMSNorm, ResAdd)
DM_NOINL void owner_in(bool pop_old) {
    cb_wait_front(CB_MOD, 4);
    if (pop_old) {
        cb_wait_front(CB_XRES, RT);
    }
    tile_regs_acquire();
    reconfig_data_format_srca(CB_BIAS);
    copy_init(CB_BIAS);
    for (uint32_t r = 0; r < RT; ++r) {
        copy_tile(CB_BIAS, 1, r);  // b_in
    }
    reconfig_data_format(CB_BIAS, CB_MOD);
    MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE, true>(CB_MOD, CB_BIAS, 0, 1, RT)));
    UNPACK((llk_unpack_AB_matmul_init(CB_MOD, CB_BIAS, 0, 1, RT, 1)));
    UNPACK((llk_unpack_AB_matmul(CB_MOD, CB_BIAS, 0, 0, 1, RT, 1)));
    MATH((llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE, true>(0, 1, RT, 1)));
    mul_binary_tile_init();
    for (uint32_t r = 0; r < RT; ++r) {
        mul_binary_tile(r, r, RT + r);  // x0^2
    }
    tile_regs_commit();
    if (pop_old) {
        cb_pop_front(CB_XRES, RT);
    }
    cb_pop_front(CB_MOD, 4);
    cb_reserve_back(CB_XRES, RT);
    cb_reserve_back(CB_STO, RT);
    tile_regs_wait();
    pack_reconfig_data_format(CB_XRES);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, CB_XRES, r);
    }
    pack_reconfig_data_format(CB_STO);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(RT + r, CB_STO, r);
    }
    tile_regs_release();
    cb_push_back(CB_XRES, RT);
    cb_push_back(CB_STO, RT);
}

DM_NOINL void owner_emit_xn() {
    cb_wait_front(CB_XRES, RT);
    cb_wait_front(CB_RSTD, RT);
    cb_wait_front(CB_MOD, 4);
    tile_regs_acquire();
    reconfig_data_format(CB_MOD, CB_MOD);
    unary_bcast_init<BroadcastType::ROW>(CB_MOD);
    unary_bcast<BroadcastType::ROW>(CB_MOD, 0, 5);  // s1 = 1 + scale
    unary_bcast<BroadcastType::ROW>(CB_MOD, 1, 6);  // sh = shift
    reconfig_data_format_srca(CB_XRES);
    copy_init(CB_XRES);
    for (uint32_t r = 0; r < RT; ++r) {
        copy_tile(CB_XRES, r, r);
    }
    reconfig_data_format_srca(CB_RSTD);
    copy_init(CB_RSTD);
    for (uint32_t r = 0; r < RT; ++r) {
        copy_tile(CB_RSTD, r, 2 + r);
    }
    mul_binary_tile_init();
    for (uint32_t r = 0; r < RT; ++r) {
        mul_binary_tile(r, 2 + r, r);
        mul_binary_tile(r, 5, r);
    }
    add_binary_tile_init();
    for (uint32_t r = 0; r < RT; ++r) {
        add_binary_tile(r, 6, r);
    }
    tile_regs_commit();
    cb_reserve_back(CB_XS, RT);
    tile_regs_wait();
    pack_reconfig_data_format(CB_XS);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, CB_XS, r);
    }
    tile_regs_release();
    cb_push_back(CB_XS, RT);
    cb_pop_front(CB_RSTD, RT);
    cb_pop_front(CB_MOD, 4);
}

DM_NOINL void owner_res_add() {
    cb_wait_front(CB_XRES, RT);
    cb_wait_front(CB_TMP, RT);
    cb_wait_front(CB_RSTD, RT);
    cb_wait_front(CB_MOD, 4);
    tile_regs_acquire();
    reconfig_data_format(CB_MOD, CB_MOD);
    unary_bcast_init<BroadcastType::ROW>(CB_MOD);
    unary_bcast<BroadcastType::ROW>(CB_MOD, 0, 6);  // gw = (1 + post_ln_w) * gate
    reconfig_data_format_srca(CB_XRES);
    copy_init(CB_XRES);
    for (uint32_t r = 0; r < RT; ++r) {
        copy_tile(CB_XRES, r, r);
    }
    for (uint32_t r = 0; r < RT; ++r) {
        reconfig_data_format_srca(CB_TMP);
        copy_init(CB_TMP);
        copy_tile(CB_TMP, r, 4);
        reconfig_data_format_srca(CB_RSTD);
        copy_init(CB_RSTD);
        copy_tile(CB_RSTD, r, 5);
        mul_binary_tile_init();
        mul_binary_tile(4, 5, 4);
        mul_binary_tile(4, 6, 4);
        add_binary_tile_init();
        add_binary_tile(r, 4, r);
        mul_binary_tile_init();
        mul_binary_tile(r, r, RT + r);  // x_new^2
    }
    tile_regs_commit();
    cb_pop_front(CB_XRES, RT);
    cb_pop_front(CB_TMP, RT);
    cb_pop_front(CB_RSTD, RT);
    cb_pop_front(CB_MOD, 4);
    cb_reserve_back(CB_XRES, RT);
    cb_reserve_back(CB_STO, RT);
    tile_regs_wait();
    pack_reconfig_data_format(CB_XRES);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, CB_XRES, r);
    }
    pack_reconfig_data_format(CB_STO);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(RT + r, CB_STO, r);
    }
    tile_regs_release();
    cb_push_back(CB_XRES, RT);
    cb_push_back(CB_STO, RT);
}

// ------------------------------------------------------------------ 64-Core Compute Op Helpers
DM_NOINL void core_qkv(uint32_t role, uint32_t layer) {
    cb_wait_front(CB_IN0, IN0_CAP);
    const bool is_qk = (role & (R_Q | R_K)) != 0;
    tile_regs_acquire();
    mm_k32_ct2();
    if (is_qk) {
        // Compute x_d^2 + x_{d+4}^2 in DST[4..4+RT-1] right in the same acquire!
        mul_binary_tile_init();
        for (uint32_t r = 0; r < RT; ++r) {
            mul_binary_tile(2 * r, 2 * r, 4 + r);
            mul_binary_tile(2 * r + 1, 2 * r + 1, 6);
            add_binary_tile_init();
            add_binary_tile(4 + r, 6, 4 + r);
            if (r + 1 < RT) {
                mul_binary_tile_init();
            }
        }
        tile_regs_commit();
        cb_reserve_back(CB_HEAD, 2 * RT);
        cb_reserve_back(CB_STO, RT);
        tile_regs_wait();
        pack_reconfig_data_format(CB_HEAD);
        for (uint32_t i = 0; i < 2 * RT; ++i) {
            pack_tile<true>(i, CB_HEAD, i);
        }
        pack_reconfig_data_format(CB_STO);
        for (uint32_t r = 0; r < RT; ++r) {
            pack_tile<true>(4 + r, CB_STO, r);
        }
        tile_regs_release();
        cb_push_back(CB_HEAD, 2 * RT);
        cb_push_back(CB_STO, RT);
        cb_pop_front(CB_IN0, IN0_CAP);

        if (role & (R_QLEAD | R_KLEAD)) {
            reduce4_rstd<INV_HD>();
        }

        // Apply QK-Norm (rstd * w) + split-half RoPE!
        cb_wait_front(CB_HEAD, 2 * RT);
        cb_wait_front(CB_RSTD, RT);
        cb_wait_front(CB_MOD, 4);
        cb_reserve_back(CB_QKVO, 2 * RT);
        const uint32_t tab0 = layer_is_full(layer) ? (4 * RT) : 0u;
        for (uint32_t r = 0; r < RT; ++r) {
            tile_regs_acquire();
            reconfig_data_format_srca(CB_HEAD);
            copy_init(CB_HEAD);
            copy_tile(CB_HEAD, 2 * r, 0);
            copy_tile(CB_HEAD, 2 * r + 1, 1);
            reconfig_data_format_srca(CB_RSTD);
            copy_init(CB_RSTD);
            copy_tile(CB_RSTD, r, 2);
            reconfig_data_format(CB_MOD, CB_MOD);
            unary_bcast_init<BroadcastType::ROW>(CB_MOD);
            unary_bcast<BroadcastType::ROW>(CB_MOD, 0, 3);  // w_d
            unary_bcast<BroadcastType::ROW>(CB_MOD, 1, 4);  // w_{d+4}
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            mul_binary_tile(1, 2, 1);
            mul_binary_tile(0, 3, 0);
            mul_binary_tile(1, 4, 1);

            reconfig_data_format_srca(CB_TAB);
            copy_init(CB_TAB);
            copy_tile(CB_TAB, tab0 + 4 * r + 0, 4);  // cos0
            copy_tile(CB_TAB, tab0 + 4 * r + 1, 5);  // cos1
            copy_tile(CB_TAB, tab0 + 4 * r + 2, 6);  // sin0 (-sin)
            copy_tile(CB_TAB, tab0 + 4 * r + 3, 7);  // sin1 (+sin)
            mul_binary_tile_init();
            mul_binary_tile(1, 6, 6);  // xb * sin0
            mul_binary_tile(1, 5, 1);  // xb * cos1
            mul_binary_tile(0, 7, 7);  // xa * sin1
            mul_binary_tile(0, 4, 0);  // xa * cos0
            add_binary_tile_init();
            add_binary_tile(0, 6, 0);  // out0
            add_binary_tile(1, 7, 1);  // out1
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_QKVO);
            pack_tile<true>(0, CB_QKVO, 2 * r);
            pack_tile<true>(1, CB_QKVO, 2 * r + 1);
            tile_regs_release();
        }
        cb_push_back(CB_QKVO, 2 * RT);
        cb_pop_front(CB_HEAD, 2 * RT);
        cb_pop_front(CB_RSTD, RT);
        cb_pop_front(CB_MOD, 4);
    } else {
        // V pair: pack directly to CB_QKVO (no QK-Norm, no RoPE!)
        tile_regs_commit();
        cb_reserve_back(CB_QKVO, 2 * RT);
        tile_regs_wait();
        pack_reconfig_data_format(CB_QKVO);
        for (uint32_t i = 0; i < 2 * RT; ++i) {
            pack_tile<true>(i, CB_QKVO, i);
        }
        tile_regs_release();
        cb_push_back(CB_QKVO, 2 * RT);
        cb_pop_front(CB_IN0, IN0_CAP);
    }
}

DM_HOT void attn_unit_row(uint32_t r, uint32_t chn, uint32_t npre, bool has_suf, bool is_merger, uint32_t ss_base) {
    cb_point(CB_SS, ss_base, chn, T16);
    cb_reserve_back(CB_SS, chn);
    tile_regs_acquire();
    // 1. Q @ K^T (prefix K in [d, i] layout -> ONE ct=npre, rt=1, k_steps=8 ROW_MOP!)
    if (npre > 0) {
        reconfig_data_format(CB_KV, CB_Q);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, CB_KV, 1, npre, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV, 1, npre, 1, E_HD)));
        UNPACK(({
            for (uint32_t d = 0; d < E_HD; ++d) {
                llk_unpack_AB_matmul(CB_Q, CB_KV, r * E_HD + d, d * npre, npre, 1, E_HD);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, npre, 1, E_HD)));
    }
    if (has_suf) {
        reconfig_data_format(CB_KSV, CB_Q);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, CB_KSV, 1, 1, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KSV, 1, 1, 1, E_HD)));
        for (uint32_t s = 0; s < RT; ++s) {
            UNPACK(({
                for (uint32_t d = 0; d < E_HD; ++d) {
                    llk_unpack_AB_matmul(CB_Q, CB_KSV, r * E_HD + d, s * E_HD + d, 1, 1, E_HD);
                }
            }));
            MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(npre + s, 1, 1, E_HD)));
        }
    }
    add_acc_init(CB_MSK, CB_CONST);
    for (uint32_t i = 0; i < chn; ++i) {
        add_acc(CB_MSK, CB_CONST, r * MAX_CHT + i, CST_ZERO, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < chn; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, chn);
    cb_wait_front(CB_SS, chn);

    // 2. Rowmax -> CB_M (and CB_QKVO for non-merger BRISC!)
    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 1);
    if (!is_merger) {
        cb_reserve_back(CB_QKVO, 2 * RT);
    }
    tile_regs_acquire();
    for (uint32_t i = 0; i < chn; ++i) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, i, CST_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    if (!is_merger) {
        pack_to(0, CB_QKVO, 0);
    }
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, 1);
    if (!is_merger) {
        cb_push_back(CB_QKVO, 2 * RT);
    }
    cb_wait_front(CB_M, 1);

    // 3. P = exp(S - m) software-pipelined with Blackhole hardware exp_tile<true>!
    reconfig_data_format(CB_SS, CB_M);
    sub_bcast_cols_init(CB_SS, CB_M);
    exp_tile_init<true>();
    tile_regs_acquire();
    sub_tiles_bcast_cols(CB_SS, CB_M, 0, 0, 0);
    for (uint32_t i = 0; i < chn - 1; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i + 1, 0, i + 1);
        exp_tile<true>(i);
    }
    exp_tile<true>(chn - 1);
    tile_regs_commit();
    cb_pop_front(CB_SS, chn);
    cb_reserve_back(CB_SS, chn);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < chn; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, chn);
    cb_wait_front(CB_SS, chn);
    if (!is_merger) {
        cb_pop_front(CB_M, 1);
    }

    // 4. l = P @ ONES (LoFi ROW_MOP) -> CB_PL
    cb_reserve_back(CB_PL, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_SS);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_SS, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_CONST, 0, 1, 1, chn)));
    UNPACK(({
        for (uint32_t i = 0; i < chn; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_CONST, i, CST_ONES, 1, 1, chn);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, 1, 1, chn)));
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_PL, 0);
    tile_regs_release();
    cb_push_back(CB_PL, 1);

    // 5. O = P @ V (ONE ct=8, rt=1 ROW_MOP!) -> CB_OP
    cb_reserve_back(CB_OP, E_HD);
    tile_regs_acquire();
    if (npre > 0) {
        const uint32_t v_base = npre * E_HD;
        reconfig_data_format(CB_KV, CB_SS);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_KV, 0, E_HD, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV, 0, E_HD, 1, chn)));
        UNPACK(({
            for (uint32_t i = 0; i < npre; ++i) {
                llk_unpack_AB_matmul(CB_SS, CB_KV, i, v_base + i * E_HD, E_HD, 1, chn);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, E_HD, 1, npre)));
    }
    if (has_suf) {
        reconfig_data_format(CB_KSV, CB_SS);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_KSV, 0, E_HD, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KSV, 0, E_HD, 1, chn)));
        UNPACK(({
            for (uint32_t s = 0; s < RT; ++s) {
                llk_unpack_AB_matmul(CB_SS, CB_KSV, npre + s, (RT + s) * E_HD, E_HD, 1, chn);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, E_HD, 1, RT)));
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OP);
    for (uint32_t d = 0; d < E_HD; ++d) {
        pack_tile<true>(d, CB_OP, d);
    }
    tile_regs_release();
    cb_push_back(CB_OP, E_HD);
    cb_pop_front(CB_SS, chn);
}

DM_HOT void attn_merge_4() {
    cb_wait_front(CB_OP, E_HD);
    cb_wait_front(CB_PL, 1);
    cb_wait_front(CB_PART, 3 * E_HD);
    cb_wait_front(CB_PM, 3);
    cb_wait_front(CB_PL_IN, 3);

    // 1. Col-0 normalized merge weights D[0..3] via VectorMode::C (2x faster, zero CB_MF/CST_IDENT!)
    cb_reserve_back(CB_D, 4);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_M);
    copy_init(CB_M);
    copy_tile(CB_M, 0, 0);
    copy_tile(CB_M, 0, 1);
    reconfig_data_format_srca(CB_PM);
    copy_init(CB_PM);
    copy_tile(CB_PM, 0, 2);
    copy_tile(CB_PM, 1, 3);
    copy_tile(CB_PM, 2, 4);
    binary_max_tile_init();
    binary_max_tile(0, 2, 0, VectorMode::C);
    binary_max_tile(0, 3, 0, VectorMode::C);
    binary_max_tile(0, 4, 0, VectorMode::C);
    sub_binary_tile_init();
    for (uint32_t c = 0; c < 4; ++c) {
        sub_binary_tile(1 + c, 0, 1 + c, VectorMode::C);
    }
    exp_tile_init<true>();
    for (uint32_t c = 0; c < 4; ++c) {
        exp_tile<true>(1 + c, VectorMode::C);
    }
    load(CB_PL, 0, 0);
    reconfig_data_format_srca(CB_PL_IN);
    copy_init(CB_PL_IN);
    copy_tile(CB_PL_IN, 0, 5);
    copy_tile(CB_PL_IN, 1, 6);
    copy_tile(CB_PL_IN, 2, 7);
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
    for (uint32_t c = 0; c < 4; ++c) {
        mul_binary_tile(1 + c, 0, 1 + c, VectorMode::C);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_D);
    for (uint32_t c = 0; c < 4; ++c) {
        pack_tile<true>(1 + c, CB_D, c);
    }
    tile_regs_release();
    cb_push_back(CB_D, 4);
    cb_wait_front(CB_D, 4);

    // 2. O[d] = sum_c OP[c, d] * col0(D[c]) -> bfp8 CB_CTXO!
    cb_reserve_back(CB_CTXO, E_HD);
    tile_regs_acquire();
    mul_bcast_cols_acc2_init(CB_OP, CB_D);
    for (uint32_t d = 0; d < E_HD; ++d) {
        mul_bcast_cols_acc2(CB_OP, CB_D, d, 0, d);
    }
    mul_bcast_cols_acc2_init(CB_PART, CB_D);
    for (uint32_t i = 0; i < 3; ++i) {
        for (uint32_t d = 0; d < E_HD; ++d) {
            mul_bcast_cols_acc2(CB_PART, CB_D, i * E_HD + d, 1 + i, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_CTXO);
    for (uint32_t d = 0; d < E_HD; ++d) {
        pack_tile<true>(d, CB_CTXO, d);
    }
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

DM_NOINL void core_attn(uint32_t role, uint32_t chn, uint32_t npre, uint32_t ss_base) {
    const bool has_suf = (role & R_LASTCH) != 0;
    const bool is_merger = (role & R_QLEAD) != 0;
    cb_wait_front(CB_Q, E_HD * RT);
    if (npre > 0) {
        cb_wait_front(CB_KV, KV_CAP);
    }
    if (has_suf) {
        cb_wait_front(CB_KSV, 2 * E_HD * RT);
    }
    for (uint32_t r = 0; r < RT; ++r) {
        attn_unit_row(r, chn, npre, has_suf, is_merger, ss_base);
        if (is_merger) {
            attn_merge_4();
        }
    }
    cb_pop_front(CB_Q, E_HD * RT);
    if (npre > 0) {
        cb_pop_front(CB_KV, KV_CAP);
    }
    if (has_suf) {
        cb_pop_front(CB_KSV, 2 * E_HD * RT);
    }
}

DM_NOINL void core_o(bool is_owner) {
    cb_wait_front(CB_IN0, IN0_CAP);
    tile_regs_acquire();
    mm_k32_ct1();
    if (is_owner) {
        cb_wait_front(CB_RED, RED_CAP);
        sum_red_ident(1);
        mul_binary_tile_init();
        for (uint32_t r = 0; r < RT; ++r) {
            mul_binary_tile(r, r, RT + r);  // o_out^2
        }
        tile_regs_commit();
        cb_pop_front(CB_RED, RED_CAP);
        cb_reserve_back(CB_TMP, RT);
        cb_reserve_back(CB_STO, RT);
        tile_regs_wait();
        pack_reconfig_data_format(CB_TMP);
        for (uint32_t r = 0; r < RT; ++r) {
            pack_tile<true>(r, CB_TMP, r);
        }
        pack_reconfig_data_format(CB_STO);
        for (uint32_t r = 0; r < RT; ++r) {
            pack_tile<true>(RT + r, CB_STO, r);
        }
        tile_regs_release();
        cb_push_back(CB_TMP, RT);
        cb_push_back(CB_STO, RT);
    } else {
        tile_regs_commit();
        cb_reserve_back(CB_STO, RT);
        tile_regs_wait();
        pack_reconfig_data_format(CB_STO);
        for (uint32_t r = 0; r < RT; ++r) {
            pack_tile<true>(r, CB_STO, r);
        }
        tile_regs_release();
        cb_push_back(CB_STO, RT);
    }
    cb_pop_front(CB_IN0, IN0_CAP);
}

DM_NOINL void core_mlp() {
    // 1. K_GU: 2 output pairs (up, gate) -> GeGLU -> bfp8 CB_H[2*RT]
    cb_wait_front(CB_IN0, IN0_CAP);
    cb_reserve_back(CB_H, 2 * RT);
    for (uint32_t j = 0; j < 2; ++j) {
        tile_regs_acquire();
        mm_k32_ct2();
        fast_gelu_init();
        for (uint32_t r = 0; r < RT; ++r) {
            fast_gelu(2 * r + 1);
        }
        mul_binary_tile_init();
        for (uint32_t r = 0; r < RT; ++r) {
            mul_binary_tile(2 * r, 2 * r + 1, 2 * r);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_H);
        for (uint32_t r = 0; r < RT; ++r) {
            pack_tile<true>(2 * r, CB_H, 2 * r + j);
        }
        tile_regs_release();
    }
    cb_push_back(CB_H, 2 * RT);
    cb_pop_front(CB_IN0, IN0_CAP);

    // 2. K_DOWN: 2 pairs of ct=2, K=16 (4 output cols x RT rows in ONE DST acquire!) -> fp32 CB_DP[4*RT]
    cb_wait_front(CB_HG, 16 * RT);
    tile_regs_acquire();
    reconfig_data_format(CB_W8, CB_HG);
    MATH((llk_math_matmul_init<EXP_FID, MM_THROTTLE, true>(CB_HG, CB_W8, 0, 2, RT)));
    UNPACK((llk_unpack_AB_matmul_init(CB_HG, CB_W8, 0, 2, RT, 16)));
    for (uint32_t j = 0; j < 2; ++j) {
        for (uint32_t kb = 0; kb < 4; ++kb) {
            cb_wait_front(CB_W8, PAGE_TILES);
            UNPACK(({
                for (uint32_t kk = 0; kk < 4; ++kk) {
                    llk_unpack_AB_matmul(CB_HG, CB_W8, kb * 4 + kk, 2 * kk, 2, RT, 16);
                }
            }));
            MATH((llk_math_matmul<EXP_FID, MM_THROTTLE, true>(j * 2 * RT, 2, RT, 4)));
            cb_pop_front(CB_W8, PAGE_TILES);
        }
    }
    tile_regs_commit();
    cb_reserve_back(CB_DP, 4 * RT);
    tile_regs_wait();
    pack_reconfig_data_format(CB_DP);
    // Pack in [owner i = 0..3][row r = 0..RT-1] order for contiguous RT*T32 writes!
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(2 * r + 0, CB_DP, 0 * RT + r);
        pack_tile<true>(2 * r + 1, CB_DP, 1 * RT + r);
        pack_tile<true>(2 * RT + 2 * r + 0, CB_DP, 2 * RT + r);
        pack_tile<true>(2 * RT + 2 * r + 1, CB_DP, 3 * RT + r);
    }
    tile_regs_release();
    cb_push_back(CB_DP, 4 * RT);
    cb_pop_front(CB_HG, 16 * RT);
}

DM_NOINL void owner_down_reduce() {
    cb_wait_front(CB_RED, RED_CAP);
    tile_regs_acquire();
    sum_red_ident(8);
    mul_binary_tile_init();
    for (uint32_t r = 0; r < RT; ++r) {
        mul_binary_tile(r, r, RT + r);  // mlp_out^2
    }
    tile_regs_commit();
    cb_pop_front(CB_RED, RED_CAP);
    cb_reserve_back(CB_TMP, RT);
    cb_reserve_back(CB_STO, RT);
    tile_regs_wait();
    pack_reconfig_data_format(CB_TMP);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, CB_TMP, r);
    }
    pack_reconfig_data_format(CB_STO);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(RT + r, CB_STO, r);
    }
    tile_regs_release();
    cb_push_back(CB_TMP, RT);
    cb_push_back(CB_STO, RT);
}

DM_OS void run_compute(uint32_t role, uint32_t chn, uint32_t npre, uint32_t num_steps) {
    const uint32_t ss_base = cbase(CB_SS);
    const bool is_q = (role & R_Q) != 0;
    const bool is_owner = (role & R_OWNER) != 0;
    for (uint32_t s = 0; s < num_steps; ++s) {
        if (is_owner) {
            owner_in(s > 0);
            owner_emit_xn();
        }
        for (uint32_t l = 0; l < E_L; ++l) {
            core_qkv(role, l);
            if (is_q) {
                core_attn(role, chn, npre, ss_base);
            }
            core_o(is_owner);
            if (is_owner) {
                owner_res_add();
                owner_emit_xn();
            }
            core_mlp();
            if (is_owner) {
                owner_down_reduce();
                owner_res_add();
                owner_emit_xn();
            }
        }
    }
    if (is_owner) {
        cb_wait_front(CB_XRES, RT);
        cb_pop_front(CB_XRES, RT);
    }
}

}  // namespace

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t chn = get_arg_val<uint32_t>(1);
    const uint32_t npre = get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_QKVO);

    cb_wait_front(CB_CTRL, 1);
    const uint32_t num_steps = read_tile_value(CB_CTRL, 0, 0);
    const uint32_t dt_bits = read_tile_value(CB_CTRL, 0, 1);
    cb_pop_front(CB_CTRL, 1);

    const bool computes = (role & (R_COMPUTE | R_PHUB | R_H0)) != 0;
    if (!computes) {
        return;
    }

    cb_wait_front(CB_CONST, CST_N_BASE);
    if (role & (R_Q | R_K)) {
        cb_wait_front(CB_TAB, 8 * RT);
    }
    if (role & R_Q) {
        cb_wait_front(CB_MSK, MAX_CHT * RT);
    }
    if (role & R_OWNER) {
        cb_wait_front(CB_BIAS, 2);
    } else if (role & R_H0) {
        cb_wait_front(CB_BIAS, 33);
    }

    if (role & R_H0) {
        run_h0(num_steps, dt_bits);
    } else if (role & R_PHUB) {
        run_phub(num_steps);
    } else if (role & R_COMPUTE) {
        run_compute(role, chn, npre, num_steps);
    }

    if (role & R_OWNER) {
        cb_pop_front(CB_BIAS, 2);
    } else if (role & R_H0) {
        cb_pop_front(CB_BIAS, 33);
    }
    if (role & R_Q) {
        cb_pop_front(CB_MSK, MAX_CHT * RT);
    }
    if (role & (R_Q | R_K)) {
        cb_pop_front(CB_TAB, 8 * RT);
    }
    cb_pop_front(CB_CONST, CST_N_BASE);
}
