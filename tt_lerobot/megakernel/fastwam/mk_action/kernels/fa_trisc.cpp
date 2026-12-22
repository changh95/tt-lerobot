// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (FASTWAM_ACTION_LOOP) TRISC:
//   30-layer ActionDiT x runtime num_steps (1..16) Euler Flow-Matching loop (M = 1 tile, L1-resident residual!)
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
#include "fa_defs.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void fa_gelu_fast() {
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat t0 = sfpi::dst_reg[0];
        sfpi::vFloat t1 = sfpi::dst_reg[1];
        t0 = sfpi::setsgn(t0, 0);
        t1 = sfpi::setsgn(t1, 0);
        v_if(t0 > 4.25f) { t0 = 4.25f; }
        v_endif;
        v_if(t1 > 4.25f) { t1 = 4.25f; }
        v_endif;
        sfpi::vFloat q0 = t0 * -1.432145018e-05f + 3.306026920e-04f;
        sfpi::vFloat q1 = t1 * -1.432145018e-05f + 3.306026920e-04f;
        q0 = q0 * t0 + -3.156597493e-03f;
        q1 = q1 * t1 + -3.156597493e-03f;
        q0 = q0 * t0 + 1.561119035e-02f;
        q1 = q1 * t1 + 1.561119035e-02f;
        q0 = q0 * t0 + -3.921917826e-02f;
        q1 = q1 * t1 + -3.921917826e-02f;
        q0 = q0 * t0 + 3.103299625e-02f;
        q1 = q1 * t1 + 3.103299625e-02f;
        q0 = q0 * t0 + 4.830191657e-02f;
        q1 = q1 * t1 + 4.830191657e-02f;
        q0 = q0 * t0 + 5.249063484e-03f;
        q1 = q1 * t1 + 5.249063484e-03f;
        q0 = q0 * t0 + -3.992681503e-01f;
        q1 = q1 * t1 + -3.992681503e-01f;
        q0 = q0 * t0 + 4.999349117e-01f;
        q1 = q1 * t1 + 4.999349117e-01f;
        q0 = t0 * q0;
        q1 = t1 * q1;
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = (x0 + sfpi::setsgn(x0, 0)) * 0.5f - q0;
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        sfpi::dst_reg[1] = (x1 + sfpi::setsgn(x1, 0)) * 0.5f - q1;
        sfpi::dst_reg += 2;
    }
}
inline void fa_gelu_fast_init() {}
}  // namespace ckernel::sfpu
#endif

using namespace fw;
using namespace fa;

namespace {

constexpr uint32_t NORM_EPS = get_compile_time_arg_val(CT_EPS);
constexpr uint32_t INV_D = get_compile_time_arg_val(CT_INV_D);
constexpr uint32_t INV_A = get_compile_time_arg_val(CT_INV_A);

#ifdef FW_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(FW_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi3;
#endif
#ifdef FW_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(FW_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi3;
#endif

ALWI void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::fa_gelu_fast_init)); }
ALWI void fast_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, fa_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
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

// Block matmul for M = 1 row tile, ct_dim output columns, kt K-tiles (weights packed K-major [k*ct + j]!)
template <uint32_t CT_DIM>
FW_HOT void mm_block(uint32_t in0, uint32_t wcb, uint32_t kt) {
    reconfig_data_format(wcb, in0);
    MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(in0, wcb, 0, CT_DIM, 1)));
    UNPACK((llk_unpack_AB_matmul_init(in0, wcb, 0, CT_DIM, 1, kt)));
    for (uint32_t k = 0; k < kt; ++k) {
        UNPACK((llk_unpack_AB_matmul(in0, wcb, k, CT_DIM * k, CT_DIM, 1, kt)));
        MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(0, CT_DIM, 1)));
    }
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
FW_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

struct TOp {
    uint32_t kind, a0, a1, a2, A;
};

uint32_t g_xn_base = 0;
uint32_t g_ctx_base = 0;
uint32_t g_h_base = 0;

FW_OS void read_opd(TOp& o) {
    cb_wait_front(CB_OPD, 1);
    uint32_t* f = &o.kind;
    for (uint32_t i = 0; i < OD_N; ++i) f[i] = read_tile_value(CB_OPD, 0, i);
    cb_pop_front(CB_OPD, 1);
}

// Shared 5-tile SDPA on Q[0..3] (in CB_Q) against K[0..19] (CB_K), V[0..19] (CB_V) -> CB_O16[0..3]
// mask_idx: 0 for mixed self-attn (mask tile kt == 3!), 1 for cross-attn (mask tile kt == 4!)
FW_OS void run_sdpa_5t(uint32_t A, uint32_t mask_idx, uint32_t mask_kt) {
    cb_point(CB_SC, A + AA_SC, 5, T16);
    cb_point(CB_M, A + AA_M, 1, T16);
    cb_point(CB_MF, A + AA_MF, 1, T32);
    cb_point(CB_PF, A + AA_PF, 5, T32);
    cb_point(CB_O16, A + AA_O16, 4, T16);

    cb_wait_front(CB_Q, 4);
    cb_wait_front(CB_K, 20);

    // 1) Scores: S[kt] = Q @ K[kt]^T (+ mask on mask_kt)
    cb_reserve_back(CB_SC, 5);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_Q, CB_K, 1);
    for (uint32_t kt = 0; kt < 5; ++kt) {
        for (uint32_t d = 0; d < 4; ++d) {
            mm_f<ATT_FID>(CB_Q, CB_K, d, kt * 4 + d, kt);
        }
    }
    load(CB_MSK, mask_idx, 7);
    fadd(mask_kt, 7, mask_kt);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t kt = 0; kt < 5; ++kt) pack_to(kt, CB_SC, kt);
    tile_regs_release();
    cb_push_back(CB_SC, 5);
    cb_pop_front(CB_Q, 4);
    cb_pop_front(CB_K, 20);

    // 2) Exact row max -> CB_M -> broadcast col 0 -> CB_MF
    cb_wait_front(CB_SC, 5);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_SC, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(CB_SC, CB_CONST, CB_M);
    for (uint32_t kt = 0; kt < 5; ++kt) {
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
    mm_init_f<MathFidelity::HiFi4>(CB_M, CB_CONST, 1);
    mm_f<MathFidelity::HiFi4>(CB_M, CB_CONST, 0, CST_E0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_MF, 0);
    tile_regs_release();
    cb_push_back(CB_MF, 1);
    cb_pop_front(CB_M, 1);

    // 3) P_u[kt] = exp(S[kt] - m) -> CB_PF[0..4]
    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_PF, 5);
    tile_regs_acquire();
    load(CB_MF, 0, 7);
    for (uint32_t kt = 0; kt < 5; ++kt) {
        load(CB_SC, kt, kt);
        fsub(kt, 7, kt);
        fexp(kt);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t kt = 0; kt < 5; ++kt) pack_to(kt, CB_PF, kt);
    tile_regs_release();
    cb_push_back(CB_PF, 5);
    cb_pop_front(CB_MF, 1);
    cb_pop_front(CB_SC, 5);

    // 4) inv_l = recip(sum_kt P_u[kt] @ CST_ONES) -> CB_MF
    cb_wait_front(CB_PF, 5);
    cb_reserve_back(CB_MF, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_PF, CB_CONST);
    for (uint32_t kt = 0; kt < 5; ++kt) {
        mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, kt, CST_ONES, 0);
    }
    frecip(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_MF, 0);
    tile_regs_release();
    cb_push_back(CB_MF, 1);

    // 5) P[kt] = P_u[kt] * inv_l -> CB_SC[0..4]
    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_SC, 5);
    tile_regs_acquire();
    load(CB_MF, 0, 7);
    for (uint32_t kt = 0; kt < 5; ++kt) {
        load(CB_PF, kt, kt);
        fmul(kt, 7, kt);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t kt = 0; kt < 5; ++kt) pack_to(kt, CB_SC, kt);
    tile_regs_release();
    cb_push_back(CB_SC, 5);
    cb_pop_front(CB_MF, 1);
    cb_pop_front(CB_PF, 5);

    // 6) O[0..3] = sum_kt P[kt] @ V[kt, 0..3] -> CB_O16[0..3]
    cb_wait_front(CB_SC, 5);
    cb_wait_front(CB_V, 20);
    cb_reserve_back(CB_O16, 4);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_SC, CB_V);
    for (uint32_t kt = 0; kt < 5; ++kt) {
        for (uint32_t d = 0; d < 4; ++d) {
            mm_f<ATT_FID>(CB_SC, CB_V, kt, kt * 4 + d, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < 4; ++d) pack_to(d, CB_O16, d);
    tile_regs_release();
    cb_push_back(CB_O16, 4);
    cb_pop_front(CB_V, 20);
    cb_pop_front(CB_SC, 5);
}

// Hub RMSNorm reduction for 24 heads (3072 dim): CB_STAT[24] -> rstd -> CB_O32[0]
FW_OS void run_hub_rms24(uint32_t A) {
    cb_point(CB_STAT, A + AA_H_STAT, A_H, T32);
    cb_point(CB_TOT, A + AA_H_TOT, 1, T32);
    cb_point(CB_O32, A + AA_H_O32, 1, T32);

    cb_wait_front(CB_STAT, A_H);
    cb_reserve_back(CB_TOT, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST);
    for (uint32_t h = 0; h < A_H; ++h) {
        mm_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST, h, CST_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_TOT, 0);
    tile_regs_release();
    cb_push_back(CB_TOT, 1);
    cb_pop_front(CB_STAT, A_H);

    cb_wait_front(CB_TOT, 1);
    cb_reserve_back(CB_O32, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_TOT, CB_CONST);
    mm_f<MathFidelity::HiFi4>(CB_TOT, CB_CONST, 0, CST_IDENT, 0);
    fscale(0, INV_A);
    faddc(0, NORM_EPS);
    frsqrt(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_O32, 1);
    cb_pop_front(CB_TOT, 1);
}

FW_OS void run_enc(const TOp& o) {
    const bool is_core0 = (o.a0 != 0);
    const bool is_first = (o.a1 != 0);
    if (is_core0) {
        cb_point(CB_O16, o.A + EH_O16, 1, T16);
        if (is_first) {
            cb_point(CB_MR, o.A + EH_NOISE, 1, T32);
            cb_wait_front(CB_MR, 1);
            cb_reserve_back(CB_XT, 1);
            cb_reserve_back(CB_O16, 1);
            tile_regs_acquire();
            load(CB_MR, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_XT, 0);
            pack_to(0, CB_O16, 0);
            tile_regs_release();
            cb_push_back(CB_XT, 1);
            cb_push_back(CB_O16, 1);
            cb_pop_front(CB_MR, 1);
        } else {
            cb_wait_front(CB_XT, 1);
            cb_reserve_back(CB_O16, 1);
            tile_regs_acquire();
            load(CB_XT, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_O16, 0);
            tile_regs_release();
            cb_push_back(CB_O16, 1);
        }
    }
    cb_point(CB_W16, o.A + EH_W, 1, T16);
    cb_point(CB_S16, o.A + EH_S16, 1, T16);
    cb_point(CB_XN, g_xn_base, 1, T16);
    cb_point(CB_O32, o.A + EH_O32, 1, T32);
    cb_wait_front(CB_W16, 1);
    cb_wait_front(CB_S16, 1);
    cb_wait_front(CB_XN, 1);

    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_XN, CB_W16);
    mm_f<MathFidelity::HiFi4>(CB_XN, CB_W16, 0, 0, 0);
    load(CB_S16, 0, 1);
    fadd(0, 1, 0);
    tile_regs_commit();
    cb_reserve_back(CB_XRES, 1);
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    tile_regs_release();
    cb_push_back(CB_XRES, 1);
    cb_pop_front(CB_XN, 1);
    cb_pop_front(CB_S16, 1);
    cb_pop_front(CB_W16, 1);
    cb_push_back(CB_O32, 1);
}

FW_OS void run_norm(const TOp& o) {
    if (o.a0 == 0) {
        // Core 0..31: emit [x, x^2] -> CB_O32[0..1], wait CB_MR[0..1], emit normalized -> CB_O16[0]
        cb_point(CB_S16, o.A + AN_S16, 2, T16);
        cb_point(CB_O32, o.A + AN_O32, 2, T32);
        cb_point(CB_MR, o.A + AN_MR, 2, T32);
        cb_point(CB_O16, o.A + AN_O16, 1, T16);

        cb_wait_front(CB_XRES, 1);
        cb_reserve_back(CB_O32, 2);
        tile_regs_acquire();
        load(CB_XRES, 0, 0);
        fmul(0, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        pack_to(1, CB_O32, 1);
        tile_regs_release();
        cb_push_back(CB_O32, 2);

        cb_wait_front(CB_S16, 2);
        cb_wait_front(CB_MR, 2);
        cb_reserve_back(CB_O16, 1);
        tile_regs_acquire();
        load(CB_XRES, 0, 0);
        load(CB_MR, 0, 1);   // mu
        load(CB_MR, 1, 2);   // rstd
        load(CB_S16, 0, 3);  // scale (1+sc or norm3_w)
        load(CB_S16, 1, 4);  // shift (sh or norm3_b)
        fsub(0, 1, 0);
        fmul(0, 2, 0);
        fmul(0, 3, 0);
        fadd(0, 4, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_O16, 0);
        tile_regs_release();
        cb_push_back(CB_O16, 1);
        cb_pop_front(CB_MR, 2);
        cb_pop_front(CB_S16, 2);
    } else {
        // Hub: reduce 32 * [sum, sum_sq] -> [mu, rstd] -> CB_O32[0..1]
        cb_point(CB_STAT, o.A + AN_HUB_STAT, A_D * 2, T32);
        cb_point(CB_TOT, o.A + AN_HUB_TOT, 2, T32);
        cb_point(CB_O32, o.A + AN_HUB_O32, 2, T32);

        cb_wait_front(CB_STAT, A_D * 2);
        cb_reserve_back(CB_TOT, 2);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST);
        for (uint32_t g = 0; g < A_D; ++g) {
            mm_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST, 2 * g + 0, CST_ONES, 0);
            mm_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST, 2 * g + 1, CST_ONES, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_TOT, 0);
        pack_to(1, CB_TOT, 1);
        tile_regs_release();
        cb_push_back(CB_TOT, 2);
        cb_pop_front(CB_STAT, A_D * 2);

        cb_wait_front(CB_TOT, 2);
        cb_reserve_back(CB_O32, 2);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_TOT, CB_CONST);
        mm_f<MathFidelity::HiFi4>(CB_TOT, CB_CONST, 0, CST_IDENT, 0);
        mm_f<MathFidelity::HiFi4>(CB_TOT, CB_CONST, 1, CST_IDENT, 1);
        fscale(0, INV_D);
        fscale(1, INV_D);
        fmul(0, 0, 2);
        fsub(1, 2, 1);
        faddc(1, NORM_EPS);
        frsqrt(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        pack_to(1, CB_O32, 1);
        tile_regs_release();
        cb_push_back(CB_O32, 2);
        cb_pop_front(CB_TOT, 2);
    }
}

FW_OS void run_sa_all(const TOp& o) {
    const uint32_t role = o.a0;
    if (role == SA_ROLE_HQ || role == SA_ROLE_HK) {
        run_hub_rms24(o.A);
        return;
    }
    cb_point(CB_XN, g_xn_base, A_D, T16);
    cb_point(CB_W8, o.A + AA_W8, 128, T8);
    const uint32_t s16_n = (role < 2) ? 8 : 4;
    cb_point(CB_S16, o.A + AA_S16, s16_n, T16);

    cb_wait_front(CB_XN, A_D);
    cb_wait_front(CB_W8, 128);
    cb_wait_front(CB_S16, s16_n);

    // 1) Matmul [1, 32] @ [32, 4] + bias[0..3] -> DST[0..3]
    tile_regs_acquire();
    mm_block<4>(CB_XN, CB_W8, A_D);
    for (uint32_t d = 0; d < 4; ++d) {
        load(CB_S16, d, 4);
        fadd(d, 4, d);
    }
    if (role == SA_ROLE_V) {
        tile_regs_commit();
        cb_point(CB_O16, o.A + AA_O16, 4, T16);
        cb_reserve_back(CB_O16, 4);
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; ++d) pack_to(d, CB_O16, d);
        tile_regs_release();
        cb_push_back(CB_O16, 4);
        cb_pop_front(CB_S16, s16_n);
        cb_pop_front(CB_W8, 128);
        cb_pop_front(CB_XN, A_D);
        return;
    }

    // Q or K: compute sum_d raw[d]^2 into DST[4] AND save raw[0..3] to CB_SC (at AA_SC, never overlaps CB_W8 or CB_Q!)
    fmul(0, 0, 4);
    for (uint32_t d = 1; d < 4; ++d) {
        fmul(d, d, 5);
        fadd(4, 5, 4);
    }
    tile_regs_commit();
    cb_point(CB_SC, o.A + AA_SC, 4, T16);
    cb_point(CB_O32, o.A + AA_O32, 1, T32);
    cb_reserve_back(CB_SC, 4);
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    for (uint32_t d = 0; d < 4; ++d) pack_to(d, CB_SC, d);
    pack_to(4, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_SC, 4);
    cb_push_back(CB_O32, 1);
    cb_pop_front(CB_W8, 128);
    cb_pop_front(CB_XN, A_D);

    // 2) Wait for rstd in CB_MR -> apply norm_w + 1D Half-Split RoPE -> pack directly to CB_Q (for Q) or CB_O16 (for K)!
    cb_point(CB_MR, o.A + AA_MR, 1, T32);
    cb_wait_front(CB_SC, 4);
    cb_wait_front(CB_MR, 1);
    const uint32_t q_dst_cb = (role == SA_ROLE_K) ? CB_O16 : CB_Q;
    if (role == SA_ROLE_K) {
        cb_point(CB_O16, o.A + AA_O16, 4, T16);
    } else {
        cb_point(CB_Q, o.A + AA_Q, 4, T16);
    }
    cb_reserve_back(q_dst_cb, 4);
    for (uint32_t j = 0; j < 2; ++j) {
        tile_regs_acquire();
        load(CB_SC, j, 0);           // e
        load(CB_SC, j + 2, 1);       // o
        load(CB_MR, 0, 2);           // rstd
        load(CB_S16, 4 + j, 3);      // norm_w[even]
        load(CB_S16, 4 + j + 2, 4);  // norm_w[odd]
        fmul(0, 2, 0); fmul(0, 3, 0);
        fmul(1, 2, 1); fmul(1, 4, 1);
        load(CB_ROPE, j, 5);         // cos
        load(CB_ROPE, 2 + j, 6);     // sin
        fmul(0, 5, 2); fmul(1, 6, 3); fsub(2, 3, 2);  // e'
        fmul(0, 6, 4); fmul(1, 5, 7); fadd(4, 7, 4);  // o'
        tile_regs_commit();
        tile_regs_wait();
        pack_to(2, q_dst_cb, j);
        pack_to(4, q_dst_cb, j + 2);
        tile_regs_release();
    }
    cb_push_back(q_dst_cb, 4);
    cb_pop_front(CB_SC, 4);
    cb_pop_front(CB_MR, 1);
    cb_pop_front(CB_S16, s16_n);

    if (role == SA_ROLE_Q) {
        cb_point(CB_K, o.A + AA_K, 20, T16);
        cb_point(CB_V, o.A + AA_V, 20, T16);
        // Mixed self-attn: K = [K_v(0..3), K_a(4)], mask tile 0 applied to kt == 3!
        run_sdpa_5t(o.A, 0, 3);
    }
}

FW_OS void run_ca_all(const TOp& o) {
    if (o.a0 == 1) {
        run_hub_rms24(o.A);
        return;
    }
    cb_point(CB_XN, g_xn_base, A_D, T16);
    cb_point(CB_W8, o.A + AA_W8, 128, T8);
    cb_point(CB_S16, o.A + AA_S16, 8, T16);
    cb_wait_front(CB_XN, A_D);
    cb_wait_front(CB_W8, 128);
    cb_wait_front(CB_S16, 8);

    // 1) cross_attn.q [1, 32] @ [32, 4] + bias[0..3] + sum_sq -> CB_SC & CB_O32
    tile_regs_acquire();
    mm_block<4>(CB_XN, CB_W8, A_D);
    for (uint32_t d = 0; d < 4; ++d) {
        load(CB_S16, d, 4);
        fadd(d, 4, d);
    }
    fmul(0, 0, 4);
    for (uint32_t d = 1; d < 4; ++d) {
        fmul(d, d, 5);
        fadd(4, 5, 4);
    }
    tile_regs_commit();
    cb_point(CB_SC, o.A + AA_SC, 4, T16);
    cb_point(CB_O32, o.A + AA_O32, 1, T32);
    cb_reserve_back(CB_SC, 4);
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    for (uint32_t d = 0; d < 4; ++d) pack_to(d, CB_SC, d);
    pack_to(4, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_SC, 4);
    cb_push_back(CB_O32, 1);
    cb_pop_front(CB_W8, 128);
    cb_pop_front(CB_XN, A_D);

    // 2) Wait for rstd -> multiply by rstd * ca_norm_q_w -> pack directly into CB_Q (AA_Q)!
    cb_point(CB_MR, o.A + AA_MR, 1, T32);
    cb_wait_front(CB_SC, 4);
    cb_wait_front(CB_MR, 1);
    cb_point(CB_Q, o.A + AA_Q, 4, T16);
    cb_reserve_back(CB_Q, 4);
    tile_regs_acquire();
    load(CB_MR, 0, 4);
    for (uint32_t d = 0; d < 4; ++d) {
        load(CB_SC, d, d);
        load(CB_S16, 4 + d, 5);
        fmul(d, 4, d);
        fmul(d, 5, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < 4; ++d) pack_to(d, CB_Q, d);
    tile_regs_release();
    cb_push_back(CB_Q, 4);
    cb_pop_front(CB_SC, 4);
    cb_pop_front(CB_MR, 1);
    cb_pop_front(CB_S16, 8);

    // 3) Cross-attention: K_ac (0..4), V_ac (0..4), mask tile 1 applied to kt == 4!
    cb_point(CB_K, o.A + AA_K, 20, T16);
    cb_point(CB_V, o.A + AA_V, 20, T16);
    run_sdpa_5t(o.A, 1, 4);
}

FW_OS void run_o_proj(const TOp& o) {
    const uint32_t kg = o.a0;
    const bool gated = (o.a1 != 0);
    cb_point(CB_CTX, g_ctx_base + kg * 32 * T16, 32, T16);
    cb_point(CB_W8, o.A + AM_W8, 32, T8);
    cb_wait_front(CB_CTX, 32);
    cb_wait_front(CB_W8, 32);

    tile_regs_acquire();
    mm_block<1>(CB_CTX, CB_W8, 32);
    if (kg > 0) {
        tile_regs_commit();
        cb_point(CB_O32, o.A + AM_O32, 1, T32);
        cb_reserve_back(CB_O32, 1);
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_O32, 1);
        cb_pop_front(CB_W8, 32);
        cb_pop_front(CB_CTX, 32);
        return;
    }

    // Owner (kg == 0): add partials from kg=1,2 + bias -> (* gate if gated) + CB_XRES -> update CB_XRES!
    const uint32_t s16_n = gated ? 2 : 1;
    cb_point(CB_S16, o.A + AM_S16, s16_n, T16);
    cb_point(CB_PART, o.A + AM_PART, 2, T32);
    cb_wait_front(CB_S16, s16_n);
    cb_wait_front(CB_PART, 2);
    cb_wait_front(CB_XRES, 1);
    load(CB_PART, 0, 1); fadd(0, 1, 0);
    load(CB_PART, 1, 1); fadd(0, 1, 0);
    load(CB_S16, 0, 1);  fadd(0, 1, 0);  // + bias
    if (gated) {
        load(CB_S16, 1, 1); fmul(0, 1, 0);  // * gate_msa
    }
    load(CB_XRES, 0, 1); fadd(0, 1, 0);  // + residual
    tile_regs_commit();
    cb_point(CB_O32, o.A + AM_O32, 1, T32);
    cb_pop_front(CB_XRES, 1);
    cb_reserve_back(CB_XRES, 1);
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    tile_regs_release();
    cb_push_back(CB_XRES, 1);
    cb_pop_front(CB_PART, 2);
    cb_pop_front(CB_S16, s16_n);
    cb_pop_front(CB_W8, 32);
    cb_pop_front(CB_CTX, 32);
    cb_push_back(CB_O32, 1);
}

FW_OS void run_ff0(const TOp& o) {
    cb_point(CB_XN, g_xn_base, A_D, T16);
    cb_point(CB_W8, o.A + AM_W8, 64, T8);
    cb_point(CB_S16, o.A + AM_S16, 2, T16);
    cb_point(CB_O16, o.A + AM_O16, 2, T16);
    cb_wait_front(CB_XN, A_D);
    cb_wait_front(CB_W8, 64);
    cb_wait_front(CB_S16, 2);

    tile_regs_acquire();
    mm_block<2>(CB_XN, CB_W8, A_D);
    load(CB_S16, 0, 2); fadd(0, 2, 0);
    load(CB_S16, 1, 3); fadd(1, 3, 1);
    fast_gelu_init();
    fast_gelu(0);
    fast_gelu(1);
    tile_regs_commit();
    cb_reserve_back(CB_O16, 2);
    tile_regs_wait();
    pack_to(0, CB_O16, 0);
    pack_to(1, CB_O16, 1);
    tile_regs_release();
    cb_push_back(CB_O16, 2);
    cb_pop_front(CB_S16, 2);
    cb_pop_front(CB_W8, 64);
    cb_pop_front(CB_XN, A_D);
}

FW_OS void run_ff2(const TOp& o) {
    const uint32_t kg = o.a0;  // 0 or 1
    cb_point(CB_H, g_h_base + kg * 64 * T16, 64, T16);
    cb_point(CB_W8, o.A + AM_W8, 64, T8);
    cb_wait_front(CB_H, 64);
    cb_wait_front(CB_W8, 64);

    tile_regs_acquire();
    mm_block<1>(CB_H, CB_W8, 64);
    if (kg > 0) {
        tile_regs_commit();
        cb_point(CB_O32, o.A + AM_O32, 1, T32);
        cb_reserve_back(CB_O32, 1);
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_O32, 1);
        cb_pop_front(CB_W8, 64);
        cb_pop_front(CB_H, 64);
        return;
    }

    cb_point(CB_S16, o.A + AM_S16, 2, T16);
    cb_point(CB_PART, o.A + AM_PART, 1, T32);
    cb_wait_front(CB_S16, 2);
    cb_wait_front(CB_PART, 1);
    cb_wait_front(CB_XRES, 1);
    load(CB_PART, 0, 1); fadd(0, 1, 0);
    load(CB_S16, 0, 1);  fadd(0, 1, 0);  // + bias
    load(CB_S16, 1, 1);  fmul(0, 1, 0);  // * gate_mlp
    load(CB_XRES, 0, 1); fadd(0, 1, 0);  // + residual
    tile_regs_commit();
    cb_point(CB_O32, o.A + AM_O32, 1, T32);
    cb_pop_front(CB_XRES, 1);
    cb_reserve_back(CB_XRES, 1);
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    tile_regs_release();
    cb_push_back(CB_XRES, 1);
    cb_pop_front(CB_PART, 1);
    cb_pop_front(CB_S16, 2);
    cb_pop_front(CB_W8, 64);
    cb_pop_front(CB_H, 64);
    cb_push_back(CB_O32, 1);
}

FW_OS void run_head(const TOp& o) {
    const bool is_core0 = (o.a0 != 0);
    // Cores 0..31 convert CB_XRES -> CB_O16[0] (bf16) for gather onto core 0's CB_XN, and pop CB_XRES!
    cb_point(CB_O16, o.A + EH_O16, 1, T16);
    cb_wait_front(CB_XRES, 1);
    cb_reserve_back(CB_O16, 1);
    tile_regs_acquire();
    load(CB_XRES, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_O16, 0);
    tile_regs_release();
    cb_push_back(CB_O16, 1);
    cb_pop_front(CB_XRES, 1);

    if (!is_core0) return;

    // Core 0: v_pred = CB_XN[0..31] @ W_head[0..31] + b_head; CB_XT += delta * v_pred!
    const uint32_t delta_bits = o.a1;
    const bool is_last = (o.a2 != 0);
    cb_point(CB_W16, o.A + EH_W, A_D, T16);
    cb_point(CB_S16, o.A + EH_S16, 1, T16);
    cb_point(CB_XN, g_xn_base, A_D, T16);
    cb_point(CB_O32, o.A + EH_O32, 1, T32);
    cb_wait_front(CB_W16, A_D);
    cb_wait_front(CB_S16, 1);
    cb_wait_front(CB_XN, A_D);
    cb_wait_front(CB_XT, 1);

    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_XN, CB_W16);
    for (uint32_t k = 0; k < A_D; ++k) {
        mm_f<MathFidelity::HiFi4>(CB_XN, CB_W16, k, k, 0);
    }
    load(CB_S16, 0, 1); fadd(0, 1, 0);  // v_pred
    fscale(0, delta_bits);              // delta * v_pred
    load(CB_XT, 0, 1); fadd(0, 1, 0);   // x_t_next = x_t + delta * v_pred
    tile_regs_commit();
    cb_pop_front(CB_XT, 1);
    if (!is_last) cb_reserve_back(CB_XT, 1);
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    if (!is_last) pack_to(0, CB_XT, 0);
    if (is_last) pack_to(0, CB_O32, 0);
    tile_regs_release();
    if (!is_last) cb_push_back(CB_XT, 1);
    cb_pop_front(CB_XN, A_D);
    cb_pop_front(CB_S16, 1);
    cb_pop_front(CB_W16, A_D);
    cb_push_back(CB_O32, 1);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_W16, CB_W8, CB_O16);
    g_xn_base = cbase(CB_XN);
    g_ctx_base = cbase(CB_CTX);
    g_h_base = cbase(CB_H);
    cb_wait_front(CB_CONST, CST_N);
    cb_wait_front(CB_ROPE, 4);
    cb_wait_front(CB_MSK, 2);

    while (true) {
        TOp o;
        read_opd(o);
        if (o.kind == OP_DONE) break;
        switch (o.kind) {
            case A_ENC:    run_enc(o); break;
            case A_NORM:   run_norm(o); break;
            case A_SA_ALL: run_sa_all(o); break;
            case A_CA_ALL: run_ca_all(o); break;
            case A_O_PROJ: run_o_proj(o); break;
            case A_FF0:    run_ff0(o); break;
            case A_FF2:    run_ff2(o); break;
            case A_HEAD:   run_head(o); break;
            default: break;
        }
    }
    cb_pop_front(CB_MSK, 2);
    cb_pop_front(CB_ROPE, 4);
    cb_pop_front(CB_CONST, CST_N);
}
