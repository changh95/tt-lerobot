// SPDX-License-Identifier: Apache-2.0
//
// Stage 4 (LW_ACTION_LOOP) TRISC:
//   30-layer ActionExpert (M_T = 3 -> 80 tokens!) x runtime num_steps (1..16) Euler loop, 100% L1-resident!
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
#include "la_defs.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void la_gelu_fast() {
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
inline void la_gelu_fast_init() {}
}  // namespace ckernel::sfpu
#endif

using namespace lw;
using namespace la;

namespace {

constexpr uint32_t NORM_EPS = get_compile_time_arg_val(CT_EPS);
constexpr uint32_t INV_D = get_compile_time_arg_val(CT_INV_D);
constexpr uint32_t INV_A = get_compile_time_arg_val(CT_INV_A);

#ifdef LW_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(LW_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
#ifdef LW_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(LW_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif

ALWI void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::la_gelu_fast_init)); }
ALWI void fast_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, la_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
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

// Block matmul for 1 row starting at `in0_row_off` in `in0`, `CT_DIM` output cols, `kt` K-tiles -> DST[0..CT_DIM-1]
template <uint32_t CT_DIM>
LW_HOT void mm_row_block(uint32_t in0, uint32_t in0_row_off, uint32_t wcb, uint32_t kt) {
    reconfig_data_format(wcb, in0);
    MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(in0, wcb, 0, CT_DIM, 1)));
    UNPACK((llk_unpack_AB_matmul_init(in0, wcb, 0, CT_DIM, 1, kt)));
    for (uint32_t k = 0; k < kt; ++k) {
        UNPACK((llk_unpack_AB_matmul(in0, wcb, in0_row_off + k, CT_DIM * k, CT_DIM, 1, kt)));
        MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(0, CT_DIM, 1)));
    }
}

// 3-row x 1-col matmul: in0[3, kt] @ wcb[kt, 1] -> DST[0..2]
LW_HOT void mm_3rows_col(uint32_t in0, uint32_t wcb, uint32_t kt) {
    reconfig_data_format(wcb, in0);
    MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(in0, wcb, 0, 1, A_MT)));
    UNPACK((llk_unpack_AB_matmul_init(in0, wcb, 0, 1, A_MT, kt)));
    for (uint32_t k = 0; k < kt; ++k) {
        UNPACK((llk_unpack_AB_matmul(in0, wcb, k, k, 1, A_MT, kt)));
        MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(0, 1, A_MT)));
    }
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
LW_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

struct TOp {
    uint32_t kind, a0, a1, a2, A;
};

LW_OS void read_opd(TOp& o) {
    cb_wait_front(CB_OPD, 1);
    uint32_t* f = &o.kind;
    for (uint32_t i = 0; i < OD_N; ++i) f[i] = read_tile_value(CB_OPD, 0, i);
    cb_pop_front(CB_OPD, 1);
}

// Exact 1-pass fp32-softmax SDPA for 3 Q rows against kv_mt (23 for mixed self-attn, 5 for cross-attn) -> CB_O16[12]
LW_HOT void run_sdpa_3r(uint32_t A, uint32_t kv_mt, bool is_mixed) {
    cb_point(CB_SC, A + AA_SC, kv_mt, T16);
    cb_point(CB_M, A + AA_M, 1, T16);
    cb_point(CB_MF, A + AA_MF, 1, T32);
    cb_point(CB_PF, A + AA_PF, kv_mt, T32);
    cb_point(CB_O16, A + AA_O16, A_MT * 4, T16);

    cb_wait_front(CB_Q, A_MT * 4);
    cb_wait_front(CB_K, kv_mt * 4);
    cb_wait_front(CB_V, kv_mt * 4);
    cb_reserve_back(CB_O16, A_MT * 4);

    for (uint32_t r = 0; r < A_MT; ++r) {
        const uint32_t qb = r * 4;

        // 1) Scores: S[kt] = Q[r] @ K[kt]^T (+ padding masks!) in chunks of 4 tiles
        cb_reserve_back(CB_SC, kv_mt);
        for (uint32_t kt0 = 0; kt0 < kv_mt; kt0 += 4) {
            const uint32_t cnt = (kt0 + 4 <= kv_mt) ? 4 : (kv_mt - kt0);
            tile_regs_acquire();
            mm_init_f<ATT_FID>(CB_Q, CB_K, 1);
            for (uint32_t j = 0; j < cnt; ++j) {
                const uint32_t kt = kt0 + j;
                for (uint32_t d = 0; d < 4; ++d) {
                    mm_f<ATT_FID>(CB_Q, CB_K, qb + d, kt * 4 + d, j);
                }
            }
            for (uint32_t j = 0; j < cnt; ++j) {
                const uint32_t kt = kt0 + j;
                if (is_mixed) {
                    if (kt == 12) { load(CB_MSK, 0, 7); fadd(j, 7, j); }
                    else if (kt == 19) { load(CB_MSK, 1, 7); fadd(j, 7, j); }
                    else if (kt == 22) { load(CB_MSK, 2, 7); fadd(j, 7, j); }
                } else {
                    if (kt == 4) { load(CB_MSK, 3, 7); fadd(j, 7, j); }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < cnt; ++j) pack_to(j, CB_SC, kt0 + j);
            tile_regs_release();
        }
        cb_push_back(CB_SC, kv_mt);

        // 2) Exact row max -> CB_M -> broadcast col 0 -> CB_MF
        cb_wait_front(CB_SC, kv_mt);
        cb_reserve_back(CB_M, 1);
        tile_regs_acquire();
        reconfig_data_format(CB_SC, CB_CONST);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(CB_SC, CB_CONST, CB_M);
        for (uint32_t kt = 0; kt < kv_mt; ++kt) {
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

        // 3) P_u[kt] = exp(S[kt] - m) -> CB_PF
        cb_wait_front(CB_MF, 1);
        cb_reserve_back(CB_PF, kv_mt);
        for (uint32_t kt0 = 0; kt0 < kv_mt; kt0 += 4) {
            const uint32_t cnt = (kt0 + 4 <= kv_mt) ? 4 : (kv_mt - kt0);
            tile_regs_acquire();
            load(CB_MF, 0, 7);
            for (uint32_t j = 0; j < cnt; ++j) {
                load(CB_SC, kt0 + j, j);
                fsub(j, 7, j);
                fexp(j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < cnt; ++j) pack_to(j, CB_PF, kt0 + j);
            tile_regs_release();
        }
        cb_push_back(CB_PF, kv_mt);
        cb_pop_front(CB_MF, 1);
        cb_pop_front(CB_SC, kv_mt);

        // 4) inv_l = recip(sum_kt P_u[kt] @ CST_ONES) -> CB_MF
        cb_wait_front(CB_PF, kv_mt);
        cb_reserve_back(CB_MF, 1);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_PF, CB_CONST);
        for (uint32_t kt = 0; kt < kv_mt; ++kt) {
            mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, kt, CST_ONES, 0);
        }
        frecip(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_MF, 0);
        tile_regs_release();
        cb_push_back(CB_MF, 1);

        // 5) P[kt] = P_u[kt] * inv_l -> CB_SC
        cb_wait_front(CB_MF, 1);
        cb_reserve_back(CB_SC, kv_mt);
        for (uint32_t kt0 = 0; kt0 < kv_mt; kt0 += 4) {
            const uint32_t cnt = (kt0 + 4 <= kv_mt) ? 4 : (kv_mt - kt0);
            tile_regs_acquire();
            load(CB_MF, 0, 7);
            for (uint32_t j = 0; j < cnt; ++j) {
                load(CB_PF, kt0 + j, j);
                fmul(j, 7, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < cnt; ++j) pack_to(j, CB_SC, kt0 + j);
            tile_regs_release();
        }
        cb_push_back(CB_SC, kv_mt);
        cb_pop_front(CB_MF, 1);
        cb_pop_front(CB_PF, kv_mt);

        // 6) O[r, 0..3] = sum_kt P[kt] @ V[kt, 0..3] -> CB_O16[r*4 + 0..3]
        cb_wait_front(CB_SC, kv_mt);
        tile_regs_acquire();
        mm_init_f<ATT_FID>(CB_SC, CB_V);
        for (uint32_t kt = 0; kt < kv_mt; ++kt) {
            for (uint32_t d = 0; d < 4; ++d) {
                mm_f<ATT_FID>(CB_SC, CB_V, kt, kt * 4 + d, d);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; ++d) pack_to(d, CB_O16, r * 4 + d);
        tile_regs_release();
        cb_pop_front(CB_SC, kv_mt);
    }
    cb_push_back(CB_O16, A_MT * 4);
    cb_pop_front(CB_V, kv_mt * 4);
    cb_pop_front(CB_K, kv_mt * 4);
    cb_pop_front(CB_Q, A_MT * 4);
}

// Hub RMSNorm reduction for 24 heads x 3 rows: CB_STAT[72] -> rstd[0..2] -> CB_O32[0..2]
LW_HOT void run_hub_rms24_3r(uint32_t A) {
    cb_point(CB_STAT, A + AA_H_STAT, A_H * A_MT, T32);
    cb_point(CB_TOT, A + AA_H_TOT, A_MT, T32);
    cb_point(CB_O32, A + AA_H_O32, A_MT, T32);

    cb_wait_front(CB_STAT, A_H * A_MT);
    cb_reserve_back(CB_TOT, A_MT);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST);
    for (uint32_t h = 0; h < A_H; ++h) {
        for (uint32_t r = 0; r < A_MT; ++r) {
            mm_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST, h * A_MT + r, CST_ONES, r);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t r = 0; r < A_MT; ++r) pack_to(r, CB_TOT, r);
    tile_regs_release();
    cb_push_back(CB_TOT, A_MT);
    cb_pop_front(CB_STAT, A_H * A_MT);

    cb_wait_front(CB_TOT, A_MT);
    cb_reserve_back(CB_O32, A_MT);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_TOT, CB_CONST);
    for (uint32_t r = 0; r < A_MT; ++r) {
        mm_f<MathFidelity::HiFi4>(CB_TOT, CB_CONST, r, CST_IDENT, r);
    }
    for (uint32_t r = 0; r < A_MT; ++r) {
        fscale(r, INV_A);
        faddc(r, NORM_EPS);
        frsqrt(r);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t r = 0; r < A_MT; ++r) pack_to(r, CB_O32, r);
    tile_regs_release();
    cb_push_back(CB_O32, A_MT);
    cb_pop_front(CB_TOT, A_MT);
}

LW_HOT void run_enc(const TOp& o) {
    const bool is_core0 = (o.a0 != 0);
    const bool pop_old = (o.a1 != 0);
    if (is_core0) {
        cb_point(CB_O16, o.A + EH_O16, A_MT, T16);
        if (!pop_old) {
            // s == 0: seed single-producer CB_XT from NCRISC's CB_PART[0..2] AND emit bf16 CB_O16[0..2]!
            cb_point(CB_PART, o.A + EH_O32, A_MT, T32);
            cb_wait_front(CB_PART, A_MT);
            cb_reserve_back(CB_XT, A_MT);
            cb_reserve_back(CB_O16, A_MT);
            tile_regs_acquire();
            for (uint32_t r = 0; r < A_MT; ++r) load(CB_PART, r, r);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t r = 0; r < A_MT; ++r) {
                pack_to(r, CB_XT, r);
                pack_to(r, CB_O16, r);
            }
            tile_regs_release();
            cb_push_back(CB_XT, A_MT);
            cb_push_back(CB_O16, A_MT);
            cb_pop_front(CB_PART, A_MT);
        } else {
            cb_wait_front(CB_XT, A_MT);
            cb_reserve_back(CB_O16, A_MT);
            tile_regs_acquire();
            for (uint32_t r = 0; r < A_MT; ++r) load(CB_XT, r, r);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t r = 0; r < A_MT; ++r) pack_to(r, CB_O16, r);
            tile_regs_release();
            cb_push_back(CB_O16, A_MT);
        }
    }
    cb_point(CB_W16, o.A + EH_W, 1, T16);
    cb_point(CB_S16, o.A + EH_S16, 1, T16);
    cb_point(CB_ACT, o.A, A_MT, T16);
    cb_wait_front(CB_W16, 1);
    cb_wait_front(CB_S16, 1);
    cb_wait_front(CB_ACT, A_MT);

    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_ACT, CB_W16);
    for (uint32_t r = 0; r < A_MT; ++r) {
        mm_f<MathFidelity::HiFi4>(CB_ACT, CB_W16, r, 0, r);
    }
    load(CB_S16, 0, 3);
    for (uint32_t r = 0; r < A_MT; ++r) fadd(r, 3, r);
    tile_regs_commit();
    if (pop_old) cb_pop_front(CB_XRES, A_MT);
    cb_reserve_back(CB_XRES, A_MT);
    tile_regs_wait();
    for (uint32_t r = 0; r < A_MT; ++r) pack_to(r, CB_XRES, r);
    tile_regs_release();
    cb_push_back(CB_XRES, A_MT);
    cb_pop_front(CB_ACT, A_MT);
    cb_pop_front(CB_S16, 1);
    cb_pop_front(CB_W16, 1);
}

LW_HOT void run_norm(const TOp& o) {
    if (o.a0 == 0) {
        cb_point(CB_S16, o.A + AN_S16, 2, T16);
        cb_point(CB_O32, o.A + AN_O32, A_MT * 2, T32);
        cb_point(CB_MR, o.A + AN_MR, A_MT * 2, T32);
        cb_point(CB_O16, o.A + AN_O16, A_MT, T16);

        cb_wait_front(CB_XRES, A_MT);
        cb_reserve_back(CB_O32, A_MT * 2);
        tile_regs_acquire();
        for (uint32_t r = 0; r < A_MT; ++r) {
            load(CB_XRES, r, r);
            fmul(r, r, A_MT + r);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < A_MT * 2; ++i) pack_to(i, CB_O32, i);
        tile_regs_release();
        cb_push_back(CB_O32, A_MT * 2);

        cb_wait_front(CB_S16, 2);
        cb_wait_front(CB_MR, A_MT * 2);
        cb_reserve_back(CB_O16, A_MT);
        for (uint32_t r = 0; r < A_MT; ++r) {
            tile_regs_acquire();
            load(CB_XRES, r, 0);
            load(CB_MR, r, 1);          // mu[r]
            load(CB_MR, A_MT + r, 2);   // rstd[r]
            load(CB_S16, 0, 3);         // scale
            load(CB_S16, 1, 4);         // shift
            fsub(0, 1, 0);
            fmul(0, 2, 0);
            fmul(0, 3, 0);
            fadd(0, 4, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_O16, r);
            tile_regs_release();
        }
        cb_push_back(CB_O16, A_MT);
        cb_pop_front(CB_MR, A_MT * 2);
        cb_pop_front(CB_S16, 2);
    } else {
        // Hub: reduce 32 * [x(0..2), x^2(3..5)] -> [mu(0..2), rstd(3..5)]
        cb_point(CB_STAT, o.A + AN_HUB_STAT, A_D * A_MT * 2, T32);
        cb_point(CB_TOT, o.A + AN_HUB_TOT, A_MT * 2, T32);
        cb_point(CB_O32, o.A + AN_HUB_O32, A_MT * 2, T32);

        cb_wait_front(CB_STAT, A_D * A_MT * 2);
        cb_reserve_back(CB_TOT, A_MT * 2);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST);
        for (uint32_t g = 0; g < A_D; ++g) {
            for (uint32_t i = 0; i < A_MT * 2; ++i) {
                mm_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST, g * (A_MT * 2) + i, CST_ONES, i);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < A_MT * 2; ++i) pack_to(i, CB_TOT, i);
        tile_regs_release();
        cb_push_back(CB_TOT, A_MT * 2);
        cb_pop_front(CB_STAT, A_D * A_MT * 2);

        cb_wait_front(CB_TOT, A_MT * 2);
        cb_reserve_back(CB_O32, A_MT * 2);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_TOT, CB_CONST);
        for (uint32_t i = 0; i < A_MT * 2; ++i) {
            mm_f<MathFidelity::HiFi4>(CB_TOT, CB_CONST, i, CST_IDENT, i);
        }
        for (uint32_t i = 0; i < A_MT * 2; ++i) {
            fscale(i, INV_D);
        }
        for (uint32_t r = 0; r < A_MT; ++r) {
            fmul(r, r, 6);
            fsub(A_MT + r, 6, A_MT + r);
            faddc(A_MT + r, NORM_EPS);
            frsqrt(A_MT + r);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < A_MT * 2; ++i) pack_to(i, CB_O32, i);
        tile_regs_release();
        cb_push_back(CB_O32, A_MT * 2);
        cb_pop_front(CB_TOT, A_MT * 2);
    }
}

LW_HOT void run_sa_all(const TOp& o) {
    const uint32_t role = o.a0;
    if (role == SA_ROLE_HQ || role == SA_ROLE_HK) {
        run_hub_rms24_3r(o.A);
        return;
    }
    cb_point(CB_ACT, o.A, A_MT * A_D, T16);
    cb_point(CB_W8, o.A + AA_W8, 128, T8);
    const uint32_t s16_n = (role < 2) ? 8 : 4;
    cb_point(CB_S16, o.A + AA_S16, s16_n, T16);

    cb_wait_front(CB_ACT, A_MT * A_D);
    cb_wait_front(CB_W8, 128);
    cb_wait_front(CB_S16, s16_n);

    if (role == SA_ROLE_V) {
        cb_point(CB_O16, o.A + AA_O16, A_MT * 4, T16);
        cb_reserve_back(CB_O16, A_MT * 4);
        for (uint32_t r = 0; r < A_MT; ++r) {
            tile_regs_acquire();
            mm_row_block<4>(CB_ACT, r * A_D, CB_W8, A_D);
            for (uint32_t d = 0; d < 4; ++d) {
                load(CB_S16, d, 4);
                fadd(d, 4, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < 4; ++d) pack_to(d, CB_O16, r * 4 + d);
            tile_regs_release();
        }
        cb_push_back(CB_O16, A_MT * 4);
        cb_pop_front(CB_S16, s16_n);
        cb_pop_front(CB_W8, 128);
        cb_pop_front(CB_ACT, A_MT * A_D);
        return;
    }

    // Q or K: compute 3 rows x 4 tiles raw -> CB_SC[12] AND sum_sq[3] -> CB_O32[3]
    cb_point(CB_SC, o.A + AA_SC, A_MT * 4, T16);
    cb_point(CB_O32, o.A + AA_O32, A_MT, T32);
    cb_reserve_back(CB_SC, A_MT * 4);
    cb_reserve_back(CB_O32, A_MT);
    for (uint32_t r = 0; r < A_MT; ++r) {
        tile_regs_acquire();
        mm_row_block<4>(CB_ACT, r * A_D, CB_W8, A_D);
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
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; ++d) pack_to(d, CB_SC, r * 4 + d);
        pack_to(4, CB_O32, r);
        tile_regs_release();
    }
    cb_push_back(CB_SC, A_MT * 4);
    cb_push_back(CB_O32, A_MT);
    cb_pop_front(CB_W8, 128);
    cb_pop_front(CB_ACT, A_MT * A_D);

    // Wait for rstd[0..2] in CB_MR -> apply norm_w + 1D Half-Split RoPE -> CB_Q (for Q) or CB_O16 (for K)
    cb_point(CB_MR, o.A + AA_MR, A_MT, T32);
    cb_wait_front(CB_SC, A_MT * 4);
    cb_wait_front(CB_MR, A_MT);
    const uint32_t q_dst_cb = (role == SA_ROLE_K) ? CB_O16 : CB_Q;
    if (role == SA_ROLE_K) cb_point(CB_O16, o.A + AA_O16, A_MT * 4, T16);
    else cb_point(CB_Q, o.A + AA_Q, A_MT * 4, T16);
    cb_reserve_back(q_dst_cb, A_MT * 4);
    for (uint32_t r = 0; r < A_MT; ++r) {
        const uint32_t rb = r * 4;
        for (uint32_t j = 0; j < 2; ++j) {
            tile_regs_acquire();
            load(CB_SC, rb + j, 0);
            load(CB_SC, rb + j + 2, 1);
            load(CB_MR, r, 2);
            load(CB_S16, 4 + j, 3);
            load(CB_S16, 4 + j + 2, 4);
            fmul(0, 2, 0); fmul(0, 3, 0);
            fmul(1, 2, 1); fmul(1, 4, 1);
            load(CB_ROPE, rb + j, 5);
            load(CB_ROPE, rb + 2 + j, 6);
            fmul(0, 5, 2); fmul(1, 6, 3); fsub(2, 3, 2);
            fmul(0, 6, 4); fmul(1, 5, 7); fadd(4, 7, 4);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(2, q_dst_cb, rb + j);
            pack_to(4, q_dst_cb, rb + j + 2);
            tile_regs_release();
        }
    }
    cb_push_back(q_dst_cb, A_MT * 4);
    cb_pop_front(CB_SC, A_MT * 4);
    cb_pop_front(CB_MR, A_MT);
    cb_pop_front(CB_S16, s16_n);

    if (role == SA_ROLE_Q) {
        cb_point(CB_K, o.A + AA_K, KV_MIX * 4, T16);
        cb_point(CB_V, o.A + AA_V, KV_MIX * 4, T16);
        run_sdpa_3r(o.A, KV_MIX, true);
    }
}

LW_HOT void run_ca_all(const TOp& o) {
    if (o.a0 == 1) {
        run_hub_rms24_3r(o.A);
        return;
    }
    cb_point(CB_ACT, o.A, A_MT * A_D, T16);
    cb_point(CB_W8, o.A + AA_W8, 128, T8);
    cb_point(CB_S16, o.A + AA_S16, 8, T16);
    cb_wait_front(CB_ACT, A_MT * A_D);
    cb_wait_front(CB_W8, 128);
    cb_wait_front(CB_S16, 8);

    cb_point(CB_SC, o.A + AA_SC, A_MT * 4, T16);
    cb_point(CB_O32, o.A + AA_O32, A_MT, T32);
    cb_reserve_back(CB_SC, A_MT * 4);
    cb_reserve_back(CB_O32, A_MT);
    for (uint32_t r = 0; r < A_MT; ++r) {
        tile_regs_acquire();
        mm_row_block<4>(CB_ACT, r * A_D, CB_W8, A_D);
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
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; ++d) pack_to(d, CB_SC, r * 4 + d);
        pack_to(4, CB_O32, r);
        tile_regs_release();
    }
    cb_push_back(CB_SC, A_MT * 4);
    cb_push_back(CB_O32, A_MT);
    cb_pop_front(CB_W8, 128);
    cb_pop_front(CB_ACT, A_MT * A_D);

    cb_point(CB_MR, o.A + AA_MR, A_MT, T32);
    cb_wait_front(CB_SC, A_MT * 4);
    cb_wait_front(CB_MR, A_MT);
    cb_point(CB_Q, o.A + AA_Q, A_MT * 4, T16);
    cb_reserve_back(CB_Q, A_MT * 4);
    for (uint32_t r = 0; r < A_MT; ++r) {
        tile_regs_acquire();
        load(CB_MR, r, 4);
        for (uint32_t d = 0; d < 4; ++d) {
            load(CB_SC, r * 4 + d, d);
            load(CB_S16, 4 + d, 5);
            fmul(d, 4, d);
            fmul(d, 5, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; ++d) pack_to(d, CB_Q, r * 4 + d);
        tile_regs_release();
    }
    cb_push_back(CB_Q, A_MT * 4);
    cb_pop_front(CB_SC, A_MT * 4);
    cb_pop_front(CB_MR, A_MT);
    cb_pop_front(CB_S16, 8);

    cb_point(CB_K, o.A + AA_K, KV_CTX * 4, T16);
    cb_point(CB_V, o.A + AA_V, KV_CTX * 4, T16);
    run_sdpa_3r(o.A, KV_CTX, false);
}

LW_HOT void run_o_proj(const TOp& o) {
    const uint32_t kg = o.a0;
    const bool gated = (o.a1 != 0);
    // CTX slice kg sits at A + kg * 96 * T16 (3 rows x 32 K-tiles!)
    cb_point(CB_ACT, o.A + kg * A_MT * 32 * T16, A_MT * 32, T16);
    cb_point(CB_W8, o.A + AO_W8, 32, T8);
    cb_wait_front(CB_ACT, A_MT * 32);
    cb_wait_front(CB_W8, 32);

    tile_regs_acquire();
    mm_3rows_col(CB_ACT, CB_W8, 32);
    if (kg > 0) {
        tile_regs_commit();
        cb_point(CB_O32, o.A + AO_O32, A_MT, T32);
        cb_reserve_back(CB_O32, A_MT);
        tile_regs_wait();
        for (uint32_t r = 0; r < A_MT; ++r) pack_to(r, CB_O32, r);
        tile_regs_release();
        cb_push_back(CB_O32, A_MT);
        cb_pop_front(CB_W8, 32);
        cb_pop_front(CB_ACT, A_MT * 32);
        return;
    }

    const uint32_t s16_n = gated ? 2 : 1;
    cb_point(CB_S16, o.A + AO_S16, s16_n, T16);
    cb_point(CB_PART, o.A + AO_PART, 2 * A_MT, T32);
    cb_wait_front(CB_S16, s16_n);
    cb_wait_front(CB_PART, 2 * A_MT);
    cb_wait_front(CB_XRES, A_MT);
    for (uint32_t r = 0; r < A_MT; ++r) {
        load(CB_PART, r, 3); fadd(r, 3, r);
        load(CB_PART, A_MT + r, 3); fadd(r, 3, r);
    }
    load(CB_S16, 0, 3);
    for (uint32_t r = 0; r < A_MT; ++r) fadd(r, 3, r);
    if (gated) {
        load(CB_S16, 1, 3);
        for (uint32_t r = 0; r < A_MT; ++r) fmul(r, 3, r);
    }
    for (uint32_t r = 0; r < A_MT; ++r) {
        load(CB_XRES, r, 3); fadd(r, 3, r);
    }
    tile_regs_commit();
    cb_pop_front(CB_XRES, A_MT);
    cb_reserve_back(CB_XRES, A_MT);
    tile_regs_wait();
    for (uint32_t r = 0; r < A_MT; ++r) pack_to(r, CB_XRES, r);
    tile_regs_release();
    cb_push_back(CB_XRES, A_MT);
    cb_pop_front(CB_PART, 2 * A_MT);
    cb_pop_front(CB_S16, s16_n);
    cb_pop_front(CB_W8, 32);
    cb_pop_front(CB_ACT, A_MT * 32);
}

LW_HOT void run_ff0(const TOp& o) {
    cb_point(CB_ACT, o.A, A_MT * A_D, T16);
    cb_point(CB_W8, o.A + AF0_W8, 64, T8);
    cb_point(CB_S16, o.A + AF0_S16, 2, T16);
    cb_point(CB_O16, o.A + AF0_O16, A_MT * 2, T16);
    cb_wait_front(CB_ACT, A_MT * A_D);
    cb_wait_front(CB_W8, 64);
    cb_wait_front(CB_S16, 2);

    cb_reserve_back(CB_O16, A_MT * 2);
    for (uint32_t r = 0; r < A_MT; ++r) {
        tile_regs_acquire();
        mm_row_block<2>(CB_ACT, r * A_D, CB_W8, A_D);
        load(CB_S16, 0, 2); fadd(0, 2, 0);
        load(CB_S16, 1, 3); fadd(1, 3, 1);
        fast_gelu_init();
        fast_gelu(0);
        fast_gelu(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_O16, r * 2 + 0);
        pack_to(1, CB_O16, r * 2 + 1);
        tile_regs_release();
    }
    cb_push_back(CB_O16, A_MT * 2);
    cb_pop_front(CB_S16, 2);
    cb_pop_front(CB_W8, 64);
    cb_pop_front(CB_ACT, A_MT * A_D);
}

LW_HOT void run_ff2(const TOp& o) {
    const uint32_t kg = o.a0;  // 0 or 1
    // H slice kg sits at A + kg * 192 * T16 (3 rows x 64 K-tiles!)
    cb_point(CB_ACT, o.A + kg * A_MT * 64 * T16, A_MT * 64, T16);
    cb_point(CB_W8, o.A + AF2_W8, 64, T8);
    cb_wait_front(CB_ACT, A_MT * 64);
    cb_wait_front(CB_W8, 64);

    tile_regs_acquire();
    mm_3rows_col(CB_ACT, CB_W8, 64);
    if (kg > 0) {
        tile_regs_commit();
        cb_point(CB_O32, o.A + AF2_O32, A_MT, T32);
        cb_reserve_back(CB_O32, A_MT);
        tile_regs_wait();
        for (uint32_t r = 0; r < A_MT; ++r) pack_to(r, CB_O32, r);
        tile_regs_release();
        cb_push_back(CB_O32, A_MT);
        cb_pop_front(CB_W8, 64);
        cb_pop_front(CB_ACT, A_MT * 64);
        return;
    }

    cb_point(CB_S16, o.A + AF2_S16, 2, T16);
    cb_point(CB_PART, o.A + AF2_PART, A_MT, T32);
    cb_wait_front(CB_S16, 2);
    cb_wait_front(CB_PART, A_MT);
    cb_wait_front(CB_XRES, A_MT);
    for (uint32_t r = 0; r < A_MT; ++r) {
        load(CB_PART, r, 3); fadd(r, 3, r);
    }
    load(CB_S16, 0, 3);
    for (uint32_t r = 0; r < A_MT; ++r) fadd(r, 3, r);
    load(CB_S16, 1, 3);
    for (uint32_t r = 0; r < A_MT; ++r) fmul(r, 3, r);
    for (uint32_t r = 0; r < A_MT; ++r) {
        load(CB_XRES, r, 3); fadd(r, 3, r);
    }
    tile_regs_commit();
    cb_pop_front(CB_XRES, A_MT);
    cb_reserve_back(CB_XRES, A_MT);
    tile_regs_wait();
    for (uint32_t r = 0; r < A_MT; ++r) pack_to(r, CB_XRES, r);
    tile_regs_release();
    cb_push_back(CB_XRES, A_MT);
    cb_pop_front(CB_PART, A_MT);
    cb_pop_front(CB_S16, 2);
    cb_pop_front(CB_W8, 64);
    cb_pop_front(CB_ACT, A_MT * 64);
}

LW_HOT void run_head(const TOp& o) {
    const bool is_core0 = (o.a0 != 0);
    cb_point(CB_O16, o.A + EH_O16, A_MT, T16);
    cb_wait_front(CB_XRES, A_MT);
    cb_reserve_back(CB_O16, A_MT);
    tile_regs_acquire();
    for (uint32_t r = 0; r < A_MT; ++r) load(CB_XRES, r, r);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t r = 0; r < A_MT; ++r) pack_to(r, CB_O16, r);
    tile_regs_release();
    cb_push_back(CB_O16, A_MT);

    if (!is_core0) return;

    const uint32_t delta_bits = o.a1;
    const bool is_last = (o.a2 != 0);
    cb_point(CB_W16, o.A + EH_W, A_D, T16);
    cb_point(CB_S16, o.A + EH_S16, 1, T16);
    cb_point(CB_ACT, o.A, A_MT * A_D, T16);
    cb_wait_front(CB_W16, A_D);
    cb_wait_front(CB_S16, 1);
    cb_wait_front(CB_ACT, A_MT * A_D);
    cb_wait_front(CB_XT, A_MT);

    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_ACT, CB_W16);
    for (uint32_t r = 0; r < A_MT; ++r) {
        for (uint32_t k = 0; k < A_D; ++k) {
            mm_f<MathFidelity::HiFi4>(CB_ACT, CB_W16, r * A_D + k, k, r);
        }
    }
    load(CB_S16, 0, 3);
    for (uint32_t r = 0; r < A_MT; ++r) {
        fadd(r, 3, r);
        fscale(r, delta_bits);
        load(CB_XT, r, 4);
        fadd(r, 4, r);
    }
    tile_regs_commit();
    cb_pop_front(CB_XT, A_MT);
    cb_reserve_back(CB_XT, A_MT);
    if (is_last) {
        cb_point(CB_O32, o.A + EH_O32, A_MT, T32);
        cb_reserve_back(CB_O32, A_MT);
    }
    tile_regs_wait();
    for (uint32_t r = 0; r < A_MT; ++r) pack_to(r, CB_XT, r);
    if (is_last) {
        for (uint32_t r = 0; r < A_MT; ++r) pack_to(r, CB_O32, r);
    }
    tile_regs_release();
    cb_push_back(CB_XT, A_MT);
    if (is_last) cb_push_back(CB_O32, A_MT);
    cb_pop_front(CB_ACT, A_MT * A_D);
    cb_pop_front(CB_S16, 1);
    cb_pop_front(CB_W16, A_D);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_ACT, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_N);
    cb_wait_front(CB_ROPE, A_MT * 4);
    cb_wait_front(CB_MSK, 4);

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
}
