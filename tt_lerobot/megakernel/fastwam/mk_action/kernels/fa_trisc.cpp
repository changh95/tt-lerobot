// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (FASTWAM_ACTION_LOOP) TRISC — 3-Band Disjoint Linked Multi-Hub + 1-Hop 256B Transposed Stats
// + LoFi Exact CST_E0 Broadcast + 128-tile CB_W8 Ring!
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
#include "api/compute/transpose_dest.h"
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

#ifdef FA_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(FA_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
#ifdef FA_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(FA_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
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

template <uint32_t CT_DIM>
FW_HOT void mm_stream(uint32_t in0, uint32_t kt) {
    constexpr uint32_t K_PER_PAGE = WP_TILES / CT_DIM;
    reconfig_data_format(CB_W8, in0);
    MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(in0, CB_W8, 0, CT_DIM, 1)));
    UNPACK((llk_unpack_AB_matmul_init(in0, CB_W8, 0, CT_DIM, 1, K_PER_PAGE)));
    for (uint32_t k0 = 0; k0 < kt; k0 += K_PER_PAGE) {
        cb_wait_front(CB_W8, WP_TILES);
        for (uint32_t dk = 0; dk < K_PER_PAGE; ++dk) {
            UNPACK((llk_unpack_AB_matmul(in0, CB_W8, k0 + dk, dk * CT_DIM, CT_DIM, 1, K_PER_PAGE)));
            MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(0, CT_DIM, 1)));
        }
        cb_pop_front(CB_W8, WP_TILES);
    }
}

// HiFi2 on exact 1.0 (CST_E0, SrcB) x bf16 (CB_S16, SrcA) preserves ALL 7 bf16 mantissa bits!
ALWI void bcast_vec_init() { mm_init_f<MathFidelity::HiFi2>(CB_CONST, CB_S16); }
ALWI void bcast_vec_acc(uint32_t s16_idx, uint32_t dst) {
    mm_f<MathFidelity::HiFi2>(CB_CONST, CB_S16, CST_E0, s16_idx, dst);
}

ALWI void load_init(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
}
ALWI void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    load_init(cb);
    copy_tile(cb, tile, dst);
}
ALWI void fmul(uint32_t a, uint32_t b, uint32_t o) { mul_binary_tile_init(); mul_binary_tile(a, b, o); }
ALWI void fadd(uint32_t a, uint32_t b, uint32_t o) { add_binary_tile_init(); add_binary_tile(a, b, o); }
ALWI void fsub(uint32_t a, uint32_t b, uint32_t o) { sub_binary_tile_init(); sub_binary_tile(a, b, o); }
ALWI void fscale(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); mul_unary_tile(a, bits); }
ALWI void faddc(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); add_unary_tile(a, bits); }
ALWI void frsqrt(uint32_t a) { rsqrt_tile_init(); rsqrt_tile(a); }
ALWI void frecip(uint32_t a) { recip_tile_init(); recip_tile(a); }
ALWI void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

FW_OS void signal_brisc(uint32_t B) {
    cb_point(CB_O32, B + B_O32, 1, T32);
    cb_reserve_back(CB_O32, 1);
    cb_push_back(CB_O32, 1);
}

// Streamlined 5-tile SDPA (bfp8 K & V, HiFi2 Q@K^T and P@V, hoisted inits!)
FW_HOT void run_sdpa_5t(uint32_t B, uint32_t mask_idx, uint32_t mask_kt) {
    cb_point(CB_SC, B + B_SC, 5, T16);
    cb_point(CB_M, B + B_M, 1, T16);
    cb_point(CB_MF, B + B_MF, 1, T32);
    cb_point(CB_PF, B + B_PF, 5, T32);
    cb_point(CB_O16, B + B_O16, 4, T16);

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
    cb_pop_front(CB_Q, 4);
    cb_pop_front(CB_K, 20);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SC);
    for (uint32_t kt = 0; kt < 5; ++kt) pack_tile<true>(kt, CB_SC, kt);
    tile_regs_release();
    cb_push_back(CB_SC, 5);

    // 2) Exact row max -> CB_M -> broadcast col 0 (LoFi exact on CST_E0!) -> CB_MF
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
    cb_pop_front(CB_M, 1);
    tile_regs_wait();
    pack_to(0, CB_MF, 0);
    tile_regs_release();
    cb_push_back(CB_MF, 1);

    // 3) P_u[0..4] = exp(S[0..4] - m) -> CB_PF[0..4]
    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_PF, 5);
    tile_regs_acquire();
    load(CB_MF, 0, 7);
    load_init(CB_SC);
    for (uint32_t kt = 0; kt < 5; ++kt) copy_tile(CB_SC, kt, kt);
    sub_binary_tile_init();
    for (uint32_t kt = 0; kt < 5; ++kt) sub_binary_tile(kt, 7, kt);
    exp_tile_init<false>();
    for (uint32_t kt = 0; kt < 5; ++kt) exp_tile<false>(kt);
    tile_regs_commit();
    cb_pop_front(CB_MF, 1);
    cb_pop_front(CB_SC, 5);
    tile_regs_wait();
    pack_reconfig_data_format(CB_PF);
    for (uint32_t kt = 0; kt < 5; ++kt) pack_tile<true>(kt, CB_PF, kt);
    tile_regs_release();
    cb_push_back(CB_PF, 5);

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

    // 5) P[0..4] = P_u[0..4] * inv_l -> CB_SC[0..4]
    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_SC, 5);
    tile_regs_acquire();
    load(CB_MF, 0, 7);
    load_init(CB_PF);
    for (uint32_t kt = 0; kt < 5; ++kt) copy_tile(CB_PF, kt, kt);
    mul_binary_tile_init();
    for (uint32_t kt = 0; kt < 5; ++kt) mul_binary_tile(kt, 7, kt);
    tile_regs_commit();
    cb_pop_front(CB_MF, 1);
    cb_pop_front(CB_PF, 5);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SC);
    for (uint32_t kt = 0; kt < 5; ++kt) pack_tile<true>(kt, CB_SC, kt);
    tile_regs_release();
    cb_push_back(CB_SC, 5);

    // 6) O[0..3] = sum_kt P[kt] @ V[kt, 0..3] -> CB_O16[0..3] (ct_dim = 4 block matmul!)
    cb_wait_front(CB_SC, 5);
    cb_wait_front(CB_V, 20);
    cb_reserve_back(CB_O16, 4);
    tile_regs_acquire();
    reconfig_data_format(CB_V, CB_SC);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE>(CB_SC, CB_V, 0, 4, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SC, CB_V, 0, 4, 1, 5)));
    for (uint32_t kt = 0; kt < 5; ++kt) {
        UNPACK((llk_unpack_AB_matmul(CB_SC, CB_V, kt, kt * 4, 4, 1, 5)));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE>(0, 4, 1)));
    }
    tile_regs_commit();
    cb_pop_front(CB_V, 20);
    cb_pop_front(CB_SC, 5);
    tile_regs_wait();
    pack_reconfig_data_format(CB_O16);
    for (uint32_t d = 0; d < 4; ++d) pack_tile<true>(d, CB_O16, d);
    tile_regs_release();
    cb_push_back(CB_O16, 4);
}

// 1-SYNC FUSED Hub RMSNorm reduction for 24 full tiles (SA_Q / SA_K, HiFi2 exact on 1.0!)
FW_HOT void run_hub_rms24_full(uint32_t B) {
    cb_point(CB_STAT, B + B_H_SAQ, A_H, T32);
    cb_point(CB_O32, B + B_H_O32, 1, T32);

    cb_wait_front(CB_STAT, A_H);
    cb_reserve_back(CB_O32, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST);
    for (uint32_t h = 0; h < A_H; ++h) {
        mm_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST, h, CST_ONES, 0);
    }
    fscale(0, INV_A);
    faddc(0, NORM_EPS);
    frsqrt(0);
    tile_regs_commit();
    cb_pop_front(CB_STAT, A_H);
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_O32, 1);
}

// 1-TILE FUSED Hub RMSNorm reduction for CA_Q (1 single CST_ONES @ CB_STAT[0] + transpose_dest!)
FW_HOT void run_hub_rms24_compact(uint32_t B) {
    cb_point(CB_STAT, B + B_H_CAQ, 1, T32);
    cb_point(CB_O32, B + B_H_O32, 1, T32);

    cb_wait_front(CB_STAT, 1);
    cb_reserve_back(CB_O32, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_STAT);
    mm_f<MathFidelity::HiFi4>(CB_CONST, CB_STAT, CST_ONES, 0, 0);
    fscale(0, INV_A);
    faddc(0, NORM_EPS);
    frsqrt(0);
    transpose_dest_init<true, true>();
    transpose_dest<true, true>(0);
    tile_regs_commit();
    cb_pop_front(CB_STAT, 1);
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_O32, 1);
}

// 1-Hop 256B Transposed Stat A_NORM (ZERO extra worker DST sync: reads [x, x^2] from CB_PF[0..1]!)
FW_HOT void run_norm_trisc(uint32_t wid, uint32_t B) {
    if (wid < A_D) {
        cb_point(CB_PF, B + B_PF, 2, T32);
        cb_point(CB_S16, B + B_S16, 2, T16);
        cb_point(CB_O32, B + B_O32, 2, T32);
        cb_point(CB_MR, B + B_MR_Q, 2, T32);
        cb_point(CB_O16, B + B_O16, 1, T16);

        // 1) Row-reduce x & x^2 locally + transpose_dest -> row 0 holds all 32 row-sums (128 B each)!
        cb_wait_front(CB_PF, 2);
        cb_reserve_back(CB_O32, 2);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_PF, CB_CONST);
        mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, 0, CST_ONES, 0);
        mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, 1, CST_ONES, 1);
        transpose_dest_init<true, true>();
        transpose_dest<true, true>(0);
        transpose_dest<true, true>(1);
        tile_regs_commit();
        cb_pop_front(CB_PF, 2);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O32);
        pack_tile<true>(0, CB_O32, 0);
        pack_tile<true>(1, CB_O32, 1);
        tile_regs_release();
        cb_push_back(CB_O32, 2);

        // 2) Wait HUB0 [mu, rstd] -> normalize exact fp32 CB_XRES -> CB_O16!
        cb_wait_front(CB_S16, 2);
        cb_wait_front(CB_MR, 2);
        cb_wait_front(CB_XRES, 1);
        cb_reserve_back(CB_O16, 1);
        tile_regs_acquire();
        bcast_vec_init();
        bcast_vec_acc(0, 3);
        bcast_vec_acc(1, 4);
        load(CB_XRES, 0, 0);
        load_init(CB_MR);
        copy_tile(CB_MR, 0, 1);
        copy_tile(CB_MR, 1, 2);
        fsub(0, 1, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(0, 3, 0);
        fadd(0, 4, 0);
        tile_regs_commit();
        cb_pop_front(CB_MR, 2);
        cb_pop_front(CB_S16, 2);
        tile_regs_wait();
        pack_to(0, CB_O16, 0);
        tile_regs_release();
        cb_push_back(CB_O16, 1);
    } else if (wid == WID_HUB0) {
        // HUB0: ONLY 2 FPU MMs (CST_ONES @ CB_STAT[0..1]) + fused mu/rstd + transpose_dest in 1 DST sync!
        cb_point(CB_STAT, B + B_H_NORM, 2, T32);
        cb_point(CB_O32, B + B_H_O32, 2, T32);
        cb_wait_front(CB_STAT, 2);
        cb_reserve_back(CB_O32, 2);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_STAT);
        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_STAT, CST_ONES, 0, 0);
        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_STAT, CST_ONES, 1, 1);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_D);
        mul_unary_tile(1, INV_D);
        fmul(0, 0, 2);
        fsub(1, 2, 1);
        faddc(1, NORM_EPS);
        frsqrt(1);
        transpose_dest_init<true, true>();
        transpose_dest<true, true>(0);
        transpose_dest<true, true>(1);
        tile_regs_commit();
        cb_pop_front(CB_STAT, 2);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O32);
        pack_tile<true>(0, CB_O32, 0);
        pack_tile<true>(1, CB_O32, 1);
        tile_regs_release();
        cb_push_back(CB_O32, 2);
    }
}

FW_HOT void run_oproj_trisc(
    uint32_t wid, uint32_t max_wid, uint32_t n_peers, uint32_t k_slice,
    bool gated, bool emit_xpf, uint32_t B, uint32_t ACT_BASE) {
    if (wid >= max_wid) return;
    const uint32_t kg = wid / A_D;
    cb_point(CB_ACT, ACT_BASE, k_slice, T16);
    cb_wait_front(CB_ACT, k_slice);

    tile_regs_acquire();
    mm_stream<1>(CB_ACT, k_slice);
    if (kg > 0) {
        tile_regs_commit();
        cb_pop_front(CB_ACT, k_slice);
        cb_point(CB_O32, B + B_O32, 1, T32);
        cb_reserve_back(CB_O32, 1);
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_O32, 1);
        return;
    }

    const uint32_t s16_n = gated ? 2 : 1;
    cb_point(CB_S16, B + B_S16, s16_n, T16);
    cb_point(CB_PART, B + B_PART, n_peers, T32);
    cb_wait_front(CB_S16, s16_n);
    cb_wait_front(CB_PART, n_peers);
    cb_wait_front(CB_XRES, 1);

    bcast_vec_init();
    bcast_vec_acc(0, 0);
    if (gated) bcast_vec_acc(1, 2);
    load_init(CB_PART);
    for (uint32_t p = 0; p < n_peers; ++p) copy_tile(CB_PART, p, 3 + p);
    add_binary_tile_init();
    for (uint32_t p = 0; p < n_peers; ++p) add_binary_tile(0, 3 + p, 0);
    if (gated) fmul(0, 2, 0);
    load(CB_XRES, 0, 1);
    fadd(0, 1, 0);
    if (emit_xpf) {
        fmul(0, 0, 1);  // precompute x^2 for upcoming A_NORM at ZERO extra DST sync!
    }
    tile_regs_commit();

    // Pop CB_PART BEFORE packing CB_PF (they share B_PART == B_PF == 113152!)
    cb_pop_front(CB_PART, n_peers);
    cb_pop_front(CB_S16, s16_n);
    cb_pop_front(CB_ACT, k_slice);
    cb_pop_front(CB_XRES, 1);

    cb_point(CB_O32, B + B_O32, 1, T32);
    cb_reserve_back(CB_XRES, 1);
    if (emit_xpf) {
        cb_point(CB_PF, B + B_PF, 2, T32);
        cb_reserve_back(CB_PF, 2);
    }
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    if (emit_xpf) {
        pack_reconfig_data_format(CB_PF);
        pack_tile<true>(0, CB_PF, 0);
        pack_tile<true>(1, CB_PF, 1);
    }
    tile_regs_release();
    cb_push_back(CB_XRES, 1);
    if (emit_xpf) cb_push_back(CB_PF, 2);
    cb_push_back(CB_O32, 1);
}

FW_OS void pack_kv_chunk(uint32_t B, uint32_t n) {
    cb_point(CB_W16, B + B_W16, n, T16);
    cb_wait_front(CB_W16, n);
    cb_reserve_back(CB_KV_L1, n);
    for (uint32_t i0 = 0; i0 < n; i0 += 8) {
        const uint32_t nb = (i0 + 8 <= n) ? 8 : (n - i0);
        tile_regs_acquire();
        load_init(CB_W16);
        for (uint32_t j = 0; j < nb; ++j) copy_tile(CB_W16, i0 + j, j);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_KV_L1);
        for (uint32_t j = 0; j < nb; ++j) pack_tile<true>(j, CB_KV_L1, i0 + j);
        tile_regs_release();
    }
    cb_push_back(CB_KV_L1, n);
    cb_pop_front(CB_W16, n);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_W16, CB_W8, CB_O16);
    const uint32_t wid = get_arg_val<uint32_t>(R_WID);
    const bool is_hub0 = (wid == WID_HUB0);
    const bool is_hub1 = (wid == WID_HUB1);
    const uint32_t B = cbase(CB_BIG);
    const uint32_t XN_BASE = cbase(CB_XN);
    const uint32_t ACT_BASE = cbase(CB_ACT);

    cb_wait_front(CB_CONST, CST_N);
    cb_wait_front(CB_ROPE, 4);
    cb_wait_front(CB_MSK, 2);

    cb_wait_front(CB_CTRL, 1);
    const uint32_t num_steps = read_tile_value(CB_CTRL, 0, 0);
    uint32_t deltas[MAX_STEPS];
    for (uint32_t s = 0; s < MAX_STEPS; ++s) {
        deltas[s] = read_tile_value(CB_CTRL, 0, 1 + s);
    }
    cb_pop_front(CB_CTRL, 1);

    // Boot KV cache packing
    if (wid < 96) {
        const uint32_t grp = wid / A_H;
        const uint32_t l0 = grp * 8;
        const uint32_t l1 = (l0 + 8 < A_L) ? (l0 + 8) : A_L;
        cb_point(CB_KV_L1, B + B_KV_L1, (l1 - l0) * KV_L_TILES, T8);
        for (uint32_t l = l0; l < l1; ++l) {
            pack_kv_chunk(B, 16);
            pack_kv_chunk(B, 16);
            pack_kv_chunk(B, 20);
            pack_kv_chunk(B, 20);
        }
        signal_brisc(B);
    }

    // Spares & HUB2 have ZERO TRISC work!
    if (wid == WID_IDLE || wid == WID_HUB2) {
        cb_pop_front(CB_MSK, 2);
        cb_pop_front(CB_ROPE, 4);
        cb_pop_front(CB_CONST, CST_N);
        return;
    }

    // ================================================================
    // MAIN LOOP: num_steps x 30 ActionDiT layers!
    // ================================================================
    for (uint32_t s = 0; s < num_steps; ++s) {
        const uint32_t delta_bits = deltas[s];

        // ---- Step op 0: A_ENC ----
        if (wid < A_D) {
            if (wid == 0) {
                cb_point(CB_O16, B + B_O16, 1, T16);
                if (s == 0) {
                    cb_point(CB_MR, B + B_NOISE, 1, T32);
                    cb_wait_front(CB_MR, 1);
                    cb_reserve_back(CB_XT, 1);
                    cb_reserve_back(CB_O16, 1);
                    tile_regs_acquire();
                    load(CB_MR, 0, 0);
                    tile_regs_commit();
                    cb_pop_front(CB_MR, 1);
                    tile_regs_wait();
                    pack_to(0, CB_XT, 0);
                    pack_to(0, CB_O16, 0);
                    tile_regs_release();
                    cb_push_back(CB_XT, 1);
                    cb_push_back(CB_O16, 1);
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
            cb_point(CB_W16, B + B_W16, 1, T16);
            cb_point(CB_S16, B + B_S16, 1, T16);
            cb_point(CB_XN, XN_BASE, 1, T16);
            cb_point(CB_PF, B + B_PF, 2, T32);
            cb_point(CB_O32, B + B_O32, 1, T32);
            cb_wait_front(CB_W16, 1);
            cb_wait_front(CB_S16, 1);
            cb_wait_front(CB_XN, 1);

            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_XN, CB_W16);
            mm_f<MathFidelity::HiFi4>(CB_XN, CB_W16, 0, 0, 0);
            bcast_vec_init();
            bcast_vec_acc(0, 0);
            fmul(0, 0, 1);  // x^2 for layer 0 A_NORM(0)!
            tile_regs_commit();
            cb_pop_front(CB_XN, 1);
            cb_pop_front(CB_S16, 1);
            cb_pop_front(CB_W16, 1);
            cb_reserve_back(CB_XRES, 1);
            cb_reserve_back(CB_PF, 2);
            cb_reserve_back(CB_O32, 1);
            tile_regs_wait();
            pack_to(0, CB_XRES, 0);
            pack_reconfig_data_format(CB_PF);
            pack_tile<true>(0, CB_PF, 0);
            pack_tile<true>(1, CB_PF, 1);
            tile_regs_release();
            cb_push_back(CB_XRES, 1);
            cb_push_back(CB_PF, 2);
            cb_push_back(CB_O32, 1);
        }

        // ---- 30 ActionDiT layers ----
        for (uint32_t l = 0; l < A_L; ++l) {
            // 1. A_NORM (norm1 + mod_msa)
            run_norm_trisc(wid, B);

            // 2. A_SA_ALL: Band 0 Q (0..23), Band 1 K (32..55), Band 2 V (64..87)
            {
                const uint32_t band = wid >> 5;
                const uint32_t h = wid & 31;
                if (wid < 96 && h < A_H) {
                    const uint32_t s16_n = (band < 2) ? 8 : 4;
                    cb_point(CB_XN, XN_BASE, A_D, T16);
                    cb_point(CB_S16, B + B_S16, s16_n, T16);
                    cb_wait_front(CB_XN, A_D);
                    cb_wait_front(CB_S16, s16_n);

                    tile_regs_acquire();
                    mm_stream<4>(CB_XN, A_D);
                    bcast_vec_init();
                    for (uint32_t d = 0; d < 4; ++d) bcast_vec_acc(d, d);

                    if (band == 2) {
                        tile_regs_commit();
                        cb_pop_front(CB_S16, s16_n);
                        cb_pop_front(CB_XN, A_D);
                        cb_point(CB_O8, B + B_O16, 4, T8);
                        cb_reserve_back(CB_O8, 4);
                        tile_regs_wait();
                        pack_reconfig_data_format(CB_O8);
                        for (uint32_t d = 0; d < 4; ++d) pack_tile<true>(d, CB_O8, d);
                        tile_regs_release();
                        cb_push_back(CB_O8, 4);
                    } else {
                        // Compute sum_{d=0..3} raw[d]^2 with ONLY 1 mul_init + 1 add_init!
                        mul_binary_tile_init();
                        mul_binary_tile(0, 0, 4);
                        mul_binary_tile(1, 1, 5);
                        mul_binary_tile(2, 2, 6);
                        mul_binary_tile(3, 3, 7);
                        add_binary_tile_init();
                        add_binary_tile(4, 5, 4);
                        add_binary_tile(6, 7, 6);
                        add_binary_tile(4, 6, 4);
                        tile_regs_commit();
                        cb_pop_front(CB_XN, A_D);
                        cb_point(CB_SC, B + B_SC, 4, T16);
                        cb_point(CB_O32, B + B_O32, 1, T32);
                        cb_reserve_back(CB_SC, 4);
                        cb_reserve_back(CB_O32, 1);
                        tile_regs_wait();
                        pack_reconfig_data_format(CB_SC);
                        for (uint32_t d = 0; d < 4; ++d) pack_tile<true>(d, CB_SC, d);
                        pack_to(4, CB_O32, 0);
                        tile_regs_release();
                        cb_push_back(CB_SC, 4);
                        cb_push_back(CB_O32, 1);

                        cb_point(CB_MR, B + ((band == 0) ? B_MR_Q : B_MR_K), 1, T32);
                        cb_wait_front(CB_SC, 4);
                        cb_wait_front(CB_MR, 1);
                        const uint32_t dst_cb = (band == 1) ? CB_O8 : CB_Q;
                        if (band == 1) cb_point(CB_O8, B + B_O16, 4, T8);
                        else cb_point(CB_Q, B + B_Q, 4, T16);
                        cb_reserve_back(dst_cb, 4);

                        for (uint32_t j = 0; j < 2; ++j) {
                            tile_regs_acquire();
                            bcast_vec_init();
                            bcast_vec_acc(4 + j, 3);
                            bcast_vec_acc(4 + j + 2, 4);
                            load_init(CB_SC);
                            copy_tile(CB_SC, j, 0);
                            copy_tile(CB_SC, j + 2, 1);
                            load(CB_MR, 0, 2);
                            mul_binary_tile_init();
                            mul_binary_tile(0, 2, 0);
                            mul_binary_tile(0, 3, 0);
                            mul_binary_tile(1, 2, 1);
                            mul_binary_tile(1, 4, 1);
                            load_init(CB_ROPE);
                            copy_tile(CB_ROPE, j, 5);
                            copy_tile(CB_ROPE, 2 + j, 6);
                            mul_binary_tile_init();
                            mul_binary_tile(0, 5, 2);
                            mul_binary_tile(1, 6, 3);
                            mul_binary_tile(0, 6, 4);
                            mul_binary_tile(1, 5, 7);
                            fsub(2, 3, 2);
                            fadd(4, 7, 4);
                            tile_regs_commit();
                            if (j == 1) {
                                cb_pop_front(CB_SC, 4);
                                cb_pop_front(CB_MR, 1);
                                cb_pop_front(CB_S16, s16_n);
                            }
                            tile_regs_wait();
                            pack_reconfig_data_format(dst_cb);
                            pack_tile<true>(2, dst_cb, j);
                            pack_tile<true>(4, dst_cb, j + 2);
                            tile_regs_release();
                        }
                        cb_push_back(dst_cb, 4);

                        if (band == 0) {
                            cb_point(CB_K, B + B_K, 20, T8);
                            cb_point(CB_V, B + B_V, 20, T8);
                            run_sdpa_5t(B, 0, 3);
                        }
                    }
                } else if (is_hub0 || is_hub1) {
                    run_hub_rms24_full(B);
                }
            }

            // 3. A_O_PROJ (self_attn.o, emits [x, x^2] -> CB_PF[0..1] for norm3!)
            run_oproj_trisc(wid, 96, 2, 32, true, true, B, ACT_BASE);

            // 4. A_NORM (norm3)
            run_norm_trisc(wid, B);

            // 5. A_CA_ALL (96-core + 128B compact transposed Q_rms!)
            if (wid < 96) {
                const uint32_t d = wid / A_H;
                const uint32_t s16_n = (d == 0) ? 5 : 1;
                cb_point(CB_XN, XN_BASE, A_D, T16);
                cb_point(CB_S16, B + B_S16, s16_n, T16);
                cb_wait_front(CB_XN, A_D);
                cb_wait_front(CB_S16, s16_n);

                tile_regs_acquire();
                mm_stream<1>(CB_XN, A_D);
                bcast_vec_init();
                bcast_vec_acc(0, 0);
                fmul(0, 0, 1);
                tile_regs_commit();

                if (d > 0) {
                    cb_pop_front(CB_S16, 1);
                    cb_pop_front(CB_XN, A_D);
                    cb_point(CB_O16, B + B_O16, 1, T16);
                    cb_point(CB_O32, B + B_O32, 1, T32);
                    cb_reserve_back(CB_O16, 1);
                    cb_reserve_back(CB_O32, 1);
                    tile_regs_wait();
                    pack_to(0, CB_O16, 0);
                    pack_to(1, CB_O32, 0);
                    tile_regs_release();
                    cb_push_back(CB_O16, 1);
                    cb_push_back(CB_O32, 1);
                } else {
                    // Save raw[0] -> CB_M[0], sq[0] -> CB_PF[0] (Default fp32 for direct FPU row-reduce!)
                    cb_pop_front(CB_XN, A_D);
                    cb_point(CB_M, B + B_M, 1, T16);
                    cb_point(CB_PF, B + B_PF, 1, T32);
                    cb_reserve_back(CB_M, 1);
                    cb_reserve_back(CB_PF, 1);
                    tile_regs_wait();
                    pack_to(0, CB_M, 0);
                    pack_to(1, CB_PF, 0);
                    tile_regs_release();
                    cb_push_back(CB_M, 1);
                    cb_push_back(CB_PF, 1);

                    // Sum + row-reduce sq[0] (CB_PF) + sq[1..3] (CB_STAT) + transpose_dest -> 128 B row 0!
                    cb_point(CB_Q_PEER, B + B_Q_PEER, 3, T16);
                    cb_point(CB_STAT, B + B_CA_SQP, 3, T32);
                    cb_point(CB_O32, B + B_O32, 1, T32);
                    cb_wait_front(CB_PF, 1);
                    cb_wait_front(CB_STAT, 3);
                    cb_reserve_back(CB_O32, 1);
                    tile_regs_acquire();
                    mm_init_f<MathFidelity::HiFi4>(CB_PF, CB_CONST);
                    mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, 0, CST_ONES, 0);
                    mm_init_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST);
                    for (uint32_t j = 0; j < 3; ++j) {
                        mm_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST, j, CST_ONES, 0);
                    }
                    transpose_dest_init<true, true>();
                    transpose_dest<true, true>(0);
                    tile_regs_commit();
                    cb_pop_front(CB_PF, 1);
                    cb_pop_front(CB_STAT, 3);
                    tile_regs_wait();
                    pack_to(0, CB_O32, 0);
                    tile_regs_release();
                    cb_push_back(CB_O32, 1);

                    // Wait rstd + Q_raw[1..3] -> normalize Q[0..3] -> CB_Q[0..3]
                    cb_point(CB_MR, B + B_MR_Q, 1, T32);
                    cb_wait_front(CB_M, 1);
                    cb_wait_front(CB_Q_PEER, 3);
                    cb_wait_front(CB_MR, 1);
                    tile_regs_acquire();
                    bcast_vec_init();
                    for (uint32_t j = 0; j < 4; ++j) bcast_vec_acc(1 + j, 4 + j);
                    load(CB_M, 0, 0);
                    load_init(CB_Q_PEER);
                    copy_tile(CB_Q_PEER, 0, 1);
                    copy_tile(CB_Q_PEER, 1, 2);
                    copy_tile(CB_Q_PEER, 2, 3);
                    mul_binary_tile_init();
                    for (uint32_t j = 0; j < 4; ++j) mul_binary_tile(j, 4 + j, j);
                    load(CB_MR, 0, 4);
                    mul_binary_tile_init();
                    for (uint32_t j = 0; j < 4; ++j) mul_binary_tile(j, 4, j);
                    tile_regs_commit();
                    cb_pop_front(CB_Q_PEER, 3);
                    cb_pop_front(CB_M, 1);
                    cb_pop_front(CB_MR, 1);
                    cb_pop_front(CB_S16, 5);

                    cb_point(CB_Q, B + B_Q, 4, T16);
                    cb_reserve_back(CB_Q, 4);
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_Q);
                    for (uint32_t j = 0; j < 4; ++j) pack_tile<true>(j, CB_Q, j);
                    tile_regs_release();
                    cb_push_back(CB_Q, 4);

                    cb_point(CB_K, B + B_K, 20, T8);
                    cb_point(CB_V, B + B_V, 20, T8);
                    run_sdpa_5t(B, 1, 4);
                }
            } else if (is_hub0) {
                run_hub_rms24_compact(B);
            }

            // 6. A_O_PROJ (cross_attn.o, emits [x, x^2] -> CB_PF[0..1] for norm2!)
            run_oproj_trisc(wid, 96, 2, 32, false, true, B, ACT_BASE);

            // 7. A_NORM (norm2 + mod_mlp)
            run_norm_trisc(wid, B);

            // 8. A_FF0 (64 cores in Bands 0 & 1)
            if (wid < 64) {
                cb_point(CB_XN, XN_BASE, A_D, T16);
                cb_point(CB_S16, B + B_S16, 2, T16);
                cb_point(CB_O16, B + B_O16, 2, T16);
                cb_wait_front(CB_XN, A_D);
                cb_wait_front(CB_S16, 2);

                tile_regs_acquire();
                mm_stream<2>(CB_XN, A_D);
                bcast_vec_init();
                bcast_vec_acc(0, 0);
                bcast_vec_acc(1, 1);
                fast_gelu_init();
                fast_gelu(0);
                fast_gelu(1);
                tile_regs_commit();
                cb_pop_front(CB_S16, 2);
                cb_pop_front(CB_XN, A_D);
                cb_reserve_back(CB_O16, 2);
                tile_regs_wait();
                pack_reconfig_data_format(CB_O16);
                pack_tile<true>(0, CB_O16, 0);
                pack_tile<true>(1, CB_O16, 1);
                tile_regs_release();
                cb_push_back(CB_O16, 2);
            }

            // 9. A_FF2 (64 cores in Bands 0 & 1; emits [x, x^2] unless final layer 29!)
            run_oproj_trisc(wid, 64, 1, 64, true, (l + 1 < A_L), B, ACT_BASE);
        }  // end 30 layers

        // ---- Step op final: A_HEAD ----
        if (wid < A_D) {
            cb_point(CB_O16, B + B_O16, 1, T16);
            cb_wait_front(CB_XRES, 1);
            cb_reserve_back(CB_O16, 1);
            tile_regs_acquire();
            load(CB_XRES, 0, 0);
            tile_regs_commit();
            cb_pop_front(CB_XRES, 1);
            tile_regs_wait();
            pack_to(0, CB_O16, 0);
            tile_regs_release();
            cb_push_back(CB_O16, 1);

            if (wid == 0) {
                const bool is_last = (s + 1 == num_steps);
                cb_point(CB_W16, B + B_W16, A_D, T16);
                cb_point(CB_S16, B + B_S16, 1, T16);
                cb_point(CB_XN, XN_BASE, A_D, T16);
                cb_point(CB_O32, B + B_O32, 1, T32);
                cb_wait_front(CB_W16, A_D);
                cb_wait_front(CB_S16, 1);
                cb_wait_front(CB_XN, A_D);
                cb_wait_front(CB_XT, 1);

                tile_regs_acquire();
                mm_init_f<MathFidelity::HiFi4>(CB_XN, CB_W16);
                for (uint32_t k = 0; k < A_D; ++k) {
                    mm_f<MathFidelity::HiFi4>(CB_XN, CB_W16, k, k, 0);
                }
                bcast_vec_init();
                bcast_vec_acc(0, 0);
                fscale(0, delta_bits);
                load(CB_XT, 0, 1);
                fadd(0, 1, 0);
                tile_regs_commit();
                cb_pop_front(CB_XN, A_D);
                cb_pop_front(CB_S16, 1);
                cb_pop_front(CB_W16, A_D);
                cb_pop_front(CB_XT, 1);
                if (!is_last) cb_reserve_back(CB_XT, 1);
                cb_reserve_back(CB_O32, 1);
                tile_regs_wait();
                if (!is_last) pack_to(0, CB_XT, 0);
                if (is_last) pack_to(0, CB_O32, 0);
                tile_regs_release();
                if (!is_last) cb_push_back(CB_XT, 1);
                cb_push_back(CB_O32, 1);
            }
        }
    }  // end num_steps

    cb_pop_front(CB_MSK, 2);
    cb_pop_front(CB_ROPE, 4);
    cb_pop_front(CB_CONST, CST_N);
}
