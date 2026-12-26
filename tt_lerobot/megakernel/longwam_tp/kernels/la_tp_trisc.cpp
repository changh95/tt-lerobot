// SPDX-License-Identifier: Apache-2.0
//
// Stage 4 (LW_ACTION_LOOP_TP) TRISC — Multi-Chip TP (TP=2 & TP=4):
//   - ALWI inner compute primitives + Unified run_sdpa_1r(B, kv_mt) (< 115 KiB ELF!)
//   - 1-Sync Hub RMS-Stat Expansion via CST_E0/E1/E2 + 192 KB bf16 AllReduce Epilogue!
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
#include "la_tp_defs.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void la_gelu_fast() {
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat t0 = sfpi::dst_reg[0], t1 = sfpi::dst_reg[1];
        t0 = sfpi::setsgn(t0, 0); t1 = sfpi::setsgn(t1, 0);
        v_if(t0 > 4.25f) { t0 = 4.25f; } v_endif;
        v_if(t1 > 4.25f) { t1 = 4.25f; } v_endif;
        sfpi::vFloat q0 = t0 * -1.432145018e-05f + 3.306026920e-04f;
        sfpi::vFloat q1 = t1 * -1.432145018e-05f + 3.306026920e-04f;
        q0 = q0 * t0 + -3.156597493e-03f; q1 = q1 * t1 + -3.156597493e-03f;
        q0 = q0 * t0 + 1.561119035e-02f;  q1 = q1 * t1 + 1.561119035e-02f;
        q0 = q0 * t0 + -3.921917826e-02f; q1 = q1 * t1 + -3.921917826e-02f;
        q0 = q0 * t0 + 3.103299625e-02f;  q1 = q1 * t1 + 3.103299625e-02f;
        q0 = q0 * t0 + 4.830191657e-02f;  q1 = q1 * t1 + 4.830191657e-02f;
        q0 = q0 * t0 + 5.249063484e-03f;  q1 = q1 * t1 + 5.249063484e-03f;
        q0 = q0 * t0 + -3.992681503e-01f; q1 = q1 * t1 + -3.992681503e-01f;
        q0 = q0 * t0 + 4.999349117e-01f;  q1 = q1 * t1 + 4.999349117e-01f;
        q0 = t0 * q0; q1 = t1 * q1;
        sfpi::vFloat x0 = sfpi::dst_reg[0]; sfpi::dst_reg[0] = (x0 + sfpi::setsgn(x0, 0)) * 0.5f - q0;
        sfpi::vFloat x1 = sfpi::dst_reg[1]; sfpi::dst_reg[1] = (x1 + sfpi::setsgn(x1, 0)) * 0.5f - q1;
        sfpi::dst_reg += 2;
    }
}
inline void la_gelu_fast_init() {}
}  // namespace ckernel::sfpu
#endif

using namespace lw;
using namespace la_tp;

namespace {

constexpr uint32_t NORM_EPS = get_compile_time_arg_val(CT_EPS);
constexpr uint32_t INV_D    = get_compile_time_arg_val(CT_INV_D);
constexpr uint32_t INV_A    = get_compile_time_arg_val(CT_INV_A);

#ifdef LW_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(LW_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
constexpr MathFidelity FAST_FID =
    (MM_FID == MathFidelity::HiFi2 || MM_FID == MathFidelity::LoFi) ? MathFidelity::LoFi : MM_FID;
#ifdef LW_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(LW_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif
constexpr MathFidelity ATT_FAST =
    (ATT_FID == MathFidelity::HiFi2 || ATT_FID == MathFidelity::LoFi) ? MathFidelity::LoFi : ATT_FID;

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

template <uint32_t CT_DIM>
LW_NOINL void mm_stream_3r(uint32_t in0, uint32_t kt) {
    constexpr uint32_t K_PER_PAGE = WP_TILES / CT_DIM;
    reconfig_data_format(CB_W8, in0);
    MATH((llk_math_matmul_init<FAST_FID, MM_THROTTLE, true>(in0, CB_W8, 0, CT_DIM, A_MT)));
    UNPACK((llk_unpack_AB_matmul_init(in0, CB_W8, 0, CT_DIM, A_MT, kt)));
    for (uint32_t k0 = 0; k0 < kt; k0 += K_PER_PAGE) {
        cb_wait_front(CB_W8, WP_TILES);
        UNPACK(({
            for (uint32_t dk = 0; dk < K_PER_PAGE; ++dk)
                llk_unpack_AB_matmul(in0, CB_W8, k0 + dk, dk * CT_DIM, CT_DIM, A_MT, kt);
        }));
        MATH((llk_math_matmul<FAST_FID, MM_THROTTLE, true>(0, CT_DIM, A_MT, K_PER_PAGE)));
        cb_pop_front(CB_W8, WP_TILES);
    }
}

ALWI void mul_acc_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi4>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void mul_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}

ALWI void bcast_vec_init() { mm_init_f<MathFidelity::HiFi2>(CB_CONST, CB_S16); }
ALWI void bcast_vec_acc(uint32_t s16_idx, uint32_t dst) { mm_f<MathFidelity::HiFi2>(CB_CONST, CB_S16, CST_E0, s16_idx, dst); }
ALWI void load_init(uint32_t cb) { reconfig_data_format_srca(cb); copy_init(cb); }
ALWI void load(uint32_t cb, uint32_t tile, uint32_t dst) { load_init(cb); copy_tile(cb, tile, dst); }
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

// Unified 1-row bfp8 SDPA (KV_MIX=23 and KV_CTX=5) with ALWI hot primitives!
LW_NOINL void run_sdpa_1r(uint32_t B, uint32_t kv_mt) {
    cb_point(CB_Q, B + B_Q, 4, T16);
    cb_point(CB_K, B + B_K, kv_mt * 4u, T8);
    cb_point(CB_V, B + B_V, kv_mt * 4u, T8);
    cb_point(CB_SC, B + B_SC, kv_mt, T16);
    cb_point(CB_M, B + B_M, 1, T16);
    cb_point(CB_MF, B + B_MF, 1, T32);
    cb_point(CB_PF, B + B_PF, kv_mt, T32);

    cb_wait_front(CB_Q, 4);
    cb_wait_front(CB_K, kv_mt * 4u);
    cb_point(CB_O8, B + B_O16, 4, T8);

    cb_reserve_back(CB_SC, kv_mt);
    for (uint32_t kt0 = 0; kt0 < kv_mt; kt0 += 6u) {
        const uint32_t cnt = (kt0 + 6u <= kv_mt) ? 6u : (kv_mt - kt0);
        tile_regs_acquire();
        mm_init_f<ATT_FAST>(CB_Q, CB_K, 1);
        for (uint32_t j = 0; j < cnt; ++j)
            for (uint32_t d = 0; d < 4u; ++d) mm_f<ATT_FAST>(CB_Q, CB_K, d, (kt0 + j) * 4u + d, j);
        for (uint32_t j = 0; j < cnt; ++j) {
            const uint32_t kt = kt0 + j;
            if (kv_mt == KV_CTX) {
                if (kt == 4u) { load(CB_MSK, 3, 7); fadd(j, 7, j); }
            } else {
                if (kt == 12u)      { load(CB_MSK, 0, 7); fadd(j, 7, j); }
                else if (kt == 19u) { load(CB_MSK, 1, 7); fadd(j, 7, j); }
                else if (kt == 22u) { load(CB_MSK, 2, 7); fadd(j, 7, j); }
            }
        }
        tile_regs_commit(); tile_regs_wait();
        pack_reconfig_data_format(CB_SC);
        for (uint32_t j = 0; j < cnt; ++j) pack_tile<true>(j, CB_SC, kt0 + j);
        tile_regs_release();
    }
    cb_push_back(CB_SC, kv_mt);
    cb_pop_front(CB_Q, 4);
    cb_pop_front(CB_K, kv_mt * 4u);

    cb_wait_front(CB_SC, kv_mt); cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_SC, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(CB_SC, CB_CONST, CB_M);
    for (uint32_t kt = 0; kt < kv_mt; ++kt) reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(CB_SC, CB_CONST, kt, CST_ONES, 0);
    reduce_uninit();
    tile_regs_commit(); tile_regs_wait(); pack_to(0, CB_M, 0); tile_regs_release();
    cb_push_back(CB_M, 1);

    cb_wait_front(CB_M, 1); cb_reserve_back(CB_MF, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi2>(CB_M, CB_CONST, 1);
    mm_f<MathFidelity::HiFi2>(CB_M, CB_CONST, 0, CST_E0, 0);
    tile_regs_commit(); cb_pop_front(CB_M, 1); tile_regs_wait(); pack_to(0, CB_MF, 0); tile_regs_release();
    cb_push_back(CB_MF, 1);

    cb_wait_front(CB_MF, 1); cb_reserve_back(CB_PF, kv_mt);
    for (uint32_t kt0 = 0; kt0 < kv_mt; kt0 += 7u) {
        const uint32_t cnt = (kt0 + 7u <= kv_mt) ? 7u : (kv_mt - kt0);
        tile_regs_acquire();
        load(CB_MF, 0, 7);
        load_init(CB_SC); for (uint32_t j = 0; j < cnt; ++j) copy_tile(CB_SC, kt0 + j, j);
        sub_binary_tile_init(); for (uint32_t j = 0; j < cnt; ++j) sub_binary_tile(j, 7, j);
        exp_tile_init<true>(); for (uint32_t j = 0; j < cnt; ++j) exp_tile<true>(j);
        tile_regs_commit(); tile_regs_wait();
        pack_reconfig_data_format(CB_PF); for (uint32_t j = 0; j < cnt; ++j) pack_tile<true>(j, CB_PF, kt0 + j);
        tile_regs_release();
    }
    cb_push_back(CB_PF, kv_mt); cb_pop_front(CB_MF, 1); cb_pop_front(CB_SC, kv_mt);

    cb_wait_front(CB_PF, kv_mt); cb_reserve_back(CB_MF, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_PF, CB_CONST);
    for (uint32_t kt = 0; kt < kv_mt; ++kt) mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, kt, CST_ONES, 0);
    frecip(0);
    tile_regs_commit(); tile_regs_wait(); pack_to(0, CB_MF, 0); tile_regs_release();
    cb_push_back(CB_MF, 1);

    cb_wait_front(CB_MF, 1); cb_reserve_back(CB_SC, kv_mt);
    for (uint32_t kt0 = 0; kt0 < kv_mt; kt0 += 7u) {
        const uint32_t cnt = (kt0 + 7u <= kv_mt) ? 7u : (kv_mt - kt0);
        tile_regs_acquire();
        load(CB_MF, 0, 7);
        load_init(CB_PF); for (uint32_t j = 0; j < cnt; ++j) copy_tile(CB_PF, kt0 + j, j);
        mul_binary_tile_init(); for (uint32_t j = 0; j < cnt; ++j) mul_binary_tile(j, 7, j);
        tile_regs_commit(); tile_regs_wait();
        pack_reconfig_data_format(CB_SC); for (uint32_t j = 0; j < cnt; ++j) pack_tile<true>(j, CB_SC, kt0 + j);
        tile_regs_release();
    }
    cb_push_back(CB_SC, kv_mt); cb_pop_front(CB_MF, 1); cb_pop_front(CB_PF, kv_mt);

    cb_wait_front(CB_SC, kv_mt);
    cb_wait_front(CB_V, kv_mt * 4u);
    cb_reserve_back(CB_O8, 4);
    tile_regs_acquire();
    reconfig_data_format(CB_V, CB_SC);
    MATH((llk_math_matmul_init<ATT_FAST, MM_THROTTLE, true>(CB_SC, CB_V, 0, 4, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SC, CB_V, 0, 4, 1, kv_mt)));
    UNPACK(({
        for (uint32_t kt = 0; kt < kv_mt; ++kt) llk_unpack_AB_matmul(CB_SC, CB_V, kt, kt * 4u, 4, 1, kv_mt);
    }));
    MATH((llk_math_matmul<ATT_FAST, MM_THROTTLE, true>(0, 4, 1, kv_mt)));
    tile_regs_commit(); cb_pop_front(CB_V, kv_mt * 4u); cb_pop_front(CB_SC, kv_mt);
    tile_regs_wait();
    pack_reconfig_data_format(CB_O8); for (uint32_t d = 0; d < 4u; ++d) pack_tile<true>(d, CB_O8, d);
    tile_regs_release();
    cb_push_back(CB_O8, 4);
}

// 1-Sync Exact Full-Width Hub RMSNorm(3072) across TP chips using CST_E0/E1/E2 (ZERO 3rd BRISC round-trip!)
LW_NOINL void run_hub_rms_tp(uint32_t B, uint32_t stat_off, uint32_t stat_slot) {
    // 1. Reduce local sum_sq[0..2] across rows -> B_H_O32[0..2]
    cb_point(CB_STAT, B + stat_off, A_MT, T32);
    cb_wait_front(CB_STAT, A_MT);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_STAT);
    for (uint32_t r = 0; r < A_MT; ++r) mm_f<MathFidelity::HiFi4>(CB_CONST, CB_STAT, CST_ONES, r, r);
    tile_regs_commit(); cb_pop_front(CB_STAT, A_MT); tile_regs_wait();
    cb_point(CB_O32, B + B_H_O32, A_MT, T32);
    cb_reserve_back(CB_O32, A_MT);
    pack_reconfig_data_format(CB_O32);
    for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O32, r);
    tile_regs_release();
    cb_push_back(CB_O32, A_MT);

    // 2. Sum local (CB_PART=UnpackToDestFp32!) + remote peer sum_sq (CB_MR) -> rsqrt -> CB_PF[0] -> expand via CST_E0/E1/E2!
    cb_point(CB_PART, B + B_H_STAT_LOC, 1, T32);
    cb_point(CB_MR, B + B_H_STAT_PEER + stat_slot * (TP_SIZE - 1u) * T32, TP_SIZE - 1u, T32);
    cb_point(CB_PF, B + B_H_STAT_PF, 1, T32);
    cb_wait_front(CB_PART, 1);
    cb_wait_front(CB_MR, TP_SIZE - 1u);
    cb_reserve_back(CB_PF, 1);
    tile_regs_acquire();
    load(CB_PART, 0, 0);
    for (uint32_t p = 0; p < TP_SIZE - 1u; ++p) { load(CB_MR, p, 1); fadd(0, 1, 0); }
    fscale(0, INV_A); faddc(0, NORM_EPS); frsqrt(0);
    tile_regs_commit(); cb_pop_front(CB_PART, 1); cb_pop_front(CB_MR, TP_SIZE - 1u);
    tile_regs_wait(); pack_to(0, CB_PF, 0); tile_regs_release();
    cb_push_back(CB_PF, 1);

    cb_wait_front(CB_PF, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_PF);
    mm_f<MathFidelity::HiFi4>(CB_CONST, CB_PF, CST_E0, 0, 0);
    mm_f<MathFidelity::HiFi4>(CB_CONST, CB_PF, LA_CST_E1, 0, 1);
    mm_f<MathFidelity::HiFi4>(CB_CONST, CB_PF, LA_CST_E2, 0, 2);
    transpose_dest_init<true, true>();
    for (uint32_t r = 0; r < A_MT; ++r) transpose_dest<true, true>(r);
    tile_regs_commit(); cb_pop_front(CB_PF, 1); tile_regs_wait();
    cb_reserve_back(CB_O32, A_MT);
    pack_reconfig_data_format(CB_O32);
    for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O32, r);
    tile_regs_release();
    cb_push_back(CB_O32, A_MT);
}

LW_NOINL void run_norm_trisc(uint32_t wid, uint32_t B) {
    if (wid < A_D) {
        cb_point(CB_PF, B + B_PF, A_MT * 2, T32);
        cb_point(CB_S16, B + B_S16, 2, T16);
        cb_point(CB_O32, B + B_O32, A_MT * 2, T32);
        cb_point(CB_MR, B + B_MR_Q, A_MT * 2, T32);
        cb_point(CB_O8, B + B_O16, A_MT, T8);

        cb_wait_front(CB_PF, A_MT * 2);
        cb_reserve_back(CB_O32, A_MT * 2);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_PF, CB_CONST);
        for (uint32_t i = 0; i < A_MT * 2; ++i) mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, i, CST_ONES, i);
        transpose_dest_init<true, true>();
        for (uint32_t i = 0; i < A_MT * 2; ++i) transpose_dest<true, true>(i);
        tile_regs_commit(); cb_pop_front(CB_PF, A_MT * 2); tile_regs_wait();
        pack_reconfig_data_format(CB_O32);
        for (uint32_t i = 0; i < A_MT * 2; ++i) pack_tile<true>(i, CB_O32, i);
        tile_regs_release();
        cb_push_back(CB_O32, A_MT * 2);

        cb_wait_front(CB_S16, 2); cb_wait_front(CB_MR, A_MT * 2); cb_wait_front(CB_XRES, A_MT);
        cb_reserve_back(CB_O8, A_MT);
        tile_regs_acquire();
        bcast_vec_init(); bcast_vec_acc(0, 3); bcast_vec_acc(1, 4);
        load_init(CB_XRES); for (uint32_t r = 0; r < A_MT; ++r) copy_tile(CB_XRES, r, r);
        for (uint32_t r = 0; r < A_MT; ++r) {
            load_init(CB_MR); copy_tile(CB_MR, r, 5); copy_tile(CB_MR, A_MT + r, 6);
            fsub(r, 5, r);
            mul_binary_tile_init(); mul_binary_tile(r, 6, r); mul_binary_tile(r, 3, r);
            fadd(r, 4, r);
        }
        tile_regs_commit(); cb_pop_front(CB_MR, A_MT * 2); cb_pop_front(CB_S16, 2); tile_regs_wait();
        pack_reconfig_data_format(CB_O8);
        for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O8, r);
        tile_regs_release();
        cb_push_back(CB_O8, A_MT);
    } else if (wid == WID_HUB0) {
        cb_point(CB_STAT, B + B_H_NORM, A_MT * 2, T32);
        cb_point(CB_O32, B + B_H_O32, A_MT * 2, T32);
        cb_wait_front(CB_STAT, A_MT * 2);
        cb_reserve_back(CB_O32, A_MT * 2);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_STAT);
        for (uint32_t i = 0; i < A_MT * 2; ++i) mm_f<MathFidelity::HiFi4>(CB_CONST, CB_STAT, CST_ONES, i, i);
        binop_with_scalar_tile_init();
        for (uint32_t i = 0; i < A_MT * 2; ++i) mul_unary_tile(i, INV_D);
        for (uint32_t r = 0; r < A_MT; ++r) {
            fmul(r, r, 6); fsub(A_MT + r, 6, A_MT + r); faddc(A_MT + r, NORM_EPS); frsqrt(A_MT + r);
        }
        transpose_dest_init<true, true>();
        for (uint32_t i = 0; i < A_MT * 2; ++i) transpose_dest<true, true>(i);
        tile_regs_commit(); cb_pop_front(CB_STAT, A_MT * 2); tile_regs_wait();
        pack_reconfig_data_format(CB_O32);
        for (uint32_t i = 0; i < A_MT * 2; ++i) pack_tile<true>(i, CB_O32, i);
        tile_regs_release();
        cb_push_back(CB_O32, A_MT * 2);
    }
}

LW_NOINL void run_oproj_tp_trisc(
    uint32_t wid, uint32_t max_wid, uint32_t n_peers, uint32_t k_slice,
    bool gated, bool emit_xpf, uint32_t ar_slot, uint32_t B, uint32_t ACT_BASE, uint32_t AR_BASE) {
    if (wid >= max_wid) return;
    const uint32_t kg = wid / A_D;
    cb_point(CB_ACT8, ACT_BASE, A_MT * k_slice, T8);
    cb_wait_front(CB_ACT8, A_MT * k_slice);

    tile_regs_acquire();
    mm_stream_3r<1>(CB_ACT8, k_slice);
    if (kg > 0) {
        tile_regs_commit(); cb_pop_front(CB_ACT8, A_MT * k_slice);
        cb_point(CB_O32, B + B_O32, A_MT, T32);
        cb_reserve_back(CB_O32, A_MT);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O32);
        for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O32, r);
        tile_regs_release();
        cb_push_back(CB_O32, A_MT);
        return;
    }

    // kg == 0 (Band 0): sum local kg peers -> pack bf16 P_c[0..2] to CB_AR!
    cb_point(CB_PART, B + B_PART, n_peers * A_MT, T32);
    cb_wait_front(CB_PART, n_peers * A_MT);
    for (uint32_t p = 0; p < n_peers; ++p) {
        load_init(CB_PART);
        for (uint32_t r = 0; r < A_MT; ++r) copy_tile(CB_PART, p * A_MT + r, 3u + r);
        add_binary_tile_init();
        for (uint32_t r = 0; r < A_MT; ++r) add_binary_tile(r, 3u + r, r);
    }
    tile_regs_commit();
    cb_pop_front(CB_PART, n_peers * A_MT);
    cb_pop_front(CB_ACT8, A_MT * k_slice);

    const uint32_t ar_loc = ar_local_addr(AR_BASE);
    constexpr uint32_t AR_OUT_CB = ACT_AR_BFP8 ? CB_O8 : CB_O16;
    constexpr uint32_t AR_LOC_CB = ACT_AR_BFP8 ? CB_K : CB_W16;
    constexpr uint32_t AR_PEER_CB = ACT_AR_BFP8 ? CB_V : CB_Q_PEER;
    cb_point(AR_OUT_CB, ar_loc, A_MT, AR_TILE_B);
    cb_reserve_back(AR_OUT_CB, A_MT);
    tile_regs_wait();
    pack_reconfig_data_format(AR_OUT_CB);
    for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, AR_OUT_CB, r);
    tile_regs_release();
    cb_push_back(AR_OUT_CB, A_MT);

    // Phase C: wait local (AR_LOC_CB) + peer partials (AR_PEER_CB) -> bias + gate + XRES + x^2!
    const uint32_t s16_n = gated ? 2u : 1u;
    cb_point(CB_S16, B + B_S16, s16_n, T16);
    cb_point(AR_LOC_CB, ar_loc, A_MT, AR_TILE_B);
    cb_point(AR_PEER_CB, ar_peer_addr(AR_BASE, ar_slot), (TP_SIZE - 1u) * A_MT, AR_TILE_B);
    cb_wait_front(CB_S16, s16_n);
    cb_wait_front(AR_LOC_CB, A_MT);
    cb_wait_front(AR_PEER_CB, (TP_SIZE - 1u) * A_MT);
    cb_wait_front(CB_XRES, A_MT);

    tile_regs_acquire();
    load_init(AR_LOC_CB);
    for (uint32_t r = 0; r < A_MT; ++r) copy_tile(AR_LOC_CB, r, r);
    for (uint32_t p = 0; p < TP_SIZE - 1u; ++p) {
        load_init(AR_PEER_CB);
        for (uint32_t r = 0; r < A_MT; ++r) copy_tile(AR_PEER_CB, p * A_MT + r, 3u + r);
        add_binary_tile_init();
        for (uint32_t r = 0; r < A_MT; ++r) add_binary_tile(r, 3u + r, r);
    }
    bcast_vec_init(); bcast_vec_acc(0, 6);
    if (gated) bcast_vec_acc(1, 7);
    add_binary_tile_init(); for (uint32_t r = 0; r < A_MT; ++r) add_binary_tile(r, 6, r);
    if (gated) { mul_binary_tile_init(); for (uint32_t r = 0; r < A_MT; ++r) mul_binary_tile(r, 7, r); }
    load_init(CB_XRES); for (uint32_t r = 0; r < A_MT; ++r) copy_tile(CB_XRES, r, 3u + r);
    add_binary_tile_init(); for (uint32_t r = 0; r < A_MT; ++r) add_binary_tile(r, 3u + r, r);
    if (emit_xpf) { mul_binary_tile_init(); for (uint32_t r = 0; r < A_MT; ++r) mul_binary_tile(r, r, 3u + r); }
    tile_regs_commit();

    cb_pop_front(AR_PEER_CB, (TP_SIZE - 1u) * A_MT);
    cb_pop_front(AR_LOC_CB, A_MT);
    cb_pop_front(CB_S16, s16_n);
    cb_pop_front(CB_XRES, A_MT);

    cb_point(CB_O32, B + B_O32, 1, T32);
    cb_reserve_back(CB_XRES, A_MT);
    if (emit_xpf) { cb_point(CB_PF, B + B_PF, A_MT * 2, T32); cb_reserve_back(CB_PF, A_MT * 2); }
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    pack_reconfig_data_format(CB_XRES); for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_XRES, r);
    if (emit_xpf) {
        pack_reconfig_data_format(CB_PF); for (uint32_t i = 0; i < A_MT * 2; ++i) pack_tile<true>(i, CB_PF, i);
    }
    tile_regs_release();
    cb_push_back(CB_XRES, A_MT);
    if (emit_xpf) cb_push_back(CB_PF, A_MT * 2);
    cb_push_back(CB_O32, 1);
}

LW_NOINL void run_sa_all_trisc(uint32_t wid, uint32_t stat_slot, uint32_t B, uint32_t ACT_BASE) {
    if (wid == WID_HUB0 || wid == WID_HUB1) {
        run_hub_rms_tp(B, B_H_SAQ, stat_slot);
        return;
    }
    const uint32_t band = wid >> 5, loc = wid & 31u;
    if (wid >= 96u || loc >= A_H) return;
    const uint32_t sub = loc / H_TP;
    const uint32_t s16_n = (band < 2u && sub == 0u) ? (D_PC + 4u) : D_PC;

    cb_point(CB_ACT8, ACT_BASE, A_MT * A_D, T8);
    cb_point(CB_S16, B + B_S16, s16_n, T16);
    cb_wait_front(CB_ACT8, A_MT * A_D);
    cb_wait_front(CB_S16, s16_n);

    tile_regs_acquire();
    mm_stream_3r<D_PC>(CB_ACT8, A_D);
    bcast_vec_init();
    for (uint32_t d = 0; d < D_PC; ++d) bcast_vec_acc(d, 6u + d);
    add_binary_tile_init();
    for (uint32_t r = 0; r < A_MT; ++r)
        for (uint32_t d = 0; d < D_PC; ++d) add_binary_tile(r * D_PC + d, 6u + d, r * D_PC + d);
    tile_regs_commit();
    cb_pop_front(CB_ACT8, A_MT * A_D);

    if (band == 2u) {
        cb_pop_front(CB_S16, D_PC);
        cb_point(CB_O8, B + B_O16, A_MT * D_PC, T8);
        cb_reserve_back(CB_O8, A_MT * D_PC);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O8);
        for (uint32_t i = 0; i < A_MT * D_PC; ++i) pack_tile<true>(i, CB_O8, i);
        tile_regs_release();
        cb_push_back(CB_O8, A_MT * D_PC);
        if (sub == 0u) run_sdpa_1r(B, KV_MIX);
        return;
    }

    cb_point(CB_SC, B + B_SC, A_MT * D_PC, T16);
    cb_reserve_back(CB_SC, A_MT * D_PC);
    if (sub > 0u) {
        cb_point(CB_O16, B + B_O16, A_MT * D_PC, T16);
        cb_reserve_back(CB_O16, A_MT * D_PC);
    }
    tile_regs_wait();
    pack_reconfig_data_format(CB_SC);
    for (uint32_t i = 0; i < A_MT * D_PC; ++i) pack_tile<true>(i, CB_SC, i);
    if (sub > 0u) {
        pack_reconfig_data_format(CB_O16);
        for (uint32_t i = 0; i < A_MT * D_PC; ++i) pack_tile<true>(i, CB_O16, i);
    }
    tile_regs_release();
    cb_push_back(CB_SC, A_MT * D_PC);
    if (sub > 0u) cb_push_back(CB_O16, A_MT * D_PC);

    cb_wait_front(CB_SC, A_MT * D_PC);
    cb_point(CB_PF, B + B_PF, A_MT, T32);
    cb_reserve_back(CB_PF, A_MT);
    tile_regs_acquire();
    mul_acc_init(CB_SC, CB_SC);
    for (uint32_t r = 0; r < A_MT; ++r)
        for (uint32_t d = 0; d < D_PC; ++d) mul_acc(CB_SC, CB_SC, r * D_PC + d, r * D_PC + d, r);
    tile_regs_commit();
    if (sub > 0u) cb_pop_front(CB_SC, A_MT * D_PC);
    tile_regs_wait();
    pack_reconfig_data_format(CB_PF); for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_PF, r);
    tile_regs_release();
    cb_push_back(CB_PF, A_MT);

    cb_wait_front(CB_PF, A_MT);
    cb_point(CB_O32, B + B_O32, A_MT, T32);
    cb_reserve_back(CB_O32, A_MT);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_PF, CB_CONST);
    for (uint32_t r = 0; r < A_MT; ++r) mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, r, CST_ONES, r);
    transpose_dest_init<true, true>();
    for (uint32_t r = 0; r < A_MT; ++r) transpose_dest<true, true>(r);
    tile_regs_commit(); cb_pop_front(CB_PF, A_MT); tile_regs_wait();
    pack_reconfig_data_format(CB_O32); for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O32, r);
    tile_regs_release();
    cb_push_back(CB_O32, A_MT);

    if (sub > 0u) { cb_pop_front(CB_S16, D_PC); return; }

    cb_point(CB_Q_PEER, B + B_Q_PEER, (S_H - 1u) * A_MT * D_PC, T16);
    cb_point(CB_MR, B + ((band == 0u) ? B_MR_Q : B_MR_K), A_MT, T32);
    cb_wait_front(CB_Q_PEER, (S_H - 1u) * A_MT * D_PC);
    cb_wait_front(CB_MR, A_MT);

    if (band == 1u) {
        cb_point(CB_O8, B + B_K + KV_VID * 4u * T8, A_MT * 4u, T8);
        cb_reserve_back(CB_O8, A_MT * 4u);
    } else {
        cb_point(CB_Q, B + B_Q, 4, T16); cb_point(CB_O16, B + B_O16, 8, T16);
        cb_reserve_back(CB_Q, 4); cb_reserve_back(CB_O16, 8);
    }

    for (uint32_t r = 0; r < A_MT; ++r) {
        const uint32_t rb = r * 4u;
        for (uint32_t j = 0; j < 2u; ++j) {
            tile_regs_acquire();
            bcast_vec_init(); bcast_vec_acc(D_PC + j, 3); bcast_vec_acc(D_PC + j + 2u, 4);
            if constexpr (TP_SIZE == 2u) {
                load(CB_SC, r * 2u + j, 0);
                load(CB_Q_PEER, r * 2u + j, 1);
            } else {
                if (j == 0u) load(CB_SC, r, 0); else load(CB_Q_PEER, r, 0);
                load(CB_Q_PEER, (j + 1u) * A_MT + r, 1);
            }
            load(CB_MR, r, 2);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0); mul_binary_tile(0, 3, 0);
            mul_binary_tile(1, 2, 1); mul_binary_tile(1, 4, 1);
            load_init(CB_ROPE); copy_tile(CB_ROPE, rb + j, 5); copy_tile(CB_ROPE, rb + 2u + j, 6);
            mul_binary_tile_init();
            mul_binary_tile(0, 5, 2); mul_binary_tile(1, 6, 3);
            mul_binary_tile(0, 6, 4); mul_binary_tile(1, 5, 7);
            fsub(2, 3, 2); fadd(4, 7, 4);
            tile_regs_commit();
            if (r + 1u == A_MT && j == 1u) {
                cb_pop_front(CB_SC, A_MT * D_PC); cb_pop_front(CB_Q_PEER, (S_H - 1u) * A_MT * D_PC);
                cb_pop_front(CB_MR, A_MT); cb_pop_front(CB_S16, s16_n);
            }
            tile_regs_wait();
            if (band == 1u) {
                pack_reconfig_data_format(CB_O8);
                pack_tile<true>(2, CB_O8, rb + j); pack_tile<true>(4, CB_O8, rb + j + 2u);
            } else if (r == 0u) {
                pack_reconfig_data_format(CB_Q);
                pack_tile<true>(2, CB_Q, j); pack_tile<true>(4, CB_Q, j + 2u);
            } else {
                pack_reconfig_data_format(CB_O16);
                pack_tile<true>(2, CB_O16, (r - 1u) * 4u + j); pack_tile<true>(4, CB_O16, (r - 1u) * 4u + j + 2u);
            }
            tile_regs_release();
        }
    }
    if (band == 1u) cb_push_back(CB_O8, A_MT * 4u);
    else { cb_push_back(CB_Q, 4); cb_push_back(CB_O16, 8); }

    run_sdpa_1r(B, KV_MIX);
}

LW_NOINL void run_ca_all_trisc(uint32_t wid, uint32_t stat_slot, uint32_t B, uint32_t ACT_BASE) {
    if (wid == WID_HUB0) { run_hub_rms_tp(B, B_H_CAQ, stat_slot); return; }
    if (wid >= 96u) return;

    if (wid < ATT_TP) {
        const uint32_t d = wid / H_TP;
        const uint32_t s16_n = (d == 0u) ? 5u : 1u;
        cb_point(CB_ACT8, ACT_BASE, A_MT * A_D, T8);
        cb_point(CB_S16, B + B_S16, s16_n, T16);
        cb_wait_front(CB_ACT8, A_MT * A_D); cb_wait_front(CB_S16, s16_n);

        tile_regs_acquire();
        mm_stream_3r<1>(CB_ACT8, A_D);
        bcast_vec_init(); bcast_vec_acc(0, 6);
        add_binary_tile_init(); for (uint32_t r = 0; r < A_MT; ++r) add_binary_tile(r, 6, r);
        mul_binary_tile_init(); for (uint32_t r = 0; r < A_MT; ++r) mul_binary_tile(r, r, 3u + r);
        tile_regs_commit();

        if (d > 0u) {
            cb_pop_front(CB_S16, 1); cb_pop_front(CB_ACT8, A_MT * A_D);
            cb_point(CB_O16, B + B_O16, A_MT, T16); cb_point(CB_O32, B + B_O32, A_MT, T32);
            cb_reserve_back(CB_O16, A_MT); cb_reserve_back(CB_O32, A_MT);
            tile_regs_wait();
            pack_reconfig_data_format(CB_O16); for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O16, r);
            pack_reconfig_data_format(CB_O32); for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(3u + r, CB_O32, r);
            tile_regs_release();
            cb_push_back(CB_O16, A_MT); cb_push_back(CB_O32, A_MT);
        } else {
            cb_pop_front(CB_ACT8, A_MT * A_D);
            cb_point(CB_SC, B + B_SC, A_MT, T16); cb_point(CB_PF, B + B_PF, A_MT, T32);
            cb_reserve_back(CB_SC, A_MT); cb_reserve_back(CB_PF, A_MT);
            tile_regs_wait();
            pack_reconfig_data_format(CB_SC); for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_SC, r);
            pack_reconfig_data_format(CB_PF); for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(3u + r, CB_PF, r);
            tile_regs_release();
            cb_push_back(CB_SC, A_MT); cb_push_back(CB_PF, A_MT);

            cb_point(CB_Q_PEER, B + B_Q_PEER, 3u * A_MT, T16);
            cb_point(CB_STAT, B + B_CA_SQP, 3u * A_MT, T32);
            cb_point(CB_O32, B + B_O32, A_MT, T32);
            cb_wait_front(CB_PF, A_MT); cb_wait_front(CB_STAT, 3u * A_MT);
            cb_reserve_back(CB_O32, A_MT);
            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_PF, CB_CONST);
            for (uint32_t r = 0; r < A_MT; ++r) mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, r, CST_ONES, r);
            mm_init_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST);
            for (uint32_t p = 0; p < 3u; ++p)
                for (uint32_t r = 0; r < A_MT; ++r) mm_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST, p * A_MT + r, CST_ONES, r);
            transpose_dest_init<true, true>();
            for (uint32_t r = 0; r < A_MT; ++r) transpose_dest<true, true>(r);
            tile_regs_commit(); cb_pop_front(CB_PF, A_MT); cb_pop_front(CB_STAT, 3u * A_MT);
            tile_regs_wait();
            pack_reconfig_data_format(CB_O32); for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O32, r);
            tile_regs_release();
            cb_push_back(CB_O32, A_MT);

            cb_point(CB_MR, B + B_MR_Q, A_MT, T32);
            cb_wait_front(CB_SC, A_MT); cb_wait_front(CB_Q_PEER, 3u * A_MT); cb_wait_front(CB_MR, A_MT);
            cb_point(CB_Q, B + B_Q, 4, T16); cb_point(CB_O16, B + B_O16, 8, T16);
            cb_reserve_back(CB_Q, 4); cb_reserve_back(CB_O16, 8);
            for (uint32_t r = 0; r < A_MT; ++r) {
                tile_regs_acquire();
                bcast_vec_init(); for (uint32_t j = 0; j < 4u; ++j) bcast_vec_acc(1u + j, 4u + j);
                load(CB_SC, r, 0);
                load_init(CB_Q_PEER);
                copy_tile(CB_Q_PEER, 0u * A_MT + r, 1);
                copy_tile(CB_Q_PEER, 1u * A_MT + r, 2);
                copy_tile(CB_Q_PEER, 2u * A_MT + r, 3);
                mul_binary_tile_init(); for (uint32_t j = 0; j < 4u; ++j) mul_binary_tile(j, 4u + j, j);
                load(CB_MR, r, 4);
                mul_binary_tile_init(); for (uint32_t j = 0; j < 4u; ++j) mul_binary_tile(j, 4, j);
                tile_regs_commit();
                if (r + 1u == A_MT) {
                    cb_pop_front(CB_Q_PEER, 3u * A_MT); cb_pop_front(CB_SC, A_MT);
                    cb_pop_front(CB_MR, A_MT); cb_pop_front(CB_S16, 5);
                }
                tile_regs_wait();
                if (r == 0u) {
                    pack_reconfig_data_format(CB_Q); for (uint32_t j = 0; j < 4u; ++j) pack_tile<true>(j, CB_Q, j);
                } else {
                    pack_reconfig_data_format(CB_O16);
                    for (uint32_t j = 0; j < 4u; ++j) pack_tile<true>(j, CB_O16, (r - 1u) * 4u + j);
                }
                tile_regs_release();
            }
            cb_push_back(CB_Q, 4); cb_push_back(CB_O16, 8);
            run_sdpa_1r(B, KV_CTX);
        }
    }
    const uint32_t band = wid >> 5, hs = wid & 31u;
    if ((band == 1u || band == 2u) && hs < H_TP) run_sdpa_1r(B, KV_CTX);
}

LW_OS void run_enc_trisc(uint32_t wid, uint32_t s, uint32_t B, uint32_t ACT_BASE) {
    if (wid >= A_D) return;
    if (wid == 0u) {
        cb_point(CB_O16, B + B_O16, A_MT, T16);
        if (s == 0u) {
            cb_point(CB_MR, B + B_NOISE, A_MT, T32);
            cb_wait_front(CB_MR, A_MT);
            cb_reserve_back(CB_XT, A_MT); cb_reserve_back(CB_O16, A_MT);
            tile_regs_acquire();
            load_init(CB_MR); for (uint32_t r = 0; r < A_MT; ++r) copy_tile(CB_MR, r, r);
            tile_regs_commit(); cb_pop_front(CB_MR, A_MT); tile_regs_wait();
            pack_reconfig_data_format(CB_XT); for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_XT, r);
            pack_reconfig_data_format(CB_O16); for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O16, r);
            tile_regs_release();
            cb_push_back(CB_XT, A_MT); cb_push_back(CB_O16, A_MT);
        } else {
            cb_wait_front(CB_XT, A_MT); cb_reserve_back(CB_O16, A_MT);
            tile_regs_acquire();
            load_init(CB_XT); for (uint32_t r = 0; r < A_MT; ++r) copy_tile(CB_XT, r, r);
            tile_regs_commit(); tile_regs_wait();
            pack_reconfig_data_format(CB_O16); for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O16, r);
            tile_regs_release();
            cb_push_back(CB_O16, A_MT);
        }
    }
    cb_point(CB_W16, B + B_W16, 1, T16); cb_point(CB_S16, B + B_S16, 1, T16);
    cb_point(CB_ACT, ACT_BASE, A_MT, T16); cb_point(CB_PF, B + B_PF, A_MT * 2, T32);
    cb_point(CB_O32, B + B_O32, 1, T32);
    cb_wait_front(CB_W16, 1); cb_wait_front(CB_S16, 1); cb_wait_front(CB_ACT, A_MT);

    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_ACT, CB_W16);
    for (uint32_t r = 0; r < A_MT; ++r) mm_f<MathFidelity::HiFi4>(CB_ACT, CB_W16, r, 0, r);
    bcast_vec_init(); bcast_vec_acc(0, 6);
    add_binary_tile_init(); for (uint32_t r = 0; r < A_MT; ++r) add_binary_tile(r, 6, r);
    mul_binary_tile_init(); for (uint32_t r = 0; r < A_MT; ++r) mul_binary_tile(r, r, 3u + r);
    tile_regs_commit();
    cb_pop_front(CB_ACT, A_MT); cb_pop_front(CB_S16, 1); cb_pop_front(CB_W16, 1);
    cb_reserve_back(CB_XRES, A_MT); cb_reserve_back(CB_PF, A_MT * 2); cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    pack_reconfig_data_format(CB_XRES); for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_XRES, r);
    pack_reconfig_data_format(CB_PF); for (uint32_t i = 0; i < A_MT * 2; ++i) pack_tile<true>(i, CB_PF, i);
    tile_regs_release();
    cb_push_back(CB_XRES, A_MT); cb_push_back(CB_PF, A_MT * 2); cb_push_back(CB_O32, 1);
}

LW_OS void run_head_trisc(uint32_t wid, bool is_last, uint32_t delta_bits, uint32_t B, uint32_t ACT_BASE) {
    if (wid >= A_D) return;
    cb_point(CB_O16, B + B_O16, A_MT, T16);
    cb_wait_front(CB_XRES, A_MT); cb_reserve_back(CB_O16, A_MT);
    tile_regs_acquire();
    load_init(CB_XRES); for (uint32_t r = 0; r < A_MT; ++r) copy_tile(CB_XRES, r, r);
    tile_regs_commit(); cb_pop_front(CB_XRES, A_MT); tile_regs_wait();
    pack_reconfig_data_format(CB_O16); for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O16, r);
    tile_regs_release();
    cb_push_back(CB_O16, A_MT);

    if (wid != 0u) return;
    cb_point(CB_W16, B + B_W16, A_D, T16); cb_point(CB_S16, B + B_S16, 1, T16);
    cb_point(CB_ACT, ACT_BASE, A_MT * A_D, T16); cb_point(CB_O32, B + B_O32, A_MT, T32);
    cb_wait_front(CB_W16, A_D); cb_wait_front(CB_S16, 1); cb_wait_front(CB_ACT, A_MT * A_D); cb_wait_front(CB_XT, A_MT);

    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_ACT, CB_W16);
    for (uint32_t r = 0; r < A_MT; ++r)
        for (uint32_t k = 0; k < A_D; ++k) mm_f<MathFidelity::HiFi4>(CB_ACT, CB_W16, r * A_D + k, k, r);
    bcast_vec_init(); bcast_vec_acc(0, 6);
    add_binary_tile_init(); for (uint32_t r = 0; r < A_MT; ++r) add_binary_tile(r, 6, r);
    binop_with_scalar_tile_init(); for (uint32_t r = 0; r < A_MT; ++r) mul_unary_tile(r, delta_bits);
    load_init(CB_XT); for (uint32_t r = 0; r < A_MT; ++r) copy_tile(CB_XT, r, 3u + r);
    add_binary_tile_init(); for (uint32_t r = 0; r < A_MT; ++r) add_binary_tile(r, 3u + r, r);
    tile_regs_commit();
    cb_pop_front(CB_ACT, A_MT * A_D); cb_pop_front(CB_S16, 1); cb_pop_front(CB_W16, A_D); cb_pop_front(CB_XT, A_MT);
    if (!is_last) cb_reserve_back(CB_XT, A_MT);
    cb_reserve_back(CB_O32, A_MT);
    tile_regs_wait();
    if (!is_last) { pack_reconfig_data_format(CB_XT); for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_XT, r); }
    else          { pack_reconfig_data_format(CB_O32); for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O32, r); }
    tile_regs_release();
    if (!is_last) cb_push_back(CB_XT, A_MT);
    cb_push_back(CB_O32, A_MT);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_W16, CB_W8, CB_O16);
    const uint32_t wid = get_arg_val<uint32_t>(R_WID);
    const uint32_t B = cbase(CB_BIG);
    const uint32_t ACT_BASE = cbase(CB_ACT);
    const uint32_t AR_BASE = cbase(CB_AR);

    cb_wait_front(CB_CONST, LA_CST_N);
    cb_wait_front(CB_ROPE, A_MT * 4u);
    cb_wait_front(CB_MSK, 4);

    cb_wait_front(CB_CTRL, 1);
    const uint32_t num_steps = read_tile_value(CB_CTRL, 0, 0);
    uint32_t deltas[MAX_STEPS];
    for (uint32_t s = 0; s < MAX_STEPS; ++s) deltas[s] = read_tile_value(CB_CTRL, 0, 1u + s);
    cb_pop_front(CB_CTRL, 1);

    if (wid >= WID_HUB2) {
        cb_pop_front(CB_MSK, 4);
        cb_pop_front(CB_ROPE, A_MT * 4u);
        cb_pop_front(CB_CONST, LA_CST_N);
        return;
    }

    uint32_t ar_seq = 0u, stat_seq = 0u;
    for (uint32_t s = 0; s < num_steps; ++s) {
        run_enc_trisc(wid, s, B, ACT_BASE);

        for (uint32_t l = 0; l < A_L; ++l) {
            run_norm_trisc(wid, B);

            if (wid == WID_HUB0 || wid == WID_HUB1) ++stat_seq;
            run_sa_all_trisc(wid, stat_seq & 1u, B, ACT_BASE);

            ++ar_seq;
            run_oproj_tp_trisc(wid, 96u, 2u, K_SLICE_O, true, true, ar_seq & 1u, B, ACT_BASE, AR_BASE);

            run_norm_trisc(wid, B);

            if (wid == WID_HUB0) ++stat_seq;
            run_ca_all_trisc(wid, stat_seq & 1u, B, ACT_BASE);

            ++ar_seq;
            run_oproj_tp_trisc(wid, 96u, 2u, K_SLICE_O, false, true, ar_seq & 1u, B, ACT_BASE, AR_BASE);

            run_norm_trisc(wid, B);

            if (wid < F_TP) {
                cb_point(CB_ACT8, ACT_BASE, A_MT * A_D, T8);
                cb_point(CB_S16, B + B_S16, 1, T16);
                cb_point(CB_O8, B + B_O16, A_MT, T8);
                cb_wait_front(CB_ACT8, A_MT * A_D); cb_wait_front(CB_S16, 1);
                tile_regs_acquire();
                mm_stream_3r<1>(CB_ACT8, A_D);
                bcast_vec_init(); bcast_vec_acc(0, 6);
                add_binary_tile_init(); for (uint32_t r = 0; r < A_MT; ++r) add_binary_tile(r, 6, r);
                fast_gelu_init(); for (uint32_t r = 0; r < A_MT; ++r) fast_gelu(r);
                tile_regs_commit();
                cb_pop_front(CB_S16, 1); cb_pop_front(CB_ACT8, A_MT * A_D);
                cb_reserve_back(CB_O8, A_MT);
                tile_regs_wait();
                pack_reconfig_data_format(CB_O8); for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O8, r);
                tile_regs_release();
                cb_push_back(CB_O8, A_MT);
            }

            ++ar_seq;
            run_oproj_tp_trisc(wid, 64u, 1u, K_SLICE_F, true, (l + 1u < A_L), ar_seq & 1u, B, ACT_BASE, AR_BASE);
        }

        run_head_trisc(wid, (s + 1u == num_steps), deltas[s], B, ACT_BASE);
    }

    cb_pop_front(CB_MSK, 4);
    cb_pop_front(CB_ROPE, A_MT * 4u);
    cb_pop_front(CB_CONST, LA_CST_N);
}
