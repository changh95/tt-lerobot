// SPDX-License-Identifier: Apache-2.0
//
// Stage 4 (LW_ACTION_LOOP) TRISC — Zero-Barrier 3-Band Multi-Hub + rt_dim=3 Streaming CB_W8
// + 1-Hop Transposed Stats + 72-Core 23-Tile bfp8 Self-Attn + 96-Core Cross-Attn!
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

// 3-row x CT_DIM streaming matmul from CB_W8 (WP_TILES=16) @ FAST_FID + ROW_MOP k_steps!
// Result in DST[0 .. 3*CT_DIM - 1] in row-major order: DST[r * CT_DIM + c]!
template <uint32_t CT_DIM>
LW_NOINL void mm_stream_3r(uint32_t in0, uint32_t kt) {
    constexpr uint32_t K_PER_PAGE = WP_TILES / CT_DIM;
    reconfig_data_format(CB_W8, in0);
    MATH((llk_math_matmul_init<FAST_FID, MM_THROTTLE, true>(in0, CB_W8, 0, CT_DIM, A_MT)));
    UNPACK((llk_unpack_AB_matmul_init(in0, CB_W8, 0, CT_DIM, A_MT, kt)));
    for (uint32_t k0 = 0; k0 < kt; k0 += K_PER_PAGE) {
        cb_wait_front(CB_W8, WP_TILES);
        UNPACK(({
            for (uint32_t dk = 0; dk < K_PER_PAGE; ++dk) {
                llk_unpack_AB_matmul(in0, CB_W8, k0 + dk, dk * CT_DIM, CT_DIM, A_MT, kt);
            }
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

// HiFi2 on exact 1.0 (CST_E0) x bf16 (CB_S16) preserves all 7 bf16 mantissa bits!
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

// 1-row 23-tile bfp8 Mixed Self-Attn SDPA (72 parallel cores: Band 0=r0, Band 1=r1, Band 2=r2 -> bfp8 CB_O8!)
LW_NOINL void run_sdpa_1r_23t(uint32_t B) {
    cb_point(CB_Q, B + B_Q, 4, T16);
    cb_point(CB_K, B + B_K, KV_MIX * 4, T8);
    cb_point(CB_V, B + B_V, KV_MIX * 4, T8);
    cb_point(CB_SC, B + B_SC, KV_MIX, T16);
    cb_point(CB_M, B + B_M, 1, T16);
    cb_point(CB_MF, B + B_MF, 1, T32);
    cb_point(CB_PF, B + B_PF, KV_MIX, T32);

    cb_wait_front(CB_Q, 4);
    cb_wait_front(CB_K, KV_MIX * 4);
    // Point CB_O8 AFTER CB_K arrives (guarantees Band 0 BRISC already popped Q[r=1..2] from B_O16!)
    cb_point(CB_O8, B + B_O16, 4, T8);

    // 1) Scores in 6-tile batches (4 syncs total!) + padding masks at kt=12, 19, 22
    cb_reserve_back(CB_SC, KV_MIX);
    for (uint32_t kt0 = 0; kt0 < KV_MIX; kt0 += 6) {
        const uint32_t cnt = (kt0 + 6 <= KV_MIX) ? 6 : (KV_MIX - kt0);
        tile_regs_acquire();
        mm_init_f<ATT_FAST>(CB_Q, CB_K, 1);
        for (uint32_t j = 0; j < cnt; ++j) {
            const uint32_t kt = kt0 + j;
            for (uint32_t d = 0; d < 4; ++d) mm_f<ATT_FAST>(CB_Q, CB_K, d, kt * 4 + d, j);
        }
        for (uint32_t j = 0; j < cnt; ++j) {
            const uint32_t kt = kt0 + j;
            if (kt == 12) { load(CB_MSK, 0, 7); fadd(j, 7, j); }
            else if (kt == 19) { load(CB_MSK, 1, 7); fadd(j, 7, j); }
            else if (kt == 22) { load(CB_MSK, 2, 7); fadd(j, 7, j); }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_SC);
        for (uint32_t j = 0; j < cnt; ++j) pack_tile<true>(j, CB_SC, kt0 + j);
        tile_regs_release();
    }
    cb_push_back(CB_SC, KV_MIX);
    cb_pop_front(CB_Q, 4);
    cb_pop_front(CB_K, KV_MIX * 4);

    // 2) Exact row max -> broadcast col 0 -> CB_MF
    cb_wait_front(CB_SC, KV_MIX);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_SC, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(CB_SC, CB_CONST, CB_M);
    for (uint32_t kt = 0; kt < KV_MIX; ++kt) {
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
    mm_init_f<MathFidelity::HiFi2>(CB_M, CB_CONST, 1);
    mm_f<MathFidelity::HiFi2>(CB_M, CB_CONST, 0, CST_E0, 0);
    tile_regs_commit();
    cb_pop_front(CB_M, 1);
    tile_regs_wait();
    pack_to(0, CB_MF, 0);
    tile_regs_release();
    cb_push_back(CB_MF, 1);

    // 3) P_u = exp(S - m) in 7-tile hoisted batches (4 syncs!)
    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_PF, KV_MIX);
    for (uint32_t kt0 = 0; kt0 < KV_MIX; kt0 += 7) {
        const uint32_t cnt = (kt0 + 7 <= KV_MIX) ? 7 : (KV_MIX - kt0);
        tile_regs_acquire();
        load(CB_MF, 0, 7);
        load_init(CB_SC);
        for (uint32_t j = 0; j < cnt; ++j) copy_tile(CB_SC, kt0 + j, j);
        sub_binary_tile_init();
        for (uint32_t j = 0; j < cnt; ++j) sub_binary_tile(j, 7, j);
        exp_tile_init<true>();
        for (uint32_t j = 0; j < cnt; ++j) exp_tile<true>(j);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_PF);
        for (uint32_t j = 0; j < cnt; ++j) pack_tile<true>(j, CB_PF, kt0 + j);
        tile_regs_release();
    }
    cb_push_back(CB_PF, KV_MIX);
    cb_pop_front(CB_MF, 1);
    cb_pop_front(CB_SC, KV_MIX);

    // 4) inv_l = recip(sum_kt P_u @ CST_ONES)
    cb_wait_front(CB_PF, KV_MIX);
    cb_reserve_back(CB_MF, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_PF, CB_CONST);
    for (uint32_t kt = 0; kt < KV_MIX; ++kt) mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, kt, CST_ONES, 0);
    frecip(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_MF, 0);
    tile_regs_release();
    cb_push_back(CB_MF, 1);

    // 5) P = P_u * inv_l in 7-tile hoisted batches
    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_SC, KV_MIX);
    for (uint32_t kt0 = 0; kt0 < KV_MIX; kt0 += 7) {
        const uint32_t cnt = (kt0 + 7 <= KV_MIX) ? 7 : (KV_MIX - kt0);
        tile_regs_acquire();
        load(CB_MF, 0, 7);
        load_init(CB_PF);
        for (uint32_t j = 0; j < cnt; ++j) copy_tile(CB_PF, kt0 + j, j);
        mul_binary_tile_init();
        for (uint32_t j = 0; j < cnt; ++j) mul_binary_tile(j, 7, j);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_SC);
        for (uint32_t j = 0; j < cnt; ++j) pack_tile<true>(j, CB_SC, kt0 + j);
        tile_regs_release();
    }
    cb_push_back(CB_SC, KV_MIX);
    cb_pop_front(CB_MF, 1);
    cb_pop_front(CB_PF, KV_MIX);

    // 6) O[0..3] = P @ V (ct_dim = 4 ROW_MOP k_steps=23 -> bfp8 CB_O8!)
    cb_wait_front(CB_SC, KV_MIX);
    cb_wait_front(CB_V, KV_MIX * 4);
    cb_reserve_back(CB_O8, 4);
    tile_regs_acquire();
    reconfig_data_format(CB_V, CB_SC);
    MATH((llk_math_matmul_init<ATT_FAST, MM_THROTTLE, true>(CB_SC, CB_V, 0, 4, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SC, CB_V, 0, 4, 1, KV_MIX)));
    UNPACK(({
        for (uint32_t kt = 0; kt < KV_MIX; ++kt) {
            llk_unpack_AB_matmul(CB_SC, CB_V, kt, kt * 4, 4, 1, KV_MIX);
        }
    }));
    MATH((llk_math_matmul<ATT_FAST, MM_THROTTLE, true>(0, 4, 1, KV_MIX)));
    tile_regs_commit();
    cb_pop_front(CB_V, KV_MIX * 4);
    cb_pop_front(CB_SC, KV_MIX);
    tile_regs_wait();
    pack_reconfig_data_format(CB_O8);
    for (uint32_t d = 0; d < 4; ++d) pack_tile<true>(d, CB_O8, d);
    tile_regs_release();
    cb_push_back(CB_O8, 4);
}

// 1-row 5-tile bfp8 Cross-Attn SDPA (72 parallel cores: 3x parallel over 3 rows -> bfp8 CB_O8!)
LW_NOINL void run_sdpa_1r_5t(uint32_t B) {
    cb_point(CB_Q, B + B_Q, 4, T16);
    cb_point(CB_K, B + B_K, KV_CTX * 4, T8);
    cb_point(CB_V, B + B_V, KV_CTX * 4, T8);
    cb_point(CB_SC, B + B_SC, KV_CTX, T16);
    cb_point(CB_M, B + B_M, 1, T16);
    cb_point(CB_MF, B + B_MF, 1, T32);
    cb_point(CB_PF, B + B_PF, KV_CTX, T32);

    cb_wait_front(CB_Q, 4);
    cb_wait_front(CB_K, KV_CTX * 4);
    cb_wait_front(CB_V, KV_CTX * 4);
    // Point CB_O8 AFTER CB_K arrives (guarantees Band 0 BRISC already popped Q[r=1..2] from B_O16!)
    cb_point(CB_O8, B + B_O16, 4, T8);

    cb_reserve_back(CB_SC, KV_CTX);
    tile_regs_acquire();
    mm_init_f<ATT_FAST>(CB_Q, CB_K, 1);
    for (uint32_t kt = 0; kt < KV_CTX; ++kt) {
        for (uint32_t d = 0; d < 4; ++d) mm_f<ATT_FAST>(CB_Q, CB_K, d, kt * 4 + d, kt);
    }
    load(CB_MSK, 3, 7);
    fadd(4, 7, 4);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SC);
    for (uint32_t kt = 0; kt < KV_CTX; ++kt) pack_tile<true>(kt, CB_SC, kt);
    tile_regs_release();
    cb_push_back(CB_SC, KV_CTX);
    cb_pop_front(CB_Q, 4);
    cb_pop_front(CB_K, KV_CTX * 4);

    cb_wait_front(CB_SC, KV_CTX);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_SC, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(CB_SC, CB_CONST, CB_M);
    for (uint32_t kt = 0; kt < KV_CTX; ++kt) {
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
    mm_init_f<MathFidelity::HiFi2>(CB_M, CB_CONST, 1);
    mm_f<MathFidelity::HiFi2>(CB_M, CB_CONST, 0, CST_E0, 0);
    tile_regs_commit();
    cb_pop_front(CB_M, 1);
    tile_regs_wait();
    pack_to(0, CB_MF, 0);
    tile_regs_release();
    cb_push_back(CB_MF, 1);

    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_PF, KV_CTX);
    tile_regs_acquire();
    load(CB_MF, 0, 7);
    load_init(CB_SC);
    for (uint32_t kt = 0; kt < KV_CTX; ++kt) copy_tile(CB_SC, kt, kt);
    sub_binary_tile_init();
    for (uint32_t kt = 0; kt < KV_CTX; ++kt) sub_binary_tile(kt, 7, kt);
    exp_tile_init<true>();
    for (uint32_t kt = 0; kt < KV_CTX; ++kt) exp_tile<true>(kt);
    tile_regs_commit();
    cb_pop_front(CB_MF, 1);
    cb_pop_front(CB_SC, KV_CTX);
    tile_regs_wait();
    pack_reconfig_data_format(CB_PF);
    for (uint32_t kt = 0; kt < KV_CTX; ++kt) pack_tile<true>(kt, CB_PF, kt);
    tile_regs_release();
    cb_push_back(CB_PF, KV_CTX);

    cb_wait_front(CB_PF, KV_CTX);
    cb_reserve_back(CB_MF, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_PF, CB_CONST);
    for (uint32_t kt = 0; kt < KV_CTX; ++kt) mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, kt, CST_ONES, 0);
    frecip(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_MF, 0);
    tile_regs_release();
    cb_push_back(CB_MF, 1);

    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_SC, KV_CTX);
    tile_regs_acquire();
    load(CB_MF, 0, 7);
    load_init(CB_PF);
    for (uint32_t kt = 0; kt < KV_CTX; ++kt) copy_tile(CB_PF, kt, kt);
    mul_binary_tile_init();
    for (uint32_t kt = 0; kt < KV_CTX; ++kt) mul_binary_tile(kt, 7, kt);
    tile_regs_commit();
    cb_pop_front(CB_MF, 1);
    cb_pop_front(CB_PF, KV_CTX);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SC);
    for (uint32_t kt = 0; kt < KV_CTX; ++kt) pack_tile<true>(kt, CB_SC, kt);
    tile_regs_release();
    cb_push_back(CB_SC, KV_CTX);

    cb_wait_front(CB_SC, KV_CTX);
    cb_reserve_back(CB_O8, 4);
    tile_regs_acquire();
    reconfig_data_format(CB_V, CB_SC);
    MATH((llk_math_matmul_init<ATT_FAST, MM_THROTTLE, true>(CB_SC, CB_V, 0, 4, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SC, CB_V, 0, 4, 1, KV_CTX)));
    UNPACK(({
        for (uint32_t kt = 0; kt < KV_CTX; ++kt) {
            llk_unpack_AB_matmul(CB_SC, CB_V, kt, kt * 4, 4, 1, KV_CTX);
        }
    }));
    MATH((llk_math_matmul<ATT_FAST, MM_THROTTLE, true>(0, 4, 1, KV_CTX)));
    tile_regs_commit();
    cb_pop_front(CB_V, KV_CTX * 4);
    cb_pop_front(CB_SC, KV_CTX);
    tile_regs_wait();
    pack_reconfig_data_format(CB_O8);
    for (uint32_t d = 0; d < 4; ++d) pack_tile<true>(d, CB_O8, d);
    tile_regs_release();
    cb_push_back(CB_O8, 4);
}

// 3-TILE FUSED Hub RMSNorm reduction (SA_Q / SA_K / CA_Q: ONLY 3 FPU MMs + transpose_dest in 1 sync!)
LW_NOINL void run_hub_rms24_3r_compact(uint32_t B, uint32_t stat_off) {
    cb_point(CB_STAT, B + stat_off, A_MT, T32);
    cb_point(CB_O32, B + B_H_O32, A_MT, T32);

    cb_wait_front(CB_STAT, A_MT);
    cb_reserve_back(CB_O32, A_MT);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_STAT);
    for (uint32_t r = 0; r < A_MT; ++r) {
        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_STAT, CST_ONES, r, r);
    }
    binop_with_scalar_tile_init();
    for (uint32_t r = 0; r < A_MT; ++r) mul_unary_tile(r, INV_A);
    for (uint32_t r = 0; r < A_MT; ++r) add_unary_tile(r, NORM_EPS);
    rsqrt_tile_init();
    for (uint32_t r = 0; r < A_MT; ++r) rsqrt_tile(r);
    transpose_dest_init<true, true>();
    for (uint32_t r = 0; r < A_MT; ++r) transpose_dest<true, true>(r);
    tile_regs_commit();
    cb_pop_front(CB_STAT, A_MT);
    tile_regs_wait();
    pack_reconfig_data_format(CB_O32);
    for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O32, r);
    tile_regs_release();
    cb_push_back(CB_O32, A_MT);
}

// 1-Hop 768B Transposed Stat A_NORM (M_T=3 -> bfp8 CB_O8!)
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
        for (uint32_t i = 0; i < A_MT * 2; ++i) {
            mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, i, CST_ONES, i);
        }
        transpose_dest_init<true, true>();
        for (uint32_t i = 0; i < A_MT * 2; ++i) transpose_dest<true, true>(i);
        tile_regs_commit();
        cb_pop_front(CB_PF, A_MT * 2);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O32);
        for (uint32_t i = 0; i < A_MT * 2; ++i) pack_tile<true>(i, CB_O32, i);
        tile_regs_release();
        cb_push_back(CB_O32, A_MT * 2);

        // Normalize all 3 rows in ONE DST sync -> pack bfp8 CB_O8!
        cb_wait_front(CB_S16, 2);
        cb_wait_front(CB_MR, A_MT * 2);
        cb_wait_front(CB_XRES, A_MT);
        cb_reserve_back(CB_O8, A_MT);
        tile_regs_acquire();
        bcast_vec_init();
        bcast_vec_acc(0, 3);  // scale
        bcast_vec_acc(1, 4);  // shift
        load_init(CB_XRES);
        for (uint32_t r = 0; r < A_MT; ++r) copy_tile(CB_XRES, r, r);
        for (uint32_t r = 0; r < A_MT; ++r) {
            load_init(CB_MR);
            copy_tile(CB_MR, r, 5);
            copy_tile(CB_MR, A_MT + r, 6);
            fsub(r, 5, r);
            mul_binary_tile_init();
            mul_binary_tile(r, 6, r);
            mul_binary_tile(r, 3, r);
            fadd(r, 4, r);
        }
        tile_regs_commit();
        cb_pop_front(CB_MR, A_MT * 2);
        cb_pop_front(CB_S16, 2);
        tile_regs_wait();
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
        for (uint32_t i = 0; i < A_MT * 2; ++i) {
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_STAT, CST_ONES, i, i);
        }
        binop_with_scalar_tile_init();
        for (uint32_t i = 0; i < A_MT * 2; ++i) mul_unary_tile(i, INV_D);
        for (uint32_t r = 0; r < A_MT; ++r) {
            fmul(r, r, 6);
            fsub(A_MT + r, 6, A_MT + r);
            faddc(A_MT + r, NORM_EPS);
            frsqrt(A_MT + r);
        }
        transpose_dest_init<true, true>();
        for (uint32_t i = 0; i < A_MT * 2; ++i) transpose_dest<true, true>(i);
        tile_regs_commit();
        cb_pop_front(CB_STAT, A_MT * 2);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O32);
        for (uint32_t i = 0; i < A_MT * 2; ++i) pack_tile<true>(i, CB_O32, i);
        tile_regs_release();
        cb_push_back(CB_O32, A_MT * 2);
    }
}

LW_NOINL void run_oproj_trisc(
    uint32_t wid, uint32_t max_wid, uint32_t n_peers, uint32_t k_slice,
    bool gated, bool emit_xpf, uint32_t B, uint32_t ACT_BASE) {
    if (wid >= max_wid) return;
    const uint32_t kg = wid / A_D;
    cb_point(CB_ACT8, ACT_BASE, A_MT * k_slice, T8);
    cb_wait_front(CB_ACT8, A_MT * k_slice);

    tile_regs_acquire();
    mm_stream_3r<1>(CB_ACT8, k_slice);
    if (kg > 0) {
        tile_regs_commit();
        cb_pop_front(CB_ACT8, A_MT * k_slice);
        cb_point(CB_O32, B + B_O32, A_MT, T32);
        cb_reserve_back(CB_O32, A_MT);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O32);
        for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O32, r);
        tile_regs_release();
        cb_push_back(CB_O32, A_MT);
        return;
    }

    const uint32_t s16_n = gated ? 2 : 1;
    cb_point(CB_S16, B + B_S16, s16_n, T16);
    cb_point(CB_PART, B + B_PART, n_peers * A_MT, T32);
    cb_wait_front(CB_S16, s16_n);
    cb_wait_front(CB_PART, n_peers * A_MT);
    cb_wait_front(CB_XRES, A_MT);

    // DST[0..2] holds our partial; DST[3..5] loads peers / XRES; DST[6..7] holds bias / gate!
    bcast_vec_init();
    bcast_vec_acc(0, 6);
    if (gated) bcast_vec_acc(1, 7);
    add_binary_tile_init();
    for (uint32_t r = 0; r < A_MT; ++r) add_binary_tile(r, 6, r);
    for (uint32_t p = 0; p < n_peers; ++p) {
        load_init(CB_PART);
        for (uint32_t r = 0; r < A_MT; ++r) copy_tile(CB_PART, p * A_MT + r, 3 + r);
        add_binary_tile_init();
        for (uint32_t r = 0; r < A_MT; ++r) add_binary_tile(r, 3 + r, r);
    }
    if (gated) {
        mul_binary_tile_init();
        for (uint32_t r = 0; r < A_MT; ++r) mul_binary_tile(r, 7, r);
    }
    load_init(CB_XRES);
    for (uint32_t r = 0; r < A_MT; ++r) copy_tile(CB_XRES, r, 3 + r);
    add_binary_tile_init();
    for (uint32_t r = 0; r < A_MT; ++r) add_binary_tile(r, 3 + r, r);
    if (emit_xpf) {
        mul_binary_tile_init();
        for (uint32_t r = 0; r < A_MT; ++r) mul_binary_tile(r, r, 3 + r);
    }
    tile_regs_commit();

    // Pop CB_PART BEFORE packing CB_PF (they share B_PART == B_PF!)
    cb_pop_front(CB_PART, n_peers * A_MT);
    cb_pop_front(CB_S16, s16_n);
    cb_pop_front(CB_ACT8, A_MT * k_slice);
    cb_pop_front(CB_XRES, A_MT);

    cb_point(CB_O32, B + B_O32, 1, T32);
    cb_reserve_back(CB_XRES, A_MT);
    if (emit_xpf) {
        cb_point(CB_PF, B + B_PF, A_MT * 2, T32);
        cb_reserve_back(CB_PF, A_MT * 2);
    }
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    pack_reconfig_data_format(CB_XRES);
    for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_XRES, r);
    if (emit_xpf) {
        pack_reconfig_data_format(CB_PF);
        for (uint32_t i = 0; i < A_MT * 2; ++i) pack_tile<true>(i, CB_PF, i);
    }
    tile_regs_release();
    cb_push_back(CB_XRES, A_MT);
    if (emit_xpf) cb_push_back(CB_PF, A_MT * 2);
    cb_push_back(CB_O32, 1);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_W16, CB_W8, CB_O16);
    const uint32_t wid = get_arg_val<uint32_t>(R_WID);
    const bool is_hub0 = (wid == WID_HUB0);
    const bool is_hub1 = (wid == WID_HUB1);
    const uint32_t B = cbase(CB_BIG);
    const uint32_t ACT_BASE = cbase(CB_ACT);

    cb_wait_front(CB_CONST, CST_N);
    cb_wait_front(CB_ROPE, A_MT * 4);
    cb_wait_front(CB_MSK, 4);

    cb_wait_front(CB_CTRL, 1);
    const uint32_t num_steps = read_tile_value(CB_CTRL, 0, 0);
    uint32_t deltas[MAX_STEPS];
    for (uint32_t s = 0; s < MAX_STEPS; ++s) {
        deltas[s] = read_tile_value(CB_CTRL, 0, 1 + s);
    }
    cb_pop_front(CB_CTRL, 1);

    if (wid == WID_IDLE || wid == WID_HUB2) {
        cb_pop_front(CB_MSK, 4);
        cb_pop_front(CB_ROPE, A_MT * 4);
        cb_pop_front(CB_CONST, CST_N);
        return;
    }

    // ================================================================
    // MAIN LOOP: num_steps x 30 ActionExpert layers!
    // ================================================================
    for (uint32_t s = 0; s < num_steps; ++s) {
        const uint32_t delta_bits = deltas[s];

        // ---- Step op 0: A_ENC ----
        if (wid < A_D) {
            if (wid == 0) {
                cb_point(CB_O16, B + B_O16, A_MT, T16);
                if (s == 0) {
                    cb_point(CB_MR, B + B_NOISE, A_MT, T32);
                    cb_wait_front(CB_MR, A_MT);
                    cb_reserve_back(CB_XT, A_MT);
                    cb_reserve_back(CB_O16, A_MT);
                    tile_regs_acquire();
                    load_init(CB_MR);
                    for (uint32_t r = 0; r < A_MT; ++r) copy_tile(CB_MR, r, r);
                    tile_regs_commit();
                    cb_pop_front(CB_MR, A_MT);
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_XT);
                    for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_XT, r);
                    pack_reconfig_data_format(CB_O16);
                    for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O16, r);
                    tile_regs_release();
                    cb_push_back(CB_XT, A_MT);
                    cb_push_back(CB_O16, A_MT);
                } else {
                    cb_wait_front(CB_XT, A_MT);
                    cb_reserve_back(CB_O16, A_MT);
                    tile_regs_acquire();
                    load_init(CB_XT);
                    for (uint32_t r = 0; r < A_MT; ++r) copy_tile(CB_XT, r, r);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_O16);
                    for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O16, r);
                    tile_regs_release();
                    cb_push_back(CB_O16, A_MT);
                }
            }
            cb_point(CB_W16, B + B_W16, 1, T16);
            cb_point(CB_S16, B + B_S16, 1, T16);
            cb_point(CB_ACT, ACT_BASE, A_MT, T16);
            cb_point(CB_PF, B + B_PF, A_MT * 2, T32);
            cb_point(CB_O32, B + B_O32, 1, T32);
            cb_wait_front(CB_W16, 1);
            cb_wait_front(CB_S16, 1);
            cb_wait_front(CB_ACT, A_MT);

            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_ACT, CB_W16);
            for (uint32_t r = 0; r < A_MT; ++r) mm_f<MathFidelity::HiFi4>(CB_ACT, CB_W16, r, 0, r);
            bcast_vec_init();
            bcast_vec_acc(0, 6);
            add_binary_tile_init();
            for (uint32_t r = 0; r < A_MT; ++r) add_binary_tile(r, 6, r);
            mul_binary_tile_init();
            for (uint32_t r = 0; r < A_MT; ++r) mul_binary_tile(r, r, 3 + r);
            tile_regs_commit();
            cb_pop_front(CB_ACT, A_MT);
            cb_pop_front(CB_S16, 1);
            cb_pop_front(CB_W16, 1);
            cb_reserve_back(CB_XRES, A_MT);
            cb_reserve_back(CB_PF, A_MT * 2);
            cb_reserve_back(CB_O32, 1);
            tile_regs_wait();
            pack_reconfig_data_format(CB_XRES);
            for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_XRES, r);
            pack_reconfig_data_format(CB_PF);
            for (uint32_t i = 0; i < A_MT * 2; ++i) pack_tile<true>(i, CB_PF, i);
            tile_regs_release();
            cb_push_back(CB_XRES, A_MT);
            cb_push_back(CB_PF, A_MT * 2);
            cb_push_back(CB_O32, 1);
        }

        // ---- 30 ActionExpert layers ----
        for (uint32_t l = 0; l < A_L; ++l) {
            // 1. A_NORM (norm1 + mod_msa)
            run_norm_trisc(wid, B);

            // 2. A_SA_ALL: Band 0 Q (0..23), Band 1 K (32..55), Band 2 V (64..87) -> 72-core 1-row bfp8 SDPA!
            {
                const uint32_t band = wid >> 5;
                const uint32_t h = wid & 31;
                if (wid < 96 && h < A_H) {
                    const uint32_t s16_n = (band < 2) ? 8 : 4;
                    cb_point(CB_ACT8, ACT_BASE, A_MT * A_D, T8);
                    cb_point(CB_S16, B + B_S16, s16_n, T16);
                    cb_wait_front(CB_ACT8, A_MT * A_D);
                    cb_wait_front(CB_S16, s16_n);

                    if (band == 2) {
                        // V_a: pack 12 bfp8 tiles directly into B_V + 80*T8!
                        cb_point(CB_O8, B + B_V + KV_VID * 4 * T8, A_MT * 4, T8);
                        cb_reserve_back(CB_O8, A_MT * 4);
                        for (uint32_t blk = 0; blk < 2; ++blk) {
                            tile_regs_acquire();
                            mm_stream_3r<2>(CB_ACT8, A_D);
                            bcast_vec_init();
                            bcast_vec_acc(blk * 2 + 0, 6);
                            bcast_vec_acc(blk * 2 + 1, 7);
                            add_binary_tile_init();
                            for (uint32_t r = 0; r < A_MT; ++r) {
                                add_binary_tile(r * 2 + 0, 6, r * 2 + 0);
                                add_binary_tile(r * 2 + 1, 7, r * 2 + 1);
                            }
                            tile_regs_commit();
                            if (blk == 1) {
                                cb_pop_front(CB_S16, 4);
                                cb_pop_front(CB_ACT8, A_MT * A_D);
                            }
                            tile_regs_wait();
                            pack_reconfig_data_format(CB_O8);
                            for (uint32_t r = 0; r < A_MT; ++r) {
                                pack_tile<true>(r * 2 + 0, CB_O8, r * 4 + blk * 2 + 0);
                                pack_tile<true>(r * 2 + 1, CB_O8, r * 4 + blk * 2 + 1);
                            }
                            tile_regs_release();
                        }
                        cb_push_back(CB_O8, A_MT * 4);
                    } else {
                        // Q or K: 2 passes of [3, 32] @ [32, 2] -> CB_SC[0..11]
                        cb_point(CB_SC, B + B_SC, A_MT * 4, T16);
                        cb_reserve_back(CB_SC, A_MT * 4);
                        for (uint32_t blk = 0; blk < 2; ++blk) {
                            tile_regs_acquire();
                            mm_stream_3r<2>(CB_ACT8, A_D);
                            bcast_vec_init();
                            bcast_vec_acc(blk * 2 + 0, 6);
                            bcast_vec_acc(blk * 2 + 1, 7);
                            add_binary_tile_init();
                            for (uint32_t r = 0; r < A_MT; ++r) {
                                add_binary_tile(r * 2 + 0, 6, r * 2 + 0);
                                add_binary_tile(r * 2 + 1, 7, r * 2 + 1);
                            }
                            tile_regs_commit();
                            if (blk == 1) cb_pop_front(CB_ACT8, A_MT * A_D);
                            tile_regs_wait();
                            pack_reconfig_data_format(CB_SC);
                            for (uint32_t r = 0; r < A_MT; ++r) {
                                pack_tile<true>(r * 2 + 0, CB_SC, r * 4 + blk * 2 + 0);
                                pack_tile<true>(r * 2 + 1, CB_SC, r * 4 + blk * 2 + 1);
                            }
                            tile_regs_release();
                        }
                        cb_push_back(CB_SC, A_MT * 4);

                        // Compute sum_sq[0..2] via FPU mul_acc -> CB_PF[0..2] -> row-reduce + transpose -> CB_O32[0..2]!
                        cb_wait_front(CB_SC, A_MT * 4);
                        cb_point(CB_PF, B + B_PF, A_MT, T32);
                        cb_reserve_back(CB_PF, A_MT);
                        tile_regs_acquire();
                        mul_acc_init(CB_SC, CB_SC);
                        for (uint32_t r = 0; r < A_MT; ++r) {
                            for (uint32_t d = 0; d < 4; ++d) mul_acc(CB_SC, CB_SC, r * 4 + d, r * 4 + d, r);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_reconfig_data_format(CB_PF);
                        for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_PF, r);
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
                        tile_regs_commit();
                        cb_pop_front(CB_PF, A_MT);
                        tile_regs_wait();
                        pack_reconfig_data_format(CB_O32);
                        for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O32, r);
                        tile_regs_release();
                        cb_push_back(CB_O32, A_MT);

                        // Wait rstd[0..2] -> apply norm_w + 1D Half-Split RoPE!
                        cb_point(CB_MR, B + ((band == 0) ? B_MR_Q : B_MR_K), A_MT, T32);
                        cb_wait_front(CB_MR, A_MT);

                        if (band == 1) {
                            cb_point(CB_O8, B + B_K + KV_VID * 4 * T8, A_MT * 4, T8);
                            cb_reserve_back(CB_O8, A_MT * 4);
                        } else {
                            cb_point(CB_Q, B + B_Q, 4, T16);
                            cb_point(CB_O16, B + B_O16, 8, T16);
                            cb_reserve_back(CB_Q, 4);
                            cb_reserve_back(CB_O16, 8);
                        }

                        for (uint32_t r = 0; r < A_MT; ++r) {
                            const uint32_t rb = r * 4;
                            for (uint32_t j = 0; j < 2; ++j) {
                                tile_regs_acquire();
                                bcast_vec_init();
                                bcast_vec_acc(4 + j, 3);
                                bcast_vec_acc(4 + j + 2, 4);
                                load_init(CB_SC);
                                copy_tile(CB_SC, rb + j, 0);
                                copy_tile(CB_SC, rb + j + 2, 1);
                                load(CB_MR, r, 2);
                                mul_binary_tile_init();
                                mul_binary_tile(0, 2, 0);
                                mul_binary_tile(0, 3, 0);
                                mul_binary_tile(1, 2, 1);
                                mul_binary_tile(1, 4, 1);
                                load_init(CB_ROPE);
                                copy_tile(CB_ROPE, rb + j, 5);
                                copy_tile(CB_ROPE, rb + 2 + j, 6);
                                mul_binary_tile_init();
                                mul_binary_tile(0, 5, 2);
                                mul_binary_tile(1, 6, 3);
                                mul_binary_tile(0, 6, 4);
                                mul_binary_tile(1, 5, 7);
                                fsub(2, 3, 2);
                                fadd(4, 7, 4);
                                tile_regs_commit();
                                if (r + 1 == A_MT && j == 1) {
                                    cb_pop_front(CB_SC, A_MT * 4);
                                    cb_pop_front(CB_MR, A_MT);
                                    cb_pop_front(CB_S16, 8);
                                }
                                tile_regs_wait();
                                if (band == 1) {
                                    pack_reconfig_data_format(CB_O8);
                                    pack_tile<true>(2, CB_O8, rb + j);
                                    pack_tile<true>(4, CB_O8, rb + j + 2);
                                } else if (r == 0) {
                                    pack_reconfig_data_format(CB_Q);
                                    pack_tile<true>(2, CB_Q, j);
                                    pack_tile<true>(4, CB_Q, j + 2);
                                } else {
                                    pack_reconfig_data_format(CB_O16);
                                    pack_tile<true>(2, CB_O16, (r - 1) * 4 + j);
                                    pack_tile<true>(4, CB_O16, (r - 1) * 4 + j + 2);
                                }
                                tile_regs_release();
                            }
                        }
                        if (band == 1) {
                            cb_push_back(CB_O8, A_MT * 4);
                        } else {
                            cb_push_back(CB_Q, 4);
                            cb_push_back(CB_O16, 8);
                        }
                    }

                    // ALL 72 cores run 1-row 23-tile bfp8 SDPA in parallel!
                    run_sdpa_1r_23t(B);
                } else if (is_hub0 || is_hub1) {
                    run_hub_rms24_3r_compact(B, B_H_SAQ);
                }
            }

            // 3. A_O_PROJ (self_attn.o, emits [x(0..2), x^2(3..5)] -> CB_PF!)
            run_oproj_trisc(wid, 96, 2, 32, true, true, B, ACT_BASE);

            // 4. A_NORM (norm2 affine)
            run_norm_trisc(wid, B);

            // 5. A_CA_ALL (96-core CA_Q + 384B transposed Q_rms + 72-core 1-row 5-tile bfp8 SDPA!)
            if (wid < 96) {
                const uint32_t d = wid / A_H;
                const uint32_t s16_n = (d == 0) ? 5 : 1;
                cb_point(CB_ACT8, ACT_BASE, A_MT * A_D, T8);
                cb_point(CB_S16, B + B_S16, s16_n, T16);
                cb_wait_front(CB_ACT8, A_MT * A_D);
                cb_wait_front(CB_S16, s16_n);

                tile_regs_acquire();
                mm_stream_3r<1>(CB_ACT8, A_D);
                bcast_vec_init();
                bcast_vec_acc(0, 6);
                add_binary_tile_init();
                for (uint32_t r = 0; r < A_MT; ++r) add_binary_tile(r, 6, r);
                mul_binary_tile_init();
                for (uint32_t r = 0; r < A_MT; ++r) mul_binary_tile(r, r, 3 + r);
                tile_regs_commit();

                if (d > 0) {
                    cb_pop_front(CB_S16, 1);
                    cb_pop_front(CB_ACT8, A_MT * A_D);
                    cb_point(CB_O16, B + B_O16, A_MT, T16);
                    cb_point(CB_O32, B + B_O32, A_MT, T32);
                    cb_reserve_back(CB_O16, A_MT);
                    cb_reserve_back(CB_O32, A_MT);
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_O16);
                    for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O16, r);
                    pack_reconfig_data_format(CB_O32);
                    for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(3 + r, CB_O32, r);
                    tile_regs_release();
                    cb_push_back(CB_O16, A_MT);
                    cb_push_back(CB_O32, A_MT);

                    const uint32_t band = wid >> 5;
                    const uint32_t hs = wid & 31;
                    if ((band == 1 || band == 2) && hs < A_H) {
                        run_sdpa_1r_5t(B);
                    }
                } else {
                    cb_pop_front(CB_ACT8, A_MT * A_D);
                    cb_point(CB_SC, B + B_SC, A_MT, T16);
                    cb_point(CB_PF, B + B_PF, A_MT, T32);
                    cb_reserve_back(CB_SC, A_MT);
                    cb_reserve_back(CB_PF, A_MT);
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_SC);
                    for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_SC, r);
                    pack_reconfig_data_format(CB_PF);
                    for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(3 + r, CB_PF, r);
                    tile_regs_release();
                    cb_push_back(CB_SC, A_MT);
                    cb_push_back(CB_PF, A_MT);

                    // Reduce sq[0..3, r=0..2] + transpose -> 384B row 0 -> CB_O32[0..2]!
                    cb_point(CB_Q_PEER, B + B_Q_PEER, 3 * A_MT, T16);
                    cb_point(CB_STAT, B + B_CA_SQP, 3 * A_MT, T32);
                    cb_point(CB_O32, B + B_O32, A_MT, T32);
                    cb_wait_front(CB_PF, A_MT);
                    cb_wait_front(CB_STAT, 3 * A_MT);
                    cb_reserve_back(CB_O32, A_MT);
                    tile_regs_acquire();
                    mm_init_f<MathFidelity::HiFi4>(CB_PF, CB_CONST);
                    for (uint32_t r = 0; r < A_MT; ++r) mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, r, CST_ONES, r);
                    mm_init_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST);
                    for (uint32_t p = 0; p < 3; ++p) {
                        for (uint32_t r = 0; r < A_MT; ++r) {
                            mm_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST, p * A_MT + r, CST_ONES, r);
                        }
                    }
                    transpose_dest_init<true, true>();
                    for (uint32_t r = 0; r < A_MT; ++r) transpose_dest<true, true>(r);
                    tile_regs_commit();
                    cb_pop_front(CB_PF, A_MT);
                    cb_pop_front(CB_STAT, 3 * A_MT);
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_O32);
                    for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O32, r);
                    tile_regs_release();
                    cb_push_back(CB_O32, A_MT);

                    // Wait rstd[0..2] + Q_raw peers -> pack Q[r=0] -> CB_Q[4] & Q[r=1..2] -> CB_O16[8]!
                    cb_point(CB_MR, B + B_MR_Q, A_MT, T32);
                    cb_wait_front(CB_SC, A_MT);
                    cb_wait_front(CB_Q_PEER, 3 * A_MT);
                    cb_wait_front(CB_MR, A_MT);
                    cb_point(CB_Q, B + B_Q, 4, T16);
                    cb_point(CB_O16, B + B_O16, 8, T16);
                    cb_reserve_back(CB_Q, 4);
                    cb_reserve_back(CB_O16, 8);
                    for (uint32_t r = 0; r < A_MT; ++r) {
                        tile_regs_acquire();
                        bcast_vec_init();
                        for (uint32_t j = 0; j < 4; ++j) bcast_vec_acc(1 + j, 4 + j);
                        load(CB_SC, r, 0);
                        load_init(CB_Q_PEER);
                        copy_tile(CB_Q_PEER, 0 * A_MT + r, 1);
                        copy_tile(CB_Q_PEER, 1 * A_MT + r, 2);
                        copy_tile(CB_Q_PEER, 2 * A_MT + r, 3);
                        mul_binary_tile_init();
                        for (uint32_t j = 0; j < 4; ++j) mul_binary_tile(j, 4 + j, j);
                        load(CB_MR, r, 4);
                        mul_binary_tile_init();
                        for (uint32_t j = 0; j < 4; ++j) mul_binary_tile(j, 4, j);
                        tile_regs_commit();
                        if (r + 1 == A_MT) {
                            cb_pop_front(CB_Q_PEER, 3 * A_MT);
                            cb_pop_front(CB_SC, A_MT);
                            cb_pop_front(CB_MR, A_MT);
                            cb_pop_front(CB_S16, 5);
                        }
                        tile_regs_wait();
                        if (r == 0) {
                            pack_reconfig_data_format(CB_Q);
                            for (uint32_t j = 0; j < 4; ++j) pack_tile<true>(j, CB_Q, j);
                        } else {
                            pack_reconfig_data_format(CB_O16);
                            for (uint32_t j = 0; j < 4; ++j) pack_tile<true>(j, CB_O16, (r - 1) * 4 + j);
                        }
                        tile_regs_release();
                    }
                    cb_push_back(CB_Q, 4);
                    cb_push_back(CB_O16, 8);

                    run_sdpa_1r_5t(B);
                }
            } else if (is_hub0) {
                run_hub_rms24_3r_compact(B, B_H_CAQ);
            }

            // 6. A_O_PROJ (cross_attn.o, emits [x, x^2] -> CB_PF!)
            run_oproj_trisc(wid, 96, 2, 32, false, true, B, ACT_BASE);

            // 7. A_NORM (norm3 + mod_mlp)
            run_norm_trisc(wid, B);

            // 8. A_FF0 (64 cores in Bands 0 & 1, rt_dim=3 ct_dim=2 -> bfp8 CB_O8!)
            if (wid < 64) {
                cb_point(CB_ACT8, ACT_BASE, A_MT * A_D, T8);
                cb_point(CB_S16, B + B_S16, 2, T16);
                cb_point(CB_O8, B + B_O16, A_MT * 2, T8);
                cb_wait_front(CB_ACT8, A_MT * A_D);
                cb_wait_front(CB_S16, 2);

                tile_regs_acquire();
                mm_stream_3r<2>(CB_ACT8, A_D);
                bcast_vec_init();
                bcast_vec_acc(0, 6);
                bcast_vec_acc(1, 7);
                add_binary_tile_init();
                for (uint32_t r = 0; r < A_MT; ++r) {
                    add_binary_tile(r * 2 + 0, 6, r * 2 + 0);
                    add_binary_tile(r * 2 + 1, 7, r * 2 + 1);
                }
                fast_gelu_init();
                for (uint32_t i = 0; i < A_MT * 2; ++i) fast_gelu(i);
                tile_regs_commit();
                cb_pop_front(CB_S16, 2);
                cb_pop_front(CB_ACT8, A_MT * A_D);
                cb_reserve_back(CB_O8, A_MT * 2);
                tile_regs_wait();
                pack_reconfig_data_format(CB_O8);
                for (uint32_t i = 0; i < A_MT * 2; ++i) pack_tile<true>(i, CB_O8, i);
                tile_regs_release();
                cb_push_back(CB_O8, A_MT * 2);
            }

            // 9. A_FF2 (64 cores in Bands 0 & 1; emits [x, x^2] unless final layer 29!)
            run_oproj_trisc(wid, 64, 1, 64, true, (l + 1 < A_L), B, ACT_BASE);
        }  // end 30 layers

        // ---- Step op final: A_HEAD ----
        if (wid < A_D) {
            cb_point(CB_O16, B + B_O16, A_MT, T16);
            cb_wait_front(CB_XRES, A_MT);
            cb_reserve_back(CB_O16, A_MT);
            tile_regs_acquire();
            load_init(CB_XRES);
            for (uint32_t r = 0; r < A_MT; ++r) copy_tile(CB_XRES, r, r);
            tile_regs_commit();
            cb_pop_front(CB_XRES, A_MT);
            tile_regs_wait();
            pack_reconfig_data_format(CB_O16);
            for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O16, r);
            tile_regs_release();
            cb_push_back(CB_O16, A_MT);

            if (wid == 0) {
                const bool is_last = (s + 1 == num_steps);
                cb_point(CB_W16, B + B_W16, A_D, T16);
                cb_point(CB_S16, B + B_S16, 1, T16);
                cb_point(CB_ACT, ACT_BASE, A_MT * A_D, T16);
                cb_point(CB_O32, B + B_O32, A_MT, T32);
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
                bcast_vec_init();
                bcast_vec_acc(0, 6);
                add_binary_tile_init();
                for (uint32_t r = 0; r < A_MT; ++r) add_binary_tile(r, 6, r);
                binop_with_scalar_tile_init();
                for (uint32_t r = 0; r < A_MT; ++r) mul_unary_tile(r, delta_bits);
                load_init(CB_XT);
                for (uint32_t r = 0; r < A_MT; ++r) copy_tile(CB_XT, r, 3 + r);
                add_binary_tile_init();
                for (uint32_t r = 0; r < A_MT; ++r) add_binary_tile(r, 3 + r, r);
                tile_regs_commit();
                cb_pop_front(CB_ACT, A_MT * A_D);
                cb_pop_front(CB_S16, 1);
                cb_pop_front(CB_W16, A_D);
                cb_pop_front(CB_XT, A_MT);
                if (!is_last) cb_reserve_back(CB_XT, A_MT);
                cb_reserve_back(CB_O32, A_MT);
                tile_regs_wait();
                if (!is_last) {
                    pack_reconfig_data_format(CB_XT);
                    for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_XT, r);
                } else {
                    pack_reconfig_data_format(CB_O32);
                    for (uint32_t r = 0; r < A_MT; ++r) pack_tile<true>(r, CB_O32, r);
                }
                tile_regs_release();
                if (!is_last) cb_push_back(CB_XT, A_MT);
                cb_push_back(CB_O32, A_MT);
            }
        }
    }  // end num_steps

    cb_pop_front(CB_MSK, 4);
    cb_pop_front(CB_ROPE, A_MT * 4);
    cb_pop_front(CB_CONST, CST_N);
}
