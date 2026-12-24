// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Standalone LLK wrappers & fast SFPI helpers for pi0_fast prefix & decode TRISC kernels.
#pragma once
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
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"

#ifndef NOINL
#define NOINL __attribute__((noinline, noclone))
#endif

#ifdef TRISC_MATH
namespace ckernel::sfpu {

template <uint32_t B0, uint32_t B1, uint32_t B2>
inline void pe_load_prgm3() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, (B0 >> 16) & 0xFFFFu, B0 & 0xFFFFu);
    _sfpu_load_config32_(p_sfpu::LREG13, (B1 >> 16) & 0xFFFFu, B1 & 0xFFFFu);
    _sfpu_load_config32_(p_sfpu::LREG14, (B2 >> 16) & 0xFFFFu, B2 & 0xFFFFu);
}

// Fast 2-row interleaved reciprocal for positive finite denominators (SFPARECIP + 1 Newton = 14-bit exact, ~6x faster)
inline void pe_recip_fast_init() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, 0x4000u, 0x0000u);  // 2.0f
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void pe_recip_fast() {
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        sfpi::vFloat y0 = sfpi::approx_recip(x0);
        sfpi::vFloat y1 = sfpi::approx_recip(x1);
        sfpi::vFloat t0 = x0 * y0 - sfpi::vConstFloatPrgm0;
        sfpi::vFloat t1 = x1 * y1 - sfpi::vConstFloatPrgm0;
        sfpi::dst_reg[0] = y0 * -t0;
        sfpi::dst_reg[1] = y1 * -t1;
        sfpi::dst_reg += 2;
    }
}

// Fast 2-row interleaved rsqrt (<1e-6 rel err, ~5x faster than rsqrt_tile)
inline void pe_rsqrt_fast_init() { pe_load_prgm3<0x5f3759dfu, 0x3fc00000u, 0xbf000000u>(); }
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void pe_rsqrt_fast() {
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        sfpi::vInt i0 = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x0) >> 1);
        sfpi::vInt i1 = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x1) >> 1);
        sfpi::vFloat y0 = sfpi::as<sfpi::vFloat>(sfpi::vConstIntPrgm0 - i0);
        sfpi::vFloat y1 = sfpi::as<sfpi::vFloat>(sfpi::vConstIntPrgm0 - i1);
        sfpi::vFloat h0 = x0 * sfpi::vConstFloatPrgm2;
        sfpi::vFloat h1 = x1 * sfpi::vConstFloatPrgm2;
        sfpi::vFloat t0 = y0 * y0;
        sfpi::vFloat t1 = y1 * y1;
        t0 = t0 * h0 + sfpi::vConstFloatPrgm1;
        t1 = t1 * h1 + sfpi::vConstFloatPrgm1;
        y0 = y0 * t0;
        y1 = y1 * t1;
        t0 = y0 * y0;
        t1 = y1 * y1;
        t0 = t0 * h0 + sfpi::vConstFloatPrgm1;
        t1 = t1 * h1 + sfpi::vConstFloatPrgm1;
        sfpi::dst_reg[0] = y0 * t0;
        sfpi::dst_reg[1] = y1 * t1;
        sfpi::dst_reg += 2;
    }
}

}  // namespace ckernel::sfpu
#endif

namespace pe_llk {

constexpr MathFidelity HIFI4 = MathFidelity::HiFi4;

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

ALWI void mul_acc_init(uint32_t icb0, uint32_t icb1) {
    reconfig_data_format(icb0, icb1);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, HIFI4>(icb0, icb1, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(icb0, icb1)));
}

ALWI void mul_acc(uint32_t icb0, uint32_t icb1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB(icb0, icb1, t0, t1)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL,
          BroadcastType::NONE,
          DST_ACCUM_MODE,
          HIFI4,
          EltwiseBinaryReuseDestType::NONE>(icb0, icb1, dst, false)));
}

ALWI void mul_acc2_init(uint32_t icb0, uint32_t icb1) {
    reconfig_data_format(icb0, icb1);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi2>(
        icb0, icb1, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(icb0, icb1)));
}

ALWI void mul_acc2(uint32_t icb0, uint32_t icb1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB(icb0, icb1, t0, t1)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL,
          BroadcastType::NONE,
          DST_ACCUM_MODE,
          MathFidelity::HiFi2,
          EltwiseBinaryReuseDestType::NONE>(icb0, icb1, dst, false)));
}

ALWI void add_acc_init(uint32_t icb0, uint32_t icb1) {
    reconfig_data_format(icb0, icb1);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::NONE, MathFidelity::LoFi>(
        icb0, icb1, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(icb0, icb1)));
}

ALWI void add_acc(uint32_t icb0, uint32_t icb1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB(icb0, icb1, t0, t1)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWADD,
          BroadcastType::NONE,
          DST_ACCUM_MODE,
          MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::NONE>(icb0, icb1, dst, false)));
}

ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::pe_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, pe_recip_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::pe_rsqrt_fast_init)); }
ALWI void fast_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, pe_rsqrt_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}

NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}

NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}

NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o);
}

NOINL void fmax(uint32_t a, uint32_t b, uint32_t o) {
    binary_max_tile_init();
    binary_max_tile(a, b, o);
}

NOINL void fexp(uint32_t a) {
    exp_tile_init<false>();
    exp_tile<false>(a);
}

NOINL void frecip(uint32_t a) {
    recip_tile_init();
    recip_tile(a);
}

NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}

NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

}  // namespace pe_llk
