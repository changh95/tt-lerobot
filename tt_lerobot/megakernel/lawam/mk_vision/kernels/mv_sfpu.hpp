// SPDX-License-Identifier: Apache-2.0
//
// VLA-JEPA VISION megakernel: SFPU routines that run on the PACK thread (MV_PIPE builds, mv_trisc.cpp "pipelined
// epilogues"). Called through SFPU_BINARY_CALL_NO_TEMPLATE_ARGS: the params wrapper calls each routine once per face
// (4 faces x 8 row pairs), `a` / `b` are DST tile indices (one tile = 32 sfpi rows).
#pragma once
#include "sfpi.h"
#include "ckernel_sfpu_tanh.h"

namespace ckernel::sfpu {

// dst[a] = GELU-tanh(dst[a] * dst[r]) in fp32: the fc1 epilogue rstd * acc -> GELU (the same arithmetic as
// mul_binary_tile + gelu_tanh_tile on an fp32 DST, so the result is bit-identical to the math-thread epilogue).
// Needs gelu_tanh_tile_init_pack() (the accurate tanh's constants) on the pack thread.
inline void mv_rgelu(const std::uint32_t a, const std::uint32_t r, const std::uint32_t) {
    constexpr std::uint32_t T = 32;
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float GELU_TANH_K = 0.044715f;
#pragma GCC unroll 1
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat x = sfpi::dst_reg[a * T] * sfpi::dst_reg[r * T];
        sfpi::dst_reg[a * T] = x;
        sfpi::vFloat x2 = x * x;
        sfpi::vFloat p = GELU_TANH_K * x2 + 1.0f;
        sfpi::vFloat q = x * p;
        sfpi::vFloat u = SQRT_2_OVER_PI * q;
        sfpi::vFloat t = _sfpu_tanh_fp32_accurate_(u);
        x = sfpi::dst_reg[a * T];
        sfpi::vFloat half_x = 0.5f * x;
        sfpi::dst_reg[a * T] = half_x * t + half_x;
        sfpi::dst_reg++;
    }
}

// NB: no SFPU zeroing of a pipelined buffer: an FPU accumulation onto rows the SFPU wrote zeros into gives wrong
// results (measured 2026-11-18); the accumulators are cleared with ZEROACC (mv_trisc.cpp h_release).

}  // namespace ckernel::sfpu
