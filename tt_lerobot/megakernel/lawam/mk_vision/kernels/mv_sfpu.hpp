// SPDX-License-Identifier: Apache-2.0
//
// VLA-JEPA VISION megakernel: SFPU routines that run on the PACK thread (MV_PIPE builds, mv_trisc.cpp "pipelined
// epilogues"). Called through SFPU_BINARY_CALL_NO_TEMPLATE_ARGS: the params wrapper calls each routine once per face
// (4 faces x 8 row pairs), `a` / `b` are DST tile indices (one tile = 32 sfpi rows).
#pragma once
#include "sfpi.h"
#include "ckernel_sfpu_tanh.h"

namespace ckernel::sfpu {

// dst[a] = GELU-tanh(dst[a] * dst[r]) in fp32 using interleaved degree-6 Horner polynomial (max abs err 2.39e-4)
// Store x0, x1 back to dst_reg before Horner and reload after so only 4 LREGs (t0, t1, q0, q1) stay live (zero spills!).
inline void mv_rgelu(const std::uint32_t a, const std::uint32_t r, const std::uint32_t) {
    constexpr std::uint32_t T = 32;
#pragma GCC unroll 1
    for (int d = 0; d < 8; d += 2) {
        sfpi::vFloat t0 = sfpi::dst_reg[a * T] * sfpi::dst_reg[r * T];
        sfpi::vFloat t1 = sfpi::dst_reg[a * T + 1] * sfpi::dst_reg[r * T + 1];
        sfpi::dst_reg[a * T] = t0;
        sfpi::dst_reg[a * T + 1] = t1;
        t0 = sfpi::setsgn(t0, 0);
        t1 = sfpi::setsgn(t1, 0);
        v_if(t0 > 4.0f) { t0 = 4.0f; }
        v_endif;
        v_if(t1 > 4.0f) { t1 = 4.0f; }
        v_endif;
        sfpi::vFloat q0 = t0 * -6.3035865805e-04f + 9.7720427999e-03f;
        sfpi::vFloat q1 = t1 * -6.3035865805e-04f + 9.7720427999e-03f;
        q0 = q0 * t0 + -5.6972306213e-02f;
        q1 = q1 * t1 + -5.6972306213e-02f;
        q0 = q0 * t0 + 1.3935591424e-01f;
        q1 = q1 * t1 + 1.3935591424e-01f;
        q0 = q0 * t0 + -4.4133475052e-02f;
        q1 = q1 * t1 + -4.4133475052e-02f;
        q0 = q0 * t0 + -3.8792888974e-01f;
        q1 = q1 * t1 + -3.8792888974e-01f;
        q0 = q0 * t0 + 4.9933348323e-01f;
        q1 = q1 * t1 + 4.9933348323e-01f;
        q0 = t0 * q0;
        q1 = t1 * q1;
        sfpi::vFloat x0 = sfpi::dst_reg[a * T];
        sfpi::dst_reg[a * T] = (x0 + sfpi::setsgn(x0, 0)) * 0.5f - q0;
        sfpi::vFloat x1 = sfpi::dst_reg[a * T + 1];
        sfpi::dst_reg[a * T + 1] = (x1 + sfpi::setsgn(x1, 0)) * 0.5f - q1;
        sfpi::dst_reg += 2;
    }
}

// NB: no SFPU zeroing of a pipelined buffer: an FPU accumulation onto rows the SFPU wrote zeros into gives wrong
// results (measured 2026-11-18); the accumulators are cleared with ZEROACC (mv_trisc.cpp h_release).

}  // namespace ckernel::sfpu
