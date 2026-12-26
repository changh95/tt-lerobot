// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (LBV2_VISION) pack-thread SFPU routine for pipelined fc1 (rstd * GELU-tanh).
#pragma once
#include "sfpi.h"

namespace ckernel::sfpu {

inline void lv_rgelu(const std::uint32_t a, const std::uint32_t r, const std::uint32_t) {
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

}  // namespace ckernel::sfpu
