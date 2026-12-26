// SPDX-License-Identifier: Apache-2.0
//
// Shared Blackhole primitives for the modular Wall-OSS-0.5 persistent megakernel stages
// (W05_VISION, W05_PREFIX, W05_EXPERT):
//   - CB re-pointing into a contiguous L1 arena
//   - Blackhole NoC-0 / NoC-1 multicast helpers with proper write-flush ordering
//   - Fast hoisted Blackhole SFPU primitives (SiLU, exp21, recip, rsqrt, fused RMS rsqrt)
#pragma once
#include <cstdint>

#define W5_NOINL __attribute__((noinline, noclone))
#define W5_OS __attribute__((noinline, noclone, optimize("Os")))
#define W5_HOT __attribute__((noinline, noclone, flatten))

namespace w05 {

constexpr uint32_t T16 = 2048;
constexpr uint32_t T8 = 1088;
constexpr uint32_t T32 = 4096;
constexpr uint32_t N_BANKS = 8;

// Static resident constant tile indices (loaded once at boot into CB_CONST)
constexpr uint32_t CST_ONES   = 0;
constexpr uint32_t CST_IDENT  = 1;
constexpr uint32_t CST_ZERO   = 2;
constexpr uint32_t CST_ROPE_P = 3;  // Vision: 32x32 RoPE perm for dims 32..39 <-> 72..79
constexpr uint32_t CST_CAUSAL = 3;  // Prefix & Expert: lower-triangular causal mask (col > row -> -1e4)

constexpr FORCE_INLINE uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

#if defined(COMPILE_FOR_TRISC)
#if defined(TRISC_MATH)
FORCE_INLINE void cb_point(uint32_t, uint32_t, uint32_t, uint32_t) {}
FORCE_INLINE uint32_t cbase(uint32_t) { return 0; }
FORCE_INLINE uint32_t cbytes(uint32_t) { return 0; }
#else
FORCE_INLINE void cb_point(uint32_t cb, uint32_t addr, uint32_t pages, uint32_t page_bytes) {
    LocalCBInterface& i = get_local_cb_interface(cb);
    const uint32_t a = addr >> cb_addr_shift;
    const uint32_t sz = (pages * page_bytes) >> cb_addr_shift;
    i.fifo_size = sz;
    i.fifo_limit = a + sz;
    i.fifo_rd_ptr = a;
    i.fifo_wr_ptr = a;
    i.fifo_num_pages = pages;
    i.fifo_page_size = page_bytes >> cb_addr_shift;
    i.fifo_wr_tile_ptr = 0;
}
FORCE_INLINE uint32_t cbase(uint32_t cb) {
    const auto& iface = get_local_cb_interface(cb);
    return (iface.fifo_limit - iface.fifo_size) << cb_addr_shift;
}
FORCE_INLINE uint32_t cbytes(uint32_t cb) { return get_local_cb_interface(cb).fifo_size << cb_addr_shift; }
#endif

#else
FORCE_INLINE void cb_point(uint32_t cb, uint32_t addr, uint32_t pages, uint32_t page_bytes) {
    LocalCBInterface& i = get_local_cb_interface(cb);
    const uint32_t a = addr >> cb_addr_shift;
    const uint32_t sz = (pages * page_bytes) >> cb_addr_shift;
    i.fifo_size = sz;
    i.fifo_limit = a + sz;
    i.fifo_rd_ptr = a;
    i.fifo_wr_ptr = a;
    i.fifo_num_pages = pages;
    i.fifo_page_size = page_bytes >> cb_addr_shift;
    i.fifo_wr_tile_ptr = 0;
}
FORCE_INLINE uint32_t cbase(uint32_t cb) {
    const auto& iface = get_local_cb_interface(cb);
    return (iface.fifo_limit - iface.fifo_size) << cb_addr_shift;
}
FORCE_INLINE uint32_t cbytes(uint32_t cb) { return get_local_cb_interface(cb).fifo_size << cb_addr_shift; }

FORCE_INLINE uint32_t rta(uint32_t i) { return get_arg_val<uint32_t>(i); }
FORCE_INLINE uint32_t cra(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

FORCE_INLINE uint32_t cb_free(uint32_t cb) {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    const uint16_t received = (uint16_t)get_cb_tiles_received_ptr(cb)[0];
    const uint16_t acked = (uint16_t)reg_read((uintptr_t)get_cb_tiles_acked_ptr(cb));
    return (uint16_t)(get_local_cb_interface(cb).fifo_num_pages - (uint16_t)(received - acked));
}

// Blackhole NoC-0 / NoC-1 multicast coordinate translation (NoC-0 min->max, NoC-1 max->min)
FORCE_INLINE uint64_t mcast_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    if (noc_index == 0) {
        return NOC_MULTICAST_ADDR(
            DYNAMIC_NOC_X(0, x0), DYNAMIC_NOC_Y(0, y0), DYNAMIC_NOC_X(0, x1), DYNAMIC_NOC_Y(0, y1), addr);
    }
    return NOC_MULTICAST_ADDR(
        DYNAMIC_NOC_X(1, x1), DYNAMIC_NOC_Y(1, y1), DYNAMIC_NOC_X(1, x0), DYNAMIC_NOC_Y(1, y0), addr);
}

#endif  // COMPILE_FOR_TRISC

}  // namespace w05

#if defined(COMPILE_FOR_TRISC) && defined(TRISC_MATH)
namespace ckernel::sfpu {

template <uint32_t B0, uint32_t B1, uint32_t B2>
inline void w5_load_prgm3() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, (B0 >> 16) & 0xFFFFu, B0 & 0xFFFFu);
    _sfpu_load_config32_(p_sfpu::LREG13, (B1 >> 16) & 0xFFFFu, B1 & 0xFFFFu);
    _sfpu_load_config32_(p_sfpu::LREG14, (B2 >> 16) & 0xFFFFu, B2 & 0xFFFFu);
}

// Ultra-accurate 2-row interleaved exp21+recip SFPU SiLU: silu(x) = (x+|x|)/2 - |x|*e/(1+e), e = exp21(-|x|).
// Max abs err 3.5e-5 over (-inf, +inf), EXACT 0.0 at x=0 and exact <1e-20 negative tail (zero coherent SwiGLU bias!).
// Max 7 live LREGs (zero spills), 2x faster via 2-row interleaving hiding 3-cycle SFPU pipeline latency!
inline void w5_silu_fast_init() {
    w5_load_prgm3<0x3fb8aa3bu, 0x42fe0000u, 0x3d9fccb7u>();
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void w5_silu_fast() {
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        x0 = sfpi::setsgn(x0, 1) * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
        x1 = sfpi::setsgn(x1, 1) * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
        x0 = sfpi::max(x0, 0.0f);
        x1 = sfpi::max(x1, 0.0f);
        sfpi::vFloat z0 = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(x0));
        sfpi::vFloat z1 = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(x1));
        sfpi::vInt ep0 = sfpi::exexp(z0, sfpi::ExponentMode::Biased);
        sfpi::vInt ep1 = sfpi::exexp(z1, sfpi::ExponentMode::Biased);
        sfpi::vFloat m0 = sfpi::setexp(z0, 127);
        sfpi::vFloat m1 = sfpi::setexp(z1, 127);
        sfpi::vFloat c = -8.009345271e-03f;
        sfpi::vFloat q0 = m0 * sfpi::vConstFloatPrgm2 + c;
        sfpi::vFloat q1 = m1 * sfpi::vConstFloatPrgm2 + c;
        c = 4.777769446e-01f;
        q0 = q0 * m0 + c;
        q1 = q1 * m1 + c;
        c = 4.522200000e-01f;
        q0 = q0 * m0 + c;
        q1 = q1 * m1 + c;
        sfpi::vFloat e0 = sfpi::setexp(q0, ep0);
        sfpi::vFloat e1 = sfpi::setexp(q1, ep1);
        sfpi::vFloat d0 = e0 + 1.0f;
        sfpi::vFloat d1 = e1 + 1.0f;
        sfpi::vFloat y0 = sfpi::approx_recip(d0);
        sfpi::vFloat y1 = sfpi::approx_recip(d1);
        d0 = d0 * y0 - 2.0f;
        d1 = d1 * y1 - 2.0f;
        y0 = y0 * -d0;
        y1 = y1 * -d1;
        e0 = e0 * y0;
        e1 = e1 * y1;
        sfpi::vFloat g0 = sfpi::dst_reg[0];
        sfpi::vFloat g1 = sfpi::dst_reg[1];
        sfpi::vFloat a0 = sfpi::setsgn(g0, 0);
        sfpi::vFloat a1 = sfpi::setsgn(g1, 0);
        e0 = a0 * e0;
        e1 = a1 * e1;
        g0 = g0 + a0;
        g1 = g1 + a1;
        sfpi::dst_reg[0] = g0 * 0.5f - e0;
        sfpi::dst_reg[1] = g1 * 0.5f - e1;
        sfpi::dst_reg += 2;
    }
}

// Fused 2-row interleaved SwiGLU: dst[up] *= silu(dst[up + 1]) in ONE single SFPU pass (ZERO mul_binary_tile)!
// Assumes ct=2 [up, gate] layout so gate tile sits at +32 SFPU rows from up tile!
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void w5_swiglu_fast() {
    constexpr uint32_t G_OFF = 32;  // dst_tile_size_sfpi = 32 rows per 32x32 tile
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat x0 = sfpi::dst_reg[G_OFF + 0];
        sfpi::vFloat x1 = sfpi::dst_reg[G_OFF + 1];
        x0 = sfpi::setsgn(x0, 1) * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
        x1 = sfpi::setsgn(x1, 1) * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
        x0 = sfpi::max(x0, 0.0f);
        x1 = sfpi::max(x1, 0.0f);
        sfpi::vFloat z0 = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(x0));
        sfpi::vFloat z1 = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(x1));
        sfpi::vInt ep0 = sfpi::exexp(z0, sfpi::ExponentMode::Biased);
        sfpi::vInt ep1 = sfpi::exexp(z1, sfpi::ExponentMode::Biased);
        sfpi::vFloat m0 = sfpi::setexp(z0, 127);
        sfpi::vFloat m1 = sfpi::setexp(z1, 127);
        sfpi::vFloat c = -8.009345271e-03f;
        sfpi::vFloat q0 = m0 * sfpi::vConstFloatPrgm2 + c;
        sfpi::vFloat q1 = m1 * sfpi::vConstFloatPrgm2 + c;
        c = 4.777769446e-01f;
        q0 = q0 * m0 + c;
        q1 = q1 * m1 + c;
        c = 4.522200000e-01f;
        q0 = q0 * m0 + c;
        q1 = q1 * m1 + c;
        sfpi::vFloat e0 = sfpi::setexp(q0, ep0);
        sfpi::vFloat e1 = sfpi::setexp(q1, ep1);
        sfpi::vFloat d0 = e0 + 1.0f;
        sfpi::vFloat d1 = e1 + 1.0f;
        sfpi::vFloat y0 = sfpi::approx_recip(d0);
        sfpi::vFloat y1 = sfpi::approx_recip(d1);
        d0 = d0 * y0 - 2.0f;
        d1 = d1 * y1 - 2.0f;
        y0 = y0 * -d0;
        y1 = y1 * -d1;
        e0 = e0 * y0;
        e1 = e1 * y1;
        sfpi::vFloat g0 = sfpi::dst_reg[G_OFF + 0];
        sfpi::vFloat g1 = sfpi::dst_reg[G_OFF + 1];
        sfpi::vFloat a0 = sfpi::setsgn(g0, 0);
        sfpi::vFloat a1 = sfpi::setsgn(g1, 0);
        e0 = a0 * e0;
        e1 = a1 * e1;
        g0 = g0 + a0;
        g1 = g1 + a1;
        e0 = g0 * 0.5f - e0;
        e1 = g1 * 0.5f - e1;
        sfpi::vFloat u0 = sfpi::dst_reg[0];
        sfpi::vFloat u1 = sfpi::dst_reg[1];
        sfpi::dst_reg[0] = u0 * e0;
        sfpi::dst_reg[1] = u1 * e1;
        sfpi::dst_reg += 2;
    }
}

// Fast 2-row interleaved softmax exp(x) for x <= 0 with LREG12-14 hoisted constants (max rel err 1.6e-4)
inline void w5_exp21_fast_init() {
    w5_load_prgm3<0x3fb8aa3bu, 0x42fe0000u, 0x3d9fccb7u>();
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void w5_exp21_fast() {
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat x0 = sfpi::dst_reg[0] * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
        sfpi::vFloat x1 = sfpi::dst_reg[1] * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
        x0 = sfpi::max(x0, 0.0f);
        x1 = sfpi::max(x1, 0.0f);
        sfpi::vFloat z0 = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(x0));
        sfpi::vFloat z1 = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(x1));
        sfpi::vInt ep0 = sfpi::exexp(z0, sfpi::ExponentMode::Biased);
        sfpi::vInt ep1 = sfpi::exexp(z1, sfpi::ExponentMode::Biased);
        sfpi::vFloat m0 = sfpi::setexp(z0, 127);
        sfpi::vFloat m1 = sfpi::setexp(z1, 127);
        sfpi::vFloat c = -8.009345271e-03f;
        sfpi::vFloat q0 = m0 * sfpi::vConstFloatPrgm2 + c;
        sfpi::vFloat q1 = m1 * sfpi::vConstFloatPrgm2 + c;
        c = 4.777769446e-01f;
        q0 = q0 * m0 + c;
        q1 = q1 * m1 + c;
        c = 4.522200000e-01f;
        q0 = q0 * m0 + c;
        q1 = q1 * m1 + c;
        sfpi::dst_reg[0] = sfpi::setexp(q0, ep0);
        sfpi::dst_reg[1] = sfpi::setexp(q1, ep1);
        sfpi::dst_reg += 2;
    }
}

// Fast 2-row interleaved reciprocal (SFPARECIP + 1 Newton step -> 14-bit exact)
inline void w5_recip_fast_init() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, 0x4000u, 0x0000u);  // 2.0f
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void w5_recip_fast() {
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

// Fast 2-row interleaved rsqrt (magic seed + 2 Newton steps -> ~20-bit exact)
inline void w5_rsqrt_fast_init() {
    w5_load_prgm3<0x5f3759dfu, 0x3fc00000u, 0xbf000000u>();
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void w5_rsqrt_fast() {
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

// Fused 1-pass RMSNorm rsqrt(x * scale + eps)
template <uint32_t SCALE_BITS, uint32_t EPS_BITS, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void w5_rms_rsqrt_fast() {
    constexpr float sc_f = __builtin_bit_cast(float, SCALE_BITS);
    constexpr float ep_f = __builtin_bit_cast(float, EPS_BITS);
    const sfpi::vFloat c_sc = sc_f;
    const sfpi::vFloat c_ep = ep_f;
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat x0 = sfpi::dst_reg[0] * c_sc + c_ep;
        sfpi::vFloat x1 = sfpi::dst_reg[1] * c_sc + c_ep;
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
