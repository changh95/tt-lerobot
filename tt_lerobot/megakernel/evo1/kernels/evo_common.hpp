// SPDX-License-Identifier: Apache-2.0
//
// Shared Blackhole primitives for the modular EVO-1 persistent megakernel stages
// (EVO_VISION, EVO_PREFIX, EVO_EXPERT):
//   - CB re-pointing into a contiguous L1 arena
//   - Blackhole NoC-0 / NoC-1 multicast helpers with proper write-flush ordering
//   - Fast exact-erf Horner SFPI GELU (<3.5e-4 max error) & branchless SFPI ReLU
#pragma once
#include <cstdint>

#define EVO_NOINL __attribute__((noinline, noclone))
#define EVO_OS __attribute__((noinline, noclone, optimize("Os")))
#define EVO_HOT __attribute__((noinline, noclone, flatten))

#if defined(COMPILE_FOR_TRISC) && defined(TRISC_MATH)
namespace ckernel::sfpu {

// Degree-8 Chebyshev minimax Horner polynomial for exact erf GELU:
//   gelu(x) = (x + |x|) * 0.5 - |x| * P(min(|x|, 4.5)), max abs error 3.4e-4 on [-10, 10]
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void evo_gelu_fast() {
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat t0 = sfpi::dst_reg[0];
        sfpi::vFloat t1 = sfpi::dst_reg[1];
        t0 = sfpi::setsgn(t0, 0);
        t1 = sfpi::setsgn(t1, 0);
        v_if(t0 > 4.5f) { t0 = 4.5f; }
        v_endif;
        v_if(t1 > 4.5f) { t1 = 4.5f; }
        v_endif;
        sfpi::vFloat q0 = t0 * 4.543229704e-05f + -7.975219289e-04f;
        sfpi::vFloat q1 = t1 * 4.543229704e-05f + -7.975219289e-04f;
        q0 = q0 * t0 + 5.122000347e-03f;
        q1 = q1 * t1 + 5.122000347e-03f;
        q0 = q0 * t0 + -1.211683014e-02f;
        q1 = q1 * t1 + -1.211683014e-02f;
        q0 = q0 * t0 + -1.008270473e-02f;
        q1 = q1 * t1 + -1.008270473e-02f;
        q0 = q0 * t0 + 8.352333649e-02f;
        q1 = q1 * t1 + 8.352333649e-02f;
        q0 = q0 * t0 + -9.949810216e-03f;
        q1 = q1 * t1 + -9.949810216e-03f;
        q0 = q0 * t0 + -3.969721434e-01f;
        q1 = q1 * t1 + -3.969721434e-01f;
        q0 = q0 * t0 + 4.999395889e-01f;
        q1 = q1 * t1 + 4.999395889e-01f;
        q0 = t0 * q0;
        q1 = t1 * q1;
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = (x0 + sfpi::setsgn(x0, 0)) * 0.5f - q0;
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        sfpi::dst_reg[1] = (x1 + sfpi::setsgn(x1, 0)) * 0.5f - q1;
        sfpi::dst_reg += 2;
    }
}
inline void evo_gelu_fast_init() {}

// Branchless exact FP32 ReLU: (x + |x|) * 0.5f
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void evo_relu_fast() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = (x + sfpi::setsgn(x, 0)) * 0.5f;
        sfpi::dst_reg++;
    }
}
inline void evo_relu_fast_init() {}

// Fast branchless SFPI SiLU: silu(x) = relu(x) - |x| * e / (1 + e), e = exp(-|x|) in (0, 1]
// Uses exp_21f range reduction + degree-5 minimax Horner for 1/(1+e) on [0, 1] (max abs err 1.3e-5, zero recip!).
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void evo_silu_fast() {
    sfpi::vFloat c0 = EXP_21F_BF16_C0;
    sfpi::vFloat c1 = EXP_21F_BF16_C1;
    sfpi::vFloat c2 = EXP_21F_BF16_C2;
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat t = sfpi::setsgn(x, 0);
        sfpi::vFloat nt = sfpi::setsgn(x, 1);  // -|x| <= 0
        sfpi::vFloat e = _sfpu_exp_21f_bf16_<true>(nt, c0, c1, c2);
        sfpi::vFloat q = e * -1.109016687e-01f + 4.340958893e-01f;
        q = q * e + -7.848469615e-01f;
        q = q * e + 9.585866332e-01f;
        q = q * e + -9.969338775e-01f;
        q = q * e + 9.999624491e-01f;
        sfpi::dst_reg[0] = (x + t) * 0.5f - (t * e) * q;
        sfpi::dst_reg++;
    }
}
inline void evo_silu_fast_init() {}

}  // namespace ckernel::sfpu
#endif

namespace evo {

constexpr uint32_t T16 = 2048;
constexpr uint32_t T8 = 1088;
constexpr uint32_t T32 = 4096;
constexpr uint32_t N_BANKS = 8;

// Static resident constant tile indices (loaded once at boot into CB_CONST)
constexpr uint32_t CST_ONES = 0;   // all 1.0
constexpr uint32_t CST_IDENT = 1;  // 32x32 identity
constexpr uint32_t CST_ZERO = 2;   // all 0.0
constexpr uint32_t CST_VMASK = 3;  // col 0 = 0.0, cols 1..31 = -1e4 (for 1025-token Vision last tile!)
constexpr uint32_t CST_N = 4;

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

}  // namespace evo
