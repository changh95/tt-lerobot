// SPDX-License-Identifier: Apache-2.0
//
// Shared Blackhole primitives for the modular LingBot-VA persistent megakernel stages
// (LVA_VIDEO_LOOP, LVA_ACTION_LOOP, LVA_VIDEO_COMMIT, LVA_ACTION_COMMIT):
//   - CB re-pointing into a contiguous L1 arena
//   - Hardware CB acked-tile polling for double-buffered K-block multicast pipelining
//   - Blackhole NoC-0 / NoC-1 multicast coordinate translation
#pragma once
#include <cstdint>

#define LVA_NOINL __attribute__((noinline, noclone))
#define LVA_OS __attribute__((noinline, noclone, optimize("Os")))
#define LVA_HOT __attribute__((noinline, noclone, flatten))

namespace lva {

constexpr uint32_t T16 = 2048;
constexpr uint32_t T8 = 1088;
constexpr uint32_t T32 = 4096;
constexpr uint32_t N_BANKS = 8;

// Static resident constant tile indices (loaded once at boot into CB_CONST)
constexpr uint32_t CST_ONES = 0;   // all 1.0
constexpr uint32_t CST_IDENT = 1;  // identity I_32
constexpr uint32_t CST_ZERO = 2;   // all 0.0
constexpr uint32_t CST_L0 = 3;     // 1.0 in cols 0..7
constexpr uint32_t CST_L1 = 4;     // 1.0 in cols 8..15
constexpr uint32_t CST_B0 = 5;     // 1.0 in row 0 (all cols)
constexpr uint32_t CST_B1 = 6;     // 1.0 in row 8 (all cols)
constexpr uint32_t CST_E0 = 7;     // 7..12: 1.0 in col k (k=0..5) -> extract t=t_s mod row k
constexpr uint32_t CST_E6 = 13;    // 13..18: 1.0 in col 6+k (k=0..5) -> extract t=0 mod row 6+k
constexpr uint32_t CST_EF0 = 19;   // 19..24: col 6+k on rows 0..3, col k on rows 4..31 (Action is_first)
constexpr uint32_t CST_ACT_MSK = 25; // cols 0..15 = 0.0, cols 16..31 = -1e4 (Action half-valid KV mask!)
constexpr uint32_t CST_R0 = 26;      // 26..41: 1.0 in row k (k=0..15, all cols) -> extract compact stat col k
constexpr uint32_t CST_N = 42;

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

FORCE_INLINE uint16_t cb_acked(uint32_t cb) {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    return (uint16_t)reg_read((uintptr_t)get_cb_tiles_acked_ptr(cb));
}

FORCE_INLINE uint32_t cb_free(uint32_t cb) {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    const uint16_t received = (uint16_t)get_cb_tiles_received_ptr(cb)[0];
    const uint16_t acked = (uint16_t)reg_read((uintptr_t)get_cb_tiles_acked_ptr(cb));
    return (uint16_t)(get_local_cb_interface(cb).fifo_num_pages - (uint16_t)(received - acked));
}

FORCE_INLINE void wait_cb_acked_delta(uint32_t cb, uint16_t ack0, uint16_t need) {
    while ((uint16_t)(cb_acked(cb) - ack0) < need) {
    }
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

}  // namespace lva
