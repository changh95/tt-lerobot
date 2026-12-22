// SPDX-License-Identifier: Apache-2.0
//
// Shared Blackhole primitives for the modular G0.5 persistent megakernel stages
// (G05_VISION, G05_PREFIX, G05_EXPERT):
//   - CB re-pointing into a contiguous L1 arena
//   - Blackhole NoC-0 / NoC-1 multicast helpers with proper write-flush ordering
//   - Constant tile indices shared across stages
#pragma once
#include <cstdint>

#define G05_NOINL __attribute__((noinline, noclone))
#define G05_OS __attribute__((noinline, noclone, optimize("Os")))
#define G05_HOT __attribute__((noinline, noclone, flatten))

namespace g05 {

constexpr uint32_t T16 = 2048;
constexpr uint32_t T8 = 1088;
constexpr uint32_t T32 = 4096;
constexpr uint32_t N_BANKS = 8;

// Static resident constant tile indices (loaded once at boot into CB_CONST):
// Basic constants (Stages 1 & 3 load CST_BASIC_N = 3; Stage 2 loads CST_GDN_N = 12)
constexpr uint32_t CST_ONES = 0;         // all 1.0
constexpr uint32_t CST_IDENT = 1;        // 32x32 identity
constexpr uint32_t CST_ZERO = 2;         // all 0.0
constexpr uint32_t CST_BASIC_N = 3;
// GatedDeltaNet constants (Stage 2 CB_CONST):
constexpr uint32_t CST_S1 = 3;           // sub-diagonal shift by 1: S1[r, r-1] = 1 for r >= 1
constexpr uint32_t CST_S2 = 4;           // sub-diagonal shift by 2: S2[r, r-2] = 1 for r >= 2
constexpr uint32_t CST_S3 = 5;           // sub-diagonal shift by 3: S3[r, r-3] = 1 for r >= 3
constexpr uint32_t CST_T1 = 6;           // prev-tile wrap by 1: T1[0, 31] = 1
constexpr uint32_t CST_T2 = 7;           // prev-tile wrap by 2: T2[0, 30] = T2[1, 31] = 1
constexpr uint32_t CST_T3 = 8;           // prev-tile wrap by 3: T3[0, 29] = T3[1, 30] = T3[2, 31] = 1
constexpr uint32_t CST_L_ONES = 9;       // lower-triangular all 1.0 (r >= c)
constexpr uint32_t CST_LAST_ROW = 10;    // col 31 = 1.0, others = 0.0 -> LAST_ROW @ X broadcasts row 31!
constexpr uint32_t CST_UP_NEG = 11;      // strictly upper triangular (r < c) = -1e4, else 0.0
constexpr uint32_t CST_GDN_N = 12;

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

FORCE_INLINE uint64_t mcast_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    if (noc_index == 0) {
        return NOC_MULTICAST_ADDR(
            DYNAMIC_NOC_X(0, x0), DYNAMIC_NOC_Y(0, y0), DYNAMIC_NOC_X(0, x1), DYNAMIC_NOC_Y(0, y1), addr);
    }
    return NOC_MULTICAST_ADDR(
        DYNAMIC_NOC_X(1, x1), DYNAMIC_NOC_Y(1, y1), DYNAMIC_NOC_X(1, x0), DYNAMIC_NOC_Y(1, y0), addr);
}

#endif  // COMPILE_FOR_TRISC

}  // namespace g05
