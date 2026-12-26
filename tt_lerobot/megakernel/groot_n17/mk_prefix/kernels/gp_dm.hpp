// SPDX-License-Identifier: Apache-2.0
//
// Shared data-movement helpers for GR00T-N1.7 Stage 2A (GR00T_PREFIX) NCRISC and BRISC.
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "gp_defs.hpp"

namespace gpx {

constexpr uint32_t C = get_compile_time_arg_val(CT_C);
constexpr uint32_t SLOTS = get_compile_time_arg_val(CT_SLOTS);
constexpr uint32_t T8 = 1088;
constexpr uint32_t T16 = 2048;
constexpr uint32_t T32 = 4096;
constexpr uint32_t PAGE_BYTES = PAGE_TILES * T8;
constexpr uint32_t STAGE_M = MT | 1u;  // odd stride (17) avoids DRAM bank aliasing!

FORCE_INLINE uint32_t rt(uint32_t i) { return get_arg_val<uint32_t>(i); }
FORCE_INLINE uint32_t ca(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

FORCE_INLINE uint32_t cb_base(uint32_t cb) {
    const auto& i = get_local_cb_interface(cb);
    return (i.fifo_limit - i.fifo_size) << cb_addr_shift;
}
FORCE_INLINE uint32_t sync_addr(uint32_t w) { return cb_base(CB_SYNC) + w * SYNC_STRIDE; }
FORCE_INLINE volatile tt_l1_ptr uint32_t* sync_ptr(uint32_t w) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync_addr(w));
}
FORCE_INLINE uint32_t sync_read(uint32_t w) {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    return *sync_ptr(w);
}

FORCE_INLINE uint64_t mcast_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    if (noc_index == 0) {
        return NOC_MULTICAST_ADDR(
            DYNAMIC_NOC_X(0, x0), DYNAMIC_NOC_Y(0, y0), DYNAMIC_NOC_X(0, x1), DYNAMIC_NOC_Y(0, y1), addr);
    }
    return NOC_MULTICAST_ADDR(
        DYNAMIC_NOC_X(1, x1), DYNAMIC_NOC_Y(1, y1), DYNAMIC_NOC_X(1, x0), DYNAMIC_NOC_Y(1, y0), addr);
}

FORCE_INLINE uint32_t ring_outstanding_tiles() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    const uint16_t r = (uint16_t)get_cb_tiles_received_ptr(CB_W)[0];
    const uint16_t a = (uint16_t)reg_read((uintptr_t)get_cb_tiles_acked_ptr(CB_W));
    return (uint16_t)(r - a);
}

FORCE_INLINE void wait_go(uint32_t sem) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
    WAYPOINT("WAIT");
    while (true) {
        invalidate_l1_cache();
        if (*p >= 1) {
            break;
        }
    }
}

FORCE_INLINE uint32_t spage(uint32_t l, uint32_t hh, uint32_t row) {
    return ((l & 1u) * NHH + hh) * STAGE_M + row;
}

}  // namespace gpx
