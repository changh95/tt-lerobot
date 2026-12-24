// SPDX-License-Identifier: Apache-2.0
//
// LaWAM LAM_DECODER megakernel: data-movement helpers shared by BRISC and NCRISC.
#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/waypoint.h"
#include "ld_defs.hpp"

namespace ldx {

constexpr uint32_t C = get_compile_time_arg_val(CT_C);
constexpr uint32_t SLOTS = get_compile_time_arg_val(CT_SLOTS);
constexpr uint32_t T8 = 1088, T16 = 2048, T32 = 4096;
constexpr uint32_t PAGE_BYTES = PAGE_TILES * T8;
constexpr uint32_t STAGE_PAGE = HD_T * T16;
static_assert(C >= 8 && C <= C_MAX, "grid columns");

FORCE_INLINE uint32_t rt(uint32_t i) { return get_arg_val<uint32_t>(i); }
FORCE_INLINE uint32_t ca(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

FORCE_INLINE uint32_t cb_base(uint32_t cb) {
    const auto& iface = get_local_cb_interface(cb);
    return (iface.fifo_limit - iface.fifo_size) << cb_addr_shift;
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

FORCE_INLINE uint32_t ring_outstanding_tiles(uint32_t cb = CB_W) {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    const uint16_t received = (uint16_t)get_cb_tiles_received_ptr(cb)[0];
    const uint16_t acked = (uint16_t)reg_read((uintptr_t)get_cb_tiles_acked_ptr(cb));
    return (uint16_t)(received - acked);
}

FORCE_INLINE void wait_go(uint32_t sem_go_addr) {
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go_addr);
    WAYPOINT("BGO ");
    while (true) {
        invalidate_l1_cache();
        if (*go >= 1) {
            break;
        }
    }
}

}  // namespace ldx
