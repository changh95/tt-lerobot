// SPDX-License-Identifier: Apache-2.0
//
// Shared data-movement helpers for GR00T-N1.7 Stage 3 (GR00T_DIT) NCRISC and BRISC.
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "gd_defs.hpp"

namespace gdx {

#define GD_NOINL __attribute__((noinline, noclone))
#define GD_OS __attribute__((noinline, noclone, optimize("Os")))

constexpr uint32_t T8 = 1088;
constexpr uint32_t T16 = 2048;
constexpr uint32_t T32 = 4096;
constexpr uint32_t PAGE_BYTES = PAGE_TILES * T8;

FORCE_INLINE uint32_t rta(uint32_t i) { return get_arg_val<uint32_t>(i); }
FORCE_INLINE uint32_t cra(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

FORCE_INLINE uint32_t cbase(uint32_t cb) {
    const auto& i = get_local_cb_interface(cb);
    return (i.fifo_limit - i.fifo_size) << cb_addr_shift;
}
FORCE_INLINE uint32_t cbytes(uint32_t cb) { return get_local_cb_interface(cb).fifo_size << cb_addr_shift; }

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

FORCE_INLINE uint32_t s_addr(uint32_t w) { return cbase(CB_SYNC) + w * SYNC_STRIDE; }
FORCE_INLINE volatile tt_l1_ptr uint32_t* s_ptr(uint32_t w) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_addr(w));
}
FORCE_INLINE uint32_t s_read(uint32_t w) {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    return *s_ptr(w);
}

}  // namespace gdx
