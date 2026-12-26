// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// FineART-VLA Stage 3B (SUBTASK_DECODE): data-movement helpers shared by dec_ncrisc.cpp and dec_brisc.cpp.
#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/waypoint.h"
#include "internal/circular_buffer_interface.h"
#include "dec_defs.hpp"

#ifndef NOINL
#define NOINL __attribute__((noinline, noclone))
#endif
#define DEC_OS __attribute__((noinline, noclone, optimize("Os")))

namespace dec {

FORCE_INLINE uint32_t rta(uint32_t i) { return get_arg_val<uint32_t>(i); }
FORCE_INLINE uint32_t cra(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

FORCE_INLINE uint32_t cbase(uint32_t cb) {
    const auto& iface = get_local_cb_interface(cb);
    return (iface.fifo_limit - iface.fifo_size) << cb_addr_shift;
}

FORCE_INLINE uint32_t cb_free(uint32_t cb) {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    const uint16_t received = (uint16_t)get_cb_tiles_received_ptr(cb)[0];
    const uint16_t acked = (uint16_t)reg_read((uintptr_t)get_cb_tiles_acked_ptr(cb));
    return (uint16_t)(get_local_cb_interface(cb).fifo_num_pages - (uint16_t)(received - acked));
}

FORCE_INLINE uint32_t ds_addr(uint32_t w) { return cbase(CB_SYNC) + w * DSTRIDE; }
FORCE_INLINE volatile tt_l1_ptr uint32_t* ds_ptr(uint32_t w) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ds_addr(w));
}
FORCE_INLINE uint32_t ds_read(uint32_t w) {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    return *ds_ptr(w);
}

#define DWAIT_GE(word, value, tag)   \
    do {                             \
        WAYPOINT(tag);               \
        const uint32_t _v = (value); \
        while (ds_read(word) < _v) { \
        }                            \
    } while (0)

FORCE_INLINE uint64_t dmcast(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    if (noc_index == 0) {
        return NOC_MULTICAST_ADDR(
            DYNAMIC_NOC_X(0, x0), DYNAMIC_NOC_Y(0, y0), DYNAMIC_NOC_X(0, x1), DYNAMIC_NOC_Y(0, y1), addr);
    }
    return NOC_MULTICAST_ADDR(
        DYNAMIC_NOC_X(1, x1), DYNAMIC_NOC_Y(1, y1), DYNAMIC_NOC_X(1, x0), DYNAMIC_NOC_Y(1, y0), addr);
}

FORCE_INLINE void dinc(uint32_t x, uint32_t y, uint32_t w, uint32_t n = 1) {
    noc_semaphore_inc(get_noc_addr(x, y, ds_addr(w)), n);
}

FORCE_INLINE void dmcast_flag(
    uint32_t x0,
    uint32_t y0,
    uint32_t x1,
    uint32_t y1,
    uint32_t ndst,
    uint32_t src,
    uint32_t dst,
    uint32_t bytes,
    uint32_t src_word,
    uint32_t flag_word,
    uint32_t value) {
    if (bytes) {
        noc_async_write_multicast(src, dmcast(x0, y0, x1, y1, dst), bytes, ndst, true);
        noc_async_writes_flushed();
    }
    *ds_ptr(src_word) = value;
    noc_semaphore_set_multicast(ds_addr(src_word), dmcast(x0, y0, x1, y1, ds_addr(flag_word)), ndst);
    noc_async_writes_flushed();
}

// Monotonic signed int32 ordering for IEEE-754 finite fp32 bits (exact float argmax in 2 integer ops!)
FORCE_INLINE int32_t f32_ordered(uint32_t bits) {
    return (bits & 0x80000000u) ? static_cast<int32_t>(bits ^ 0x7FFFFFFFu) : static_cast<int32_t>(bits);
}

struct DCore {
    uint32_t ci, y, role, pkind, pj, owner_m, lm_tile0, lm_groups;
    uint32_t bank, off8, pages8, off_lm, pages_lm;
    uint32_t col0x, col0y, row0x, row0y, nocx, nocy, col_y0, col_y1;
    uint32_t col_nocy[8];
    bool has(uint32_t b) const { return (role & b) != 0; }
};

DEC_OS void load_dcore(DCore& c) {
    c.ci = rta(DA_CI);
    c.y = rta(DA_Y);
    c.role = rta(DA_ROLE);
    c.pkind = rta(DA_PKIND);
    c.pj = rta(DA_PJ);
    c.owner_m = rta(DA_OWNER_M);
    c.lm_tile0 = rta(DA_LM_TILE0);
    c.lm_groups = rta(DA_LM_GROUPS);
    c.bank = rta(DA_BANK);
    c.off8 = rta(DA_OFF8);
    c.pages8 = rta(DA_PAGES8);
    c.off_lm = rta(DA_OFF_LM);
    c.pages_lm = rta(DA_PAGES_LM);
    c.col0x = rta(DA_COL0X);
    c.col0y = rta(DA_COL0Y);
    c.row0x = rta(DA_ROW0X);
    c.row0y = rta(DA_ROW0Y);
    c.nocx = rta(DA_NOCX);
    c.nocy = rta(DA_NOCY);
    c.col_y0 = rta(DA_COL_Y0);
    c.col_y1 = rta(DA_COL_Y1);
    for (uint32_t i = 0; i < 8; ++i) {
        c.col_nocy[i] = rta(DA_NOCY0 + i);
    }
}

FORCE_INLINE void prefix_chunk_range(uint32_t ptv, uint32_t ch, uint32_t& k0, uint32_t& nk) {
    const uint32_t q = ptv / N_PRE_CH;
    const uint32_t r = ptv % N_PRE_CH;
    k0 = ch * q + (ch < r ? ch : r);
    nk = q + (ch < r ? 1 : 0);
}

}  // namespace dec
