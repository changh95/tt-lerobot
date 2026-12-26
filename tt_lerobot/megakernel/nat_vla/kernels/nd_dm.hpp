// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (NAT_DECODE) shared Data-Movement helpers for BRISC and NCRISC.
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "nat_common.hpp"
#include "nd_defs.hpp"

namespace nd {

using nat::cbase;
using nat::cb_free;
using nat::cra;
using nat::f32_ordered;
using nat::mcast_addr;
using nat::rta;

FORCE_INLINE uint32_t ds_addr(uint32_t w) { return cbase(CB_SYNC) + w * DSTRIDE; }
FORCE_INLINE volatile tt_l1_ptr uint32_t* ds_ptr(uint32_t w) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ds_addr(w));
}
FORCE_INLINE uint32_t ds_read(uint32_t w) {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    return *ds_ptr(w);
}
FORCE_INLINE void dinc(uint32_t x, uint32_t y, uint32_t w, uint32_t n = 1) {
    noc_semaphore_inc(get_noc_addr(x, y, ds_addr(w)), n);
}
FORCE_INLINE void dwait_ge(uint32_t w, uint32_t v) {
    while (ds_read(w) < v) {
    }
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
    uint32_t src_w,
    uint32_t flg_w,
    uint32_t val) {
    if (bytes) {
        noc_async_write_multicast(src, mcast_addr(x0, y0, x1, y1, dst), bytes, ndst, true);
        noc_async_writes_flushed();
    }
    *ds_ptr(src_w) = val;
    noc_semaphore_set_multicast(ds_addr(src_w), mcast_addr(x0, y0, x1, y1, ds_addr(flg_w)), ndst);
    noc_async_writes_flushed();
}

struct DCore {
    uint32_t ci, y, role, owner_m, lm_tile0, lm_tiles;
    uint32_t row0x, row0y, nocx, nocy;
    uint32_t nocy_col[8];
    bool has(uint32_t b) const { return (role & b) != 0u; }
};

NAT_OS void load_dcore(DCore& c) {
    c.ci = rta(DA_CI);
    c.y = rta(DA_Y);
    c.role = rta(DA_ROLE);
    c.owner_m = rta(DA_OWNER_M);
    c.lm_tile0 = rta(DA_LM_TILE0);
    c.lm_tiles = rta(DA_LM_TILES);
    c.row0x = rta(DA_ROW0X);
    c.row0y = rta(DA_ROW0Y);
    c.nocx = rta(DA_NOCX);
    c.nocy = rta(DA_NOCY);
    for (uint32_t yy = 0; yy < 8; ++yy) {
        c.nocy_col[yy] = rta(DA_NOCY0 + yy);
    }
}

}  // namespace nd
