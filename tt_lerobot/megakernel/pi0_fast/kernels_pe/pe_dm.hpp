// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// pi0_fast standalone prefix engine: data-movement helpers shared by BRISC and NCRISC.
#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/waypoint.h"
#include "pe_common.hpp"

namespace pe {

FORCE_INLINE uint32_t rta(uint32_t i) { return get_arg_val<uint32_t>(i); }
FORCE_INLINE uint32_t cra(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

FORCE_INLINE uint32_t cb_free(uint32_t cb) {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    const uint16_t received = (uint16_t)get_cb_tiles_received_ptr(cb)[0];
    const uint16_t acked = (uint16_t)reg_read((uintptr_t)get_cb_tiles_acked_ptr(cb));
    return (uint16_t)(get_local_cb_interface(cb).fifo_num_pages - (uint16_t)(received - acked));
}

FORCE_INLINE uint32_t ps_addr(uint32_t w) { return cbase(P_SYNC) + w * PSTRIDE; }
FORCE_INLINE volatile tt_l1_ptr uint32_t* ps_ptr(uint32_t w) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ps_addr(w));
}
FORCE_INLINE uint32_t ps_read(uint32_t w) {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    return *ps_ptr(w);
}

FORCE_INLINE void ps_dbg(uint32_t op, uint32_t phase, uint32_t a = 0, uint32_t b = 0) {
    if (noc_index == 0) {
        *ps_ptr(PS_DBG) = op;
        *ps_ptr(PS_DBG + 1) = phase;
        *ps_ptr(PS_DBG + 2) = a;
        *ps_ptr(PS_DBG + 3) = b;
    } else {
        *ps_ptr(PS_DBG + 4) = op;
        *ps_ptr(PS_DBG + 5) = phase;
    }
}

FORCE_INLINE void wait_credits(uint32_t word0, uint32_t n, const uint32_t* base, uint32_t add) {
    for (uint32_t r = 0; r < n; ++r) {
        while (ps_read(word0 + r) < base[r] + add) {
        }
    }
}

#define PWAIT_GE(word, value, tag)   \
    do {                             \
        WAYPOINT(tag);               \
        const uint32_t _v = (value); \
        while (ps_read(word) < _v) { \
        }                            \
    } while (0)

constexpr uint32_t OP_WORDS = sizeof(Op) / 4, LAY_WORDS = sizeof(Lay) / 4;
static_assert(4 * (OP_WORDS + LAY_WORDS) <= (PS_WORDS - PS_SHARE) * PSTRIDE, "(Op, Lay) overflow PS_SHARE");
FORCE_INLINE void share_oplay(const Op& o, const Lay& L, uint32_t k) {
    volatile tt_l1_ptr uint32_t* d = ps_ptr(PS_SHARE);
    const uint32_t* s = reinterpret_cast<const uint32_t*>(&o);
    for (uint32_t i = 0; i < OP_WORDS; ++i) {
        d[i] = s[i];
    }
    s = reinterpret_cast<const uint32_t*>(&L);
    for (uint32_t i = 0; i < LAY_WORDS; ++i) {
        d[OP_WORDS + i] = s[i];
    }
    asm volatile("fence" ::: "memory");
    *ps_ptr(PS_OPK) = k + 1;
}
FORCE_INLINE void take_oplay(Op& o, Lay& L, uint32_t k) {
    PWAIT_GE(PS_OPK, k + 1, "POPK");
    volatile tt_l1_ptr uint32_t* d = ps_ptr(PS_SHARE);
    uint32_t* s = reinterpret_cast<uint32_t*>(&o);
    for (uint32_t i = 0; i < OP_WORDS; ++i) {
        s[i] = d[i];
    }
    s = reinterpret_cast<uint32_t*>(&L);
    for (uint32_t i = 0; i < LAY_WORDS; ++i) {
        s[i] = d[OP_WORDS + i];
    }
}

FORCE_INLINE uint64_t pmcast(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    if (noc_index == 0) {
        return NOC_MULTICAST_ADDR(
            DYNAMIC_NOC_X(0, x0), DYNAMIC_NOC_Y(0, y0), DYNAMIC_NOC_X(0, x1), DYNAMIC_NOC_Y(0, y1), addr);
    }
    return NOC_MULTICAST_ADDR(
        DYNAMIC_NOC_X(1, x1), DYNAMIC_NOC_Y(1, y1), DYNAMIC_NOC_X(1, x0), DYNAMIC_NOC_Y(1, y0), addr);
}

FORCE_INLINE void inc_word(uint32_t x, uint32_t y, uint32_t w, uint32_t n = 1) {
    noc_semaphore_inc(get_noc_addr(x, y, ps_addr(w)), n);
}

FORCE_INLINE void mcast_flag(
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
        noc_async_write_multicast(src, pmcast(x0, y0, x1, y1, dst), bytes, ndst, true);
        noc_async_writes_flushed();
    }
    *ps_ptr(src_word) = value;
    noc_semaphore_set_multicast(ps_addr(src_word), pmcast(x0, y0, x1, y1, ps_addr(flag_word)), ndst);
    noc_async_writes_flushed();
}

struct Core {
    uint32_t x, y, lin, wfx, wfy, ifx, ify, hubx, huby, colx, rowy, rowx0, rowx1, gx0, gy0, gx1, gy1;
    uint32_t nocy[GRID_Y];
    bool is_hub() const { return x == HUB_X && y == HUB_Y; }
};

PE_OS void load_core(Core& c) {
    c.x = rta(PR_X);
    c.y = rta(PR_Y);
    c.lin = rta(PR_LIN);
    c.wfx = rta(PR_WFX);
    c.wfy = rta(PR_WFY);
    c.ifx = rta(PR_IFX);
    c.ify = rta(PR_IFY);
    c.hubx = rta(PR_HUBX);
    c.huby = rta(PR_HUBY);
    c.colx = rta(PR_COLX);
    c.rowy = rta(PR_ROWY);
    c.rowx0 = rta(PR_ROWX0);
    c.rowx1 = rta(PR_ROWX1);
    c.gx0 = rta(PR_GX0);
    c.gy0 = rta(PR_GY0);
    c.gx1 = rta(PR_GX1);
    c.gy1 = rta(PR_GY1);
    for (uint32_t i = 0; i < GRID_Y; ++i) {
        c.nocy[i] = rta(PR_NOCY0 + i);
    }
}

FORCE_INLINE bool mm_compute(const Op& o, const Core& c) { return c.y < o.nb; }
FORCE_INLINE bool mm_wfeeder(const Op& o, const Core& c) { return c.y == WF_Y; }
FORCE_INLINE bool mm_ifeeder(const Op& o, const Core& c) { return c.y == IF_Y && c.x < o.nb; }

}  // namespace pe
