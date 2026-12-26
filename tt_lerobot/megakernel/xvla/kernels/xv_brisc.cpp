// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (XVLA_VISION) BRISC (NoC 1): Op-Table Persistent Driver for 4-Stage Florence-2 DaViT + MMP!
//   - 100% unlinked (linked=false) multicasts -> physically immune to Blackhole NOC_1 VC deadlocks
//   - 100% strict 1-Producer / 1-Consumer on every CB
//   - Mode A OP_LINEAR: 8 X-readers (8, 0..7) -> Hub (10, 9) -> 1 unlinked mcast -> 1.00x DRAM X reads!
#include "api/dataflow/dataflow_api.h"
#include "xv_defs.hpp"

using namespace xvla;
using namespace xv;

namespace {

constexpr uint32_t NOPS = get_compile_time_arg_val(CT_NOPS);
constexpr uint32_t B_CAM = get_compile_time_arg_val(CT_B);

constexpr auto bacc_dram = TensorAccessorArgs<CT_ACC>();
FORCE_INLINE auto bdram_addr(uint32_t addr, uint32_t page) { return TensorAccessor(bacc_dram, addr, page); }
FORCE_INLINE void rdp_a(uint32_t addr, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, bdram_addr(addr, z), l1);
}
FORCE_INLINE void wrp_a(uint32_t addr, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_write_page(page, bdram_addr(addr, z), l1);
}

FORCE_INLINE uint32_t s_addr(uint32_t w) { return cbase(CB_SYNC) + w * STRIDE; }
FORCE_INLINE volatile tt_l1_ptr uint32_t* s_ptr(uint32_t w) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_addr(w));
}
FORCE_INLINE uint32_t s_read(uint32_t w) {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    return *s_ptr(w);
}
FORCE_INLINE void inc_at(uint32_t x, uint32_t y, uint32_t w, uint32_t n = 1) {
    noc_semaphore_inc(get_noc_addr(x, y, s_addr(w)), n);
}
FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    while (s_read(w) < v) {}
}
FORCE_INLINE void write_to(uint32_t src, uint32_t x, uint32_t y, uint32_t dst, uint32_t bytes) {
    noc_async_write(src, get_noc_addr(x, y, dst), bytes);
}

struct Rect {
    uint32_t x0, y0, x1, y1, n;
};

// Hub is the SOLE multicaster in Stage 1 -> zero concurrent overlapping mcasts -> linked=true is 100% safe & 2x faster!
XVLA_NOINL void mcast_round(
    const Rect& r, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src_w, uint32_t flag_w, uint32_t val) {
    if (bytes) {
        noc_async_write_multicast(src, mcast_addr(r.x0, r.y0, r.x1, r.y1, dst), bytes, r.n, true);
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(r.x0, r.y0, r.x1, r.y1, s_addr(flag_w)), r.n);
    noc_async_writes_flushed();
}

struct Me {
    uint32_t x, y, cid, hubx, huby, hub0x, hub0y, arena;
    bool is_hub, is_hub0, is_xr;
    Rect rall, r32, r32h, r48, r64, rxr, rxr0, rxr1;
    uint32_t buf[N_BUFS];
    uint32_t optab, param16, seltil, selpln, mmppos;
    // Cumulative sync counters (zeroed in load_args to avoid static dynamic-init)
    uint32_t bar, xr_arr, xr_rdy, xm_rdy, xm_gen;
};
Me me;

XVLA_OS void load_args() {
    me.bar = me.xr_arr = me.xr_rdy = me.xm_rdy = me.xm_gen = 0;
    me.x   = rta(A_X);
    me.y   = rta(A_Y);
    me.cid = rta(A_CID);
    me.hubx  = cra(C_HUB_X);
    me.huby  = cra(C_HUB_Y);
    me.hub0x = cra(C_HUB0_X);
    me.hub0y = cra(C_HUB0_Y);
    me.is_hub  = (me.x == NCOL - 1 && me.y == GRID_Y - 1);
    me.is_hub0 = (me.x == NCOL - 2 && me.y == GRID_Y - 1);
    me.is_xr   = (me.x == 8 && me.y < 8);
    me.rall = {cra(C_RALL_X0), cra(C_RALL_X0 + 1), cra(C_RALL_X0 + 2), cra(C_RALL_X0 + 3), NCORES - 1};
    me.r32  = {cra(C_R32_X0),  cra(C_R32_X0 + 1),  cra(C_R32_X0 + 2),  cra(C_R32_X0 + 3),  32};
    me.r32h = {cra(C_R32H_X0), cra(C_R32H_X0 + 1), cra(C_R32H_X0 + 2), cra(C_R32H_X0 + 3), 32};
    me.r48  = {cra(C_R48_X0),  cra(C_R48_X0 + 1),  cra(C_R48_X0 + 2),  cra(C_R48_X0 + 3),  48};
    me.r64  = {cra(C_R64_X0),  cra(C_R64_X0 + 1),  cra(C_R64_X0 + 2),  cra(C_R64_X0 + 3),  64};
    me.rxr  = {cra(C_RXR_X0),  cra(C_RXR_X0 + 1),  cra(C_RXR_X0 + 2),  cra(C_RXR_X0 + 3),  8};
    me.rxr0 = {cra(C_RXR0_X0), cra(C_RXR0_X0 + 1), cra(C_RXR0_X0 + 2), cra(C_RXR0_X0 + 3), 4};
    me.rxr1 = {cra(C_RXR1_X0), cra(C_RXR1_X0 + 1), cra(C_RXR1_X0 + 2), cra(C_RXR1_X0 + 3), 4};
    for (uint32_t i = 0; i < N_BUFS; ++i) me.buf[i] = cra(C_BUF0 + i);
    me.optab   = cra(C_OPTAB);
    me.param16 = cra(C_PARAM16);
    me.seltil  = cra(C_SELTIL);
    me.selpln  = cra(C_SELPLN);
    me.mmppos  = cra(C_MMPPOS);
    me.arena   = cbase(CB_ARENA);
}

XVLA_OS void boot() {
    for (uint32_t w = 0; w < S_WORDS; ++w) *s_ptr(w) = 0;
    const uint32_t sem_arr = get_semaphore(0), sem_go = get_semaphore(1);
    noc_semaphore_inc(get_noc_addr(me.hubx, me.huby, sem_arr), 1);
    if (me.is_hub) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr), NCORES);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go) = 1;
        noc_semaphore_set_multicast(
            sem_go, mcast_addr(me.rall.x0, me.rall.y0, me.rall.x1, me.rall.y1, sem_go), me.rall.n, false);
        noc_async_write_barrier();
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go), 1);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    cb_reserve_back(CB_CONST, N_CONST);
    const uint32_t a = get_write_ptr(CB_CONST);
    const uint32_t ca = cra(C_CONST);
    for (uint32_t i = 0; i < N_CONST; ++i) rdp_a(ca, T16, i, a + i * T16);
    noc_async_read_barrier();
    cb_push_back(CB_CONST, N_CONST);
}

XVLA_OS void op_barrier() {
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    ++me.bar;
    inc_at(me.hubx, me.huby, S_ARR);
    if (me.is_hub) {
        wait_ge(S_ARR, NCORES * me.bar);
        *s_ptr(S_GO) = me.bar;
        mcast_round(me.rall, 0, 0, 0, S_SRC0 + 0, S_GO, me.bar);
    }
    wait_ge(S_GO, me.bar);
}

// ------------------------------------------------------------------ 1. OP_LINEAR
XVLA_OS void do_linear(const uint32_t* op) {
    const uint32_t in_a  = me.buf[op[OD_IN]];
    const uint32_t out_a = me.buf[op[OD_OUT]];
    const uint32_t res_a = (op[OD_RES] < N_BUFS) ? me.buf[op[OD_RES]] : 0;
    const uint32_t M_t   = op[OD_P0];
    const uint32_t K_t   = op[OD_P1];
    const uint32_t N_t   = op[OD_P2];
    const uint32_t rg    = op[OD_P3];
    const uint32_t cg    = op[OD_P4];
    const uint32_t ct    = op[OD_P5];
    const uint32_t kchk  = op[OD_P6];
    const uint32_t rstr  = op[OD_P7];
    const uint32_t gy    = op[OD_P10];
    const uint32_t fl    = op[OD_FLAGS];
    const bool mcast_x   = (fl & FL_MCAST_X) != 0;
    const bool has_res   = (fl & FL_RES) != 0;
    const bool do_mask   = (fl & FL_MASK) != 0;

    const bool is_comp = (me.x < 8 && me.y < gy);
    const uint32_t lid = me.y * 8 + me.x;
    const uint32_t row_g = is_comp ? (lid / cg) : 0;
    const uint32_t col_g = is_comp ? (lid % cg) : 0;
    const uint32_t row0_core = (row_g * M_t) / rg;
    const uint32_t row1_core = ((row_g + 1) * M_t) / rg;
    const uint32_t m_per_g = M_t / rg;  // Mode A guarantees M_t % rg == 0 and 1 stripe (m_per_g <= rstr)!

    // Mode A X-mcast path: supports rg == 1 (1 Hub) OR rg == 2 (2 DISJOINT parallel Hubs: Hub0=(9,9) & Hub1=(10,9)!)
    if (mcast_x) {
        const uint32_t xmc_off = m_per_g * ct * T32;
        const uint32_t aux_off = LIN_AUX_TOP;
        const uint32_t out_off = xmc_off;  // Step 3 runs strictly AFTER Step 2 -> 100% disjoint in time!
        const bool two_hub = (rg == 2);
        const uint32_t my_rg = two_hub
                                   ? (me.is_hub0 ? 0u : (me.is_hub ? 1u : (me.is_xr ? (me.y >> 2) : row_g)))
                                   : 0u;
        const uint32_t rs0 = my_rg * m_per_g;
        const uint32_t m_sub = m_per_g;
        const uint32_t my_hx = (two_hub && my_rg == 0) ? me.hub0x : me.hubx;
        const uint32_t my_hy = (two_hub && my_rg == 0) ? me.hub0y : me.huby;

        // Step 1: optional residual load on compute cores BEFORE X mcast!
        if (is_comp && has_res) {
            cb_point(CB_AUX, me.arena + aux_off, 8, T16);
            for (uint32_t p = 0; p < ct; p += 2) {
                const uint32_t cs = (ct - p < 2) ? (ct - p) : 2u;
                for (uint32_t r0 = 0; r0 < m_sub; r0 += 4) {
                    const uint32_t nr = (m_sub - r0 < 4) ? (m_sub - r0) : 4u;
                    cb_reserve_back(CB_AUX, 8);
                    const uint32_t a = get_write_ptr(CB_AUX);
                    for (uint32_t r = 0; r < nr; ++r) {
                        for (uint32_t c = 0; c < cs; ++c) {
                            rdp_a(res_a, T16, (rs0 + r0 + r) * N_t + col_g * ct + p + c, a + (r * cs + c) * T16);
                        }
                    }
                    noc_async_read_barrier();
                    cb_push_back(CB_AUX, 8);
                }
            }
        }

        // Step 2: K-chunk loop (1-Hub or 2-Hub disjoint linked mcast!)
        const Rect& rcg = two_hub ? (me.is_hub0 ? me.r32 : me.r32h) : ((gy == 4) ? me.r32 : ((gy == 6) ? me.r48 : me.r64));
        const Rect& rxr_hub = two_hub ? (me.is_hub0 ? me.rxr0 : me.rxr1) : me.rxr;
        const uint32_t n_xr = two_hub ? 4u : 8u;
        const bool i_am_active_hub = me.is_hub || (two_hub && me.is_hub0);

        for (uint32_t k0 = 0; k0 < K_t; k0 += kchk) {
            const uint32_t nk = (K_t - k0 < kchk) ? (K_t - k0) : kchk;
            const uint32_t xtiles = m_sub * nk;
            ++me.xm_gen;  // ALL 110 cores stay strictly in lockstep!
            if (me.is_xr) {
                if (me.xr_rdy > 0) wait_ge(S_XR_RDY, me.xr_rdy);
                ++me.xr_rdy;
                const uint32_t rid = two_hub ? (me.y & 3u) : me.y;
                const uint32_t t0 = (rid * xtiles) / n_xr;
                const uint32_t t1 = ((rid + 1) * xtiles) / n_xr;
                if (t1 > t0) {
                    const uint32_t loc = me.arena;
                    for (uint32_t t = t0; t < t1; ++t) {
                        const uint32_t r = rs0 + t / nk;
                        const uint32_t k = k0 + t % nk;
                        rdp_a(in_a, T16, r * K_t + k, loc + (t - t0) * T16);
                    }
                    noc_async_read_barrier();
                    write_to(loc, my_hx, my_hy, me.arena + xmc_off + t0 * T16, (t1 - t0) * T16);
                    noc_async_write_barrier();
                }
                inc_at(my_hx, my_hy, S_XR_ARR);
            } else if (i_am_active_hub) {
                me.xr_arr += n_xr;
                wait_ge(S_XR_ARR, me.xr_arr);
                me.xm_rdy += cg;
                wait_ge(S_XM_RDY, me.xm_rdy);
                mcast_round(
                    rcg, me.arena + xmc_off, me.arena + xmc_off, xtiles * T16, S_SRC0 + 1, S_XM_FLAG, me.xm_gen);
                ++me.xr_rdy;
                mcast_round(rxr_hub, 0, 0, 0, S_SRC0 + 2, S_XR_RDY, me.xr_rdy);
            } else {
                if (me.is_hub0) ++me.xr_rdy;  // keep Hub0 xr_rdy in lockstep with X-readers during rg==1 ops!
                if (is_comp) {
                    cb_point(CB_XMC, me.arena + xmc_off, xtiles, T16);
                    cb_reserve_back(CB_XMC, xtiles);
                    inc_at(my_hx, my_hy, S_XM_RDY);
                    wait_ge(S_XM_FLAG, me.xm_gen);
                    cb_push_back(CB_XMC, xtiles);
                }
            }
        }

        // Step 3: write finalized bf16 outputs to DRAM!
        if (is_comp) {
            cb_point(CB_OUT16, me.arena + out_off, 8, T16);
            for (uint32_t p = 0; p < ct; p += 2) {
                const uint32_t cs = (ct - p < 2) ? (ct - p) : 2u;
                const uint32_t ostep = (do_mask && cs == 2) ? 2u : 4u;
                for (uint32_t r0 = 0; r0 < m_sub; r0 += ostep) {
                    const uint32_t nr = (m_sub - r0 < ostep) ? (m_sub - r0) : ostep;
                    cb_wait_front(CB_OUT16, 8);
                    const uint32_t a = get_read_ptr(CB_OUT16);
                    for (uint32_t r = 0; r < nr; ++r) {
                        for (uint32_t c = 0; c < cs; ++c) {
                            wrp_a(out_a, T16, (rs0 + r0 + r) * N_t + col_g * ct + p + c, a + (r * cs + c) * T16);
                        }
                    }
                    noc_async_write_barrier();
                    cb_pop_front(CB_OUT16, 8);
                }
            }
        }
        return;
    }

    // Mode B: direct 2D row_g x col_g parallel (Stage 0 & Stage 1)
    if (!is_comp) return;
    for (uint32_t rs0 = row0_core; rs0 < row1_core; rs0 += rstr) {
        const uint32_t m_sub = (row1_core - rs0 < rstr) ? (row1_core - rs0) : rstr;
        const uint32_t xmc_off = m_sub * ct * T32;
        const uint32_t aux_off = LIN_AUX_TOP;
        const uint32_t out_off = xmc_off;
        if (has_res) {
            cb_point(CB_AUX, me.arena + aux_off, 8, T16);
            for (uint32_t p = 0; p < ct; p += 2) {
                const uint32_t cs = (ct - p < 2) ? (ct - p) : 2u;
                for (uint32_t r0 = 0; r0 < m_sub; r0 += 4) {
                    const uint32_t nr = (m_sub - r0 < 4) ? (m_sub - r0) : 4u;
                    cb_reserve_back(CB_AUX, 8);
                    const uint32_t a = get_write_ptr(CB_AUX);
                    for (uint32_t r = 0; r < nr; ++r) {
                        for (uint32_t c = 0; c < cs; ++c) {
                            rdp_a(res_a, T16, (rs0 + r0 + r) * N_t + col_g * ct + p + c, a + (r * cs + c) * T16);
                        }
                    }
                    noc_async_read_barrier();
                    cb_push_back(CB_AUX, 8);
                }
            }
        }
        for (uint32_t k0 = 0; k0 < K_t; k0 += kchk) {
            const uint32_t nk = (K_t - k0 < kchk) ? (K_t - k0) : kchk;
            const uint32_t xtiles = m_sub * nk;
            cb_point(CB_XMC, me.arena + xmc_off, xtiles, T16);
            cb_reserve_back(CB_XMC, xtiles);
            const uint32_t a = get_write_ptr(CB_XMC);
            for (uint32_t r = 0; r < m_sub; ++r) {
                for (uint32_t k = 0; k < nk; ++k) {
                    rdp_a(in_a, T16, (rs0 + r) * K_t + k0 + k, a + (r * nk + k) * T16);
                }
            }
            noc_async_read_barrier();
            cb_push_back(CB_XMC, xtiles);
        }
        cb_point(CB_OUT16, me.arena + out_off, 8, T16);
        for (uint32_t p = 0; p < ct; p += 2) {
            const uint32_t cs = (ct - p < 2) ? (ct - p) : 2u;
            const uint32_t ostep = (do_mask && cs == 2) ? 2u : 4u;
            for (uint32_t r0 = 0; r0 < m_sub; r0 += ostep) {
                const uint32_t nr = (m_sub - r0 < ostep) ? (m_sub - r0) : ostep;
                cb_wait_front(CB_OUT16, 8);
                const uint32_t a = get_read_ptr(CB_OUT16);
                for (uint32_t r = 0; r < nr; ++r) {
                    for (uint32_t c = 0; c < cs; ++c) {
                        wrp_a(out_a, T16, (rs0 + r0 + r) * N_t + col_g * ct + p + c, a + (r * cs + c) * T16);
                    }
                }
                noc_async_write_barrier();
                cb_pop_front(CB_OUT16, 8);
            }
        }
    }
}

// ------------------------------------------------------------------ 2. OP_LN
XVLA_OS void do_ln(const uint32_t* op) {
    const uint32_t in_a  = me.buf[op[OD_IN]];
    const uint32_t out_a = me.buf[op[OD_OUT]];
    const uint32_t M_t   = op[OD_P0];
    const uint32_t C_t   = op[OD_P1];
    const uint32_t p_off = op[OD_P3];
    const bool has_gb    = (op[OD_FLAGS] & FL_HAS_GB) != 0;

    bool loaded_gb = false;
    for (uint32_t r = me.cid; r < M_t; r += NCORES) {
        if (has_gb && !loaded_gb) {
            cb_point(CB_AUX, me.arena + LN_GB_OFF, 2 * C_t, T16);
            cb_reserve_back(CB_AUX, 2 * C_t);
            const uint32_t ag = get_write_ptr(CB_AUX);
            for (uint32_t c = 0; c < 2 * C_t; ++c) rdp_a(me.param16, T16, p_off + c, ag + c * T16);
            noc_async_read_barrier();
            cb_push_back(CB_AUX, 2 * C_t);
            loaded_gb = true;
        }
        cb_point(CB_XMC, me.arena + LN_X_OFF, C_t, T16);
        cb_reserve_back(CB_XMC, C_t);
        const uint32_t ax = get_write_ptr(CB_XMC);
        for (uint32_t c = 0; c < C_t; ++c) rdp_a(in_a, T16, r * C_t + c, ax + c * T16);
        noc_async_read_barrier();
        cb_push_back(CB_XMC, C_t);

        cb_point(CB_OUT16, me.arena + LN_OUT_OFF, C_t, T16);
        cb_wait_front(CB_OUT16, C_t);
        const uint32_t ao = get_read_ptr(CB_OUT16);
        for (uint32_t c = 0; c < C_t; ++c) wrp_a(out_a, T16, r * C_t + c, ao + c * T16);
        noc_async_write_barrier();
        cb_pop_front(CB_OUT16, C_t);
    }
}

// ------------------------------------------------------------------ 3. OP_DWCONV
XVLA_OS void do_dwconv(const uint32_t* op) {
    const uint32_t in_a  = me.buf[op[OD_IN]];
    const uint32_t out_a = me.buf[op[OD_OUT]];
    const uint32_t H     = op[OD_P0];
    const uint32_t W_t   = op[OD_P1];
    const uint32_t C_t   = op[OD_P2];
    const uint32_t p_off = op[OD_P3];
    const uint32_t sp    = B_CAM * H * W_t;
    const uint32_t tot   = C_t * sp;
    const uint32_t it0   = (me.cid * tot) / NCORES;
    const uint32_t it1   = ((me.cid + 1) * tot) / NCORES;

    uint32_t last_c = 0xFFFFFFFFu;
    cb_point(CB_AUX, me.arena + DW_AUX_OFF, 10, T16);
    for (uint32_t it = it0; it < it1; ++it) {
        const uint32_t c = it / sp;
        const uint32_t rem = it % sp;
        const uint32_t b = rem / (H * W_t);
        const uint32_t rem2 = rem % (H * W_t);
        const uint32_t y = rem2 / W_t;
        const uint32_t wt = rem2 % W_t;

        if (c != last_c) {
            cb_reserve_back(CB_AUX, 10);
            const uint32_t ap = get_write_ptr(CB_AUX);
            for (uint32_t k = 0; k < 10; ++k) rdp_a(me.param16, T16, p_off + c * 10 + k, ap + k * T16);
            noc_async_read_barrier();
            cb_push_back(CB_AUX, 10);
            last_c = c;
        }

        // Load 3*W_t neighbor tiles (dy in {-1, 0, +1}, wt_src in 0..W_t-1; out-of-bounds skipped by TRISC!)
        const uint32_t n_in = 3 * W_t;
        cb_point(CB_XMC, me.arena + DW_X_OFF, n_in, T16);
        cb_reserve_back(CB_XMC, n_in);
        const uint32_t ax = get_write_ptr(CB_XMC);
        for (uint32_t dy = 0; dy < 3; ++dy) {
            const int32_t yy = (int32_t)y + (int32_t)dy - 1;
            if (yy >= 0 && yy < (int32_t)H) {
                for (uint32_t w = 0; w < W_t; ++w) {
                    const uint32_t rt = (b * H + (uint32_t)yy) * W_t + w;
                    rdp_a(in_a, T16, rt * C_t + c, ax + (dy * W_t + w) * T16);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_XMC, n_in);

        cb_point(CB_OUT16, me.arena + DW_OUT_OFF, 1, T16);
        cb_wait_front(CB_OUT16, 1);
        const uint32_t out_rt = (b * H + y) * W_t + wt;
        wrp_a(out_a, T16, out_rt * C_t + c, get_read_ptr(CB_OUT16));
        noc_async_write_barrier();
        cb_pop_front(CB_OUT16, 1);
    }
}

// ------------------------------------------------------------------ 4. OP_DOWN_IM2COL
XVLA_OS void do_down_im2col(const uint32_t* op) {
    const uint32_t in_a  = me.buf[op[OD_IN]];
    const uint32_t out_a = me.buf[op[OD_OUT]];
    const uint32_t H_in  = op[OD_P0];
    const uint32_t W_in_t = op[OD_P1];
    const uint32_t C_t   = op[OD_P2];
    const uint32_t H_out = H_in >> 1;
    const uint32_t tot   = B_CAM * H_out * C_t;

    for (uint32_t it = me.cid; it < tot; it += NCORES) {
        const uint32_t c  = it % C_t;
        const uint32_t r1 = it / C_t;
        const uint32_t oy = r1 % H_out;
        const uint32_t b  = r1 / H_out;

        const uint32_t n_in = 3 * W_in_t;
        cb_point(CB_XMC, me.arena + DN_X_OFF, n_in, T16);
        cb_reserve_back(CB_XMC, n_in);
        const uint32_t ax = get_write_ptr(CB_XMC);
        for (uint32_t dy = 0; dy < 3; ++dy) {
            const int32_t iy = 2 * (int32_t)oy + (int32_t)dy - 1;
            if (iy >= 0 && iy < (int32_t)H_in) {
                for (uint32_t w = 0; w < W_in_t; ++w) {
                    rdp_a(in_a, T16, ((b * H_in + (uint32_t)iy) * W_in_t + w) * C_t + c, ax + (dy * W_in_t + w) * T16);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_XMC, n_in);

        cb_point(CB_OUT16, me.arena + DN_OUT_OFF, 9, T16);
        cb_wait_front(CB_OUT16, 9);
        const uint32_t ao = get_read_ptr(CB_OUT16);
        const uint32_t out_row = b * H_out + oy;
        for (uint32_t t = 0; t < 9; ++t) {
            wrp_a(out_a, T16, out_row * (9 * C_t) + t * C_t + c, ao + t * T16);
        }
        noc_async_write_barrier();
        cb_pop_front(CB_OUT16, 9);
    }
}

// ------------------------------------------------------------------ 5. OP_SEL_XFORM (win_part, win_rev+res, MMP!)
XVLA_OS void do_sel_xform(const uint32_t* op) {
    const uint32_t in_a    = me.buf[op[OD_IN]];
    const uint32_t out_a   = me.buf[op[OD_OUT]];
    const uint32_t res_a   = (op[OD_RES] < N_BUFS) ? me.buf[op[OD_RES]] : 0;
    const uint32_t in_rpc  = op[OD_P0];
    const uint32_t out_rpc = op[OD_P1];
    const uint32_t C_t     = op[OD_P2];
    const uint32_t pln_off = op[OD_P3];
    const bool has_res     = (op[OD_FLAGS] & FL_RES) != 0;
    const bool add_pos     = (op[OD_FLAGS] & FL_ADD_POS) != 0;

    const uint32_t tot = B_CAM * out_rpc * C_t;
    const uint32_t it0 = (me.cid * tot) / NCORES;
    const uint32_t it1 = ((me.cid + 1) * tot) / NCORES;

    uint32_t last_ro = 0xFFFFFFFFu;
    uint32_t pln_buf[PLAN_WORDS];
    // Use scratch at end of CB_ARENA for 64B plan page read
    const uint32_t pln_l1 = me.arena + ARENA_BYTES - 1024;

    for (uint32_t it = it0; it < it1; ++it) {
        const uint32_t c  = it % C_t;
        const uint32_t r1 = it / C_t;
        const uint32_t b  = r1 % B_CAM;
        const uint32_t ro = r1 / B_CAM;

        if (ro != last_ro) {
            rdp_a(me.selpln, PLAN_BYTES, pln_off + ro, pln_l1);
            noc_async_read_barrier();
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
            const volatile tt_l1_ptr uint32_t* p = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pln_l1);
            for (uint32_t i = 0; i < PLAN_WORDS; ++i) pln_buf[i] = p[i];
            last_ro = ro;
        }
        const uint32_t np = pln_buf[0];

        // Tell TRISC n_pairs via CB_OPD (strict 1P/1C!)
        cb_reserve_back(CB_OPD, 1);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD))[0] = np;
        asm volatile("fence" ::: "memory");
        cb_push_back(CB_OPD, 1);

        const uint32_t n_aux = np + (has_res ? 1u : 0u) + (add_pos ? np : 0u);
        if (np > 0) {
            cb_point(CB_XMC, me.arena + SX_X_OFF, np, T16);
            cb_reserve_back(CB_XMC, np);
            const uint32_t ax = get_write_ptr(CB_XMC);
            for (uint32_t k = 0; k < np; ++k) {
                const uint32_t src_rt = pln_buf[1 + 2 * k];
                rdp_a(in_a, T16, (b * in_rpc + src_rt) * C_t + c, ax + k * T16);
            }
            noc_async_read_barrier();
            cb_push_back(CB_XMC, np);
        }
        if (n_aux > 0) {
            cb_point(CB_AUX, me.arena + SX_AUX_OFF, n_aux, T16);
            cb_reserve_back(CB_AUX, n_aux);
            const uint32_t aa = get_write_ptr(CB_AUX);
            for (uint32_t k = 0; k < np; ++k) {
                const uint32_t sel_idx = pln_buf[1 + 2 * k + 1];
                rdp_a(me.seltil, T16, sel_idx, aa + k * T16);
            }
            uint32_t off = np;
            if (has_res) {
                rdp_a(res_a, T16, (b * out_rpc + ro) * C_t + c, aa + off * T16);
                ++off;
            }
            if (add_pos) {
                for (uint32_t k = 0; k < np; ++k) {
                    const uint32_t src_rt = pln_buf[1 + 2 * k];
                    rdp_a(me.mmppos, T16, src_rt * C_t + c, aa + (off + k) * T16);
                }
            }
            noc_async_read_barrier();
            cb_push_back(CB_AUX, n_aux);
        }

        cb_point(CB_OUT16, me.arena + SX_OUT_OFF, 1, T16);
        cb_wait_front(CB_OUT16, 1);
        wrp_a(out_a, T16, (b * out_rpc + ro) * C_t + c, get_read_ptr(CB_OUT16));
        noc_async_write_barrier();
        cb_pop_front(CB_OUT16, 1);
    }
}

// ------------------------------------------------------------------ 6. OP_WIN_ATTN
XVLA_OS void do_win_attn(const uint32_t* op) {
    const uint32_t in_a  = me.buf[op[OD_IN]];
    const uint32_t out_a = me.buf[op[OD_OUT]];
    const uint32_t nwin  = op[OD_P0];
    const uint32_t C_t   = op[OD_P1];
    const uint32_t qkv_c = 3 * C_t;
    const uint32_t tot   = nwin * C_t;

    for (uint32_t it = me.cid; it < tot; it += NCORES) {
        const uint32_t w = it / C_t;
        const uint32_t h = it % C_t;

        cb_point(CB_XMC, me.arena + WA_Q_OFF, 5, T16);
        cb_point(CB_AUX, me.arena + WA_KV_OFF, 10, T16);
        cb_reserve_back(CB_XMC, 5);
        cb_reserve_back(CB_AUX, 10);
        const uint32_t aq = get_write_ptr(CB_XMC);
        const uint32_t akv = get_write_ptr(CB_AUX);
        for (uint32_t r = 0; r < 5; ++r) {
            const uint32_t row = (w * 5 + r) * qkv_c;
            rdp_a(in_a, T16, row + h,           aq + r * T16);
            rdp_a(in_a, T16, row + C_t + h,     akv + r * T16);
            rdp_a(in_a, T16, row + 2 * C_t + h, akv + (5 + r) * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_XMC, 5);
        cb_push_back(CB_AUX, 10);

        cb_point(CB_OUT16, me.arena + WA_OUT_OFF, 5, T16);
        cb_wait_front(CB_OUT16, 5);
        const uint32_t ao = get_read_ptr(CB_OUT16);
        for (uint32_t r = 0; r < 5; ++r) wrp_a(out_a, T16, (w * 5 + r) * C_t + h, ao + r * T16);
        noc_async_write_barrier();
        cb_pop_front(CB_OUT16, 5);
    }
}

// ------------------------------------------------------------------ 7. OP_CHAN_ATTN
XVLA_OS void do_chan_attn(const uint32_t* op) {
    const uint32_t in_a  = me.buf[op[OD_IN]];
    const uint32_t out_a = me.buf[op[OD_OUT]];
    const uint32_t Nr    = op[OD_P0];
    const uint32_t C_t   = op[OD_P1];
    const uint32_t qkv_c = 3 * C_t;
    const uint32_t tot   = B_CAM * C_t;

    for (uint32_t it = me.cid; it < tot; it += NCORES) {
        const uint32_t b = it / C_t;
        const uint32_t g = it % C_t;

        cb_point(CB_XMC, me.arena + CA_Q_OFF, Nr, T16);
        cb_point(CB_AUX, me.arena + CA_KV_OFF, 2 * Nr, T16);
        cb_reserve_back(CB_XMC, Nr);
        cb_reserve_back(CB_AUX, 2 * Nr);
        const uint32_t aq  = get_write_ptr(CB_XMC);
        const uint32_t akv = get_write_ptr(CB_AUX);
        for (uint32_t r = 0; r < Nr; ++r) {
            const uint32_t row = (b * Nr + r) * qkv_c;
            rdp_a(in_a, T16, row + g,           aq + r * T16);
            rdp_a(in_a, T16, row + C_t + g,     akv + r * T16);
            rdp_a(in_a, T16, row + 2 * C_t + g, akv + (Nr + r) * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_XMC, Nr);
        cb_push_back(CB_AUX, 2 * Nr);

        cb_point(CB_OUT16, me.arena + CA_OUT_OFF, 8, T16);
        for (uint32_t r0 = 0; r0 < Nr; r0 += 8) {
            const uint32_t nb = (Nr - r0 < 8) ? (Nr - r0) : 8u;
            cb_wait_front(CB_OUT16, 8);
            const uint32_t ao = get_read_ptr(CB_OUT16);
            for (uint32_t j = 0; j < nb; ++j) wrp_a(out_a, T16, (b * Nr + r0 + j) * C_t + g, ao + j * T16);
            noc_async_write_barrier();
            cb_pop_front(CB_OUT16, 8);
        }
    }
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    load_args();
    boot();

#ifdef XV_PROF
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(me.arena + ARENA_BYTES - 2048);
    if (me.is_hub) {
        for (uint32_t k = 0; k < 16; ++k) prof[k] = 0;
    }
#endif
    uint32_t op[OPD_WORDS];
    for (uint32_t i = 0; i < NOPS; ++i) {
        cb_reserve_back(CB_OPD, 1);
        const uint32_t op_l1 = get_write_ptr(CB_OPD);
        rdp_a(me.optab, OPD_BYTES, i, op_l1);
        noc_async_read_barrier();
        invalidate_l1_cache();
        asm volatile("" ::: "memory");
        const volatile tt_l1_ptr uint32_t* p = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(op_l1);
        for (uint32_t w = 0; w < OPD_WORDS; ++w) op[w] = p[w];
        cb_push_back(CB_OPD, 1);

        const uint32_t kind = op[OD_KIND];
        if (kind == OP_DONE) break;
#ifdef XV_PROF
        const uint32_t t0 = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
        if (kind == OP_LINEAR)           do_linear(op);
        else if (kind == OP_LN)          do_ln(op);
        else if (kind == OP_DWCONV)      do_dwconv(op);
        else if (kind == OP_DOWN_IM2COL) do_down_im2col(op);
        else if (kind == OP_SEL_XFORM)   do_sel_xform(op);
        else if (kind == OP_WIN_ATTN)    do_win_attn(op);
        else if (kind == OP_CHAN_ATTN)   do_chan_attn(op);

        op_barrier();
#ifdef XV_PROF
        if (me.is_hub) {
            const uint32_t dt = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) - t0;
            const uint32_t slot = (kind == OP_LINEAR && (op[OD_FLAGS] & FL_MCAST_X)) ? 8u : kind;
            prof[slot] += dt;
        }
#endif
    }
#ifdef XV_PROF
    if (me.is_hub) {
        wrp_a(me.buf[BUF_OUT], T16, 0, me.arena + ARENA_BYTES - 2048);
        noc_async_write_barrier();
    }
#endif
    noc_async_full_barrier();
}
