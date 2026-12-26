// SPDX-License-Identifier: Apache-2.0
//
// VLA-JEPA VISION megakernel, BRISC (NoC 1): the boot barrier, every DRAM read of the op inputs (pix, pos + b, rope
// tables, constants, attention q / K / V, the merged input), the q / k / v and merged-input staging writes, the
// outputs (img / deep0..2), the hub's barriers, and every exchange between cores:
//   STAT  row all-gather of the packed partial statistics (one fp32 tile per core -> slot x of CB_STAT)
//   IX    row all-gather of the bf16 x slices (-> CB_INX, k-major, at the slice's tile offset)
//   IF    row all-gather of the GELU slices (-> CB_INF); merger bands: the merger-fc1 slices (-> CB_INF + 128)
//   IA    attention item (camera, head h, row tile t) -> band t / 2's CB_INA tiles (t % 2) * 32 + 2h, + 1
// Every gather is one multicast of the slice (loopback when the sender is in the rectangle) and one flag word set to a
// cumulative generation; a landing CB is pushed at full capacity once every flag of the round reached it.
// The BRISC walks the TRISC's order (mv_trisc.cpp). WAR safety of the landing buffers follows from the dataflow as in
// the PREFIX (MK_LOG.md 2.3): CB_INA / CB_INF share memory because an attention output for band b needs band b's
// qkv(l + 1), i.e. every band-b core's fc2(l) output; the merger input lands only after the hub's merger barrier,
// i.e. after every band core passed its fc2(l) statistics (every fc2(l) read of CB_INF is done).
#include "mv_dm.hpp"

using namespace mvx;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC0>();
#define MV_NOINL __attribute__((noinline))

struct Me {
    uint32_t idx, role, x, y, h0, nh, n0, nx, f0, nf, m0, nm, nit, it[3], pair, sx0, sy0, sx1, sy1, sn, stry[4];
    uint32_t rowx0, rowx1, nocy[NB];
    uint32_t ax0, ay0, ax1, ay1, nall, hubx, huby, nl, dump, nband;
    bool band() const { return role & R_BAND; }
};
Me me;

FORCE_INLINE void dbg(uint32_t a, uint32_t b) {
    *sync_ptr(W_DBG) = a;
    *sync_ptr(W_DBG + 1) = b;
}
FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    WAYPOINT("BWGE");
    *sync_ptr(W_DBG + 2) = w;
    *sync_ptr(W_DBG + 3) = v;
    while (sync_read(w) < v) {
    }
}
FORCE_INLINE void wait_all(uint32_t w0, uint32_t n, uint32_t v) {
    for (uint32_t i = 0; i < n; ++i) {
        wait_ge(w0 + i, v);
    }
}
FORCE_INLINE void land(uint32_t cb, uint32_t cap) {
    cb_reserve_back(cb, cap);
    cb_push_back(cb, cap);
}

FORCE_INLINE void pev(uint32_t e) {
#ifdef MV_PROF
    PROF(e);
#endif
}

FORCE_INLINE auto dram(uint32_t addr, uint32_t page_bytes) { return TensorAccessor(acc_dram, addr, page_bytes); }

MV_NOINL void rd16(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T16), l1); }
MV_NOINL void rd32(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T32), l1); }

constexpr uint32_t STAGE_M = MTK + 1;  // odd stride (17 or 9) breaks 8-bank DRAM collisions!

// Ordered unicast write + 4-byte flag to row-hub (dx, dy) on same NoC VC: zero write barrier, zero multicast contention!
MV_NOINL void unicast_flag(uint32_t dx, uint32_t dy, uint32_t src, uint32_t dst, uint32_t bytes,
                           uint32_t flag_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRCU);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write(src, get_noc_addr(dx, dy, dst), bytes);
    noc_async_write(srcw, get_noc_addr(dx, dy, sync_addr(flag_word)), 4);
    noc_async_writes_flushed();
}

// Contention-free single-sender horizontal row multicast from row-hub (x==0) to x=1..C-1!
MV_NOINL void relay_row(uint32_t addr, uint32_t bytes, uint32_t flag_word, uint32_t src_word, uint32_t v) {
    const uint32_t y = me.nocy[me.y];
    const uint32_t srcw = sync_addr(W_SRC + src_word);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write_multicast(addr, mcast_addr(me.rowx0, y, me.rowx1, y, addr), bytes, C - 1, true);
    noc_semaphore_set_multicast(srcw, mcast_addr(me.rowx0, y, me.rowx1, y, sync_addr(flag_word)), C - 1);
    noc_async_writes_flushed();
}

// multicast [src, src + bytes) to the same-offset address dst on every core of grid row `row`, then flag word = v
MV_NOINL void row_mcast(uint32_t row, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t flag_word,
                        uint32_t src_word, uint32_t v) {
    const uint32_t y = me.nocy[row];
    const uint32_t srcw = sync_addr(W_SRC + src_word);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    if (row == me.y) {
        noc_async_write_multicast_loopback_src(src, mcast_addr(me.rowx0, y, me.rowx1, y, dst), bytes, C, true);
        noc_semaphore_set_multicast_loopback_src(srcw, mcast_addr(me.rowx0, y, me.rowx1, y, sync_addr(flag_word)), C);
    } else {
        noc_async_write_multicast(src, mcast_addr(me.rowx0, y, me.rowx1, y, dst), bytes, C, true);
        noc_semaphore_set_multicast(srcw, mcast_addr(me.rowx0, y, me.rowx1, y, sync_addr(flag_word)), C);
    }
    noc_async_writes_flushed();
}

void load_args() {
    me.idx = rt(A_IDX);
    me.role = rt(A_ROLE);
    me.x = rt(A_X);
    me.y = rt(A_Y);
    me.h0 = rt(A_H0);
    me.nh = rt(A_NH);
    me.n0 = rt(A_N0);
    me.nx = rt(A_NX);
    me.f0 = rt(A_F0);
    me.nf = rt(A_NF);
    me.m0 = rt(A_M0);
    me.nm = rt(A_NM);
    me.nit = rt(A_NIT);
    for (uint32_t k = 0; k < 3; ++k) {
        me.it[k] = rt(A_IT0 + k);
    }
    me.pair = rt(A_PAIR);
    me.sx0 = rt(A_SX0);
    me.sy0 = rt(A_SY0);
    me.sx1 = rt(A_SX1);
    me.sy1 = rt(A_SY1);
    me.sn = rt(A_SN);
    for (uint32_t k = 0; k < 4; ++k) {
        me.stry[k] = rt(A_STRY0 + k);
    }
    me.rowx0 = rt(A_ROWX0);
    me.rowx1 = rt(A_ROWX1);
    for (uint32_t i = 0; i < NB; ++i) {
        me.nocy[i] = rt(A_NOCY0 + i);
    }
    me.ax0 = ca(C_ALL_X0);
    me.ay0 = ca(C_ALL_Y0);
    me.ax1 = ca(C_ALL_X1);
    me.ay1 = ca(C_ALL_Y1);
    me.nall = ca(C_N_ALL);
    me.hubx = ca(C_HUB_X);
    me.huby = ca(C_HUB_Y);
    me.nl = ca(C_NL);
    me.dump = ca(C_DUMP);
    me.nband = ca(C_NBAND);
}

void boot_barrier() {
    const uint32_t sem_boot = get_semaphore(0);
    const uint32_t sem_go = get_semaphore(1);
    noc_semaphore_inc(get_noc_addr(me.hubx, me.huby, sem_boot), 1);
    noc_async_atomic_barrier();
    if (me.role & R_HUB) {
        volatile tt_l1_ptr uint32_t* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_boot);
        WAYPOINT("BOOT");
        while (true) {
            invalidate_l1_cache();
            if (*b >= me.nall) {
                break;
            }
        }
        volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go);
        *go = 1;
        noc_semaphore_set_multicast_loopback_src(sem_go, mcast_addr(me.ax0, me.ay0, me.ax1, me.ay1, sem_go), me.nall);
        noc_async_writes_flushed();
    }
    wait_go(sem_go);
}

// hub: wait for `need` arrivals on word `cnt`, then multicast word `flag` = v to every core
void hub_flag(uint32_t cnt, uint32_t need, uint32_t flag, uint32_t src_word, uint32_t v) {
    wait_ge(cnt, need);
    const uint32_t srcw = sync_addr(W_SRC + src_word);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_semaphore_set_multicast_loopback_src(srcw, mcast_addr(me.ax0, me.ay0, me.ax1, me.ay1, sync_addr(flag)),
                                             me.nall);
    noc_async_writes_flushed();
}

// ------------------------------------------------------------------ LayerNorm n (flag n + 1): Row-Hub gather + 1 mcast
void norm_out(uint32_t n) {
    const uint32_t y = me.nocy[me.y];
    cb_wait_front(CB_STO, 1);
    unicast_flag(me.rowx0, y, get_read_ptr(CB_STO), cb_base(CB_STAT) + me.x * T32, T32, W_ST + me.x, n + 1);
    cb_pop_front(CB_STO, 1);
    cb_wait_front(CB_OUT, OUT_CAP);
    unicast_flag(me.rowx0, y, get_read_ptr(CB_OUT), cb_base(CB_INX) + me.n0 * RBK * T16, me.nx * RBK * T16,
                 W_IX + me.x, n + 1);
    cb_pop_front(CB_OUT, OUT_CAP);
}
void stat_in(uint32_t n) {
    if (me.x == 0) {
        wait_all(W_ST, C, n + 1);
        relay_row(cb_base(CB_STAT), C * T32, W_ST_DONE, SRC_ST, n + 1);
    } else {
        wait_ge(W_ST_DONE, n + 1);
    }
    land(CB_STAT, C_MAX);
}
void ix_in(uint32_t n) {
    if (me.x == 0) {
        wait_all(W_IX, C, n + 1);
        relay_row(cb_base(CB_INX), RBK * D_T * T16, W_IX_DONE, SRC_IX, n + 1);
    } else {
        wait_ge(W_IX_DONE, n + 1);
    }
    land(CB_INX, RBK * D_T);
}

// ------------------------------------------------------------------ init
void init_consts() {
    cb_reserve_back(CB_CONST, N_CONST);
    for (uint32_t i = 0; i < N_CONST; ++i) {
        rd16(ca(C_CONST), i, get_write_ptr(CB_CONST) + i * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, N_CONST);
}

void init_band() {
    cb_reserve_back(CB_TAB, RBK * 4);
    {
        const uint32_t a = get_write_ptr(CB_TAB);
        for (uint32_t r = 0; r < RBK; ++r) {
            const uint32_t tl = (RBK * me.y + r) % CAM_T;
            for (uint32_t q = 0; q < 4; ++q) {
                rd32(ca(C_ROPE), tl * 4 + q, a + (r * 4 + q) * T32);
            }
        }
    }
    cb_reserve_back(CB_PIX, INA_CAP);
    {
        const uint32_t a = get_write_ptr(CB_PIX);
        for (uint32_t r = 0; r < RBK; ++r) {
            const uint32_t t = RBK * me.y + r;
            for (uint32_t k = 0; k < PE_T; ++k) {
                rd16(ca(C_PIX), t * PE_T + k, a + (k * RBK + r) * T16);
            }
        }
    }
    cb_reserve_back(CB_PB, 2 * CAM_T);
    {
        const uint32_t a = get_write_ptr(CB_PB);
        for (uint32_t r = 0; r < RBK; ++r) {
            const uint32_t t = RBK * me.y + r;
            for (uint32_t j = 0; j < me.nx; ++j) {
                rd32(ca(C_POSB), t * D_T + me.n0 + j, a + (r * 3 + j) * T32);
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_TAB, RBK * 4);
    cb_push_back(CB_PIX, INA_CAP);
    cb_push_back(CB_PB, 2 * CAM_T);
}

// ------------------------------------------------------------------ QKV(l): staging page (parity, unit, row tile)
void qkv(uint32_t l) {
    const uint32_t par = l & 1;
    const auto st = dram(ca(C_STAGE), STAGE_PAGE);
    for (uint32_t j = 0; j < me.nh; ++j) {
        const uint32_t u = me.h0 + j;
        cb_wait_front(CB_OUT, OUT_CAP);
        const uint32_t s = get_read_ptr(CB_OUT);
        for (uint32_t r = 0; r < RBK; ++r) {
            noc_async_write_page((par * NHU + u) * STAGE_M + RBK * me.y + r, st, s + r * STAGE_PAGE);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_OUT, OUT_CAP);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(me.hubx, me.huby, sync_addr(W_QCNT)), 1);
    noc_async_atomic_barrier();
}

// ------------------------------------------------------------------ attention of block l
// the strip's KV reader: K / V of its (camera, head) (8 row tiles, rotated by h to spread across 8 DRAM banks!)
// Uses contention-free unicasts to the sn-1 (2 or 3) other cores in the strip instead of 32-way contended NOC_1 mcast!
void kv_read(uint32_t l) {
    const uint32_t par = l & 1, cam = me.pair / NHEAD, h = me.pair % NHEAD;
    const auto st = dram(ca(C_STAGE), STAGE_PAGE);
    const uint32_t kk = cb_base(CB_KK), vv = cb_base(CB_VV);
    const uint32_t n_other = me.sn - 1;
    for (uint32_t jj = 0; jj < CAM_T; ++jj) {
        const uint32_t j = (jj + h) & 7u;
        noc_async_read_page((par * NHU + NHEAD + h) * STAGE_M + cam * CAM_T + j, st, kk + j * STAGE_PAGE);
    }
    noc_async_read_barrier();
    const uint32_t sk = sync_addr(W_SRC + SRC_KV), sv = sync_addr(W_SRC + SRC_KV + 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sk) = l + 1;
    *sync_ptr(W_KVK) = l + 1;
    for (uint32_t i = 0; i < n_other; ++i) {
        const uint32_t dy = me.stry[i];
        noc_async_write(kk, get_noc_addr(me.sx0, dy, kk), CAM_T * STAGE_PAGE);
        noc_async_write(sk, get_noc_addr(me.sx0, dy, sync_addr(W_KVK)), 4);
    }
    for (uint32_t jj = 0; jj < CAM_T; ++jj) {
        const uint32_t j = (jj + h) & 7u;
        noc_async_read_page((par * NHU + 2 * NHEAD + h) * STAGE_M + cam * CAM_T + j, st, vv + j * STAGE_PAGE);
    }
    noc_async_read_barrier();
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sv) = l + 1;
    *sync_ptr(W_KVV) = l + 1;
    for (uint32_t i = 0; i < n_other; ++i) {
        const uint32_t dy = me.stry[i];
        noc_async_write(vv, get_noc_addr(me.sx0, dy, vv), CAM_T * STAGE_PAGE);
        noc_async_write(sv, get_noc_addr(me.sx0, dy, sync_addr(W_KVV)), 4);
    }
    noc_async_writes_flushed();
}

void att_item(uint32_t l, uint32_t it) {
    const uint32_t pair = it / 16, t = it % 16, h = pair % NHEAD, par = l & 1;
    cb_reserve_back(CB_AQ, HD_T);
    noc_async_read_page((par * NHU + h) * STAGE_M + t, dram(ca(C_STAGE), STAGE_PAGE), get_write_ptr(CB_AQ));
    wait_ge(W_KVK, l + 1);
    land(CB_KK, CAM_T * HD_T);
    noc_async_read_barrier();
    cb_push_back(CB_AQ, HD_T);
    wait_ge(W_KVV, l + 1);
    land(CB_VV, CAM_T * HD_T);
    if (l == 1) {
        pev(37);
    }
    cb_wait_front(CB_OUT, OUT_CAP);
    const uint32_t r = t % RBK;
    unicast_flag(me.rowx0, me.nocy[t / RBK], get_read_ptr(CB_OUT), cb_base(CB_INA) + (r * D_T + 2 * h) * T16,
                 HD_T * T16, W_IA + r * 16 + h, l + 1);
    cb_pop_front(CB_OUT, OUT_CAP);
}

#ifdef MV_ATTQ
void att_land(uint32_t l, uint32_t it) {
    const uint32_t pair = it / 16, t = it % 16, h = pair % NHEAD, par = l & 1;
    cb_reserve_back(CB_AQ, HD_T);
    noc_async_read_page((par * NHU + h) * STAGE_M + t, dram(ca(C_STAGE), STAGE_PAGE), get_write_ptr(CB_AQ));
    wait_ge(W_KVK, l + 1);
    land(CB_KK, CAM_T * HD_T);
    noc_async_read_barrier();
    cb_push_back(CB_AQ, HD_T);
    wait_ge(W_KVV, l + 1);
    land(CB_VV, CAM_T * HD_T);
}
void att_ship(uint32_t l, uint32_t it) {
    const uint32_t pair = it / 16, t = it % 16, h = pair % NHEAD;
    cb_wait_front(CB_OUT, OUT_CAP);
    const uint32_t r = t % RBK;
    unicast_flag(me.rowx0, me.nocy[t / RBK], get_read_ptr(CB_OUT), cb_base(CB_INA) + (r * D_T + 2 * h) * T16,
                 HD_T * T16, W_IA + r * 16 + h, l + 1);
    cb_pop_front(CB_OUT, OUT_CAP);
}
#endif

void att(uint32_t l) {
    wait_ge(W_QKV, l + 1);
    if (l == 1) {
        pev(32);
    }
    if (me.role & R_KVR) {
        kv_read(l);
        if (l == 1) {
            pev(33);
        }
    }
#ifdef MV_ATTQ
    if (me.nit > 0) {
        att_land(l, me.it[0]);
    }
    for (uint32_t k = 0; k < me.nit; ++k) {
        if (k + 1 < me.nit) {
            att_land(l, me.it[k + 1]);
        }
        att_ship(l, me.it[k]);
        if (l == 1) {
            pev(34 + k);
        }
    }
#else
    for (uint32_t k = 0; k < me.nit; ++k) {
        att_item(l, me.it[k]);
        if (l == 1) {
            pev(34 + k);
        }
    }
#endif
}

// ------------------------------------------------------------------ PROJ(l), FC1(l), FC2(l)
void proj(uint32_t l) {
    if (me.x == 0) {
        wait_all(W_IA, RBK * NHEAD, l + 1);
        relay_row(cb_base(CB_INA), RBK * D_T * T16, W_IA_DONE, SRC_IA, l + 1);
    } else {
        wait_ge(W_IA_DONE, l + 1);
    }
    land(CB_INA, INA_CAP);
    pev(16 + (l & 7));
    norm_out(2 * l + 1);
}

// GELU slices of fc1 (or merger fc1 at bfp8 tile offset `base_t`): unicast bfp8 to row-hub (x=0) -> 1 mcast!
void f_gather(uint32_t blks, uint32_t per_blk, uint32_t tiles_per_f, uint32_t base_t, uint32_t gen) {
    const uint32_t y = me.nocy[me.y];
    for (uint32_t blk = 0; blk < blks; ++blk) {
        cb_wait_front(CB_FO, FO_CAP);
        const uint32_t f = blk * per_blk;
        if (f < me.nf) {
            const uint32_t nb = me.nf - f < per_blk ? me.nf - f : per_blk;
            const uint32_t dst = cb_base(CB_INF) + (base_t + (me.f0 + f) * tiles_per_f) * T8;
            noc_async_write(get_read_ptr(CB_FO), get_noc_addr(me.rowx0, y, dst), nb * tiles_per_f * T8);
            noc_async_writes_flushed();
        }
        cb_pop_front(CB_FO, FO_CAP);
    }
    const uint32_t srcw = sync_addr(W_SRCU);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = gen;
    noc_async_write(srcw, get_noc_addr(me.rowx0, y, sync_addr(W_IF + me.x)), 4);
    noc_async_writes_flushed();
    if (me.x == 0) {
        wait_all(W_IF, C, gen);
        relay_row(cb_base(CB_INF) + base_t * T8, F_T * tiles_per_f * T8, W_IF_DONE, SRC_IF, gen);
    }
}

constexpr uint32_t MA[N_MRG] = {5, 11, 17, 23};
FORCE_INLINE uint32_t fgen_block(uint32_t l) {
    uint32_t g = l + 1;
    for (uint32_t d = 0; d < N_MRG; ++d) {
        g += MA[d] < l ? 1 : 0;
    }
    return g;
}

void fc1(uint32_t l) {
    stat_in(2 * l + 1);
    ix_in(2 * l + 1);
    f_gather(FB_BLKS, FB, RBK, 0, fgen_block(l));
}

void fc2(uint32_t l, bool dump_now) {
    if (me.x != 0) {
        wait_ge(W_IF_DONE, fgen_block(l));
    }
    land(CB_INF, INF_CAP);
    if (dump_now) {
        cb_wait_front(CB_O32, RBK * NX_MAX);
        const uint32_t s = get_read_ptr(CB_O32);
        const auto xd = dram(ca(C_XDUMP), T32);
        for (uint32_t r = 0; r < RBK; ++r) {
            for (uint32_t j = 0; j < me.nx; ++j) {
                noc_async_write_page((RBK * me.y + r) * D_T + me.n0 + j, xd, s + (r * 3 + j) * T32);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(CB_O32, RBK * NX_MAX);
        return;
    }
    norm_out(2 * l + 2);
}

// ------------------------------------------------------------------ merger d (after block MA[d])
// every band: the normalised 2x2-merged rows -> merged staging tile (y / 2, p * 32 + n0 + j), rows 16 h .. 16 h + 15
// (= faces 2h, 2h + 1 = bytes h * 1024 .. h * 1024 + 1023 of the bf16 tile), h = y % 2. MV_CAM1: tile (y / 4, ..),
// rows 8 q .. 8 q + 7, q = y % 4 (= the first / last 8 rows of faces 2 (q / 2), 2 (q / 2) + 1: two 256-byte pieces at
// bytes (q / 2) * 1024 + (q % 2) * 256 and + 512)
void mrg_produce(uint32_t d) {
    if (d == 1) {
        pev(40);
    }
#ifdef MV_CAM1
    const uint32_t T = me.y / 4, off = (me.y & 2) * 512 + (me.y & 1) * 256;
#else
    const uint32_t T = me.y / 2, off = (me.y & 1) * 1024;
#endif
    const auto ms = dram(ca(C_MSTAGE), T16);
    for (uint32_t s = 0; s < 2; ++s) {
        cb_wait_front(CB_OUT, OUT_CAP);
        const uint32_t src = get_read_ptr(CB_OUT);
        for (uint32_t pp = 0; pp < 2; ++pp) {
            const uint32_t p = 2 * s + pp;
            for (uint32_t j = 0; j < me.nx; ++j) {
                const uint32_t pg = T * MK_T + p * D_T + me.n0 + j, so = src + (pp * 3 + j) * T16;
#ifdef MV_CAM1
                noc_async_write(so + off, ms.get_noc_addr(pg, off), 256);
                noc_async_write(so + off + 512, ms.get_noc_addr(pg, off + 512), 256);
#else
                noc_async_write(so + off, ms.get_noc_addr(pg, off), 1024);
#endif
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_OUT, OUT_CAP);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(me.hubx, me.huby, sync_addr(W_MCNT)), 1);
    noc_async_atomic_barrier();
    if (d == 1) {
        pev(41);
    }
}

void mrg_compute(uint32_t d) {
    wait_ge(W_MRG, d + 1);
    if (d == 1) {
        pev(42);
    }
    {
        // Load bf16 merged_input into CB_INA[0..127] via Row-Hub MV_MRGX (100% disjoint from CB_INF[256..383]!)
        const uint32_t a = cb_base(CB_INA);
        const auto ms = dram(ca(C_MSTAGE), T16);
#ifdef MV_MRGX
        const uint32_t k0 = me.x * MK_T / C, k1 = (me.x + 1) * MK_T / C;
        for (uint32_t k = k0; k < k1; ++k) {
            noc_async_read_page(me.y * MK_T + k, ms, a + k * T16);
        }
        noc_async_read_barrier();
        unicast_flag(me.rowx0, me.nocy[me.y], a + k0 * T16, a + k0 * T16, (k1 - k0) * T16, W_MX + me.x, d + 1);
        if (me.x == 0) {
            wait_all(W_MX, C, d + 1);
            relay_row(a, MK_T * T16, W_MX_DONE, W_SRCX - W_SRC, d + 1);
        } else {
            wait_ge(W_MX_DONE, d + 1);
        }
        land(CB_INA, INA_CAP);
#else
        cb_reserve_back(CB_INA, INA_CAP);
        for (uint32_t k = 0; k < MK_T; ++k) {
            noc_async_read_page(me.y * MK_T + k, ms, a + k * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_INA, INA_CAP);
#endif
    }
    if (d == 1) {
        pev(43);
    }
    const uint32_t gen = MA[d] + 2 + d;
    f_gather(MFB_BLKS, MFB, 1, MRG_F_OFF, gen);
    if (d == 1) {
        pev(44);
    }
    if (me.x != 0) {
        wait_ge(W_IF_DONE, gen);
    }
    land(CB_INF, INF_CAP);
    if (d == 1) {
        pev(45);
    }
    cb_wait_front(CB_OUT, OUT_CAP);
    {
        const uint32_t s = get_read_ptr(CB_OUT);
        const auto od = dram(ca(d < 3 ? C_DEEP0 + d : C_IMG), T16);
        for (uint32_t j = 0; j < me.nm; ++j) {
            noc_async_write_page(me.y * MN_T + me.m0 + j, od, s + j * T16);
        }
        noc_async_write_barrier();
    }
    cb_pop_front(CB_OUT, OUT_CAP);
    if (d == 1) {
        pev(46);
    }
}

}  // namespace

void kernel_main() {
    load_args();
    for (uint32_t w = 0; w < N_SYNC; ++w) {
        *sync_ptr(w) = 0;
    }
    PROF_SET(PROF_WORDS - 1, 0);
    boot_barrier();
    PROF(0);
#ifdef MV_STREAM_ONLY
    noc_async_full_barrier();  // the hub's go multicast acknowledged (see the end of kernel_main)
    return;
#endif
    const uint32_t nl = me.nl;
    const bool full = nl == N_BLOCKS;
    init_consts();
    if (me.band()) {
        init_band();
        norm_out(0);
    }
    bool stat_landed = false;
    uint32_t d = 0;
    for (uint32_t l = 0; l < nl; ++l) {
        pev(1 + (l < 15 ? l : 15));
        if (me.band()) {
            if (!stat_landed) {
                stat_in(2 * l);
            }
            ix_in(2 * l);
            stat_landed = false;
            qkv(l);
        }
        if (me.role & R_HUB) {
            hub_flag(W_QCNT, (l + 1) * me.nband, W_QKV, SRC_QKV, l + 1);
        }
        att(l);
        if (me.band()) {
            proj(l);
            fc1(l);
            fc2(l, l + 1 == nl && me.dump && !full);
        }
        if (full && d < N_MRG && l == MA[d]) {
            if (me.band()) {
                stat_in(2 * l + 2);
                stat_landed = true;
                mrg_produce(d);
            }
            if (me.role & R_HUB) {
                hub_flag(W_MCNT, (d + 1) * me.nband, W_MRG, SRC_MRG, d + 1);
            }
            if (me.role & R_MRG) {
                mrg_compute(d);
            }
            ++d;
        }
    }
    dbg(0xD0, 0xD0);
    // round 7 (G6): every non-posted write / multicast / flag and atomic of this RISC acknowledged before the kernel
    // exits (the exchanges end with noc_async_writes_flushed(), sent only; the PREFIX BRISC's reason, mp_brisc.cpp)
    noc_async_full_barrier();
#ifdef MV_PROF
    PROF(127);
    PROF_SET(PROF_WORDS - 1, 0xC0FFEE);
    {
        for (volatile uint32_t spin = 0; spin < 20000; spin = spin + 1) {
        }
        const auto pr = TensorAccessor(acc_dram, ca(C_PROF), PROF_WORDS * 4);
        noc_async_write_page(me.idx, pr, cb_base(CB_SYNC) + SYNC_PROF);
        noc_async_write_barrier();
    }
#endif
}
