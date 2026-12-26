// SPDX-License-Identifier: Apache-2.0
//
// GR00T-N1.7 Stage 1 (GR00T_VISION) BRISC (NoC 1):
//   - Row-Hub (x==0) contention-free unicast gather + horizontal relay_row for STAT, INX, INA, INF, MX
//   - 64 (image, head) attention pairs on 110 cores (28 2-core pairs + 18 3-core pair-couples):
//     every pair's K/V read from DRAM EXACTLY ONCE and unicast to 1 partner (zero multicast contention!)
//   - 4-chunk K-chunked FC1->FC2 (all 11 columns balanced 3/2 f-tiles per chunk)
//   - 4 mergers (3 deepstack post-concat + 1 final pre-concat) across all 10 bands (y=0..3: 2 tiles, y=4..9: 1 tile)
#include "gv_dm.hpp"

using namespace gvx;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC0>();
#define GV_NOINL __attribute__((noinline))

struct Me {
    uint32_t idx, role, x, y, row0, nr, mr0, nmr;
    uint32_t h0, nh, v0, nv, n0, nx, fc0, nfc, mf0, mnf, m0, nm;
    uint32_t p0, t0, n0i, p1, t1, n1i, dstx, dsty, dstx2, dsty2;
    uint32_t rowx0, rowx1, nocy[NB];
    uint32_t ax0, ay0, ax1, ay1, nall, hubx, huby, nl, dump;
};
Me me;

FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    WAYPOINT("BWGE");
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
FORCE_INLINE auto dram(uint32_t addr, uint32_t page_bytes) { return TensorAccessor(acc_dram, addr, page_bytes); }

GV_NOINL void rd16(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T16), l1); }
GV_NOINL void rd32(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T32), l1); }

GV_NOINL void unicast_flag(uint32_t dx, uint32_t dy, uint32_t src, uint32_t dst, uint32_t bytes,
                           uint32_t flag_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRCU);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write(src, get_noc_addr(dx, dy, dst), bytes);
    noc_async_write(srcw, get_noc_addr(dx, dy, sync_addr(flag_word)), 4);
    noc_async_writes_flushed();
}

GV_NOINL void send_flag_only(uint32_t dx, uint32_t dy, uint32_t flag_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRCU);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write(srcw, get_noc_addr(dx, dy, sync_addr(flag_word)), 4);
    noc_async_writes_flushed();
}

GV_NOINL void relay_row(uint32_t addr, uint32_t bytes, uint32_t flag_word, uint32_t src_word, uint32_t v) {
    const uint32_t y = me.nocy[me.y];
    const uint32_t srcw = sync_addr(W_SRC + src_word);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write_multicast(addr, mcast_addr(me.rowx0, y, me.rowx1, y, addr), bytes, C - 1, true);
    noc_semaphore_set_multicast(srcw, mcast_addr(me.rowx0, y, me.rowx1, y, sync_addr(flag_word)), C - 1);
    noc_async_writes_flushed();
}

uint32_t row_bar_gen = 0;
GV_NOINL void row_barrier() {
    const uint32_t gen = ++row_bar_gen;
    const uint32_t y = me.nocy[me.y];
    // Wait for local TRISC to signal buffer consumption complete via dedicated CB_BAR token
    cb_wait_front(CB_BAR, 1);
    cb_pop_front(CB_BAR, 1);
    send_flag_only(me.rowx0, y, W_BAR + me.x, gen);
    if (me.x == 0) {
        wait_all(W_BAR, C, gen);
        const uint32_t srcw = sync_addr(W_SRC + SRC_BAR);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = gen;
        noc_semaphore_set_multicast(srcw, mcast_addr(me.rowx0, y, me.rowx1, y, sync_addr(W_BAR_DONE)), C - 1);
        noc_async_writes_flushed();
    } else {
        wait_ge(W_BAR_DONE, gen);
    }
}

void load_args() {
    me.idx = rt(A_IDX);
    me.role = rt(A_ROLE);
    me.x = rt(A_X);
    me.y = rt(A_Y);
    me.row0 = rt(A_ROW0);
    me.nr = rt(A_NR);
    me.mr0 = rt(A_MR0);
    me.nmr = rt(A_NMR);
    me.h0 = rt(A_H0);
    me.nh = rt(A_NH);
    me.n0 = rt(A_N0);
    me.nx = rt(A_NX);
    me.fc0 = rt(A_FC0);
    me.nfc = rt(A_NFC);
    me.mf0 = rt(A_MF0);
    me.mnf = rt(A_MNF);
    me.m0 = rt(A_M0);
    me.nm = rt(A_NM);
    me.p0 = rt(A_P0);
    me.t0 = rt(A_T0);
    me.n0i = rt(A_N0I);
    me.p1 = rt(A_P1);
    me.t1 = rt(A_T1);
    me.n1i = rt(A_N1I);
    me.dstx = rt(A_DSTX);
    me.dsty = rt(A_DSTY);
    me.dstx2 = rt(A_DSTX2);
    me.dsty2 = rt(A_DSTY2);
    me.v0 = rt(A_V0);
    me.nv = rt(A_NV);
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

GV_NOINL void hub_flag(uint32_t cnt, uint32_t need, uint32_t flag, uint32_t src_word, uint32_t v) {
    wait_ge(cnt, need);
    const uint32_t srcw = sync_addr(W_SRC + src_word);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_semaphore_set_multicast_loopback_src(srcw, mcast_addr(me.ax0, me.ay0, me.ax1, me.ay1, sync_addr(flag)),
                                             me.nall);
    noc_async_writes_flushed();
}

// ------------------------------------------------------------------ LayerNorm exchange (Row-Hub gather + linked=true relay_row, bfp8!)
GV_NOINL void x_out(uint32_t n) {
    const uint32_t y = me.nocy[me.y];
    const uint32_t inx_base = cb_base(CB_INX);
    for (uint32_t j = 0; j < me.nx; ++j) {
        cb_wait_front(CB_FO, FO_CAP);
        const uint32_t dst = inx_base + (me.n0 + j) * RB * T8;
        noc_async_write(get_read_ptr(CB_FO), get_noc_addr(me.rowx0, y, dst), RB * T8);
        noc_async_writes_flushed();
        cb_pop_front(CB_FO, FO_CAP);
    }
    send_flag_only(me.rowx0, y, W_IX + me.x, n + 1);
}

GV_NOINL void stat_out(uint32_t n) {
    const uint32_t y = me.nocy[me.y];
    cb_wait_front(CB_STO, 1);
    unicast_flag(me.rowx0, y, get_read_ptr(CB_STO), cb_base(CB_STAT) + me.x * T32, T32, W_ST + me.x, n + 1);
    cb_pop_front(CB_STO, 1);
}

GV_NOINL void norm_out(uint32_t n) {
    x_out(n);
    stat_out(n);
}

GV_NOINL void stat_in(uint32_t n) {
    if (me.x == 0) {
        wait_all(W_ST, C, n + 1);
        relay_row(cb_base(CB_STAT), C * T32, W_ST_DONE, SRC_ST, n + 1);
    } else {
        wait_ge(W_ST_DONE, n + 1);
    }
    land(CB_STAT, C_MAX);
}

GV_NOINL void ix_in(uint32_t n) {
    if (me.x == 0) {
        wait_all(W_IX, C, n + 1);
        relay_row(cb_base(CB_INX), RB * D_T * T8, W_IX_DONE, SRC_IX, n + 1);
    } else {
        wait_ge(W_IX_DONE, n + 1);
    }
    land(CB_INX, INX_CAP);
}

// ------------------------------------------------------------------ init
void init_consts_and_band() {
    cb_reserve_back(CB_CONST, N_CONST);
    for (uint32_t i = 0; i < N_CONST; ++i) {
        rd16(ca(C_CONST), i, get_write_ptr(CB_CONST) + i * T16);
    }
    cb_reserve_back(CB_LN, LN_TILES);
    for (uint32_t i = 0; i < LN_TILES; ++i) {
        rd16(ca(C_LN), me.x * LN_TILES + i, get_write_ptr(CB_LN) + i * T16);
    }
    cb_reserve_back(CB_TAB, RB * 4);
    {
        const uint32_t a = get_write_ptr(CB_TAB);
        for (uint32_t r = 0; r < RB; ++r) {
            const uint32_t rr = (r < me.nr) ? r : 0;
            const uint32_t tl = (me.row0 + rr) % IMG_T;
            for (uint32_t q = 0; q < 4; ++q) {
                rd16(ca(C_ROPE), tl * 4 + q, a + (r * 4 + q) * T16);
            }
        }
    }
    cb_reserve_back(CB_PIX, PIX_CAP);
    {
        const uint32_t a = get_write_ptr(CB_PIX);
        for (uint32_t r = 0; r < RB; ++r) {
            const uint32_t rr = (r < me.nr) ? r : 0;
            const uint32_t t = me.row0 + rr;
            for (uint32_t k = 0; k < PE_T; ++k) {
                rd16(ca(C_PIX), t * PE_T + k, a + (k * RB + r) * T16);
            }
        }
    }
    cb_reserve_back(CB_PB, A32_CAP);
    {
        const uint32_t a = get_write_ptr(CB_PB);
        for (uint32_t r = 0; r < RB; ++r) {
            const uint32_t rr = (r < me.nr) ? r : 0;
            const uint32_t t = me.row0 + rr;
            for (uint32_t j = 0; j < me.nx; ++j) {
                rd32(ca(C_POSB), t * D_T + me.n0 + j, a + (j * RB + r) * T32);
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, N_CONST);
    cb_push_back(CB_LN, LN_TILES);
    cb_push_back(CB_TAB, RB * 4);
    cb_push_back(CB_PIX, PIX_CAP);
    cb_push_back(CB_PB, A32_CAP);
}

// ------------------------------------------------------------------ QKV(l) (bfp8 C_STAGE, minimax QK + V!)
void qkv(uint32_t l) {
    const uint32_t par = l & 1u;
    const auto st = dram(ca(C_STAGE), STAGE_PAGE);
    auto ship_unit = [&](uint32_t u) {
        cb_wait_front(CB_OUT8, OUT8_CAP);
        const uint32_t s = get_read_ptr(CB_OUT8);
        for (uint32_t r = 0; r < me.nr; ++r) {
            noc_async_write_page((par * NHU + u) * STAGE_M + me.row0 + r, st, s + r * STAGE_PAGE);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_OUT8, OUT8_CAP);
    };
    for (uint32_t j = 0; j < me.nh; ++j) {
        ship_unit(me.h0 + j);
    }
    for (uint32_t j = 0; j < me.nv; ++j) {
        ship_unit(me.v0 + j);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(me.hubx, me.huby, sync_addr(W_QCNT)), 1);
    noc_async_atomic_barrier();
}

// ------------------------------------------------------------------ Attention(l) (bfp8 KV + batched all-Q DRAM read!)
GV_NOINL void q_read_batch(uint32_t l, uint32_t pair, uint32_t t_start, uint32_t n_items) {
    const uint32_t par = l & 1u, img = pair / NHEAD, h = pair % NHEAD;
    const auto st = dram(ca(C_STAGE), STAGE_PAGE);
    const uint32_t qq = cb_base(CB_INF) + AKV_QQ * T8;
    for (uint32_t k = 0; k < n_items; ++k) {
        const uint32_t gt = img * IMG_T + t_start + k;
        noc_async_read_page((par * NHU + h) * STAGE_M + gt, st, qq + k * STAGE_PAGE);
    }
}

GV_NOINL void kv_read_pair_and_q(uint32_t l, uint32_t pair, uint32_t t_start, uint32_t n_items) {
    const uint32_t par = l & 1u, img = pair / NHEAD, h = pair % NHEAD;
    const auto st = dram(ca(C_STAGE), STAGE_PAGE);
    const uint32_t kk = cb_base(CB_INF) + AKV_KK * T8;
    const uint32_t vv = cb_base(CB_INF) + AKV_VV * T8;
    for (uint32_t jj = 0; jj < IMG_T; ++jj) {
        const uint32_t j = (jj + h) % IMG_T;
        const uint32_t pg = (par * NHU + NHEAD + h) * STAGE_M + img * IMG_T + j;
        noc_async_read(st.get_noc_addr(pg, 0), kk + j * T8, T8);
        noc_async_read(st.get_noc_addr(pg, T8), kk + (IMG_T + j) * T8, T8);
    }
    for (uint32_t jj = 0; jj < IMG_T; ++jj) {
        const uint32_t j = (jj + h) % IMG_T;
        noc_async_read_page((par * NHU + 2 * NHEAD + h) * STAGE_M + img * IMG_T + j, st, vv + j * STAGE_PAGE);
    }
    q_read_batch(l, pair, t_start, n_items);
    noc_async_read_barrier();
}

GV_NOINL void kv_unicast_to(uint32_t dx, uint32_t dy, uint32_t l, uint32_t fk, uint32_t fv) {
    const uint32_t kk = cb_base(CB_INF) + AKV_KK * T8;
    const uint32_t vv = cb_base(CB_INF) + AKV_VV * T8;
    unicast_flag(dx, dy, kk, kk, IMG_T * STAGE_PAGE, fk, l + 1);
    unicast_flag(dx, dy, vv, vv, IMG_T * STAGE_PAGE, fv, l + 1);
}

GV_NOINL void run_att_chunk(uint32_t l, uint32_t pair, uint32_t t_start, uint32_t n_items,
                            bool mid_send_kv1 = false, bool mid_send_kv2 = false) {
    const uint32_t img = pair / NHEAD, h = pair % NHEAD;
    bool sent_kv1 = false, sent_kv2 = false;
    auto maybe_send = [&]() {
        if (mid_send_kv1 && !sent_kv1 && sync_read(W_KVFREE) >= l + 1) {
            kv_unicast_to(me.dstx, me.dsty, l, W_KVK1, W_KVV1);
            sent_kv1 = true;
        }
        if (mid_send_kv2 && !sent_kv2 && sync_read(W_KVFREE2) >= l + 1) {
            kv_unicast_to(me.dstx2, me.dsty2, l, W_KVK1, W_KVV1);
            sent_kv2 = true;
        }
    };
    for (uint32_t k = 0; k < n_items; ++k) {
        maybe_send();
        const uint32_t gt = img * IMG_T + t_start + k;
        uint32_t band, lr;
        band_of_tile(gt, band, lr);
        cb_wait_front(CB_FO, FO_CAP);
        unicast_flag(me.rowx0, me.nocy[band], get_read_ptr(CB_FO), cb_base(CB_INA) + (lr * D_T + 2 * h) * T8,
                     HD_T * T8, W_IA + lr * NHEAD + h, l + 1);
        cb_pop_front(CB_FO, FO_CAP);
    }
    while ((mid_send_kv1 && !sent_kv1) || (mid_send_kv2 && !sent_kv2)) {
        maybe_send();
    }
}

#ifdef GV_PROF
uint32_t g_prof[16] = {0};
#endif

void att(uint32_t l) {
#ifdef GV_PROF
    const bool is_p = (me.idx == 0);
    uint32_t ta0 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
    wait_ge(W_QKV, l + 1);
#ifdef GV_PROF
    uint32_t ta1 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
    const bool is_kvr = (me.role & R_KVR) != 0;
    const bool is_wait = (me.role & R_KVWAIT) != 0;
    const bool is_wait2 = (me.role & R_KVWAIT2) != 0;
    if (is_kvr) {
        kv_read_pair_and_q(l, me.p0, me.t0, me.n0i);
#ifdef GV_PROF
        uint32_t ta2 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
        if (!is_wait) {
            kv_unicast_to(me.dstx, me.dsty, l, W_KVK0, W_KVV0);
        }
#ifdef GV_PROF
        uint32_t ta3 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
        land(CB_INF, INF_CAP);
        run_att_chunk(l, me.p0, me.t0, me.n0i, is_wait, is_wait2);
#ifdef GV_PROF
        uint32_t ta4 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
        if (is_p) {
            g_prof[8] += ta1 - ta0;   // wait W_QKV
            g_prof[9] += ta2 - ta1;   // DRAM KV+Q read
            g_prof[10] += ta3 - ta2;  // KV unicast
            g_prof[11] += ta4 - ta3;  // run_att_chunk (TRISC!)
        }
#endif
    } else {
        q_read_batch(l, me.p0, me.t0, me.n0i);
        noc_async_read_barrier();
        wait_ge(W_KVK0, l + 1);
        wait_ge(W_KVV0, l + 1);
        land(CB_INF, INF_CAP);
        run_att_chunk(l, me.p0, me.t0, me.n0i, false, false);
        if (me.n1i > 0) {
            send_flag_only(me.dstx, me.dsty, (me.role & R_FREE2) ? W_KVFREE2 : W_KVFREE, l + 1);
            q_read_batch(l, me.p1, me.t1, me.n1i);
            noc_async_read_barrier();
            wait_ge(W_KVK1, l + 1);
            wait_ge(W_KVV1, l + 1);
            land(CB_INF, INF_CAP);
            run_att_chunk(l, me.p1, me.t1, me.n1i, false, false);
        }
    }
}

// ------------------------------------------------------------------ PROJ + 2-chunk FC1->FC2
void proj(uint32_t l) {
#ifdef GV_PROF
    const bool is_p = (me.idx == 0);
    uint32_t tp0 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
    if (me.x == 0) {
        wait_all(W_IA, me.nr * NHEAD, l + 1);
#ifdef GV_PROF
        uint32_t tp1 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
        if (is_p) g_prof[12] += tp1 - tp0;  // wait W_IA from slowest att core!
#endif
        relay_row(cb_base(CB_INA), RB * D_T * T8, W_IA_DONE, SRC_IA, l + 1);
    } else {
        wait_ge(W_IA_DONE, l + 1);
    }
    land(CB_INA, INX_CAP);
    row_barrier();
    stat_out(2 * l + 1);
    stat_in(2 * l + 1);
    x_out(2 * l + 1);
    ix_in(2 * l + 1);
}

void fc1_fc2(uint32_t l, bool dump_now) {
    const uint32_t y = me.nocy[me.y];
    const uint32_t inf_base = cb_base(CB_INF);
    for (uint32_t fc = 0; fc < F_CHUNKS; ++fc) {
        const uint32_t gen = l * F_CHUNKS + fc + 1;
        if (fc > 0) {
            row_barrier();
        }
        for (uint32_t fi = 0; fi < me.nfc; ++fi) {
            cb_wait_front(CB_FO, FO_CAP);
            const uint32_t dst = inf_base + (me.fc0 + fi) * RB * T8;
            noc_async_write(get_read_ptr(CB_FO), get_noc_addr(me.rowx0, y, dst), RB * T8);
            noc_async_writes_flushed();
            cb_pop_front(CB_FO, FO_CAP);
        }
        send_flag_only(me.rowx0, y, W_IF + me.x, gen);
        if (me.x == 0) {
            wait_all(W_IF, C, gen);
            relay_row(inf_base, F_CHUNK * RB * T8, W_IF_DONE, SRC_IF, gen);
        } else {
            wait_ge(W_IF_DONE, gen);
        }
        land(CB_INF, INF_CAP);
    }
    if (dump_now) {
        cb_wait_front(CB_XDUMP, A32_CAP);
        const uint32_t s = get_read_ptr(CB_XDUMP);
        const auto xd = dram(ca(C_XDUMP), T32);
        for (uint32_t r = 0; r < me.nr; ++r) {
            for (uint32_t j = 0; j < me.nx; ++j) {
                noc_async_write_page((me.row0 + r) * D_T + me.n0 + j, xd, s + (j * RB + r) * T32);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(CB_XDUMP, A32_CAP);
        return;
    }
    stat_out(2 * l + 2);
}

// ------------------------------------------------------------------ Mergers (d = 0..3 after blocks 5, 11, 17, 23)
void mrg_produce(uint32_t d) {
    const auto ms = dram(ca(C_MSTAGE), T16);
    for (uint32_t r = 0; r < me.nr; ++r) {
        const uint32_t gt = me.row0 + r;
        const uint32_t T = gt >> 2;
        const uint32_t q = gt & 3u;
        const uint32_t dst_off = (q >> 1) * 1024 + (q & 1u) * 256;
        cb_wait_front(CB_OUT, OUT_CAP);
        const uint32_t src = get_read_ptr(CB_OUT);
        for (uint32_t p = 0; p < 4; ++p) {
            for (uint32_t j = 0; j < me.nx; ++j) {
                const uint32_t pg = T * MK_T + p * D_T + me.n0 + j;
                const uint32_t so = src + (p * 3 + j) * T16;
                noc_async_write(so, ms.get_noc_addr(pg, dst_off), 256);
                noc_async_write(so + 512, ms.get_noc_addr(pg, dst_off + 512), 256);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_OUT, OUT_CAP);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(me.hubx, me.huby, sync_addr(W_MCNT)), 1);
    noc_async_atomic_barrier();
}

GV_NOINL void row_load_bf16(uint32_t addr, uint32_t page0, uint32_t dst_base, uint32_t n_tiles, uint32_t gen) {
    const uint32_t k0 = me.x * n_tiles / C, k1 = (me.x + 1) * n_tiles / C;
    const auto acc = dram(addr, T16);
    for (uint32_t k = k0; k < k1; ++k) {
        noc_async_read_page(page0 + k, acc, dst_base + k * T16);
    }
    noc_async_read_barrier();
    unicast_flag(me.rowx0, me.nocy[me.y], dst_base + k0 * T16, dst_base + k0 * T16, (k1 - k0) * T16, W_MX + me.x, gen);
    if (me.x == 0) {
        wait_all(W_MX, C, gen);
        relay_row(dst_base, n_tiles * T16, W_MX_DONE, SRC_MX, gen);
    } else {
        wait_ge(W_MX_DONE, gen);
    }
}

GV_NOINL void row_load_bfp8(uint32_t addr, uint32_t page0, uint32_t dst_base, uint32_t n_tiles, uint32_t gen) {
    const uint32_t k0 = me.x * n_tiles / C, k1 = (me.x + 1) * n_tiles / C;
    const auto acc = dram(addr, T8);
    for (uint32_t k = k0; k < k1; ++k) {
        noc_async_read_page(page0 + k, acc, dst_base + k * T8);
    }
    noc_async_read_barrier();
    unicast_flag(me.rowx0, me.nocy[me.y], dst_base + k0 * T8, dst_base + k0 * T8, (k1 - k0) * T8, W_MX + me.x, gen);
    if (me.x == 0) {
        wait_all(W_MX, C, gen);
        relay_row(dst_base, n_tiles * T8, W_MX_DONE, SRC_MX, gen);
    } else {
        wait_ge(W_MX_DONE, gen);
    }
}

void mrg_compute(uint32_t d) {
    // 1. Wait for mstage barrier (gen = 2*d + 1)
    wait_ge(W_MRG, 2 * d + 1);
    // Load merged input row 0 -> CB_PIX[0..127] (exact bf16), and if nmr==2 load row 1 -> CB_AKV[0..127] (exact bf16!)
    row_load_bf16(ca(C_MSTAGE), me.mr0 * MK_T, cb_base(CB_PIX), MK_T, 3 * d + 1);
    land(CB_PIX, PIX_CAP);
    if (me.nmr == 2) {
        row_load_bf16(ca(C_MSTAGE), (me.mr0 + 1) * MK_T, cb_base(CB_AKV), MK_T, 3 * d + 2);
        land(CB_AKV, AKV_CAP);
    }
    // 2. Write merger fc1 bfp8 outputs to DRAM C_MFSTAGE [14, 128]
    const auto mfs = dram(ca(C_MFSTAGE), T8);
    for (uint32_t fi = 0; fi < me.mnf; fi += 2) {
        const uint32_t nb = (me.mnf - fi >= 2) ? 2 : 1;
        cb_wait_front(CB_FO, FO_CAP);
        const uint32_t s = get_read_ptr(CB_FO);
        // Layout in CB_FO: r=0 at [0..nb-1], r=1 at [nb..2*nb-1] (matches TRISC pack!)
        for (uint32_t r = 0; r < me.nmr; ++r) {
            for (uint32_t jj = 0; jj < nb; ++jj) {
                noc_async_write_page((me.mr0 + r) * MK_T + me.mf0 + fi + jj, mfs, s + (r * nb + jj) * T8);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_FO, FO_CAP);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(me.hubx, me.huby, sync_addr(W_MCNT)), 1);
    noc_async_atomic_barrier();
    if (me.role & R_HUB) {
        hub_flag(W_MCNT, (2 * d + 2) * me.nall, W_MRG, SRC_MRG, 2 * d + 2);
    }
    wait_ge(W_MRG, 2 * d + 2);
    // 3. Load merger fc1 bfp8 rows (128 or 256 tiles!) into CB_INF[0..nmr*128-1]
    row_load_bfp8(ca(C_MFSTAGE), me.mr0 * MK_T, cb_base(CB_INF), me.nmr * MK_T, 3 * d + 3);
    land(CB_INF, INF_CAP);
    // 4. Write merger fc2 outputs [nmr, nm] -> C_DEEP0..2 or C_IMG
    cb_wait_front(CB_OUT, OUT_CAP);
    {
        const uint32_t s = get_read_ptr(CB_OUT);
        const auto od = dram(ca(d < 3 ? C_DEEP0 + d : C_IMG), T16);
        for (uint32_t r = 0; r < me.nmr; ++r) {
            for (uint32_t j = 0; j < me.nm; ++j) {
                noc_async_write_page((me.mr0 + r) * MN_T + me.m0 + j, od, s + (r * NM_MAX + j) * T16);
            }
        }
        noc_async_write_barrier();
    }
    cb_pop_front(CB_OUT, OUT_CAP);
}

constexpr uint32_t MA[N_MRG] = {5, 11, 17, 23};

}  // namespace

void kernel_main() {
    load_args();
    row_bar_gen = 0;
    for (uint32_t w = 0; w < N_SYNC; ++w) {
        *sync_ptr(w) = 0;
    }
    boot_barrier();
    const uint32_t nl = me.nl;
    const bool full = nl == N_BLOCKS;
#ifdef GV_PROF
    uint32_t prof[16] = {0};
    for (uint32_t i = 0; i < 16; ++i) g_prof[i] = 0;
    const bool is_p = (me.idx == 0);
    uint32_t t_boot = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
    init_consts_and_band();
    row_barrier();
    stat_out(0);
#ifdef GV_PROF
    if (is_p) prof[0] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) - t_boot;
#endif
    bool stat_landed = false;
    uint32_t d = 0;
    for (uint32_t l = 0; l < nl; ++l) {
#ifdef GV_PROF
        uint32_t t0 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
        if (!stat_landed) {
            stat_in(2 * l);
        }
        x_out(2 * l);
        ix_in(2 * l);
        stat_landed = false;
#ifdef GV_PROF
        uint32_t t1 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
        qkv(l);
        if (me.role & R_HUB) {
            hub_flag(W_QCNT, (l + 1) * me.nall, W_QKV, SRC_QKV, l + 1);
        }
#ifdef GV_PROF
        uint32_t t2 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
        att(l);
#ifdef GV_PROF
        uint32_t t3 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
        proj(l);
#ifdef GV_PROF
        uint32_t t4 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
        const bool mrg_here = (full && d < N_MRG && l == MA[d]);
        fc1_fc2(l, l + 1 == nl && me.dump && !full);
#ifdef GV_PROF
        uint32_t t5 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
        if (is_p) {
            prof[1] += t1 - t0;  // LN1
            prof[2] += t2 - t1;  // QKV
            prof[3] += t3 - t2;  // ATT
            prof[4] += t4 - t3;  // PROJ + LN2
            prof[5] += t5 - t4;  // FC1 + FC2
        }
#endif
        if (mrg_here) {
            stat_in(2 * l + 2);
            stat_landed = true;
            mrg_produce(d);
            if (me.role & R_HUB) {
                hub_flag(W_MCNT, (2 * d + 1) * me.nall, W_MRG, SRC_MRG, 2 * d + 1);
            }
            mrg_compute(d);
            if (d < N_MRG - 1) {
                // Guarantee CB_INX (reused by mrg_compute) is popped on all cores before next block's x_out!
                row_barrier();
            }
#ifdef GV_PROF
            if (is_p) prof[6] += reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) - t5;  // MRG
#endif
            ++d;
        }
    }
#ifdef GV_PROF
    if (is_p) {
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_base(CB_SYNC));
        volatile tt_l1_ptr uint32_t* ap = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_base(CB_SYNC) + 208 * SYNC_STRIDE);
        for (uint32_t i = 0; i < 7; ++i) p[i] = prof[i];
        for (uint32_t i = 0; i < 5; ++i) p[7 + i] = g_prof[8 + i];
        for (uint32_t i = 0; i < 4; ++i) p[12 + i] = ap[i];
        asm volatile("fence" ::: "memory");
        noc_async_write_page(0, dram(ca(C_XDUMP), T32), cb_base(CB_SYNC));
        noc_async_write_barrier();
    }
#endif
    noc_async_full_barrier();
}
