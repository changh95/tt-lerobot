// SPDX-License-Identifier: Apache-2.0
//
// GR00T-N1.7 Stage 2B (GR00T_ADAPTER) BRISC (NoC 1):
//   - vlln + 4x VLSelfAttentionBlock on 8 bands (RB=2) + all 110 cores running 32-head attention
//   - Post-VL-SA gather + 8 Image Cross-KV (y=0..6) + 8 Text Cross-KV (y=0..7, 1 block per band in parallel!)
#include "ga_dm.hpp"

using namespace gax;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC0>();
#define GA_NOINL __attribute__((noinline))

struct Me {
    uint32_t idx, role, x, y, h0, nh, n0, nx, fc0, nfc, kv0, nkv;
    uint32_t ahead, at0, anit, nkvp, kvpx[MAX_KV_PEERS], kvpy[MAX_KV_PEERS];
    uint32_t iv0[RB], rowx0, rowx1, nocy[NB];
    uint32_t ax0, ay0, ax1, ay1, nall, hubx, huby, nl, dump, nband;
    bool band() const { return (role & R_BAND) != 0; }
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

GA_NOINL void rd16(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T16), l1); }
GA_NOINL void rd32(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T32), l1); }

GA_NOINL void unicast_flag(uint32_t dx, uint32_t dy, uint32_t src, uint32_t dst, uint32_t bytes,
                           uint32_t flag_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRCU);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write(src, get_noc_addr(dx, dy, dst), bytes);
    noc_async_write(srcw, get_noc_addr(dx, dy, sync_addr(flag_word)), 4);
    noc_async_writes_flushed();
}

GA_NOINL void send_flag_only(uint32_t dx, uint32_t dy, uint32_t flag_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRCU);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write(srcw, get_noc_addr(dx, dy, sync_addr(flag_word)), 4);
    noc_async_writes_flushed();
}

GA_NOINL void relay_row(uint32_t addr, uint32_t bytes, uint32_t flag_word, uint32_t src_word, uint32_t v) {
    const uint32_t y = me.nocy[me.y];
    const uint32_t srcw = sync_addr(W_SRC + src_word);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write_multicast(addr, mcast_addr(me.rowx0, y, me.rowx1, y, addr), bytes, C - 1, true);
    noc_semaphore_set_multicast(srcw, mcast_addr(me.rowx0, y, me.rowx1, y, sync_addr(flag_word)), C - 1);
    noc_async_writes_flushed();
}

uint32_t row_bar_gen = 0;
GA_NOINL void row_barrier() {
    const uint32_t gen = ++row_bar_gen;
    const uint32_t y = me.nocy[me.y];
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
    me.h0 = rt(A_H0);
    me.nh = rt(A_NH);
    me.n0 = rt(A_N0);
    me.nx = rt(A_NX);
    me.fc0 = rt(A_FC0);
    me.nfc = rt(A_NFC);
    me.kv0 = rt(A_KV0);
    me.nkv = rt(A_NKV);
    me.ahead = rt(A_AHEAD);
    me.at0 = rt(A_AT0);
    me.anit = rt(A_ANIT);
    me.nkvp = rt(A_NKVP);
    for (uint32_t i = 0; i < MAX_KV_PEERS; ++i) {
        me.kvpx[i] = rt(A_KVPX0 + i);
        me.kvpy[i] = rt(A_KVPY0 + i);
    }
    me.iv0[0] = rt(A_IV0_R0);
    me.iv0[1] = rt(A_IV0_R1);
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

GA_NOINL void hub_flag(uint32_t cnt, uint32_t need, uint32_t flag, uint32_t src_word, uint32_t v) {
    wait_ge(cnt, need);
    const uint32_t srcw = sync_addr(W_SRC + src_word);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_semaphore_set_multicast_loopback_src(srcw, mcast_addr(me.ax0, me.ay0, me.ax1, me.ay1, sync_addr(flag)),
                                             me.nall);
    noc_async_writes_flushed();
}

void init_consts_and_mask() {
    cb_reserve_back(CB_CONST, N_CONST);
    for (uint32_t i = 0; i < N_CONST; ++i) {
        rd16(ca(C_CONST), i, get_write_ptr(CB_CONST) + i * T16);
    }
    cb_reserve_back(CB_MSK, MT);
    for (uint32_t i = 0; i < MT; ++i) {
        rd16(ca(C_VLMASK), i, get_write_ptr(CB_MSK) + i * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, N_CONST);
    cb_push_back(CB_MSK, MT);
}

// ------------------------------------------------------------------ LayerNorm exchange
GA_NOINL void stat_out(uint32_t n) {
    const uint32_t y = me.nocy[me.y];
    cb_wait_front(CB_STO, 1);
    unicast_flag(me.rowx0, y, get_read_ptr(CB_STO), cb_base(CB_STAT) + me.x * T32, T32, W_ST + me.x, n + 1);
    cb_pop_front(CB_STO, 1);
}

GA_NOINL void x_out(uint32_t n) {
    const uint32_t y = me.nocy[me.y];
    cb_wait_front(CB_OUT8, OUT8_CAP);
    unicast_flag(me.rowx0, y, get_read_ptr(CB_OUT8), cb_base(CB_INX) + me.n0 * RB * T8, me.nx * RB * T8,
                 W_IX + me.x, n + 1);
    cb_pop_front(CB_OUT8, OUT8_CAP);
}

GA_NOINL void stat_in(uint32_t n) {
    if (me.x == 0) {
        wait_all(W_ST, C, n + 1);
        relay_row(cb_base(CB_STAT), C * T32, W_ST_DONE, SRC_ST, n + 1);
    } else {
        wait_ge(W_ST_DONE, n + 1);
    }
    land(CB_STAT, C_MAX);
}

GA_NOINL void ix_in(uint32_t n) {
    if (me.x == 0) {
        wait_all(W_IX, C, n + 1);
        relay_row(cb_base(CB_INX), D_T * RB * T8, W_IX_DONE, SRC_IX, n + 1);
    } else {
        wait_ge(W_IX_DONE, n + 1);
    }
    land(CB_INX, INX_CAP);
}

// ------------------------------------------------------------------ vlln (explicit LN(2048, eps=1e-5, affine))
void run_vlln(bool dump_only) {
    const uint32_t row0 = me.y * RB;
    cb_reserve_back(CB_GATH, GATH_CAP);
    {
        const uint32_t a = get_write_ptr(CB_GATH);
        for (uint32_t j = 0; j < me.nx; ++j) {
            for (uint32_t r = 0; r < RB; ++r) {
                rd16(ca(C_IN_BF), (row0 + r) * D_T + me.n0 + j, a + (j * RB + r) * T16);
            }
        }
    }
    cb_reserve_back(CB_VLLN, 12);
    {
        const uint32_t a = get_write_ptr(CB_VLLN);
        for (uint32_t j = 0; j < me.nx; ++j) {
            rd32(ca(C_VLLN), me.n0 + j, a + j * T32);
            rd32(ca(C_VLLN), D_T + me.n0 + j, a + (6 + j) * T32);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_GATH, GATH_CAP);
    cb_push_back(CB_VLLN, 12);

    // Exchange vlln stats (gen 0)
    stat_out(0);
    stat_in(0);
    if (dump_only) {
        cb_wait_front(CB_O32, RB * NX_MAX);
        const uint32_t s = get_read_ptr(CB_O32);
        const auto xd = dram(ca(C_XDUMP), T32);
        for (uint32_t r = 0; r < RB; ++r) {
            for (uint32_t j = 0; j < me.nx; ++j) {
                noc_async_write_page((row0 + r) * D_T + me.n0 + j, xd, s + (j * RB + r) * T32);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(CB_O32, RB * NX_MAX);
        return;
    }
    // Wait until ALL cores in this row popped CB_GATH (== CB_INX) before x_out writes CB_INX!
    row_barrier();
    x_out(0);
    stat_out(1);
}

// ------------------------------------------------------------------ VL-SA QKV(l) (bfp8 C_STAGE!)
void qkv(uint32_t l) {
    const uint32_t row0 = me.y * RB;
    stat_in(2 * l + 1);
    ix_in(2 * l);
    const auto st = dram(ca(C_STAGE), STAGE_PAGE);
    for (uint32_t j = 0; j < me.nh; ++j) {
        const uint32_t u = me.h0 + j;
        cb_wait_front(CB_OUT8, OUT8_CAP);
        const uint32_t s = get_read_ptr(CB_OUT8);
        for (uint32_t r = 0; r < RB; ++r) {
            noc_async_write_page(spage(l, u, row0 + r), st, s + r * STAGE_PAGE);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_OUT8, OUT8_CAP);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(me.hubx, me.huby, sync_addr(W_QCNT)), 1);
    noc_async_atomic_barrier();
}

// ------------------------------------------------------------------ VL-SA Attention(l) (bfp8 KV + batched all-Q!)
void kv_read_and_send(uint32_t l) {
    const uint32_t h = me.ahead;
    const auto st = dram(ca(C_STAGE), STAGE_PAGE);
    const uint32_t kk = cb_base(CB_INF) + AKV_KK * T8;
    const uint32_t vv = cb_base(CB_INF) + AKV_VV * T8;
    for (uint32_t jj = 0; jj < MT; ++jj) {
        const uint32_t j = (jj + h) % MT;
        const uint32_t pg = spage(l, NHEAD + h, j);
        noc_async_read(st.get_noc_addr(pg, 0), kk + j * T8, T8);
        noc_async_read(st.get_noc_addr(pg, T8), kk + (MT + j) * T8, T8);
    }
    for (uint32_t jj = 0; jj < MT; ++jj) {
        const uint32_t j = (jj + h) % MT;
        noc_async_read_page(spage(l, 2 * NHEAD + h, j), st, vv + j * STAGE_PAGE);
    }
    noc_async_read_barrier();
    for (uint32_t p = 0; p < me.nkvp; ++p) {
        unicast_flag(me.kvpx[p], me.kvpy[p], kk, kk, MT * STAGE_PAGE, W_KVK, l + 1);
        unicast_flag(me.kvpx[p], me.kvpy[p], vv, vv, MT * STAGE_PAGE, W_KVV, l + 1);
    }
}

void att(uint32_t l) {
    wait_ge(W_QKV, l + 1);
    const uint32_t h = me.ahead;
    const auto st = dram(ca(C_STAGE), STAGE_PAGE);
    auto read_all_q = [&]() {
        const uint32_t qq = cb_base(CB_INF) + AKV_QQ * T8;
        for (uint32_t k = 0; k < me.anit; ++k) {
            noc_async_read_page(spage(l, h, me.at0 + k), st, qq + k * STAGE_PAGE);
        }
        noc_async_read_barrier();
    };
    if (me.role & R_KVR) {
        kv_read_and_send(l);
        read_all_q();
    } else {
        // Overlap batched Q DRAM read with R_KVR's KV read & peer unicast!
        read_all_q();
        wait_ge(W_KVK, l + 1);
        wait_ge(W_KVV, l + 1);
    }
    land(CB_INF, INF_CAP);
    for (uint32_t k = 0; k < me.anit; ++k) {
        const uint32_t r = me.at0 + k;
        const uint32_t band = r / RB, lr = r % RB;
        cb_wait_front(CB_OUT8, OUT8_CAP);
        unicast_flag(me.rowx0, me.nocy[band], get_read_ptr(CB_OUT8),
                     cb_base(CB_INA) + (lr * D_T + h * HD_T) * T8, HD_T * T8, W_IA + lr * NHEAD + h, l + 1);
        cb_pop_front(CB_OUT8, OUT8_CAP);
    }
}

// ------------------------------------------------------------------ VL-SA OPROJ + 2-chunk FF1->FF2
void oproj(uint32_t l) {
    if (me.x == 0) {
        wait_all(W_IA, RB * NHEAD, l + 1);
        relay_row(cb_base(CB_INA), RB * D_T * T8, W_IA_DONE, SRC_IA, l + 1);
    } else {
        wait_ge(W_IA_DONE, l + 1);
    }
    land(CB_INA, INX_CAP);
    row_barrier();
    x_out(2 * l + 1);
    stat_out(2 * l + 2);
}

void ff(uint32_t l, bool last_run, bool full) {
    stat_in(2 * l + 2);
    ix_in(2 * l + 1);
    const uint32_t y = me.nocy[me.y];
    const uint32_t inf_base = cb_base(CB_INF);
    for (uint32_t fc = 0; fc < F_CHUNKS; ++fc) {
        const uint32_t gen = l * F_CHUNKS + fc + 1;
        if (fc > 0) {
            row_barrier();
        }
        uint32_t fi = 0;
        while (fi < me.nfc) {
            const uint32_t nb = (me.nfc - fi >= 2) ? 2u : 1u;
            cb_wait_front(CB_FO, FO_CAP);
            const uint32_t dst = inf_base + (me.fc0 + fi) * RB * T8;
            noc_async_write(get_read_ptr(CB_FO), get_noc_addr(me.rowx0, y, dst), nb * RB * T8);
            noc_async_writes_flushed();
            cb_pop_front(CB_FO, FO_CAP);
            fi += nb;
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
    const uint32_t row0 = me.y * RB;
    if (!last_run) {
        x_out(2 * l + 2);
        stat_out(2 * l + 3);
        return;
    }
    if (full) {
        // Write final VL-SA output [512, 2048] bf16 -> C_VL + global barrier before Cross-KV gathers!
        cb_wait_front(CB_OUT, OUT_CAP);
        const uint32_t s = get_read_ptr(CB_OUT);
        const auto vl = dram(ca(C_VL), T16);
        for (uint32_t r = 0; r < RB; ++r) {
            for (uint32_t j = 0; j < me.nx; ++j) {
                noc_async_write_page((row0 + r) * D_T + me.n0 + j, vl, s + (j * RB + r) * T16);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(CB_OUT, OUT_CAP);
        noc_semaphore_inc(get_noc_addr(me.hubx, me.huby, sync_addr(W_VLCNT)), 1);
        noc_async_atomic_barrier();
    }
    if (me.dump) {
        cb_wait_front(CB_O32, RB * NX_MAX);
        const uint32_t s = get_read_ptr(CB_O32);
        const auto xd = dram(ca(C_XDUMP), T32);
        for (uint32_t r = 0; r < RB; ++r) {
            for (uint32_t j = 0; j < me.nx; ++j) {
                noc_async_write_page((row0 + r) * D_T + me.n0 + j, xd, s + (j * RB + r) * T32);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(CB_O32, RB * NX_MAX);
    }
}

// ------------------------------------------------------------------ Post-VL-SA Cross-KV Hoist (8 image + 8 text!)
void hoist_cross_kv() {
    wait_ge(W_VL, 1);
    const uint32_t ix_gen_img = 2 * N_BLOCKS + 1;
    const uint32_t ix_gen_txt = 2 * N_BLOCKS + 2;

    // ---- Phase A: Gather 448 image rows (y=0..6, 2 rows/band; y=7 gathers dummy row 0) -> CB_INX ONCE!
    {
        const uint32_t r_base = (me.y < 7) ? (me.y * RB) : 0u;
        cb_reserve_back(CB_GATH, GATH_CAP);
        const uint32_t a = get_write_ptr(CB_GATH);
        for (uint32_t r = 0; r < RB; ++r) {
            for (uint32_t m = 0; m < 2; ++m) {
                rd16(ca(C_IMGP), (r_base + r) * 2 + m, a + (GATH_P + r * 2 + m) * T16);
                const uint32_t vt = me.iv0[r] + m;
                for (uint32_t j = 0; j < me.nx; ++j) {
                    rd16(ca(C_VL), vt * D_T + me.n0 + j, a + (GATH_VL + (r * 2 + m) * NX_MAX + j) * T16);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_GATH, GATH_CAP);
        row_barrier();
        x_out(ix_gen_img);
        ix_in(ix_gen_img);
    }
    // Stream 8 bfp8 image Cross-KV blocks against resident CB_INX -> C_KV_IMG in [blk, h, d, j] (K) / [blk, h, j, d] (V)!
    {
        const auto kvi = dram(ca(C_KV_IMG), T8);
        for (uint32_t bi = 0; bi < N_IMG_CROSS; ++bi) {
            uint32_t c = 0;
            while (c < me.nkv) {
                const uint32_t nb = (me.nkv - c >= 2) ? 2u : 1u;
                cb_wait_front(CB_FO, FO_CAP);
                if (me.y < 7) {
                    const uint32_t s = get_read_ptr(CB_FO);
                    for (uint32_t cc = 0; cc < nb; ++cc) {
                        const uint32_t col = me.kv0 + c + cc;
                        const bool is_v = col >= D_T;
                        const uint32_t lc = is_v ? (col - D_T) : col;
                        const uint32_t h = lc >> 1, d = lc & 1u;
                        for (uint32_t r = 0; r < RB; ++r) {
                            const uint32_t j = me.y * RB + r;
                            const uint32_t pg =
                                bi * KV_IMG_BLK_T + h * KV_IMG_HEAD_T + (is_v ? (IMG_M * HD_T + j * HD_T + d) : (d * IMG_M + j));
                            noc_async_write_page(pg, kvi, s + (r * nb + cc) * T8);
                        }
                    }
                    noc_async_writes_flushed();
                }
                cb_pop_front(CB_FO, FO_CAP);
                c += nb;
            }
        }
        noc_async_write_barrier();
    }

    // ---- Phase B: Gather 64 text rows (all 8 bands gather identical 2 text rows -> 1 block bt = y per band!)
    row_barrier();  // ensure CB_INX popped on all cores before writing CB_GATH!
    {
        cb_reserve_back(CB_GATH, GATH_CAP);
        const uint32_t a = get_write_ptr(CB_GATH);
        for (uint32_t r = 0; r < TXT_M; ++r) {
            for (uint32_t m = 0; m < TXT_SRC_N; ++m) {
                rd16(ca(C_TXTP), r * TXT_SRC_N + m, a + (GATH_P + r * TXT_SRC_N + m) * T16);
            }
        }
        for (uint32_t m = 0; m < TXT_SRC_N; ++m) {
            const uint32_t vt = ca(C_TXTSRC0 + m);
            for (uint32_t j = 0; j < me.nx; ++j) {
                rd16(ca(C_VL), vt * D_T + me.n0 + j, a + (GATH_VL + m * NX_MAX + j) * T16);
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_GATH, GATH_CAP);
        row_barrier();
        x_out(ix_gen_txt);
        ix_in(ix_gen_txt);
    }
    // Band y computes bfp8 Text Cross-KV block bt = y -> C_KV_TXT in [bt, h, d, j] (K) / [bt, h, j, d] (V)!
    {
        const uint32_t bt = me.y;
        const auto kvt = dram(ca(C_KV_TXT), T8);
        uint32_t c = 0;
        while (c < me.nkv) {
            const uint32_t nb = (me.nkv - c >= 2) ? 2u : 1u;
            cb_wait_front(CB_FO, FO_CAP);
            const uint32_t s = get_read_ptr(CB_FO);
            for (uint32_t cc = 0; cc < nb; ++cc) {
                const uint32_t col = me.kv0 + c + cc;
                const bool is_v = col >= D_T;
                const uint32_t lc = is_v ? (col - D_T) : col;
                const uint32_t h = lc >> 1, d = lc & 1u;
                for (uint32_t r = 0; r < TXT_M; ++r) {
                    const uint32_t pg =
                        bt * KV_TXT_BLK_T + h * KV_TXT_HEAD_T + (is_v ? (TXT_M * HD_T + r * HD_T + d) : (d * TXT_M + r));
                    noc_async_write_page(pg, kvt, s + (r * nb + cc) * T8);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_FO, FO_CAP);
            c += nb;
        }
        noc_async_write_barrier();
    }
}

}  // namespace

void kernel_main() {
    load_args();
    row_bar_gen = 0;
    for (uint32_t w = 0; w < N_SYNC; ++w) {
        *sync_ptr(w) = 0;
    }
    boot_barrier();
    const uint32_t nl = me.nl;
    const bool full = (nl == N_BLOCKS);
    init_consts_and_mask();
    if (me.band()) {
        run_vlln(nl == 0);
    }
    for (uint32_t l = 0; l < nl; ++l) {
        if (me.band()) {
            qkv(l);
        }
        if (me.role & R_HUB) {
            hub_flag(W_QCNT, (l + 1) * me.nband, W_QKV, SRC_QKV, l + 1);
        }
        att(l);
        if (me.band()) {
            oproj(l);
            ff(l, l + 1 == nl, full);
        }
    }
    if (full) {
        if (me.role & R_HUB) {
            hub_flag(W_VLCNT, me.nband, W_VL, SRC_VL, 1);
        }
        if (me.band()) {
            hoist_cross_kv();
        }
    }
    noc_async_full_barrier();
}
