// SPDX-License-Identifier: Apache-2.0
//
// LaWAM PREFIX megakernel, BRISC (NoC 1): Qwen3-VL-2B 16-layer LM + final RMSNorm -> h_vlm [S_b, 2048] bf16.
#include "mp_dm.hpp"

using namespace mpx;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC0>();
#define MP_NOINL __attribute__((noinline))

struct Me {
    uint32_t idx, role, x, y, h0, nh, n0, nx, f0, nf, nit, it[2], grp, kvr, gx0, gy0, gx1, gy1, gn, v0, nv, gcnt;
    uint32_t rowx0, rowx1, nocy[10];
    uint32_t ax0, ay0, ax1, ay1, nall, hubx, huby, nl, dump;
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

FORCE_INLINE auto dram(uint32_t addr, uint32_t page_bytes) { return TensorAccessor(acc_dram, addr, page_bytes); }

MP_NOINL void rd16(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T16), l1); }
MP_NOINL void rd32(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T32), l1); }

MP_NOINL void unicast_flag(uint32_t dx, uint32_t dy, uint32_t src, uint32_t dst, uint32_t bytes,
                           uint32_t flag_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRCU);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write(src, get_noc_addr(dx, dy, dst), bytes);
    noc_async_write(srcw, get_noc_addr(dx, dy, sync_addr(flag_word)), 4);
    noc_async_writes_flushed();
}

MP_NOINL void relay_row(uint32_t addr, uint32_t bytes, uint32_t flag_word, uint32_t src_word, uint32_t v) {
    const uint32_t y = me.nocy[me.y];
    const uint32_t srcw = sync_addr(W_SRC + src_word);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write_multicast(addr, mcast_addr(me.rowx0, y, me.rowx1, y, addr), bytes, C - 1, true);
    noc_semaphore_set_multicast(srcw, mcast_addr(me.rowx0, y, me.rowx1, y, sync_addr(flag_word)), C - 1);
    noc_async_writes_flushed();
}

MP_NOINL void row_mcast(uint32_t row, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t flag_word, uint32_t src_word,
                        uint32_t v) {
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
    me.nit = rt(A_NIT);
    me.it[0] = rt(A_IT0);
    me.it[1] = rt(A_IT1);
    me.grp = rt(A_GRP);
    me.kvr = rt(A_KVR);
    me.gx0 = rt(A_GX0);
    me.gy0 = rt(A_GY0);
    me.gx1 = rt(A_GX1);
    me.gy1 = rt(A_GY1);
    me.gn = rt(A_GN);
    me.v0 = rt(A_V0);
    me.nv = rt(A_NV);
    me.gcnt = rt(A_GCNT);
    me.rowx0 = rt(A_ROWX0);
    me.rowx1 = rt(A_ROWX1);
    for (uint32_t i = 0; i < 10; ++i) {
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

void norm_out(uint32_t n, uint32_t gpage0) {
    const uint32_t y = me.nocy[me.y];
    cb_reserve_back(CB_G, 8);
    {
        const uint32_t a = get_write_ptr(CB_G);
        for (uint32_t j = 0; j < me.nx; ++j) {
            rd32(ca(C_GAM), gpage0 + me.n0 + j, a + j * T32);
        }
        noc_async_read_barrier();
    }
    cb_push_back(CB_G, 8);
    cb_wait_front(CB_STO, 1);
    unicast_flag(me.rowx0, y, get_read_ptr(CB_STO), cb_base(CB_STAT) + me.x * T32, T32, W_ST + me.x, n + 1);
    cb_pop_front(CB_STO, 1);
    cb_wait_front(CB_OUT, OUT_CAP);
    unicast_flag(me.rowx0, y, get_read_ptr(CB_OUT), cb_base(CB_INX) + me.n0 * T16, me.nx * T16, W_IX + me.x, n + 1);
    cb_pop_front(CB_OUT, OUT_CAP);
}

void norm_in(uint32_t n) {
    if (me.x == 0) {
        wait_all(W_ST, C, n + 1);
        relay_row(cb_base(CB_STAT), C * T32, W_ST_DONE, SRC_ST, n + 1);
    } else {
        wait_ge(W_ST_DONE, n + 1);
    }
    land(CB_STAT, C_MAX);
    if (me.x == 0) {
        wait_all(W_IX, C, n + 1);
        relay_row(cb_base(CB_INX), D_T * T16, W_IX_DONE, SRC_IX, n + 1);
    } else {
        wait_ge(W_IX_DONE, n + 1);
    }
    land(CB_INX, D_T);
}

void init_consts() {
    cb_reserve_back(CB_CONST, N_CONST);
    for (uint32_t i = 0; i < N_CONST; ++i) {
        rd16(ca(C_CONST), i, get_write_ptr(CB_CONST) + i * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, N_CONST);
}

void init_band() {
    const uint32_t b = me.y;
    cb_reserve_back(CB_TAB, 8);
    {
        const uint32_t a = get_write_ptr(CB_TAB);
        for (uint32_t t = 0; t < 8; ++t) {
            rd32(ca(C_ROPE), b * 8 + t, a + t * T32);
        }
    }
    cb_reserve_back(CB_DP, D_T);
    {
        const uint32_t a = get_write_ptr(CB_DP);
        for (uint32_t j = 0; j < me.nx; ++j) {
            rd16(ca(C_TEXT), b * D_T + me.n0 + j, a + (DP_TEXT + j) * T16);
        }
        for (uint32_t m = 0; m < IMG_T; ++m) {
            rd16(ca(C_PLACE), b * IMG_T + m, a + (DP_P + m) * T16);
            for (uint32_t j = 0; j < me.nx; ++j) {
                rd16(ca(C_IMG), m * D_T + me.n0 + j, a + (DP_IMG + m * me.nx + j) * T16);
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_TAB, 8);
    cb_push_back(CB_DP, D_T);
}

#ifdef MP_QKVB
MP_NOINL void v_stage(uint32_t l, uint32_t b) {
    const auto st = dram(ca(C_STAGE), STAGE_PAGE);
    cb_wait_front(CB_OUT, OUT_CAP);
    const uint32_t s = get_read_ptr(CB_OUT);
    for (uint32_t i = 0; i < me.nv; ++i) {
        const uint32_t t = me.v0 + i;
        noc_async_write(s + i * T16, st.get_noc_addr(spage(l, NQH + NKVH + t / HD_T, b), (t % HD_T) * T16), T16);
    }
    noc_async_writes_flushed();
    cb_pop_front(CB_OUT, OUT_CAP);
}
#endif
#ifdef MP_KVG
MP_NOINL void kv_arrive(uint32_t g) {
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(ca(C_RECT0 + 5 * g + 2), ca(C_RECT0 + 5 * g + 3), sync_addr(W_GCNT)), 1);
}
#endif

void qkv(uint32_t l) {
    const uint32_t b = me.y;
    norm_in(2 * l);
#ifdef MP_QKVB
    const bool qk = me.nh > 0;
#else
    const bool qk = me.h0 < NQH + NKVH;
#endif
    if (qk) {
        cb_reserve_back(CB_G, 8);
        const uint32_t a = get_write_ptr(CB_G);
        for (uint32_t t = 0; t < 8; ++t) {
            rd32(ca(C_GAM), l * GAM_PER_LAYER + GAM_GQ + t, a + t * T32);
        }
        noc_async_read_barrier();
        cb_push_back(CB_G, 8);
    }
#ifdef MP_KVG
    if (me.nv) {
        v_stage(l, b);
        for (uint32_t g = me.v0 / HD_T; g <= (me.v0 + me.nv - 1) / HD_T; ++g) {
            kv_arrive(g);
        }
    }
#endif
    const auto st = dram(ca(C_STAGE), STAGE_PAGE);
    for (uint32_t j = 0; j < me.nh; ++j) {
        const uint32_t hh = me.h0 + j;
        cb_wait_front(CB_OUT, OUT_CAP);
        noc_async_write_page(spage(l, hh, b), st, get_read_ptr(CB_OUT));
        noc_async_writes_flushed();
        cb_pop_front(CB_OUT, OUT_CAP);
#ifdef MP_KVG
        if (hh >= NQH) {
            kv_arrive(hh - NQH);
        }
#endif
    }
#if defined(MP_QKVB) && !defined(MP_KVG)
    if (me.nv) {
        v_stage(l, b);
    }
#endif
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(me.hubx, me.huby, sync_addr(W_QCNT)), 1);
    noc_async_atomic_barrier();
}

void hub_barrier(uint32_t l) {
    wait_ge(W_QCNT, (l + 1) * ca(C_NBAND));
    const uint32_t srcw = sync_addr(W_SRC + SRC_QKV);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = l + 1;
    noc_semaphore_set_multicast_loopback_src(srcw, mcast_addr(me.ax0, me.ay0, me.ax1, me.ay1, sync_addr(W_QKV)),
                                             me.nall);
    noc_async_writes_flushed();
}

void kv_read(uint32_t l) {
    const uint32_t g = me.grp;
    const auto st = dram(ca(C_STAGE), STAGE_PAGE);
    const uint32_t kk = cb_base(CB_KK), vv = cb_base(CB_VV);
    for (uint32_t jj = 0; jj < M; ++jj) {
        const uint32_t j = (jj + g) % M;
        noc_async_read_page(spage(l, NQH + g, j), st, kk + j * HD_T * T16);
    }
    noc_async_read_barrier();
    const uint32_t sk = sync_addr(W_SRCKV), sv = sync_addr(W_SRCKV + 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sk) = l + 1;
    noc_async_write_multicast_loopback_src(kk, mcast_addr(me.gx0, me.gy0, me.gx1, me.gy1, kk), M * HD_T * T16, me.gn,
                                           true);
    noc_semaphore_set_multicast_loopback_src(sk, mcast_addr(me.gx0, me.gy0, me.gx1, me.gy1, sync_addr(W_KVK)), me.gn);
    for (uint32_t jj = 0; jj < M; ++jj) {
        const uint32_t j = (jj + g) % M;
        noc_async_read_page(spage(l, NQH + NKVH + g, j), st, vv + j * HD_T * T16);
    }
    noc_async_read_barrier();
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sv) = l + 1;
    noc_async_write_multicast_loopback_src(vv, mcast_addr(me.gx0, me.gy0, me.gx1, me.gy1, vv), M * HD_T * T16, me.gn,
                                           true);
    noc_semaphore_set_multicast_loopback_src(sv, mcast_addr(me.gx0, me.gy0, me.gx1, me.gy1, sync_addr(W_KVV)), me.gn);
    noc_async_writes_flushed();
}

void att_item(uint32_t l, uint32_t it) {
    const uint32_t h = it / 16, r = it % 16;
    cb_reserve_back(CB_AKV, AKV_CAP);
    const uint32_t a = get_write_ptr(CB_AKV);
    noc_async_read_page(spage(l, h, r), dram(ca(C_STAGE), STAGE_PAGE), a + AKV_Q * T16);
    for (uint32_t j = 0; j <= r; ++j) {
        rd16(ca(C_MASK), r * M + j, a + (AKV_MSK + j) * T16);
    }
    wait_ge(W_KVK, l + 1);
    land(CB_KK, KV_TILES);
    noc_async_read_barrier();
    cb_push_back(CB_AKV, AKV_CAP);
    wait_ge(W_KVV, l + 1);
    land(CB_VV, KV_TILES);
    cb_wait_front(CB_OUT, OUT_CAP);
    unicast_flag(me.rowx0, me.nocy[r], get_read_ptr(CB_OUT), cb_base(CB_INA) + h * HD_T * T16, HD_T * T16,
                 W_IA + h, l + 1);
    cb_pop_front(CB_OUT, OUT_CAP);
}

void att(uint32_t l) {
#ifdef MP_KVG
    if (me.kvr) {
        wait_ge(W_GCNT, (l + 1) * me.gcnt);
        kv_read(l);
    }
    wait_ge(W_QKV, l + 1);
#else
    wait_ge(W_QKV, l + 1);
    if (me.kvr) {
        kv_read(l);
    }
#endif
    for (uint32_t k = 0; k < me.nit; ++k) {
        att_item(l, me.it[k]);
    }
}

void oproj(uint32_t l) {
    if (me.x == 0) {
        wait_all(W_IA, NQH, l + 1);
        relay_row(cb_base(CB_INA), D_T * T16, W_IA_DONE, SRC_IA, l + 1);
    } else {
        wait_ge(W_IA_DONE, l + 1);
    }
    land(CB_INA, D_T);
    norm_out(2 * l + 1, l * GAM_PER_LAYER + GAM_G2);
}

void gateup(uint32_t l) {
    norm_in(2 * l + 1);
    const uint32_t y = me.nocy[me.y];
    for (uint32_t blk = 0; blk < GU_BLKS; ++blk) {
        cb_wait_front(CB_FO, GU_BLK);
        const uint32_t f = blk * GU_BLK;
        if (f < me.nf) {
            const uint32_t nb = me.nf - f < GU_BLK ? me.nf - f : GU_BLK;
            const uint32_t dst = cb_base(CB_INF) + (me.f0 + f) * T8;
            noc_async_write(get_read_ptr(CB_FO), get_noc_addr(me.rowx0, y, dst), nb * T8);
            noc_async_writes_flushed();
        }
        cb_pop_front(CB_FO, GU_BLK);
    }
    const uint32_t srcw = sync_addr(W_SRCU);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = l + 1;
    noc_async_write(srcw, get_noc_addr(me.rowx0, y, sync_addr(W_IF + me.x)), 4);
    noc_async_writes_flushed();
    if (me.x == 0) {
        wait_all(W_IF, C, l + 1);
        relay_row(cb_base(CB_INF), F_T * T8, W_IF_DONE, SRC_IF, l + 1);
    }
}

void down(uint32_t l, bool last_run, bool full) {
    const uint32_t b = me.y;
    if (me.x != 0) {
        wait_ge(W_IF_DONE, l + 1);
    }
    land(CB_INF, INF_CAP);
    if (l < N_DEEP && b < IMG_BANDS) {
        cb_reserve_back(CB_DP, D_T);
        const uint32_t a = get_write_ptr(CB_DP);
        for (uint32_t m = 0; m < IMG_T; ++m) {
            rd16(ca(C_PLACE), b * IMG_T + m, a + (DP_P + m) * T16);
            for (uint32_t j = 0; j < me.nx; ++j) {
                rd16(ca(C_DEEP0 + l), m * D_T + me.n0 + j, a + (DP_IMG + m * me.nx + j) * T16);
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_DP, D_T);
    }
    if (!last_run) {
        norm_out(2 * l + 2, (l + 1) * GAM_PER_LAYER + GAM_G1);
        return;
    }
    if (full) {
        // Final RMSNorm over all M row tiles -> full h_vlm [S_b, 2048] bf16!
        const uint32_t n = 2 * l + 2;
        cb_reserve_back(CB_G, 8);
        {
            const uint32_t a = get_write_ptr(CB_G);
            for (uint32_t j = 0; j < me.nx; ++j) {
                rd32(ca(C_GAM), GAM_FINAL + me.n0 + j, a + j * T32);
            }
            noc_async_read_barrier();
        }
        cb_push_back(CB_G, 8);
        cb_wait_front(CB_STO, 1);
        unicast_flag(me.rowx0, me.nocy[b], get_read_ptr(CB_STO), cb_base(CB_STAT) + me.x * T32, T32, W_ST + me.x, n + 1);
        cb_pop_front(CB_STO, 1);
        if (me.x == 0) {
            wait_all(W_ST, C, n + 1);
            relay_row(cb_base(CB_STAT), C * T32, W_ST_DONE, SRC_ST, n + 1);
        } else {
            wait_ge(W_ST_DONE, n + 1);
        }
        land(CB_STAT, C_MAX);
        cb_wait_front(CB_OUT, OUT_CAP);
        const uint32_t s = get_read_ptr(CB_OUT);
        const auto hv = dram(ca(C_HVLM), T16);
        for (uint32_t j = 0; j < me.nx; ++j) {
            noc_async_write_page(b * D_T + me.n0 + j, hv, s + j * T16);
        }
        noc_async_write_barrier();
        cb_pop_front(CB_OUT, OUT_CAP);
    }
    if (me.dump) {
        cb_wait_front(CB_O32, NX_MAX);
        const uint32_t s = get_read_ptr(CB_O32);
        const auto xd = dram(ca(C_XDUMP), T32);
        for (uint32_t j = 0; j < me.nx; ++j) {
            noc_async_write_page(b * D_T + me.n0 + j, xd, s + j * T32);
        }
        noc_async_write_barrier();
        cb_pop_front(CB_O32, NX_MAX);
    }
}

}  // namespace

void kernel_main() {
    load_args();
    for (uint32_t w = 0; w < N_SYNC; ++w) {
        *sync_ptr(w) = 0;
    }
    boot_barrier();
    const uint32_t nl = me.nl;
    const bool full = nl == N_LAYERS;
    init_consts();
    if (me.band()) {
        init_band();
        norm_out(0, GAM_G1);
    }
    for (uint32_t l = 0; l < nl; ++l) {
        if (me.band()) {
            qkv(l);
        }
        if (me.role & R_HUB) {
            hub_barrier(l);
        }
        att(l);
        if (me.band()) {
            oproj(l);
            gateup(l);
            down(l, l + 1 == nl, full);
        }
    }
    dbg(0xD0, 0xD0);
    noc_async_full_barrier();
}
