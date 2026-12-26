// SPDX-License-Identifier: Apache-2.0
//
// GR00T-N1.7 Stage 2A (GR00T_PREFIX) BRISC (NoC 1):
//   - 8 active bands (y=0..7, RB=2 row tiles/band -> 16 row tiles = 512 tokens)
//   - All 110 cores run attention across 8 KV group rectangles; K stored directly in [d, j] layout!
//   - Exact local 2-tile image splice (init_x0) & DeepStack residual adds (layers 0, 1, 2)
//   - Dedicated CB_BAR row barriers guarantee zero WAR races on aliased CB_INX/CB_INA/CB_DP!
#include "gp_dm.hpp"

using namespace gpx;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC0>();
#define GP_NOINL __attribute__((noinline))

struct Me {
    uint32_t idx, role, x, y, h0, nh, v0, nv, n0, nx, f0, nf;
    uint32_t nit, it[MAX_IT], grp, gx0, gy0, gx1, gy1, gn, t0r[RB];
    uint32_t rowx0, rowx1, nocy[NB];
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

GP_NOINL void rd16(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T16), l1); }
GP_NOINL void rd32(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T32), l1); }

GP_NOINL void unicast_flag(uint32_t dx, uint32_t dy, uint32_t src, uint32_t dst, uint32_t bytes,
                           uint32_t flag_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRCU);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write(src, get_noc_addr(dx, dy, dst), bytes);
    noc_async_write(srcw, get_noc_addr(dx, dy, sync_addr(flag_word)), 4);
    noc_async_writes_flushed();
}

GP_NOINL void send_flag_only(uint32_t dx, uint32_t dy, uint32_t flag_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRCU);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write(srcw, get_noc_addr(dx, dy, sync_addr(flag_word)), 4);
    noc_async_writes_flushed();
}

GP_NOINL void relay_row(uint32_t addr, uint32_t bytes, uint32_t flag_word, uint32_t src_word, uint32_t v) {
    const uint32_t y = me.nocy[me.y];
    const uint32_t srcw = sync_addr(W_SRC + src_word);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write_multicast(addr, mcast_addr(me.rowx0, y, me.rowx1, y, addr), bytes, C - 1, true);
    noc_semaphore_set_multicast(srcw, mcast_addr(me.rowx0, y, me.rowx1, y, sync_addr(flag_word)), C - 1);
    noc_async_writes_flushed();
}

uint32_t row_bar_gen = 0;
GP_NOINL void row_barrier() {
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
    me.v0 = rt(A_V0);
    me.nv = rt(A_NV);
    me.n0 = rt(A_N0);
    me.nx = rt(A_NX);
    me.f0 = rt(A_F0);
    me.nf = rt(A_NF);
    me.nit = rt(A_NIT);
    for (uint32_t k = 0; k < MAX_IT; ++k) {
        me.it[k] = rt(A_IT0 + k);
    }
    me.grp = rt(A_GRP);
    me.gx0 = rt(A_GX0);
    me.gy0 = rt(A_GY0);
    me.gx1 = rt(A_GX1);
    me.gy1 = rt(A_GY1);
    me.gn = rt(A_GN);
    me.t0r[0] = rt(A_T0_R0);
    me.t0r[1] = rt(A_T0_R1);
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

void init_consts() {
    cb_reserve_back(CB_CONST, N_CONST);
    for (uint32_t i = 0; i < N_CONST; ++i) {
        rd16(ca(C_CONST), i, get_write_ptr(CB_CONST) + i * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, N_CONST);
}

void init_band() {
    const uint32_t row0 = me.y * RB;
    cb_reserve_back(CB_GAM, GAM_TILES);
    {
        const uint32_t a = get_write_ptr(CB_GAM);
        for (uint32_t i = 0; i < GAM_TILES; ++i) {
            rd16(ca(C_GAM), me.x * GAM_TILES + i, a + i * T16);
        }
    }
    cb_reserve_back(CB_TAB, RB * 8);
    {
        const uint32_t a = get_write_ptr(CB_TAB);
        for (uint32_t r = 0; r < RB; ++r) {
            for (uint32_t t = 0; t < 8; ++t) {
                rd32(ca(C_ROPE), (row0 + r) * 8 + t, a + (r * 8 + t) * T32);
            }
        }
    }
    cb_reserve_back(CB_DP, DP_CAP);
    {
        const uint32_t a = get_write_ptr(CB_DP);
        for (uint32_t r = 0; r < RB; ++r) {
            for (uint32_t j = 0; j < me.nx; ++j) {
                rd16(ca(C_TEXT), (row0 + r) * D_T + me.n0 + j, a + (DP_TEXT + r * NX_MAX + j) * T16);
            }
            for (uint32_t m = 0; m < 2; ++m) {
                rd16(ca(C_PLACE), (row0 + r) * 2 + m, a + (DP_P + r * 2 + m) * T16);
                const uint32_t it = me.t0r[r] + m;
                for (uint32_t j = 0; j < me.nx; ++j) {
                    rd16(ca(C_IMG), it * D_T + me.n0 + j, a + (DP_IMG + (r * 2 + m) * NX_MAX + j) * T16);
                }
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_GAM, GAM_TILES);
    cb_push_back(CB_TAB, RB * 8);
    cb_push_back(CB_DP, DP_CAP);
}

// ------------------------------------------------------------------ RMSNorm exchange (ZERO C_GAM DRAM reads!)
GP_NOINL void norm_out(uint32_t n) {
    const uint32_t y = me.nocy[me.y];
    // Receive 1 CB_STO tile (2 packed cols: r0, r1)
    cb_wait_front(CB_STO, 1);
    unicast_flag(me.rowx0, y, get_read_ptr(CB_STO), cb_base(CB_STAT) + me.x * T32, T32, W_ST + me.x, n + 1);
    cb_pop_front(CB_STO, 1);
    // Receive 1 bfp8 CB_OUT8 push containing nx * RB tiles in k-major [j * RB + r] layout!
    cb_wait_front(CB_OUT8, OUT8_CAP);
    unicast_flag(me.rowx0, y, get_read_ptr(CB_OUT8), cb_base(CB_INX) + me.n0 * RB * T8, me.nx * RB * T8,
                 W_IX + me.x, n + 1);
    cb_pop_front(CB_OUT8, OUT8_CAP);
}

GP_NOINL void norm_in(uint32_t n) {
    if (me.x == 0) {
        wait_all(W_ST, C, n + 1);
        relay_row(cb_base(CB_STAT), C * T32, W_ST_DONE, SRC_ST, n + 1);
    } else {
        wait_ge(W_ST_DONE, n + 1);
    }
    land(CB_STAT, C_MAX);
    if (me.x == 0) {
        wait_all(W_IX, C, n + 1);
        relay_row(cb_base(CB_INX), D_T * RB * T8, W_IX_DONE, SRC_IX, n + 1);
    } else {
        wait_ge(W_IX_DONE, n + 1);
    }
    land(CB_INX, INX_CAP);
}

// ------------------------------------------------------------------ QKV(l) (bfp8 C_STAGE -> 1.88x faster DRAM!)
void qkv(uint32_t l) {
    const uint32_t row0 = me.y * RB;
    norm_in(2 * l);
    const auto st = dram(ca(C_STAGE), STAGE_PAGE);
    // 1. Q/K heads (each head pushes 1 bfp8 CB_OUT8 with r*HD_T + c = 8 tiles!)
    for (uint32_t j = 0; j < me.nh; ++j) {
        const uint32_t hh = me.h0 + j;
        cb_wait_front(CB_OUT8, OUT8_CAP);
        const uint32_t s = get_read_ptr(CB_OUT8);
        for (uint32_t r = 0; r < RB; ++r) {
            noc_async_write_page(spage(l, hh, row0 + r), st, s + r * STAGE_PAGE);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_OUT8, OUT8_CAP);
    }
    // 2. V col-tiles (1 bfp8 CB_OUT8 push with r*nv + i!)
    if (me.nv > 0) {
        cb_wait_front(CB_OUT8, OUT8_CAP);
        const uint32_t s = get_read_ptr(CB_OUT8);
        for (uint32_t r = 0; r < RB; ++r) {
            for (uint32_t i = 0; i < me.nv; ++i) {
                const uint32_t t = me.v0 + i;
                noc_async_write(s + (r * me.nv + i) * T8,
                                st.get_noc_addr(spage(l, NQH + NKVH + t / HD_T, row0 + r), (t % HD_T) * T8), T8);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_OUT8, OUT8_CAP);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(me.hubx, me.huby, sync_addr(W_QCNT)), 1);
    noc_async_atomic_barrier();
}

void hub_barrier(uint32_t l) {
    wait_ge(W_QCNT, (l + 1) * me.nband);
    const uint32_t srcw = sync_addr(W_SRC + SRC_QKV);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = l + 1;
    noc_semaphore_set_multicast_loopback_src(srcw, mcast_addr(me.ax0, me.ay0, me.ax1, me.ay1, sync_addr(W_QKV)),
                                             me.nall);
    noc_async_writes_flushed();
}

// ------------------------------------------------------------------ Attention(l) (bfp8 KV + batched all-Q DRAM read!)
void kv_read(uint32_t l) {
    const uint32_t g = me.grp;
    const auto st = dram(ca(C_STAGE), STAGE_PAGE);
    const uint32_t kk = cb_base(CB_INF) + AKV_KK * T8;
    const uint32_t vv = cb_base(CB_INF) + AKV_VV * T8;
    for (uint32_t jj = 0; jj < MT; ++jj) {
        const uint32_t j = (jj + g) % MT;
        const uint32_t pg = spage(l, NQH + g, j);
        for (uint32_t d = 0; d < HD_T; ++d) {
            noc_async_read(st.get_noc_addr(pg, d * T8), kk + (d * MT + j) * T8, T8);
        }
    }
    noc_async_read_barrier();
    const uint32_t sk = sync_addr(W_SRC + SRC_KVK);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sk) = l + 1;
    noc_async_write_multicast_loopback_src(kk, mcast_addr(me.gx0, me.gy0, me.gx1, me.gy1, kk), MT * HD_T * T8,
                                           me.gn, true);
    noc_semaphore_set_multicast_loopback_src(sk, mcast_addr(me.gx0, me.gy0, me.gx1, me.gy1, sync_addr(W_KVK)), me.gn);

    for (uint32_t jj = 0; jj < MT; ++jj) {
        const uint32_t j = (jj + g) % MT;
        noc_async_read_page(spage(l, NQH + NKVH + g, j), st, vv + j * STAGE_PAGE);
    }
    noc_async_read_barrier();
    const uint32_t sv = sync_addr(W_SRC + SRC_KVV);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sv) = l + 1;
    noc_async_write_multicast_loopback_src(vv, mcast_addr(me.gx0, me.gy0, me.gx1, me.gy1, vv), MT * HD_T * T8,
                                           me.gn, true);
    noc_semaphore_set_multicast_loopback_src(sv, mcast_addr(me.gx0, me.gy0, me.gx1, me.gy1, sync_addr(W_KVV)), me.gn);
    noc_async_writes_flushed();
}

void att(uint32_t l) {
    wait_ge(W_QKV, l + 1);
    const auto st = dram(ca(C_STAGE), STAGE_PAGE);
    auto read_all_q = [&]() {
        const uint32_t qq = cb_base(CB_INF) + AKV_QQ * T8;
        for (uint32_t k = 0; k < me.nit; ++k) {
            const uint32_t it = me.it[k];
            const uint32_t h = it / MT, r = it % MT;
            noc_async_read_page(spage(l, h, r), st, qq + k * STAGE_PAGE);
        }
        noc_async_read_barrier();
    };
    if (me.role & R_KVR) {
        kv_read(l);
        if (me.nit == 0) {
            return;
        }
        read_all_q();
    } else {
        if (me.nit == 0) {
            return;
        }
        // Overlap batched Q DRAM read with R_KVR's KV read & group multicast!
        read_all_q();
    }
    wait_ge(W_KVK, l + 1);
    wait_ge(W_KVV, l + 1);
    land(CB_INF, INF_CAP);

    for (uint32_t k = 0; k < me.nit; ++k) {
        const uint32_t it = me.it[k];
        const uint32_t h = it / MT, r = it % MT;
        const uint32_t band = r / RB, lr = r % RB;
        cb_wait_front(CB_OUT8, OUT8_CAP);
        unicast_flag(me.rowx0, me.nocy[band], get_read_ptr(CB_OUT8),
                     cb_base(CB_INA) + (lr * D_T + h * HD_T) * T8, HD_T * T8, W_IA + lr * NQH + h, l + 1);
        cb_pop_front(CB_OUT8, OUT8_CAP);
    }
}

// ------------------------------------------------------------------ OPROJ + GATEUP + DOWN
void oproj(uint32_t l) {
    if (me.x == 0) {
        wait_all(W_IA, RB * NQH, l + 1);
        relay_row(cb_base(CB_INA), RB * D_T * T8, W_IA_DONE, SRC_IA, l + 1);
    } else {
        wait_ge(W_IA_DONE, l + 1);
    }
    land(CB_INA, INX_CAP);
    // Guarantee ALL cores in this row popped CB_INA (== CB_INX) before norm_out writes CB_INX!
    row_barrier();
    norm_out(2 * l + 1);
}

void gateup(uint32_t l) {
    norm_in(2 * l + 1);
    const uint32_t y = me.nocy[me.y];
    for (uint32_t blk = 0; blk < GU_BLKS; ++blk) {
        cb_wait_front(CB_FO, FO_CAP);
        const uint32_t f = blk * GU_BLK;
        if (f < me.nf) {
            const uint32_t nb = (me.nf - f < GU_BLK) ? (me.nf - f) : GU_BLK;
            const uint32_t dst = cb_base(CB_INF) + (me.f0 + f) * RB * T8;
            noc_async_write(get_read_ptr(CB_FO), get_noc_addr(me.rowx0, y, dst), nb * RB * T8);
            noc_async_writes_flushed();
        }
        cb_pop_front(CB_FO, FO_CAP);
    }
    send_flag_only(me.rowx0, y, W_IF + me.x, l + 1);
    if (me.x == 0) {
        wait_all(W_IF, C, l + 1);
        relay_row(cb_base(CB_INF), F_T * RB * T8, W_IF_DONE, SRC_IF, l + 1);
    } else {
        wait_ge(W_IF_DONE, l + 1);
    }
    land(CB_INF, INF_CAP);
}

void down(uint32_t l, bool last_run, bool full) {
    const uint32_t row0 = me.y * RB;
    if (l < N_DEEP) {
        // CB_INX was popped BEFORE gateup pushed final CB_FO -> safe to write local CB_DP!
        cb_reserve_back(CB_DP, DP_CAP);
        const uint32_t a = get_write_ptr(CB_DP);
        for (uint32_t r = 0; r < RB; ++r) {
            for (uint32_t m = 0; m < 2; ++m) {
                rd16(ca(C_PLACE), (row0 + r) * 2 + m, a + (DP_P + r * 2 + m) * T16);
                const uint32_t it = me.t0r[r] + m;
                for (uint32_t j = 0; j < me.nx; ++j) {
                    rd16(ca(C_DEEP0 + l), it * D_T + me.n0 + j, a + (DP_IMG + (r * 2 + m) * NX_MAX + j) * T16);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_DP, DP_CAP);
    }
    if (!last_run) {
        if (l < N_DEEP) {
            // Wait until ALL cores in this row popped CB_DP (== CB_INX) before norm_out writes CB_INX!
            row_barrier();
        }
        norm_out(2 * l + 2);
        return;
    }
    if (full) {
        // Final layer: output raw residual (NO final RMSNorm!) -> C_OUT_BF [512, 2048] bf16!
        cb_wait_front(CB_OUT, OUT_CAP);
        const uint32_t s = get_read_ptr(CB_OUT);
        const auto ob = dram(ca(C_OUT_BF), T16);
        for (uint32_t r = 0; r < RB; ++r) {
            for (uint32_t j = 0; j < me.nx; ++j) {
                noc_async_write_page((row0 + r) * D_T + me.n0 + j, ob, s + (j * RB + r) * T16);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(CB_OUT, OUT_CAP);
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

}  // namespace

void kernel_main() {
    load_args();
    row_bar_gen = 0;
    for (uint32_t w = 0; w < N_SYNC; ++w) {
        *sync_ptr(w) = 0;
    }
    boot_barrier();
    const uint32_t nl = me.nl;
    const bool full = (nl == N_LAYERS);
#ifdef GP_PROF
    uint32_t prof[8] = {0};
    const bool is_p = (me.idx == 0);
    uint32_t t_boot = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
    init_consts();
    if (me.band()) {
        init_band();
        row_barrier();
        norm_out(0);
    }
#ifdef GP_PROF
    if (is_p) prof[0] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) - t_boot;
#endif
    for (uint32_t l = 0; l < nl; ++l) {
#ifdef GP_PROF
        uint32_t t0 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
        if (me.band()) {
            qkv(l);
        }
        if (me.role & R_HUB) {
            hub_barrier(l);
        }
#ifdef GP_PROF
        uint32_t t1 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
        att(l);
#ifdef GP_PROF
        uint32_t t2 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
        if (me.band()) {
            oproj(l);
#ifdef GP_PROF
            uint32_t t3 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
            gateup(l);
#ifdef GP_PROF
            uint32_t t4 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
            down(l, l + 1 == nl, full);
#ifdef GP_PROF
            uint32_t t5 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
            if (is_p) {
                prof[1] += t1 - t0;  // QKV
                prof[2] += t2 - t1;  // ATT
                prof[3] += t3 - t2;  // OPROJ + norm2
                prof[4] += t4 - t3;  // GATEUP
                prof[5] += t5 - t4;  // DOWN + norm1
            }
#endif
        }
    }
#ifdef GP_PROF
    if (is_p) {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_base(CB_SYNC));
        for (uint32_t i = 0; i < 8; ++i) p[i] = prof[i];
        asm volatile("fence" ::: "memory");
        noc_async_write_page(0, dram(ca(C_XDUMP), T32), cb_base(CB_SYNC));
        noc_async_write_barrier();
    }
#endif
    noc_async_full_barrier();
}
