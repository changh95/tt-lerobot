// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (LBV2_VISION) BRISC (NoC 1): Qwen3-VL-4B 24L ViT + 3 DeepStack + Final Merger (out=2560, MN_T=80).
// Supports C_PIX_ROW0 & C_OUT_ROW0 so cams=2 (cam 0+1) and cams=1 (cam 2) write directly into unified [192, 2560].
#include "lv_dm.hpp"

using namespace lvx;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC0>();
#define LV_NOINL __attribute__((noinline))

struct Me {
    uint32_t idx, role, x, y, h0, nh, n0, nx, f0, nf, m0, nm, nit, it[3], pair, sx0, sy0, sx1, sy1, sn, stry[4];
    uint32_t rowx0, rowx1, nocy[NB];
    uint32_t ax0, ay0, ax1, ay1, nall, hubx, huby, nl, nband, pix_row0, out_row0;
    bool band() const { return role & R_BAND; }
};
Me me;

FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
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
LV_NOINL void rd16(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T16), l1); }
LV_NOINL void rd32(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T32), l1); }

constexpr uint32_t STAGE_M = MTK + 1;

LV_NOINL void unicast_flag(uint32_t dx, uint32_t dy, uint32_t src, uint32_t dst, uint32_t bytes,
                           uint32_t flag_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRCU);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write(src, get_noc_addr(dx, dy, dst), bytes);
    noc_async_write(srcw, get_noc_addr(dx, dy, sync_addr(flag_word)), 4);
    noc_async_writes_flushed();
}

LV_NOINL void relay_row(uint32_t addr, uint32_t bytes, uint32_t flag_word, uint32_t src_word, uint32_t v) {
    const uint32_t y = me.nocy[me.y];
    const uint32_t srcw = sync_addr(W_SRC + src_word);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write_multicast(addr, mcast_addr(me.rowx0, y, me.rowx1, y, addr), bytes, C - 1, true);
    noc_semaphore_set_multicast(srcw, mcast_addr(me.rowx0, y, me.rowx1, y, sync_addr(flag_word)), C - 1);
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
    me.nband = ca(C_NBAND);
    me.pix_row0 = ca(C_PIX_ROW0);
    me.out_row0 = ca(C_OUT_ROW0);
}

void boot_barrier() {
    const uint32_t sem_boot = get_semaphore(0);
    const uint32_t sem_go = get_semaphore(1);
    noc_semaphore_inc(get_noc_addr(me.hubx, me.huby, sem_boot), 1);
    noc_async_atomic_barrier();
    if (me.role & R_HUB) {
        volatile tt_l1_ptr uint32_t* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_boot);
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

void hub_flag(uint32_t cnt, uint32_t need, uint32_t flag, uint32_t src_word, uint32_t v) {
    wait_ge(cnt, need);
    const uint32_t srcw = sync_addr(W_SRC + src_word);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_semaphore_set_multicast_loopback_src(srcw, mcast_addr(me.ax0, me.ay0, me.ax1, me.ay1, sync_addr(flag)),
                                             me.nall);
    noc_async_writes_flushed();
}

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
            const uint32_t t = me.pix_row0 + RBK * me.y + r;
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

void att(uint32_t l) {
    wait_ge(W_QKV, l + 1);
    if (me.role & R_KVR) {
        kv_read(l);
    }
    if (me.nit > 0) {
        att_land(l, me.it[0]);
    }
    for (uint32_t k = 0; k < me.nit; ++k) {
        if (k + 1 < me.nit) {
            att_land(l, me.it[k + 1]);
        }
        att_ship(l, me.it[k]);
    }
}

void proj(uint32_t l) {
    if (me.x == 0) {
        wait_all(W_IA, RBK * NHEAD, l + 1);
        relay_row(cb_base(CB_INA), RBK * D_T * T16, W_IA_DONE, SRC_IA, l + 1);
    } else {
        wait_ge(W_IA_DONE, l + 1);
    }
    land(CB_INA, INA_CAP);
    norm_out(2 * l + 1);
}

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

void fc2(uint32_t l) {
    if (me.x != 0) {
        wait_ge(W_IF_DONE, fgen_block(l));
    }
    land(CB_INF, INF_CAP);
    norm_out(2 * l + 2);
}

void mrg_produce(uint32_t d) {
#ifdef LV_CAM1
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
#ifdef LV_CAM1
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
}

void mrg_compute(uint32_t d) {
    wait_ge(W_MRG, d + 1);
    {
        const uint32_t a = cb_base(CB_INA);
        const auto ms = dram(ca(C_MSTAGE), T16);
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
    }
    const uint32_t gen = MA[d] + 2 + d;
    f_gather(MFB_BLKS, MFB, 1, MRG_F_OFF, gen);
    if (me.x != 0) {
        wait_ge(W_IF_DONE, gen);
    }
    land(CB_INF, INF_CAP);
    cb_wait_front(CB_OUT, OUT_CAP);
    {
        const uint32_t s = get_read_ptr(CB_OUT);
        const auto od = dram(ca(d < 3 ? C_DEEP0 + d : C_IMG), T16);
        const uint32_t out_row = me.out_row0 + me.y;
        for (uint32_t j = 0; j < me.nm; ++j) {
            noc_async_write_page(out_row * MN_T + me.m0 + j, od, s + j * T16);
        }
        noc_async_write_barrier();
    }
    cb_pop_front(CB_OUT, OUT_CAP);
}

}  // namespace

void kernel_main() {
    load_args();
    for (uint32_t w = 0; w < N_SYNC; ++w) {
        *sync_ptr(w) = 0;
    }
    boot_barrier();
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
            fc2(l);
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
    noc_async_full_barrier();
}
