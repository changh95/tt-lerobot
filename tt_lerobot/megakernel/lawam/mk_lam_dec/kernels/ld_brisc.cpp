// SPDX-License-Identifier: Apache-2.0
//
// LaWAM LAM_DECODER megakernel, BRISC (NoC 1): VLMToLAMQFormer (on R_QF) + 12L AdaLN LAMDecoderV2 -> h_t1_pred.
#include "ld_dm.hpp"

using namespace ldx;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC0>();
#define LD_NOINL __attribute__((noinline))

struct Me {
    uint32_t idx, role, x, y, h0, nh, n0, nx, f0, nf, y0, ny, nit, it[2], head, rx0, ry0, rx1, ry1, rn;
    uint32_t rowx0, rowx1, nocy[M];
    uint32_t ax0, ay0, ax1, ay1, nall, hubx, huby, nl, nband, vlm_m;
    bool band() const { return role & R_BAND; }
};
Me me;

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
LD_NOINL void rd16(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T16), l1); }
LD_NOINL void rd32(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T32), l1); }

LD_NOINL void row_mcast(uint32_t row, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t flag_word,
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
    me.y0 = rt(A_Y0);
    me.ny = rt(A_NY);
    me.nit = rt(A_NIT);
    me.it[0] = rt(A_IT0);
    me.it[1] = rt(A_IT1);
    me.head = rt(A_HEAD);
    me.rx0 = rt(A_RX0);
    me.ry0 = rt(A_RY0);
    me.rx1 = rt(A_RX1);
    me.ry1 = rt(A_RY1);
    me.rn = rt(A_RN);
    me.rowx0 = rt(A_ROWX0);
    me.rowx1 = rt(A_ROWX1);
    for (uint32_t i = 0; i < M; ++i) {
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
    me.vlm_m = ca(C_VLM_M);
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

void hub_flag(uint32_t cnt, uint32_t need, uint32_t flag, uint32_t src_word, uint32_t v) {
    wait_ge(cnt, need);
    const uint32_t srcw = sync_addr(W_SRC + src_word);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_semaphore_set_multicast_loopback_src(srcw, mcast_addr(me.ax0, me.ay0, me.ax1, me.ay1, sync_addr(flag)),
                                             me.nall);
    noc_async_writes_flushed();
}

void init_consts() {
    cb_reserve_back(CB_CONST, N_CONST);
    for (uint32_t i = 0; i < N_CONST; ++i) {
        rd16(ca(C_CONST), i, get_write_ptr(CB_CONST) + i * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, N_CONST);
}

// ------------------------------------------------------------------ QFormer on R_QF (core (0, 8))
// Streams act_sel + h_vlm columns and QFormer weights via CB_QFW (16-tile ring) to TRISC,
// then writes silu(c) [32, 1024] (32 tiles) to C_CBUF and broadcasts W_QF = 1 to all cores!
void qf_push_tiles(uint32_t dram_addr, uint32_t page0, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        cb_reserve_back(CB_QFW, 1);
        rd16(dram_addr, page0 + i, get_write_ptr(CB_QFW));
        noc_async_read_barrier();
        cb_push_back(CB_QFW, 1);
    }
}

void run_qformer() {
    const uint32_t vm = me.vlm_m;
    // 1) Push act_sel [vm tiles]
    qf_push_tiles(ca(C_ACTSEL), 0, vm);
    // 2) For each column tile j = 0..63 of h_vlm (2048/32 = 64), push h_vlm[0..vm-1, j]
    for (uint32_t j = 0; j < 64; ++j) {
        for (uint32_t r = 0; r < vm; ++r) {
            cb_reserve_back(CB_QFW, 1);
            rd16(ca(C_HVLM), r * 64 + j, get_write_ptr(CB_QFW));
            noc_async_read_barrier();
            cb_push_back(CB_QFW, 1);
        }
    }
    // 3) Stream QFormer weights 0..QF_WACT-1 (165 tiles)
    qf_push_tiles(ca(C_QFW), 0, QF_WACT);
    // 4) Step 8: interleave streaming 8 tiles (4x (W_act_in, b_act_in)) with draining 4 tiles of silu(c) from CB_OUT!
    const auto cb = dram(ca(C_CBUF), T16);
    for (uint32_t b0 = 0; b0 < D_T; b0 += 4) {
        qf_push_tiles(ca(C_QFW), QF_WACT + 2 * b0, 8);
        cb_wait_front(CB_OUT, OUT_CAP);
        const uint32_t s = get_read_ptr(CB_OUT);
        for (uint32_t k = 0; k < 4; ++k) {
            noc_async_write_page(b0 + k, cb, s + k * T16);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_OUT, OUT_CAP);
    }
    noc_async_write_barrier();
    // Multicast W_QF = 1 to all cores
    const uint32_t srcw = sync_addr(W_SRC + SRC_QF);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = 1;
    noc_semaphore_set_multicast_loopback_src(srcw, mcast_addr(me.ax0, me.ay0, me.ax1, me.ay1, sync_addr(W_QF)),
                                             me.nall);
    noc_async_writes_flushed();
}

// ------------------------------------------------------------------ Band init & AdaLN exchanges
void init_band() {
    const uint32_t b = me.y;
    cb_reserve_back(CB_HT, INF_CAP);
    {
        const uint32_t a = get_write_ptr(CB_HT);
        for (uint32_t k = 0; k < IN_T; ++k) {
            rd16(ca(C_HT), b * IN_T + k, a + k * T16);
        }
    }
    cb_reserve_back(CB_PB, 2 * M);
    {
        const uint32_t a = get_write_ptr(CB_PB);
        for (uint32_t j = 0; j < me.nx; ++j) {
            rd32(ca(C_POS), b * D_T + me.n0 + j, a + j * T32);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_HT, INF_CAP);
    cb_push_back(CB_PB, 2 * M);
}

void read_cbuf() {
    wait_ge(W_QF, 1);
    cb_reserve_back(CB_C, D_T);
    const uint32_t a = get_write_ptr(CB_C);
    for (uint32_t k = 0; k < D_T; ++k) {
        rd16(ca(C_CBUF), k, a + k * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_C, D_T);
}

// Stats-only exchange: ship CB_STO -> CB_STAT, wait all C columns -> land CB_STAT
void stat_exchange(uint32_t n) {
    const uint32_t b = me.y;
    cb_wait_front(CB_STO, 1);
    row_mcast(b, get_read_ptr(CB_STO), cb_base(CB_STAT) + me.x * T32, T32, W_ST + me.x, SRC_ST, n + 1);
    cb_pop_front(CB_STO, 1);
    wait_all(W_ST, C, n + 1);
    land(CB_STAT, C_MAX);
}

// Modulated x exchange: ship CB_OUT (nx tiles) -> CB_INX, wait all C columns -> land CB_INX
void ix_exchange(uint32_t n) {
    const uint32_t b = me.y;
    cb_wait_front(CB_OUT, OUT_CAP);
    row_mcast(b, get_read_ptr(CB_OUT), cb_base(CB_INX) + me.n0 * T16, me.nx * T16, W_IX + me.x, SRC_IX, n + 1);
    cb_pop_front(CB_OUT, OUT_CAP);
    wait_all(W_IX, C, n + 1);
    land(CB_INX, D_T);
}

void qkv(uint32_t l) {
    const uint32_t par = l & 1;
    const auto st = dram(ca(C_STAGE), STAGE_PAGE);
    for (uint32_t j = 0; j < me.nh; ++j) {
        const uint32_t u = me.h0 + j;
        cb_wait_front(CB_OUT, OUT_CAP);
        noc_async_write_page((par * NHU + u) * M + me.y, st, get_read_ptr(CB_OUT));
        noc_async_writes_flushed();
        cb_pop_front(CB_OUT, OUT_CAP);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(me.hubx, me.huby, sync_addr(W_QCNT)), 1);
    noc_async_atomic_barrier();
}

void kv_read(uint32_t l) {
    const uint32_t par = l & 1, h = me.head;
    const auto st = dram(ca(C_STAGE), STAGE_PAGE);
    const uint32_t kk = cb_base(CB_KK), vv = cb_base(CB_VV);
    for (uint32_t j = 0; j < M; ++j) {
        noc_async_read_page((par * NHU + NHEAD + h) * M + j, st, kk + j * STAGE_PAGE);
    }
    noc_async_read_barrier();
    const uint32_t sk = sync_addr(W_SRC + SRC_KV), sv = sync_addr(W_SRC + SRC_KV + 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sk) = l + 1;
    noc_async_write_multicast_loopback_src(kk, mcast_addr(me.rx0, me.ry0, me.rx1, me.ry1, kk), M * STAGE_PAGE, me.rn,
                                           true);
    noc_semaphore_set_multicast_loopback_src(sk, mcast_addr(me.rx0, me.ry0, me.rx1, me.ry1, sync_addr(W_KVK)), me.rn);
    for (uint32_t j = 0; j < M; ++j) {
        noc_async_read_page((par * NHU + 2 * NHEAD + h) * M + j, st, vv + j * STAGE_PAGE);
    }
    noc_async_read_barrier();
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sv) = l + 1;
    noc_async_write_multicast_loopback_src(vv, mcast_addr(me.rx0, me.ry0, me.rx1, me.ry1, vv), M * STAGE_PAGE, me.rn,
                                           true);
    noc_semaphore_set_multicast_loopback_src(sv, mcast_addr(me.rx0, me.ry0, me.rx1, me.ry1, sync_addr(W_KVV)), me.rn);
    noc_async_writes_flushed();
}

void att_item(uint32_t l, uint32_t it) {
    const uint32_t h = it / 16, r = it % 16, par = l & 1;
    cb_reserve_back(CB_AQ, HD_T);
    noc_async_read_page((par * NHU + h) * M + r, dram(ca(C_STAGE), STAGE_PAGE), get_write_ptr(CB_AQ));
    wait_ge(W_KVK, l + 1);
    land(CB_KK, M * HD_T);
    noc_async_read_barrier();
    cb_push_back(CB_AQ, HD_T);
    wait_ge(W_KVV, l + 1);
    land(CB_VV, M * HD_T);
    cb_wait_front(CB_OUT, OUT_CAP);
    row_mcast(r, get_read_ptr(CB_OUT), cb_base(CB_INA) + 2 * h * T16, HD_T * T16, W_IA + h, SRC_IA, l + 1);
    cb_pop_front(CB_OUT, OUT_CAP);
}

void att(uint32_t l) {
    wait_ge(W_QKV, l + 1);
    if (me.role & R_KVR) {
        kv_read(l);
    }
    for (uint32_t k = 0; k < me.nit; ++k) {
        att_item(l, me.it[k]);
    }
}

void proj(uint32_t l) {
    wait_all(W_IA, NHEAD, l + 1);
    land(CB_INA, INF_CAP);
    stat_exchange(2 * l + 1);
    ix_exchange(2 * l + 1);
}

void fc1(uint32_t l) {
    const uint32_t y = me.nocy[me.y];
    for (uint32_t blk = 0; blk < FB_BLKS; ++blk) {
        cb_wait_front(CB_FO, FO_CAP);
        const uint32_t f = blk * FB;
        if (f < me.nf) {
            const uint32_t nb = me.nf - f < FB ? me.nf - f : FB;
            const uint32_t dst = cb_base(CB_INF) + (me.f0 + f) * T16;
            noc_async_write_multicast_loopback_src(get_read_ptr(CB_FO), mcast_addr(me.rowx0, y, me.rowx1, y, dst),
                                                   nb * T16, C, false);
            noc_async_writes_flushed();
        }
        cb_pop_front(CB_FO, FO_CAP);
    }
    noc_async_write_barrier();
    const uint32_t srcw = sync_addr(W_SRC + SRC_IF);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = l + 1;
    noc_semaphore_set_multicast_loopback_src(srcw, mcast_addr(me.rowx0, y, me.rowx1, y, sync_addr(W_IF + me.x)), C);
    noc_async_writes_flushed();
}

void fc2(uint32_t l, bool last_layer) {
    wait_all(W_IF, C, l + 1);
    land(CB_INF, INF_CAP);
    if (!last_layer) {
        stat_exchange(2 * l + 2);
        return;
    }
    // Last layer: gather bf16(x) into CB_INX for project_output(1024 -> 768) + last_ln(768)!
    ix_exchange(2 * l + 2);
    // Load last_ln gamma & beta for this column's ny tiles into CB_PB[0..2*ny-1]
    cb_reserve_back(CB_PB, 2 * M);
    {
        const uint32_t a = get_write_ptr(CB_PB);
        for (uint32_t j = 0; j < me.ny; ++j) {
            rd32(ca(C_LASTLN), me.y0 + j, a + j * T32);
            rd32(ca(C_LASTLN), IN_T + me.y0 + j, a + (NY_MAX + j) * T32);
        }
        noc_async_read_barrier();
    }
    cb_push_back(CB_PB, 2 * M);
    stat_exchange(2 * l + 3);
    cb_wait_front(CB_OUT, OUT_CAP);
    const uint32_t s = get_read_ptr(CB_OUT);
    const auto out = dram(ca(C_HT1), T16);
    for (uint32_t j = 0; j < me.ny; ++j) {
        noc_async_write_page(me.y * IN_T + me.y0 + j, out, s + j * T16);
    }
    noc_async_write_barrier();
    cb_pop_front(CB_OUT, OUT_CAP);
}

}  // namespace

void kernel_main() {
    load_args();
    for (uint32_t w = 0; w < N_SYNC; ++w) {
        *sync_ptr(w) = 0;
    }
    boot_barrier();
    init_consts();
    if (me.role & R_QF) {
        run_qformer();
    }
    if (me.band()) {
        init_band();
        stat_exchange(0);
        read_cbuf();
    }
    const uint32_t nl = me.nl;
    for (uint32_t l = 0; l < nl; ++l) {
        if (me.band()) {
            ix_exchange(2 * l);
            qkv(l);
        }
        if (me.role & R_HUB) {
            hub_flag(W_QCNT, (l + 1) * me.nband, W_QKV, SRC_QKV, l + 1);
        }
        att(l);
        if (me.band()) {
            proj(l);
            fc1(l);
            fc2(l, l + 1 == nl);
        }
    }
    noc_async_full_barrier();
}
