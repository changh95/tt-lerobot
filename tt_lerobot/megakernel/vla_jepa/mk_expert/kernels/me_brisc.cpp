// SPDX-License-Identifier: Apache-2.0
//
// VLA-JEPA EXPERT megakernel, BRISC (NoC 1):
//   - 1-hop direct 24 -> Hub 23 half-tile (2 KB, Faces 0&2) LN stats + VectorMode::C face copy!
//   - Folded LN2 directly into FF0: x ships immediately to H_X -> all 48 FF0 cores start matmul
//     IN PARALLEL with Hub 23 reducing [EXT0, EXT1, rstd0, rstd1]!
//   - 64B DRAM ctrl_buf broadcast at boot -> zero-recapture runtime N=1..16!
#include "me_dm.hpp"

using namespace mex;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC0>();
#define ME_NOINL __attribute__((noinline))

struct Me {
    uint32_t idx, role, att0x, att0y, att1x, att1y, ownx, owny;
    uint32_t ax0, ay0, ax1, ay1;
    uint32_t ox0, oy0, ox1, oy1;
    uint32_t g1x0, g1y0, g1x1, g1y1;
    uint32_t d1x0, d1y0, d1x1, d1y1;
    uint32_t hubx, huby, hxx, hxy;
    uint32_t has_state, nsteps;
    bool own() const { return role & R_OWN; }
    bool att() const { return role & R_ATT; }
    bool hub() const { return role & R_HUB; }
    bool hx() const { return role & R_HX; }
    bool d1() const { return role & R_D1; }
};
Me me;

FORCE_INLINE auto dram(uint32_t addr, uint32_t page_bytes) { return TensorAccessor(acc_dram, addr, page_bytes); }
ME_NOINL void rd16(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T16), l1); }
ME_NOINL void rd32(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T32), l1); }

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

ME_NOINL void unicast_flag(uint32_t dx, uint32_t dy, uint32_t src, uint32_t dst, uint32_t bytes,
                           uint32_t flag_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRC + SRC_U0);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write(src, get_noc_addr(dx, dy, dst), bytes);
    noc_async_write(srcw, get_noc_addr(dx, dy, sync_addr(flag_word)), 4);
    noc_async_writes_flushed();
}

ME_NOINL void unicast2_flag(uint32_t dx, uint32_t dy, uint32_t src0, uint32_t dst0, uint32_t src1, uint32_t dst1,
                            uint32_t bytes, uint32_t flag_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRC + SRC_U0);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write(src0, get_noc_addr(dx, dy, dst0), bytes);
    noc_async_write(src1, get_noc_addr(dx, dy, dst1), bytes);
    noc_async_write(srcw, get_noc_addr(dx, dy, sync_addr(flag_word)), 4);
    noc_async_writes_flushed();
}

ME_NOINL void relay_rect(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t ncores,
                         uint32_t addr, uint32_t bytes, uint32_t flag_word, uint32_t src_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRC + src_word);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write_multicast(addr, mcast_addr(x0, y0, x1, y1, addr), bytes, ncores - 1, true);
    noc_semaphore_set_multicast(srcw, mcast_addr(x0, y0, x1, y1, sync_addr(flag_word)), ncores - 1);
    noc_async_writes_flushed();
    *sync_ptr(flag_word) = v;
}

ME_NOINL void mcast_ext(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t ncores,
                        uint32_t addr, uint32_t bytes, uint32_t flag_word, uint32_t src_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRC + src_word);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write_multicast(addr, mcast_addr(x0, y0, x1, y1, addr), bytes, ncores, true);
    noc_semaphore_set_multicast(srcw, mcast_addr(x0, y0, x1, y1, sync_addr(flag_word)), ncores);
    noc_async_writes_flushed();
}

ME_NOINL void mcast_from(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t ncores,
                         uint32_t src, uint32_t dst, uint32_t bytes, uint32_t flag_word, uint32_t src_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRC + src_word);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write_multicast_loopback_src(src, mcast_addr(x0, y0, x1, y1, dst), bytes, ncores, true);
    noc_semaphore_set_multicast_loopback_src(srcw, mcast_addr(x0, y0, x1, y1, sync_addr(flag_word)), ncores);
    noc_async_writes_flushed();
}

// Expand VectorMode::C fp32 tiles [t0..t1-1] by copying Faces 0/2 -> Faces 1/3 locally in L1!
ME_NOINL void dup_faces_02_to_13(uint32_t base, uint32_t t0, uint32_t t1) {
    for (uint32_t t = t0; t < t1; ++t) {
        const uint32_t b = base + t * T32;
        noc_async_write(b, get_noc_addr(b + 1024), 1024);
        noc_async_write(b + 2048, get_noc_addr(b + 3072), 1024);
    }
    noc_async_write_barrier();
}

void boot_barrier_and_ctrl() {
    const uint32_t sem_boot = get_semaphore(0);
    const uint32_t sem_go = get_semaphore(1);
    const uint32_t ctrl_l1 = cb_base(CB_CTRL);
    cb_reserve_back(CB_CTRL, 1);
    if (me.hub()) {
        // Zero Faces 1 & 3 of all 24 CB_ST slots once at boot (owners only deposit Faces 0 & 2 = 2 KB!)
        const uint32_t z = cb_base(CB_ST) + 1024;
        volatile tt_l1_ptr uint32_t* zp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(z);
        for (uint32_t i = 0; i < 256; ++i) {
            zp[i] = 0;
        }
        for (uint32_t t = 0; t < DT; ++t) {
            for (uint32_t f = 1; f < 4; f += 2) {
                const uint32_t a = cb_base(CB_ST) + t * T32 + f * 1024;
                if (a != z) {
                    noc_async_write(z, get_noc_addr(a), 1024);
                }
            }
        }
        noc_async_read_page(0, dram(ca(C_CTRL), CTRL_BYTES), ctrl_l1);
        noc_async_read_barrier();
        noc_async_write_barrier();
    }
    noc_semaphore_inc(get_noc_addr(me.hubx, me.huby, sem_boot), 1);
    noc_async_atomic_barrier();
    if (me.hub()) {
        volatile tt_l1_ptr uint32_t* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_boot);
        while (true) {
            invalidate_l1_cache();
            if (*b >= NCORES) break;
        }
        noc_async_write_multicast_loopback_src(
            ctrl_l1, mcast_addr(me.ax0, me.ay0, me.ax1, me.ay1, ctrl_l1), CTRL_BYTES, NCORES, true);
        noc_async_write_barrier();
        volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go);
        *go = 1;
        noc_semaphore_set_multicast_loopback_src(sem_go, mcast_addr(me.ax0, me.ay0, me.ax1, me.ay1, sem_go), NCORES);
        noc_async_writes_flushed();
    }
    wait_go(sem_go);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    me.nsteps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_l1)[0];
    cb_push_back(CB_CTRL, 1);
}

// Running cumulative round counters (strictly monotonic per participant set!)
uint32_t r_xn = 0, r_xno = 0, r_xnd1 = 0, r_xnd_hx = 0, r_o = 0, r_od = 0;
uint32_t r_std = 0, r_mr = 0, r_mra = 0, r_f = 0, r_pt = 0, r_ql = 0;

// 1-hop direct 24 -> Hub 23 half-tile (2 KB, Faces 0&2) LN stats -> 16 KB mcast to 24 owners (AdaLN)!
void ln_stats_owners() {
    ++r_std;
    ++r_mr;
    if (me.own()) {
        cb_wait_front(CB_STO, 1);
        const uint32_t s = get_read_ptr(CB_STO);
        const uint32_t d = cb_base(CB_ST) + me.idx * T32;
        unicast2_flag(me.hubx, me.huby, s, d, s + 2048, d + 2048, 1024, W_STD + me.idx, r_std);
        cb_pop_front(CB_STO, 1);
    }
    if (me.hub()) {
        wait_all(W_STD, DT, r_std);
        land(CB_ST, DT);
        cb_wait_front(CB_OUT32, 4);
        const uint32_t src = get_read_ptr(CB_OUT32);
        dup_faces_02_to_13(src, 0, 4);
        mcast_from(me.ox0, me.oy0, me.ox1, me.oy1, DT, src, cb_base(CB_MR), 4 * T32, W_MR, SRC_MR, r_mr);
        cb_pop_front(CB_OUT32, 4);
    }
    if (me.own()) {
        wait_ge(W_MR, r_mr);
        land(CB_MR, 4);
    }
}

// Folded LN2 for FF0: owners ship bfp8(x) -> H_X AND 2 KB stats -> Hub 23 BACK-TO-BACK!
// H_X IMMEDIATELY relays x -> all 48 FF0 cores (start matmuls right away!) while Hub 23 reduces [EXT0, EXT1, rstd0, rstd1]!
void ln2_ff0_exchange() {
    ++r_xn;
    ++r_xnd_hx;
    ++r_std;
    ++r_mra;
    if (me.own()) {
        // Ship bfp8(x[0..1]) -> H_X FIRST so FF0 cores start K=24 matmuls immediately!
        cb_wait_front(CB_FO8, 4);
        const uint32_t sx = get_read_ptr(CB_FO8);
        const uint32_t dx = cb_base(CB_XN);
        unicast2_flag(me.hxx, me.hxy, sx, dx + me.idx * T8, sx + T8, dx + (DT + me.idx) * T8, T8,
                      W_XND + me.idx, r_xnd_hx);
        cb_pop_front(CB_FO8, 4);

        // Ship 2 KB stats (Faces 0&2) -> Hub 23 immediately after!
        cb_wait_front(CB_STO, 1);
        const uint32_t ss = get_read_ptr(CB_STO);
        const uint32_t ds = cb_base(CB_ST) + me.idx * T32;
        unicast2_flag(me.hubx, me.huby, ss, ds, ss + 2048, ds + 2048, 1024, W_STD + me.idx, r_std);
        cb_pop_front(CB_STO, 1);
    }
    // Hub 23 starts stats reduction IMMEDIATELY while H_X relays x to all 48 cores!
    if (me.hub()) {
        wait_all(W_STD, DT, r_std);
        land(CB_ST, DT);
        cb_wait_front(CB_OUT16, 4);
        cb_wait_front(CB_OUT32, 4);
        const uint32_t se = get_read_ptr(CB_OUT16);
        const uint32_t sr = get_read_ptr(CB_OUT32);
        // Copy Faces 0/2 -> 1/3 for bf16 EXT0/1 (512 B/face) and fp32 rstd0/1 (1024 B/face)
        for (uint32_t t = 0; t < 2; ++t) {
            const uint32_t be = se + t * T16;
            noc_async_write(be, get_noc_addr(be + 512), 512);
            noc_async_write(be + 1024, get_noc_addr(be + 1536), 512);
            const uint32_t br = sr + t * T32;
            noc_async_write(br, get_noc_addr(br + 1024), 1024);
            noc_async_write(br + 2048, get_noc_addr(br + 3072), 1024);
        }
        noc_async_write_barrier();
        noc_async_write_multicast_loopback_src(
            se, mcast_addr(me.ax0, me.ay0, me.ax1, me.ay1, cb_base(CB_EXT)), 2 * T16, NCORES, true);
        mcast_from(me.ax0, me.ay0, me.ax1, me.ay1, NCORES, sr, cb_base(CB_MR), 2 * T32, W_MRA, SRC_MRA, r_mra);
        cb_pop_front(CB_OUT16, 4);
        cb_pop_front(CB_OUT32, 4);
    }
    if (me.hx()) {
        wait_all(W_XND, DT, r_xnd_hx);
        relay_rect(me.ax0, me.ay0, me.ax1, me.ay1, NCORES, cb_base(CB_XN), RT * DT * T8, W_XN, SRC_XN, r_xn);
    }
    wait_ge(W_XN, r_xn);
    land(CB_XN, RT * DT);
    wait_ge(W_MRA, r_mra);
    land(CB_EXT, 2);
    land(CB_MR, 4);
}

// target: 0 = 24 owners (RT=2, cross Q), 1 = all 48 cores (RT=2, self QKV), 2 = 32 D1 cores (r=0 only)
void xhat_exchange(uint32_t target) {
    if (target == 0) {
        ++r_xno;
        if (me.own()) {
            cb_wait_front(CB_FO8, 4);
            const uint32_t s = get_read_ptr(CB_FO8);
            const uint32_t d = cb_base(CB_XN);
            unicast2_flag(me.hubx, me.huby, s, d + me.idx * T8, s + T8, d + (DT + me.idx) * T8, T8,
                          W_XND + me.idx, r_xno);
            cb_pop_front(CB_FO8, 4);
        }
        if (me.hub()) {
            wait_all(W_XND, DT, r_xno);
            relay_rect(me.ox0, me.oy0, me.ox1, me.oy1, DT, cb_base(CB_XN), RT * DT * T8, W_XNO, SRC_XNO, r_xno);
        }
        if (me.own()) {
            wait_ge(W_XNO, r_xno);
            land(CB_XN, RT * DT);
        }
    } else if (target == 1) {
        ++r_xn;
        ++r_xnd_hx;
        if (me.own()) {
            cb_wait_front(CB_FO8, 4);
            const uint32_t s = get_read_ptr(CB_FO8);
            const uint32_t d = cb_base(CB_XN);
            unicast2_flag(me.hxx, me.hxy, s, d + me.idx * T8, s + T8, d + (DT + me.idx) * T8, T8,
                          W_XND + me.idx, r_xnd_hx);
            cb_pop_front(CB_FO8, 4);
        }
        if (me.hx()) {
            wait_all(W_XND, DT, r_xnd_hx);
            relay_rect(me.ax0, me.ay0, me.ax1, me.ay1, NCORES, cb_base(CB_XN), RT * DT * T8, W_XN, SRC_XN, r_xn);
        }
        wait_ge(W_XN, r_xn);
        land(CB_XN, RT * DT);
    } else {
        ++r_xnd1;
        ++r_xnd_hx;
        if (me.own()) {
            cb_wait_front(CB_FO8, 4);
            unicast_flag(me.hxx, me.hxy, get_read_ptr(CB_FO8), cb_base(CB_XN) + me.idx * T8, T8,
                         W_XND + me.idx, r_xnd_hx);
            cb_pop_front(CB_FO8, 4);
        }
        if (me.hx()) {
            wait_all(W_XND, DT, r_xnd_hx);
            mcast_ext(me.d1x0, me.d1y0, me.d1x1, me.d1y1, HID_T, cb_base(CB_XN), DT * T8, W_XND1, SRC_XND1, r_xnd1);
        }
        if (me.d1()) {
            wait_ge(W_XND1, r_xnd1);
            land(CB_XN, RT * DT);
        }
    }
}

void issue_step_mod(uint32_t step, uint32_t blk_idx) {
    cb_reserve_back(CB_MOD, 2);
    const uint32_t a = get_write_ptr(CB_MOD);
    const uint32_t row0 = (step * (NBLK + 1) + blk_idx) * 2;
    rd32(ca(C_STEPMOD), row0 * DT + me.idx, a);
    rd32(ca(C_STEPMOD), (row0 + 1) * DT + me.idx, a + T32);
}

void finish_step_mod() {
    noc_async_read_barrier();
    cb_push_back(CB_MOD, 2);
}

}  // namespace

void kernel_main() {
    r_xn = r_xno = r_xnd1 = r_xnd_hx = r_o = r_od = r_std = r_mr = r_mra = r_f = r_pt = r_ql = 0;
    me.idx = rt(A_IDX);
    me.role = rt(A_ROLE);
    me.att0x = rt(A_ATT0_X);
    me.att0y = rt(A_ATT0_Y);
    me.att1x = rt(A_ATT1_X);
    me.att1y = rt(A_ATT1_Y);
    me.ownx = rt(A_OWN_X);
    me.owny = rt(A_OWN_Y);
    me.ax0 = ca(C_ALL_X0); me.ay0 = ca(C_ALL_Y0); me.ax1 = ca(C_ALL_X1); me.ay1 = ca(C_ALL_Y1);
    me.ox0 = ca(C_OWN_X0); me.oy0 = ca(C_OWN_Y0); me.ox1 = ca(C_OWN_X1); me.oy1 = ca(C_OWN_Y1);
    me.g1x0 = ca(C_G1_X0); me.g1y0 = ca(C_G1_Y0); me.g1x1 = ca(C_G1_X1); me.g1y1 = ca(C_G1_Y1);
    me.d1x0 = ca(C_D1_X0); me.d1y0 = ca(C_D1_Y0); me.d1x1 = ca(C_D1_X1); me.d1y1 = ca(C_D1_Y1);
    me.hubx = ca(C_HUB_X); me.huby = ca(C_HUB_Y);
    me.hxx = ca(C_HX_X); me.hxy = ca(C_HX_Y);
    me.has_state = ca(C_HAS_STATE);

    for (uint32_t w = 0; w < N_SYNC; ++w) {
        *sync_ptr(w) = 0;
    }
    boot_barrier_and_ctrl();

    // ---------------------------------------------------------------- call prologue
    cb_reserve_back(CB_CONST, N_CONST);
    for (uint32_t i = 0; i < N_CONST; ++i) {
        rd16(ca(C_CONST), i, get_write_ptr(CB_CONST) + i * T16);
    }
    if (me.own()) {
        cb_reserve_back(CB_POS, 2);
        const uint32_t a = get_write_ptr(CB_POS);
        rd32(ca(C_POS), me.idx, a);
        rd32(ca(C_POS), DT + me.idx, a + T32);
    }
    if (me.hub()) {
        cb_reserve_back(CB_MR, 4);
        rd32(ca(C_NOISE), 0, get_write_ptr(CB_MR));
    }
    if (me.has_state && me.d1()) {
        cb_reserve_back(CB_STATE, 1);
        rd16(ca(C_STATE), 0, get_write_ptr(CB_STATE));
    }
    cb_reserve_back(CB_COND, COND_CAP);
    {
        const uint32_t a = get_write_ptr(CB_COND);
        for (uint32_t t = 0; t < COND_T; ++t) {
            rd16(ca(C_COND), t, a + t * T16);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, N_CONST);
    if (me.own()) cb_push_back(CB_POS, 2);
    if (me.hub()) cb_push_back(CB_MR, 4);
    if (me.has_state && me.d1()) cb_push_back(CB_STATE, 1);
    cb_push_back(CB_COND, COND_CAP);

    {
        const uint32_t kv = me.idx / DT;
        const uint32_t d = me.idx & 1u;
        const uint32_t kv_base = cb_base(CB_KV);
        for (uint32_t p = 0; p < 4; ++p) {
            cb_wait_front(CB_OUT16, 4);
            const uint32_t s = get_read_ptr(CB_OUT16);
            const uint32_t b0 = 2 * p, b1 = 2 * p + 1;
            const uint32_t dst0 = kv_base + (b0 * 4 + kv * 2 + d) * T16;
            const uint32_t dst1 = kv_base + (b1 * 4 + kv * 2 + d) * T16;
            noc_async_write(s, get_noc_addr(me.att0x, me.att0y, dst0), T16);
            noc_async_write(s + T16, get_noc_addr(me.att0x, me.att0y, dst1), T16);
            noc_async_write(s, get_noc_addr(me.att1x, me.att1y, dst0), T16);
            noc_async_write(s + T16, get_noc_addr(me.att1x, me.att1y, dst1), T16);
            noc_async_writes_flushed();
            cb_pop_front(CB_OUT16, 4);
        }
        const uint32_t srcw = sync_addr(W_SRC + SRC_U0);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = 1;
        const uint32_t fw = sync_addr(W_KV + kv * 2 + d);
        noc_async_write(srcw, get_noc_addr(me.att0x, me.att0y, fw), 4);
        noc_async_write(srcw, get_noc_addr(me.att1x, me.att1y, fw), 4);
        noc_async_writes_flushed();
    }
    if (me.att()) {
        wait_all(W_KV, 4, 1);
        land(CB_KV, 32);
    }

    if (me.has_state) {
        ++r_od;
        ++r_o;
        if (me.d1()) {
            cb_wait_front(CB_FO8, 4);
            unicast_flag(me.hubx, me.huby, get_read_ptr(CB_FO8), cb_base(CB_O) + me.idx * T8, T8,
                         W_OD + me.idx, r_od);
            cb_pop_front(CB_FO8, 4);
        }
        if (me.hub()) {
            wait_all(W_OD, HID_T, r_od);
            relay_rect(me.ox0, me.oy0, me.ox1, me.oy1, DT, cb_base(CB_O), HID_T * T8, W_O, SRC_O, r_o);
        }
        if (me.own()) {
            wait_ge(W_O, r_o);
            land(CB_O, RT * DT);
        }
    }

    // ---------------------------------------------------------------- N Euler steps
    for (uint32_t step = 0; step < me.nsteps; ++step) {
        if (me.own()) {
            cb_reserve_back(CB_MOD, 2);
            rd32(ca(C_ENCB), step * DT + me.idx, get_write_ptr(CB_MOD));
        }
        if (me.hub()) {
            cb_wait_front(CB_OUT16, 4);
            mcast_from(me.ox0, me.oy0, me.ox1, me.oy1, DT,
                       get_read_ptr(CB_OUT16), cb_base(CB_QL), T16, W_A, SRC_A, step + 1);
            cb_pop_front(CB_OUT16, 4);
        }
        if (me.own()) {
            noc_async_read_barrier();
            cb_push_back(CB_MOD, 2);
            wait_ge(W_A, step + 1);
            land(CB_QL, 10);
        }

        ++r_od;
        ++r_o;
        if (me.own()) {
            cb_wait_front(CB_FO8, 4);
            unicast_flag(me.hubx, me.huby, get_read_ptr(CB_FO8), cb_base(CB_O) + me.idx * T8, T8,
                         W_OD + me.idx, r_od);
            cb_pop_front(CB_FO8, 4);
        }
        if (me.hub()) {
            wait_all(W_OD, DT, r_od);
            relay_rect(me.ox0, me.oy0, me.ox1, me.oy1, DT, cb_base(CB_O), DT * T8, W_O, SRC_O, r_o);
        }
        if (me.own()) {
            wait_ge(W_O, r_o);
            land(CB_O, RT * DT);
            issue_step_mod(step, 0);
        }
        ln_stats_owners();

        // 2) 16 DiT-B blocks
        for (uint32_t l = 0; l < NBLK; ++l) {
            if (me.own()) {
                finish_step_mod();
            }
            const bool cross = (l & 1u) == 0u;
            xhat_exchange(cross ? 0u : 1u);

            ++r_ql;
            if (cross) {
                if (me.own()) {
                    const uint32_t d = me.idx & 1u;
                    cb_wait_front(CB_OUT16, 4);
                    const uint32_t s = get_read_ptr(CB_OUT16);
                    const uint32_t dst = cb_base(CB_QL) + d * T16;
                    const uint32_t srcw = sync_addr(W_SRC + SRC_U0);
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = r_ql;
                    noc_async_write(s, get_noc_addr(me.att0x, me.att0y, dst), T16);
                    noc_async_write(srcw, get_noc_addr(me.att0x, me.att0y, sync_addr(W_QL + d)), 4);
                    noc_async_write(s + T16, get_noc_addr(me.att1x, me.att1y, dst), T16);
                    noc_async_write(srcw, get_noc_addr(me.att1x, me.att1y, sync_addr(W_QL + d)), 4);
                    noc_async_writes_flushed();
                    cb_pop_front(CB_OUT16, 4);
                }
                if (me.att()) {
                    wait_all(W_QL, 2, r_ql);
                    land(CB_QL, 10);
                }
            } else {
                const uint32_t d = me.idx & 1u;
                const uint32_t ql_base = cb_base(CB_QL);
                if (me.own()) {
                    cb_wait_front(CB_OUT16, 4);
                    const uint32_t s = get_read_ptr(CB_OUT16);
                    const uint32_t srcw = sync_addr(W_SRC + SRC_U0);
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = r_ql;
                    noc_async_write(s, get_noc_addr(me.att0x, me.att0y, ql_base + d * T16), T16);
                    noc_async_write(s + T16, get_noc_addr(me.att0x, me.att0y, ql_base + (QL_K0 + d) * T16), T16);
                    noc_async_write(s + 3 * T16, get_noc_addr(me.att0x, me.att0y, ql_base + (QL_K0 + HD_T + d) * T16), T16);
                    noc_async_write(srcw, get_noc_addr(me.att0x, me.att0y, sync_addr(W_QL + d)), 4);
                    noc_async_write(s + 2 * T16, get_noc_addr(me.att1x, me.att1y, ql_base + d * T16), T16);
                    noc_async_write(s + T16, get_noc_addr(me.att1x, me.att1y, ql_base + (QL_K0 + d) * T16), T16);
                    noc_async_write(s + 3 * T16, get_noc_addr(me.att1x, me.att1y, ql_base + (QL_K0 + HD_T + d) * T16), T16);
                    noc_async_write(srcw, get_noc_addr(me.att1x, me.att1y, sync_addr(W_QL + d)), 4);
                    noc_async_writes_flushed();
                    cb_pop_front(CB_OUT16, 4);
                } else {
                    cb_wait_front(CB_OUT16, 4);
                    const uint32_t s = get_read_ptr(CB_OUT16);
                    const uint32_t srcw = sync_addr(W_SRC + SRC_U0);
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = r_ql;
                    noc_async_write(s, get_noc_addr(me.att0x, me.att0y, ql_base + (QL_V0 + d) * T16), T16);
                    noc_async_write(s + T16, get_noc_addr(me.att0x, me.att0y, ql_base + (QL_V0 + HD_T + d) * T16), T16);
                    noc_async_write(srcw, get_noc_addr(me.att0x, me.att0y, sync_addr(W_QL + 2 + d)), 4);
                    noc_async_write(s, get_noc_addr(me.att1x, me.att1y, ql_base + (QL_V0 + d) * T16), T16);
                    noc_async_write(s + T16, get_noc_addr(me.att1x, me.att1y, ql_base + (QL_V0 + HD_T + d) * T16), T16);
                    noc_async_write(srcw, get_noc_addr(me.att1x, me.att1y, sync_addr(W_QL + 2 + d)), 4);
                    noc_async_writes_flushed();
                    cb_pop_front(CB_OUT16, 4);
                }
                if (me.att()) {
                    wait_all(W_QL, 4, r_ql);
                    land(CB_QL, 10);
                }
            }

            // Attention out -> Hub -> 24 owners
            ++r_od;
            ++r_o;
            if (me.att()) {
                const uint32_t r = me.idx / NH;
                const uint32_t h = me.idx % NH;
                cb_wait_front(CB_FO8, 4);
                unicast_flag(me.hubx, me.huby, get_read_ptr(CB_FO8),
                             cb_base(CB_O) + (r * DT + HD_T * h) * T8, HD_T * T8, W_OD + me.idx, r_od);
                cb_pop_front(CB_FO8, 4);
            }
            if (me.hub()) {
                wait_all(W_OD, DT, r_od);
                relay_rect(me.ox0, me.oy0, me.ox1, me.oy1, DT, cb_base(CB_O), RT * DT * T8, W_O, SRC_O, r_o);
            }
            if (me.own()) {
                wait_ge(W_O, r_o);
                land(CB_O, RT * DT);
            }

            // FOLDED LN2 + FF0: x & stats ship simultaneously! FF0 matmuls overlap Hub stats!
            ln2_ff0_exchange();
            if (me.own()) {
                issue_step_mod(step, l + 1);
            }

            // FF0 -> 2 disjoint 104 KB K-group relays
            ++r_f;
            const bool g0 = me.own();
            const uint32_t local_j = g0 ? me.idx : (me.idx - DT);
            cb_wait_front(CB_FO8, 4);
            {
                const uint32_t s = get_read_ptr(CB_FO8);
                const uint32_t d = cb_base(CB_FL);
                unicast2_flag(g0 ? me.hubx : me.hxx, g0 ? me.huby : me.hxy,
                              s, d + (2 * local_j) * T8,
                              s + 2 * T8, d + (KG_T + 2 * local_j) * T8,
                              2 * T8, W_FD + local_j, r_f);
            }
            cb_pop_front(CB_FO8, 4);
            if (me.hub()) {
                wait_all(W_FD, DT, r_f);
                relay_rect(me.ox0, me.oy0, me.ox1, me.oy1, DT, cb_base(CB_FL), RT * KG_T * T8, W_F, SRC_F, r_f);
            } else if (me.hx()) {
                wait_all(W_FD, DT, r_f);
                relay_rect(me.g1x0, me.g1y0, me.g1x1, me.g1y1, DT, cb_base(CB_FL), RT * KG_T * T8, W_F, SRC_F, r_f);
            }
            wait_ge(W_F, r_f);
            land(CB_FL, FL_CAP);

            // FF2 Group 1 partial -> paired owner
            ++r_pt;
            if (!g0) {
                cb_wait_front(CB_OUT32, 4);
                unicast_flag(me.ownx, me.owny, get_read_ptr(CB_OUT32), cb_base(CB_PT), RT * T32, W_PT, r_pt);
                cb_pop_front(CB_OUT32, 4);
            } else {
                wait_ge(W_PT, r_pt);
                land(CB_PT, RT);
            }
            ln_stats_owners();
        }

        // 3) Output head
        if (me.own()) {
            finish_step_mod();
        }
        xhat_exchange(2u);

        ++r_od;
        if (me.d1()) {
            cb_wait_front(CB_FO8, 4);
            unicast_flag(me.hubx, me.huby, get_read_ptr(CB_FO8), cb_base(CB_O) + me.idx * T8, T8,
                         W_OD + me.idx, r_od);
            cb_pop_front(CB_FO8, 4);
        }
        if (me.hub()) {
            wait_all(W_OD, HID_T, r_od);
            land(CB_O, RT * DT);
            if (step + 1 == me.nsteps) {
                cb_wait_front(CB_OUT32, 4);
                noc_async_write_page(0, dram(ca(C_OUT), T32), get_read_ptr(CB_OUT32));
                noc_async_write_barrier();
                cb_pop_front(CB_OUT32, 4);
            }
        }
    }
    noc_async_full_barrier();
}
