// SPDX-License-Identifier: Apache-2.0
//
// LaWAM DIT_LOOP megakernel, BRISC (NoC 1): L1-resident cross K/V preload + 16L AlternateVLDiT x N Euler steps.
#include "loop_dm.hpp"

using namespace dlx;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC0>();
#define DL_NOINL __attribute__((noinline))

struct Me {
    uint32_t idx, role, attx, atty, ownx, owny, att1x, att1y, phubx, phuby;
    uint32_t ax0, ay0, ax1, ay1;
    uint32_t ox0, oy0, ox1, oy1;
    uint32_t g1x0, g1y0, g1x1, g1y1;
    uint32_t hubx, huby, hxx, hxy;
    uint32_t nsteps, vlm_m;
    bool own() const { return role & R_OWN; }
    bool att() const { return role & R_ATT; }
    bool att1() const { return role & R_ATT1; }
    bool hub() const { return role & R_HUB; }
    bool hx() const { return role & R_HX; }
    bool phub() const { return role & R_PHUB; }
};
Me me;

FORCE_INLINE auto dram(uint32_t addr, uint32_t page_bytes) { return TensorAccessor(acc_dram, addr, page_bytes); }
DL_NOINL void rd16(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T16), l1); }
DL_NOINL void rd32(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T32), l1); }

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

FORCE_INLINE void zero_l1(uint32_t addr, uint32_t bytes) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    const uint32_t n = bytes >> 2;
    for (uint32_t i = 0; i < n; ++i) {
        p[i] = 0;
    }
}

// Ordered unicast write + 4-byte flag write on same NoC VC: zero write barrier, zero atomic barrier!
DL_NOINL void unicast_flag(uint32_t dx, uint32_t dy, uint32_t src, uint32_t dst, uint32_t bytes,
                           uint32_t flag_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRC + SRC_U0);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write(src, get_noc_addr(dx, dy, dst), bytes);
    noc_async_write(srcw, get_noc_addr(dx, dy, sync_addr(flag_word)), 4);
    noc_async_writes_flushed();
}

DL_NOINL void unicast2_flag(uint32_t dx, uint32_t dy, uint32_t src0, uint32_t dst0, uint32_t src1, uint32_t dst1,
                            uint32_t bytes, uint32_t flag_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRC + SRC_U0);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write(src0, get_noc_addr(dx, dy, dst0), bytes);
    noc_async_write(src1, get_noc_addr(dx, dy, dst1), bytes);
    noc_async_write(srcw, get_noc_addr(dx, dy, sync_addr(flag_word)), 4);
    noc_async_writes_flushed();
}

DL_NOINL void unicast4_flag(uint32_t dx, uint32_t dy, uint32_t src, uint32_t dst,
                            uint32_t flag_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRC + SRC_U0);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    for (uint32_t t = 0; t < 4; ++t) {
        noc_async_write(src + t * T32, get_noc_addr(dx, dy, dst + t * T32), 2048);
    }
    noc_async_write(srcw, get_noc_addr(dx, dy, sync_addr(flag_word)), 4);
    noc_async_writes_flushed();
}

DL_NOINL void relay_rect(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t ncores,
                         uint32_t addr, uint32_t bytes, uint32_t flag_word, uint32_t src_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRC + src_word);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write_multicast(addr, mcast_addr(x0, y0, x1, y1, addr), bytes, ncores - 1, true);
    noc_semaphore_set_multicast(srcw, mcast_addr(x0, y0, x1, y1, sync_addr(flag_word)), ncores - 1);
    noc_async_writes_flushed();
    *sync_ptr(flag_word) = v;
}

DL_NOINL void mcast_from(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t ncores,
                         uint32_t src, uint32_t dst, uint32_t bytes, uint32_t flag_word, uint32_t src_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRC + src_word);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write_multicast_loopback_src(src, mcast_addr(x0, y0, x1, y1, dst), bytes, ncores, true);
    noc_semaphore_set_multicast_loopback_src(srcw, mcast_addr(x0, y0, x1, y1, sync_addr(flag_word)), ncores);
    noc_async_writes_flushed();
}

void boot_barrier() {
    const uint32_t sem_boot = get_semaphore(0);
    const uint32_t sem_go = get_semaphore(1);
    noc_semaphore_inc(get_noc_addr(me.hubx, me.huby, sem_boot), 1);
    noc_async_atomic_barrier();
    if (me.hub()) {
        volatile tt_l1_ptr uint32_t* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_boot);
        while (true) {
            invalidate_l1_cache();
            if (*b >= NCORES) break;
        }
        volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go);
        *go = 1;
        noc_semaphore_set_multicast_loopback_src(sem_go, mcast_addr(me.ax0, me.ay0, me.ax1, me.ay1, sem_go), NCORES);
        noc_async_writes_flushed();
    }
    wait_go(sem_go);
}

// Running cumulative round counters
uint32_t r_xn = 0, r_o = 0, r_mr = 0, r_f = 0, r_pt = 0, r_ql = 0, r_od = 0, r_am = 0;

// 4-way parallel tree LN stats + 1-section fused hub (11 tiles, zero CB_TOT!):
void ln_stats_exchange() {
    ++r_mr;
    if (me.own()) {
        cb_wait_front(CB_STO, 1);
        const uint32_t slot = me.idx & 7u;
        unicast_flag(me.phubx, me.phuby, get_read_ptr(CB_STO), cb_base(CB_ST) + slot * T32, 1024, W_STD + slot, r_mr);
        cb_pop_front(CB_STO, 1);
    }
    if (me.phub()) {
        wait_all(W_STD, 8, r_mr);
        land(CB_ST, ST_CAP);
        cb_wait_front(CB_OUT32, 4);
        const uint32_t pslot = 8u + (me.idx - 28u);
        unicast_flag(me.hubx, me.huby, get_read_ptr(CB_OUT32), cb_base(CB_ST) + pslot * T32, 1024, W_STD + pslot, r_mr);
        cb_pop_front(CB_OUT32, 4);
    }
    if (me.hub()) {
        wait_all(W_STD, 11, r_mr);
        land(CB_ST, ST_CAP);
        cb_wait_front(CB_OUT32, 4);
        mcast_from(me.ox0, me.oy0, me.ox1, me.oy1, DT,
                   get_read_ptr(CB_OUT32), cb_base(CB_MR), 2 * T32, W_MR, SRC_MR, r_mr);
        cb_pop_front(CB_OUT32, 4);
    }
    if (me.own()) {
        wait_ge(W_MR, r_mr);
        land(CB_MR, 2);
    }
}

// Gather 32 owners' bfp8 x_hat (1088 B) -> hub (owners_only) or H_X (all 64) -> 1 contention-free 34.8 KB mcast!
void xhat_exchange(bool owners_only) {
    ++r_xn;
    if (me.own()) {
        cb_wait_front(CB_FO8, 2);
        const uint32_t dx = owners_only ? me.hubx : me.hxx;
        const uint32_t dy = owners_only ? me.huby : me.hxy;
        unicast_flag(dx, dy, get_read_ptr(CB_FO8), cb_base(CB_XN) + me.idx * T8, T8, W_XND + me.idx, r_xn);
        cb_pop_front(CB_FO8, 2);
    }
    if (owners_only) {
        if (me.hub()) {
            wait_all(W_XND, DT, r_xn);
            relay_rect(me.ox0, me.oy0, me.ox1, me.oy1, DT,
                       cb_base(CB_XN), DT * T8, W_XN, SRC_XN, r_xn);
        }
        if (me.own()) {
            wait_ge(W_XN, r_xn);
            land(CB_XN, DT);
        }
    } else {
        if (me.hx()) {
            wait_all(W_XND, DT, r_xn);
            relay_rect(me.ax0, me.ay0, me.ax1, me.ay1, NCORES,
                       cb_base(CB_XN), DT * T8, W_XN, SRC_XN, r_xn);
        }
        wait_ge(W_XN, r_xn);
        land(CB_XN, DT);
    }
}

// Gather 32 owners' 1-tile bfp8 outputs (1088 B) -> H_O (c=31) [optionally 1 contention-free 34.8 KB mcast to owners]
void gather_o32(bool bcast_owners) {
    ++r_od;
    if (bcast_owners) {
        ++r_o;
    }
    if (me.own()) {
        cb_wait_front(CB_FO8, 2);
        unicast_flag(me.hubx, me.huby, get_read_ptr(CB_FO8), cb_base(CB_O) + me.idx * T8, T8, W_OD + me.idx, r_od);
        cb_pop_front(CB_FO8, 2);
    }
    if (me.hub()) {
        wait_all(W_OD, DT, r_od);
        if (bcast_owners) {
            relay_rect(me.ox0, me.oy0, me.ox1, me.oy1, DT,
                       cb_base(CB_O), DT * T8, W_O, SRC_O, r_o);
        } else {
            land(CB_O, DT);
        }
    }
    if (bcast_owners && me.own()) {
        wait_ge(W_O, r_o);
        land(CB_O, DT);
    }
}

void issue_step_mod(uint32_t step, uint32_t blk_idx) {
    // blk_idx in 0..16 (16 = output head); layout in C_STEPMOD: ((step * 17 + blk_idx) * 2 + p) * DT + n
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
    r_xn = r_o = r_mr = r_f = r_pt = r_ql = r_od = r_am = 0;
    me.idx = rt(A_IDX);
    me.role = rt(A_ROLE);
    me.attx = rt(A_ATT_X);
    me.atty = rt(A_ATT_Y);
    me.ownx = rt(A_OWN_X);
    me.owny = rt(A_OWN_Y);
    me.att1x = rt(A_ATT1_X);
    me.att1y = rt(A_ATT1_Y);
    me.phubx = rt(A_PHUB_X);
    me.phuby = rt(A_PHUB_Y);
    me.ax0 = ca(C_ALL_X0); me.ay0 = ca(C_ALL_Y0); me.ax1 = ca(C_ALL_X1); me.ay1 = ca(C_ALL_Y1);
    me.ox0 = ca(C_OWN_X0); me.oy0 = ca(C_OWN_Y0); me.ox1 = ca(C_OWN_X1); me.oy1 = ca(C_OWN_Y1);
    me.g1x0 = ca(C_G1_X0); me.g1y0 = ca(C_G1_Y0); me.g1x1 = ca(C_G1_X1); me.g1y1 = ca(C_G1_Y1);
    me.hubx = ca(C_HUB_X); me.huby = ca(C_HUB_Y);
    me.hxx = ca(C_HX_X); me.hxy = ca(C_HX_Y);
    me.nsteps = ca(C_NSTEPS);
    me.vlm_m = ca(C_VLM_M);

    for (uint32_t w = 0; w < N_SYNC; ++w) {
        *sync_ptr(w) = 0;
    }
    // Zero landing CBs once at boot so unused padding rows 16..31 (and faces 1..3 of CB_ST) stay 0.0 forever!
    if (me.att() || me.att1()) zero_l1(cb_base(CB_QL), 6 * T16);
    if (me.att()) zero_l1(cb_base(CB_AM), 4 * T32);
    if (me.own()) zero_l1(cb_base(CB_PT), T32);
    if (me.phub()) zero_l1(cb_base(CB_ST), 8 * T32);
    if (me.hub()) {
        zero_l1(cb_base(CB_ST), 11 * T32);
    }
    boot_barrier();

    // Preload constants (all 64 cores)
    cb_reserve_back(CB_CONST, N_CONST);
    for (uint32_t i = 0; i < N_CONST; ++i) {
        rd16(ca(C_CONST), i, get_write_ptr(CB_CONST) + i * T16);
    }
    // Preload action_time_emb slice (32 owners)
    if (me.own()) {
        cb_reserve_back(CB_POS, 1);
        rd32(ca(C_POS), me.idx, get_write_ptr(CB_POS));
    }
    // Preload initial noise (hub) via CB_MR (sole producer BRISC; TRISC copies to CB_A so PACK is sole producer of CB_A)
    if (me.hub()) {
        cb_reserve_back(CB_MR, 2);
        rd32(ca(C_NOISE), 0, get_write_ptr(CB_MR));
    }
    // Preload 2-way split cross-attention K/V + vlm_key_mask across R_ATT (0..15, half 0) & R_ATT1 (32..47, half 1)!
    if (me.att() || me.att1()) {
        const bool is1 = me.att1();
        const uint32_t h = is1 ? (me.idx - 32u) : me.idx;
        const uint32_t vhalf0 = (me.vlm_m + 1u) >> 1;
        const uint32_t vj0 = is1 ? vhalf0 : 0u;
        const uint32_t vn = is1 ? (me.vlm_m - vhalf0) : vhalf0;
        cb_reserve_back(CB_VMASK, VLM_HALF_MAX);
        {
            const uint32_t a = get_write_ptr(CB_VMASK);
            for (uint32_t j = 0; j < vn; ++j) {
                rd16(ca(C_VMASK), vj0 + j, a + j * T16);
            }
        }
        cb_reserve_back(CB_KV_VLM, KV_VLM_CAP);
        {
            const uint32_t a = get_write_ptr(CB_KV_VLM);
            const uint32_t per_blk = 2 * me.vlm_m * HD_T;
            const uint32_t base_pg = h * N_VLM_BLK * per_blk;
            for (uint32_t bi = 0; bi < N_VLM_BLK; ++bi) {
                const uint32_t dst_blk = bi * 2 * VLM_HALF_MAX * HD_T;
                const uint32_t src_blk = base_pg + bi * per_blk;
                for (uint32_t j = 0; j < vn; ++j) {
                    for (uint32_t d = 0; d < HD_T; ++d) {
                        rd16(ca(C_KVVLM), src_blk + (vj0 + j) * HD_T + d, a + (dst_blk + j * HD_T + d) * T16);
                        rd16(ca(C_KVVLM), src_blk + (me.vlm_m + vj0 + j) * HD_T + d,
                             a + (dst_blk + (vn + j) * HD_T + d) * T16);
                    }
                }
            }
        }
        cb_reserve_back(CB_KV_IMG, KV_IMG_CAP);
        {
            const uint32_t a = get_write_ptr(CB_KV_IMG);
            const uint32_t ij0 = is1 ? IMG_HALF : 0u;
            const uint32_t per_blk = 2 * IMG_M * HD_T;
            const uint32_t base_pg = h * N_IMG_BLK * per_blk;
            for (uint32_t bi = 0; bi < N_IMG_BLK; ++bi) {
                const uint32_t dst_blk = bi * 2 * IMG_HALF * HD_T;
                const uint32_t src_blk = base_pg + bi * per_blk;
                for (uint32_t j = 0; j < IMG_HALF; ++j) {
                    for (uint32_t d = 0; d < HD_T; ++d) {
                        rd16(ca(C_KVIMG), src_blk + (ij0 + j) * HD_T + d, a + (dst_blk + j * HD_T + d) * T16);
                        rd16(ca(C_KVIMG), src_blk + (IMG_M + ij0 + j) * HD_T + d,
                             a + (dst_blk + (IMG_HALF + j) * HD_T + d) * T16);
                    }
                }
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, N_CONST);
    if (me.own()) cb_push_back(CB_POS, 1);
    if (me.hub()) cb_push_back(CB_MR, 2);
    if (me.att() || me.att1()) {
        cb_push_back(CB_VMASK, VLM_HALF_MAX);
        cb_push_back(CB_KV_VLM, KV_VLM_CAP);
        cb_push_back(CB_KV_IMG, KV_IMG_CAP);
    }

    // ---------------------------------------------------------------- N Euler steps
    for (uint32_t step = 0; step < me.nsteps; ++step) {
        // 1) Hub broadcasts bf16(x_t) -> owners' CB_QL[0] (bf16, disjoint from CB_O & CB_XN!)
        if (me.hub()) {
            cb_wait_front(CB_OUT16, 4);
            mcast_from(me.ox0, me.oy0, me.ox1, me.oy1, DT,
                       get_read_ptr(CB_OUT16), cb_base(CB_QL), T16, W_A, SRC_A, step + 1);
            cb_pop_front(CB_OUT16, 4);
        }
        if (me.own()) {
            wait_ge(W_A, step + 1);
            land(CB_QL, 6);
        }
        // Prefetch step_mod(step, 0) asynchronously while action encoder runs!
        if (me.own()) {
            issue_step_mod(step, 0);
        }
        // Action encoder layer 1 (h1) -> gather_o32 -> owners compute layer 2 -> LN1 stats
        gather_o32(true);
        ln_stats_exchange();

        // 2) 16 AlternateVLDiT blocks
        for (uint32_t l = 0; l < NBLK; ++l) {
            if (me.own()) {
                finish_step_mod();
            }
            const bool cross = (l & 1) == 0;
            xhat_exchange(cross);

            ++r_ql;
            if (cross) {
                if (me.own()) {
                    const uint32_t d = me.idx & 1;
                    cb_wait_front(CB_OUT16, 4);
                    const uint32_t src = get_read_ptr(CB_OUT16);
                    const uint32_t dst = cb_base(CB_QL) + d * T16;
                    const uint32_t srcw = sync_addr(W_SRC + SRC_U0);
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = r_ql;
                    noc_async_write(src, get_noc_addr(me.attx, me.atty, dst), 1024);
                    noc_async_write(srcw, get_noc_addr(me.attx, me.atty, sync_addr(W_QL + d)), 4);
                    noc_async_write(src, get_noc_addr(me.att1x, me.att1y, dst), 1024);
                    noc_async_write(srcw, get_noc_addr(me.att1x, me.att1y, sync_addr(W_QL + d)), 4);
                    noc_async_writes_flushed();
                    cb_pop_front(CB_OUT16, 4);
                }
                if (me.att() || me.att1()) {
                    wait_all(W_QL, 2, r_ql);
                    land(CB_QL, 6);
                }
                ++r_am;
                if (me.att1()) {
                    cb_wait_front(CB_OUT32, 4);
                    unicast4_flag(me.att1x, me.att1y, get_read_ptr(CB_OUT32), cb_base(CB_AM), W_AM, r_am);
                    cb_pop_front(CB_OUT32, 4);
                }
                if (me.att()) {
                    wait_ge(W_AM, r_am);
                    land(CB_AM, 4);
                }
            } else {
                const uint32_t d = me.idx & 1;
                if (me.own()) {
                    cb_wait_front(CB_OUT16, 4);
                    const uint32_t s = get_read_ptr(CB_OUT16);
                    unicast2_flag(me.attx, me.atty, s, cb_base(CB_QL) + d * T16,
                                  s + T16, cb_base(CB_QL) + (2 + d) * T16, 1024, W_QL + d, r_ql);
                    cb_pop_front(CB_OUT16, 4);
                } else {
                    cb_wait_front(CB_OUT16, 4);
                    unicast_flag(me.attx, me.atty, get_read_ptr(CB_OUT16), cb_base(CB_QL) + (4 + d) * T16, 1024,
                                 W_QL + 2 + d, r_ql);
                    cb_pop_front(CB_OUT16, 4);
                }
                if (me.att()) {
                    wait_all(W_QL, 4, r_ql);
                    land(CB_QL, 6);
                }
            }

            // Attention output: 16 att cores -> H_O (2 bfp8 tiles = 2176 B contiguous!) -> 1 contention-free 34.8 KB mcast!
            ++r_od;
            ++r_o;
            if (me.att()) {
                cb_wait_front(CB_FO8, 2);
                unicast_flag(me.hubx, me.huby, get_read_ptr(CB_FO8), cb_base(CB_O) + (2 * me.idx) * T8,
                             2 * T8, W_OD + me.idx, r_od);
                cb_pop_front(CB_FO8, 2);
            }
            if (me.hub()) {
                wait_all(W_OD, NH, r_od);
                relay_rect(me.ox0, me.oy0, me.ox1, me.oy1, DT,
                           cb_base(CB_O), DT * T8, W_O, SRC_O, r_o);
            }
            if (me.own()) {
                wait_ge(W_O, r_o);
                land(CB_O, DT);
            }

            // O-proj residual -> LN3 stats -> xhat_exchange (all 64 cores for FF0)
            ln_stats_exchange();
            xhat_exchange(false);
            // Prefetch next layer's (or output head's) step_mod asynchronously while FF0 + FF2 run!
            if (me.own()) {
                issue_step_mod(step, l + 1);
            }

            // FF0: 64 cores send 2 bfp8 tiles (2176 B) -> K-group hubs (31, 63) -> 2 disjoint 69.6 KB mcasts!
            ++r_f;
            const bool g0 = me.own();
            const uint32_t local_j = me.idx & 31;
            cb_wait_front(CB_FO8, 2);
            unicast_flag(g0 ? me.hubx : me.hxx, g0 ? me.huby : me.hxy,
                         get_read_ptr(CB_FO8), cb_base(CB_FL) + (2 * local_j) * T8, 2 * T8, W_FD + local_j, r_f);
            cb_pop_front(CB_FO8, 2);
            if (me.hub()) {
                wait_all(W_FD, DT, r_f);
                relay_rect(me.ox0, me.oy0, me.ox1, me.oy1, DT,
                           cb_base(CB_FL), KG_T * T8, W_F, SRC_F, r_f);
            } else if (me.hx()) {
                wait_all(W_FD, DT, r_f);
                relay_rect(me.g1x0, me.g1y0, me.g1x1, me.g1y1, DT,
                           cb_base(CB_FL), KG_T * T8, W_F, SRC_F, r_f);
            }
            wait_ge(W_F, r_f);
            land(CB_FL, FL_CAP);

            // FF2: group 1 sends 1 fp32 partial (2048 B = Face 0+1, rows 0..15) to owner n
            ++r_pt;
            if (!g0) {
                cb_wait_front(CB_OUT32, 4);
                unicast_flag(me.ownx, me.owny, get_read_ptr(CB_OUT32), cb_base(CB_PT), 2048, W_PT, r_pt);
                cb_pop_front(CB_OUT32, 4);
            } else {
                wait_ge(W_PT, r_pt);
                land(CB_PT, 1);
            }
            ln_stats_exchange();
        }

        // 3) Output head: finish prefetched output step_mod (blk_idx = 16), xhat_exchange (owners only!), owners compute d1 -> hub
        if (me.own()) {
            finish_step_mod();
        }
        xhat_exchange(true);
        gather_o32(false);

        // If last step, hub writes final Euler state fp32 tile -> C_OUT!
        if (step + 1 == me.nsteps && me.hub()) {
            cb_wait_front(CB_OUT32, 4);
            noc_async_write_page(0, dram(ca(C_OUT), T32), get_read_ptr(CB_OUT32));
            noc_async_write_barrier();
            cb_pop_front(CB_OUT32, 4);
        }
    }
    noc_async_full_barrier();
}
