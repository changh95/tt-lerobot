// SPDX-License-Identifier: Apache-2.0
//
// LaWAM DIT_LOOP megakernel, BRISC (NoC 1): L1-resident cross K/V preload + 16L AlternateVLDiT x N Euler steps.
#include "loop_dm.hpp"

using namespace dlx;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC0>();
#define DL_NOINL __attribute__((noinline))

struct Me {
    uint32_t idx, role, attx, atty, ownx, owny;
    uint32_t ax0, ay0, ax1, ay1;
    uint32_t ox0, oy0, ox1, oy1;
    uint32_t g1x0, g1y0, g1x1, g1y1;
    uint32_t hubx, huby, hxx, hxy;
    uint32_t nsteps, vlm_m;
    bool own() const { return role & R_OWN; }
    bool att() const { return role & R_ATT; }
    bool hub() const { return role & R_HUB; }
    bool hx() const { return role & R_HX; }
};
Me me;

FORCE_INLINE auto dram(uint32_t addr, uint32_t page_bytes) { return TensorAccessor(acc_dram, addr, page_bytes); }
DL_NOINL void rd16(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T16), l1); }
DL_NOINL void rd32(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T32), l1); }

FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    while (sync_read(w) < v) {
    }
}
FORCE_INLINE void land(uint32_t cb, uint32_t cap) {
    cb_reserve_back(cb, cap);
    cb_push_back(cb, cap);
}

DL_NOINL void unicast_inc(uint32_t dx, uint32_t dy, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t flag_word) {
    noc_async_write(src, get_noc_addr(dx, dy, dst), bytes);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(dx, dy, sync_addr(flag_word)), 1);
    noc_async_atomic_barrier();
}

DL_NOINL void relay_rect(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t ncores,
                         uint32_t addr, uint32_t bytes, uint32_t flag_word, uint32_t src_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRC + src_word);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write_multicast(addr, mcast_addr(x0, y0, x1, y1, addr), bytes, ncores - 1, true);
    noc_semaphore_set_multicast(srcw, mcast_addr(x0, y0, x1, y1, sync_addr(flag_word)), ncores - 1);
    noc_async_write_barrier();
    *sync_ptr(flag_word) = v;
}

DL_NOINL void mcast_from(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t ncores,
                         uint32_t src, uint32_t dst, uint32_t bytes, uint32_t flag_word, uint32_t src_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRC + src_word);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write_multicast_loopback_src(src, mcast_addr(x0, y0, x1, y1, dst), bytes, ncores, true);
    noc_semaphore_set_multicast_loopback_src(srcw, mcast_addr(x0, y0, x1, y1, sync_addr(flag_word)), ncores);
    noc_async_write_barrier();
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
uint32_t r_xn = 0, r_o = 0, r_mr = 0, r_f = 0, r_pt = 0, r_ql = 0, r_od = 0;

// Gather 32 owners' CB_STO -> H_S (c=31), H_S computes [mu, rstd] -> multicast CB_MR to 32 owners!
void ln_stats_exchange() {
    ++r_mr;
    if (me.own()) {
        cb_wait_front(CB_STO, 1);
        unicast_inc(me.hubx, me.huby, get_read_ptr(CB_STO), cb_base(CB_ST) + me.idx * T32, T32, W_STD);
        cb_pop_front(CB_STO, 1);
    }
    if (me.hub()) {
        wait_ge(W_STD, r_mr * DT);
        land(CB_ST, ST_CAP);
        cb_wait_front(CB_OUT32, 2);
        mcast_from(me.ox0, me.oy0, me.ox1, me.oy1, DT,
                   get_read_ptr(CB_OUT32), cb_base(CB_MR), 2 * T32, W_MR, SRC_MR, r_mr);
        cb_pop_front(CB_OUT32, 2);
    }
    if (me.own()) {
        wait_ge(W_MR, r_mr);
        land(CB_MR, 2);
    }
}

// Gather 32 owners' x_hat (CB_OUT16[0]) -> H_X (c=63) -> multicast CB_XN (32 tiles) to all 64 cores!
void xhat_exchange() {
    ++r_xn;
    if (me.own()) {
        cb_wait_front(CB_OUT16, 4);
        unicast_inc(me.hxx, me.hxy, get_read_ptr(CB_OUT16), cb_base(CB_XN) + me.idx * T16, T16, W_XND);
        cb_pop_front(CB_OUT16, 4);
    }
    if (me.hx()) {
        wait_ge(W_XND, r_xn * DT);
        relay_rect(me.ax0, me.ay0, me.ax1, me.ay1, NCORES,
                   cb_base(CB_XN), DT * T16, W_XN, SRC_XN, r_xn);
    }
    wait_ge(W_XN, r_xn);
    land(CB_XN, DT);
}

// Gather 32 owners' 1-tile outputs (h1 or d1) -> H_O (c=31) [optionally multicast back to 32 owners]
void gather_o32(bool bcast_owners) {
    r_od += DT;
    if (bcast_owners) {
        ++r_o;
    }
    if (me.own()) {
        cb_wait_front(CB_OUT16, 4);
        unicast_inc(me.hubx, me.huby, get_read_ptr(CB_OUT16), cb_base(CB_O) + me.idx * T16, T16, W_OD);
        cb_pop_front(CB_OUT16, 4);
    }
    if (me.hub()) {
        wait_ge(W_OD, r_od);
        if (bcast_owners) {
            relay_rect(me.ox0, me.oy0, me.ox1, me.oy1, DT,
                       cb_base(CB_O), DT * T16, W_O, SRC_O, r_o);
        } else {
            land(CB_O, DT);
        }
    }
    if (bcast_owners && me.own()) {
        wait_ge(W_O, r_o);
        land(CB_O, DT);
    }
}

void read_step_mod(uint32_t step, uint32_t blk_idx) {
    // blk_idx in 0..16 (16 = output head); layout in C_STEPMOD: ((step * 17 + blk_idx) * 2 + p) * DT + n
    cb_reserve_back(CB_MOD, 2);
    const uint32_t a = get_write_ptr(CB_MOD);
    const uint32_t row0 = (step * (NBLK + 1) + blk_idx) * 2;
    rd32(ca(C_STEPMOD), row0 * DT + me.idx, a);
    rd32(ca(C_STEPMOD), (row0 + 1) * DT + me.idx, a + T32);
    noc_async_read_barrier();
    cb_push_back(CB_MOD, 2);
}

}  // namespace

void kernel_main() {
    r_xn = r_o = r_mr = r_f = r_pt = r_ql = r_od = 0;
    me.idx = rt(A_IDX);
    me.role = rt(A_ROLE);
    me.attx = rt(A_ATT_X);
    me.atty = rt(A_ATT_Y);
    me.ownx = rt(A_OWN_X);
    me.owny = rt(A_OWN_Y);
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
    // Preload ALL 8 cross-attention layers' K/V + vlm_key_mask into L1 of attention cores 0..15!
    if (me.att()) {
        const uint32_t h = me.idx;
        cb_reserve_back(CB_VMASK, VLM_M_MAX);
        {
            const uint32_t a = get_write_ptr(CB_VMASK);
            for (uint32_t j = 0; j < me.vlm_m; ++j) {
                rd16(ca(C_VMASK), j, a + j * T16);
            }
        }
        cb_reserve_back(CB_KV_VLM, KV_VLM_CAP);
        {
            const uint32_t a = get_write_ptr(CB_KV_VLM);
            const uint32_t per_blk = 2 * me.vlm_m * HD_T;
            const uint32_t base_pg = h * N_VLM_BLK * per_blk;
            for (uint32_t bi = 0; bi < N_VLM_BLK; ++bi) {
                for (uint32_t t = 0; t < per_blk; ++t) {
                    // Store at fixed stride 2 * VLM_M_MAX * HD_T = 40 per block for uniform indexing
                    rd16(ca(C_KVVLM), base_pg + bi * per_blk + t, a + (bi * 2 * VLM_M_MAX * HD_T + t) * T16);
                }
            }
        }
        cb_reserve_back(CB_KV_IMG, KV_IMG_CAP);
        {
            const uint32_t a = get_write_ptr(CB_KV_IMG);
            const uint32_t base_pg = h * KV_IMG_CAP;
            for (uint32_t t = 0; t < KV_IMG_CAP; ++t) {
                rd16(ca(C_KVIMG), base_pg + t, a + t * T16);
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, N_CONST);
    if (me.own()) cb_push_back(CB_POS, 1);
    if (me.hub()) cb_push_back(CB_MR, 2);
    if (me.att()) {
        cb_push_back(CB_VMASK, VLM_M_MAX);
        cb_push_back(CB_KV_VLM, KV_VLM_CAP);
        cb_push_back(CB_KV_IMG, KV_IMG_CAP);
    }

    // ---------------------------------------------------------------- N Euler steps
    for (uint32_t step = 0; step < me.nsteps; ++step) {
        // 1) Hub broadcasts bf16(x_t) -> owners' CB_XN[0]
        if (me.hub()) {
            cb_wait_front(CB_OUT16, 4);
            mcast_from(me.ox0, me.oy0, me.ox1, me.oy1, DT,
                       get_read_ptr(CB_OUT16), cb_base(CB_XN), T16, W_A, SRC_A, step + 1);
            cb_pop_front(CB_OUT16, 4);
        }
        if (me.own()) {
            wait_ge(W_A, step + 1);
            land(CB_XN, DT);
        }
        // Action encoder layer 1 (h1) -> gather_o32 -> owners compute layer 2 -> LN1 stats
        gather_o32(true);
        ln_stats_exchange();

        // 2) 16 AlternateVLDiT blocks
        for (uint32_t l = 0; l < NBLK; ++l) {
            if (me.own()) {
                read_step_mod(step, l);
            }
            xhat_exchange();

            const bool cross = (l & 1) == 0;
            if (cross) {
                if (me.own()) {
                    const uint32_t d = me.idx & 1;
                    cb_wait_front(CB_OUT16, 4);
                    unicast_inc(me.attx, me.atty, get_read_ptr(CB_OUT16), cb_base(CB_QL) + d * T16, T16, W_QL);
                    cb_pop_front(CB_OUT16, 4);
                }
                if (me.att()) {
                    r_ql += 2;
                    wait_ge(W_QL, r_ql);
                    land(CB_QL, 6);
                }
            } else {
                const uint32_t d = me.idx & 1;
                if (me.own()) {
                    cb_wait_front(CB_OUT16, 4);
                    const uint32_t s = get_read_ptr(CB_OUT16);
                    unicast_inc(me.attx, me.atty, s, cb_base(CB_QL) + d * T16, T16, W_QL);
                    unicast_inc(me.attx, me.atty, s + T16, cb_base(CB_QL) + (2 + d) * T16, T16, W_QL);
                    cb_pop_front(CB_OUT16, 4);
                } else {
                    cb_wait_front(CB_OUT16, 4);
                    unicast_inc(me.attx, me.atty, get_read_ptr(CB_OUT16), cb_base(CB_QL) + (4 + d) * T16, T16, W_QL);
                    cb_pop_front(CB_OUT16, 4);
                }
                if (me.att()) {
                    r_ql += 6;
                    wait_ge(W_QL, r_ql);
                    land(CB_QL, 6);
                }
            }

            // Attention output: 16 att cores -> H_O -> 32 owners
            r_od += NH;
            ++r_o;
            if (me.att()) {
                cb_wait_front(CB_OUT16, 4);
                unicast_inc(me.hubx, me.huby, get_read_ptr(CB_OUT16), cb_base(CB_O) + (2 * me.idx) * T16, 2 * T16, W_OD);
                cb_pop_front(CB_OUT16, 4);
            }
            if (me.hub()) {
                wait_ge(W_OD, r_od);
                relay_rect(me.ox0, me.oy0, me.ox1, me.oy1, DT,
                           cb_base(CB_O), DT * T16, W_O, SRC_O, r_o);
            }
            if (me.own()) {
                wait_ge(W_O, r_o);
                land(CB_O, DT);
            }

            // O-proj residual -> LN3 stats -> xhat_exchange
            ln_stats_exchange();
            xhat_exchange();

            // FF0: 64 cores produce 2 f-tiles each -> K-group relay (c=31 for g=0, c=63 for g=1) -> disjoint mcast!
            ++r_f;
            const bool g0 = me.own();
            const uint32_t local_j = me.idx & 31;
            cb_wait_front(CB_OUT16, 4);
            unicast_inc(g0 ? me.hubx : me.hxx, g0 ? me.huby : me.hxy,
                        get_read_ptr(CB_OUT16), cb_base(CB_FL) + (2 * local_j) * T16, 2 * T16, W_FD);
            cb_pop_front(CB_OUT16, 4);
            if (me.hub()) {
                wait_ge(W_FD, r_f * DT);
                relay_rect(me.ox0, me.oy0, me.ox1, me.oy1, DT,
                           cb_base(CB_FL), KG_T * T16, W_F, SRC_F, r_f);
            } else if (me.hx()) {
                wait_ge(W_FD, r_f * DT);
                relay_rect(me.g1x0, me.g1y0, me.g1x1, me.g1y1, DT,
                           cb_base(CB_FL), KG_T * T16, W_F, SRC_F, r_f);
            }
            wait_ge(W_F, r_f);
            land(CB_FL, KG_T);

            // FF2: group 1 sends 1 fp32 partial to owner n; owners add + compute next LN stats
            if (!g0) {
                cb_wait_front(CB_OUT32, 2);
                unicast_inc(me.ownx, me.owny, get_read_ptr(CB_OUT32), cb_base(CB_PT), T32, W_PT);
                cb_pop_front(CB_OUT32, 2);
            } else {
                ++r_pt;
                wait_ge(W_PT, r_pt);
                land(CB_PT, 1);
            }
            ln_stats_exchange();
        }

        // 3) Output head: read output step_mod (blk_idx = 16), xhat_exchange, owners compute d1 -> hub
        if (me.own()) {
            read_step_mod(step, NBLK);
        }
        xhat_exchange();
        gather_o32(false);

        // If last step, hub writes final Euler state fp32 tile -> C_OUT!
        if (step + 1 == me.nsteps && me.hub()) {
            cb_wait_front(CB_OUT32, 2);
            noc_async_write_page(0, dram(ca(C_OUT), T32), get_read_ptr(CB_OUT32));
            noc_async_write_barrier();
            cb_pop_front(CB_OUT32, 2);
        }
    }
    noc_async_full_barrier();
}
