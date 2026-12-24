// SPDX-License-Identifier: Apache-2.0
//
// LaWAM LAM_DECODER megakernel, NCRISC (NoC 0): dual bfp8 bank-striped weight rings:
//   - CB_W   : proj_in | 12 shared blocks (qkv+proj+fc1+fc2) | proj_out (feeder y=0 multicasts down y=1..7)
//   - CB_WMOD: per-row (y=0..5) dedicated AdaLN modulation p=y direct from DRAM (zero multicast, 6x parallel!)
#include "ld_dm.hpp"

using namespace ldx;

namespace {

constexpr uint32_t DEPTH = 4;

FORCE_INLINE uint32_t freed_pages(uint32_t cb, uint32_t pushed) {
    const uint32_t out = ring_outstanding_tiles(cb);
    return pushed - (out + PAGE_TILES - 1) / PAGE_TILES;
}

struct ModRing {
    uint32_t base = 0, p0 = 0, npm = 0, total = 0;
    uint32_t issued = 0, done = 0, ml = 0, mlp = 0;

    void init(uint32_t nl) {
        npm = rt(A_NPM);
        p0 = rt(A_P0M);
        total = npm * nl;
        base = cb_base(CB_WMOD);
    }
    bool active() const { return done < total; }
    FORCE_INLINE void poll() {
        if (done < issued && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 5 + (done & 3u))) {
            invalidate_l1_cache();
            ++done;
            cb_push_back(CB_WMOD, PAGE_TILES);
        }
        if (issued < total && issued - done < DEPTH && issued < freed_pages(CB_WMOD, done) + MOD_SLOTS) {
            noc_async_read_set_trid(5 + (issued & 3u));
            const uint32_t g = p0 + mlp;
            const uint64_t src = get_noc_addr_from_bank_id<true>(g & 7u, ca(C_MARENA0 + ml) + (g >> 3) * PAGE_BYTES);
            noc_async_read(src, base + (issued % MOD_SLOTS) * PAGE_BYTES, PAGE_BYTES);
            ++issued;
            if (++mlp == npm) {
                mlp = 0;
                ++ml;
            }
        }
    }
};

void receiver(uint32_t total, ModRing& mr) {
    const uint32_t y = rt(A_Y);
    const uint64_t cred = get_noc_addr(rt(A_FX), rt(A_FY), sync_addr(W_CRED + y));
    uint32_t granted = 0, pushed = 0;
    while (pushed < total || mr.active()) {
        WAYPOINT("NRCV");
        mr.poll();
        if (granted < total) {
            uint32_t lim = freed_pages(CB_W, pushed) + SLOTS;
            if (lim > total) {
                lim = total;
            }
            if (lim > granted) {
                noc_semaphore_inc(cred, lim - granted);
                granted = lim;
            }
        }
        const uint32_t v = sync_read(W_WVAL);
        if (v > pushed) {
            cb_push_back(CB_W, (v - pushed) * PAGE_TILES);
            pushed = v;
        }
    }
    noc_async_read_set_trid(0);
    noc_async_atomic_barrier();
}

struct Seg {
    uint32_t addr, p0, np;
};
FORCE_INLINE Seg seg_of(uint32_t s, uint32_t nl) {
    if (s == 0) {
        return {ca(C_IARENA), rt(A_P0I), rt(A_NPI)};
    }
    if (s <= nl) {
        return {ca(C_BARENA0 + (s - 1)), rt(A_P0B), rt(A_NPB)};
    }
    return {ca(C_OARENA), rt(A_P0O), rt(A_NPO)};
}

void feeder(uint32_t total, uint32_t nl, ModRing& mr) {
    const uint32_t fx = rt(A_FX), y0 = rt(A_COLY0), y1 = rt(A_COLY1);
    constexpr uint32_t nrecv = M - 1;
    const uint32_t base = cb_base(CB_W);
    const uint32_t wval = sync_addr(W_WVAL);
    uint32_t rd_issued = 0, rd_done = 0, mc_done = 0, mc_flushed = 0;
    uint32_t s = 0, lp = 0;
    Seg seg = seg_of(0, nl);
    while (mc_done < total || rd_done < total || mr.active()) {
        WAYPOINT("NFED");
        mr.poll();
        if (rd_done < rd_issued && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (rd_done % DEPTH))) {
            invalidate_l1_cache();
            ++rd_done;
            cb_push_back(CB_W, PAGE_TILES);
        }
        if (mc_done < rd_done) {
            uint32_t mn = 0xFFFFFFFFu;
            for (uint32_t r = 1; r <= nrecv; ++r) {
                const uint32_t c = sync_read(W_CRED + r);
                mn = c < mn ? c : mn;
            }
            if (mn > mc_done) {
                if (mc_done - mc_flushed >= N_SRCV) {
                    noc_async_writes_flushed();
                    mc_flushed = mc_done;
                }
                const uint32_t a = base + (mc_done % SLOTS) * PAGE_BYTES;
                const uint32_t src = sync_addr(W_SRCV + (mc_done % N_SRCV));
                noc_async_write_multicast(a, mcast_addr(fx, y0, fx, y1, a), PAGE_BYTES, nrecv, true);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src) = mc_done + 1;
                noc_semaphore_set_multicast(src, mcast_addr(fx, y0, fx, y1, wval), nrecv);
                ++mc_done;
            }
        }
        if (rd_issued < total && rd_issued - rd_done < DEPTH && rd_issued < freed_pages(CB_W, rd_done) + SLOTS) {
            bool ok = true;
            if (rd_issued >= SLOTS) {
                const uint32_t prev = rd_issued - SLOTS;
                if (mc_done <= prev) {
                    ok = false;
                } else if (mc_flushed <= prev) {
                    noc_async_writes_flushed();
                    mc_flushed = mc_done;
                }
            }
            if (ok) {
                noc_async_read_set_trid(1 + (rd_issued % DEPTH));
                const uint32_t g = seg.p0 + lp;
                const uint64_t src = get_noc_addr_from_bank_id<true>(g & 7u, seg.addr + (g >> 3) * PAGE_BYTES);
                noc_async_read(src, base + (rd_issued % SLOTS) * PAGE_BYTES, PAGE_BYTES);
                ++rd_issued;
                if (++lp == seg.np) {
                    lp = 0;
                    ++s;
                    if (rd_issued < total) {
                        seg = seg_of(s, nl);
                    }
                }
            }
        }
    }
    noc_async_read_set_trid(0);
    noc_async_write_barrier();
}

}  // namespace

void kernel_main() {
    const uint32_t role = rt(A_ROLE);
    if (!(role & R_BAND)) {
        return;
    }
    wait_go(get_semaphore(1));
    const uint32_t nl = ca(C_NL);
    const uint32_t total = rt(A_NPI) + nl * rt(A_NPB) + rt(A_NPO);
    ModRing mr;
    mr.init(nl);
    if (role & R_FEED) {
        feeder(total, nl, mr);
    } else {
        receiver(total, mr);
    }
}
