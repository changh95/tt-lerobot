// SPDX-License-Identifier: Apache-2.0
//
// GR00T-N1.7 Stage 2B (GR00T_ADAPTER) NCRISC (NoC 0):
//   Phase 1 (shared across all 8 bands): 4 VL-SA blocks + 8 Image Cross-KV blocks via y=0 vertical mcast!
//   Phase 2 (independent per band y=0..7): 1 Text Cross-KV block per band read directly from 8-bank DRAM!
#include "ga_dm.hpp"

using namespace gax;

namespace {

constexpr uint32_t DEPTH = 6;

FORCE_INLINE uint32_t freed_pages(uint32_t pushed) {
    const uint32_t out = ring_outstanding_tiles();
    return pushed - (out + PAGE_TILES - 1) / PAGE_TILES;
}

void receiver(uint32_t total) {
    const uint32_t y = rt(A_Y);
    const uint64_t cred = get_noc_addr(rt(A_FX), rt(A_FY), sync_addr(W_CRED + y));
    uint32_t granted = 0, pushed = 0;
    while (pushed < total) {
        WAYPOINT("NRCV");
        if (granted < total) {
            uint32_t lim = freed_pages(pushed) + SLOTS;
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
    noc_async_atomic_barrier();
}

struct Seg {
    uint32_t addr, p0, np;
};

FORCE_INLINE Seg seg_of(uint32_t s, uint32_t nl) {
    if (s < nl) {
        return {ca(C_BARENA0 + s), rt(A_P0B), rt(A_NPB)};
    }
    return {ca(C_IARENA0 + (s - nl)), rt(A_P0K), rt(A_NPK)};
}

void feeder(uint32_t total, uint32_t nl) {
    const uint32_t fx = rt(A_FX), y0 = rt(A_COLY0), y1 = rt(A_COLY1);
    constexpr uint32_t nrecv = NB - 1;
    const uint32_t base = cb_base(CB_W);
    const uint32_t wval = sync_addr(W_WVAL);
    uint32_t rd_issued = 0, rd_done = 0, mc_done = 0, mc_flushed = 0;
    uint32_t s = 0, lp = 0;
    Seg seg = seg_of(0, nl);
    while (mc_done < total || rd_done < total) {
        WAYPOINT("NFED");
        if (rd_done < rd_issued && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (rd_done % DEPTH))) {
            invalidate_l1_cache();
            ++rd_done;
            cb_push_back(CB_W, PAGE_TILES);
        }
        if (mc_done < rd_done) {
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
            uint32_t mn = 0xFFFFFFFFu;
            for (uint32_t r = 1; r <= nrecv; ++r) {
                const uint32_t c = *sync_ptr(W_CRED + r);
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
        if (rd_issued < total && rd_issued - rd_done < DEPTH && rd_issued < freed_pages(rd_done) + SLOTS) {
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

// Phase 2: direct per-band DRAM read of Text Cross-KV block bt = y into the SAME CB_W ring starting at slot_base!
void direct_read(uint32_t slot_base, uint32_t arena, uint32_t p0, uint32_t np) {
    const uint32_t base = cb_base(CB_W);
    uint32_t rd_issued = 0, rd_done = 0;
    while (rd_done < np) {
        WAYPOINT("NDIR");
        if (rd_done < rd_issued && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (rd_done % DEPTH))) {
            invalidate_l1_cache();
            ++rd_done;
            cb_push_back(CB_W, PAGE_TILES);
        }
        if (rd_issued < np && rd_issued - rd_done < DEPTH &&
            (slot_base + rd_issued) < freed_pages(slot_base + rd_done) + SLOTS) {
            noc_async_read_set_trid(1 + (rd_issued % DEPTH));
            const uint32_t g = p0 + rd_issued;
            const uint64_t src = get_noc_addr_from_bank_id<true>(g & 7u, arena + (g >> 3) * PAGE_BYTES);
            noc_async_read(src, base + ((slot_base + rd_issued) % SLOTS) * PAGE_BYTES, PAGE_BYTES);
            ++rd_issued;
        }
    }
    noc_async_read_set_trid(0);
}

}  // namespace

void kernel_main() {
    const uint32_t role = rt(A_ROLE);
    if (!(role & R_BAND)) {
        return;
    }
    wait_go(get_semaphore(1));
    const uint32_t nl = ca(C_NL);
    const bool full = (nl == N_BLOCKS);
    const uint32_t np_shared = nl * rt(A_NPB) + (full ? N_IMG_CROSS * rt(A_NPK) : 0u);
    if (np_shared > 0) {
        if (role & R_FEED) {
            feeder(np_shared, nl);
        } else {
            receiver(np_shared);
        }
    }
    if (full) {
        const uint32_t y = rt(A_Y);
        direct_read(np_shared, ca(C_TARENA0 + y), rt(A_P0K), rt(A_NPK));
    }
}
