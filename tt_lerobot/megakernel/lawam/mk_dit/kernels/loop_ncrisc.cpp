// SPDX-License-Identifier: Apache-2.0
//
// LaWAM DIT_LOOP megakernel, NCRISC (NoC 0): depth-4 trid-pipelined per-core dedicated-bank bfp8 DRAM streamer
// across runtime C_NSTEPS Euler steps and runtime C_EMBOD embodiment slice. Zero multicast, zero per-page barriers!
#include "loop_dm.hpp"

using namespace dlx;

namespace {

constexpr uint32_t DEPTH = 4;

struct Seg {
    uint32_t addr;
    uint32_t p0;
    uint32_t np;
};

}  // namespace

void kernel_main() {
    wait_go(get_semaphore(1));
    const uint32_t nsteps = ca(C_NSTEPS);
    const uint32_t embod = ca(C_EMBOD);
    const uint32_t emb_base = embod * ca(C_EMB_STRIDE);
    const uint32_t a_dit = ca(C_ARENA_DIT);
    const uint32_t a_emb = ca(C_ARENA_EMB);
    const uint32_t bank = rt(A_BANK);

    const Seg segs[3] = {
        {a_emb, emb_base + rt(A_EENC_P0), rt(A_EENC_NP)},
        {a_dit, rt(A_DIT_P0), rt(A_DIT_NP)},
        {a_emb, emb_base + rt(A_EDEC_P0), rt(A_EDEC_NP)},
    };
    const uint32_t per_step = segs[0].np + segs[1].np + segs[2].np;
    if (per_step == 0 || nsteps == 0) {
        return;
    }

    const uint32_t base = cb_base(CB_W);
    const uint32_t end = base + SLOTS * PAGE_BYTES;
    uint32_t wr = base;
    uint32_t total = nsteps * per_step;
    uint32_t issued = 0, completed = 0;
    uint32_t in_flight = 0, issue_slot = 0, done_slot = 0;

    uint32_t step = 0, si = 0, lp = 0;
    auto advance_seg = [&]() {
        while (step < nsteps && (si >= 3 || lp >= segs[si].np)) {
            if (si >= 3) {
                si = 0;
                ++step;
            } else {
                lp = 0;
                ++si;
            }
        }
    };
    advance_seg();

    while (completed < total) {
        if (in_flight > 0
#ifndef DL_NO_DRAM
            && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + done_slot)
#endif
        ) {
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
            cb_push_back(CB_W, PAGE_TILES);
            done_slot = (done_slot + 1 == DEPTH) ? 0 : done_slot + 1;
            --in_flight;
            ++completed;
        }
        if (issued < total && in_flight < DEPTH && cb_free_pages(CB_W) >= PAGE_TILES * (in_flight + 1)) {
#ifndef DL_NO_DRAM
            noc_async_read_set_trid(1 + issue_slot);
            const uint64_t src = get_noc_addr_from_bank_id<true>(
                bank, segs[si].addr + (segs[si].p0 + lp) * PAGE_BYTES);
            noc_async_read(src, wr, PAGE_BYTES);
#endif
            wr += PAGE_BYTES;
            if (wr >= end) {
                wr = base;
            }
            issue_slot = (issue_slot + 1 == DEPTH) ? 0 : issue_slot + 1;
            ++in_flight;
            ++issued;
            ++lp;
            advance_seg();
        }
    }
    noc_async_read_set_trid(0);
}
