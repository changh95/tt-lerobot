// SPDX-License-Identifier: Apache-2.0
//
// VLA-JEPA EXPERT megakernel, NCRISC (NoC 0): depth-4 trid-pipelined per-core dedicated-bank bfp8 DRAM streamer.
// Reads call prologue once from arena_call, then streams arena_dit runtime `num_steps` times (from CB_CTRL).
#include "me_dm.hpp"

using namespace mex;

namespace {

constexpr uint32_t DEPTH = 4;

}  // namespace

void kernel_main() {
    wait_go(get_semaphore(1));
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    const uint32_t nsteps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_base(CB_CTRL))[0];
    const uint32_t bank = rt(A_BANK);
    const uint32_t a_call = ca(C_ARENA_CALL);
    const uint32_t a_dit = ca(C_ARENA_DIT);
    const uint32_t call_p0 = rt(A_CALL_P0), call_np = rt(A_CALL_NP);
    const uint32_t dit_p0 = rt(A_DIT_P0), dit_np = rt(A_DIT_NP);

    const uint32_t total = call_np + nsteps * dit_np;
    if (total == 0) {
        return;
    }

    const uint32_t base = cb_base(CB_W);
    const uint32_t end = base + SLOTS * PAGE_BYTES;
    uint32_t wr = base;
    uint32_t issued = 0, completed = 0;
    uint32_t in_flight = 0, issue_slot = 0, done_slot = 0;

    bool in_call = (call_np > 0);
    uint32_t lp = 0;

    while (completed < total) {
        if (in_flight > 0
#ifndef ME_NO_DRAM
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
        if (issued < total && in_flight < DEPTH && cb_free_tiles(CB_W) >= PAGE_TILES * (in_flight + 1)) {
#ifndef ME_NO_DRAM
            const uint32_t addr = in_call ? a_call : a_dit;
            const uint32_t pg = (in_call ? call_p0 : dit_p0) + lp;
            noc_async_read_set_trid(1 + issue_slot);
            const uint64_t src = get_noc_addr_from_bank_id<true>(bank, addr + pg * PAGE_BYTES);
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
            if (in_call) {
                if (lp == call_np) {
                    in_call = false;
                    lp = 0;
                }
            } else {
                if (lp == dit_np) {
                    lp = 0;
                }
            }
        }
    }
    noc_async_read_set_trid(0);
}
