// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (SMOL_EXPERT) NCRISC (NoC 0): pure continuous depth-4 trid weight streaming!
//   - Waits for BRISC boot barrier (which also lands 64B ctrl_buf [num_steps, dt_bits] in CB_CTRL)
//   - Continuously streams this core's bank-local w8 (bfp8) & w16 (bf16) pages across ALL 16 layers x N steps
//     with ZERO stalls across ops, layers, or denoising steps!
#include "api/dataflow/dataflow_api.h"
#include "se_defs.hpp"

using namespace smol;
using namespace se;

namespace {

struct Ring {
    uint32_t cb = 0, page_bytes = 0, base = 0, end = 0, wr = 0;
    uint32_t trid0 = 0, depth = 0;
    uint32_t pages_per_step = 0, total_pages = 0;
    uint32_t off = 0, bank = 0, arena_addr = 0;
    uint32_t issued_total = 0, step_idx = 0;
    uint32_t in_flight = 0, issue_slot = 0, done_slot = 0;

    void init(
        uint32_t cb_,
        uint32_t page_bytes_,
        uint32_t trid0_,
        uint32_t depth_,
        uint32_t pages_per_step_,
        uint32_t num_steps,
        uint32_t off_,
        uint32_t bank_,
        uint32_t arena_addr_) {
        cb = cb_;
        page_bytes = page_bytes_;
        base = cbase(cb_);
        end = base + cbytes(cb_);
        wr = base;
        trid0 = trid0_;
        depth = depth_;
        pages_per_step = pages_per_step_;
        total_pages = pages_per_step_ * num_steps;
        off = off_;
        bank = bank_;
        arena_addr = arena_addr_;
    }

    FORCE_INLINE bool try_issue() {
        if (issued_total >= total_pages || in_flight >= depth) {
            return false;
        }
        if (cb_free(cb) < PAGE_TILES * (in_flight + 1)) {
            return false;
        }
#ifndef SMOL_NO_DRAM
        const uint32_t trid = trid0 + issue_slot;
        noc_async_read_set_trid(trid);
        const uint64_t src = get_noc_addr_from_bank_id<true>(bank, arena_addr + off + step_idx * page_bytes);
        noc_async_read(src, wr, page_bytes);
#endif
        wr += page_bytes;
        if (wr >= end) {
            wr = base;
        }
        issue_slot = (issue_slot + 1 == depth) ? 0 : issue_slot + 1;
        ++issued_total;
        ++step_idx;
        if (step_idx == pages_per_step) {
            step_idx = 0;  // seamlessly wrap to next step's layer 0 with ZERO stall!
        }
        ++in_flight;
        return true;
    }

    FORCE_INLINE bool try_complete() {
        if (in_flight == 0) {
            return false;
        }
#ifndef SMOL_NO_DRAM
        if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid0 + done_slot)) {
            return false;
        }
#endif
        invalidate_l1_cache();
        asm volatile("" ::: "memory");
        cb_push_back(cb, PAGE_TILES);
        done_slot = (done_slot + 1 == depth) ? 0 : done_slot + 1;
        --in_flight;
        return true;
    }

    bool done() const { return issued_total >= total_pages && in_flight == 0; }
};

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    // Wait for BRISC boot barrier (also guarantees CB_CTRL [num_steps, dt_bits] has landed!)
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    const uint32_t n8 = rta(A_W8_PAGES);
    const uint32_t n16 = rta(A_W16_PAGES);
    if (n8 + n16 == 0) {
        return;
    }
    const uint32_t num_steps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_CTRL))[0];
    const uint32_t bank = rta(A_BANK);

    Ring w8, w16;
    w8.init(CB_W8, PAGE_TILES * T8, 1, 4, n8, num_steps, rta(A_W8_OFF), bank, cra(C_W8));
    w16.init(CB_W16, PAGE_TILES * T16, 5, 4, n16, num_steps, rta(A_W16_OFF), bank, cra(C_W16));

    // Continuous streaming across ALL steps and ALL layers — 100% decoupled from BRISC & TRISC!
    while (!(w8.done() && w16.done())) {
        if (n16) {
            w16.try_complete();
            w16.try_issue();
        }
        if (n8) {
            w8.try_complete();
            w8.try_issue();
        }
    }
    noc_async_read_set_trid(0);
}
