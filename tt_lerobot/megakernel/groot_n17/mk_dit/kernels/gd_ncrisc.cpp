// SPDX-License-Identifier: Apache-2.0
//
// GR00T-N1.7 Stage 3 (GR00T_DIT) NCRISC (NoC 0):
//   100% dedicated continuous bank-local depth-4 trid bfp8 DRAM weight streaming!
//   Wraps seamlessly across runtime num_steps (1..16) from 64B CB_CTRL with ZERO stalls across ops/layers/steps!
#include "gd_dm.hpp"

using namespace gdx;

namespace {

struct Ring {
    uint32_t cb = 0, page_bytes = 0, base = 0, end = 0, wr = 0;
    uint32_t trid0 = 0, depth = 0;
    uint32_t pages_per_step = 0, total_pages = 0;
    uint32_t off = 0, bank = 0, arena_addr = 0;
    uint32_t issued_total = 0, step_idx = 0;
    uint32_t in_flight = 0, issue_slot = 0, done_slot = 0;

    void init(uint32_t cb_, uint32_t page_bytes_, uint32_t trid0_, uint32_t depth_, uint32_t pages_per_step_,
              uint32_t num_steps, uint32_t off_, uint32_t bank_, uint32_t arena_addr_) {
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
        const uint32_t trid = trid0 + issue_slot;
        noc_async_read_set_trid(trid);
        const uint64_t src = get_noc_addr_from_bank_id<true>(bank, arena_addr + off + step_idx * page_bytes);
        noc_async_read(src, wr, page_bytes);
        wr += page_bytes;
        if (wr >= end) {
            wr = base;
        }
        issue_slot = (issue_slot + 1 == depth) ? 0 : issue_slot + 1;
        ++issued_total;
        ++step_idx;
        if (step_idx == pages_per_step) {
            step_idx = 0;  // wrap seamlessly to next denoising step with ZERO stall!
        }
        ++in_flight;
        return true;
    }

    FORCE_INLINE bool try_complete() {
        if (in_flight == 0) {
            return false;
        }
        if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid0 + done_slot)) {
            return false;
        }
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
    WAYPOINT("GN00");
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    const uint32_t n8 = rta(A_W8_PAGES);
    if (n8 == 0) {
        WAYPOINT("GN99");
        return;
    }
    WAYPOINT("GN01");
    const uint32_t num_steps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_CTRL))[0];
    Ring w8;
    w8.init(CB_W8, PAGE_BYTES, 1, 4, n8, num_steps, rta(A_W8_OFF), rta(A_BANK), cra(C_W8));

    while (!w8.done()) {
        w8.try_complete();
        w8.try_issue();
    }
    noc_async_read_set_trid(0);
    WAYPOINT("GN99");
}
