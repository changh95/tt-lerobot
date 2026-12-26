// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (W05_EXPERT) NCRISC (NoC 0): pure continuous depth-4 trid single-bank bfp8 weight streaming!
//   - Waits for BRISC boot barrier (which broadcasts 128B CB_CTRL [num_steps, dt[0..15]] to all cores)
//   - Continuously streams each R_COMPUTE core's 758 bank-local CB_W8 pages across ALL 36 layers x N steps
//     with ZERO stalls across ops, layers, or Euler steps!
#include "api/dataflow/dataflow_api.h"
#include "we_defs.hpp"

using namespace w05;
using namespace we;

namespace {

constexpr uint32_t BURST_TILES = 2 * PAGE_TILES;  // 16 tiles = 17,408 B (758 pages/step & 40-page ring are both even!)

struct Ring {
    uint32_t cb = 0, burst_bytes = 0, base = 0, end = 0, wr = 0;
    uint32_t trid0 = 0, depth = 0;
    uint32_t bursts_per_step = 0, total_bursts = 0;
    uint32_t off = 0, bank = 0, arena_addr = 0;
    uint32_t issued_total = 0, step_idx = 0;
    uint32_t in_flight = 0, issue_slot = 0, done_slot = 0;

    void init(
        uint32_t cb_, uint32_t burst_bytes_, uint32_t trid0_, uint32_t depth_,
        uint32_t bursts_per_step_, uint32_t num_steps,
        uint32_t off_, uint32_t bank_, uint32_t arena_addr_) {
        cb = cb_; burst_bytes = burst_bytes_;
        base = cbase(cb_); end = base + cbytes(cb_); wr = base;
        trid0 = trid0_; depth = depth_;
        bursts_per_step = bursts_per_step_;
        total_bursts = bursts_per_step_ * num_steps;
        off = off_; bank = bank_; arena_addr = arena_addr_;
    }

    FORCE_INLINE bool try_issue() {
        if (issued_total >= total_bursts || in_flight >= depth) return false;
        if (cb_free(cb) < BURST_TILES * (in_flight + 1)) return false;
        const uint32_t trid = trid0 + issue_slot;
        noc_async_read_set_trid(trid);
        const uint64_t src = get_noc_addr_from_bank_id<true>(bank, arena_addr + off + step_idx * burst_bytes);
        noc_async_read(src, wr, burst_bytes);
        wr += burst_bytes;
        if (wr >= end) wr = base;
        issue_slot = (issue_slot + 1 == depth) ? 0 : issue_slot + 1;
        ++issued_total;
        if (++step_idx == bursts_per_step) step_idx = 0;
        ++in_flight;
        return true;
    }

    FORCE_INLINE bool try_complete() {
        if (in_flight == 0) return false;
        if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid0 + done_slot)) return false;
        invalidate_l1_cache();
        asm volatile("" ::: "memory");
        cb_push_back(cb, BURST_TILES);
        done_slot = (done_slot + 1 == depth) ? 0 : done_slot + 1;
        --in_flight;
        return true;
    }

    bool done() const { return issued_total >= total_bursts && in_flight == 0; }
};

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    const uint32_t n8 = rta(A_W8_PAGES);
    if (n8 == 0) return;
    const uint32_t num_steps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_CTRL))[0];
    const uint32_t bank = rta(A_BANK);

    Ring w8;
    w8.init(CB_W8, BURST_TILES * T8, 1, 8, n8 >> 1, num_steps, rta(A_W8_OFF), bank, cra(C_W8));

    while (!w8.done()) {
        w8.try_complete();
        w8.try_issue();
    }
    noc_async_read_set_trid(0);
}
