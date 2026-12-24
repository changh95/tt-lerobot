// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (MOLMO_EXPERT) NCRISC (NoC 0):
//   Pure continuous depth-4 trid weight streaming engine (128-tile CB_W8 ring, 100% 8-bank balanced)!
//   Starts prefetching Layer 0 weights IMMEDIATELY at boot while BRISC runs PreCtx -> 0 cold-start stall!
#include "api/dataflow/dataflow_api.h"
#include "me_defs.hpp"

using namespace molmo;
using namespace me;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();
FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }

FORCE_INLINE uint32_t s_addr(uint32_t w) { return cbase(CB_SYNC) + w * STRIDE; }
FORCE_INLINE volatile tt_l1_ptr uint32_t* s_ptr(uint32_t w) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_addr(w));
}

struct WeightRing {
    uint32_t base = 0, end = 0, wr = 0;
    uint32_t bank = 0, addr = 0, off = 0;
    uint32_t pages_per_step = 0, total_pages = 0;
    uint32_t issued_total = 0, step_idx = 0;
    uint32_t in_flight = 0, islot = 0, dslot = 0;

    void init(uint32_t bank_, uint32_t addr_, uint32_t off_, uint32_t pages_per_step_, uint32_t num_steps) {
        base = cbase(CB_W8);
        end = base + W_RING_PAGES * WP_BYTES;
        wr = base;
        bank = bank_;
        addr = addr_;
        off = off_;
        pages_per_step = pages_per_step_;
        total_pages = pages_per_step_ * num_steps;
    }

    FORCE_INLINE void try_issue() {
        if (issued_total >= total_pages || in_flight >= W_TRID_DEPTH) {
            return;
        }
        if (cb_free(CB_W8) < WP_TILES * (in_flight + 1)) {
            return;
        }
        noc_async_read_set_trid(1 + islot);
        noc_async_read(
            get_noc_addr_from_bank_id<true>(bank, addr + off + step_idx * WP_BYTES),
            wr,
            WP_BYTES);
        wr += WP_BYTES;
        if (wr >= end) {
            wr = base;
        }
        islot = (islot + 1) & (W_TRID_DEPTH - 1);
        ++issued_total;
        if (++step_idx == pages_per_step) {
            step_idx = 0;  // seamlessly wrap to next Euler step with ZERO stall!
        }
        ++in_flight;
    }

    FORCE_INLINE void try_complete() {
        if (in_flight == 0) {
            return;
        }
        if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + dslot)) {
            return;
        }
        invalidate_l1_cache();
        asm volatile("" ::: "memory");
        cb_push_back(CB_W8, WP_TILES);
        dslot = (dslot + 1) & (W_TRID_DEPTH - 1);
        --in_flight;
    }

    FORCE_INLINE bool done() const { return issued_total >= total_pages && in_flight == 0; }
};

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    const uint32_t wid = rta(R_WID);
    const uint32_t w_off = rta(R_W_OFF);
    const uint32_t w_pages = rta(R_W_PAGES);

    // Wait for BRISC to clear CB_SYNC
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    // Read 64B runtime ctrl buffer [num_steps, dt_bits] into CB_SYNC + CTRL_SYNC_OFF
    const uint32_t ctrl_l1 = cbase(CB_SYNC) + CTRL_SYNC_OFF;
    noc_async_read_page(0, dram(C_CTRL, CTRL_BYTES), ctrl_l1);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t num_steps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_l1)[0];

    *s_ptr(S_BOOT) = 1;
    asm volatile("fence" ::: "memory");

    if (w_pages == 0 || wid >= 96) {
        return;
    }

    WeightRing ring;
    ring.init(wid % N_BANKS, cra(C_WE_ALL), w_off, w_pages, num_steps);
    while (!ring.done()) {
        ring.try_complete();
        ring.try_issue();
    }
    noc_async_read_set_trid(0);
}
