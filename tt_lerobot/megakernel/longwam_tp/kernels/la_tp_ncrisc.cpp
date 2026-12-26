// SPDX-License-Identifier: Apache-2.0
//
// Stage 4 (LW_ACTION_LOOP_TP) NCRISC (NoC 0):
//   - Workers (wid 0..95): continuous 128-tile (WP_TILES=16 on TP=2, 8 on TP=4) depth-4 trid bfp8 weight ring!
//   - Direct HUB0/HUB1 (+ SENDER2/3 on TP=4): depth-8 trid 192 KB bf16 Band-0 partial gather for AllReduce!
#include "api/dataflow/dataflow_api.h"
#include "la_tp_defs.hpp"
#include "lw_tp_fabric.hpp"

using namespace lw;
using namespace la_tp;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
FORCE_INLINE uint32_t s_addr(uint32_t w) { return cbase(CB_SYNC) + w * STRIDE; }
FORCE_INLINE volatile tt_l1_ptr uint32_t* s_ptr(uint32_t w) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_addr(w));
}
FORCE_INLINE uint32_t s_read(uint32_t w) {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    return *s_ptr(w);
}
FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    while (s_read(w) < v) {}
}

struct WeightRing {
    uint32_t base = 0, end = 0, wr = 0;
    uint32_t bank = 0, addr = 0, off = 0, pages = 0;
    uint32_t issued = 0, in_flight = 0, islot = 0, dslot = 0;

    void init(uint32_t bank_, uint32_t addr_, uint32_t off_, uint32_t pages_) {
        base = cbase(CB_W8);
        end = base + W_RING_PAGES * WP_BYTES;
        wr = base;
        bank = bank_;
        addr = addr_;
        off = off_;
        pages = pages_;
    }

    FORCE_INLINE void try_issue() {
        if (issued >= pages || in_flight >= W_TRID_DEPTH) return;
        if (cb_free(CB_W8) < WP_TILES * (in_flight + 1u)) return;
        noc_async_read_set_trid(1u + islot);
        noc_async_read(
            get_noc_addr_from_bank_id<true>(bank, addr + off + issued * WP_BYTES),
            wr, WP_BYTES);
        wr += WP_BYTES;
        if (wr >= end) wr = base;
        islot = (islot + 1u) & (W_TRID_DEPTH - 1u);
        ++issued;
        ++in_flight;
    }

    FORCE_INLINE void try_complete() {
        if (in_flight == 0) return;
        if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + dslot)) return;
        invalidate_l1_cache();
        asm volatile("" ::: "memory");
        cb_push_back(CB_W8, WP_TILES);
        dslot = (dslot + 1u) & (W_TRID_DEPTH - 1u);
        --in_flight;
    }

    FORCE_INLINE bool step_done() const { return issued >= pages && in_flight == 0; }
};

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    const uint32_t wid = rta(R_WID);
    const uint32_t w_off = rta(R_W_OFF);
    const uint32_t w_pages = rta(R_W_PAGES);

    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    const uint32_t ctrl_l1 = cbase(CB_SYNC) + CTRL_SYNC_OFF;
    noc_async_read_page(0, dram(C_CTRL, CTRL_BYTES), ctrl_l1);
    noc_async_read_barrier();
    const uint32_t num_steps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_l1)[0];

    *s_ptr(S_BOOT) = 1;
    asm volatile("fence" ::: "memory");

    const uint32_t sender_k = sender_k_of_wid(wid);
    if (sender_k < N_SENDERS) {
        wait_ge(S_GO, 1);
        const uint8_t* wx = reinterpret_cast<const uint8_t*>(cbase(CB_SYNC) + WIDXY_OFF);
        const uint8_t* wy = wx + 128;
        const uint32_t ar_local = ar_local_addr(cbase(CB_AR));
        const uint32_t stage_addr = cbase(CB_BIG) + SENDER_STAGE_OFF;

        lw_tp_fab::ActArNcriscState ar_nst;
        lw_tp_fab::act_ar_ncrisc_init(ar_nst, TP_SIZE, sender_k);
        const uint32_t total_ars = num_steps * A_L * 3u;
        uint32_t rdy_tot = 0u;
        for (uint32_t a = 0u; a < total_ars; ++a) {
            rdy_tot += 16u;
            wait_ge(S_AR_LOCAL_RDY, rdy_tot);
            lw_tp_fab::act_ar_ncrisc_gather_bf16(
                ar_nst, ar_local, stage_addr, wx, wy, s_ptr(S_AR_PROD), s_ptr(S_AR_CONS));
        }
        return;
    }

    if (w_pages == 0 || wid >= 96u) return;

    WeightRing ring;
    ring.init(wid % N_BANKS, cra(C_WE_ALL), w_off, w_pages);

    for (uint32_t s = 0; s < num_steps; ++s) {
        ring.issued = 0;
        while (!ring.step_done()) {
            ring.try_complete();
            ring.try_issue();
        }
    }
    noc_async_read_set_trid(0);
}
