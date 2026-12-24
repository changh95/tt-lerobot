// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// pi0 expert megakernel, NCRISC (NoC 0): step-invariant shared bfp8 weight streaming (depth-8 trid)
// + H0 step-invariant bf16 W_fused_in/W_out/b_out + H0 per-step time bias b_fused_in[s].
#include "mk_dm.hpp"

using namespace mk;

namespace {

struct Ring {
    uint32_t cb = 0, page_bytes = 0, base = 0, end = 0, wr = 0;
    uint32_t trid0 = 0, depth = 0;
    uint32_t pages = 0;
    uint32_t off = 0;
    uint32_t issued = 0;
    uint32_t in_flight = 0, issue_slot = 0, done_slot = 0;
    uint32_t bank = 0;

    void init(
        uint32_t cb_,
        uint32_t page_bytes_,
        uint32_t trid0_,
        uint32_t depth_,
        uint32_t pages_,
        uint32_t off_,
        uint32_t bank_) {
        cb = cb_;
        page_bytes = page_bytes_;
        base = cb_base(cb_);
        end = base + cb_pages(cb_) * get_local_cb_interface(cb_).fifo_page_size;
        wr = base;
        trid0 = trid0_;
        depth = depth_;
        pages = pages_;
        off = off_;
        bank = bank_;
    }

    FORCE_INLINE bool try_issue(uint32_t addr) {
        if (issued >= pages || in_flight >= depth) {
            return false;
        }
        if (cb_free_pages(cb) < PAGE_TILES * (in_flight + 1)) {
            return false;
        }
#ifndef MK_NO_DRAM
        const uint32_t trid = trid0 + issue_slot;
        noc_async_read_set_trid(trid);
        const uint64_t src = get_noc_addr_from_bank_id<true>(bank, addr + off + issued * page_bytes);
        noc_async_read(src, wr, page_bytes);
#endif
        TRD("I", cb, issued);
        wr += page_bytes;
        if (wr >= end) {
            wr = base;
        }
        issue_slot = (issue_slot + 1 == depth) ? 0 : issue_slot + 1;
        ++issued;
        ++in_flight;
        return true;
    }

    FORCE_INLINE bool try_complete() {
        if (in_flight == 0) {
            return false;
        }
#ifndef MK_NO_DRAM
        if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid0 + done_slot)) {
            return false;
        }
#endif
        invalidate_l1_cache();
        asm volatile("" ::: "memory");
        cb_push_back(cb, PAGE_TILES);
        TRD("N", cb, issued);
        done_slot = (done_slot + 1 == depth) ? 0 : done_slot + 1;
        --in_flight;
        return true;
    }

    bool step_done() const { return issued >= pages && in_flight == 0; }
};

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    const uint32_t bank = rt(A_BANK);
    const uint32_t n8 = rt(A_W8_PAGES), n16 = rt(A_W16_PAGES), nc = rt(A_WC_PAGES);
    if (n8 + n16 + nc == 0) {
        return;
    }
    const uint32_t role = rt(A_ROLE);
    const bool is_h0 = (role & R_H0) != 0;
    const bool is_owner = (role & R_OWNER) != 0;
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    const uint32_t ngen = sync_ptr(S_CTRL)[0];
    const uint32_t a8 = ct_arg(C_W8_ADDR);
    const uint32_t a16 = ct_arg(C_W16_ADDR);
    const uint32_t awc = ct_arg(C_H0_WC_ADDR);
    const uint32_t h0_wc_step_bytes = H0_WC_PAGES * PAGE_TILES * 2048;

    if (is_h0) {
        Ring w16, wc;
        w16.init(CB_W16, PAGE_TILES * 2048, 1, 2, n16, rt(A_W16_OFF), bank);
        wc.init(CB_WC, PAGE_TILES * 2048, 3, 2, nc, rt(A_WC_OFF), bank);
        for (uint32_t s = 0; s < N_STEPS; ++s) {
            if (ngen <= s * N_LAYERS) {
                break;
            }
            w16.pages = n16;
            wc.pages = nc;
            wc.off = s * h0_wc_step_bytes;
            w16.issued = wc.issued = 0;
            while (!(w16.step_done() && wc.step_done())) {
                WAYPOINT("NWST");
                wc.try_complete();
                wc.try_issue(awc);
                w16.try_complete();
                w16.try_issue(a16);
            }
        }
    } else {
        Ring w8;
        w8.init(CB_W8, PAGE_TILES * 1088, 1, 8, n8, rt(A_W8_OFF), bank);
        const uint32_t owner_extra = is_owner ? 4u : 0u;
        const uint32_t per_layer = (n8 - owner_extra) / N_LAYERS;
        for (uint32_t s = 0; s < N_STEPS; ++s) {
            if (ngen <= s * N_LAYERS) {
                break;
            }
            const uint32_t layers = (ngen - s * N_LAYERS < N_LAYERS) ? ngen - s * N_LAYERS : N_LAYERS;
            w8.pages = owner_extra + per_layer * layers;
            w8.issued = 0;
            while (!w8.step_done()) {
                WAYPOINT("NWST");
                w8.try_complete();
                w8.try_issue(a8);
            }
        }
    }
    noc_async_read_set_trid(0);
}
