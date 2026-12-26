// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// pi0.5 expert megakernel, NCRISC (NoC 0): the weight streams, nothing else.
//
// Direct mode: every streaming core reads its own contiguous byte ranges of ONE DRAM bank, per denoising step s from
// that step's two arena tensors (w8 = bfp8 pages of 8 tiles; w16 = bf16 pages of 8 tiles, holding the w16 stream and
// the per-(step, layer) constant stream WC at their own offsets). The three rings (CB_W8, CB_W16, CB_WC) are filled
// independently in stream order: the TRISC consumes each ring in its own order, so no interleave table is needed.
// Reads carry a transaction id per ring slot so each landed page is pushed in order as soon as it is complete.
// MK_NO_DRAM (test-only diagnostic arm): the rings are pushed without reading DRAM (garbage weights, unchanged
// consumption order and timing of the compute / rounds): its step time is the expert's critical path with the weights
// already present.
#include "mk_dm.hpp"

using namespace mk;

namespace {

struct Ring {
    uint32_t cb = 0, page_bytes = 0, base = 0, end = 0, wr = 0;
    uint32_t trid0 = 0, depth = 0;  // transaction ids trid0 .. trid0 + depth - 1
    uint32_t pages = 0;             // pages per step
    uint32_t off = 0;               // byte offset of the stream inside its bank (same in every step tensor)
    uint32_t issued = 0;            // pages issued in the current step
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

    // One issue attempt for step tensor `addr`; true when a read was issued.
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

    // Push the oldest page if it landed; true when one was pushed.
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

// Expand 1 row-broadcast bf16 tile (slot `v` of layer `l`) from packed 4-layer-per-tile L1 buffer into `dst_tile`.
// Packed tile layout: layer q = l & 3 sits at rows [q*8 .. q*8+7], so half0 (cols 0..15) is at
// (q>>1)*1024 + ((q&1)*8 + v)*32, half1 (cols 16..31) is at +512. Output tile has all 32 rows equal to [half0|half1].
FORCE_INLINE void expand_wc_tile(uint32_t packed_base, uint32_t l, uint32_t v, uint32_t dst_tile) {
    const uint32_t tile_base = packed_base + (l >> 2) * 2048u;
    const uint32_t q = l & 3u;
    const uint32_t row_off = (q >> 1) * 1024u + ((q & 1u) * 8u + v) * 32u;
    const uint32_t* __restrict__ s0 = reinterpret_cast<const uint32_t*>(tile_base + row_off);
    const uint32_t* __restrict__ s1 = reinterpret_cast<const uint32_t*>(tile_base + row_off + 512u);
    uint32_t a0 = s0[0], a1 = s0[1], a2 = s0[2], a3 = s0[3], a4 = s0[4], a5 = s0[5], a6 = s0[6], a7 = s0[7];
    uint32_t* __restrict__ f0 = reinterpret_cast<uint32_t*>(dst_tile);
    uint32_t* __restrict__ f2 = reinterpret_cast<uint32_t*>(dst_tile + 1024u);
    for (uint32_t r = 0; r < 16u; ++r) {
        const uint32_t o = r * 8u;
        f0[o + 0] = a0; f0[o + 1] = a1; f0[o + 2] = a2; f0[o + 3] = a3;
        f0[o + 4] = a4; f0[o + 5] = a5; f0[o + 6] = a6; f0[o + 7] = a7;
        f2[o + 0] = a0; f2[o + 1] = a1; f2[o + 2] = a2; f2[o + 3] = a3;
        f2[o + 4] = a4; f2[o + 5] = a5; f2[o + 6] = a6; f2[o + 7] = a7;
    }
    a0 = s1[0]; a1 = s1[1]; a2 = s1[2]; a3 = s1[3]; a4 = s1[4]; a5 = s1[5]; a6 = s1[6]; a7 = s1[7];
    uint32_t* __restrict__ f1 = reinterpret_cast<uint32_t*>(dst_tile + 512u);
    uint32_t* __restrict__ f3 = reinterpret_cast<uint32_t*>(dst_tile + 1536u);
    for (uint32_t r = 0; r < 16u; ++r) {
        const uint32_t o = r * 8u;
        f1[o + 0] = a0; f1[o + 1] = a1; f1[o + 2] = a2; f1[o + 3] = a3;
        f1[o + 4] = a4; f1[o + 5] = a5; f1[o + 6] = a6; f1[o + 7] = a7;
        f3[o + 0] = a0; f3[o + 1] = a1; f3[o + 2] = a2; f3[o + 3] = a3;
        f3[o + 4] = a4; f3[o + 5] = a5; f3[o + 6] = a6; f3[o + 7] = a7;
    }
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");  // runtime args are written by the dispatcher: fence before the first read
    const uint32_t bank = rt(A_BANK);
    const uint32_t n8 = rt(A_W8_PAGES), n16 = rt(A_W16_PAGES), nc = rt(A_WC_PAGES);
    if (n8 + n16 + nc == 0) {
        return;
    }
    const uint32_t role = rt(A_ROLE);
    // Wait for BRISC boot barrier (sem 1) so S_CTRL has landed from DRAM exp_ctrl!
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    const uint32_t ngen = sync_ptr(S_CTRL)[0];
    const bool is_h0 = (role & R_H0) != 0;
    if (is_h0) {
        Ring w16, wc;
        w16.init(CB_W16, PAGE_TILES * 2048, 1, 2, n16, rt(A_W16_OFF), bank);
        wc.init(CB_WC, PAGE_TILES * 2048, 3, 2, nc, rt(A_WC_OFF), bank);
        for (uint32_t s = 0; s < N_STEPS; ++s) {
            if (ngen <= s * N_LAYERS) {
                break;
            }
            const uint32_t a16 = ct_arg(C_W16_ADDR + s);
            w16.pages = n16;
            wc.pages = nc;
            w16.issued = wc.issued = 0;
            while (!(w16.step_done() && wc.step_done())) {
                WAYPOINT("NWST");
                wc.try_complete();
                wc.try_issue(a16);
                w16.try_complete();
                w16.try_issue(a16);
            }
        }
    } else {
        Ring w8;
        w8.init(CB_W8, PAGE_TILES * 1088, 1, 8, n8, rt(A_W8_OFF), bank);
        const uint32_t w8_per_layer = n8 / N_LAYERS;
        const uint32_t wc_off = rt(A_WC_OFF);
        const uint32_t wc_bytes = nc * 2048u;  // 5 packed bf16 tiles = 10,240 B per step
        // Compute cores do not use CB_W16 (32 KiB = 16 tiles): double-buffer 2 x 5 packed wc tiles there!
        const uint32_t pwc_base0 = cb_base(CB_W16);
        const uint32_t wc_cb_base = cb_base(CB_WC);
        const uint32_t wc_cb_end = wc_cb_base + cb_pages(CB_WC) * 2048u;
        uint32_t wc_wr = wc_cb_base;
        const uint32_t v_lo = (role & R_PAIR) ? 0u : 2u;
        const uint32_t v_hi = (role & R_OWNER) ? 8u : ((role & R_MLP) ? 6u : 2u);
        const uint32_t total_steps = (ngen + N_LAYERS - 1u) / N_LAYERS;
        auto issue_pwc = [&](uint32_t step) {
#ifndef MK_NO_DRAM
            noc_async_read_set_trid(9u + (step & 1u));
            const uint32_t a16 = ct_arg(C_W16_ADDR + step);
            noc_async_read(
                get_noc_addr_from_bank_id<true>(bank, a16 + wc_off), pwc_base0 + (step & 1u) * wc_bytes, wc_bytes);
#endif
        };
        // Continuous cross-step w8 streaming (never drains the 8-deep trid pipeline at step boundaries!)
        uint32_t w8_s = 0;
        uint32_t a8 = total_steps > 0 ? ct_arg(C_W8_ADDR + 0) : 0;
        w8.pages = total_steps > 0 ? w8_per_layer * ((ngen < N_LAYERS) ? ngen : N_LAYERS) : 0;
        w8.issued = 0;
        uint32_t wc_s = 0, wc_l = 0, wc_v = v_lo;
        uint32_t wc_layers = total_steps > 0 ? ((ngen < N_LAYERS) ? ngen : N_LAYERS) : 0;
        bool pwc_ready = (nc == 0);
        bool wc_expanding = false;
        if (nc && total_steps > 0) {
            issue_pwc(0);
            if (total_steps > 1) {
                issue_pwc(1);
            }
        }
        while (w8_s < total_steps || w8.in_flight > 0 || (nc && wc_s < total_steps)) {
            WAYPOINT("NWST");
            while (w8.try_complete()) {
            }
            while (w8_s < total_steps) {
                if (w8.issued >= w8.pages) {
                    ++w8_s;
                    if (w8_s < total_steps) {
                        const uint32_t rem = ngen - w8_s * N_LAYERS;
                        w8.pages = w8_per_layer * (rem < N_LAYERS ? rem : N_LAYERS);
                        w8.issued = 0;
                        a8 = ct_arg(C_W8_ADDR + w8_s);
                    }
                    continue;
                }
                if (!w8.try_issue(a8)) {
                    break;
                }
            }
            if (nc && wc_s < total_steps) {
                if (!pwc_ready) {
#ifndef MK_NO_DRAM
                    if (ncrisc_noc_read_with_transaction_id_flushed(noc_index, 9u + (wc_s & 1u))) {
                        invalidate_l1_cache();
                        asm volatile("" ::: "memory");
                        pwc_ready = true;
                    }
#else
                    pwc_ready = true;
#endif
                }
                if (pwc_ready) {
                    if (!wc_expanding && cb_free_pages(CB_WC) >= PAGE_TILES) {
                        wc_expanding = true;
                        wc_v = v_lo;
                    }
                    if (wc_expanding) {
                        const uint32_t pwc_cur = pwc_base0 + (wc_s & 1u) * wc_bytes;
                        expand_wc_tile(pwc_cur, wc_l, wc_v, wc_wr + wc_v * 2048u);
                        ++wc_v;
                        if (wc_v >= v_hi) {
                            asm volatile("fence" ::: "memory");
                            cb_push_back(CB_WC, PAGE_TILES);
                            wc_wr += PAGE_TILES * 2048u;
                            if (wc_wr >= wc_cb_end) {
                                wc_wr = wc_cb_base;
                            }
                            wc_expanding = false;
                            ++wc_l;
                            if (wc_l >= wc_layers) {
                                // Done with slot (wc_s & 1); prefetch step wc_s + 2 into this freed slot!
                                if (wc_s + 2 < total_steps) {
                                    issue_pwc(wc_s + 2);
                                }
                                ++wc_s;
                                wc_l = 0;
                                pwc_ready = false;
                                if (wc_s < total_steps) {
                                    const uint32_t rem = ngen - wc_s * N_LAYERS;
                                    wc_layers = rem < N_LAYERS ? rem : N_LAYERS;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    noc_async_read_set_trid(0);
}
