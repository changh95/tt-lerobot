// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (NAT_DECODE) NCRISC (NoC 0):
//   - 1-Column-Per-DRAM-Bank continuous depth-8 trid streaming across ALL 16 LFM2 layers (~430+ GB/s!)
//   - Overlapped on-device bf16 HiFi4 25,600-vocab lm_head streaming (CB_WLM)
//   - Persistent multi-step autoregressive loop (Step 0 init lm_head + Steps 1..max_steps-1 decode!)
#include "nd_dm.hpp"

using namespace nd;

namespace {

NAT_OS void stream_lm_head(
    uint32_t bank, uint32_t addr, uint32_t n_pages, uint32_t& wr16, uint32_t base16, uint32_t end16) {
    constexpr uint32_t D16 = 8u;
    uint32_t issued = 0u, in_flight = 0u, islot = 0u, dslot = 0u;
    while (issued < n_pages || in_flight > 0u) {
        if (in_flight > 0u && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + dslot)) {
            cb_push_back(CB_WLM, LM_PAGE_T);
            dslot = (dslot + 1u) & (D16 - 1u);
            --in_flight;
        }
        if (issued < n_pages && in_flight < D16 && cb_free(CB_WLM) >= LM_PAGE_T * (in_flight + 1u)) {
            noc_async_read_set_trid(1u + islot);
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, addr + issued * LM_PAGE_B), wr16, LM_PAGE_B);
            wr16 += LM_PAGE_B;
            if (wr16 >= end16) {
                wr16 = base16;
            }
            islot = (islot + 1u) & (D16 - 1u);
            ++issued;
            ++in_flight;
        }
    }
    noc_async_read_set_trid(0);
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    const uint32_t pg_conv = rta(DA_PG_CONV);
    const uint32_t pg_attn = rta(DA_PG_ATTN);
    const uint32_t pg_lm = rta(DA_PG_LM);
    if (pg_conv == 0u && pg_attn == 0u && pg_lm == 0u) {
        return;
    }

    const uint32_t bank = rta(DA_BANK);
    const uint32_t off_conv = rta(DA_OFF_CONV);
    const uint32_t off_attn = rta(DA_OFF_ATTN);
    const uint32_t off_lm = rta(DA_OFF_LM);

    // Wait for BRISC boot barrier (sem 1) — DS_CTRL is ALREADY broadcast!
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    const uint32_t max_steps = ds_ptr(DS_CTRL)[2];
    const uint32_t n_decode = (max_steps > 0u) ? (max_steps - 1u) : 0u;

    constexpr uint32_t DEPTH = 8u;
    const uint32_t base_w = cbase(CB_W);
    const uint32_t end_w = base_w + W_RING_PAGES * DPAGE_B;
    uint32_t wr_w = base_w;

    const uint32_t base_lm = cbase(CB_WLM);
    const uint32_t end_lm = base_lm + WLM_RING_PAGES * LM_PAGE_B;
    uint32_t wr_lm = base_lm;
    const uint32_t wlm_addr = cra(DC_WLM) + off_lm;

    // Step 0: Initial on-device lm_head on PREFIX OUT_HIDDEN -> tok_0
    // (No DS_TOK_FLG wait needed between fixed-count NAT steps: immediately prefill Step 0 Layer 0 into CB_W!)
    if (max_steps > 0u) {
        stream_lm_head(bank, wlm_addr, pg_lm, wr_lm, base_lm, end_lm);
    }

    const uint32_t total_pages = N_CONV * pg_conv + N_FULL * pg_attn;
    for (uint32_t s = 0u; s < n_decode; ++s) {
        // 1. Continuous depth-8 trid streaming across ALL 16 LFM2 layers (ZERO layer drains!)
        uint32_t layer = 0u, lpg = 0u;
        uint32_t cur_pg = is_full_layer(0u) ? pg_attn : pg_conv;
        uint32_t arena_addr = cra(DC_W + 0u) + (is_full_layer(0u) ? off_attn : off_conv);
        uint32_t issued = 0u, in_flight = 0u, islot = 0u, dslot = 0u;
        while (issued < total_pages || in_flight > 0u) {
            if (in_flight > 0u && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + dslot)) {
                cb_push_back(CB_W, DPAGE_T);
                dslot = (dslot + 1u) & (DEPTH - 1u);
                --in_flight;
            }
            if (issued < total_pages && in_flight < DEPTH && cb_free(CB_W) >= DPAGE_T * (in_flight + 1u)) {
                noc_async_read_set_trid(1u + islot);
                noc_async_read(get_noc_addr_from_bank_id<true>(bank, arena_addr + lpg * DPAGE_B), wr_w, DPAGE_B);
                wr_w += DPAGE_B;
                if (wr_w >= end_w) {
                    wr_w = base_w;
                }
                islot = (islot + 1u) & (DEPTH - 1u);
                ++issued;
                ++in_flight;
                ++lpg;
                if (lpg == cur_pg) {
                    lpg = 0u;
                    ++layer;
                    if (layer < N_LAYERS) {
                        const bool full = is_full_layer(layer);
                        cur_pg = full ? pg_attn : pg_conv;
                        arena_addr = cra(DC_W + layer) + (full ? off_attn : off_conv);
                    }
                }
            }
        }
        noc_async_read_set_trid(0);

        // 2. On-device bf16 lm_head streaming (overlapped with Layer 15 Down/Reduce + next step Layer 0 prefill!)
        stream_lm_head(bank, wlm_addr, pg_lm, wr_lm, base_lm, end_lm);
    }

    noc_async_read_set_trid(0);
    noc_async_full_barrier();
}
