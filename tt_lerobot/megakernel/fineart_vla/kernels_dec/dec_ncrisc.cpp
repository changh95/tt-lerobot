// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// FineART-VLA Stage 3B (SUBTASK_DECODE), NCRISC (NoC 0):
//   - 1-column-per-DRAM-bank continuous depth-8 trid streaming across ALL 18 layers (~450 GB/s!)
//   - Continuous depth-8 trid full 257,152-vocab lm_head streaming (bfp8 on CB_W8 OR bf16 on CB_W16)
//   - Supports multi-token persistent loop with clean early EOS exit (ZERO stale CB tiles!)
#include "dec_dm.hpp"

using namespace dec;

namespace {

#ifdef DEC_LM_BFP8
constexpr bool LM_USE_BFP8 = (DEC_LM_BFP8 != 0);
#else
constexpr bool LM_USE_BFP8 = false;
#endif

// Depth-8 trid streaming of a contiguous bank-striped lm_head arena into `cb` (CB_W8 or CB_W16).
template <uint32_t CB, uint32_t PTILES, uint32_t TBYTES>
DEC_OS void stream_lm_head(
    uint32_t bank, uint32_t addr, uint32_t n_pages, uint32_t& wr, uint32_t base, uint32_t end) {
    constexpr uint32_t PB = PTILES * TBYTES;
    constexpr uint32_t DEPTH = 8u;
    uint32_t issued = 0u, in_flight = 0u, islot = 0u, dslot = 0u;
    while (issued < n_pages || in_flight > 0u) {
        WAYPOINT("NLMS");
        if (in_flight > 0u && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + dslot)) {
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
            cb_push_back(CB, PTILES);
            dslot = (dslot + 1u) & (DEPTH - 1u);
            --in_flight;
        }
        if (issued < n_pages && in_flight < DEPTH && cb_free(CB) >= PTILES * (in_flight + 1u)) {
            noc_async_read_set_trid(1u + islot);
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, addr + issued * PB), wr, PB);
            wr += PB;
            if (wr >= end) {
                wr = base;
            }
            islot = (islot + 1u) & (DEPTH - 1u);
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

    const uint32_t pages8 = rta(DA_PAGES8);
    const uint32_t pages_lm = rta(DA_PAGES_LM);
    if (pages8 == 0u && pages_lm == 0u) {
        return;
    }

    const uint32_t bank = rta(DA_BANK);
    const uint32_t off8 = rta(DA_OFF8);
    const uint32_t off_lm = rta(DA_OFF_LM);

    // Wait for BRISC boot barrier (sem 3) — DS_CTRL has ALREADY been multicast before sem 3!
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)), 1);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    const uint32_t max_steps = ds_ptr(DS_CTRL)[5];
    const uint32_t mode = ds_ptr(DS_CTRL)[6];
    const bool do_init_lm = (mode & MODE_INIT_LMHEAD) != 0u;
    const bool do_loop_lm = (mode & MODE_LOOP_LMHEAD) != 0u;
    const uint32_t n_decode_max = do_init_lm ? (max_steps > 0u ? max_steps - 1u : 0u) : max_steps;

    constexpr uint32_t PB8 = DPAGE_T * T8;      // 16 * 1088 = 17,408 B
    constexpr uint32_t PB16 = LM_PAGE_T * T16;  // 8 * 2048 = 16,384 B
    constexpr uint32_t DEPTH = 8u;

    const uint32_t base8 = cbase(CB_W8);
    const uint32_t end8 = base8 + W8_RING_PAGES * PB8;
    uint32_t wr8 = base8;

    const uint32_t base16 = cbase(CB_W16);
    const uint32_t end16 = base16 + W16_RING_PAGES * PB16;
    uint32_t wr16 = base16;
    const uint32_t wlm_addr = cra(DC_WLM) + off_lm;

    uint32_t tok_seq = 0u;

    auto run_lm_stream = [&]() {
        if (pages_lm == 0u) {
            return;
        }
        if constexpr (LM_USE_BFP8) {
            stream_lm_head<CB_W8, DPAGE_T, T8>(bank, wlm_addr, pages_lm, wr8, base8, end8);
        } else {
            stream_lm_head<CB_W16, LM_PAGE_T, T16>(bank, wlm_addr, pages_lm, wr16, base16, end16);
        }
    };

    // Optional initial 257k lm_head on PREFIX out_hidden -> tok_0
    if (do_init_lm) {
        run_lm_stream();
        ++tok_seq;
        DWAIT_GE(DS_TOK_FLG, tok_seq, "NTOK0");
        if (ds_ptr(DS_TOK_MSG)[1] != 0u) {
            noc_async_full_barrier();
            return;
        }
    }

    const uint32_t total_pages8 = N_LAYERS * pages8;
    for (uint32_t s = 0u; s < n_decode_max; ++s) {
        // 1. Continuous depth-8 trid streaming across ALL 18 layers (ZERO phase/layer drains!)
        uint32_t layer = 0u, lpg = 0u;
        uint32_t arena_addr = cra(DC_W8 + 0u) + off8;
        uint32_t issued = 0u, in_flight = 0u, islot = 0u, dslot = 0u;
        while (issued < total_pages8 || in_flight > 0u) {
            WAYPOINT("NW8S");
            if (in_flight > 0u && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + dslot)) {
                invalidate_l1_cache();
                asm volatile("" ::: "memory");
                cb_push_back(CB_W8, DPAGE_T);
                dslot = (dslot + 1u) & (DEPTH - 1u);
                --in_flight;
            }
            if (issued < total_pages8 && in_flight < DEPTH && cb_free(CB_W8) >= DPAGE_T * (in_flight + 1u)) {
                noc_async_read_set_trid(1u + islot);
                noc_async_read(get_noc_addr_from_bank_id<true>(bank, arena_addr + lpg * PB8), wr8, PB8);
                wr8 += PB8;
                if (wr8 >= end8) {
                    wr8 = base8;
                }
                islot = (islot + 1u) & (DEPTH - 1u);
                ++issued;
                ++in_flight;
                ++lpg;
                if (lpg == pages8) {
                    lpg = 0u;
                    ++layer;
                    if (layer < N_LAYERS) {
                        arena_addr = cra(DC_W8 + layer) + off8;
                    }
                }
            }
        }
        noc_async_read_set_trid(0);

        // 2. Full 257k on-device lm_head weights (overlapped with Layer 17 Down/Reduce!) + EOS check
        if (do_loop_lm) {
            run_lm_stream();
            ++tok_seq;
            DWAIT_GE(DS_TOK_FLG, tok_seq, "NTOKS");
            if (ds_ptr(DS_TOK_MSG)[1] != 0u) {
                break;
            }
        }
    }

    noc_async_read_set_trid(0);
    noc_async_full_barrier();
}
