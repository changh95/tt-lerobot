// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// pi0_fast Stage 3 (FAST_DECODE) v3, NCRISC (NoC 0):
//   - 1-column-per-DRAM-bank continuous depth-8 trid streaming across ALL 18 layers (~460 GB/s!)
//   - Plus on-device bf16 lm_head streaming (CB_W16) overlapped with Layer 17 Down/Reduce
//   - Supports multi-token persistent loop with clean early EOS exit (ZERO stale CB tiles!)
#include "dec_dm.hpp"

using namespace dec;

namespace {

DEC_OS void stream_lm_head(uint32_t bank, uint32_t addr, uint32_t n_pages, uint32_t& wr16, uint32_t base16, uint32_t end16) {
    constexpr uint32_t PB16 = LM_PAGE_T * T16;  // 8 * 2048 = 16,384 B (exact 16KB NoC burst!)
    constexpr uint32_t D16 = 2u;
    uint32_t issued = 0u, in_flight = 0u, islot = 0u, dslot = 0u;
    while (issued < n_pages || in_flight > 0u) {
        if (in_flight > 0u && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 9u + dslot)) {
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
            cb_push_back(CB_W16, LM_PAGE_T);
            dslot ^= 1u;
            --in_flight;
        }
        if (issued < n_pages && in_flight < D16 && cb_free(CB_W16) >= LM_PAGE_T * (in_flight + 1u)) {
            noc_async_read_set_trid(9u + islot);
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, addr + issued * PB16), wr16, PB16);
            wr16 += PB16;
            if (wr16 >= end16) {
                wr16 = base16;
            }
            islot ^= 1u;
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
    const uint32_t pages16 = rta(DA_PAGES16);
    if (pages8 == 0u && pages16 == 0u) {
        return;
    }

    const uint32_t bank = rta(DA_BANK);
    const uint32_t off8 = rta(DA_OFF8);
    const uint32_t off16 = rta(DA_OFF16);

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
    const uint32_t wlm_addr = cra(DC_WLM) + off16;

    uint32_t tok_seq = 0u;

    // Optional initial lm_head on PREFIX out_hidden -> tok_0
    if (do_init_lm) {
        if (pages16 > 0u) {
            stream_lm_head(bank, wlm_addr, pages16, wr16, base16, end16);
        }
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

        // 2. On-device lm_head weights (overlapped with Layer 17 Down/Reduce!) + EOS check
        if (do_loop_lm) {
            if (pages16 > 0u) {
                stream_lm_head(bank, wlm_addr, pages16, wr16, base16, end16);
            }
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
