// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (EO1_DENOISE_LOOP) NCRISC (NoC 0):
//   - Continuous depth-4 trid 8-bank bfp8 weight streaming directly from the SHARED 36L Stage 2 arena wl[0..35]!
//   - Streams seamlessly across w_time_out + 36 layers x (QKV, O, GU, DOWN) x N Euler steps with ZERO stalls!
#include "api/dataflow/dataflow_api.h"
#include "ed_defs.hpp"

using namespace eo1;
using namespace ed;

namespace {

constexpr uint32_t OFF_O = get_compile_time_arg_val(CT_OFF_O);
constexpr uint32_t OFF_GU = get_compile_time_arg_val(CT_OFF_GU);
constexpr uint32_t OFF_DOWN = get_compile_time_arg_val(CT_OFF_DOWN);

struct StreamRing {
    uint32_t base = 0, end = 0, wr = 0;
    uint32_t in_flight = 0, issue_slot = 0, done_slot = 0;
    static constexpr uint32_t DEPTH = 4;

    void init() {
        base = cbase(CB_W8);
        end = base + cbytes(CB_W8);
        wr = base;
    }

    FORCE_INLINE void pump_complete() {
        while (in_flight > 0 && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + done_slot)) {
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
            cb_push_back(CB_W8, PAGE_TILES);
            done_slot = (done_slot + 1 == DEPTH) ? 0 : done_slot + 1;
            --in_flight;
        }
    }

    FORCE_INLINE void issue_page(uint32_t bank, uint32_t dram_addr) {
        while (in_flight >= DEPTH || cb_free(CB_W8) < PAGE_TILES * (in_flight + 1)) {
            pump_complete();
        }
        noc_async_read_set_trid(1 + issue_slot);
        noc_async_read(get_noc_addr_from_bank_id<true>(bank, dram_addr), wr, PAGE_BYTES);
        wr += PAGE_BYTES;
        if (wr >= end) wr = base;
        issue_slot = (issue_slot + 1 == DEPTH) ? 0 : issue_slot + 1;
        ++in_flight;
        pump_complete();
    }

    void drain() {
        while (in_flight > 0) pump_complete();
        noc_async_read_set_trid(0);
    }
};

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    // Wait for BRISC boot barrier (guarantees CB_CTRL [num_steps, dt_bits] has landed on all cores!)
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    const uint32_t role = rta(A_ROLE);
    if ((role & R_ALL88) == 0) return;

    const uint32_t x = rta(A_X);
    const uint32_t y = rta(A_Y);
    const bool is_owner = (role & R_OWNER) != 0;
    const bool is_qkv = (role & R_QKV) != 0;
    const uint32_t num_steps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_CTRL))[0];

    const bool is_west = (x < EAST_X);
    const uint32_t lx = is_west ? x : (x - EAST_X);
    constexpr uint32_t BANKS[8] = {
        get_compile_time_arg_val(CT_B0 + 0), get_compile_time_arg_val(CT_B0 + 1),
        get_compile_time_arg_val(CT_B0 + 2), get_compile_time_arg_val(CT_B0 + 3),
        get_compile_time_arg_val(CT_B4 + 0), get_compile_time_arg_val(CT_B4 + 1),
        get_compile_time_arg_val(CT_B4 + 2), get_compile_time_arg_val(CT_B4 + 3),
    };
    const uint32_t b_base = is_west ? 0u : 4u;

    const uint32_t sl0_qkv  = col_slot0(L_NQKV_Q, 4, x);
    const uint32_t sl0_o    = col_slot0(L_DP, 2, x);
    const uint32_t sl0_gu   = col_slot0(L_GU_Q, 4, x);
    const uint32_t sl0_down = col_slot0(L_DP, 11, x);

    const uint32_t np_gu = split_we_n(L_GU_Q, x);
    const uint32_t q0_gu = split_col_0(np_gu, y);
    const uint32_t qn_gu = split_col_n(np_gu, y);
    const uint32_t w_tout_addr = cra(C_WTIME_OUT);

    StreamRing ring;
    ring.init();

    for (uint32_t s = 0; s < num_steps; ++s) {
        // Phase 0: w_time_out (2 pages on R_OWNER)
        if (is_owner) {
            for (uint32_t q = 0; q < 2; ++q) {
                const uint32_t j = y * 2 + q;
                ring.issue_page(BANKS[b_base + ((lx + j) & 3u)], w_tout_addr + (sl0_o + (j >> 2)) * PAGE_BYTES);
            }
        }
        // Phase 1: 36 shared Qwen2.5-VL-3B layers
        for (uint32_t l = 0; l < L_DEPTH; ++l) {
            const uint32_t waddr = cra(C_WL0 + l);
            if (is_qkv) {
                for (uint32_t q = 0; q < 4; ++q) {
                    const uint32_t j = y * 4 + q;
                    ring.issue_page(BANKS[b_base + ((lx + j) & 3u)], waddr + (sl0_qkv + (j >> 2)) * PAGE_BYTES);
                }
            }
            if (is_owner) {
                for (uint32_t q = 0; q < 2; ++q) {
                    const uint32_t j = y * 2 + q;
                    ring.issue_page(BANKS[b_base + ((lx + j) & 3u)], waddr + OFF_O + (sl0_o + (j >> 2)) * PAGE_BYTES);
                }
            }
            for (uint32_t qi = 0; qi < qn_gu; ++qi) {
                const uint32_t j0 = (q0_gu + qi) * 4;
                for (uint32_t q = 0; q < 4; ++q) {
                    const uint32_t j = j0 + q;
                    ring.issue_page(BANKS[b_base + ((lx + j) & 3u)], waddr + OFF_GU + (sl0_gu + (j >> 2)) * PAGE_BYTES);
                }
            }
            if (is_owner) {
                for (uint32_t q = 0; q < 11; ++q) {
                    const uint32_t j = y * 11 + q;
                    ring.issue_page(BANKS[b_base + ((lx + j) & 3u)], waddr + OFF_DOWN + (sl0_down + (j >> 2)) * PAGE_BYTES);
                }
            }
        }
    }
    ring.drain();
}
