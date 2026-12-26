// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (LBV2_EXPERT) NCRISC (NoC 0):
//   Continuous depth-8 trid 8-bank bfp8 weight streamer with DYNAMIC ACTIVE-EXPERT SKIPPING!
//   Per step s, layer l:
//     1. Immediately prefetches static QKV (6 pages) + O_proj (6 pages for g<8) from C_WATTN (bank = c)
//     2. Waits for local BRISC's S_MOE_RDY (active expert IDs for this group g)
//     3. Streams ONLY the 0..3 assigned active experts (18 pages/routed from C_WMOE[l], 27 pages/shared from C_WSH[l])!
#include "api/dataflow/dataflow_api.h"
#include "le_defs.hpp"

using namespace lbv2;
using namespace le;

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

struct DynWeightRing {
    uint32_t base = 0, end = 0, wr = 0;
    uint32_t bank = 0;
    uint32_t in_flight = 0, islot = 0, dslot = 0;
    uint32_t free_tiles = 0;

    void init(uint32_t bank_) {
        base = cbase(CB_W8);
        end = base + W_RING_PAGES * WP_BYTES;
        wr = base;
        bank = bank_;
        in_flight = 0;
        islot = 0;
        dslot = 0;
        free_tiles = W_RING_TILES;
    }

    FORCE_INLINE void try_complete() {
        if (in_flight == 0) return;
        if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + dslot)) return;
        invalidate_l1_cache();
        asm volatile("" ::: "memory");
        cb_push_back(CB_W8, WP_TILES);
        free_tiles = (free_tiles >= WP_TILES) ? (free_tiles - WP_TILES) : 0u;
        dslot = (dslot + 1) & (W_TRID_DEPTH - 1);
        --in_flight;
    }

    void stream_contig(uint32_t dram_base, uint32_t byte_off, uint32_t n_pages) {
        uint32_t issued = 0;
        while (issued < n_pages) {
            try_complete();
            if (in_flight < W_TRID_DEPTH) {
                const uint32_t need = WP_TILES * (in_flight + 1);
                if (free_tiles < need) {
                    free_tiles = cb_free(CB_W8);
                }
                if (free_tiles >= need) {
                    noc_async_read_set_trid(1 + islot);
                    noc_async_read(
                        get_noc_addr_from_bank_id<true>(bank, dram_base + byte_off + issued * WP_BYTES),
                        wr,
                        WP_BYTES);
                    wr += WP_BYTES;
                    if (wr >= end) wr = base;
                    islot = (islot + 1) & (W_TRID_DEPTH - 1);
                    ++issued;
                    ++in_flight;
                }
            }
        }
    }

    void drain_one_or_wait_moe(uint32_t target_sl) {
        while (s_read(S_MOE_RDY) < target_sl) {
            try_complete();
        }
    }

    void flush_all() {
        while (in_flight > 0) {
            try_complete();
        }
        noc_async_read_set_trid(0);
    }
};

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    const uint32_t wid = rta(R_WID);
    const uint32_t attn_off = rta(R_ATTN_OFF);

    // Wait for BRISC to clear CB_SYNC
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    // Read 64B runtime ctrl buffer [num_steps, dt_bits]
    const uint32_t ctrl_l1 = cbase(CB_SYNC) + CTRL_SYNC_OFF;
    noc_async_read_page(0, dram(C_CTRL, CTRL_BYTES), ctrl_l1);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t num_steps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_l1)[0];

    *s_ptr(S_BOOT) = 1;
    asm volatile("fence" ::: "memory");

    if (wid >= 96) {
        return;
    }

    const uint32_t g = wid >> 3;
    const uint32_t c = wid & 7u;
    const uint32_t attn_pages_per_l = (g < 8) ? (PAGES_QKV + PAGES_O) : PAGES_QKV;
    const uint32_t wattn_base = cra(C_WATTN);

    DynWeightRing ring;
    ring.init(c);

    for (uint32_t s = 0; s < num_steps; ++s) {
        for (uint32_t l = 0; l < E_L; ++l) {
            const uint32_t sl = s * E_L + l;

            // 1. Stream static QKV (+ O_proj for g<8) immediately (overlapped with previous MoE / K_IN!)
            ring.stream_contig(wattn_base, attn_off + l * attn_pages_per_l * WP_BYTES, attn_pages_per_l);

            // 2. Wait for local BRISC to publish this layer's active MoE expert IDs (while completing in-flight reads!)
            ring.drain_one_or_wait_moe(sl + 1);
            const uint32_t n_my = s_read(S_MOE_N);
            uint32_t exps[3];
            for (uint32_t m = 0; m < n_my; ++m) {
                exps[m] = s_read(S_MOE_E0 + m);
            }

            // 3. Stream ONLY the assigned active experts (skipping inactive experts completely!)
            const uint32_t wmoe_l = cra(C_WMOE0 + l);
            const uint32_t wsh_l = cra(C_WSH0 + l);
            for (uint32_t m = 0; m < n_my; ++m) {
                const uint32_t e = exps[m];
                if (e == EXP_SHARED) {
                    ring.stream_contig(wsh_l, 0, PAGES_SH_EXP);
                } else {
                    ring.stream_contig(wmoe_l, e * PAGES_MOE_EXP * WP_BYTES, PAGES_MOE_EXP);
                }
            }
        }
    }
    ring.flush_all();
}
