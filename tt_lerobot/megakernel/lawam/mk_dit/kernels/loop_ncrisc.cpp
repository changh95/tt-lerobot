// SPDX-License-Identifier: Apache-2.0
//
// LaWAM DIT_LOOP megakernel, NCRISC (NoC 0): per-core direct DRAM weight streamer across runtime C_NSTEPS Euler steps
// and runtime C_EMBOD embodiment slice. Zero multicast needed — all 64 cores stream independently at peak DRAM BW!
#include "loop_dm.hpp"

using namespace dlx;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC0>();

void stream_pages(uint32_t arena_addr, uint32_t p0, uint32_t np) {
    if (np == 0) return;
    const auto acc = TensorAccessor(acc_dram, arena_addr, PAGE_BYTES);
    for (uint32_t i = 0; i < np; ++i) {
        cb_reserve_back(CB_W, PAGE_TILES);
        noc_async_read_page(p0 + i, acc, get_write_ptr(CB_W));
        noc_async_read_barrier();
        cb_push_back(CB_W, PAGE_TILES);
    }
}

}  // namespace

void kernel_main() {
    wait_go(get_semaphore(1));
    const uint32_t nsteps = ca(C_NSTEPS);
    const uint32_t embod = ca(C_EMBOD);
    const uint32_t emb_base = embod * ca(C_EMB_STRIDE);
    const uint32_t a_dit = ca(C_ARENA_DIT);
    const uint32_t a_emb = ca(C_ARENA_EMB);

    const uint32_t eenc_p0 = emb_base + rt(A_EENC_P0), eenc_np = rt(A_EENC_NP);
    const uint32_t dit_p0 = rt(A_DIT_P0), dit_np = rt(A_DIT_NP);
    const uint32_t edec_p0 = emb_base + rt(A_EDEC_P0), edec_np = rt(A_EDEC_NP);

    for (uint32_t step = 0; step < nsteps; ++step) {
        stream_pages(a_emb, eenc_p0, eenc_np);
        stream_pages(a_dit, dit_p0, dit_np);
        stream_pages(a_emb, edec_p0, edec_np);
    }
}
