// SPDX-License-Identifier: Apache-2.0
// Standalone Fabric AllReduce Microbenchmark: NCRISC (NoC-0)
//   - Compute cores (y < N_ROWS): load input bf16 partial from DRAM into L1 slot `my_coord`
//   - Row-9 sender cores (y == 9, x < N_SENDERS): run `ar_ncrisc_gather` for N_REPS AllReduces!
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "fabric_tp.hpp"

namespace {

constexpr uint32_t NCOL = get_compile_time_arg_val(0);
constexpr uint32_t N_ROWS = get_compile_time_arg_val(1);
constexpr uint32_t TP_SIZE = get_compile_time_arg_val(2);
constexpr uint32_t MY_COORD = get_compile_time_arg_val(3);
constexpr uint32_t MY_EAST_X = get_compile_time_arg_val(4);
constexpr uint32_t N_PAIRS = get_compile_time_arg_val(5);
constexpr uint32_t N_REPS = get_compile_time_arg_val(6);
constexpr auto acc_dram = TensorAccessorArgs<7>();

constexpr uint32_t T16 = 2048;
constexpr uint32_t MAX_OWN = 14;  // max tiles per col for N_PAIRS=64, NCOL=11, east_x in {5,6}
constexpr uint32_t CB_ARENA = 0;
constexpr uint32_t CB_SYNC = 1;
constexpr uint32_t CB_IN = 2;     // re-pointed to A + ar_base(slot) for TRISC
constexpr uint32_t CB_OUT = 3;    // re-pointed to A + out_off for TRISC
constexpr uint32_t STRIDE = 16;

constexpr uint32_t S_NCDONE = 0;
constexpr uint32_t S_AR_PROD = 1;
constexpr uint32_t S_AR_CONS = 2;
constexpr uint32_t S_AR_GO = 3;
constexpr uint32_t S_LOAD_DONE = 4;

FORCE_INLINE uint32_t cbase(uint32_t cb) {
    const auto& iface = get_local_cb_interface(cb);
    return (iface.fifo_limit - iface.fifo_size) << cb_addr_shift;
}
FORCE_INLINE void cb_point(uint32_t cb, uint32_t addr, uint32_t pages, uint32_t page_bytes) {
    LocalCBInterface& i = get_local_cb_interface(cb);
    const uint32_t a = addr >> cb_addr_shift;
    const uint32_t sz = (pages * page_bytes) >> cb_addr_shift;
    i.fifo_size = sz;
    i.fifo_limit = a + sz;
    i.fifo_rd_ptr = a;
    i.fifo_wr_ptr = a;
    i.fifo_num_pages = pages;
    i.fifo_page_size = page_bytes >> cb_addr_shift;
    i.fifo_wr_tile_ptr = 0;
}
FORCE_INLINE volatile tt_l1_ptr uint32_t* s_ptr(uint32_t w) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC) + w * STRIDE);
}
FORCE_INLINE uint32_t s_read(uint32_t w) {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    return *s_ptr(w);
}
FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    while (s_read(w) < v) {
    }
}

FORCE_INLINE uint32_t split_we_n(uint32_t total, uint32_t x) {
    const uint32_t half = total >> 1;
    if (x < MY_EAST_X) {
        return half / MY_EAST_X + (x < (half % MY_EAST_X) ? 1u : 0u);
    }
    const uint32_t ne = NCOL - MY_EAST_X;
    const uint32_t lx = x - MY_EAST_X;
    return half / ne + (lx < (half % ne) ? 1u : 0u);
}
FORCE_INLINE uint32_t split_we_0(uint32_t total, uint32_t x) {
    const uint32_t half = total >> 1;
    if (x < MY_EAST_X) {
        return x * (half / MY_EAST_X) + (x < (half % MY_EAST_X) ? x : (half % MY_EAST_X));
    }
    const uint32_t ne = NCOL - MY_EAST_X;
    const uint32_t lx = x - MY_EAST_X;
    return half + lx * (half / ne) + (lx < (half % ne) ? lx : (half % ne));
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    const uint32_t x = get_arg_val<uint32_t>(0);
    const uint32_t y = get_arg_val<uint32_t>(1);
    const uint32_t n_senders = (TP_SIZE == 2) ? 2u : 4u;
    const bool is_sender = (y == 9u && x < n_senders);

    // Wait for BRISC boot barrier (semaphore 1)
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    const uint32_t A = cbase(CB_ARENA);
    // Layout inside CB_ARENA (256 KB):
    //   0 .. 33,280: Row-9 sender 8-slot staging ring (32 KB) + 512 B headers
    //   65,536 .. 122,880: AR ping-pong buffer 0 [TP_SIZE * MAX_OWN * T16] (56 KB for TP=2, 112 KB for TP=4)
    //   196,608 .. 253,952: AR ping-pong buffer 1 [TP_SIZE * MAX_OWN * T16]
    //   327,680 .. 356,352: reduced output tiles [MAX_OWN * T16] (28 KB)
    constexpr uint32_t BUF0_OFF = 65536u;
    constexpr uint32_t BUF1_OFF = 196608u;
    constexpr uint32_t OUT_OFF = 327680u;
    constexpr uint32_t SLOT_BYTES = MAX_OWN * T16;

    const uint32_t in_dram_addr = get_common_arg_val<uint32_t>(0);
    uint32_t nocx[12], nocy[10];
    for (uint32_t i = 0; i < NCOL; ++i) nocx[i] = get_common_arg_val<uint32_t>(3 + i);
    for (uint32_t i = 0; i < 10; ++i) nocy[i] = get_arg_val<uint32_t>(8 + i);

    if (y < N_ROWS) {
        const uint32_t np = split_we_n(N_PAIRS, x);
        const uint32_t p0 = split_we_0(N_PAIRS, x);
        const uint32_t n_own = 2u * np;
        const uint32_t c0 = 2u * p0;
        const uint32_t d_t = 2u * N_PAIRS;
        const auto acc = TensorAccessor(acc_dram, in_dram_addr, T16);
        const uint32_t dst0 = A + BUF0_OFF + MY_COORD * SLOT_BYTES;
        const uint32_t dst1 = A + BUF1_OFF + MY_COORD * SLOT_BYTES;
        for (uint32_t t = 0; t < n_own; ++t) {
            noc_async_read_page(y * d_t + c0 + t, acc, dst0 + t * T16);
        }
        noc_async_read_barrier();
        // Copy same initial partial to buf1 so both ping-pong slots hold identical test inputs across N_REPS!
        noc_async_write(dst0, get_noc_addr(dst1), n_own * T16);
        noc_async_write_barrier();
    }
    *s_ptr(S_LOAD_DONE) = 1u;

    fabric_tp::ArNcriscState ar_st;
    if (is_sender) {
        fabric_tp::ar_ncrisc_init(ar_st, TP_SIZE, MY_COORD, x, N_PAIRS, NCOL, MY_EAST_X);
    }

    for (uint32_t rep = 0; rep < N_REPS; ++rep) {
        // Wait for BRISC pre-AR mbar (S_LOAD_DONE >= rep + 2)
        wait_ge(S_LOAD_DONE, rep + 2u);
        const uint32_t buf_off = (rep & 1u) ? BUF1_OFF : BUF0_OFF;
        if (is_sender) {
            fabric_tp::ar_ncrisc_gather(
                ar_st,
                N_ROWS,
                A + buf_off + MY_COORD * SLOT_BYTES,
                A,
                nocx,
                nocy,
                s_ptr(S_AR_PROD),
                s_ptr(S_AR_CONS));
        }
        // Wait for AllReduce done broadcast from HUB!
        wait_ge(S_AR_GO, rep + 1u);
        // On last rep, wake TRISC to sum p[0] + p[1] (+ ...) -> CB_OUT!
        if (rep + 1u == N_REPS && y < N_ROWS) {
            cb_point(CB_IN, A + buf_off, TP_SIZE * MAX_OWN, T16);
            cb_push_back(CB_IN, TP_SIZE * MAX_OWN);
        }
    }
    *s_ptr(S_NCDONE) = 1u;
    noc_async_full_barrier();
}
