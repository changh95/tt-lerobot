// SPDX-License-Identifier: Apache-2.0
// Standalone Fabric AllReduce Microbenchmark: BRISC (NoC-1)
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

constexpr uint32_t NCORES = NCOL * 10u;
constexpr uint32_t HUB_X = NCOL - 1u;
constexpr uint32_t HUB_Y = 9u;
constexpr uint32_t T16 = 2048;
constexpr uint32_t MAX_OWN = 14;
constexpr uint32_t CB_ARENA = 0;
constexpr uint32_t CB_SYNC = 1;
constexpr uint32_t CB_OUT = 3;
constexpr uint32_t STRIDE = 16;

constexpr uint32_t S_NCDONE = 0;
constexpr uint32_t S_AR_PROD = 1;
constexpr uint32_t S_AR_CONS = 2;
constexpr uint32_t S_AR_GO = 3;
constexpr uint32_t S_LOAD_DONE = 4;
constexpr uint32_t S_MARR = 5;
constexpr uint32_t S_MGO = 6;
constexpr uint32_t S_SRC_MGO = 7;
constexpr uint32_t S_AR_DONE = 8;
constexpr uint32_t S_SRC_ARGO = 9;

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
    while (s_read(w) < v) {
    }
}
FORCE_INLINE uint64_t mcast_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    return NOC_MULTICAST_ADDR(
        DYNAMIC_NOC_X(1, x1), DYNAMIC_NOC_Y(1, y1), DYNAMIC_NOC_X(1, x0), DYNAMIC_NOC_Y(1, y0), addr);
}
FORCE_INLINE void mcast_flag(
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t ndst, uint32_t src_w, uint32_t flg_w, uint32_t val) {
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(x0, y0, x1, y1, s_addr(flg_w)), ndst);
    noc_async_writes_flushed();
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
    const uint32_t hubx = get_arg_val<uint32_t>(2);
    const uint32_t huby = get_arg_val<uint32_t>(3);
    const uint32_t gx0 = get_arg_val<uint32_t>(4);
    const uint32_t gy0 = get_arg_val<uint32_t>(5);
    const uint32_t gx1 = get_arg_val<uint32_t>(6);
    const uint32_t gy1 = get_arg_val<uint32_t>(7);
    uint32_t nocy[10];
    for (uint32_t i = 0; i < 10; ++i) nocy[i] = get_arg_val<uint32_t>(8 + i);
    const uint32_t cnt_base = get_arg_val<uint32_t>(18);
    const uint32_t peer_cnt_x = get_arg_val<uint32_t>(19);
    const uint32_t peer_cnt_y = get_arg_val<uint32_t>(20);
    // Fabric connection RT args start at index 21 on sender cores!

    const uint32_t out_dram_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t prof_dram_addr = get_common_arg_val<uint32_t>(2);
    uint32_t nocx[12];
    for (uint32_t i = 0; i < NCOL; ++i) nocx[i] = get_common_arg_val<uint32_t>(3 + i);
    uint32_t all_east_x[4] = {};
    for (uint32_t c = 0; c < TP_SIZE; ++c) all_east_x[c] = get_common_arg_val<uint32_t>(3 + NCOL + c);

    const bool is_hub = (x == HUB_X && y == HUB_Y);
    const uint32_t n_senders = (TP_SIZE == 2) ? 2u : 4u;
    const bool is_sender = (y == 9u && x < n_senders);

    // Boot barrier
    for (uint32_t w = 0; w < 16; ++w) *s_ptr(w) = 0;
    const uint32_t sem_arr = get_semaphore(0), sem_go = get_semaphore(1);
    noc_semaphore_inc(get_noc_addr(hubx, huby, sem_arr), 1);
    if (is_hub) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr), NCORES);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go) = 1;
        noc_semaphore_set_multicast(sem_go, mcast_addr(gx0, gy0, gx1, gy1, sem_go), NCORES - 1);
        noc_async_writes_flushed();
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go), 1);

    const uint32_t A = cbase(CB_ARENA);
    constexpr uint32_t BUF0_OFF = 65536u;
    constexpr uint32_t BUF1_OFF = 196608u;
    constexpr uint32_t OUT_OFF = 327680u;
    constexpr uint32_t SLOT_BYTES = MAX_OWN * T16;

    fabric_tp::ArBriscState ar_st;
    if (is_sender) {
        fabric_tp::ar_brisc_open(
            ar_st, TP_SIZE, MY_COORD, x, N_PAIRS, NCOL, all_east_x, cnt_base, peer_cnt_x, peer_cnt_y, 21u);
    }

    // Wait for local DRAM load to complete on every core
    wait_ge(S_LOAD_DONE, 1u);
    uint32_t mgen = 0;
    auto mbar = [&]() {
        const uint32_t g = ++mgen;
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hubx, huby, s_addr(S_MARR)), 1);
        if (is_hub) {
            wait_ge(S_MARR, NCORES * g);
            *s_ptr(S_MGO) = g;
            mcast_flag(gx0, gy0, gx1, gy1, NCORES - 1, S_SRC_MGO, S_MGO, g);
        }
        wait_ge(S_MGO, g);
    };

    // Initial barrier + wait for peer boot HELLO so timing measures pure AllReduce!
    mbar();
    if (is_sender) {
        fabric_tp::ar_brisc_wait_hello(ar_st);
    }
    mbar();

    uint32_t t0 = 0, t1 = 0;
    if (is_hub) {
        t0 = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
    }

    for (uint32_t rep = 0; rep < N_REPS; ++rep) {
        *s_ptr(S_LOAD_DONE) = rep + 2u;
        const uint32_t buf_off = (rep & 1u) ? BUF1_OFF : BUF0_OFF;
        if (is_sender) {
            fabric_tp::ar_brisc_send_and_wait(
                ar_st,
                N_ROWS,
                A + buf_off + MY_COORD * SLOT_BYTES,
                A,
                nocx,
                nocy,
                s_ptr(S_AR_PROD),
                s_ptr(S_AR_CONS));
            noc_semaphore_inc(get_noc_addr(hubx, huby, s_addr(S_AR_DONE)), 1);
        }
        if (is_hub) {
            wait_ge(S_AR_DONE, n_senders * (rep + 1u));
            *s_ptr(S_AR_GO) = rep + 1u;
            mcast_flag(gx0, gy0, gx1, gy1, NCORES - 1, S_SRC_ARGO, S_AR_GO, rep + 1u);
        }
        wait_ge(S_AR_GO, rep + 1u);
    }

    if (is_hub) {
        t1 = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
        volatile tt_l1_ptr uint32_t* pf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(A + 360000u);
        pf[0] = t0;
        pf[1] = t1;
        pf[2] = t1 - t0;
        pf[3] = N_REPS;
        asm volatile("fence" ::: "memory");
        noc_async_write_page(0, TensorAccessor(acc_dram, prof_dram_addr, 64), A + 360000u, 16);
        noc_async_write_barrier();
    }

    if (y < N_ROWS) {
        const uint32_t np = split_we_n(N_PAIRS, x);
        const uint32_t p0 = split_we_0(N_PAIRS, x);
        const uint32_t n_own = 2u * np;
        const uint32_t c0 = 2u * p0;
        const uint32_t d_t = 2u * N_PAIRS;
        cb_point(CB_OUT, A + OUT_OFF, n_own, T16);
        cb_wait_front(CB_OUT, n_own);
        const auto acc = TensorAccessor(acc_dram, out_dram_addr, T16);
        for (uint32_t t = 0; t < n_own; ++t) {
            noc_async_write_page(y * d_t + c0 + t, acc, A + OUT_OFF + t * T16);
        }
        noc_async_write_barrier();
        cb_pop_front(CB_OUT, n_own);
    }

    if (is_sender) {
        fabric_tp::ar_brisc_close(ar_st);
    }
    wait_ge(S_NCDONE, 1u);
    noc_async_full_barrier();
}
