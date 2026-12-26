// SPDX-License-Identifier: Apache-2.0
// Standalone Fabric AllReduce Microbenchmark: TRISC (sums p[0] + p[1] (+ ...) in fp32 DST -> bf16 CB_OUT!)
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"

namespace {

constexpr uint32_t NCOL = get_compile_time_arg_val(0);
constexpr uint32_t N_ROWS = get_compile_time_arg_val(1);
constexpr uint32_t TP_SIZE = get_compile_time_arg_val(2);
constexpr uint32_t MY_EAST_X = get_compile_time_arg_val(4);
constexpr uint32_t N_PAIRS = get_compile_time_arg_val(5);
constexpr uint32_t N_REPS = get_compile_time_arg_val(6);

constexpr uint32_t T16 = 2048;
constexpr uint32_t MAX_OWN = 14;
constexpr uint32_t CB_ARENA = 0;
constexpr uint32_t CB_IN = 2;
constexpr uint32_t CB_OUT = 3;

#if defined(TRISC_MATH)
FORCE_INLINE void cb_point(uint32_t, uint32_t, uint32_t, uint32_t) {}
FORCE_INLINE uint32_t cbase(uint32_t) { return 0; }
#else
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
FORCE_INLINE uint32_t cbase(uint32_t cb) {
    const auto& iface = get_local_cb_interface(cb);
    return (iface.fifo_limit - iface.fifo_size) << cb_addr_shift;
}
#endif

FORCE_INLINE uint32_t split_we_n(uint32_t total, uint32_t x) {
    const uint32_t half = total >> 1;
    if (x < MY_EAST_X) {
        return half / MY_EAST_X + (x < (half % MY_EAST_X) ? 1u : 0u);
    }
    const uint32_t ne = NCOL - MY_EAST_X;
    const uint32_t lx = x - MY_EAST_X;
    return half / ne + (lx < (half % ne) ? 1u : 0u);
}

ALWI void add_acc_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::NONE, MathFidelity::LoFi>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void add_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWADD, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}

}  // namespace

void kernel_main() {
    const uint32_t x = get_arg_val<uint32_t>(0);
    const uint32_t y = get_arg_val<uint32_t>(1);
    if (y >= N_ROWS) {
        return;
    }
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN, CB_IN, CB_OUT);
    const uint32_t A = cbase(CB_ARENA);
    constexpr uint32_t BUF0_OFF = 65536u;
    constexpr uint32_t BUF1_OFF = 196608u;
    constexpr uint32_t OUT_OFF = 327680u;
    const uint32_t buf_off = ((N_REPS - 1u) & 1u) ? BUF1_OFF : BUF0_OFF;
    const uint32_t n_own = 2u * split_we_n(N_PAIRS, x);

    cb_point(CB_IN, A + buf_off, TP_SIZE * MAX_OWN, T16);
    cb_point(CB_OUT, A + OUT_OFF, n_own, T16);
    cb_wait_front(CB_IN, TP_SIZE * MAX_OWN);
    cb_reserve_back(CB_OUT, n_own);

    add_acc_init(CB_IN, CB_IN);
    for (uint32_t t0 = 0; t0 < n_own; t0 += 8) {
        const uint32_t nb = (n_own - t0 < 8) ? (n_own - t0) : 8u;
        tile_regs_acquire();
        for (uint32_t j = 0; j < nb; ++j) {
            add_acc(CB_IN, CB_IN, 0 * MAX_OWN + t0 + j, 1 * MAX_OWN + t0 + j, j);
            if constexpr (TP_SIZE == 4) {
                add_acc(CB_IN, CB_IN, 2 * MAX_OWN + t0 + j, 3 * MAX_OWN + t0 + j, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT);
        for (uint32_t j = 0; j < nb; ++j) {
            pack_tile<true>(j, CB_OUT, t0 + j);
        }
        tile_regs_release();
    }
    cb_push_back(CB_OUT, n_own);
    cb_pop_front(CB_IN, TP_SIZE * MAX_OWN);
}
