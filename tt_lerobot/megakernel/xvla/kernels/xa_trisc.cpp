// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (XVLA_ACTION_LOOP) TRISC:
//   - 24-Block Pre-LN SoftPromptedTransformer x runtime N Euler steps
//   - ROW_MOP=true + k_steps block matmuls on bfp8 (LoFi/HiFi2) + hoisted Horner GELU
//   - 2-way parallel 2-chunk FlashAttention (single/2-chunk online softmax with VectorMode::C merge)
//   - 4-way parallel tree LayerNorm in exact fp32
#include <cstdint>
#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "xa_defs.hpp"

using namespace xvla;
using namespace xa;

namespace {

constexpr uint32_t MT = get_compile_time_arg_val(CT_MT);
constexpr uint32_t R0 = get_compile_time_arg_val(CT_R0);
constexpr uint32_t R1 = MT - R0;
constexpr uint32_t Q0_R = (MT + 3) / 4;
constexpr uint32_t K_R  = (MT + 2) / 4;
constexpr uint32_t V_R  = (MT + 1) / 4;
constexpr uint32_t Q1_R = MT / 4;
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(CT_EPS);
constexpr uint32_t IN0_PAGES = MT * D_T;

#ifdef XVLA_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(XVLA_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
constexpr MathFidelity EXP_FID =
    (MM_FID == MathFidelity::HiFi2 || MM_FID == MathFidelity::LoFi) ? MathFidelity::LoFi : MM_FID;
#ifdef XVLA_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(XVLA_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif

ALWI void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::xvla_gelu_fast_init)); }
ALWI void fast_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, xvla_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_exp_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::xvla_exp21_fast_init)); }
ALWI void fast_exp(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, xvla_exp21_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::xvla_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, xvla_recip_fast, (DST_ACCUM_MODE), idst, vm));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::xvla_rsqrt_fast_init)); }
ALWI void fast_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, xvla_rsqrt_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}

XVLA_OS void rcfg(uint32_t a, uint32_t b) { reconfig_data_format(a, b); }
XVLA_OS void pack_rcfg(uint32_t cb) { pack_reconfig_data_format(cb); }

template <MathFidelity FID>
ALWI void mm_init_f(uint32_t in0, uint32_t in1, uint32_t transpose = 0) {
    rcfg(in1, in0);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE>(in0, in1, transpose)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose)));
}
template <MathFidelity FID>
ALWI void mm_f(uint32_t in0, uint32_t in1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, t0, t1)));
    MATH((llk_math_matmul<FID, MM_THROTTLE>(dst)));
}

ALWI void add_acc_init(uint32_t a, uint32_t b) {
    rcfg(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::NONE, MathFidelity::LoFi>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void add_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWADD, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}
ALWI void mul_bcast_cols_acc2_init(uint32_t a, uint32_t b) {
    rcfg(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, MathFidelity::HiFi2>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::COL>(a, b)));
}
ALWI void mul_bcast_cols_acc2(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB<BroadcastType::COL>(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::COL, DST_ACCUM_MODE, MathFidelity::HiFi2,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}

XVLA_OS void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
XVLA_OS void fmul(uint32_t a, uint32_t b, uint32_t o) { mul_binary_tile_init(); mul_binary_tile(a, b, o); }
XVLA_OS void fadd(uint32_t a, uint32_t b, uint32_t o) { add_binary_tile_init(); add_binary_tile(a, b, o); }
XVLA_OS void fsub(uint32_t a, uint32_t b, uint32_t o) { sub_binary_tile_init(); sub_binary_tile(a, b, o); }
XVLA_OS void fscale(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); mul_unary_tile(a, bits); }
XVLA_OS void faddc(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); add_unary_tile(a, bits); }
XVLA_OS void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_rcfg(cb);
    pack_tile<true>(dst, cb, idx);
}

// Streaming bf16 bias helper over CB_W16 (PAGE_TILES = 8 tiles/page; NEVER straddles pages!)
// On R_OWN: 8 tiles/layer [b_qkv(0,1), b_o(2), pad(3), b_fc1(4,5), b_fc2(6), pad(7)] -> 1 exact page/layer!
// On R_V:   4 tiles/layer [b_qkv(0,1), b_fc1(2,3)] -> 2 layers/page!
// On R_Q1:  2 tiles/layer [b_fc1(0,1)] -> 4 layers/page!
struct BiasStream {
    uint32_t t = 0;
    ALWI uint32_t get() {
        if (t == 0) cb_wait_front(CB_W16, PAGE_TILES);
        return t;
    }
    ALWI void step(uint32_t n) {
        t += n;
        if (t >= PAGE_TILES) {
            cb_pop_front(CB_W16, PAGE_TILES);
            t = 0;
        }
    }
    ALWI void finish_step() {
        if (t != 0) {
            cb_pop_front(CB_W16, PAGE_TILES);
            t = 0;
        }
    }
};
BiasStream bs;

// Consume 8 pages (64 bfp8 tiles) for ct=2, kt=32 -> compute ALL MT rows in nr<=4 ROW_MOP sub-blocks!
// Wrap-safe across 96-tile (3x32) CB_W8 ring: k=0..15 reads from saved_rd, k=16..31 reads from wrapped rd1!
// When split_q1o=true (R_Q0): rows 0..R0-1 -> out_cb (CB_Q, TRISC-local), rows R0..MT-1 -> CB_Q1O (TRISC->BRISC)!
XVLA_NOINL void mm_k32_ct2_allrows(uint32_t out_cb, bool do_gelu, bool pack_k_dt, bool split_q1o) {
    const uint32_t b0 = bs.get();
    const uint32_t b1 = b0 + 1;
    cb_wait_front(CB_W8, 64);
    if (split_q1o) {
        cb_reserve_back(out_cb, Q0_R * 2);
        cb_reserve_back(CB_Q1O, (MT - Q0_R) * 2);
    } else {
        cb_reserve_back(out_cb, MT * 2);
    }

    for (uint32_t r0 = 0; r0 < MT; r0 += 4) {
        const uint32_t nr = (MT - r0 < 4) ? (MT - r0) : 4u;
        tile_regs_acquire();
        reconfig_data_format_srca(CB_W16);
        copy_init(CB_W16);
        for (uint32_t r = 0; r < nr; ++r) {
            copy_tile(CB_W16, b0, 2 * r + 0);
            copy_tile(CB_W16, b1, 2 * r + 1);
        }
        rcfg(CB_W8, CB_IN0);
        MATH((llk_math_matmul_init<EXP_FID, MM_THROTTLE, true>(CB_IN0, CB_W8, 0, 2, nr)));
        UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W8, 0, 2, nr, D_T)));
        UNPACK(({
            LocalCBInterface& wb = get_local_cb_interface(CB_W8);
            const uint32_t saved_rd = wb.fifo_rd_ptr;
            const uint32_t half_sz = 32 * wb.fifo_page_size;
            const uint32_t rd1 = (saved_rd + half_sz >= wb.fifo_limit)
                                     ? (wb.fifo_limit - wb.fifo_size)
                                     : (saved_rd + half_sz);
            for (uint32_t k = 0; k < 16; ++k) {
                llk_unpack_AB_matmul(CB_IN0, CB_W8, r0 * D_T + k, 2 * k, 2, nr, D_T);
            }
            wb.fifo_rd_ptr = rd1;
            for (uint32_t k = 0; k < 16; ++k) {
                llk_unpack_AB_matmul(CB_IN0, CB_W8, r0 * D_T + 16 + k, 2 * k, 2, nr, D_T);
            }
            wb.fifo_rd_ptr = saved_rd;
        }));
        MATH((llk_math_matmul<EXP_FID, MM_THROTTLE, true>(0, 2, nr, D_T)));
        if (do_gelu) {
            fast_gelu_init();
            for (uint32_t i = 0; i < 2 * nr; ++i) fast_gelu(i);
        }
        tile_regs_commit();
        tile_regs_wait();
        if (split_q1o) {
            for (uint32_t r = 0; r < nr; ++r) {
                const uint32_t gr = r0 + r;
                if (gr < Q0_R) {
                    pack_rcfg(out_cb);
                    pack_tile<true>(2 * r + 0, out_cb, gr * 2 + 0);
                    pack_tile<true>(2 * r + 1, out_cb, gr * 2 + 1);
                } else {
                    pack_rcfg(CB_Q1O);
                    pack_tile<true>(2 * r + 0, CB_Q1O, (gr - Q0_R) * 2 + 0);
                    pack_tile<true>(2 * r + 1, CB_Q1O, (gr - Q0_R) * 2 + 1);
                }
            }
        } else {
            pack_rcfg(out_cb);
            if (pack_k_dt) {
                for (uint32_t r = 0; r < nr; ++r) {
                    pack_tile<true>(2 * r + 0, out_cb, 0 * MT + r0 + r);
                    pack_tile<true>(2 * r + 1, out_cb, 1 * MT + r0 + r);
                }
            } else {
                for (uint32_t r = 0; r < nr; ++r) {
                    pack_tile<true>(2 * r + 0, out_cb, (r0 + r) * 2 + 0);
                    pack_tile<true>(2 * r + 1, out_cb, (r0 + r) * 2 + 1);
                }
            }
        }
        tile_regs_release();
    }
    // Pop inputs BEFORE pushing outputs so BRISC sees CB_IN0/CB_W8 already free!
    cb_pop_front(CB_W8, 32);
    cb_pop_front(CB_W8, 32);
    cb_pop_front(CB_IN0, IN0_PAGES);
    bs.step(2);
    if (split_q1o) {
        cb_push_back(out_cb, Q0_R * 2);
        cb_push_back(CB_Q1O, (MT - Q0_R) * 2);
    } else {
        cb_push_back(out_cb, MT * 2);
    }
}

// Strict 1P/1C H0:
//   CB_NOISE: BRISC->TRISC (boot noise x1)
//   CB_XRES : TRISC->TRISC (permanent fp32 x1 across all N steps)
//   CB_MR   : TRISC->TRISC (fp32 current action between steps s=0..N-2 -> s=1..N-1)
//   CB_STO  : TRISC->BRISC (final fp32 action at s == N-1 -> DRAM C_OUT)
XVLA_OS void run_h0_clean(uint32_t num_steps, const uint32_t* t_bits, const uint32_t* omt_bits, uint32_t A) {
    cb_point(CB_ACT16, cbase(CB_IN0), D_T, T16);
    cb_point(CB_STO, A + LN_STO_OFF, 1, T32);

    cb_wait_front(CB_NOISE, 1);
    cb_reserve_back(CB_XRES, 2 * MT);
    tile_regs_acquire();
    load(CB_NOISE, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    tile_regs_release();
    cb_pop_front(CB_NOISE, 1);
    cb_push_back(CB_XRES, 2 * MT);
    cb_wait_front(CB_XRES, 2 * MT);

    for (uint32_t s = 0; s < num_steps; ++s) {
        if (s > 0) cb_wait_front(CB_MR, 2 * MT);
        cb_reserve_back(CB_XT, 1);
        tile_regs_acquire();
        load(CB_XRES, 0, 0);
        fscale(0, t_bits[s]);
        if (s > 0) {
            load(CB_MR, 0, 1);
            fscale(1, omt_bits[s]);
            fadd(0, 1, 0);
        }
        load(CB_CONST, C_M30, 2);
        fmul(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_XT, 0);
        tile_regs_release();
        if (s > 0) cb_pop_front(CB_MR, 2 * MT);
        cb_push_back(CB_XT, 1);

        cb_wait_front(CB_ACT16, D_T);
        const bool last = (s + 1 == num_steps);
        if (last) {
            cb_reserve_back(CB_STO, 1);
        } else {
            cb_reserve_back(CB_MR, 2 * MT);
        }
        tile_regs_acquire();
        load(CB_BOOT, D_T, 0);  // b_dec
        rcfg(CB_BOOT, CB_ACT16);
        MATH((llk_math_matmul_init<MathFidelity::HiFi3, MM_THROTTLE, true>(CB_ACT16, CB_BOOT, 0, 1, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_ACT16, CB_BOOT, 0, 1, 1, D_T)));
        UNPACK(({
            for (uint32_t k = 0; k < D_T; ++k) {
                llk_unpack_AB_matmul(CB_ACT16, CB_BOOT, k, k, 1, 1, D_T);
            }
        }));
        MATH((llk_math_matmul<MathFidelity::HiFi3, MM_THROTTLE, true>(0, 1, 1, D_T)));
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, last ? CB_STO : CB_MR, 0);
        tile_regs_release();
        cb_pop_front(CB_ACT16, D_T);
        if (last) {
            cb_push_back(CB_STO, 1);
        } else {
            cb_push_back(CB_MR, 2 * MT);
        }
    }
    cb_pop_front(CB_XRES, 2 * MT);
}

// ------------------------------------------------------------------ 4-way Tree LN (ROW_MOP vectorized!)
XVLA_NOINL void run_phub(uint32_t num_steps, uint32_t A) {
    const uint32_t sum_a = cbase(CB_IN0);
    const uint32_t sto_a = A + LN_STO_OFF;
    for (uint32_t s = 0; s < num_steps; ++s) {
        for (uint32_t k = 0; k < 2 * N_L + 1; ++k) {
            const uint32_t nr = (k == 2 * N_L) ? 1u : MT;
            cb_point(CB_SUM, sum_a, 8 * nr, T32);
            cb_point(CB_STO, sto_a, nr, T32);
            cb_wait_front(CB_SUM, 8 * nr);
            cb_reserve_back(CB_STO, nr);
            for (uint32_t r0 = 0; r0 < nr; r0 += 8) {
                const uint32_t nb = (nr - r0 < 8) ? (nr - r0) : 8u;
                tile_regs_acquire();
                rcfg(CB_CONST, CB_SUM);
                MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE, true>(CB_SUM, CB_CONST, 0, 1, nb)));
                UNPACK((llk_unpack_AB_matmul_init(CB_SUM, CB_CONST, 0, 1, nb, 8)));
                UNPACK(({
                    for (uint32_t o = 0; o < 8; ++o) {
                        llk_unpack_AB_matmul(CB_SUM, CB_CONST, r0 * 8 + o, C_IDENT, 1, nb, 8);
                    }
                }));
                MATH((llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE, true>(0, 1, nb, 8)));
                tile_regs_commit();
                tile_regs_wait();
                pack_rcfg(CB_STO);
                for (uint32_t j = 0; j < nb; ++j) pack_tile<true>(j, CB_STO, r0 + j);
                tile_regs_release();
            }
            cb_pop_front(CB_SUM, 8 * nr);
            cb_push_back(CB_STO, nr);
        }
    }
}

XVLA_NOINL void run_hstat(uint32_t num_steps, uint32_t /*A*/) {
    const uint32_t sum_a = cbase(CB_IN0);
    for (uint32_t s = 0; s < num_steps; ++s) {
        for (uint32_t k = 0; k < 2 * N_L + 1; ++k) {
            const uint32_t nr = (k == 2 * N_L) ? 1u : MT;
            cb_point(CB_SUM, sum_a, 4 * nr, T32);
            cb_wait_front(CB_SUM, 4 * nr);
            cb_reserve_back(CB_MR, 2 * MT);
            for (uint32_t r0 = 0; r0 < nr; r0 += 2) {
                const uint32_t nb = (nr - r0 < 2) ? (nr - r0) : 2u;
                tile_regs_acquire();
                rcfg(CB_CONST, CB_SUM);
                MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE, true>(CB_SUM, CB_CONST, 0, 1, nb)));
                UNPACK((llk_unpack_AB_matmul_init(CB_SUM, CB_CONST, 0, 1, nb, 4)));
                UNPACK(({
                    for (uint32_t p = 0; p < 4; ++p) llk_unpack_AB_matmul(CB_SUM, CB_CONST, r0 * 4 + p, C_B0, 1, nb, 4);
                }));
                MATH((llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE, true>(0, 1, nb, 4)));
                UNPACK(({
                    for (uint32_t p = 0; p < 4; ++p) llk_unpack_AB_matmul(CB_SUM, CB_CONST, r0 * 4 + p, C_B1, 1, nb, 4);
                }));
                MATH((llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE, true>(2, 1, nb, 4)));
                mul_binary_tile_init();
                for (uint32_t j = 0; j < nb; ++j) mul_binary_tile(j, j, 4 + j);
                sub_binary_tile_init();
                for (uint32_t j = 0; j < nb; ++j) sub_binary_tile(2 + j, 4 + j, 2 + j);
                binop_with_scalar_tile_init();
                for (uint32_t j = 0; j < nb; ++j) add_unary_tile(2 + j, EPS_BITS);
                fast_rsqrt_init();
                for (uint32_t j = 0; j < nb; ++j) fast_rsqrt(2 + j);
                tile_regs_commit();
                tile_regs_wait();
                pack_rcfg(CB_MR);
                for (uint32_t j = 0; j < nb; ++j) {
                    pack_tile<true>(j, CB_MR, r0 + j);
                    pack_tile<true>(2 + j, CB_MR, nr + r0 + j);
                }
                tile_regs_release();
            }
            cb_pop_front(CB_SUM, 4 * nr);
            cb_push_back(CB_MR, 2 * MT);
        }
    }
}

// ------------------------------------------------------------------ Owner LN + O_proj + FC2 reduce
XVLA_NOINL void owner_ln(uint32_t nr, uint32_t A, bool final_bf16) {
    cb_wait_front(CB_XRES, MT);
    cb_point(CB_SUM, A + LN_SUM_OFF, 8, T32);
    cb_point(CB_STO, A + OWN_STO_OFF, nr, T32);
    cb_reserve_back(CB_STO, nr);
    for (uint32_t r0 = 0; r0 < nr; r0 += 4) {
        const uint32_t nb = (nr - r0 < 4) ? (nr - r0) : 4u;
        cb_reserve_back(CB_SUM, 8);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_XRES);
        copy_init(CB_XRES);
        for (uint32_t j = 0; j < nb; ++j) copy_tile(CB_XRES, r0 + j, j);
        mul_binary_tile_init();
        for (uint32_t j = 0; j < nb; ++j) mul_binary_tile(j, j, 4 + j);
        tile_regs_commit();
        tile_regs_wait();
        pack_rcfg(CB_SUM);
        for (uint32_t j = 0; j < nb; ++j) {
            pack_tile<true>(j, CB_SUM, 2 * j + 0);
            pack_tile<true>(4 + j, CB_SUM, 2 * j + 1);
        }
        tile_regs_release();
        cb_push_back(CB_SUM, 8);

        cb_wait_front(CB_SUM, 8);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi2>(CB_SUM, CB_CONST);
        for (uint32_t j = 0; j < nb; ++j) {
            mm_f<MathFidelity::HiFi2>(CB_SUM, CB_CONST, 2 * j + 0, C_L0, j);
            mm_f<MathFidelity::HiFi2>(CB_SUM, CB_CONST, 2 * j + 1, C_L1, j);
        }
        tile_regs_commit();
        cb_pop_front(CB_SUM, 8);
        tile_regs_wait();
        pack_rcfg(CB_STO);
        for (uint32_t j = 0; j < nb; ++j) pack_tile<true>(j, CB_STO, r0 + j);
        tile_regs_release();
    }
    cb_push_back(CB_STO, nr);

    // Wait for [mu(nr), rstd(nr)] from H_STAT -> compute x_hat = (x - mu) * rstd -> CB_XS (bfp8) or CB_Q1O (bf16)!
    cb_wait_front(CB_MR, 2 * MT);
    const uint32_t ocb = final_bf16 ? CB_Q1O : CB_XS;
    cb_point(ocb, A + OWN_XS_OFF, nr, final_bf16 ? T16 : T8);
    cb_reserve_back(ocb, nr);
    for (uint32_t r0 = 0; r0 < nr; r0 += 2) {
        const uint32_t nb = (nr - r0 < 2) ? (nr - r0) : 2u;
        tile_regs_acquire();
        reconfig_data_format_srca(CB_XRES);
        copy_init(CB_XRES);
        for (uint32_t j = 0; j < nb; ++j) copy_tile(CB_XRES, r0 + j, j);
        reconfig_data_format_srca(CB_MR);
        copy_init(CB_MR);
        for (uint32_t j = 0; j < nb; ++j) {
            copy_tile(CB_MR, r0 + j, 2 + j);
            copy_tile(CB_MR, nr + r0 + j, 4 + j);
        }
        sub_binary_tile_init();
        for (uint32_t j = 0; j < nb; ++j) sub_binary_tile(j, 2 + j, j);
        mul_binary_tile_init();
        for (uint32_t j = 0; j < nb; ++j) mul_binary_tile(j, 4 + j, j);
        tile_regs_commit();
        tile_regs_wait();
        pack_rcfg(ocb);
        for (uint32_t j = 0; j < nb; ++j) pack_tile<true>(j, ocb, r0 + j);
        tile_regs_release();
    }
    cb_pop_front(CB_MR, 2 * MT);
    cb_push_back(ocb, nr);
}

XVLA_NOINL void owner_oproj_res() {
    cb_point(CB_CTX8, cbase(CB_IN0), IN0_PAGES, T8);
    cb_wait_front(CB_CTX8, IN0_PAGES);
    cb_wait_front(CB_W8, 32);  // 4 pages = 32 tiles for W_o[:, n]
    cb_wait_front(CB_XRES, MT);
    cb_reserve_back(CB_XRES, MT);  // 2*MT double-buffered CB_XRES -> ZERO ring wrap!
    const uint32_t bo = bs.get();

    for (uint32_t r0 = 0; r0 < MT; r0 += 4) {
        const uint32_t nr = (MT - r0 < 4) ? (MT - r0) : 4u;
        tile_regs_acquire();
        reconfig_data_format_srca(CB_XRES);
        copy_init(CB_XRES);
        for (uint32_t r = 0; r < nr; ++r) copy_tile(CB_XRES, r0 + r, r);
        add_acc_init(CB_W16, CB_CONST);
        for (uint32_t r = 0; r < nr; ++r) add_acc(CB_W16, CB_CONST, bo, C_ZERO, r);
        rcfg(CB_W8, CB_CTX8);
        MATH((llk_math_matmul_init<EXP_FID, MM_THROTTLE, true>(CB_CTX8, CB_W8, 0, 1, nr)));
        UNPACK((llk_unpack_AB_matmul_init(CB_CTX8, CB_W8, 0, 1, nr, D_T)));
        UNPACK(({
            for (uint32_t k = 0; k < D_T; ++k) {
                llk_unpack_AB_matmul(CB_CTX8, CB_W8, r0 * D_T + k, k, 1, nr, D_T);
            }
        }));
        MATH((llk_math_matmul<EXP_FID, MM_THROTTLE, true>(0, 1, nr, D_T)));
        tile_regs_commit();
        tile_regs_wait();
        pack_rcfg(CB_XRES);
        for (uint32_t r = 0; r < nr; ++r) pack_tile<true>(r, CB_XRES, r0 + r);
        tile_regs_release();
    }
    cb_push_back(CB_XRES, MT);
    cb_pop_front(CB_XRES, MT);
    cb_pop_front(CB_W8, 32);
    cb_pop_front(CB_CTX8, IN0_PAGES);
    bs.step(2);  // b_o + pad(1)
}

XVLA_NOINL void owner_fc2_reduce(uint32_t A) {
    cb_point(CB_RED, A + ML_RED_OFF, 8 * MT, T8);
    cb_wait_front(CB_RED, 8 * MT);
    cb_wait_front(CB_XRES, MT);
    cb_reserve_back(CB_XRES, MT);
    const uint32_t bf2 = bs.get();

    for (uint32_t r0 = 0; r0 < MT; r0 += 4) {
        const uint32_t nr = (MT - r0 < 4) ? (MT - r0) : 4u;
        tile_regs_acquire();
        reconfig_data_format_srca(CB_XRES);
        copy_init(CB_XRES);
        for (uint32_t r = 0; r < nr; ++r) copy_tile(CB_XRES, r0 + r, r);
        add_acc_init(CB_W16, CB_CONST);
        for (uint32_t r = 0; r < nr; ++r) add_acc(CB_W16, CB_CONST, bf2, C_ZERO, r);
        add_acc_init(CB_RED, CB_CONST);
        for (uint32_t kg = 0; kg < 8; ++kg) {
            for (uint32_t r = 0; r < nr; ++r) {
                add_acc(CB_RED, CB_CONST, kg * MT + r0 + r, C_ZERO, r);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_rcfg(CB_XRES);
        for (uint32_t r = 0; r < nr; ++r) pack_tile<true>(r, CB_XRES, r0 + r);
        tile_regs_release();
    }
    cb_push_back(CB_XRES, MT);
    cb_pop_front(CB_XRES, MT);
    cb_pop_front(CB_RED, 8 * MT);
    bs.step(2);  // b_fc2 + pad(1)
}

// ------------------------------------------------------------------ 2-Chunk FlashAttention (works for any MT <= 12!)
XVLA_NOINL void attn_chunk_1row(uint32_t q_idx, uint32_t t0, uint32_t n, uint32_t c_idx, uint32_t A) {
    constexpr uint32_t KV_V = MT * HD_T;
    cb_point(CB_SS, A + AT_SS_OFF, n, T16);
    cb_reserve_back(CB_SS, n);
    tile_regs_acquire();
    // K is in [d, t] layout -> ONE ct=n, rt=1 ROW_MOP Q@K^T!
    rcfg(CB_KV, CB_Q);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, CB_KV, 1, n, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV, 1, n, 1, HD_T)));
    UNPACK(({
        for (uint32_t d = 0; d < HD_T; ++d) {
            llk_unpack_AB_matmul(CB_Q, CB_KV, q_idx * HD_T + d, d * MT + t0, n, 1, HD_T);
        }
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, n, 1, HD_T)));
    add_acc_init(CB_MSK, CB_CONST);
    for (uint32_t i = 0; i < n; ++i) add_acc(CB_MSK, CB_CONST, t0 + i, C_ZERO, i);
    tile_regs_commit();
    tile_regs_wait();
    pack_rcfg(CB_SS);
    for (uint32_t i = 0; i < n; ++i) pack_tile<true>(i, CB_SS, i);
    tile_regs_release();
    cb_push_back(CB_SS, n);
    cb_wait_front(CB_SS, n);

    rcfg(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, i, C_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, 1);
    cb_wait_front(CB_M, c_idx + 1);

    rcfg(CB_SS, CB_M);
    sub_bcast_cols_init(CB_SS, CB_M);
    fast_exp_init();
    tile_regs_acquire();
    sub_tiles_bcast_cols(CB_SS, CB_M, 0, c_idx, 0);
    for (uint32_t i = 0; i < n - 1; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i + 1, c_idx, i + 1);
        fast_exp(i);
    }
    fast_exp(n - 1);
    tile_regs_commit();
    cb_pop_front(CB_SS, n);
    cb_reserve_back(CB_SS, n);
    tile_regs_wait();
    pack_rcfg(CB_SS);
    for (uint32_t i = 0; i < n; ++i) pack_tile<true>(i, CB_SS, i);
    tile_regs_release();
    cb_push_back(CB_SS, n);
    cb_wait_front(CB_SS, n);

    cb_reserve_back(CB_OP, HD_T);
    cb_reserve_back(CB_PL, 1);
    tile_regs_acquire();
    rcfg(CB_KV, CB_SS);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_KV, 0, 2, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV, 0, 2, 1, n)));
    UNPACK(({
        for (uint32_t i = 0; i < n; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_KV, i, KV_V + (t0 + i) * HD_T, 2, 1, n);
        }
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 2, 1, n)));
    rcfg(CB_CONST, CB_SS);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_SS, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_CONST, 0, 1, 1, n)));
    UNPACK(({
        for (uint32_t i = 0; i < n; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_CONST, i, C_ONES, 1, 1, n);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(2, 1, 1, n)));
    tile_regs_commit();
    tile_regs_wait();
    pack_rcfg(CB_OP);
    pack_tile<true>(0, CB_OP, 0);
    pack_tile<true>(1, CB_OP, 1);
    pack_to(2, CB_PL, 0);
    tile_regs_release();
    cb_push_back(CB_OP, HD_T);
    cb_push_back(CB_PL, 1);
    cb_pop_front(CB_SS, n);
}

XVLA_OS void attn_merge_2_to_ctx(uint32_t out_r) {
    cb_wait_front(CB_OP, 2 * HD_T);
    cb_wait_front(CB_M, 2);
    cb_wait_front(CB_PL, 2);
    cb_reserve_back(CB_D, 2);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_M);
    copy_init(CB_M);
    copy_tile(CB_M, 0, 0);
    copy_tile(CB_M, 0, 1);
    copy_tile(CB_M, 1, 2);
    binary_max_tile_init();
    binary_max_tile(0, 2, 0, VectorMode::C);
    sub_binary_tile_init();
    sub_binary_tile(1, 0, 1, VectorMode::C);
    sub_binary_tile(2, 0, 2, VectorMode::C);
    exp_tile_init<true>();
    exp_tile<true>(1, VectorMode::C);
    exp_tile<true>(2, VectorMode::C);
    reconfig_data_format_srca(CB_PL);
    copy_init(CB_PL);
    copy_tile(CB_PL, 0, 0);
    copy_tile(CB_PL, 1, 7);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0, VectorMode::C);
    mul_binary_tile(7, 2, 7, VectorMode::C);
    add_binary_tile_init();
    add_binary_tile(0, 7, 0, VectorMode::C);
    fast_recip_init();
    fast_recip(0, VectorMode::C);
    mul_binary_tile_init();
    mul_binary_tile(1, 0, 1, VectorMode::C);
    mul_binary_tile(2, 0, 2, VectorMode::C);
    tile_regs_commit();
    tile_regs_wait();
    pack_rcfg(CB_D);
    pack_tile<true>(1, CB_D, 0);
    pack_tile<true>(2, CB_D, 1);
    tile_regs_release();
    cb_push_back(CB_D, 2);
    cb_wait_front(CB_D, 2);

    tile_regs_acquire();
    mul_bcast_cols_acc2_init(CB_OP, CB_D);
    for (uint32_t i = 0; i < 2; ++i) {
        for (uint32_t d = 0; d < HD_T; ++d) {
            mul_bcast_cols_acc2(CB_OP, CB_D, i * HD_T + d, i, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_rcfg(CB_CTXO);
    pack_tile<true>(0, CB_CTXO, out_r * HD_T + 0);
    pack_tile<true>(1, CB_CTXO, out_r * HD_T + 1);
    tile_regs_release();

    cb_pop_front(CB_D, 2);
    cb_pop_front(CB_OP, 2 * HD_T);
    cb_pop_front(CB_M, 2);
    cb_pop_front(CB_PL, 2);
}

XVLA_OS void core_attn(uint32_t nr, uint32_t q_cap, uint32_t A) {
    cb_point(CB_M, A + AT_M_OFF, 2, T16);
    cb_point(CB_OP, A + AT_OP_OFF, 2 * HD_T, T16);
    cb_point(CB_PL, A + AT_PL_OFF, 2, T32);
    cb_point(CB_D, A + AT_D_OFF, 2, T16);
    cb_point(CB_CTXO, A + AT_CTXO_OFF, nr * HD_T, T8);

    cb_wait_front(CB_Q, q_cap);
    cb_wait_front(CB_KV, 2 * MT * HD_T);
    cb_reserve_back(CB_CTXO, nr * HD_T);
    for (uint32_t r = 0; r < nr; ++r) {
        attn_chunk_1row(r, 0, R0, 0, A);
        attn_chunk_1row(r, R0, R1, 1, A);
        attn_merge_2_to_ctx(r);
    }
    cb_push_back(CB_CTXO, nr * HD_T);
    cb_pop_front(CB_Q, q_cap);
    cb_pop_front(CB_KV, 2 * MT * HD_T);
}

// ------------------------------------------------------------------ MLP FC1 + GELU + FC2
XVLA_NOINL void core_mlp(uint32_t A) {
    // 1. FC1 + GELU: [MT, 32] @ [32, 2] + b -> CB_H[MT * 2]
    cb_point(CB_H, A + ML_H_OFF, 2 * MT, T8);
    cb_point(CB_HG, A + ML_HG_OFF, 16 * MT, T8);
    cb_point(CB_DP, A + ML_DP_OFF, 4 * MT, T8);

    cb_wait_front(CB_IN0, IN0_PAGES);
    mm_k32_ct2_allrows(CB_H, true, false, false);

    // 2. FC2: [MT, 16] @ [16, 4] (2 pairs of ct=2, 4 pages = 32 tiles each!) -> CB_DP[4 * MT]
    cb_wait_front(CB_HG, 16 * MT);
    cb_reserve_back(CB_DP, 4 * MT);
    for (uint32_t pair = 0; pair < 2; ++pair) {
        cb_wait_front(CB_W8, 32);  // 4 pages = 16 * 2 tiles
        for (uint32_t r0 = 0; r0 < MT; r0 += 4) {
            const uint32_t nr = (MT - r0 < 4) ? (MT - r0) : 4u;
            tile_regs_acquire();
            rcfg(CB_W8, CB_HG);
            MATH((llk_math_matmul_init<EXP_FID, MM_THROTTLE, true>(CB_HG, CB_W8, 0, 2, nr)));
            UNPACK((llk_unpack_AB_matmul_init(CB_HG, CB_W8, 0, 2, nr, 16)));
            UNPACK(({
                for (uint32_t k = 0; k < 16; ++k) {
                    llk_unpack_AB_matmul(CB_HG, CB_W8, r0 * 16 + k, 2 * k, 2, nr, 16);
                }
            }));
            MATH((llk_math_matmul<EXP_FID, MM_THROTTLE, true>(0, 2, nr, 16)));
            tile_regs_commit();
            tile_regs_wait();
            pack_rcfg(CB_DP);
            for (uint32_t r = 0; r < nr; ++r) {
                pack_tile<true>(2 * r + 0, CB_DP, (pair * 2 + 0) * MT + r0 + r);
                pack_tile<true>(2 * r + 1, CB_DP, (pair * 2 + 1) * MT + r0 + r);
            }
            tile_regs_release();
        }
        cb_pop_front(CB_W8, 32);
    }
    cb_push_back(CB_DP, 4 * MT);
    cb_pop_front(CB_HG, 16 * MT);
}

XVLA_OS void run_mlp_core(uint32_t role, uint32_t num_steps, uint32_t A) {
    const bool is_own = (role & R_OWN) != 0;
    const bool is_q0  = (role & R_Q0) != 0;
    const bool is_k   = (role & R_K) != 0;
    const bool is_v   = (role & R_V) != 0;
    const bool is_q1  = (role & R_Q1) != 0;

    for (uint32_t s = 0; s < num_steps; ++s) {
        if (is_own) {
            // Action encode row 0 + copy L1 XCTX rows 1..MT-1 -> CB_XRES
            cb_wait_front(CB_XT, 1);
            if (s > 0) cb_pop_front(CB_XRES, MT);
            cb_reserve_back(CB_XRES, MT);
            tile_regs_acquire();
            load(CB_BOOT, 2, 0);      // pos0
            load(CB_BOOT, 3 + s, 1);  // step_bias[s]
            fadd(0, 1, 0);
            mm_init_f<MathFidelity::HiFi3>(CB_XT, CB_BOOT);
            mm_f<MathFidelity::HiFi3>(CB_XT, CB_BOOT, 0, 0, 0);   // x_t @ W_act
            mm_init_f<MathFidelity::HiFi3>(CB_BOOT, CB_BOOT);
            mm_f<MathFidelity::HiFi3>(CB_BOOT, CB_BOOT, 19, 1, 0); // proprio @ W_prop
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_XRES, 0);
            tile_regs_release();
            cb_pop_front(CB_XT, 1);

            for (uint32_t r0 = 0; r0 < MT - 1; r0 += 8) {
                const uint32_t nb = (MT - 1 - r0 < 8) ? (MT - 1 - r0) : 8u;
                tile_regs_acquire();
                reconfig_data_format_srca(CB_XCTX);
                copy_init(CB_XCTX);
                for (uint32_t j = 0; j < nb; ++j) copy_tile(CB_XCTX, r0 + j, j);
                tile_regs_commit();
                tile_regs_wait();
                pack_rcfg(CB_XRES);
                for (uint32_t j = 0; j < nb; ++j) pack_tile<true>(j, CB_XRES, 1 + r0 + j);
                tile_regs_release();
            }
            cb_push_back(CB_XRES, MT);
        }

        for (uint32_t l = 0; l < N_L; ++l) {
            if (is_own) owner_ln(MT, A, false);

            if (is_q0) {
                cb_point(CB_Q, A + AT_Q_OFF, Q0_R * HD_T, T16);
                cb_point(CB_Q1O, A + AT_Q_OFF + Q0_R * HD_T * T16, (MT - Q0_R) * HD_T, T16);
                cb_point(CB_KV, A + AT_KV_OFF, 2 * MT * HD_T, T8);
                cb_wait_front(CB_IN0, IN0_PAGES);
                mm_k32_ct2_allrows(CB_Q, false, false, true);
                core_attn(Q0_R, Q0_R * HD_T, A);
            } else if (is_k) {
                cb_point(CB_XS, A + AT_KVS_OFF, MT * HD_T, T8);
                cb_point(CB_Q, A + AT_Q_OFF, K_R * HD_T, T16);
                cb_point(CB_KV, A + AT_KV_OFF, 2 * MT * HD_T, T8);
                cb_wait_front(CB_IN0, IN0_PAGES);
                mm_k32_ct2_allrows(CB_XS, false, true, false);
                core_attn(K_R, K_R * HD_T, A);
            } else if (is_v) {
                cb_point(CB_XS, A + AT_KVS_OFF, MT * HD_T, T8);
                cb_point(CB_Q, A + AT_Q_OFF, V_R * HD_T, T16);
                cb_point(CB_KV, A + AT_KV_OFF, 2 * MT * HD_T, T8);
                cb_wait_front(CB_IN0, IN0_PAGES);
                mm_k32_ct2_allrows(CB_XS, false, false, false);
                core_attn(V_R, V_R * HD_T, A);
            } else if (is_q1) {
                cb_point(CB_Q, A + AT_Q_OFF, Q1_R * HD_T, T16);
                cb_point(CB_KV, A + AT_KV_OFF, 2 * MT * HD_T, T8);
                core_attn(Q1_R, Q1_R * HD_T, A);
            }

            if (is_own) {
                owner_oproj_res();
                owner_ln(MT, A, false);
            }

            core_mlp(A);

            if (is_own) owner_fc2_reduce(A);
        }

        bs.finish_step();
        if (is_own) owner_ln(1, A, true);
    }
    if (is_own) {
        cb_wait_front(CB_XRES, MT);
        cb_pop_front(CB_XRES, MT);
    }
}

}  // namespace

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_XT);

    cb_wait_front(CB_CTRL, 1);
    const uint32_t num_steps = read_tile_value(CB_CTRL, 0, 0);
    uint32_t t_bits[MAX_STEPS], omt_bits[MAX_STEPS];
    for (uint32_t s = 0; s < num_steps; ++s) {
        t_bits[s] = read_tile_value(CB_CTRL, 0, 1 + s);
        omt_bits[s] = read_tile_value(CB_CTRL, 0, 1 + MAX_STEPS + s);
    }
    cb_pop_front(CB_CTRL, 1);

    const bool computes = (role & (R_MLP | R_OWN | R_PHUB | R_HSTAT | R_H0)) != 0;
    if (!computes) return;

    const uint32_t A = cbase(CB_ARENA);
    cb_wait_front(CB_CONST, N_CONST);
    if (role & R_MLP) cb_wait_front(CB_MSK, MT);
    if (role & R_OWN) {
        cb_wait_front(CB_XCTX, MT - 1);
        cb_wait_front(CB_BOOT, 33);
    }
    if (role & R_H0) cb_wait_front(CB_BOOT, 33);

    if (role & R_H0) {
        run_h0_clean(num_steps, t_bits, omt_bits, A);
    } else if (role & R_PHUB) {
        run_phub(num_steps, A);
    } else if (role & R_HSTAT) {
        run_hstat(num_steps, A);
    } else if (role & R_MLP) {
        run_mlp_core(role, num_steps, A);
    }

    if (role & R_H0) cb_pop_front(CB_BOOT, 33);
    if (role & R_OWN) {
        cb_pop_front(CB_BOOT, 33);
        cb_pop_front(CB_XCTX, MT - 1);
    }
    if (role & R_MLP) cb_pop_front(CB_MSK, MT);
    cb_pop_front(CB_CONST, N_CONST);
}
