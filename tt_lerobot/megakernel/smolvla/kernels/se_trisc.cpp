// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (SMOL_EXPERT) TRISC (v2): 2x parallel single-row K_QKV + zero-barrier continuous dataflow!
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
#include "se_defs.hpp"

using namespace smol;
using namespace se;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t RT = get_compile_time_arg_val(CT_RT);
constexpr uint32_t EPS_E = get_compile_time_arg_val(CT_EPS_E);
constexpr uint32_t INV_ED = get_compile_time_arg_val(CT_INV_ED);
constexpr uint32_t IN0_PAGES = RT * E_D;
constexpr uint32_t CTX_PAGES = RT * E_NQ;
constexpr uint32_t LAYER_KV_TILES = 2 * PT * E_HD;
constexpr uint32_t LAYER_KV_BYTES = LAYER_KV_TILES * T8;

#ifdef SMOL_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(SMOL_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
// bfp8 Expert matmuls (QKV, O, GU, DOWN) use LoFi under default HiFi2 (PCC 0.9996+ vs golden!); HiFi3+ respected!
constexpr MathFidelity EXP_FID = (MM_FID == MathFidelity::HiFi2 || MM_FID == MathFidelity::LoFi)
                                     ? MathFidelity::LoFi
                                     : MM_FID;
#ifdef SMOL_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(SMOL_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif

ALWI void fast_silu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::smol_silu_fast_init)); }
ALWI void fast_silu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, smol_silu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_exp_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::smol_exp21_fast_init)); }
ALWI void fast_exp(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, smol_exp21_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::smol_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, smol_recip_fast, (DST_ACCUM_MODE), idst, vm));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::smol_rsqrt_fast_init)); }
ALWI void fast_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, smol_rsqrt_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
template <uint32_t SCALE_BITS, uint32_t EPS_BITS>
ALWI void fast_rms_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, smol_rms_rsqrt_fast, (SCALE_BITS, EPS_BITS, DST_ACCUM_MODE), idst,
        VectorMode::RC));
}

template <MathFidelity FID>
ALWI void mm_init_f(uint32_t in0, uint32_t in1, uint32_t transpose = 0) {
    reconfig_data_format(in1, in0);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE>(in0, in1, transpose)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose)));
}
template <MathFidelity FID>
ALWI void mm_f(uint32_t in0, uint32_t in1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, t0, t1)));
    MATH((llk_math_matmul<FID, MM_THROTTLE>(dst)));
}

ALWI void mul_acc2_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi2>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void mul_acc2(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi2,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}
ALWI void mul_acc_lofi_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::LoFi>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void mul_acc_lofi(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}
ALWI void mul_bcast_cols_acc2_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, MathFidelity::HiFi2>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::COL>(a, b)));
}
ALWI void mul_bcast_cols_acc2(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB<BroadcastType::COL>(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::COL, DST_ACCUM_MODE, MathFidelity::HiFi2,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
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

SMOL_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
SMOL_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
SMOL_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
SMOL_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o);
}
SMOL_NOINL void fmax(uint32_t a, uint32_t b, uint32_t o) {
    binary_max_tile_init();
    binary_max_tile(a, b, o);
}
SMOL_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
SMOL_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

// Page-by-page ct=2, rt=RT ROW_MOP block matmul over E_D=23 K tiles (6 pages: 4,4,4,4,4,3 K steps)
SMOL_NOINL void mm_k23_ct2() {
    reconfig_data_format(CB_W8, CB_IN0);
    MATH((llk_math_matmul_init<EXP_FID, MM_THROTTLE, true>(CB_IN0, CB_W8, 0, 2, RT)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W8, 0, 2, RT, E_D)));
    for (uint32_t kb = 0; kb < 6; ++kb) {
        cb_wait_front(CB_W8, PAGE_TILES);
        const uint32_t nk = (kb == 5) ? 3u : 4u;
        UNPACK(({
            for (uint32_t kk = 0; kk < nk; ++kk) {
                llk_unpack_AB_matmul(CB_IN0, CB_W8, kb * 4 + kk, 2 * kk, 2, RT, E_D);
            }
        }));
        MATH((llk_math_matmul<EXP_FID, MM_THROTTLE, true>(0, 2, RT, nk)));
        cb_pop_front(CB_W8, PAGE_TILES);
    }
}

// Page-by-page single-row (rt=1, ct=2) ROW_MOP matmul over row `row` of CB_IN0 (2x faster Q, K & V!)
SMOL_NOINL void mm_k23_ct2_1row(uint32_t row) {
    const uint32_t base = row * E_D;
    reconfig_data_format(CB_W8, CB_IN0);
    MATH((llk_math_matmul_init<EXP_FID, MM_THROTTLE, true>(CB_IN0, CB_W8, 0, 2, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W8, 0, 2, 1, E_D)));
    for (uint32_t kb = 0; kb < 6; ++kb) {
        cb_wait_front(CB_W8, PAGE_TILES);
        const uint32_t nk = (kb == 5) ? 3u : 4u;
        UNPACK(({
            for (uint32_t kk = 0; kk < nk; ++kk) {
                llk_unpack_AB_matmul(CB_IN0, CB_W8, base + kb * 4 + kk, 2 * kk, 2, 1, E_D);
            }
        }));
        MATH((llk_math_matmul<EXP_FID, MM_THROTTLE, true>(0, 2, 1, nk)));
        cb_pop_front(CB_W8, PAGE_TILES);
    }
}

SMOL_NOINL void mm_k23_ct1_w16() {
    reconfig_data_format(CB_W16, CB_IN0);
    MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE, true>(CB_IN0, CB_W16, 0, 1, RT)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W16, 0, 1, RT, E_D)));
    for (uint32_t kb = 0; kb < 3; ++kb) {
        cb_wait_front(CB_W16, PAGE_TILES);
        const uint32_t nk = (kb == 2) ? 7u : 8u;
        UNPACK(({
            for (uint32_t kk = 0; kk < nk; ++kk) {
                llk_unpack_AB_matmul(CB_IN0, CB_W16, kb * 8 + kk, kk, 1, RT, E_D);
            }
        }));
        MATH((llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE, true>(0, 1, RT, nk)));
        cb_pop_front(CB_W16, PAGE_TILES);
    }
}

// ------------------------------------------------------------------ H0 routines
SMOL_HOT void h0_rms(uint32_t out_cb) {
    cb_reserve_back(CB_SCR, RT);
    tile_regs_acquire();
    mul_acc2_init(CB_IN0, CB_IN0);
    for (uint32_t r = 0; r < RT; ++r) {
        for (uint32_t k = 0; k < E_D; ++k) {
            mul_acc2(CB_IN0, CB_IN0, r * E_D + k, r * E_D + k, r);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SCR);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, CB_SCR, r);
    }
    tile_regs_release();
    cb_push_back(CB_SCR, RT);

    cb_wait_front(CB_SCR, RT);
    cb_reserve_back(out_cb, RT);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_SCR);
    MATH((llk_math_matmul_init<MathFidelity::HiFi3, MM_THROTTLE, true>(CB_SCR, CB_CONST, 0, 1, RT)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SCR, CB_CONST, 0, 1, RT, 1)));
    UNPACK((llk_unpack_AB_matmul(CB_SCR, CB_CONST, 0, CST_ONES, 1, RT, 1)));
    MATH((llk_math_matmul<MathFidelity::HiFi3, MM_THROTTLE, true>(0, 1, RT, 1)));
    fast_rsqrt_init();
    for (uint32_t r = 0; r < RT; ++r) {
        fast_rms_rsqrt<INV_ED, EPS_E>(r);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(out_cb);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, out_cb, r);
    }
    tile_regs_release();
    cb_push_back(out_cb, RT);
    cb_pop_front(CB_SCR, RT);
}

SMOL_OS void run_h0(uint32_t num_steps, uint32_t dt_bits) {
    cb_wait_front(CB_PL, RT);
    tile_regs_acquire();
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_PL, r, r);
    }
    tile_regs_commit();
    cb_reserve_back(CB_XRES, RT);
    cb_reserve_back(CB_XT16, RT);
    tile_regs_wait();
    pack_reconfig_data_format(CB_XRES);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, CB_XRES, r);
    }
    pack_reconfig_data_format(CB_XT16);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, CB_XT16, r);
    }
    tile_regs_release();
    cb_push_back(CB_XRES, RT);
    cb_push_back(CB_XT16, RT);
    cb_pop_front(CB_PL, RT);

    for (uint32_t s = 0; s < num_steps; ++s) {
        for (uint32_t l = 0; l < E_L; ++l) {
            cb_wait_front(CB_IN0, IN0_PAGES);
            h0_rms(CB_ROUT);
            cb_pop_front(CB_IN0, IN0_PAGES);

            cb_wait_front(CB_IN0, IN0_PAGES);
            h0_rms(CB_ROUT);
            cb_pop_front(CB_IN0, IN0_PAGES);
        }

        cb_wait_front(CB_IN0, IN0_PAGES);
        h0_rms(CB_RSTD);
        cb_wait_front(CB_RSTD, RT);
        cb_wait_front(CB_XRES, RT);
        tile_regs_acquire();
        mm_k23_ct1_w16();
        load(CB_BIAS, 0, 7);
        for (uint32_t r = 0; r < RT; ++r) {
            load(CB_RSTD, r, 6);
            fmul(r, 6, r);
            fadd(r, 7, r);
            fscale(r, dt_bits);
            load(CB_XRES, r, RT + r);
            fadd(r, RT + r, r);
        }
        tile_regs_commit();
        cb_pop_front(CB_XRES, RT);
        cb_pop_front(CB_RSTD, RT);
        cb_pop_front(CB_IN0, IN0_PAGES);
        cb_reserve_back(CB_XRES, RT);
        const bool last = (s + 1 == num_steps);
        const uint32_t out_cb = last ? CB_ROUT : CB_XT16;
        cb_reserve_back(out_cb, RT);
        tile_regs_wait();
        pack_reconfig_data_format(CB_XRES);
        for (uint32_t r = 0; r < RT; ++r) {
            pack_tile<true>(r, CB_XRES, r);
        }
        pack_reconfig_data_format(out_cb);
        for (uint32_t r = 0; r < RT; ++r) {
            pack_tile<true>(r, out_cb, r);
        }
        tile_regs_release();
        cb_push_back(CB_XRES, RT);
        cb_push_back(out_cb, RT);
    }
    cb_wait_front(CB_XRES, RT);
    cb_pop_front(CB_XRES, RT);
}

// ------------------------------------------------------------------ Owner routines
SMOL_NOINL void owner_pack_res(bool pop_old) {
    tile_regs_commit();
    if (pop_old) {
        cb_pop_front(CB_XRES, RT);
    }
    cb_reserve_back(CB_XRES, RT);
    cb_reserve_back(CB_XS, RT);
    tile_regs_wait();
    pack_reconfig_data_format(CB_XRES);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, CB_XRES, r);
    }
    pack_reconfig_data_format(CB_XS);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, CB_XS, r);
    }
    tile_regs_release();
    cb_push_back(CB_XRES, RT);
    cb_push_back(CB_XS, RT);
}

SMOL_OS void run_owner(uint32_t num_steps) {
    for (uint32_t s = 0; s < num_steps; ++s) {
        cb_wait_front(CB_XT16, RT);
        cb_wait_front(CB_W16, PAGE_TILES);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_BIAS);
        copy_init(CB_BIAS);
        for (uint32_t r = 0; r < RT; ++r) {
            copy_tile(CB_BIAS, s, r);
        }
        reconfig_data_format(CB_W16, CB_XT16);
        MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE>(CB_XT16, CB_W16, 0, 1, RT)));
        UNPACK((llk_unpack_AB_matmul_init(CB_XT16, CB_W16, 0, 1, RT, 1)));
        UNPACK((llk_unpack_AB_matmul(CB_XT16, CB_W16, 0, 0, 1, RT, 1)));
        MATH((llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE>(0, 1, RT)));
        fast_silu_init();
        for (uint32_t r = 0; r < RT; ++r) {
            fast_silu(r);
        }
        tile_regs_commit();
        cb_pop_front(CB_W16, PAGE_TILES);
        cb_pop_front(CB_XT16, RT);
        cb_reserve_back(CB_XS, RT);
        tile_regs_wait();
        pack_reconfig_data_format(CB_XS);
        for (uint32_t r = 0; r < RT; ++r) {
            pack_tile<true>(r, CB_XS, r);
        }
        tile_regs_release();
        cb_push_back(CB_XS, RT);

        cb_wait_front(CB_IN0, IN0_PAGES);
        if (s > 0) {
            cb_wait_front(CB_XRES, RT);
        }
        tile_regs_acquire();
        reconfig_data_format_srca(CB_BIAS);
        copy_init(CB_BIAS);
        for (uint32_t r = 0; r < RT; ++r) {
            copy_tile(CB_BIAS, 16, r);
        }
        mm_k23_ct1_w16();
        owner_pack_res(s > 0);
        cb_pop_front(CB_IN0, IN0_PAGES);

        for (uint32_t l = 0; l < E_L; ++l) {
            cb_wait_front(CB_CTX8, CTX_PAGES);
            cb_wait_front(CB_XRES, RT);
            tile_regs_acquire();
            reconfig_data_format_srca(CB_XRES);
            copy_init(CB_XRES);
            for (uint32_t r = 0; r < RT; ++r) {
                copy_tile(CB_XRES, r, r);
            }
            reconfig_data_format(CB_W8, CB_CTX8);
            MATH((llk_math_matmul_init<EXP_FID, MM_THROTTLE, true>(CB_CTX8, CB_W8, 0, 1, RT)));
            UNPACK((llk_unpack_AB_matmul_init(CB_CTX8, CB_W8, 0, 1, RT, E_NQ)));
            for (uint32_t kb = 0; kb < 4; ++kb) {
                cb_wait_front(CB_W8, PAGE_TILES);
                const uint32_t nk = (kb == 3) ? 6u : 8u;
                UNPACK(({
                    for (uint32_t kk = 0; kk < nk; ++kk) {
                        llk_unpack_AB_matmul(CB_CTX8, CB_W8, kb * 8 + kk, kk, 1, RT, E_NQ);
                    }
                }));
                MATH((llk_math_matmul<EXP_FID, MM_THROTTLE, true>(0, 1, RT, nk)));
                cb_pop_front(CB_W8, PAGE_TILES);
            }
            owner_pack_res(true);
            cb_pop_front(CB_CTX8, CTX_PAGES);

            cb_wait_front(CB_RED, 8 * RT);
            cb_wait_front(CB_XRES, RT);
            tile_regs_acquire();
            reconfig_data_format_srca(CB_XRES);
            copy_init(CB_XRES);
            for (uint32_t r = 0; r < RT; ++r) {
                copy_tile(CB_XRES, r, r);
            }
            add_acc_init(CB_RED, CB_CONST);
            for (uint32_t kg = 0; kg < 8; ++kg) {
                for (uint32_t r = 0; r < RT; ++r) {
                    add_acc(CB_RED, CB_CONST, kg * RT + r, CST_ZERO, r);
                }
            }
            owner_pack_res(true);
            cb_pop_front(CB_RED, 8 * RT);
        }
    }
    cb_wait_front(CB_XRES, RT);
    cb_pop_front(CB_XRES, RT);
}

// ------------------------------------------------------------------ 2x parallel Q / K / V + Attention + MLP
// Single-row Q (packs directly to CB_Q!) or single-row K (packs to CB_QKVO)
SMOL_NOINL void core_qkv_1row(uint32_t row, bool use_odd_rope, uint32_t out_cb) {
    cb_wait_front(CB_IN0, IN0_PAGES);
    tile_regs_acquire();
    mm_k23_ct2_1row(row);
    cb_wait_front(CB_RSTD, RT);
    reconfig_data_format_srca(CB_RSTD);
    copy_init(CB_RSTD);
    copy_tile(CB_RSTD, row, 6);
    mul_binary_tile_init();
    mul_binary_tile(0, 6, 0);
    mul_binary_tile(1, 6, 1);

    const uint32_t tab0 = use_odd_rope ? 4u : 0u;
    reconfig_data_format_srca(CB_TAB);
    copy_init(CB_TAB);
    copy_tile(CB_TAB, tab0 + 0, 4);  // cos0
    copy_tile(CB_TAB, tab0 + 1, 5);  // sin0
    copy_tile(CB_TAB, tab0 + 2, 6);  // cos1
    copy_tile(CB_TAB, tab0 + 3, 7);  // sin1
    mul_binary_tile_init();
    mul_binary_tile(1, 5, 5);  // x1 * sin0
    mul_binary_tile(1, 6, 1);  // x1 * cos1
    mul_binary_tile(0, 7, 7);  // x0 * sin1
    mul_binary_tile(0, 4, 0);  // x0 * cos0
    add_binary_tile_init();
    add_binary_tile(0, 5, 0);  // out0
    add_binary_tile(1, 7, 1);  // out1

    tile_regs_commit();
    cb_reserve_back(out_cb, E_HD);
    tile_regs_wait();
    pack_reconfig_data_format(out_cb);
    pack_tile<true>(0, out_cb, 0);
    pack_tile<true>(1, out_cb, 1);
    tile_regs_release();
    cb_push_back(out_cb, E_HD);
    cb_pop_front(CB_IN0, IN0_PAGES);
    cb_pop_front(CB_RSTD, RT);
}

// Single-row V projection (NO RoPE -> finishes way before Q/K + RoPE!)
SMOL_NOINL void core_qkv_v_1row(uint32_t row) {
    cb_wait_front(CB_IN0, IN0_PAGES);
    tile_regs_acquire();
    mm_k23_ct2_1row(row);
    cb_wait_front(CB_RSTD, RT);
    reconfig_data_format_srca(CB_RSTD);
    copy_init(CB_RSTD);
    copy_tile(CB_RSTD, row, 6);
    mul_binary_tile_init();
    mul_binary_tile(0, 6, 0);
    mul_binary_tile(1, 6, 1);
    tile_regs_commit();
    cb_reserve_back(CB_QKVO, E_HD);
    tile_regs_wait();
    pack_reconfig_data_format(CB_QKVO);
    pack_tile<true>(0, CB_QKVO, 0);
    pack_tile<true>(1, CB_QKVO, 1);
    tile_regs_release();
    cb_push_back(CB_QKVO, E_HD);
    cb_pop_front(CB_IN0, IN0_PAGES);
    cb_pop_front(CB_RSTD, RT);
}

SMOL_HOT void attn_single(bool is_cross, uint32_t ss_base) {
    const uint32_t nkt = is_cross ? PT : (PT + RT);
    cb_point(CB_SS, ss_base, nkt, T16);
    cb_reserve_back(CB_SS, nkt);
    tile_regs_acquire();
    // Prefix K stored in [d, t] layout -> ONE single ct=PT, rt=1 ROW_MOP block Q@K^T (5x-8x fewer Q unpacks!)
    reconfig_data_format(CB_KV, CB_Q);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, CB_KV, 1, PT, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV, 1, PT, 1, E_HD)));
    UNPACK(({
        for (uint32_t d = 0; d < E_HD; ++d) {
            llk_unpack_AB_matmul(CB_Q, CB_KV, d, d * PT, PT, 1, E_HD);
        }
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, PT, 1, E_HD)));
    if (!is_cross) {
        // Suffix K_s stored contiguous [r, d] (1 multicast per R_K core)
        mm_init_f<ATT_FID>(CB_Q, CB_KSV, 1);
        for (uint32_t s = 0; s < RT; ++s) {
            for (uint32_t d = 0; d < E_HD; ++d) {
                mm_f<ATT_FID>(CB_Q, CB_KSV, d, s * E_HD + d, PT + s);
            }
        }
    }
    add_acc_init(CB_MSK, CB_CONST);
    for (uint32_t i = 0; i < nkt; ++i) {
        add_acc(CB_MSK, CB_CONST, i, CST_ZERO, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < nkt; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, nkt);
    cb_wait_front(CB_SS, nkt);

    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < nkt; ++i) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, i, CST_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, 1);
    cb_wait_front(CB_M, 1);

    reconfig_data_format(CB_SS, CB_M);
    sub_bcast_cols_init(CB_SS, CB_M);
    exp_tile_init<true>();
    tile_regs_acquire();
    sub_tiles_bcast_cols(CB_SS, CB_M, 0, 0, 0);
    for (uint32_t i = 0; i < nkt - 1; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i + 1, 0, i + 1);
        exp_tile<true>(i);
    }
    exp_tile<true>(nkt - 1);
    tile_regs_commit();
    cb_pop_front(CB_SS, nkt);
    cb_reserve_back(CB_SS, nkt);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < nkt; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, nkt);
    cb_wait_front(CB_SS, nkt);
    cb_pop_front(CB_M, 1);

    cb_reserve_back(CB_CTXO, E_HD);
    tile_regs_acquire();
    reconfig_data_format(CB_KV, CB_SS);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_KV, 0, 2, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV, 0, 2, 1, nkt)));
    UNPACK(({
        for (uint32_t i = 0; i < PT; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_KV, i, (PT + i) * E_HD, 2, 1, nkt);
        }
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 2, 1, PT)));
    if (!is_cross) {
        reconfig_data_format(CB_KSV, CB_SS);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_KSV, 0, 2, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KSV, 0, 2, 1, nkt)));
        UNPACK(({
            for (uint32_t s = 0; s < RT; ++s) {
                llk_unpack_AB_matmul(CB_SS, CB_KSV, PT + s, (RT + s) * E_HD, 2, 1, nkt);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 2, 1, RT)));
    }
    reconfig_data_format(CB_CONST, CB_SS);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_SS, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_CONST, 0, 1, 1, nkt)));
    UNPACK(({
        for (uint32_t i = 0; i < nkt; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_CONST, i, CST_ONES, 1, 1, nkt);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(2, 1, 1, nkt)));
    fast_recip_init();
    fast_recip(2);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0);
    mul_binary_tile(1, 2, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_CTXO);
    pack_tile<true>(0, CB_CTXO, 0);
    pack_tile<true>(1, CB_CTXO, 1);
    tile_regs_release();
    cb_push_back(CB_CTXO, E_HD);
    cb_pop_front(CB_SS, nkt);
}

SMOL_HOT void attn_chunk_pure(
    uint32_t kvcb, uint32_t v_off, uint32_t msk0, uint32_t n, uint32_t ss_base, bool k_dt) {
    cb_point(CB_SS, ss_base, n, T16);
    cb_reserve_back(CB_SS, n);
    tile_regs_acquire();
    if (k_dt) {
        reconfig_data_format(kvcb, CB_Q);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, kvcb, 1, n, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_Q, kvcb, 1, n, 1, E_HD)));
        UNPACK(({
            for (uint32_t d = 0; d < E_HD; ++d) {
                llk_unpack_AB_matmul(CB_Q, kvcb, d, d * n, n, 1, E_HD);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, n, 1, E_HD)));
    } else {
        mm_init_f<ATT_FID>(CB_Q, kvcb, 1);
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t d = 0; d < E_HD; ++d) {
                mm_f<ATT_FID>(CB_Q, kvcb, d, i * E_HD + d, i);
            }
        }
    }
    add_acc_init(CB_MSK, CB_CONST);
    for (uint32_t i = 0; i < n; ++i) {
        add_acc(CB_MSK, CB_CONST, msk0 + i, CST_ZERO, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, n);
    cb_wait_front(CB_SS, n);

    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, i, CST_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, 1);
    const uint32_t m_idx = (msk0 == 0) ? 0u : 1u;
    cb_wait_front(CB_M, m_idx + 1);

    reconfig_data_format(CB_SS, CB_M);
    sub_bcast_cols_init(CB_SS, CB_M);
    exp_tile_init<true>();
    tile_regs_acquire();
    sub_tiles_bcast_cols(CB_SS, CB_M, 0, m_idx, 0);
    for (uint32_t i = 0; i < n - 1; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i + 1, m_idx, i + 1);
        exp_tile<true>(i);
    }
    exp_tile<true>(n - 1);
    tile_regs_commit();
    cb_pop_front(CB_SS, n);
    cb_reserve_back(CB_SS, n);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, n);
    cb_wait_front(CB_SS, n);

    cb_reserve_back(CB_OP, E_HD);
    cb_reserve_back(CB_PL, 1);
    tile_regs_acquire();
    reconfig_data_format(kvcb, CB_SS);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, kvcb, 0, 2, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, kvcb, 0, 2, 1, n)));
    UNPACK(({
        for (uint32_t i = 0; i < n; ++i) {
            llk_unpack_AB_matmul(CB_SS, kvcb, i, v_off + i * E_HD, 2, 1, n);
        }
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 2, 1, n)));
    reconfig_data_format(CB_CONST, CB_SS);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_SS, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_CONST, 0, 1, 1, n)));
    UNPACK(({
        for (uint32_t i = 0; i < n; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_CONST, i, CST_ONES, 1, 1, n);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(2, 1, 1, n)));
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OP);
    pack_tile<true>(0, CB_OP, 0);
    pack_tile<true>(1, CB_OP, 1);
    pack_to(2, CB_PL, 0);
    tile_regs_release();
    cb_push_back(CB_OP, E_HD);
    cb_push_back(CB_PL, 1);
    cb_pop_front(CB_SS, n);
}

SMOL_HOT void attn_merge_2() {
    cb_wait_front(CB_OP, 2 * E_HD);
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
    pack_reconfig_data_format(CB_D);
    pack_tile<true>(1, CB_D, 0);
    pack_tile<true>(2, CB_D, 1);
    tile_regs_release();
    cb_push_back(CB_D, 2);
    cb_wait_front(CB_D, 2);

    cb_reserve_back(CB_CTXO, E_HD);
    tile_regs_acquire();
    mul_bcast_cols_acc2_init(CB_OP, CB_D);
    for (uint32_t i = 0; i < 2; ++i) {
        for (uint32_t d = 0; d < E_HD; ++d) {
            mul_bcast_cols_acc2(CB_OP, CB_D, i * E_HD + d, i, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_CTXO);
    pack_tile<true>(0, CB_CTXO, 0);
    pack_tile<true>(1, CB_CTXO, 1);
    tile_regs_release();
    cb_push_back(CB_CTXO, E_HD);
    cb_pop_front(CB_D, 2);
    cb_pop_front(CB_OP, 2 * E_HD);
    cb_pop_front(CB_M, 2);
    cb_pop_front(CB_PL, 2);
}

SMOL_NOINL void core_attn(uint32_t layer, bool is_cross, uint32_t kv_base, uint32_t ss_base) {
    cb_point(CB_KV, kv_base + layer * LAYER_KV_BYTES, LAYER_KV_TILES, T8);
    cb_wait_front(CB_Q, E_HD);
    if (!is_cross) {
        cb_wait_front(CB_KSV, 4 * RT);
    }
    if constexpr (PT + RT <= 8) {
        attn_single(is_cross, ss_base);
    } else {
        if (is_cross) {
            attn_single(true, ss_base);
        } else {
            attn_chunk_pure(CB_KV, PT * E_HD, 0, PT, ss_base, true);
            attn_chunk_pure(CB_KSV, RT * E_HD, PT, RT, ss_base, false);
            attn_merge_2();
        }
    }
    cb_pop_front(CB_Q, E_HD);
    if (!is_cross) {
        cb_pop_front(CB_KSV, 4 * RT);
    }
}

SMOL_NOINL void core_mlp(uint32_t nc) {
    cb_wait_front(CB_IN0, IN0_PAGES);
    tile_regs_acquire();
    mm_k23_ct2();
    cb_wait_front(CB_RSTD, RT);
    reconfig_data_format_srca(CB_RSTD);
    copy_init(CB_RSTD);
    for (uint32_t r = 0; r < RT; ++r) {
        copy_tile(CB_RSTD, r, 6 + r);
    }
    mul_binary_tile_init();
    for (uint32_t r = 0; r < RT; ++r) {
        mul_binary_tile(2 * r, 6 + r, 2 * r);
        mul_binary_tile(2 * r + 1, 6 + r, 2 * r + 1);
    }
    fast_silu_init();
    for (uint32_t r = 0; r < RT; ++r) {
        fast_silu(2 * r + 1);
    }
    mul_binary_tile_init();
    for (uint32_t r = 0; r < RT; ++r) {
        mul_binary_tile(2 * r, 2 * r + 1, 2 * r);
    }
    tile_regs_commit();
    cb_reserve_back(CB_H, RT);
    tile_regs_wait();
    pack_reconfig_data_format(CB_H);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(2 * r, CB_H, r);
    }
    tile_regs_release();
    cb_push_back(CB_H, RT);
    cb_pop_front(CB_IN0, IN0_PAGES);
    cb_pop_front(CB_RSTD, RT);

    cb_wait_front(CB_HG, 8 * RT);
    tile_regs_acquire();
    reconfig_data_format(CB_W8, CB_HG);
    MATH((llk_math_matmul_init<EXP_FID, MM_THROTTLE, true>(CB_HG, CB_W8, 0, 1, RT)));
    UNPACK((llk_unpack_AB_matmul_init(CB_HG, CB_W8, 0, 1, RT, 8)));
    for (uint32_t i = 0; i < nc; ++i) {
        cb_wait_front(CB_W8, PAGE_TILES);
        UNPACK(({
            for (uint32_t k = 0; k < 8; ++k) {
                llk_unpack_AB_matmul(CB_HG, CB_W8, k, k, 1, RT, 8);
            }
        }));
        MATH((llk_math_matmul<EXP_FID, MM_THROTTLE, true>(i * RT, 1, RT, 8)));
        cb_pop_front(CB_W8, PAGE_TILES);
    }
    tile_regs_commit();
    cb_reserve_back(CB_DP, nc * RT);
    tile_regs_wait();
    pack_reconfig_data_format(CB_DP);
    for (uint32_t i = 0; i < nc * RT; ++i) {
        pack_tile<true>(i, CB_DP, i);
    }
    tile_regs_release();
    cb_push_back(CB_DP, nc * RT);
    cb_pop_front(CB_HG, 8 * RT);
}

SMOL_OS void run_mlp_core(uint32_t role, uint32_t nc, uint32_t att_r, uint32_t num_steps) {
    const uint32_t kv_base = cbase(CB_KVSTORE);
    const uint32_t ss_base = cbase(CB_SS);
    const bool is_q = (role & R_Q) != 0;
    const bool is_k = (role & (R_K0 | R_K1)) != 0;
    const bool is_v = (role & (R_V0 | R_V1)) != 0;
    const uint32_t ngen = num_steps * E_L;
    for (uint32_t g = 0; g < ngen; ++g) {
        const uint32_t l = g & 15u;
        const bool is_cross = (l & 1u) != 0;
        if (is_q) {
            core_qkv_1row(att_r, is_cross, CB_Q);
            core_attn(l, is_cross, kv_base, ss_base);
        } else if (!is_cross) {
            if (is_k) {
                core_qkv_1row(att_r, false, CB_QKVO);
            } else if (is_v) {
                core_qkv_v_1row(att_r);
            }
        }
        core_mlp(nc);
    }
}

}  // namespace

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t nc = get_arg_val<uint32_t>(1);
    const uint32_t att_r = get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_QKVO);

    cb_wait_front(CB_CTRL, 1);
    const uint32_t num_steps = read_tile_value(CB_CTRL, 0, 0);
    const uint32_t dt_bits = read_tile_value(CB_CTRL, 0, 1);
    cb_pop_front(CB_CTRL, 1);

    const bool computes = (role & (R_Q | R_K0 | R_K1 | R_V0 | R_V1 | R_OWNER | R_MLP | R_H0)) != 0;
    if (!computes) {
        return;
    }

    cb_wait_front(CB_CONST, CST_N);
    if (role & (R_Q | R_K0 | R_K1)) {
        cb_wait_front(CB_TAB, 8);
    }
    if (role & R_Q) {
        cb_wait_front(CB_MSK, PT + RT);
    }
    if (role & (R_OWNER | R_H0)) {
        cb_wait_front(CB_BIAS, 17);
    }

    if (role & R_H0) {
        run_h0(num_steps, dt_bits);
    } else if (role & R_OWNER) {
        run_owner(num_steps);
    } else if (role & R_MLP) {
        run_mlp_core(role, nc, att_r, num_steps);
    }

    if (role & (R_OWNER | R_H0)) {
        cb_pop_front(CB_BIAS, 17);
    }
    if (role & R_Q) {
        cb_pop_front(CB_MSK, PT + RT);
    }
    if (role & (R_Q | R_K0 | R_K1)) {
        cb_pop_front(CB_TAB, 8);
    }
    cb_pop_front(CB_CONST, CST_N);
}
