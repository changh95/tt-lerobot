// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (NAT_PREFIX) TRISC:
//   - 16L LFM2-350M Hybrid Prefill (10 ShortConv L_cache=3 + 6 FullAttention H_Q=16/H_KV=8)
//   - Exact unfolded RMSNorm (HiFi4 mul_acc + HiFi3 reduce + explicit gamma in fp32 DST!)
//   - Bit-exact LoFi binary shift-matrix causal ShortConv (S1, S2, T1, T2) + exact bx handoff!
//   - Exact QK-RMSNorm + split-half RoPE + single-pass (PT<=8) / 2-block online (PT>8) FlashAttention!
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
#include "np_defs.hpp"

using namespace nat;
using namespace np;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t EPS_RMS = get_compile_time_arg_val(CT_EPS_RMS);
constexpr uint32_t INV_1024 = 0x3A800000u;
constexpr uint32_t INV_64 = 0x3C800000u;

#ifdef NAT_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(NAT_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi3;
#endif
#ifdef NAT_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(NAT_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi3;
#endif

ALWI void fast_silu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::nat_silu_fast_init)); }
ALWI void fast_silu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, nat_silu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_exp_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::nat_exp21_fast_init)); }
ALWI void fast_exp(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, nat_exp21_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::nat_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, nat_recip_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::nat_rsqrt_fast_init)); }
template <uint32_t SCALE_BITS, uint32_t EPS_BITS>
ALWI void fast_rms_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, nat_rms_rsqrt_fast, (SCALE_BITS, EPS_BITS, DST_ACCUM_MODE), idst,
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

ALWI void mul_acc_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi4>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void mul_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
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
ALWI void fpu_mul_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi4>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void fpu_mul(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, true)));
}

NAT_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
NAT_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
NAT_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
NAT_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o);
}
NAT_NOINL void fmax(uint32_t a, uint32_t b, uint32_t o) {
    binary_max_tile_init();
    binary_max_tile(a, b, o);
}
NAT_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

template <MathFidelity FID>
NAT_NOINL void mm_k(uint32_t rp, uint32_t kt, uint32_t pc, uint32_t nq, bool wait_in0) {
    reconfig_data_format(CB_W16, CB_IN0);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(CB_IN0, CB_W16, 0, 2, rp)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W16, 0, 2, rp, kt)));
    const uint32_t pt = 2 * pc;
    for (uint32_t q = 0; q < nq; ++q) {
        if (wait_in0) {
            cb_wait_front(CB_IN0, rp * pc * (q + 1));
        }
        cb_wait_front(CB_W16, pt);
        UNPACK(({
            for (uint32_t k = 0; k < pc; ++k) {
                llk_unpack_AB_matmul(CB_IN0, CB_W16, q * pc + k, 2 * k, 2, rp, kt);
            }
        }));
        MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, 2, rp, pc)));
        cb_pop_front(CB_W16, pt);
    }
}

struct TOp {
    uint32_t kind, what, layer, rpb, kt, piece, np, nitems, epi, w_slots, arg0, arg1;
    uint32_t a[OA_N];
};

NAT_OS void read_opd(TOp& o) {
    cb_wait_front(CB_OPD, 1);
    uint32_t* f = &o.kind;
    for (uint32_t i = 0; i < OD_A; ++i) {
        f[i] = read_tile_value(CB_OPD, 0, i);
    }
    if (o.kind != K_NOP) {
        for (uint32_t i = 0; i < OA_N; ++i) {
            o.a[i] = read_tile_value(CB_OPD, 0, OD_A + i);
        }
    }
    cb_pop_front(CB_OPD, 1);
}

NAT_OS void run_mm(const TOp& o) {
    const uint32_t rp = o.rpb, kt = o.kt, pc = o.piece, nq = kt / pc;
    const bool is_res = (o.epi == E_RES);
    const uint32_t n16 = is_res ? (2 * rp) : 0u;
    const uint32_t nout = (o.epi == E_SWIGLU) ? rp : (2 * rp);

    cb_point(CB_IN0, o.a[OA_IN0], nq * rp * pc, T16);
    cb_point(CB_W16, o.a[OA_W], o.w_slots * 2 * pc, T16);
    if (is_res) {
        cb_point(CB_S16, o.a[OA_S16], 4 * rp, T16);
    }
    cb_point(CB_O16, o.a[OA_O16], 4 * rp, T16);

    for (uint32_t s = 0; s < o.np; ++s) {
        if (is_res) {
            cb_wait_front(CB_S16, n16);
        }
        tile_regs_acquire();
        if (is_res) {
            reconfig_data_format_srca(CB_S16);
            copy_init(CB_S16);
            for (uint32_t i = 0; i < n16; ++i) {
                copy_tile(CB_S16, i, i);
            }
        }
        mm_k<MM_FID>(rp, kt, pc, nq, s == 0);
        if (o.epi == E_SWIGLU) {
            fast_silu_init();
            for (uint32_t r = 0; r < rp; ++r) {
                fast_silu(2 * r + 1);
            }
            mul_binary_tile_init();
            for (uint32_t r = 0; r < rp; ++r) {
                mul_binary_tile(2 * r, 2 * r + 1, 2 * r);
            }
        }
        tile_regs_commit();
        if (is_res) {
            cb_pop_front(CB_S16, n16);
        }
        cb_reserve_back(CB_O16, nout);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O16);
        if (o.epi == E_SWIGLU) {
            for (uint32_t r = 0; r < rp; ++r) {
                pack_tile<true>(2 * r, CB_O16, r);
            }
        } else {
            for (uint32_t i = 0; i < nout; ++i) {
                pack_tile<true>(i, CB_O16, i);
            }
        }
        tile_regs_release();
        cb_push_back(CB_O16, nout);
    }
    cb_pop_front(CB_IN0, rp * kt);
}

NAT_OS void run_rms(const TOp& o) {
    const bool apply_mask = (o.arg0 != 0u);
    cb_point(CB_Q, o.a[OA_Q], 8, T16);
    cb_point(CB_S16, o.a[OA_S16], 8, T16);
    cb_point(CB_R, o.a[OA_R], NCG_P, T32);
    cb_point(CB_O32, o.a[OA_O32], 1, T32);
    cb_point(CB_SCR, o.a[OA_SCR], 1, T32);
    cb_point(CB_O16, o.a[OA_O16], 8, T16);
    if (apply_mask) {
        cb_point(CB_MSK, o.a[OA_MSK], 1, T16);
    }

    cb_wait_front(CB_Q, 8);
    cb_wait_front(CB_S16, 8);

    // 1. Local partial sum(x^2) in HiFi4
    tile_regs_acquire();
    mul_acc_init(CB_Q, CB_Q);
    for (uint32_t k = 0; k < 8; ++k) {
        mul_acc(CB_Q, CB_Q, k, k, 0);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_O32, 1);

    // 2. Reduce across 4 groups in HiFi3 -> rstd (* valid_mask if conv layer!)
    cb_wait_front(CB_R, NCG_P);
    if (apply_mask) {
        cb_wait_front(CB_MSK, 1);
    }
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi3>(CB_R, CB_CONST);
    for (uint32_t g = 0; g < NCG_P; ++g) {
        mm_f<MathFidelity::HiFi3>(CB_R, CB_CONST, g, CST_ONES, 0);
    }
    fast_rsqrt_init();
    fast_rms_rsqrt<INV_1024, EPS_RMS>(0);
    if (apply_mask) {
        load(CB_MSK, 0, 1);
        fmul(0, 1, 0);
    }
    tile_regs_commit();
    cb_pop_front(CB_R, NCG_P);
    if (apply_mask) {
        cb_pop_front(CB_MSK, 1);
    }
    cb_reserve_back(CB_SCR, 1);
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    tile_regs_release();
    cb_push_back(CB_SCR, 1);
    cb_wait_front(CB_SCR, 1);

    // 3. Apply x * rstd * gamma (exact unfolded RMSNorm!)
    for (uint32_t k0 = 0; k0 < 8; k0 += 4) {
        tile_regs_acquire();
        fpu_mul_init(CB_Q, CB_SCR);
        for (uint32_t j = 0; j < 4; ++j) {
            fpu_mul(CB_Q, CB_SCR, k0 + j, 0, j);
        }
        reconfig_data_format_srca(CB_S16);
        copy_init(CB_S16);
        for (uint32_t j = 0; j < 4; ++j) {
            copy_tile(CB_S16, k0 + j, 4 + j);
        }
        mul_binary_tile_init();
        for (uint32_t j = 0; j < 4; ++j) {
            mul_binary_tile(j, 4 + j, j);
        }
        tile_regs_commit();
        cb_reserve_back(CB_O16, 4);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O16);
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile<true>(j, CB_O16, j);
        }
        tile_regs_release();
        cb_push_back(CB_O16, 4);
    }
    cb_pop_front(CB_SCR, 1);
    cb_pop_front(CB_Q, 8);
    cb_pop_front(CB_S16, 8);
}

// Causal depthwise ShortConv (L_cache = 3) via bit-exact LoFi binary shift matrices S1/S2/T1/T2!
NAT_OS void run_sconv(const TOp& o) {
    const uint32_t t_last = o.arg0;
    cb_point(CB_Q, o.a[OA_Q], PT, T16);      // B
    cb_point(CB_MSK, o.a[OA_MSK], PT, T16);  // C
    cb_point(CB_X, o.a[OA_X], PT, T16);      // X
    cb_point(CB_KV, o.a[OA_KV], 1, T16);     // conv_w (row 0=w2, 1=w1, 2=w0)
    cb_point(CB_BX, o.a[OA_BX], PT, T16);    // local bx = B * X
    cb_point(CB_O16, o.a[OA_O16], 4, T16);

    cb_wait_front(CB_Q, PT);
    cb_wait_front(CB_MSK, PT);
    cb_wait_front(CB_X, PT);
    cb_wait_front(CB_KV, 1);

    // 1. Compute bx[t] = B[t] * X[t] into CB_BX (in L1!)
    cb_reserve_back(CB_BX, PT);
    for (uint32_t t0 = 0; t0 < PT; t0 += 4) {
        const uint32_t n = (PT - t0 < 4) ? (PT - t0) : 4u;
        tile_regs_acquire();
        fpu_mul_init(CB_Q, CB_X);
        for (uint32_t j = 0; j < n; ++j) {
            fpu_mul(CB_Q, CB_X, t0 + j, t0 + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_BX);
        for (uint32_t j = 0; j < n; ++j) {
            pack_tile<true>(j, CB_BX, t0 + j);
        }
        tile_regs_release();
    }
    cb_push_back(CB_BX, PT);
    cb_wait_front(CB_BX, PT);

    // 2. Causal conv1d: conv_out[t] = w2*bx[t] + w1*bx[t-1] + w0*bx[t-2]; y[t] = C[t] * conv_out[t]
    for (uint32_t t = 0; t < PT; ++t) {
        tile_regs_acquire();
        mm_init_f<MathFidelity::LoFi>(CB_CONST, CB_BX);
        mm_f<MathFidelity::LoFi>(CB_CONST, CB_BX, CST_S1, t, 1);
        mm_f<MathFidelity::LoFi>(CB_CONST, CB_BX, CST_S2, t, 2);
        if (t > 0) {
            mm_f<MathFidelity::LoFi>(CB_CONST, CB_BX, CST_T1, t - 1, 1);
            mm_f<MathFidelity::LoFi>(CB_CONST, CB_BX, CST_T2, t - 1, 2);
        }
        load(CB_BX, t, 0);
        reconfig_data_format(CB_CONST, CB_KV);
        add_bcast_rows_init(CB_CONST, CB_KV);
        for (uint32_t tap = 0; tap < 3; ++tap) {
            add_tiles_bcast_rows(CB_CONST, CB_KV, CST_ZERO, 0, 3 + tap, tap);
        }
        mul_binary_tile_init();
        mul_binary_tile(0, 3, 0);
        mul_binary_tile(1, 4, 1);
        mul_binary_tile(2, 5, 2);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(0, 2, 0);
        load(CB_MSK, t, 1);
        fmul(0, 1, 0);
        tile_regs_commit();
        cb_reserve_back(CB_O16, 1);
        tile_regs_wait();
        pack_to(0, CB_O16, 0);
        tile_regs_release();
        cb_push_back(CB_O16, 1);
    }

    // 3. Hand off (bx_prev, bx_last) one-by-one to BRISC for exact conv_state (rows L-2, L-1)!
    tile_regs_acquire();
    if (t_last > 0) {
        load(CB_BX, t_last - 1, 0);
    } else {
        load(CB_CONST, CST_ZERO, 0);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O16, 1);
    tile_regs_wait();
    pack_to(0, CB_O16, 0);
    tile_regs_release();
    cb_push_back(CB_O16, 1);

    tile_regs_acquire();
    load(CB_BX, t_last, 0);
    tile_regs_commit();
    cb_reserve_back(CB_O16, 1);
    tile_regs_wait();
    pack_to(0, CB_O16, 0);
    tile_regs_release();
    cb_push_back(CB_O16, 1);

    cb_pop_front(CB_BX, PT);
    cb_pop_front(CB_Q, PT);
    cb_pop_front(CB_MSK, PT);
    cb_pop_front(CB_X, PT);
    cb_pop_front(CB_KV, 1);
}

NAT_OS void run_qknorm(const TOp& o) {
    cb_point(CB_Q, o.a[OA_Q], 2 * P_HD, T16);
    cb_point(CB_S16, o.a[OA_S16], 2 * (P_HD + 4), T16);
    cb_point(CB_IR, o.a[OA_IR], 2, T32);
    cb_point(CB_O16, o.a[OA_O16], 2 * P_HD, T16);

    for (uint32_t it = 0; it < o.nitems; ++it) {
        cb_wait_front(CB_Q, P_HD);
        cb_wait_front(CB_S16, P_HD + 4);

        // 1. sum(x^2) over 2 head_dim tiles
        tile_regs_acquire();
        mul_acc_init(CB_Q, CB_Q);
        mul_acc(CB_Q, CB_Q, 0, 0, 0);
        mul_acc(CB_Q, CB_Q, 1, 1, 0);
        tile_regs_commit();
        cb_reserve_back(CB_IR, 1);
        tile_regs_wait();
        pack_to(0, CB_IR, 0);
        tile_regs_release();
        cb_push_back(CB_IR, 1);
        cb_wait_front(CB_IR, 1);

        // 2. rstd = rsqrt(sum/64 + eps)
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi3>(CB_IR, CB_CONST);
        mm_f<MathFidelity::HiFi3>(CB_IR, CB_CONST, 0, CST_ONES, 0);
        fast_rsqrt_init();
        fast_rms_rsqrt<INV_64, EPS_RMS>(0);
        tile_regs_commit();
        cb_pop_front(CB_IR, 1);
        cb_reserve_back(CB_IR, 1);
        tile_regs_wait();
        pack_to(0, CB_IR, 0);
        tile_regs_release();
        cb_push_back(CB_IR, 1);
        cb_wait_front(CB_IR, 1);

        // 3. x_norm = x * rstd * w, then split-half RoPE:
        //    o0 = x0*cos0 + x1*sin0, o1 = x1*cos1 + x0*sin1
        tile_regs_acquire();
        fpu_mul_init(CB_Q, CB_IR);
        fpu_mul(CB_Q, CB_IR, 0, 0, 0);
        fpu_mul(CB_Q, CB_IR, 1, 0, 1);
        reconfig_data_format_srca(CB_S16);
        copy_init(CB_S16);
        copy_tile(CB_S16, 0, 2);  // w0
        copy_tile(CB_S16, 1, 3);  // w1
        fmul(0, 2, 0);            // x0 = x0 * rstd * w0
        fmul(1, 3, 1);            // x1 = x1 * rstd * w1
        reconfig_data_format_srca(CB_S16);
        copy_init(CB_S16);
        copy_tile(CB_S16, 2, 2);  // cos0
        copy_tile(CB_S16, 3, 3);  // cos1
        copy_tile(CB_S16, 4, 4);  // sin0 (-sin)
        copy_tile(CB_S16, 5, 5);  // sin1 (+sin)
        fmul(0, 2, 6);            // x0 * cos0
        fmul(1, 4, 7);            // x1 * sin0
        fadd(6, 7, 6);            // o0 in DST 6!
        fmul(1, 3, 7);            // x1 * cos1
        fmul(0, 5, 2);            // x0 * sin1
        fadd(7, 2, 7);            // o1 in DST 7!
        tile_regs_commit();

        cb_reserve_back(CB_O16, P_HD);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O16);
        pack_tile<true>(6, CB_O16, 0);
        pack_tile<true>(7, CB_O16, 1);
        tile_regs_release();
        cb_push_back(CB_O16, P_HD);

        cb_pop_front(CB_IR, 1);
        cb_pop_front(CB_Q, P_HD);
        cb_pop_front(CB_S16, P_HD + 4);
    }
}

// Compute 1 attention block over keys [k0 .. k0+nk-1] (nk <= 8) -> scores in CB_SS, m in CB_M[slot], l in CB_PL[slot]
NAT_OS void fattn_block_softmax(uint32_t k0, uint32_t nk, uint32_t slot) {
    // 1. S = Q @ K^T + mask (always reserve/push/pop full 8 tiles on CB_SS so wr_ptr == rd_ptr == cbase!)
    cb_reserve_back(CB_SS, 8u);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_Q, CB_KV, 1);
    for (uint32_t i = 0; i < nk; ++i) {
        for (uint32_t d = 0; d < P_HD; ++d) {
            mm_f<ATT_FID>(CB_Q, CB_KV, d, (k0 + i) * P_HD + d, i);
        }
    }
    add_acc_init(CB_MSK, CB_CONST);
    for (uint32_t i = 0; i < nk; ++i) {
        add_acc(CB_MSK, CB_CONST, k0 + i, CST_ZERO, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < nk; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, 8u);
    cb_wait_front(CB_SS, 8u);

    // 2. M = rowmax(S) -> ALWAYS pack at wr_ptr+0 (cb_push_back(CB_M, 1) advances wr_ptr!)
    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    tile_regs_acquire();
    for (uint32_t i = 0; i < nk; ++i) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, i, CST_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, 1);
    cb_wait_front(CB_M, slot + 1);

    // 3. P = exp(S - M[slot])
    reconfig_data_format(CB_SS, CB_M);
    sub_bcast_cols_init(CB_SS, CB_M);
    fast_exp_init();
    tile_regs_acquire();
    for (uint32_t i = 0; i < nk; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i, slot, i);
        fast_exp(i);
    }
    tile_regs_commit();
    cb_pop_front(CB_SS, 8u);
    cb_reserve_back(CB_SS, 8u);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < nk; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, 8u);
    cb_wait_front(CB_SS, 8u);

    // 4. l = rowsum(P) -> ALWAYS pack at wr_ptr+0!
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_SS);
    MATH((llk_math_matmul_init<MathFidelity::HiFi3, MM_THROTTLE, true>(CB_SS, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_CONST, 0, 1, 1, nk)));
    UNPACK(({
        for (uint32_t i = 0; i < nk; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_CONST, i, CST_ONES, 1, 1, nk);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::HiFi3, MM_THROTTLE, true>(0, 1, 1, nk)));
    if (PT <= 8) {
        fast_recip_init();
        fast_recip(0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_PL, 0);
    tile_regs_release();
    cb_push_back(CB_PL, 1);
    cb_wait_front(CB_PL, slot + 1);
}

NAT_OS void run_fattn(const TOp& o) {
    constexpr uint32_t KV_V = PT * P_HD;
    cb_point(CB_Q, o.a[OA_Q], 2 * P_HD, T16);
    cb_point(CB_KV, o.a[OA_KV], 2 * PT * P_HD, T16);
    cb_point(CB_MSK, o.a[OA_MSK], 2 * PT, T16);
    cb_point(CB_SS, o.a[OA_SS], 8, T16);
    cb_point(CB_M, o.a[OA_M], 2, T16);
    cb_point(CB_PL, o.a[OA_PL], 2, T32);
    cb_point(CB_OP, o.a[OA_OP], P_HD, T32);
    cb_point(CB_O16, o.a[OA_O16], 2 * P_HD, T16);

    cb_wait_front(CB_KV, 2 * PT * P_HD);

    for (uint32_t q = 0; q < o.nitems; ++q) {
        cb_wait_front(CB_Q, P_HD);
        cb_wait_front(CB_MSK, PT);

        if constexpr (PT <= 8) {
            cb_reserve_back(CB_M, 2);
            cb_reserve_back(CB_PL, 2);
            fattn_block_softmax(0, PT, 0);
            cb_push_back(CB_M, 1);
            cb_push_back(CB_PL, 1);

            cb_reserve_back(CB_O16, P_HD);
            tile_regs_acquire();
            reconfig_data_format(CB_KV, CB_SS);
            MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_KV, 0, P_HD, 1)));
            UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV, 0, P_HD, 1, PT)));
            UNPACK(({
                for (uint32_t i = 0; i < PT; ++i) {
                    llk_unpack_AB_matmul(CB_SS, CB_KV, i, KV_V + i * P_HD, P_HD, 1, PT);
                }
            }));
            MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, P_HD, 1, PT)));
            load(CB_PL, 0, 2);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            mul_binary_tile(1, 2, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_O16);
            pack_tile<true>(0, CB_O16, 0);
            pack_tile<true>(1, CB_O16, 1);
            tile_regs_release();
            cb_push_back(CB_O16, P_HD);

            cb_pop_front(CB_SS, 8u);
            cb_wait_front(CB_M, 2);
            cb_wait_front(CB_PL, 2);
            cb_pop_front(CB_M, 2);
            cb_pop_front(CB_PL, 2);
        } else {
            // Exact 2-block online softmax for PT > 8 (e.g. PT = 12: 8 + 4)
            constexpr uint32_t NK0 = 8;
            constexpr uint32_t NK1 = PT - 8;
            cb_reserve_back(CB_M, 2);
            cb_reserve_back(CB_PL, 2);
            fattn_block_softmax(0, NK0, 0);

            // O0 = P0 @ V0 -> fp32 CB_OP
            cb_reserve_back(CB_OP, P_HD);
            tile_regs_acquire();
            reconfig_data_format(CB_KV, CB_SS);
            MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_KV, 0, P_HD, 1)));
            UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV, 0, P_HD, 1, NK0)));
            UNPACK(({
                for (uint32_t i = 0; i < NK0; ++i) {
                    llk_unpack_AB_matmul(CB_SS, CB_KV, i, KV_V + i * P_HD, P_HD, 1, NK0);
                }
            }));
            MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, P_HD, 1, NK0)));
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_OP);
            pack_tile<true>(0, CB_OP, 0);
            pack_tile<true>(1, CB_OP, 1);
            tile_regs_release();
            cb_push_back(CB_OP, P_HD);
            cb_pop_front(CB_SS, 8u);

            // Block 1: keys [8 .. PT-1]
            fattn_block_softmax(NK0, NK1, 1);

            // Merge (O0, m0, l0) + (P1 @ V1, m1, l1) in fp32 DST!
            cb_wait_front(CB_OP, P_HD);
            cb_reserve_back(CB_O16, P_HD);
            tile_regs_acquire();
            // DST[0..1] = O1 = P1 @ V1
            reconfig_data_format(CB_KV, CB_SS);
            MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_KV, 0, P_HD, 1)));
            UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV, 0, P_HD, 1, NK1)));
            UNPACK(({
                for (uint32_t i = 0; i < NK1; ++i) {
                    llk_unpack_AB_matmul(CB_SS, CB_KV, i, KV_V + (NK0 + i) * P_HD, P_HD, 1, NK1);
                }
            }));
            MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, P_HD, 1, NK1)));
            // Broadcast col 0 of m0, m1 across all cols via bcast_cols
            reconfig_data_format(CB_CONST, CB_M);
            add_bcast_cols_init(CB_CONST, CB_M);
            add_tiles_bcast_cols(CB_CONST, CB_M, CST_ZERO, 0, 2);  // DST[2] = m0 (full row!)
            add_tiles_bcast_cols(CB_CONST, CB_M, CST_ZERO, 1, 3);  // DST[3] = m1 (full row!)
            fmax(2, 3, 4);                                         // DST[4] = m_tot
            fsub(2, 4, 2);                                         // m0 - m_tot <= 0
            fsub(3, 4, 3);                                         // m1 - m_tot <= 0
            fast_exp_init();
            fast_exp(2);                                           // DST[2] = e0 = exp(m0 - m_tot)
            fast_exp(3);                                           // DST[3] = e1 = exp(m1 - m_tot)
            load(CB_PL, 0, 4);                                     // l0
            load(CB_PL, 1, 5);                                     // l1
            fmul(4, 2, 4);                                         // l0 * e0
            fmul(5, 3, 5);                                         // l1 * e1
            fadd(4, 5, 4);                                         // l_tot
            fast_recip_init();
            fast_recip(4);                                         // DST[4] = 1 / l_tot
            fmul(2, 4, 2);                                         // w0 = e0 / l_tot
            fmul(3, 4, 3);                                         // w1 = e1 / l_tot
            load(CB_OP, 0, 5);                                     // O0[0]
            load(CB_OP, 1, 6);                                     // O0[1]
            fmul(0, 3, 0);                                         // O1[0] * w1
            fmul(1, 3, 1);                                         // O1[1] * w1
            fmul(5, 2, 5);                                         // O0[0] * w0
            fmul(6, 2, 6);                                         // O0[1] * w0
            fadd(0, 5, 0);                                         // O_tot[0]
            fadd(1, 6, 1);                                         // O_tot[1]
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_O16);
            pack_tile<true>(0, CB_O16, 0);
            pack_tile<true>(1, CB_O16, 1);
            tile_regs_release();
            cb_push_back(CB_O16, P_HD);

            cb_pop_front(CB_OP, P_HD);
            cb_pop_front(CB_SS, 8u);
            cb_pop_front(CB_M, 2);
            cb_pop_front(CB_PL, 2);
        }

        cb_pop_front(CB_Q, P_HD);
        cb_pop_front(CB_MSK, PT);
    }
    cb_pop_front(CB_KV, 2 * PT * P_HD);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_IN0, CB_W16, CB_O16);
    cb_wait_front(CB_CONST, CST_CONV_N);
    for (uint32_t op = 0; op < N_OPS; ++op) {
        TOp o{};
        read_opd(o);
        switch (o.kind) {
            case K_MM: run_mm(o); break;
            case K_RMS: run_rms(o); break;
            case K_SCONV: run_sconv(o); break;
            case K_QKNORM: run_qknorm(o); break;
            case K_FATTN: run_fattn(o); break;
            default: break;
        }
    }
    cb_pop_front(CB_CONST, CST_CONV_N);
}
