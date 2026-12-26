// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (LBV2_PREFIX) TRISC: 36L Qwen3-VL-4B Causal Prefill + Fused QK-RoPE + 2-Row FlashAttn + DeepStack!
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
#include "lp_defs.hpp"

using namespace lbv2;
using namespace lp;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t EPS_V = get_compile_time_arg_val(CT_EPS_V);
constexpr uint32_t INV_VD = get_compile_time_arg_val(CT_INV_VD);
constexpr uint32_t INV_HD = get_compile_time_arg_val(CT_INV_HD);

#ifdef LBV2_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(LBV2_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
constexpr MathFidelity FAST_FID = (MM_FID == MathFidelity::HiFi2 || MM_FID == MathFidelity::LoFi)
                                      ? MathFidelity::LoFi
                                      : MM_FID;
#ifdef LBV2_ATT_FID
constexpr MathFidelity ATT_FID_CFG = static_cast<MathFidelity>(LBV2_ATT_FID);
#else
constexpr MathFidelity ATT_FID_CFG = MathFidelity::HiFi2;
#endif
constexpr MathFidelity ATT_FAST = (ATT_FID_CFG == MathFidelity::HiFi2 || ATT_FID_CFG == MathFidelity::LoFi)
                                      ? MathFidelity::LoFi
                                      : ATT_FID_CFG;

ALWI void fast_silu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::lb_silu_fast_init)); }
ALWI void fast_silu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, lb_silu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::lb_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, lb_recip_fast, (DST_ACCUM_MODE), idst, vm));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::lb_rsqrt_fast_init)); }
template <uint32_t SCALE_BITS, uint32_t EPS_BITS>
ALWI void fast_rms_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, lb_rms_rsqrt_fast, (SCALE_BITS, EPS_BITS, DST_ACCUM_MODE), idst,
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
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi4>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void mul_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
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

LB_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

template <MathFidelity FID>
LB_NOINL void mm_k(uint32_t rp, uint32_t kt, uint32_t pc, uint32_t nq, bool wait_in0) {
    reconfig_data_format(CB_W8, CB_IN08);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(CB_IN08, CB_W8, 0, 2, rp)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN08, CB_W8, 0, 2, rp, kt)));
    const uint32_t pt = 2 * pc;
    for (uint32_t q = 0; q < nq; ++q) {
        if (wait_in0) {
            cb_wait_front(CB_IN08, rp * pc * (q + 1));
        }
        cb_wait_front(CB_W8, pt);
        UNPACK(({
            for (uint32_t k = 0; k < pc; ++k) {
                llk_unpack_AB_matmul(CB_IN08, CB_W8, q * pc + k, 2 * k, 2, rp, kt);
            }
        }));
        MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, 2, rp, pc)));
        cb_pop_front(CB_W8, pt);
    }
}

struct TOp {
    uint32_t kind, what, layer, rpb, kt, piece, np, p0, epi, w_slots, qk_n, qk_0, v_n;
    uint32_t a[OA_N];
};

LB_OS void read_opd(TOp& o) {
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

LB_OS void run_vqkv_fused(const TOp& o) {
    const uint32_t rp = o.rpb, kt = o.kt, pc = o.piece, nq = kt / pc;
    const uint32_t n16 = 8 + 8 * rp;
    cb_point(CB_S16, o.a[OA_S16], n16, T16);
    cb_point(CB_M, o.a[OA_Q], V_HD * rp, T16);
    cb_point(CB_SCR, o.a[OA_SCR], rp, T32);
    cb_point(CB_O8, o.a[OA_O8], 8 * rp, T8);

    cb_wait_front(CB_S16, n16);

    for (uint32_t hi = 0; hi < o.qk_n; ++hi) {
        const uint32_t hs = o.qk_0 + hi;
        const bool is_q = (hs < V_HQ);
        const uint32_t w_off = is_q ? 0u : 4u;

        cb_reserve_back(CB_M, V_HD * rp);
        tile_regs_acquire();
        mm_k<FAST_FID>(rp, kt, pc, nq, hi == 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_M);
        for (uint32_t r = 0; r < rp; ++r) {
            pack_tile<true>(2 * r + 0, CB_M, r * V_HD + 0);
            pack_tile<true>(2 * r + 1, CB_M, r * V_HD + 1);
        }
        tile_regs_release();

        tile_regs_acquire();
        mm_k<FAST_FID>(rp, kt, pc, nq, false);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_M);
        for (uint32_t r = 0; r < rp; ++r) {
            pack_tile<true>(2 * r + 0, CB_M, r * V_HD + 2);
            pack_tile<true>(2 * r + 1, CB_M, r * V_HD + 3);
        }
        tile_regs_release();
        cb_push_back(CB_M, V_HD * rp);
        cb_wait_front(CB_M, V_HD * rp);

        cb_point(CB_D32, o.a[OA_D], rp, T32);
        cb_reserve_back(CB_D32, rp);
        tile_regs_acquire();
        mul_acc2_init(CB_M, CB_M);
        for (uint32_t r = 0; r < rp; ++r) {
            for (uint32_t d = 0; d < V_HD; ++d) mul_acc2(CB_M, CB_M, r * V_HD + d, r * V_HD + d, r);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_D32);
        for (uint32_t r = 0; r < rp; ++r) pack_tile<true>(r, CB_D32, r);
        tile_regs_release();
        cb_push_back(CB_D32, rp);
        cb_wait_front(CB_D32, rp);

        cb_reserve_back(CB_SCR, rp);
        tile_regs_acquire();
        reconfig_data_format(CB_CONST, CB_D32);
        MATH((llk_math_matmul_init<MathFidelity::HiFi3, MM_THROTTLE, true>(CB_D32, CB_CONST, 0, 1, rp)));
        UNPACK((llk_unpack_AB_matmul_init(CB_D32, CB_CONST, 0, 1, rp, 1)));
        UNPACK((llk_unpack_AB_matmul(CB_D32, CB_CONST, 0, CST_ONES, 1, rp, 1)));
        MATH((llk_math_matmul<MathFidelity::HiFi3, MM_THROTTLE, true>(0, 1, rp, 1)));
        fast_rsqrt_init();
        for (uint32_t r = 0; r < rp; ++r) fast_rms_rsqrt<INV_HD, EPS_V>(r);
        tile_regs_commit();
        cb_pop_front(CB_D32, rp);
        tile_regs_wait();
        pack_reconfig_data_format(CB_SCR);
        for (uint32_t r = 0; r < rp; ++r) pack_tile<true>(r, CB_SCR, r);
        tile_regs_release();
        cb_push_back(CB_SCR, rp);
        cb_wait_front(CB_SCR, rp);

        cb_point(CB_D32, o.a[OA_D], 8, T32);
        cb_point(CB_OP, o.a[OA_OP], 8, T16);
        for (uint32_t r0 = 0; r0 < rp; r0 += 2) {
            const uint32_t nr = (rp - r0 < 2) ? 1u : 2u;
            const uint32_t nt = 4 * nr;

            cb_reserve_back(CB_D32, nt);
            tile_regs_acquire();
            fpu_mul_init(CB_SCR, CB_S16);
            for (uint32_t r = 0; r < nr; ++r) {
                for (uint32_t d = 0; d < 4; ++d) fpu_mul(CB_SCR, CB_S16, r0 + r, w_off + d, r * 4 + d);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_D32);
            for (uint32_t i = 0; i < nt; ++i) pack_tile<true>(i, CB_D32, i);
            tile_regs_release();
            cb_push_back(CB_D32, nt);
            cb_wait_front(CB_D32, nt);

            cb_reserve_back(CB_OP, nt);
            tile_regs_acquire();
            fpu_mul_init(CB_M, CB_D32);
            for (uint32_t i = 0; i < nt; ++i) fpu_mul(CB_M, CB_D32, r0 * 4 + i, i, i);
            tile_regs_commit();
            cb_pop_front(CB_D32, nt);
            tile_regs_wait();
            pack_reconfig_data_format(CB_OP);
            for (uint32_t i = 0; i < nt; ++i) pack_tile<true>(i, CB_OP, i);
            tile_regs_release();
            cb_push_back(CB_OP, nt);
            cb_wait_front(CB_OP, nt);

            cb_reserve_back(CB_O8, nt);
            tile_regs_acquire();
            mul_acc2_init(CB_OP, CB_S16);
            for (uint32_t r = 0; r < nr; ++r) {
                const uint32_t cs_base = 8 + 8 * (r0 + r);
                for (uint32_t d = 0; d < 2; ++d) {
                    mul_acc2(CB_OP, CB_S16, r * 4 + d, cs_base + d, r * 4 + d);
                    mul_acc2(CB_OP, CB_S16, r * 4 + d + 2, cs_base + 4 + d, r * 4 + d);
                    mul_acc2(CB_OP, CB_S16, r * 4 + d + 2, cs_base + d + 2, r * 4 + d + 2);
                    mul_acc2(CB_OP, CB_S16, r * 4 + d, cs_base + 6 + d, r * 4 + d + 2);
                }
            }
            tile_regs_commit();
            cb_pop_front(CB_OP, nt);
            tile_regs_wait();
            pack_reconfig_data_format(CB_O8);
            for (uint32_t i = 0; i < nt; ++i) pack_tile<true>(i, CB_O8, i);
            tile_regs_release();
            cb_push_back(CB_O8, nt);
        }
        cb_pop_front(CB_SCR, rp);
        cb_pop_front(CB_M, V_HD * rp);
    }

    for (uint32_t vi = 0; vi < o.v_n; ++vi) {
        tile_regs_acquire();
        mm_k<FAST_FID>(rp, kt, pc, nq, (o.qk_n == 0 && vi == 0));
        tile_regs_commit();
        cb_reserve_back(CB_O8, 2 * rp);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O8);
        for (uint32_t i = 0; i < 2 * rp; ++i) pack_tile<true>(i, CB_O8, i);
        tile_regs_release();
        cb_push_back(CB_O8, 2 * rp);
    }

    cb_pop_front(CB_S16, n16);
    cb_pop_front(CB_IN08, rp * kt);
}

LB_OS void run_mm(const TOp& o) {
    const uint32_t rp = o.rpb, kt = o.kt, pc = o.piece, nq = kt / pc;
    cb_point(CB_IN08, o.a[OA_IN0], nq * rp * pc, T8);
    cb_point(CB_W8, o.a[OA_W], o.w_slots * 2 * pc, T8);
    if (o.what == W_VQKV) {
        run_vqkv_fused(o);
        return;
    }

    const bool is_gu = (o.what == W_VGU);
    const uint32_t ocb = is_gu ? CB_O8 : CB_O16;
    const uint32_t nout = is_gu ? rp : (2 * rp);
    const uint32_t nres = (o.epi == E_RES) ? (2 * rp) : 0;
    if (nres) {
        cb_point(CB_RES16, o.a[OA_S32], 4 * rp, T16);
    }
    cb_point(ocb, o.a[is_gu ? OA_O8 : OA_O16], 4 * rp, is_gu ? T8 : T16);

    for (uint32_t s = 0; s < o.np; ++s) {
        if (nres) cb_wait_front(CB_RES16, nres);
        tile_regs_acquire();
        if (nres) {
            reconfig_data_format_srca(CB_RES16);
            copy_init(CB_RES16);
            for (uint32_t i = 0; i < nres; ++i) copy_tile(CB_RES16, i, i);
        }
        mm_k<FAST_FID>(rp, kt, pc, nq, s == 0);
        if (is_gu) {
            fast_silu_init();
            for (uint32_t r = 0; r < rp; ++r) fast_silu(2 * r + 1);
            mul_binary_tile_init();
            for (uint32_t r = 0; r < rp; ++r) mul_binary_tile(2 * r, 2 * r + 1, 2 * r);
        }
        tile_regs_commit();
        if (nres) cb_pop_front(CB_RES16, nres);

        cb_reserve_back(ocb, nout);
        tile_regs_wait();
        pack_reconfig_data_format(ocb);
        if (is_gu) {
            for (uint32_t r = 0; r < rp; ++r) pack_tile<true>(2 * r, ocb, r);
        } else {
            for (uint32_t i = 0; i < nout; ++i) pack_tile<true>(i, ocb, i);
        }
        tile_regs_release();
        cb_push_back(ocb, nout);
    }
    cb_pop_front(CB_IN08, rp * kt);
}

LB_HOT void run_norm(const TOp& o) {
    cb_point(CB_X16, o.a[OA_X32], V_NORM_K, T16);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], NCG_V, T32);
    cb_point(CB_STAT, o.a[OA_D], 1, T32);
    cb_point(CB_O8, o.a[OA_O8], V_NORM_K, T8);

    cb_wait_front(CB_X16, V_NORM_K);
    tile_regs_acquire();
    mul_acc_init(CB_X16, CB_X16);
    for (uint32_t k = 0; k < V_NORM_K; ++k) mul_acc(CB_X16, CB_X16, k, k, 0);
    tile_regs_commit();
    cb_reserve_back(CB_STAT, 1);
    tile_regs_wait();
    pack_to(0, CB_STAT, 0);
    tile_regs_release();
    cb_push_back(CB_STAT, 1);

    cb_wait_front(CB_R, NCG_V);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi3>(CB_R, CB_CONST);
    for (uint32_t g = 0; g < NCG_V; ++g) mm_f<MathFidelity::HiFi3>(CB_R, CB_CONST, g, CST_ONES, 0);
    fast_rsqrt_init();
    fast_rms_rsqrt<INV_VD, EPS_V>(0);
    tile_regs_commit();
    cb_pop_front(CB_R, NCG_V);
    cb_reserve_back(CB_SCR, 1);
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    tile_regs_release();
    cb_push_back(CB_SCR, 1);
    cb_wait_front(CB_SCR, 1);

    for (uint32_t k0 = 0; k0 < V_NORM_K; k0 += 5) {
        tile_regs_acquire();
        fpu_mul_init(CB_X16, CB_SCR);
        for (uint32_t j = 0; j < 5; ++j) fpu_mul(CB_X16, CB_SCR, k0 + j, 0, j);
        tile_regs_commit();
        cb_reserve_back(CB_O8, 5);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O8);
        for (uint32_t j = 0; j < 5; ++j) pack_tile<true>(j, CB_O8, j);
        tile_regs_release();
        cb_push_back(CB_O8, 5);
    }
    cb_pop_front(CB_SCR, 1);
    cb_pop_front(CB_X16, V_NORM_K);
}

LB_HOT void flash_chunk_2rows(uint32_t q_base, uint32_t t0, uint32_t n, uint32_t c_idx, uint32_t ss_addr) {
    constexpr uint32_t KV_V = PT * V_HD;
    cb_point(CB_SS, ss_addr, 2 * n, T16);
    cb_reserve_back(CB_SS, 2 * n);

    pack_reconfig_data_format(CB_SS);
    for (uint32_t j0 = 0; j0 < n; j0 += 4) {
        const uint32_t nc = (n - j0 < 4) ? (n - j0) : 4u;
        tile_regs_acquire();
        reconfig_data_format(CB_KV8, CB_Q);
        MATH((llk_math_matmul_init<ATT_FAST, MM_THROTTLE, true>(CB_Q, CB_KV8, 1, nc, 2)));
        UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV8, 1, nc, 2, V_HD)));
        UNPACK(({
            for (uint32_t d = 0; d < V_HD; ++d) {
                llk_unpack_AB_matmul(CB_Q, CB_KV8, q_base + d, d * PT + t0 + j0, nc, 2, V_HD);
            }
        }));
        MATH((llk_math_matmul<ATT_FAST, MM_THROTTLE, true>(0, nc, 2, V_HD)));
        add_acc_init(CB_MSK, CB_CONST);
        for (uint32_t rr = 0; rr < 2; ++rr) {
            for (uint32_t jj = 0; jj < nc; ++jj) {
                add_acc(CB_MSK, CB_CONST, rr * PT + t0 + j0 + jj, CST_ZERO, rr * nc + jj);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t rr = 0; rr < 2; ++rr) {
            for (uint32_t jj = 0; jj < nc; ++jj) {
                pack_tile<true>(rr * nc + jj, CB_SS, rr * n + j0 + jj);
            }
        }
        tile_regs_release();
    }
    cb_push_back(CB_SS, 2 * n);
    cb_wait_front(CB_SS, 2 * n);

    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 2);
    tile_regs_acquire();
    for (uint32_t rr = 0; rr < 2; ++rr) {
        for (uint32_t i = 0; i < n; ++i) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, rr * n + i, CST_ONES, rr);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_M);
    pack_tile<true>(0, CB_M, 0);
    pack_tile<true>(1, CB_M, 1);
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, 2);
    cb_wait_front(CB_M, (c_idx + 1) * 2);

    reconfig_data_format(CB_SS, CB_M);
    pack_reconfig_data_format(CB_SS);
    sub_bcast_cols_init(CB_SS, CB_M);
    exp_tile_init<true>();
    for (uint32_t rr = 0; rr < 2; ++rr) {
        const uint32_t m_idx = c_idx * 2 + rr;
        tile_regs_acquire();
        sub_tiles_bcast_cols(CB_SS, CB_M, 0, m_idx, 0);
        for (uint32_t i = 0; i + 1 < n; ++i) {
            sub_tiles_bcast_cols(CB_SS, CB_M, i + 1, m_idx, i + 1);
            exp_tile<true>(i);
        }
        exp_tile<true>(n - 1);
        tile_regs_commit();
        cb_pop_front(CB_SS, n);
        cb_reserve_back(CB_SS, n);
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) pack_tile<true>(i, CB_SS, i);
        tile_regs_release();
        cb_push_back(CB_SS, n);
    }
    cb_wait_front(CB_SS, 2 * n);

    cb_reserve_back(CB_OP, 2 * V_HD);
    tile_regs_acquire();
    reconfig_data_format(CB_KV8, CB_SS);
    MATH((llk_math_matmul_init<ATT_FAST, MM_THROTTLE, true>(CB_SS, CB_KV8, 0, V_HD, 2)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV8, 0, V_HD, 2, n)));
    UNPACK(({
        for (uint32_t i = 0; i < n; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_KV8, i, KV_V + (t0 + i) * V_HD, V_HD, 2, n);
        }
    }));
    MATH((llk_math_matmul<ATT_FAST, MM_THROTTLE, true>(0, V_HD, 2, n)));
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OP);
    for (uint32_t i = 0; i < 2 * V_HD; ++i) pack_tile<true>(i, CB_OP, i);
    tile_regs_release();
    cb_push_back(CB_OP, 2 * V_HD);

    cb_reserve_back(CB_PL, 2);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_SS);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_SS, CB_CONST, 0, 1, 2)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_CONST, 0, 1, 2, n)));
    UNPACK(({
        for (uint32_t i = 0; i < n; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_CONST, i, CST_ONES, 1, 2, n);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, 1, 2, n)));
    tile_regs_commit();
    cb_pop_front(CB_SS, 2 * n);
    tile_regs_wait();
    pack_reconfig_data_format(CB_PL);
    pack_tile<true>(0, CB_PL, 0);
    pack_tile<true>(1, CB_PL, 1);
    tile_regs_release();
    cb_push_back(CB_PL, 2);
}

LB_HOT void merge_2rows(uint32_t np) {
    cb_wait_front(CB_M, np * 2);
    cb_wait_front(CB_OP, np * 2 * V_HD);
    cb_wait_front(CB_PL, np * 2);

    cb_reserve_back(CB_D, 2 * np);
    for (uint32_t rr = 0; rr < 2; ++rr) {
        tile_regs_acquire();
        reconfig_data_format_srca(CB_M);
        copy_init(CB_M);
        copy_tile(CB_M, rr, 0);
        for (uint32_t c = 0; c < np; ++c) copy_tile(CB_M, c * 2 + rr, 1 + c);
        binary_max_tile_init();
        for (uint32_t c = 1; c < np; ++c) binary_max_tile(0, 1 + c, 0, VectorMode::C);
        sub_binary_tile_init();
        for (uint32_t c = 0; c < np; ++c) sub_binary_tile(1 + c, 0, 1 + c, VectorMode::C);
        exp_tile_init<true>();
        for (uint32_t c = 0; c < np; ++c) exp_tile<true>(1 + c, VectorMode::C);
        reconfig_data_format_srca(CB_PL);
        copy_init(CB_PL);
        for (uint32_t c = 0; c < np; ++c) copy_tile(CB_PL, c * 2 + rr, 4 + c);
        mul_binary_tile_init();
        for (uint32_t c = 0; c < np; ++c) mul_binary_tile(4 + c, 1 + c, 4 + c, VectorMode::C);
        add_binary_tile_init();
        for (uint32_t c = 1; c < np; ++c) add_binary_tile(4, 4 + c, 4, VectorMode::C);
        fast_recip_init();
        fast_recip(4, VectorMode::C);
        mul_binary_tile_init();
        for (uint32_t c = 0; c < np; ++c) mul_binary_tile(1 + c, 4, 1 + c, VectorMode::C);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_D);
        for (uint32_t c = 0; c < np; ++c) pack_tile<true>(1 + c, CB_D, rr * np + c);
        tile_regs_release();
    }
    cb_push_back(CB_D, 2 * np);
    cb_wait_front(CB_D, 2 * np);

    cb_reserve_back(CB_O8, 2 * V_HD);
    tile_regs_acquire();
    mul_bcast_cols_acc2_init(CB_OP, CB_D);
    for (uint32_t rr = 0; rr < 2; ++rr) {
        for (uint32_t c = 0; c < np; ++c) {
            for (uint32_t d = 0; d < V_HD; ++d) {
                mul_bcast_cols_acc2(CB_OP, CB_D, c * 2 * V_HD + rr * V_HD + d, rr * np + c, rr * V_HD + d);
            }
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_O8);
    for (uint32_t i = 0; i < 2 * V_HD; ++i) pack_tile<true>(i, CB_O8, i);
    tile_regs_release();
    cb_push_back(CB_O8, 2 * V_HD);

    cb_pop_front(CB_D, 2 * np);
    cb_pop_front(CB_M, np * 2);
    cb_pop_front(CB_OP, np * 2 * V_HD);
    cb_pop_front(CB_PL, np * 2);
}

LB_OS void run_attn(const TOp& o) {
    constexpr uint32_t NP = ceil_div(PT, 8);
    cb_point(CB_Q, o.a[OA_Q], 2 * V_GQA * V_HD, T8);
    cb_point(CB_KV8, o.a[OA_KV], 2 * PT * V_HD, T8);
    cb_point(CB_MSK, o.a[OA_MSK], 2 * PT, T16);
    cb_point(CB_M, o.a[OA_M], NP * 2, T16);
    cb_point(CB_PL, o.a[OA_PL], NP * 2, T32);
    cb_point(CB_OP, o.a[OA_OP], NP * 2 * V_HD, T16);
    cb_point(CB_D, o.a[OA_D], 2 * NP, T16);
    cb_point(CB_O8, o.a[OA_O8], 2 * 2 * V_HD, T8);

    cb_wait_front(CB_KV8, 2 * PT * V_HD);
    cb_wait_front(CB_MSK, 2 * PT);
    for (uint32_t hh = 0; hh < V_GQA; ++hh) {
        cb_wait_front(CB_Q, 2 * V_HD);
        uint32_t c_idx = 0;
        for (uint32_t t0 = 0; t0 < PT; t0 += 8, ++c_idx) {
            const uint32_t n = (PT - t0 < 8) ? (PT - t0) : 8u;
            flash_chunk_2rows(0, t0, n, c_idx, o.a[OA_SS]);
        }
        cb_pop_front(CB_Q, 2 * V_HD);
        merge_2rows(NP);
    }
    cb_pop_front(CB_KV8, 2 * PT * V_HD);
    cb_pop_front(CB_MSK, 2 * PT);
}

LB_OS void run_embed(const TOp& o) {
    cb_point(CB_S16, o.a[OA_S16], 20, T16);
    cb_point(CB_O16, o.a[OA_O16], 8, T16);
    cb_wait_front(CB_S16, 20);
    for (uint32_t t0 = 0; t0 < 20; t0 += 4) {
        tile_regs_acquire();
        reconfig_data_format_srca(CB_S16);
        copy_init(CB_S16);
        for (uint32_t j = 0; j < 4; ++j) copy_tile(CB_S16, t0 + j, j);
        tile_regs_commit();
        cb_reserve_back(CB_O16, 4);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O16);
        for (uint32_t j = 0; j < 4; ++j) pack_tile<true>(j, CB_O16, j);
        tile_regs_release();
        cb_push_back(CB_O16, 4);
    }
    cb_pop_front(CB_S16, 20);
}

LB_OS void run_deepstack(const TOp& o) {
    cb_point(CB_X16, o.a[OA_X32], 20, T16);
    cb_point(CB_S16, o.a[OA_S16], 20, T16);
    cb_point(CB_O16, o.a[OA_O16], 8, T16);
    cb_wait_front(CB_X16, 20);
    cb_wait_front(CB_S16, 20);
    for (uint32_t t0 = 0; t0 < 20; t0 += 4) {
        tile_regs_acquire();
        add_acc_init(CB_X16, CB_S16);
        for (uint32_t j = 0; j < 4; ++j) add_acc(CB_X16, CB_S16, t0 + j, t0 + j, j);
        tile_regs_commit();
        cb_reserve_back(CB_O16, 4);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O16);
        for (uint32_t j = 0; j < 4; ++j) pack_tile<true>(j, CB_O16, j);
        tile_regs_release();
        cb_push_back(CB_O16, 4);
    }
    cb_pop_front(CB_X16, 20);
    cb_pop_front(CB_S16, 20);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN08, CB_W8, CB_O8);
    cb_wait_front(CB_CONST, CST_N_BASE);
    TOp o;
    for (uint32_t op = 0; op < N_OPS; ++op) {
        read_opd(o);
        switch (o.kind) {
            case K_MM: run_mm(o); break;
            case K_NORM: run_norm(o); break;
            case K_ATTN: run_attn(o); break;
            case K_EMBED: run_embed(o); break;
            case K_DEEPSTACK: run_deepstack(o); break;
            default: break;
        }
    }
    cb_pop_front(CB_CONST, CST_N_BASE);
}
