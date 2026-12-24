// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (DM05_PREFIX) TRISC v2.1:
//   - bf16 XN_V & CTX_V (preserves Gemma3-4B outlier precision!) + bfp8 H_V & K/V caches & all 34 arenas
//   - Balanced fused W_VQKV + QK-Norm + Sliding/Full RoPE
//   - Fused W_VPOST_ATTN+RMS2 & W_VPOST_MLP+RMS1
//   - ROW_MOP=true + k_steps on ALL matmuls, [d, t] FlashAttn + VectorMode::C merge!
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
#include "dp_defs.hpp"

using namespace dm05;
using namespace dp;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t EPS_V = get_compile_time_arg_val(CT_EPS_V);
constexpr uint32_t INV_VD = get_compile_time_arg_val(CT_INV_VD);
constexpr uint32_t INV_HD = get_compile_time_arg_val(CT_INV_HD);

#ifdef DM05_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(DM05_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
#ifdef DP_HIFI2
constexpr MathFidelity MLP_FID = MM_FID;
#else
constexpr MathFidelity MLP_FID = (MM_FID == MathFidelity::HiFi2 || MM_FID == MathFidelity::LoFi)
                                     ? MathFidelity::LoFi
                                     : MM_FID;
#endif
#ifdef DP_LOFI_ALL
constexpr MathFidelity QKV_FID = MLP_FID;
constexpr MathFidelity VO_FID = MLP_FID;
constexpr MathFidelity ATT_FID = MLP_FID;
#else
constexpr MathFidelity QKV_FID = MM_FID;
constexpr MathFidelity VO_FID = MM_FID;
#ifdef DM05_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(DM05_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif
#endif

ALWI void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::dm_gelu_deg4_init)); }
ALWI void fast_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, dm_gelu_deg4, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::dm_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, dm_recip_fast, (DST_ACCUM_MODE), idst, vm));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::dm_rsqrt_fast_init)); }
template <uint32_t SCALE_BITS, uint32_t EPS_BITS>
ALWI void fast_rms_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, dm_rms_rsqrt_fast, (SCALE_BITS, EPS_BITS, DST_ACCUM_MODE), idst,
        VectorMode::RC));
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

DM_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
DM_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

template <MathFidelity FID>
DM_NOINL void mm_k(
    uint32_t icb, uint32_t wcb, uint32_t ct, uint32_t rp, uint32_t kt, uint32_t pc, uint32_t nq, bool wait_in0) {
    reconfig_data_format(wcb, icb);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(icb, wcb, 0, ct, rp)));
    UNPACK((llk_unpack_AB_matmul_init(icb, wcb, 0, ct, rp, kt)));
    const uint32_t pt = ct * pc;
    for (uint32_t q = 0; q < nq; ++q) {
        if (wait_in0) {
            cb_wait_front(icb, rp * pc * (q + 1));
        }
        cb_wait_front(wcb, pt);
        UNPACK(({
            for (uint32_t k = 0; k < pc; ++k) {
                llk_unpack_AB_matmul(icb, wcb, q * pc + k, ct * k, ct, rp, kt);
            }
        }));
        MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, ct, rp, pc)));
        cb_pop_front(wcb, pt);
    }
}

struct TOp {
    uint32_t kind, what, layer, rpb, kt, piece, np, p0, ct, epi, wbf16, in0_8, w_slots, colx;
    uint32_t a[OA_N];
};

DM_OS void read_opd(TOp& o) {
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

DM_NOINL void apply_qk_norm_rope(uint32_t rp, bool is_q) {
    cb_wait_front(CB_HEAD, V_HD * rp);
    const uint32_t w_off = is_q ? 0u : V_HD;
    const uint32_t ocb = is_q ? CB_O16 : CB_O8;
    // ct=4 quad layout: quad 0 = [r*4 + 0..3], quad 1 = [4*rp + r*4 + 0..3]
    auto hidx = [rp](uint32_t r, uint32_t d, uint32_t half) -> uint32_t { return half * (4 * rp) + r * 4 + d; };

    for (uint32_t r = 0; r < rp; ++r) {
        tile_regs_acquire();
        mul_acc_init(CB_HEAD, CB_HEAD);
        for (uint32_t d = 0; d < 4; ++d) {
            const uint32_t ia = hidx(r, d, 0);
            const uint32_t ib = hidx(r, d, 1);
            mul_acc(CB_HEAD, CB_HEAD, ia, ia, 0);
            mul_acc(CB_HEAD, CB_HEAD, ib, ib, 0);
        }
        tile_regs_commit();
        cb_reserve_back(CB_SUM32, 1);
        tile_regs_wait();
        pack_to(0, CB_SUM32, 0);
        tile_regs_release();
        cb_push_back(CB_SUM32, 1);
        cb_wait_front(CB_SUM32, 1);

        tile_regs_acquire();
        reconfig_data_format(CB_CONST, CB_SUM32);
        MATH((llk_math_matmul_init<MathFidelity::HiFi3, MM_THROTTLE, true>(CB_SUM32, CB_CONST, 0, 1, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_SUM32, CB_CONST, 0, 1, 1, 1)));
        UNPACK((llk_unpack_AB_matmul(CB_SUM32, CB_CONST, 0, CST_ONES, 1, 1, 1)));
        MATH((llk_math_matmul<MathFidelity::HiFi3, MM_THROTTLE, true>(0, 1, 1, 1)));
        fast_rsqrt_init();
        fast_rms_rsqrt<INV_HD, EPS_V>(0);
        tile_regs_commit();
        cb_pop_front(CB_SUM32, 1);
        cb_reserve_back(CB_SCR, 1);
        tile_regs_wait();
        pack_to(0, CB_SCR, 0);
        tile_regs_release();
        cb_push_back(CB_SCR, 1);
        cb_wait_front(CB_SCR, 1);

        const uint32_t cos_base = 16 + r * V_HD;
        const uint32_t sin_base = 16 + (rp + r) * V_HD;
        for (uint32_t d = 0; d < 4; ++d) {
            const uint32_t ia = hidx(r, d, 0);
            const uint32_t ib = hidx(r, d, 1);
            tile_regs_acquire();
            fpu_mul_init(CB_HEAD, CB_SCR);
            fpu_mul(CB_HEAD, CB_SCR, ia, 0, 0);
            fpu_mul(CB_HEAD, CB_SCR, ib, 0, 1);
            reconfig_data_format_srca(CB_S16);
            copy_init(CB_S16);
            copy_tile(CB_S16, w_off + d, 2);
            copy_tile(CB_S16, w_off + d + 4, 3);
            copy_tile(CB_S16, cos_base + d, 4);
            copy_tile(CB_S16, cos_base + d + 4, 5);
            copy_tile(CB_S16, sin_base + d, 6);
            copy_tile(CB_S16, sin_base + d + 4, 7);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            mul_binary_tile(1, 3, 1);
            mul_binary_tile(1, 6, 6);
            mul_binary_tile(1, 5, 1);
            mul_binary_tile(0, 7, 7);
            mul_binary_tile(0, 4, 0);
            add_binary_tile_init();
            add_binary_tile(0, 6, 0);
            add_binary_tile(1, 7, 1);
            tile_regs_commit();

            cb_reserve_back(ocb, 2);
            tile_regs_wait();
            pack_reconfig_data_format(ocb);
            pack_tile<true>(0, ocb, 0);
            pack_tile<true>(1, ocb, 1);
            tile_regs_release();
            cb_push_back(ocb, 2);
        }
        cb_pop_front(CB_SCR, 1);
    }
    cb_pop_front(CB_HEAD, V_HD * rp);
}

template <MathFidelity FID>
DM_NOINL void mm_k_sub(
    uint32_t icb,
    uint32_t wcb,
    uint32_t ct,
    uint32_t rp,
    uint32_t r0_sub,
    uint32_t nr,
    uint32_t kt,
    uint32_t pc,
    uint32_t nq,
    bool wait_in0,
    bool wait_w) {
    reconfig_data_format(wcb, icb);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(icb, wcb, 0, ct, nr)));
    UNPACK((llk_unpack_AB_matmul_init(icb, wcb, 0, ct, nr, kt)));
    const uint32_t pt = ct * pc;
    for (uint32_t q = 0; q < nq; ++q) {
        if (wait_in0) {
            cb_wait_front(icb, rp * pc * (q + 1));
        }
        if (wait_w) {
            cb_wait_front(wcb, (q + 1) * pt);
        }
        UNPACK(({
            for (uint32_t k = 0; k < pc; ++k) {
                llk_unpack_AB_matmul(icb, wcb, r0_sub * kt + q * pc + k, q * pt + ct * k, ct, nr, kt);
            }
        }));
        MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, ct, nr, pc)));
    }
}

// Balanced Fused ct=4 W_VQKV + QK-Norm + Sliding/Full RoPE
DM_OS void run_vqkv_fused(const TOp& o) {
    const uint32_t rp = o.rpb, kt = o.kt, pc = o.piece, nq = kt / pc, pt = 4 * pc;
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const uint32_t n16 = 16 + 2 * rp * V_HD;
    cb_point(CB_IN0, o.a[OA_IN0], nq * rp * pc, T16);
    cb_point(wcb, o.a[OA_W], o.w_slots * pt, o.wbf16 ? T16 : T8);
    cb_point(CB_HEAD, o.a[OA_HEAD], V_HD * rp, T16);
    cb_point(CB_S16, o.a[OA_S16], n16, T16);
    cb_point(CB_SUM32, o.a[OA_D], 2, T32);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_O16, o.a[OA_O16], 4 * rp, T16);
    cb_point(CB_O8, o.a[OA_O8], 16, T8);

    auto do_quad = [&](uint32_t dst_cb, bool wait_in0) {
        for (uint32_t rb = 0; rb < rp; rb += 2) {
            const uint32_t nr = (rp - rb < 2) ? (rp - rb) : 2u;
            const uint32_t nout = 4 * nr;
            tile_regs_acquire();
            if (rp <= 2) {
                mm_k<QKV_FID>(CB_IN0, wcb, 4, rp, kt, pc, nq, wait_in0);
            } else {
                mm_k_sub<QKV_FID>(CB_IN0, wcb, 4, rp, rb, nr, kt, pc, nq, wait_in0 && rb == 0, rb == 0);
            }
            tile_regs_commit();
            cb_reserve_back(dst_cb, nout);
            tile_regs_wait();
            pack_reconfig_data_format(dst_cb);
            for (uint32_t i = 0; i < nout; ++i) {
                pack_tile<true>(i, dst_cb, i);
            }
            tile_regs_release();
            cb_push_back(dst_cb, nout);
        }
        if (rp > 2) {
            cb_pop_front(wcb, nq * pt);
        }
    };

    if (o.colx < 8) {
        // 1 Q head (2 quads) + 1 V quad
        do_quad(CB_HEAD, true);
        do_quad(CB_HEAD, false);
        cb_wait_front(CB_S16, n16);
        apply_qk_norm_rope(rp, true);
        do_quad(CB_O8, false);
    } else {
        // 1 or 2 K heads (2 quads/head)
        const uint32_t nk = o.np / 2;
        for (uint32_t ki = 0; ki < nk; ++ki) {
            do_quad(CB_HEAD, ki == 0);
            do_quad(CB_HEAD, false);
            if (ki == 0) {
                cb_wait_front(CB_S16, n16);
            }
            apply_qk_norm_rope(rp, false);
        }
    }
    cb_pop_front(CB_S16, n16);
    cb_pop_front(CB_IN0, rp * kt);
}

DM_OS void run_mm(const TOp& o) {
    if (o.what == W_VQKV) {
        run_vqkv_fused(o);
        return;
    }
    const uint32_t rp = o.rpb, ct = o.ct, kt = o.kt, pc = o.piece, nq = kt / pc;
    const uint32_t icb = o.in0_8 ? CB_IN08 : CB_IN0;
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    cb_point(icb, o.a[OA_IN0], nq * rp * pc, o.in0_8 ? T8 : T16);
    cb_point(wcb, o.a[OA_W], o.w_slots * ct * pc, o.wbf16 ? T16 : T8);

    if (o.what == W_VGU) {
        // ct=4 GeGLU: [up0, gate0, up1, gate1] x nr rows (nr=2 at RPB=2 -> 1 pass; nr=2,1 at RPB=3 -> 2 sub-blocks!)
        cb_point(CB_O8, o.a[OA_O8], 12, T8);
        const uint32_t pt = ct * pc;
        for (uint32_t s = 0; s < o.np; ++s) {
            for (uint32_t rb = 0; rb < rp; rb += 2) {
                const uint32_t nr = (rp - rb < 2) ? (rp - rb) : 2u;
                tile_regs_acquire();
                if (rp <= 2) {
                    mm_k<MLP_FID>(icb, wcb, 4, rp, kt, pc, nq, s == 0);
                } else {
                    mm_k_sub<MLP_FID>(icb, wcb, 4, rp, rb, nr, kt, pc, nq, s == 0 && rb == 0, rb == 0);
                }
                fast_gelu_init();
                for (uint32_t r = 0; r < nr; ++r) {
                    fast_gelu(4 * r + 1);
                    fast_gelu(4 * r + 3);
                }
                mul_binary_tile_init();
                for (uint32_t r = 0; r < nr; ++r) {
                    mul_binary_tile(4 * r + 0, 4 * r + 1, 4 * r + 0);
                    mul_binary_tile(4 * r + 2, 4 * r + 3, 4 * r + 2);
                }
                tile_regs_commit();
                const uint32_t nout = 2 * nr;
                cb_reserve_back(CB_O8, nout);
                tile_regs_wait();
                pack_reconfig_data_format(CB_O8);
                for (uint32_t r = 0; r < nr; ++r) {
                    pack_tile<true>(4 * r + 0, CB_O8, 2 * r + 0);
                    pack_tile<true>(4 * r + 2, CB_O8, 2 * r + 1);
                }
                tile_regs_release();
                cb_push_back(CB_O8, nout);
            }
            if (rp > 2) {
                cb_pop_front(wcb, nq * pt);
            }
        }
        cb_pop_front(icb, rp * kt);
        return;
    }

    const uint32_t nout = ct * rp;
    cb_point(CB_O16, o.a[OA_O16], 2 * ct * rp, T16);
    for (uint32_t s = 0; s < o.np; ++s) {
        tile_regs_acquire();
        if (o.what == W_VO) {
            mm_k<VO_FID>(icb, wcb, ct, rp, kt, pc, nq, s == 0);
        } else {
            mm_k<MLP_FID>(icb, wcb, ct, rp, kt, pc, nq, s == 0);
        }
        tile_regs_commit();
        cb_reserve_back(CB_O16, nout);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O16);
        for (uint32_t i = 0; i < nout; ++i) {
            pack_tile<true>(i, CB_O16, i);
        }
        tile_regs_release();
        cb_push_back(CB_O16, nout);
    }
    cb_pop_front(icb, rp * kt);
}

DM_HOT void norm_compute_rstd(uint32_t xcb) {
    tile_regs_acquire();
    mul_acc_init(xcb, xcb);
    for (uint32_t k = 0; k < V_NORM_K; ++k) {
        mul_acc(xcb, xcb, k, k, 0);
    }
    tile_regs_commit();
    cb_reserve_back(CB_STAT, 1);
    tile_regs_wait();
    pack_to(0, CB_STAT, 0);
    tile_regs_release();
    cb_push_back(CB_STAT, 1);

    cb_wait_front(CB_R, NCG_V);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_R);
    MATH((llk_math_matmul_init<MathFidelity::HiFi3, MM_THROTTLE, true>(CB_R, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_R, CB_CONST, 0, 1, 1, 1)));
    UNPACK(({
        for (uint32_t g = 0; g < NCG_V; ++g) {
            llk_unpack_AB_matmul(CB_R, CB_CONST, g, CST_ONES, 1, 1, 1);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::HiFi3, MM_THROTTLE, true>(0, 1, 1, NCG_V)));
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
}

DM_HOT void run_norm(const TOp& o) {
    const bool is_post = (o.what == W_VPOST_ATTN_RMS2 || o.what == W_VPOST_MLP_RMS1);
    const uint32_t xcb = is_post ? CB_IN0 : CB_X32;
    cb_point(xcb, o.a[OA_X32], V_NORM_K, is_post ? T16 : T32);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], (is_post ? 2 : 1) * NCG_V, T32);
    cb_point(CB_STAT, o.a[OA_STAT], 1, T32);
    cb_point(CB_O16, o.a[OA_O16], V_NORM_K, T16);
    if (is_post) {
        cb_point(CB_S16, o.a[OA_S16], V_NORM_K, T16);
        cb_point(CB_S32, o.a[OA_S32], V_NORM_K, T32);
        cb_point(CB_XNEW, o.a[OA_XNEW], V_NORM_K, T32);
        cb_point(CB_O32, o.a[OA_O32], 8, T32);
    }

    cb_wait_front(xcb, V_NORM_K);
    norm_compute_rstd(xcb);

    uint32_t norm_src = xcb;
    if (is_post) {
        cb_wait_front(CB_S16, V_NORM_K);
        cb_wait_front(CB_S32, V_NORM_K);
        cb_reserve_back(CB_XNEW, V_NORM_K);
        for (uint32_t k0 = 0; k0 < V_NORM_K; k0 += 4) {
            tile_regs_acquire();
            fpu_mul_init(xcb, CB_SCR);
            for (uint32_t j = 0; j < 4; ++j) {
                fpu_mul(xcb, CB_SCR, k0 + j, 0, j);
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
            reconfig_data_format_srca(CB_S32);
            copy_init(CB_S32);
            for (uint32_t j = 0; j < 4; ++j) {
                copy_tile(CB_S32, k0 + j, 4 + j);
            }
            add_binary_tile_init();
            for (uint32_t j = 0; j < 4; ++j) {
                add_binary_tile(j, 4 + j, j);
            }
            tile_regs_commit();
            cb_reserve_back(CB_O32, 4);
            tile_regs_wait();
            pack_reconfig_data_format(CB_O32);
            for (uint32_t j = 0; j < 4; ++j) {
                pack_tile<true>(j, CB_O32, j);
                pack_tile<true>(j, CB_XNEW, k0 + j);
            }
            tile_regs_release();
            cb_push_back(CB_O32, 4);
        }
        cb_push_back(CB_XNEW, V_NORM_K);
        cb_pop_front(CB_SCR, 1);
        cb_pop_front(CB_S16, V_NORM_K);
        cb_pop_front(CB_S32, V_NORM_K);
        cb_pop_front(xcb, V_NORM_K);

        cb_wait_front(CB_XNEW, V_NORM_K);
        norm_compute_rstd(CB_XNEW);
        norm_src = CB_XNEW;
    }

    // Emit bf16 XN_V in 4 passes of 5 tiles!
    for (uint32_t k0 = 0; k0 < V_NORM_K; k0 += 5) {
        tile_regs_acquire();
        fpu_mul_init(norm_src, CB_SCR);
        for (uint32_t j = 0; j < 5; ++j) {
            fpu_mul(norm_src, CB_SCR, k0 + j, 0, j);
        }
        tile_regs_commit();
        cb_reserve_back(CB_O16, 5);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O16);
        for (uint32_t j = 0; j < 5; ++j) {
            pack_tile<true>(j, CB_O16, j);
        }
        tile_regs_release();
        cb_push_back(CB_O16, 5);
    }
    cb_pop_front(CB_SCR, 1);
    cb_pop_front(norm_src, V_NORM_K);
}

// 1-pass 2-head (rt=2 GQA) non-chunked ROW_MOP Attention:
//   - Processes BOTH Q heads sharing a KV head simultaneously (2x fewer K & V unpacks, 100% DST!)
//   - Zero online chunking / zero merge_parts / zero CB_PL UnpackToDestFp32 / separate CB_SS & CB_D!
DM_OS void run_attn(const TOp& o) {
    constexpr uint32_t KV_V = PT * V_HD;
    constexpr uint32_t N_S = V_GQA * PT;
    cb_point(CB_Q, o.a[OA_Q], V_GQA * V_HD, T16);
    cb_point(CB_KV8, o.a[OA_KV], 2 * PT * V_HD, T8);
    cb_point(CB_MSK, o.a[OA_MSK], PT, T16);
    cb_point(CB_SS, o.a[OA_SS], N_S, T16);
    cb_point(CB_D, o.a[OA_D], N_S, T16);
    cb_point(CB_M, o.a[OA_M], V_GQA, T16);
    cb_point(CB_OP, o.a[OA_OP], V_GQA * V_HD, T16);
    cb_point(CB_O16, o.a[OA_O16], V_GQA * V_HD, T16);

    cb_wait_front(CB_Q, V_GQA * V_HD);
    cb_wait_front(CB_KV8, 2 * PT * V_HD);
    cb_wait_front(CB_MSK, PT);

    // 1. S[2, PT] = Q[2, 8] @ K^T[8, PT] + mask (ct<=4, rt=2 -> BOTH GQA heads share every K unpack!)
    cb_reserve_back(CB_SS, N_S);
    pack_reconfig_data_format(CB_SS);
    for (uint32_t t0 = 0; t0 < PT; t0 += 8) {
        const uint32_t nt = (PT - t0 < 8) ? (PT - t0) : 8u;
        const uint32_t k_base = t0 * V_HD;
        for (uint32_t j = 0; j < nt; j += 4) {
            const uint32_t nc = (nt - j < 4) ? (nt - j) : 4u;
            reconfig_data_format(CB_KV8, CB_Q);
            MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, CB_KV8, 1, nc, 2)));
            UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV8, 1, nc, 2, V_HD)));
            tile_regs_acquire();
            UNPACK(({
                for (uint32_t d = 0; d < V_HD; ++d) {
                    llk_unpack_AB_matmul(CB_Q, CB_KV8, d, k_base + d * nt + j, nc, 2, V_HD);
                }
            }));
            MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, nc, 2, V_HD)));
            add_acc_init(CB_MSK, CB_CONST);
            for (uint32_t i = 0; i < nc; ++i) {
                add_acc(CB_MSK, CB_CONST, t0 + j + i, CST_ZERO, i);
                add_acc(CB_MSK, CB_CONST, t0 + j + i, CST_ZERO, nc + i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < nc; ++i) {
                pack_tile<true>(i, CB_SS, t0 + j + i);
                pack_tile<true>(nc + i, CB_SS, PT + t0 + j + i);
            }
            tile_regs_release();
        }
    }
    cb_push_back(CB_SS, N_S);
    cb_wait_front(CB_SS, N_S);

    // 2. m[2] = row_max(S[2, PT]) in ONE single acquire!
    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, V_GQA);
    tile_regs_acquire();
    for (uint32_t r = 0; r < V_GQA; ++r) {
        for (uint32_t i = 0; i < PT; ++i) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, r * PT + i, CST_ONES, r);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_M);
    pack_tile<true>(0, CB_M, 0);
    pack_tile<true>(1, CB_M, 1);
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, V_GQA);
    cb_wait_front(CB_M, V_GQA);

    // 3. P[2, PT] = exp(S - m) streaming CB_SS -> CB_D (ZERO UNPACK<->PACK stall!)
    cb_reserve_back(CB_D, N_S);
    reconfig_data_format(CB_SS, CB_M);
    pack_reconfig_data_format(CB_D);
    sub_bcast_cols_init(CB_SS, CB_M);
    exp_tile_init<true>();
    for (uint32_t r = 0; r < V_GQA; ++r) {
        for (uint32_t j = 0; j < PT; j += 8) {
            const uint32_t nc = (PT - j < 8) ? (PT - j) : 8u;
            const uint32_t base = r * PT + j;
            tile_regs_acquire();
            sub_tiles_bcast_cols(CB_SS, CB_M, base, r, 0);
            for (uint32_t i = 0; i < nc - 1; ++i) {
                sub_tiles_bcast_cols(CB_SS, CB_M, base + i + 1, r, i + 1);
                exp_tile<true>(i);
            }
            exp_tile<true>(nc - 1);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < nc; ++i) {
                pack_tile<true>(i, CB_D, base + i);
            }
            tile_regs_release();
        }
    }
    cb_push_back(CB_D, N_S);
    cb_pop_front(CB_SS, N_S);
    cb_pop_front(CB_M, V_GQA);
    cb_wait_front(CB_D, N_S);

    // 4a. O[2, 8] = P[2, PT] @ V[PT, 8] (2 halves of ct=4, rt=2, k_steps=PT -> 2x fewer V unpacks!)
    cb_reserve_back(CB_OP, V_GQA * V_HD);
    reconfig_data_format(CB_KV8, CB_D);
    pack_reconfig_data_format(CB_OP);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_D, CB_KV8, 0, 4, 2)));
    UNPACK((llk_unpack_AB_matmul_init(CB_D, CB_KV8, 0, 4, 2, PT)));
    for (uint32_t dh = 0; dh < V_HD; dh += 4) {
        tile_regs_acquire();
        UNPACK(({
            for (uint32_t i = 0; i < PT; ++i) {
                llk_unpack_AB_matmul(CB_D, CB_KV8, i, KV_V + i * V_HD + dh, 4, 2, PT);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 4, 2, PT)));
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t q = 0; q < 4; ++q) {
            pack_tile<true>(q, CB_OP, dh + q);
            pack_tile<true>(4 + q, CB_OP, V_HD + dh + q);
        }
        tile_regs_release();
    }
    cb_push_back(CB_OP, V_GQA * V_HD);

    // 4b. inv_l[2] = recip(P[2, PT] @ ONES[PT, 1]) in ONE single acquire -> reuse CB_M!
    cb_reserve_back(CB_M, V_GQA);
    reconfig_data_format(CB_CONST, CB_D);
    pack_reconfig_data_format(CB_M);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_D, CB_CONST, 0, 1, 2)));
    UNPACK((llk_unpack_AB_matmul_init(CB_D, CB_CONST, 0, 1, 2, PT)));
    tile_regs_acquire();
    UNPACK(({
        for (uint32_t i = 0; i < PT; ++i) {
            llk_unpack_AB_matmul(CB_D, CB_CONST, i, CST_ONES, 1, 2, PT);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, 1, 2, PT)));
    fast_recip_init();
    fast_recip(0, VectorMode::C);
    fast_recip(1, VectorMode::C);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, CB_M, 0);
    pack_tile<true>(1, CB_M, 1);
    tile_regs_release();
    cb_push_back(CB_M, V_GQA);
    cb_pop_front(CB_D, N_S);

    // 5. OUT[2, 8] = O * inv_l -> CB_O16 (1 head of 8 tiles per acquire, matches BRISC attn_write!)
    cb_wait_front(CB_OP, V_GQA * V_HD);
    cb_wait_front(CB_M, V_GQA);
    pack_reconfig_data_format(CB_O16);
    mul_bcast_cols_acc2_init(CB_OP, CB_M);
    for (uint32_t hh = 0; hh < V_GQA; ++hh) {
        cb_reserve_back(CB_O16, V_HD);
        tile_regs_acquire();
        for (uint32_t d = 0; d < V_HD; ++d) {
            mul_bcast_cols_acc2(CB_OP, CB_M, hh * V_HD + d, hh, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < V_HD; ++d) {
            pack_tile<true>(d, CB_O16, d);
        }
        tile_regs_release();
        cb_push_back(CB_O16, V_HD);
    }
    cb_pop_front(CB_OP, V_GQA * V_HD);
    cb_pop_front(CB_M, V_GQA);

    cb_pop_front(CB_Q, V_GQA * V_HD);
    cb_pop_front(CB_KV8, 2 * PT * V_HD);
    cb_pop_front(CB_MSK, PT);
}

DM_OS void run_embed(const TOp& o) {
    cb_point(CB_S16, o.a[OA_S16], 21, T16);
    cb_point(CB_O32, o.a[OA_O32], 8, T32);
    cb_wait_front(CB_S16, 21);
    for (uint32_t t0 = 0; t0 < 20; t0 += 4) {
        tile_regs_acquire();
        fpu_mul_init(CB_S16, CB_S16);
        for (uint32_t j = 0; j < 4; ++j) {
            fpu_mul(CB_S16, CB_S16, t0 + j, 20, j);
        }
        tile_regs_commit();
        cb_reserve_back(CB_O32, 4);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O32);
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile<true>(j, CB_O32, j);
        }
        tile_regs_release();
        cb_push_back(CB_O32, 4);
    }
    cb_pop_front(CB_S16, 21);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_N_BASE);
    TOp o;
    for (uint32_t op = 0; op < N_OPS; ++op) {
        read_opd(o);
        switch (o.kind) {
            case K_MM: run_mm(o); break;
            case K_NORM: run_norm(o); break;
            case K_ATTN: run_attn(o); break;
            case K_EMBED: run_embed(o); break;
            default: break;
        }
    }
    cb_pop_front(CB_CONST, CST_N_BASE);
}
