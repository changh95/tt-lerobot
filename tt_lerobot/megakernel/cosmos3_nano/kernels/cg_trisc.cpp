// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (C3N_GEN_DENOISE) v2 TRISC:
//   - ROW_MOP=true + k_steps on ALL matmuls (ct=4 W_QKV/W_O/W_DOWN, ct=8 W_GU, rt=2 W_ATTN)
//   - Fast hoisted LREG12-14 SFPU (Horner SiLU, recip, fused RMS rsqrt) + hardware exp_tile<true>
//   - Ping-pong L1-resident fp32 CB_XRES_A / CB_XRES_B + fused RMSNorm inside W_GEN_IN, W_O, W_DOWN
//   - Fused W_QKV + QK-Norm + Split-Half 3D M-RoPE (using boot-resident CB_ROPE)
//   - 1-pass 2-head (rt=2) non-chunked ROW_MOP Joint GQA 4:1 Attention (ZERO p256 3-chunk cliff!)
#include <cstdint>
#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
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
#include "cg_defs.hpp"

using namespace c3n;
using namespace cg;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t NKT = PT + GT;
constexpr uint32_t RMS_EPS_BITS = get_compile_time_arg_val(CT_EPS);
constexpr uint32_t INV_D = get_compile_time_arg_val(CT_INV_D);
constexpr uint32_t INV_HD = get_compile_time_arg_val(CT_INV_HD);

#ifdef C3N_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(C3N_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
#ifdef C3N_GEN_LOFI
constexpr MathFidelity MLP_FID = (C3N_GEN_LOFI != 0 && (MM_FID == MathFidelity::HiFi2 || MM_FID == MathFidelity::LoFi))
                                     ? MathFidelity::LoFi
                                     : MM_FID;
#else
constexpr MathFidelity MLP_FID = (MM_FID == MathFidelity::HiFi2 || MM_FID == MathFidelity::LoFi)
                                     ? MathFidelity::LoFi
                                     : MM_FID;
#endif
#ifdef C3N_QKV_LOFI
constexpr MathFidelity QKV_FID = (C3N_QKV_LOFI != 0) ? MLP_FID : MM_FID;
#else
constexpr MathFidelity QKV_FID = MLP_FID;
#endif
#ifdef C3N_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(C3N_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif

ALWI void fast_silu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::c3n_silu_fast_init)); }
ALWI void fast_silu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, c3n_silu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::c3n_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, c3n_recip_fast, (DST_ACCUM_MODE), idst, vm));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::c3n_rsqrt_fast_init)); }
template <uint32_t SCALE_BITS, uint32_t EPS_BITS>
ALWI void fast_rms_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, c3n_rms_rsqrt_fast, (SCALE_BITS, EPS_BITS, DST_ACCUM_MODE), idst,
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

C3_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
C3_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
C3_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
C3_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o);
}
C3_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
C3_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

// High-throughput ROW_MOP=true + k_steps block matmul (ct=4 or ct=8, rt=1)!
template <MathFidelity FID, uint32_t CT>
C3_NOINL void mm_k(uint32_t icb, uint32_t kt, uint32_t pc, uint32_t nq) {
    reconfig_data_format(CB_W8, icb);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(icb, CB_W8, 0, CT, 1)));
    UNPACK((llk_unpack_AB_matmul_init(icb, CB_W8, 0, CT, 1, kt)));
    const uint32_t pt = CT * pc;
    for (uint32_t q = 0; q < nq; ++q) {
        cb_wait_front(CB_W8, pt);
#ifndef C3N_NO_MATH
        UNPACK(({
            for (uint32_t k = 0; k < pc; ++k) {
                llk_unpack_AB_matmul(icb, CB_W8, q * pc + k, CT * k, CT, 1, kt);
            }
        }));
        MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, CT, 1, pc)));
#endif
        cb_pop_front(CB_W8, pt);
    }
}

struct TOp {
    uint32_t kind, what, layer, step, kt, piece, np, p0, epi, ct, w_slots, flags;
    uint32_t a[OA_N];
    uint32_t sch[9];
};

C3_OS void read_opd(TOp& o) {
    cb_wait_front(CB_OPD, 1);
    o.kind = read_tile_value(CB_OPD, 0, OD_KIND);
    if (o.kind != K_NOP && o.kind != K_DONE) {
        uint32_t* f = &o.kind;
        for (uint32_t i = 1; i < OD_A; ++i) {
            f[i] = read_tile_value(CB_OPD, 0, i);
        }
        for (uint32_t i = 0; i < OA_N; ++i) {
            o.a[i] = read_tile_value(CB_OPD, 0, OD_A + i);
        }
        if (o.kind == K_GEN_OUT) {
            for (uint32_t j = 0; j < 9; ++j) {
                o.sch[j] = read_tile_value(CB_OPD, 0, OD_SCH0 + j);
            }
        }
    }
    cb_pop_front(CB_OPD, 1);
}

// Compute sum_sq of DST[0..3] into DST[4] (in-place inside fp32 DST!)
FORCE_INLINE void dst_sum_sq4() {
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 4);
    mul_binary_tile(1, 1, 5);
    mul_binary_tile(2, 2, 6);
    mul_binary_tile(3, 3, 7);
    add_binary_tile_init();
    add_binary_tile(4, 5, 4);
    add_binary_tile(6, 7, 6);
    add_binary_tile(4, 6, 4);
}
FORCE_INLINE void dst_sum_sq2() {
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 2);
    mul_binary_tile(1, 1, 3);
    add_binary_tile_init();
    add_binary_tile(2, 3, 2);
}

// Shared fused RMSNorm tail for W_GEN_IN, W_O, & W_DOWN (handles any even n_own = 10, 12, 14!):
C3_HOT void fused_rms_tail(
    const TOp& o, uint32_t colx, uint32_t xres_cb, uint32_t np_d, uint32_t n_own, uint32_t c0, bool pop_xres) {
    cb_point(CB_STAT, o.a[OA_R] + colx * T32, 1, T32);
    cb_point(CB_R, o.a[OA_R], NCOL, T32);
    cb_point(CB_RSTD, o.a[OA_S32], 1, T32);
    cb_point(CB_O16, o.a[OA_O16] + c0 * T16, n_own, T16);

    // 1. Reduce np_d partial sum_sq tiles -> CB_STAT[0]
    cb_wait_front(CB_D, np_d);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_D);
    MATH((llk_math_matmul_init<MathFidelity::HiFi3, MM_THROTTLE, true>(CB_D, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_D, CB_CONST, 0, 1, 1, 1)));
    UNPACK(({
        for (uint32_t s = 0; s < np_d; ++s) {
            llk_unpack_AB_matmul(CB_D, CB_CONST, s, CST_IDENT, 1, 1, 1);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::HiFi3, MM_THROTTLE, true>(0, 1, 1, np_d)));
    tile_regs_commit();
    cb_pop_front(CB_D, np_d);
    cb_reserve_back(CB_STAT, 1);
    tile_regs_wait();
    pack_to(0, CB_STAT, 0);
    tile_regs_release();
    cb_push_back(CB_STAT, 1);

    // 2. Wait for all NCOL row stats -> row-sum -> fast_rms_rsqrt -> CB_RSTD[0]
    cb_wait_front(CB_R, NCOL);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_R);
    MATH((llk_math_matmul_init<MathFidelity::HiFi3, MM_THROTTLE, true>(CB_R, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_R, CB_CONST, 0, 1, 1, 1)));
    UNPACK(({
        for (uint32_t g = 0; g < NCOL; ++g) {
            llk_unpack_AB_matmul(CB_R, CB_CONST, g, CST_ONES, 1, 1, 1);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::HiFi3, MM_THROTTLE, true>(0, 1, 1, NCOL)));
    fast_rsqrt_init();
    fast_rms_rsqrt<INV_D, RMS_EPS_BITS>(0);
    tile_regs_commit();
    cb_pop_front(CB_R, NCOL);
    cb_reserve_back(CB_RSTD, 1);
    tile_regs_wait();
    pack_to(0, CB_RSTD, 0);
    tile_regs_release();
    cb_push_back(CB_RSTD, 1);

    // 3. Normalize xres_cb * rstd -> CB_O16 (up to 6 tiles/acquire, packs all n_own tiles cleanly!)
    cb_wait_front(CB_RSTD, 1);
    cb_wait_front(xres_cb, n_own);
    cb_reserve_back(CB_O16, n_own);
    for (uint32_t t0 = 0; t0 < n_own; t0 += 6) {
        const uint32_t nb = (n_own - t0 < 6) ? (n_own - t0) : 6u;
        tile_regs_acquire();
        reconfig_data_format_srca(xres_cb);
        copy_init(xres_cb);
        for (uint32_t j = 0; j < nb; ++j) {
            copy_tile(xres_cb, t0 + j, j);
        }
        reconfig_data_format_srca(CB_RSTD);
        copy_init(CB_RSTD);
        copy_tile(CB_RSTD, 0, 6);
        mul_binary_tile_init();
        for (uint32_t j = 0; j < nb; ++j) {
            mul_binary_tile(j, 6, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_O16);
        for (uint32_t j = 0; j < nb; ++j) {
            pack_tile<true>(j, CB_O16, t0 + j);
        }
        tile_regs_release();
    }
    cb_push_back(CB_O16, n_own);
    cb_pop_front(CB_RSTD, 1);
    if (pop_xres) {
        cb_pop_front(xres_cb, n_own);
    }
}

// Fused W_QKV + QK-Norm + Split-Half 3D M-RoPE (buffers all 4*np output tiles in CB_O16 until mbar!)
C3_HOT void run_qkv_fused(const TOp& o, uint32_t qkv_pack) {
    const uint32_t kt = o.kt, pc = o.piece, nq = kt / pc;
    cb_point(CB_IN0, o.a[OA_IN0], kt, T16);
    cb_point(CB_W8, o.a[OA_W], o.w_slots * W_PAGE_TILES, T8);
    cb_point(CB_S16, o.a[OA_S16], 8, T16);
    cb_point(CB_OP, o.a[OA_Q], HD_T, T16);     // CB_HEAD (4 tiles, TRISC2->TRISC0 dedicated!)
    cb_point(CB_D, o.a[OA_D], 2, T32);         // sum_sq
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);     // rstd
    cb_point(CB_O16, o.a[OA_O16], 4 * o.np, T16);

    cb_wait_front(CB_IN0, kt);
    bool gvec_ready = false;

    for (uint32_t s = 0; s < o.np; ++s) {
        const uint32_t code = (qkv_pack >> (6 * s)) & 63u;
        if (code >= 40u) {
            // V head: plain ct=4 matmul -> CB_O16[0..3]
            tile_regs_acquire();
            mm_k<QKV_FID, 4>(CB_IN0, kt, pc, nq);
            tile_regs_commit();
            cb_reserve_back(CB_O16, HD_T);
            tile_regs_wait();
            pack_reconfig_data_format(CB_O16);
            for (uint32_t j = 0; j < HD_T; ++j) {
                pack_tile<true>(j, CB_O16, j);
            }
            tile_regs_release();
            cb_push_back(CB_O16, HD_T);
            continue;
        }

        // Q (code < 32) or K (32..39) head: ct=4 matmul + in-DST sum_sq -> CB_OP (4t) & CB_D (1t)
        tile_regs_acquire();
        mm_k<QKV_FID, 4>(CB_IN0, kt, pc, nq);
        dst_sum_sq4();
        tile_regs_commit();
        cb_reserve_back(CB_OP, HD_T);
        cb_reserve_back(CB_D, 1);
        tile_regs_wait();
        pack_reconfig_data_format(CB_OP);
        for (uint32_t j = 0; j < HD_T; ++j) {
            pack_tile<true>(j, CB_OP, j);
        }
        pack_to(4, CB_D, 0);
        tile_regs_release();
        cb_push_back(CB_OP, HD_T);
        cb_push_back(CB_D, 1);

        // rstd = fast_rms_rsqrt(CB_D @ CST_ONES) -> CB_SCR[0]
        cb_wait_front(CB_D, 1);
        tile_regs_acquire();
        reconfig_data_format(CB_CONST, CB_D);
        MATH((llk_math_matmul_init<MathFidelity::HiFi3, MM_THROTTLE, true>(CB_D, CB_CONST, 0, 1, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_D, CB_CONST, 0, 1, 1, 1)));
        UNPACK((llk_unpack_AB_matmul(CB_D, CB_CONST, 0, CST_ONES, 1, 1, 1)));
        MATH((llk_math_matmul<MathFidelity::HiFi3, MM_THROTTLE, true>(0, 1, 1, 1)));
        fast_rsqrt_init();
        fast_rms_rsqrt<INV_HD, RMS_EPS_BITS>(0);
        tile_regs_commit();
        cb_pop_front(CB_D, 1);
        cb_reserve_back(CB_SCR, 1);
        tile_regs_wait();
        pack_to(0, CB_SCR, 0);
        tile_regs_release();
        cb_push_back(CB_SCR, 1);

        if (!gvec_ready) {
            cb_wait_front(CB_S16, 8);
            gvec_ready = true;
        }
        cb_wait_front(CB_OP, HD_T);
        cb_wait_front(CB_SCR, 1);
        const uint32_t w_off = (code < 32u) ? 0u : HD_T;

        for (uint32_t d = 0; d < 2; ++d) {
            tile_regs_acquire();
            fpu_mul_init(CB_OP, CB_SCR);
            fpu_mul(CB_OP, CB_SCR, d, 0, 0);
            fpu_mul(CB_OP, CB_SCR, d + 2, 0, 1);
            reconfig_data_format_srca(CB_S16);
            copy_init(CB_S16);
            copy_tile(CB_S16, w_off + d, 2);
            copy_tile(CB_S16, w_off + d + 2, 3);
            reconfig_data_format_srca(CB_ROPE);
            copy_init(CB_ROPE);
            copy_tile(CB_ROPE, d, 4);          // cos0
            copy_tile(CB_ROPE, d + 2, 5);      // cos1
            copy_tile(CB_ROPE, 4 + d, 6);      // sin0 (-sin)
            copy_tile(CB_ROPE, 4 + d + 2, 7);  // sin1 (+sin)
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            mul_binary_tile(1, 3, 1);
            mul_binary_tile(1, 6, 6);  // xb * sin0
            mul_binary_tile(1, 5, 1);  // xb * cos1
            mul_binary_tile(0, 7, 7);  // xa * sin1
            mul_binary_tile(0, 4, 0);  // xa * cos0
            add_binary_tile_init();
            add_binary_tile(0, 6, 0);  // out0
            add_binary_tile(1, 7, 1);  // out1
            tile_regs_commit();

            cb_reserve_back(CB_O16, 2);
            tile_regs_wait();
            pack_reconfig_data_format(CB_O16);
            pack_tile<true>(0, CB_O16, 0);
            pack_tile<true>(1, CB_O16, 1);
            tile_regs_release();
            cb_push_back(CB_O16, 2);
        }
        cb_pop_front(CB_SCR, 1);
        cb_pop_front(CB_OP, HD_T);
    }

    if (gvec_ready) {
        cb_pop_front(CB_S16, 8);
    } else {
        cb_wait_front(CB_S16, 8);
        cb_pop_front(CB_S16, 8);
    }
    cb_pop_front(CB_IN0, kt);
}

// W_GU (ct=8, pc=8, hoisted fast Horner SiLU), W_O (ct=4, fused Res+RMS2), W_DOWN (ct=4, fused Res+RMS1/FIN)
C3_HOT void run_mm(const TOp& o, uint32_t colx, uint32_t qkv_pack) {
    if (o.what == W_QKV) {
        run_qkv_fused(o, qkv_pack);
        return;
    }
    const uint32_t kt = o.kt, pc = o.piece, nq = kt / pc;
    const uint32_t icb = (o.flags & 1u) ? CB_IN08 : CB_IN0;
    cb_point(icb, o.a[OA_IN0], kt, (o.flags & 1u) ? T8 : T16);
    cb_point(CB_W8, o.a[OA_W], o.w_slots * W_PAGE_TILES, T8);
    cb_wait_front(icb, kt);

    if (o.what == W_GU) {
        // ct=8 SwiGLU: [up0, g0, up1, g1, up2, g2, up3, g3] -> 4 bfp8 tiles directly into L1_HG!
        cb_point(CB_O8, o.a[OA_O8] + 4 * o.p0 * T8, 4 * o.np, T8);
        for (uint32_t s = 0; s < o.np; ++s) {
            tile_regs_acquire();
            mm_k<MLP_FID, 8>(icb, kt, pc, nq);
            fast_silu_init();
            fast_silu(1);
            fast_silu(3);
            fast_silu(5);
            fast_silu(7);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            mul_binary_tile(2, 3, 2);
            mul_binary_tile(4, 5, 4);
            mul_binary_tile(6, 7, 6);
            tile_regs_commit();
            cb_reserve_back(CB_O8, 4);
            tile_regs_wait();
            pack_reconfig_data_format(CB_O8);
            pack_tile<true>(0, CB_O8, 0);
            pack_tile<true>(2, CB_O8, 1);
            pack_tile<true>(4, CB_O8, 2);
            pack_tile<true>(6, CB_O8, 3);
            tile_regs_release();
            cb_push_back(CB_O8, 4);
        }
        cb_pop_front(icb, kt);
        return;
    }

    // W_O (ct=2, pc=32, A -> B + RMS2) or W_DOWN (ct=2, pc=32, B -> A + RMS1/FIN):
    const bool in_b = (o.flags & 2u) != 0;
    const bool last_layer = (o.flags & 4u) != 0;
    const uint32_t in_xres = in_b ? CB_XRES_B : CB_XRES_A;
    const uint32_t out_xres = in_b ? CB_XRES_A : CB_XRES_B;
    const uint32_t n_own = 2 * o.np;
    const uint32_t c0 = 2 * o.p0;
    cb_point(CB_D, o.a[OA_D], o.np, T32);

    cb_wait_front(in_xres, n_own);
    cb_reserve_back(out_xres, n_own);
    cb_reserve_back(CB_D, o.np);
    for (uint32_t s = 0; s < o.np; ++s) {
        tile_regs_acquire();
        reconfig_data_format_srca(in_xres);
        copy_init(in_xres);
        copy_tile(in_xres, 2 * s + 0, 0);
        copy_tile(in_xres, 2 * s + 1, 1);
        if (o.what == W_O) {
            mm_k<QKV_FID, 2>(icb, kt, pc, nq);
        } else {
            mm_k<MLP_FID, 2>(icb, kt, pc, nq);
        }
        dst_sum_sq2();
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(out_xres);
        pack_tile<true>(0, out_xres, 2 * s + 0);
        pack_tile<true>(1, out_xres, 2 * s + 1);
        pack_to(2, CB_D, s);
        tile_regs_release();
    }
    cb_pop_front(in_xres, n_own);
    cb_push_back(out_xres, n_own);
    cb_push_back(CB_D, o.np);
    cb_pop_front(icb, kt);

    fused_rms_tail(o, colx, out_xres, o.np, n_own, c0, last_layer);
}

// 1-pass 2-head (rt=2) non-chunked ROW_MOP Attention over ALL NKT=PT+9 keys (ZERO p256 3-chunk cliff!)
C3_HOT void run_attn(const TOp& o, uint32_t colx) {
    constexpr uint32_t KV_V = NKT * HD_T;
    constexpr uint32_t N_S = 2 * NKT;
    cb_point(CB_Q, o.a[OA_Q], GQA * HD_T, T16);
    cb_point(CB_KV, o.a[OA_KV], 2 * NKT * HD_T, T16);
    cb_point(CB_SS, o.a[OA_SS], N_S, T16);
    cb_point(CB_P, o.a[OA_P], N_S, T16);
    cb_point(CB_M, o.a[OA_M], 2, T16);
    cb_point(CB_OP, o.a[OA_OP], 2 * HD_T, T16);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_O16, o.a[OA_O16] + (colx * GQA * HD_T) * T16, GQA * HD_T, T16);

    cb_wait_front(CB_Q, GQA * HD_T);
    cb_wait_front(CB_KV, 2 * NKT * HD_T);

    for (uint32_t pass = 0; pass < 2; ++pass) {
        const uint32_t q_base = (2 * pass) * HD_T;

        // 1. S[2, NKT] = Q[2, 4] @ K^T[4, NKT] + MASK_G (ct<=4, rt=2, k_steps=4 ROW_MOP!)
        cb_reserve_back(CB_SS, N_S);
        pack_reconfig_data_format(CB_SS);
        for (uint32_t t0 = 0; t0 < NKT; t0 += 4) {
            const uint32_t nc = (NKT - t0 < 4) ? (NKT - t0) : 4u;
            reconfig_data_format(CB_KV, CB_Q);
            MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, CB_KV, 1, nc, 2)));
            UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV, 1, nc, 2, HD_T)));
            tile_regs_acquire();
            UNPACK(({
                for (uint32_t d = 0; d < HD_T; ++d) {
                    llk_unpack_AB_matmul(CB_Q, CB_KV, q_base + d, d * NKT + t0, nc, 2, HD_T);
                }
            }));
            MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, nc, 2, HD_T)));
            add_acc_init(CB_MASK_G, CB_CONST);
            for (uint32_t i = 0; i < nc; ++i) {
                add_acc(CB_MASK_G, CB_CONST, t0 + i, CST_ZERO, i);
                add_acc(CB_MASK_G, CB_CONST, t0 + i, CST_ZERO, nc + i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < nc; ++i) {
                pack_tile<true>(i, CB_SS, t0 + i);
                pack_tile<true>(nc + i, CB_SS, NKT + t0 + i);
            }
            tile_regs_release();
        }
        cb_push_back(CB_SS, N_S);
        cb_wait_front(CB_SS, N_S);

        // 2. m[2] = row_max(S[2, NKT]) in ONE acquire!
        reconfig_data_format(CB_SS, CB_CONST);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
        cb_reserve_back(CB_M, 2);
        tile_regs_acquire();
        for (uint32_t r = 0; r < 2; ++r) {
            for (uint32_t i = 0; i < NKT; ++i) {
                reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, r * NKT + i, CST_ONES, r);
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
        cb_wait_front(CB_M, 2);

        // 3. P[2, NKT] = exp(S - m) streaming CB_SS -> CB_P (software-pipelined exp_tile<true>!)
        cb_reserve_back(CB_P, N_S);
        reconfig_data_format(CB_SS, CB_M);
        pack_reconfig_data_format(CB_P);
        sub_bcast_cols_init(CB_SS, CB_M);
        exp_tile_init<true>();
        for (uint32_t r = 0; r < 2; ++r) {
            for (uint32_t j = 0; j < NKT; j += 8) {
                const uint32_t nc = (NKT - j < 8) ? (NKT - j) : 8u;
                const uint32_t base = r * NKT + j;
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
                    pack_tile<true>(i, CB_P, base + i);
                }
                tile_regs_release();
            }
        }
        cb_push_back(CB_P, N_S);
        cb_pop_front(CB_SS, N_S);
        cb_pop_front(CB_M, 2);
        cb_wait_front(CB_P, N_S);

        // 4a. O[2, 4] = P[2, NKT] @ V[NKT, 4] in ONE single ct=4, rt=2, k_steps=NKT ROW_MOP call!
        cb_reserve_back(CB_OP, 8);
        reconfig_data_format(CB_KV, CB_P);
        pack_reconfig_data_format(CB_OP);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_P, CB_KV, 0, HD_T, 2)));
        UNPACK((llk_unpack_AB_matmul_init(CB_P, CB_KV, 0, HD_T, 2, NKT)));
        tile_regs_acquire();
        UNPACK(({
            for (uint32_t i = 0; i < NKT; ++i) {
                llk_unpack_AB_matmul(CB_P, CB_KV, i, KV_V + i * HD_T, HD_T, 2, NKT);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, HD_T, 2, NKT)));
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t q = 0; q < 8; ++q) {
            pack_tile<true>(q, CB_OP, q);
        }
        tile_regs_release();
        cb_push_back(CB_OP, 8);

        // 4b. inv_l[2] = fast_recip(P @ ONES) -> fp32 CB_SCR[0..1] (full fp32 precision!)
        cb_reserve_back(CB_SCR, 2);
        reconfig_data_format(CB_CONST, CB_P);
        pack_reconfig_data_format(CB_SCR);
        MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_P, CB_CONST, 0, 1, 2)));
        UNPACK((llk_unpack_AB_matmul_init(CB_P, CB_CONST, 0, 1, 2, NKT)));
        tile_regs_acquire();
        UNPACK(({
            for (uint32_t i = 0; i < NKT; ++i) {
                llk_unpack_AB_matmul(CB_P, CB_CONST, i, CST_ONES, 1, 2, NKT);
            }
        }));
        MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, 1, 2, NKT)));
        fast_recip_init();
        fast_recip(0, VectorMode::C);
        fast_recip(1, VectorMode::C);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, CB_SCR, 0);
        pack_tile<true>(1, CB_SCR, 1);
        tile_regs_release();
        cb_push_back(CB_SCR, 2);
        cb_pop_front(CB_P, N_S);

        // 5. OUT[2, 4] = O * inv_l -> directly into CB_O16 (L1_IN0_D + 16*g*T16)!
        cb_wait_front(CB_OP, 8);
        cb_wait_front(CB_SCR, 2);
        cb_reserve_back(CB_O16, 8);
        mul_bcast_cols_acc2_init(CB_OP, CB_SCR);
        tile_regs_acquire();
        for (uint32_t d = 0; d < HD_T; ++d) {
            mul_bcast_cols_acc2(CB_OP, CB_SCR, d, 0, d);
            mul_bcast_cols_acc2(CB_OP, CB_SCR, HD_T + d, 1, HD_T + d);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_O16);
        for (uint32_t d = 0; d < 8; ++d) {
            pack_tile<true>(d, CB_O16, d);
        }
        tile_regs_release();
        cb_push_back(CB_O16, 8);
        cb_pop_front(CB_OP, 8);
        cb_pop_front(CB_SCR, 2);
    }

    cb_pop_front(CB_Q, GQA * HD_T);
    cb_pop_front(CB_KV, 2 * NKT * HD_T);
}

// 99-core W_GEN_IN -> CB_XRES_A + fused L0 RMSNorm -> L1_IN0_D!
C3_OS void run_gen_in(const TOp& o, uint32_t colx, uint32_t rowy) {
    const uint32_t np = split_we_n(D_T / 2, colx);  // 5, 6, or 7 pairs
    const uint32_t n_own = 2 * np;                  // 10, 12, or 14 tiles
    const uint32_t c0 = 2 * split_we_0(D_T / 2, colx);
    const bool is_act = (rowy == VID_T);
    const uint32_t kin = is_act ? ACT_DIM_T : PATCH_T;
    const uint32_t n16 = 2 * n_own + (is_act ? 0u : 1u);

    cb_point(CB_X32, o.a[OA_X32], kin, T32);
    cb_point(CB_W16, o.a[OA_W], n_own * kin, T16);
    cb_point(CB_S16, o.a[OA_S16], n16, T16);
    cb_point(CB_D, o.a[OA_D], np, T32);

    cb_wait_front(CB_X32, kin);
    cb_wait_front(CB_W16, n_own * kin);
    cb_wait_front(CB_S16, n16);

    cb_reserve_back(CB_XRES_A, n_own);
    cb_reserve_back(CB_D, np);
    for (uint32_t s = 0; s < np; ++s) {
        const uint32_t j0 = 2 * s;
        tile_regs_acquire();
        for (uint32_t j = 0; j < 2; ++j) {
            load(CB_S16, j0 + j, j);          // bias
            load(CB_S16, n_own + j0 + j, 6);  // t_emb
            if (!is_act) {
                load(CB_S16, 2 * n_own, 7);   // v_noisy_mask[r]
                fmul(6, 7, 6);
            }
            fadd(j, 6, j);
        }
        mm_init_f<MathFidelity::HiFi4>(CB_X32, CB_W16);
        for (uint32_t k = 0; k < kin; ++k) {
            for (uint32_t j = 0; j < 2; ++j) {
                mm_f<MathFidelity::HiFi4>(CB_X32, CB_W16, k, (j0 + j) * kin + k, j);
            }
        }
        dst_sum_sq2();
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_XRES_A);
        pack_tile<true>(0, CB_XRES_A, j0 + 0);
        pack_tile<true>(1, CB_XRES_A, j0 + 1);
        pack_to(2, CB_D, s);
        tile_regs_release();
    }
    cb_push_back(CB_XRES_A, n_own);
    cb_push_back(CB_D, np);
    cb_pop_front(CB_X32, kin);
    cb_pop_front(CB_W16, n_own * kin);
    cb_pop_front(CB_S16, n16);

    fused_rms_tail(o, colx, CB_XRES_A, np, n_own, c0, false);
}

// 50-core W_GEN_OUT reading local L1 XN_G directly + exact fp32 UniPC/Euler ODE step
C3_OS void run_gen_out(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], D_T, T16);
    cb_point(CB_W16, o.a[OA_W], D_T, T16);
    cb_point(CB_S16, o.a[OA_S16], 2, T16);
    cb_point(CB_S32, o.a[OA_S32], 4, T32);
    cb_point(CB_O32, o.a[OA_O32], 4, T32);

    cb_wait_front(CB_IN0, D_T);
    cb_wait_front(CB_W16, D_T);
    cb_wait_front(CB_S16, 2);
    cb_wait_front(CB_S32, 4);

    tile_regs_acquire();
    // 1. v_masked = (XN_G @ W + b) * mask -> DST[0] (ROW_MOP HiFi4 k_steps=128!)
    load(CB_S16, 0, 0);
    reconfig_data_format(CB_W16, CB_IN0);
    MATH((llk_math_matmul_init<MathFidelity::HiFi4, MM_THROTTLE, true>(CB_IN0, CB_W16, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W16, 0, 1, 1, D_T)));
    UNPACK(({
        for (uint32_t k = 0; k < D_T; ++k) {
            llk_unpack_AB_matmul(CB_IN0, CB_W16, k, k, 1, 1, D_T);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::HiFi4, MM_THROTTLE, true>(0, 1, 1, D_T)));
    load(CB_S16, 1, 1);
    fmul(0, 1, 0);

    // 2. mt = x_t - sigma_s * v_masked -> DST[1]
    fscale(0, o.sch[0]);
    load(CB_S32, 0, 1);
    fsub(1, 0, 1);

    // 3. x_cur -> DST[2]
    if (o.sch[1] != 0) {
        load(CB_S32, 1, 2);
        fscale(2, o.sch[2]);
        load(CB_S32, 2, 4);
        fscale(4, o.sch[3]);
        fadd(2, 4, 2);
        if (o.sch[4] != 0) {
            load(CB_S32, 3, 4);
            fscale(4, o.sch[4]);
            fadd(2, 4, 2);
        }
        load(CB_CONST, CST_ONES, 4);
        fscale(4, o.sch[5]);
        fmul(4, 1, 4);
        fadd(2, 4, 2);
    } else {
        load(CB_S32, 0, 2);
    }

    // 4. x_next -> DST[3], old_m0 -> DST[5]
    if (o.sch[6] != 0) {
        load(CB_CONST, CST_ONES, 3);
        fscale(3, o.sch[6]);
        fmul(3, 2, 3);
    } else {
        load(CB_CONST, CST_ZERO, 3);
    }
    load(CB_CONST, CST_ONES, 4);
    fscale(4, o.sch[7]);
    fmul(4, 1, 4);
    fadd(3, 4, 3);

    load(CB_S32, 2, 5);
    if (o.sch[8] != 0) {
        load(CB_CONST, CST_ONES, 4);
        fscale(4, o.sch[8]);
        fmul(4, 5, 4);
        fadd(3, 4, 3);
    }
    tile_regs_commit();

    cb_reserve_back(CB_O32, 4);
    tile_regs_wait();
    pack_to(3, CB_O32, 0);
    pack_to(2, CB_O32, 1);
    pack_to(1, CB_O32, 2);
    pack_to(5, CB_O32, 3);
    tile_regs_release();
    cb_push_back(CB_O32, 4);

    cb_pop_front(CB_IN0, D_T);
    cb_pop_front(CB_W16, D_T);
    cb_pop_front(CB_S16, 2);
    cb_pop_front(CB_S32, 4);
}

}  // namespace

void kernel_main() {
    const uint32_t colx = get_arg_val<uint32_t>(0);
    const uint32_t rowy = get_arg_val<uint32_t>(1);
    const uint32_t qkv_pack = get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_N);
    if (rowy < GT) {
        cb_wait_front(CB_ROPE, 2 * HD_T);
        if (colx < H_KV) {
            cb_wait_front(CB_MASK_G, NKT);
        }
        const uint32_t n_own = 2 * split_we_n(D_T / 2, colx);
        cb_point(CB_XRES_A, cbase(CB_XRES_A), n_own, T32);
        cb_point(CB_XRES_B, cbase(CB_XRES_B), n_own, T32);
    }

    TOp o;
    while (true) {
        read_opd(o);
        if (o.kind == K_DONE) {
            break;
        }
        switch (o.kind) {
            case K_MM: run_mm(o, colx, qkv_pack); break;
            case K_ATTN: run_attn(o, colx); break;
            case K_GEN_IN: run_gen_in(o, colx, rowy); break;
            case K_GEN_OUT: run_gen_out(o); break;
            default: break;
        }
    }

    if (rowy < GT) {
        if (colx < H_KV) {
            cb_pop_front(CB_MASK_G, NKT);
        }
        cb_pop_front(CB_ROPE, 2 * HD_T);
    }
    cb_pop_front(CB_CONST, CST_N);
}
