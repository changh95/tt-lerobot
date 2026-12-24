// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (C3E_GEN_DENOISE) v2 TRISC:
//   - Local step/layer loop reading runtime CTRL_SCHED directly from CB_CTRL (ZERO CB_OPD mailbox!)
//   - Templated ROW_MOP=true + k_steps block matmuls (CT=4 QKV, CT=2 O/DOWN, CT=8 UP, rt=2 W_ATTN)
//   - Ping-pong L1 fp32 CB_XRES_A / CB_XRES_B + fused RMSNorm inside W_GEN_IN, W_O, W_DOWN
//   - Fused QK-Norm (compact 8-tile BroadcastType::ROW CB_GVEC) + Split-Half 3D M-RoPE inside W_QKV
//   - 1-pass rt=2 non-chunked ROW_MOP Joint Bidirectional GQA 2:1 Attention (ZERO p256 3-chunk cliff!)
//   - Streamlined W_GEN_OUT reading XN_G from L1_IN0_D + HiFi4 ROW_MOP + exact fp32 UniPC/Euler ODE step!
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
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "cg_defs.hpp"

using namespace c3e;
using namespace cg;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t NKT = PT + GT;
constexpr uint32_t RMS_EPS_BITS = get_compile_time_arg_val(CT_EPS);
constexpr uint32_t INV_D = get_compile_time_arg_val(CT_INV_D);
constexpr uint32_t INV_HD = get_compile_time_arg_val(CT_INV_HD);

#ifdef C3E_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(C3E_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
#ifdef C3E_GEN_LOFI
constexpr MathFidelity MLP_FID = (C3E_GEN_LOFI != 0 && (MM_FID == MathFidelity::HiFi2 || MM_FID == MathFidelity::LoFi))
                                     ? MathFidelity::LoFi
                                     : MM_FID;
#else
constexpr MathFidelity MLP_FID = (MM_FID == MathFidelity::HiFi2 || MM_FID == MathFidelity::LoFi)
                                     ? MathFidelity::LoFi
                                     : MM_FID;
#endif
#ifdef C3E_QKV_LOFI
constexpr MathFidelity QKV_FID = (C3E_QKV_LOFI != 0) ? MLP_FID : MM_FID;
#else
constexpr MathFidelity QKV_FID = MLP_FID;
#endif
#ifdef C3E_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(C3E_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif

ALWI void fast_relu2_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu>(sfpu::c3e_relu2_fast_init)); }
ALWI void fast_relu2(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, c3e_relu2_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_exp21_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::c3e_exp21_fast_init)); }
ALWI void fast_exp21(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, c3e_exp21_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::c3e_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, c3e_recip_fast, (DST_ACCUM_MODE), idst, vm));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::c3e_rsqrt_fast_init)); }
template <uint32_t SCALE_BITS, uint32_t EPS_BITS>
ALWI void fast_rms_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, c3e_rms_rsqrt_fast, (SCALE_BITS, EPS_BITS, DST_ACCUM_MODE), idst,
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

template <MathFidelity FID, uint32_t CT>
C3_NOINL void mm_k(uint32_t icb, uint32_t kt, uint32_t pc, uint32_t nq) {
    reconfig_data_format(CB_W8, icb);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(icb, CB_W8, 0, CT, 1)));
    UNPACK((llk_unpack_AB_matmul_init(icb, CB_W8, 0, CT, 1, kt)));
    const uint32_t pt = CT * pc;
    for (uint32_t q = 0; q < nq; ++q) {
        cb_wait_front(CB_W8, pt);
#ifndef C3E_NO_MATH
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

FORCE_INLINE void dst_sum_sq2() {
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 2);
    mul_binary_tile(1, 1, 3);
    add_binary_tile_init();
    add_binary_tile(2, 3, 2);
}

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

C3_HOT void apply_split_rope_pair(uint32_t d) {
    reconfig_data_format_srca(CB_ROPE);
    copy_init(CB_ROPE);
    copy_tile(CB_ROPE, d, 4);          // cos0
    copy_tile(CB_ROPE, 4 + d, 5);      // sin0 (-sin)
    copy_tile(CB_ROPE, d + 2, 6);      // cos1
    copy_tile(CB_ROPE, 4 + d + 2, 7);  // sin1 (+sin)
    mul_binary_tile_init();
    mul_binary_tile(1, 5, 5);  // xb * sin0
    mul_binary_tile(1, 6, 1);  // xb * cos1
    mul_binary_tile(0, 7, 7);  // xa * sin1
    mul_binary_tile(0, 4, 0);  // xa * cos0
    add_binary_tile_init();
    add_binary_tile(0, 5, 0);  // out0
    add_binary_tile(1, 7, 1);  // out1
}

// Shared fused RMSNorm tail for W_GEN_IN, W_O, & W_DOWN!
C3_HOT void fused_rms_tail(
    uint32_t colx, uint32_t xres_cb, uint32_t np, uint32_t c0,
    uint32_t r_addr, uint32_t s32_addr, uint32_t A, bool pop_xres) {
    const uint32_t n_own = 2 * np;
    cb_point(CB_STAT, r_addr + colx * T32, 1, T32);
    cb_point(CB_R, r_addr, NCOL, T32);
    cb_point(CB_S32, s32_addr, 1, T32);
    cb_point(CB_O16, A + L1_IN0_D + c0 * T16, n_own, T16);

    // 1. Reduce np partial sum_sq tiles (2..4) -> CB_STAT[0]
    cb_wait_front(CB_D, np);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_D);
    MATH((llk_math_matmul_init<MathFidelity::HiFi3, MM_THROTTLE, true>(CB_D, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_D, CB_CONST, 0, 1, 1, 1)));
    UNPACK(({
        for (uint32_t s = 0; s < np; ++s) llk_unpack_AB_matmul(CB_D, CB_CONST, s, CST_IDENT, 1, 1, 1);
    }));
    MATH((llk_math_matmul<MathFidelity::HiFi3, MM_THROTTLE, true>(0, 1, 1, np)));
    tile_regs_commit();
    cb_pop_front(CB_D, np);
    cb_reserve_back(CB_STAT, 1);
    tile_regs_wait();
    pack_to(0, CB_STAT, 0);
    tile_regs_release();
    cb_push_back(CB_STAT, 1);

    // 2. Wait for all NCOL row stats -> row-sum -> fast_rms_rsqrt -> CB_S32[0]
    cb_wait_front(CB_R, NCOL);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_R);
    MATH((llk_math_matmul_init<MathFidelity::HiFi3, MM_THROTTLE, true>(CB_R, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_R, CB_CONST, 0, 1, 1, 1)));
    UNPACK(({
        for (uint32_t g = 0; g < NCOL; ++g) llk_unpack_AB_matmul(CB_R, CB_CONST, g, CST_ONES, 1, 1, 1);
    }));
    MATH((llk_math_matmul<MathFidelity::HiFi3, MM_THROTTLE, true>(0, 1, 1, NCOL)));
    fast_rsqrt_init();
    fast_rms_rsqrt<INV_D, RMS_EPS_BITS>(0);
    tile_regs_commit();
    cb_pop_front(CB_R, NCOL);
    cb_reserve_back(CB_S32, 1);
    tile_regs_wait();
    pack_to(0, CB_S32, 0);
    tile_regs_release();
    cb_push_back(CB_S32, 1);

    // 3. Normalize xres_cb (n_own fp32 tiles) * rstd -> CB_O16 (L1_IN0_D + c0*T16)
    cb_wait_front(CB_S32, 1);
    cb_wait_front(xres_cb, n_own);
    cb_reserve_back(CB_O16, n_own);
    for (uint32_t s = 0; s < np; ++s) {
        tile_regs_acquire();
        reconfig_data_format_srca(xres_cb);
        copy_init(xres_cb);
        copy_tile(xres_cb, 2 * s + 0, 0);
        copy_tile(xres_cb, 2 * s + 1, 1);
        reconfig_data_format_srca(CB_S32);
        copy_init(CB_S32);
        copy_tile(CB_S32, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 2, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_O16);
        pack_tile<true>(0, CB_O16, 2 * s + 0);
        pack_tile<true>(1, CB_O16, 2 * s + 1);
        tile_regs_release();
    }
    cb_push_back(CB_O16, n_own);
    cb_pop_front(CB_S32, 1);
    if (pop_xres) cb_pop_front(xres_cb, n_own);
}

// 99-core W_GEN_IN -> CB_XRES_A + fused L0 RMSNorm -> L1_IN0_D!
C3_OS void run_gen_in(uint32_t colx, uint32_t rowy, uint32_t A) {
    const uint32_t np = split_we_n(32, colx);
    const uint32_t n_own = 2 * np;
    const uint32_t c0 = 2 * split_we_0(32, colx);
    const bool is_act = (rowy == VID_T);
    const uint32_t kin = is_act ? ACT_DIM_T : PATCH_T;
    const uint32_t n16 = 2 * n_own + (is_act ? 0u : 1u);

    cb_point(CB_X32, A + OFF_GI_X32, kin, T32);
    cb_point(CB_W16, A + OFF_GI_W16, n_own * kin, T16);
    cb_point(CB_S16, A + OFF_GI_S16, n16, T16);
    cb_point(CB_D, A + OFF_GI_D, np, T32);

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
            mm_f<MathFidelity::HiFi4>(CB_X32, CB_W16, k, (j0 + 0) * kin + k, 0);
            mm_f<MathFidelity::HiFi4>(CB_X32, CB_W16, k, (j0 + 1) * kin + k, 1);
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

    fused_rms_tail(colx, CB_XRES_A, np, c0, A + OFF_GI_R, A + OFF_GI_S32, A, false);
}

// Fused W_QKV + QK-Norm (compact 8-tile BroadcastType::ROW CB_GVEC!) + Split-Half 3D M-RoPE!
C3_HOT void run_qkv(uint32_t x, uint32_t l, uint32_t qkv_pack, uint32_t A) {
    const MmSpec sp = mm_spec(MM_QKV, x);
    uint32_t n16 = 0, n8 = 0;
    for (uint32_t s = 0; s < sp.np; ++s) {
        const uint32_t code = (qkv_pack >> (6 * s)) & 63u;
        if (code < H_Q) n16 += 4;
        else n8 += 4;
    }

    cb_point(CB_IN0, A + L1_IN0_D, sp.kt, T16);
    cb_wait_front(CB_IN0, sp.kt);

    cb_point(CB_W8, A + OFF_W_QKV, sp.w_slots * sp.ct * sp.piece, T8);
    cb_point(CB_QKV_Q, A + OFF_QKV_Q, HD_T, T16);
    cb_point(CB_D, A + OFF_QKV_D, 1, T32);
    cb_point(CB_KSCR, A + OFF_QKV_SCR, 1, T32);
    if (n16 > 0) {
        cb_point(CB_O16, A + OFF_QKV_O16, n16, T16);
        cb_reserve_back(CB_O16, n16);
    }
    if (n8 > 0) {
        cb_point(CB_O8, A + OFF_QKV_O8, n8, T8);
        cb_reserve_back(CB_O8, n8);
    }

    uint32_t o16_i = 0, o8_i = 0;

    for (uint32_t s = 0; s < sp.np; ++s) {
        const uint32_t code = (qkv_pack >> (6 * s)) & 63u;
        if (code >= H_Q + H_KV) {
            // V head: plain ct=4 matmul -> bfp8 CB_O8
            tile_regs_acquire();
            mm_k<QKV_FID, 4>(CB_IN0, sp.kt, sp.piece, sp.nq);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_O8);
            for (uint32_t d = 0; d < 4; ++d) pack_tile<true>(d, CB_O8, o8_i + d);
            tile_regs_release();
            o8_i += 4;
            continue;
        }

        const bool is_q = (code < H_Q);
        const uint32_t gv_off = is_q ? 0u : HD_T;
        const uint32_t ocb = is_q ? CB_O16 : CB_O8;
        const uint32_t ob = is_q ? o16_i : o8_i;

        // 1. Matmul + in-DST sum_sq -> CB_QKV_Q (4t) & CB_D (1t)
        tile_regs_acquire();
        mm_k<QKV_FID, 4>(CB_IN0, sp.kt, sp.piece, sp.nq);
        dst_sum_sq4();
        tile_regs_commit();
        cb_reserve_back(CB_QKV_Q, 4);
        cb_reserve_back(CB_D, 1);
        tile_regs_wait();
        pack_reconfig_data_format(CB_QKV_Q);
        for (uint32_t d = 0; d < 4; ++d) pack_tile<true>(d, CB_QKV_Q, d);
        pack_to(4, CB_D, 0);
        tile_regs_release();
        cb_push_back(CB_QKV_Q, 4);
        cb_push_back(CB_D, 1);

        // 2. rstd = fast_rms_rsqrt(CB_D @ CST_ONES) -> CB_KSCR[0]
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
        cb_reserve_back(CB_KSCR, 1);
        tile_regs_wait();
        pack_to(0, CB_KSCR, 0);
        tile_regs_release();
        cb_push_back(CB_KSCR, 1);

        // 3. Apply rstd * GVEC[l, gv_off..] (BroadcastType::ROW!) + Split-Half 3D M-RoPE -> ocb!
        cb_wait_front(CB_QKV_Q, 4);
        cb_wait_front(CB_KSCR, 1);
        for (uint32_t d = 0; d < 2; ++d) {
            tile_regs_acquire();
            reconfig_data_format(CB_QKV_Q, CB_GVEC);
            mul_bcast_rows_init(CB_QKV_Q, CB_GVEC);
            mul_tiles_bcast_rows(CB_QKV_Q, CB_GVEC, d, gv_off + d, 0, l);
            mul_tiles_bcast_rows(CB_QKV_Q, CB_GVEC, d + 2, gv_off + d + 2, 1, l);
            load(CB_KSCR, 0, 2);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            mul_binary_tile(1, 2, 1);
            apply_split_rope_pair(d);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(ocb);
            pack_tile<true>(0, ocb, ob + d);
            pack_tile<true>(1, ocb, ob + d + 2);
            tile_regs_release();
        }
        if (is_q) o16_i += 4;
        else o8_i += 4;
        cb_pop_front(CB_KSCR, 1);
        cb_pop_front(CB_QKV_Q, 4);
    }

    if (n16 > 0) cb_push_back(CB_O16, n16);
    if (n8 > 0) cb_push_back(CB_O8, n8);
    cb_pop_front(CB_IN0, sp.kt);
}

// 1-pass rt=2 non-chunked ROW_MOP Joint Bidirectional GQA 2:1 Attention over ALL NKT = PT + 9 keys!
// Note: CB_OP aliases CB_QKV_Q (both bf16 TRISC2->TRISC0, never live in same op)!
C3_HOT void run_attn(uint32_t x, uint32_t A) {
    if (x >= H_KV) return;
    constexpr uint32_t KV_V = NKT * HD_T;
    constexpr uint32_t N_S = 2 * NKT;

    cb_point(CB_Q, A + L1_Q, GQA * HD_T, T16);
    cb_point(CB_KV8, A + L1_KV, 2 * NKT * HD_T, T8);
    cb_wait_front(CB_Q, GQA * HD_T);
    cb_wait_front(CB_KV8, 2 * NKT * HD_T);

    cb_point(CB_SS, A + OFF_AT_SS, N_S, T16);
    cb_point(CB_P, A + OFF_AT_P, N_S, T16);
    cb_point(CB_M, A + OFF_AT_M, 2, T16);
    cb_point(CB_QKV_Q, A + OFF_AT_OP, 8, T16);  // acts as CB_OP (8 bf16 tiles)
    cb_point(CB_SCR, A + OFF_AT_SCR, 2, T32);
    cb_point(CB_O16, A + L1_IN0_D + x * (GQA * HD_T) * T16, GQA * HD_T, T16);

    // 1. S[2, NKT] = Q[2, 4] @ K^T[4, NKT] + MASK_G (ct <= 4, rt = 2, k_steps = 4 ROW_MOP!)
    cb_reserve_back(CB_SS, N_S);
    pack_reconfig_data_format(CB_SS);
    for (uint32_t t0 = 0; t0 < NKT; t0 += 4) {
        const uint32_t nc = (NKT - t0 < 4) ? (NKT - t0) : 4u;
        reconfig_data_format(CB_KV8, CB_Q);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, CB_KV8, 1, nc, 2)));
        UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV8, 1, nc, 2, HD_T)));
        tile_regs_acquire();
        UNPACK(({
            for (uint32_t d = 0; d < HD_T; ++d) {
                llk_unpack_AB_matmul(CB_Q, CB_KV8, d, d * NKT + t0, nc, 2, HD_T);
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
            for (uint32_t i = 0; i < nc; ++i) pack_tile<true>(i, CB_P, base + i);
            tile_regs_release();
        }
    }
    cb_push_back(CB_P, N_S);
    cb_pop_front(CB_SS, N_S);
    cb_pop_front(CB_M, 2);
    cb_wait_front(CB_P, N_S);

    // 4a. O[2, 4] = P[2, NKT] @ V[NKT, 4] in ONE ct=4, rt=2, k_steps=NKT ROW_MOP call!
    cb_reserve_back(CB_QKV_Q, 8);
    reconfig_data_format(CB_KV8, CB_P);
    pack_reconfig_data_format(CB_QKV_Q);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_P, CB_KV8, 0, HD_T, 2)));
    UNPACK((llk_unpack_AB_matmul_init(CB_P, CB_KV8, 0, HD_T, 2, NKT)));
    tile_regs_acquire();
    UNPACK(({
        for (uint32_t i = 0; i < NKT; ++i) {
            llk_unpack_AB_matmul(CB_P, CB_KV8, i, KV_V + i * HD_T, HD_T, 2, NKT);
        }
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, HD_T, 2, NKT)));
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t q = 0; q < 8; ++q) pack_tile<true>(q, CB_QKV_Q, q);
    tile_regs_release();
    cb_push_back(CB_QKV_Q, 8);

    // 4b. inv_l[2] = fast_recip(P @ ONES) -> fp32 CB_SCR[0..1]
    cb_reserve_back(CB_SCR, 2);
    reconfig_data_format(CB_CONST, CB_P);
    pack_reconfig_data_format(CB_SCR);
    MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE, true>(CB_P, CB_CONST, 0, 1, 2)));
    UNPACK((llk_unpack_AB_matmul_init(CB_P, CB_CONST, 0, 1, 2, NKT)));
    tile_regs_acquire();
    UNPACK(({
        for (uint32_t i = 0; i < NKT; ++i) llk_unpack_AB_matmul(CB_P, CB_CONST, i, CST_ONES, 1, 2, NKT);
    }));
    MATH((llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE, true>(0, 1, 2, NKT)));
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

    // 5. OUT[2, 4] = O * inv_l -> CB_O16 (L1_IN0_D + 8*x*T16)
    cb_wait_front(CB_QKV_Q, 8);
    cb_wait_front(CB_SCR, 2);
    cb_reserve_back(CB_O16, 8);
    mul_bcast_cols_acc2_init(CB_QKV_Q, CB_SCR);
    tile_regs_acquire();
    for (uint32_t d = 0; d < HD_T; ++d) {
        mul_bcast_cols_acc2(CB_QKV_Q, CB_SCR, d, 0, d);
        mul_bcast_cols_acc2(CB_QKV_Q, CB_SCR, HD_T + d, 1, HD_T + d);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_O16);
    for (uint32_t d = 0; d < 8; ++d) pack_tile<true>(d, CB_O16, d);
    tile_regs_release();
    cb_push_back(CB_O16, 8);
    cb_pop_front(CB_QKV_Q, 8);
    cb_pop_front(CB_SCR, 2);

    cb_pop_front(CB_Q, GQA * HD_T);
    cb_pop_front(CB_KV8, 2 * NKT * HD_T);
}

// W_O (A -> B + RMS2) or W_DOWN (B -> A + RMS1/W_RMS_FIN)
C3_HOT void run_mm_res_rms(uint32_t x, uint32_t which, uint32_t A, bool pop_out_xres) {
    const MmSpec sp = mm_spec(which, x);
    const bool is_down = (which == MM_DOWN);
    const uint32_t icb = is_down ? CB_IN08 : CB_IN0;
    const uint32_t iaddr = is_down ? (A + L1_HG) : (A + L1_IN0_D);
    const uint32_t in_xres = is_down ? CB_XRES_B : CB_XRES_A;
    const uint32_t out_xres = is_down ? CB_XRES_A : CB_XRES_B;
    const uint32_t n_own = 2 * sp.np;
    const uint32_t c0 = 2 * sp.p0;
    const uint32_t d_addr = A + (is_down ? OFF_WD_D : OFF_WO_D);
    const uint32_t r_addr = A + (is_down ? OFF_WD_R : OFF_WO_R);
    const uint32_t s32_addr = A + (is_down ? OFF_WD_S32 : OFF_WO_S32);

    cb_point(icb, iaddr, sp.kt, is_down ? T8 : T16);
    cb_point(CB_W8, A + sp.dst_off, sp.w_slots * sp.ct * sp.piece, T8);
    cb_point(CB_D, d_addr, sp.np, T32);

    cb_wait_front(icb, sp.kt);
    cb_wait_front(in_xres, n_own);
    cb_reserve_back(out_xres, n_own);
    cb_reserve_back(CB_D, sp.np);

    for (uint32_t s = 0; s < sp.np; ++s) {
        tile_regs_acquire();
        reconfig_data_format_srca(in_xres);
        copy_init(in_xres);
        copy_tile(in_xres, 2 * s + 0, 0);
        copy_tile(in_xres, 2 * s + 1, 1);
        if (is_down) mm_k<MLP_FID, 2>(icb, sp.kt, sp.piece, sp.nq);
        else mm_k<QKV_FID, 2>(icb, sp.kt, sp.piece, sp.nq);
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
    cb_push_back(CB_D, sp.np);
    cb_pop_front(icb, sp.kt);

    fused_rms_tail(x, out_xres, sp.np, c0, r_addr, s32_addr, A, pop_out_xres);
}

// W_UP (CT=4, piece=16, nq=4, ng=72, fast ReLU^2 -> bfp8 L1_HG!)
C3_HOT void run_up(uint32_t x, uint32_t A) {
    const MmSpec sp = mm_spec(MM_UP, x);
    const uint32_t ntot = 4 * sp.np;
    cb_point(CB_IN0, A + L1_IN0_D, sp.kt, T16);
    cb_wait_front(CB_IN0, sp.kt);
    cb_point(CB_W8, A + OFF_W_UP, sp.w_slots * sp.ct * sp.piece, T8);
    cb_point(CB_O8, A + L1_HG + 4 * sp.p0 * T8, ntot, T8);
    cb_reserve_back(CB_O8, ntot);
    for (uint32_t s = 0; s < sp.np; ++s) {
        tile_regs_acquire();
        mm_k<MLP_FID, 4>(CB_IN0, sp.kt, sp.piece, sp.nq);
        fast_relu2_init();
        for (uint32_t t = 0; t < 4; ++t) fast_relu2(t);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_O8);
        for (uint32_t t = 0; t < 4; ++t) pack_tile<true>(t, CB_O8, 4 * s + t);
        tile_regs_release();
    }
    cb_push_back(CB_O8, ntot);
    cb_pop_front(CB_IN0, sp.kt);
}

// 50-core W_GEN_OUT: XN_G (from L1_IN0_D!) @ W_L2V/W_L2A (HiFi4 ROW_MOP) + exact fp32 UniPC/Euler ODE step!
C3_OS void run_gen_out(uint32_t colx, uint32_t rowy, uint32_t step, uint32_t A) {
    if (!is_gen_out_core(colx, rowy)) return;
    const uint32_t sb = CTRL_HEADER_WORDS + CTRL_WORDS_PER_STEP * step;
    uint32_t sch[9];
    for (uint32_t j = 0; j < 9; ++j) sch[j] = read_tile_value(CB_CTRL, 0, sb + j);

    cb_point(CB_IN0, A + L1_IN0_D, D_T, T16);
    cb_point(CB_W16, A + OFF_GO_W16, D_T, T16);
    cb_point(CB_S16, A + OFF_GO_S16, 2, T16);
    cb_point(CB_ODE32, A + OFF_GO_S32, 4, T32);
    cb_point(CB_O32, A + OFF_GO_O32, 4, T32);

    cb_wait_front(CB_IN0, D_T);
    cb_wait_front(CB_W16, D_T);
    cb_wait_front(CB_S16, 2);
    cb_wait_front(CB_ODE32, 4);

    tile_regs_acquire();
    // 1. v_masked = (XN_G @ W + bias) * mask -> DST[0]
    load(CB_S16, 0, 0);
    reconfig_data_format(CB_W16, CB_IN0);
    MATH((llk_math_matmul_init<MathFidelity::HiFi4, MM_THROTTLE, true>(CB_IN0, CB_W16, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W16, 0, 1, 1, D_T)));
    UNPACK(({
        for (uint32_t k = 0; k < D_T; ++k) llk_unpack_AB_matmul(CB_IN0, CB_W16, k, k, 1, 1, D_T);
    }));
    MATH((llk_math_matmul<MathFidelity::HiFi4, MM_THROTTLE, true>(0, 1, 1, D_T)));
    load(CB_S16, 1, 1);
    fmul(0, 1, 0);

    // 2. mt = x_t - sigma_s * v_masked -> DST[1]
    fscale(0, sch[0]);
    load(CB_ODE32, 0, 1);
    fsub(1, 0, 1);

    // 3. x_cur -> DST[2]
    if (sch[1] != 0) {
        load(CB_ODE32, 1, 2);
        fscale(2, sch[2]);
        load(CB_ODE32, 2, 4);
        fscale(4, sch[3]);
        fadd(2, 4, 2);
        if (sch[4] != 0) {
            load(CB_ODE32, 3, 4);
            fscale(4, sch[4]);
            fadd(2, 4, 2);
        }
        load(CB_CONST, CST_ONES, 4);
        fscale(4, sch[5]);
        fmul(4, 1, 4);
        fadd(2, 4, 2);
    } else {
        load(CB_ODE32, 0, 2);
    }

    // 4. x_next -> DST[3], old_m0 -> DST[5]
    if (sch[6] != 0) {
        load(CB_CONST, CST_ONES, 3);
        fscale(3, sch[6]);
        fmul(3, 2, 3);
    } else {
        load(CB_CONST, CST_ZERO, 3);
    }
    load(CB_CONST, CST_ONES, 4);
    fscale(4, sch[7]);
    fmul(4, 1, 4);
    fadd(3, 4, 3);

    load(CB_ODE32, 2, 5);
    if (sch[8] != 0) {
        load(CB_CONST, CST_ONES, 4);
        fscale(4, sch[8]);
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
    cb_pop_front(CB_ODE32, 4);
}

}  // namespace

void kernel_main() {
    const uint32_t x = get_arg_val<uint32_t>(0);
    const uint32_t y = get_arg_val<uint32_t>(1);
    const uint32_t qkv_pack = get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);

    cb_wait_front(CB_CTRL, 1);
    const uint32_t num_steps = read_tile_value(CB_CTRL, 0, 0);
    if (y >= GT) {
        cb_pop_front(CB_CTRL, 1);
        return;
    }

    cb_wait_front(CB_CONST, CST_N);
    cb_wait_front(CB_ROPE, 8);
    cb_wait_front(CB_GVEC, 8);
    cb_wait_front(CB_MASK_G, NKT);

    const uint32_t A = cbase(CB_ARENA);
    const uint32_t n_own = 2 * split_we_n(32, x);
    cb_point(CB_XRES_A, cbase(CB_XRES_A), n_own, T32);
    cb_point(CB_XRES_B, cbase(CB_XRES_B), n_own, T32);

    for (uint32_t step = 0; step < num_steps; ++step) {
        run_gen_in(x, y, A);
        for (uint32_t l = 0; l < N_LAYERS; ++l) {
            run_qkv(x, l, qkv_pack, A);
            run_attn(x, A);
            run_mm_res_rms(x, MM_O, A, false);
            run_up(x, A);
            run_mm_res_rms(x, MM_DOWN, A, (l + 1 == N_LAYERS));
        }
        run_gen_out(x, y, step, A);
    }

    cb_pop_front(CB_MASK_G, NKT);
    cb_pop_front(CB_GVEC, 8);
    cb_pop_front(CB_ROPE, 8);
    cb_pop_front(CB_CONST, CST_N);
    cb_pop_front(CB_CTRL, 1);
}
