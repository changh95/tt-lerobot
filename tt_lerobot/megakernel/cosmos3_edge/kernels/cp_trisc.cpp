// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (C3E_PREFIX) v2 TRISC:
//   - Templated ROW_MOP=true + k_steps block matmuls (CT=4 QKV, CT=2 O/DOWN, CT=8 UP)
//   - Ping-pong L1 fp32 CB_XRES_A / CB_XRES_B + fused RMSNorm inside W_EMBED, W_O, W_DOWN
//   - Fused QK-RoPE + compact BroadcastType::ROW k_norm_und_for_gen inside W_QKV
//   - 1-pass rt=2 non-chunked ROW_MOP causal GQA 2:1 FlashAttn (BOTH Q heads in 1 pass!)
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
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "cp_defs.hpp"

using namespace c3e;
using namespace cp;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t RMS_EPS_BITS = get_compile_time_arg_val(CT_EPS);
constexpr uint32_t INV_D = get_compile_time_arg_val(CT_INV_D);
constexpr uint32_t INV_HD = get_compile_time_arg_val(CT_INV_HD);

#ifdef C3E_LIN_FID
constexpr MathFidelity LIN_FID = static_cast<MathFidelity>(C3E_LIN_FID);
#else
constexpr MathFidelity LIN_FID = MathFidelity::LoFi;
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

// Sum of squares of DST[0..1] into DST[2] (for CT=2 W_EMBED / W_O / W_DOWN)
FORCE_INLINE void dst_sum_sq2() {
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 2);
    mul_binary_tile(1, 1, 3);
    add_binary_tile_init();
    add_binary_tile(2, 3, 2);
}

// Sum of squares of DST[0..3] into DST[4] (for CT=4 W_QKV K-norm!)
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
    // Expects xa in DST[0], xb in DST[1]; CB_ROPE[0..3]=cos, CB_ROPE[4..7]=sin_signed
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

// Shared fused RMSNorm tail for W_EMBED, W_O, & W_DOWN!
C3_HOT void fused_rms_tail(
    uint32_t colx, uint32_t xres_cb, uint32_t np, uint32_t c0,
    uint32_t d_addr, uint32_t r_addr, uint32_t s32_addr, uint32_t A) {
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
}

C3_OS void run_embed(uint32_t x, uint32_t A) {
    const uint32_t np = split_we_n(32, x);
    const uint32_t n_own = 2 * np;
    const uint32_t c0 = 2 * split_we_0(32, x);

    cb_point(CB_S16, A + OFF_EMB_S16, n_own, T16);
    cb_point(CB_D, A + OFF_EMB_D, np, T32);
    cb_wait_front(CB_S16, n_own);
    cb_reserve_back(CB_XRES_A, n_own);
    cb_reserve_back(CB_D, np);

    for (uint32_t s = 0; s < np; ++s) {
        tile_regs_acquire();
        reconfig_data_format_srca(CB_S16);
        copy_init(CB_S16);
        copy_tile(CB_S16, 2 * s + 0, 0);
        copy_tile(CB_S16, 2 * s + 1, 1);
        dst_sum_sq2();
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_XRES_A);
        pack_tile<true>(0, CB_XRES_A, 2 * s + 0);
        pack_tile<true>(1, CB_XRES_A, 2 * s + 1);
        pack_to(2, CB_D, s);
        tile_regs_release();
    }
    cb_pop_front(CB_S16, n_own);
    cb_push_back(CB_XRES_A, n_own);
    cb_push_back(CB_D, np);

    fused_rms_tail(x, CB_XRES_A, np, c0, A + OFF_EMB_D, A + OFF_EMB_R, A + OFF_EMB_S32, A);
}

C3_HOT void run_qkv(uint32_t x, uint32_t l, uint32_t qkv_pack, uint32_t A) {
    const MmSpec sp = mm_spec(MM_QKV, x);
    const bool last_l = (l + 1 == N_LAYERS);
    uint32_t n16 = 0, n8 = 0;
    for (uint32_t s = 0; s < sp.np; ++s) {
        const uint32_t code = (qkv_pack >> (6 * s)) & 63u;
        if (code < H_Q) {
            if (!last_l) n16 += 4;
        } else if (code < H_Q + H_KV) {
            n8 += last_l ? 4u : 8u;
        } else {
            n8 += 4;
        }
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
        if (code < H_Q && last_l) {
            const uint32_t pt = sp.ct * sp.piece;
            for (uint32_t q = 0; q < sp.nq; ++q) {
                cb_wait_front(CB_W8, pt);
                cb_pop_front(CB_W8, pt);
            }
            continue;
        }

        if (code >= H_Q + H_KV) {
            tile_regs_acquire();
            mm_k<LIN_FID, 4>(CB_IN0, sp.kt, sp.piece, sp.nq);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_O8);
            for (uint32_t d = 0; d < 4; ++d) pack_tile<true>(d, CB_O8, o8_i + d);
            tile_regs_release();
            o8_i += 4;
            continue;
        }

        const bool is_q = (code < H_Q);
        tile_regs_acquire();
        mm_k<LIN_FID, 4>(CB_IN0, sp.kt, sp.piece, sp.nq);
        if (!is_q) dst_sum_sq4();
        tile_regs_commit();

        cb_reserve_back(CB_QKV_Q, 4);
        if (!is_q) cb_reserve_back(CB_D, 1);
        tile_regs_wait();
        pack_reconfig_data_format(CB_QKV_Q);
        for (uint32_t d = 0; d < 4; ++d) pack_tile<true>(d, CB_QKV_Q, d);
        if (!is_q) pack_to(4, CB_D, 0);
        tile_regs_release();
        cb_push_back(CB_QKV_Q, 4);
        if (!is_q) cb_push_back(CB_D, 1);

        cb_wait_front(CB_QKV_Q, 4);
        if (!last_l) {
            const uint32_t ocb = is_q ? CB_O16 : CB_O8;
            const uint32_t ob = is_q ? o16_i : o8_i;
            for (uint32_t d = 0; d < 2; ++d) {
                tile_regs_acquire();
                reconfig_data_format_srca(CB_QKV_Q);
                copy_init(CB_QKV_Q);
                copy_tile(CB_QKV_Q, d, 0);
                copy_tile(CB_QKV_Q, d + 2, 1);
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
        }

        if (!is_q) {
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
            cb_wait_front(CB_KSCR, 1);

            for (uint32_t d = 0; d < 2; ++d) {
                tile_regs_acquire();
                reconfig_data_format(CB_QKV_Q, CB_KNORM);
                mul_bcast_rows_init(CB_QKV_Q, CB_KNORM);
                mul_tiles_bcast_rows(CB_QKV_Q, CB_KNORM, d, d, 0, l);
                mul_tiles_bcast_rows(CB_QKV_Q, CB_KNORM, d + 2, d + 2, 1, l);
                load(CB_KSCR, 0, 2);
                mul_binary_tile_init();
                mul_binary_tile(0, 2, 0);
                mul_binary_tile(1, 2, 1);
                apply_split_rope_pair(d);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_O8);
                pack_tile<true>(0, CB_O8, o8_i + d);
                pack_tile<true>(1, CB_O8, o8_i + d + 2);
                tile_regs_release();
            }
            o8_i += 4;
            cb_pop_front(CB_KSCR, 1);
        }

        cb_pop_front(CB_QKV_Q, 4);
    }

    if (n16 > 0) cb_push_back(CB_O16, n16);
    if (n8 > 0) cb_push_back(CB_O8, n8);
    cb_pop_front(CB_IN0, sp.kt);
}

// 1-pass rt=2 non-chunked ROW_MOP causal GQA 2:1 Attention (BOTH Q heads of KV head g=x in 1 pass!)
C3_HOT void run_attn(uint32_t x, uint32_t A) {
    if (x >= H_KV) return;
    constexpr uint32_t KV_V = PT * HD_T;
    constexpr uint32_t N_S = 2 * PT;

    cb_point(CB_Q, A + L1_Q, GQA * HD_T, T16);
    cb_point(CB_KV8, A + L1_KV, 2 * PT * HD_T, T8);
    cb_wait_front(CB_Q, GQA * HD_T);
    cb_wait_front(CB_KV8, 2 * PT * HD_T);

    cb_point(CB_SS, A + OFF_AT_SS, N_S, T16);
    cb_point(CB_P, A + OFF_AT_P, N_S, T16);
    cb_point(CB_M, A + OFF_AT_M, 2, T16);
    cb_point(CB_OP, A + OFF_AT_OP, 8, T16);
    cb_point(CB_SCR, A + OFF_AT_SCR, 2, T32);
    cb_point(CB_O16, A + L1_IN0_D + x * (GQA * HD_T) * T16, GQA * HD_T, T16);

    // 1. S[2, PT] = Q[2, 4] @ K^T[4, PT] + MASKL1
    cb_reserve_back(CB_SS, N_S);
    pack_reconfig_data_format(CB_SS);
    for (uint32_t t0 = 0; t0 < PT; t0 += 4) {
        const uint32_t nc = (PT - t0 < 4) ? (PT - t0) : 4u;
        reconfig_data_format(CB_KV8, CB_Q);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, CB_KV8, 1, nc, 2)));
        UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV8, 1, nc, 2, HD_T)));
        tile_regs_acquire();
        UNPACK(({
            for (uint32_t d = 0; d < HD_T; ++d) {
                llk_unpack_AB_matmul(CB_Q, CB_KV8, d, d * PT + t0, nc, 2, HD_T);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, nc, 2, HD_T)));
        add_acc_init(CB_MASKL1, CB_CONST);
        for (uint32_t i = 0; i < nc; ++i) {
            add_acc(CB_MASKL1, CB_CONST, t0 + i, CST_ZERO, i);
            add_acc(CB_MASKL1, CB_CONST, t0 + i, CST_ZERO, nc + i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < nc; ++i) {
            pack_tile<true>(i, CB_SS, t0 + i);
            pack_tile<true>(nc + i, CB_SS, PT + t0 + i);
        }
        tile_regs_release();
    }
    cb_push_back(CB_SS, N_S);
    cb_wait_front(CB_SS, N_S);

    // 2. m[2] = row_max(S[2, PT])
    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 2);
    tile_regs_acquire();
    for (uint32_t r = 0; r < 2; ++r) {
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
    cb_push_back(CB_M, 2);
    cb_wait_front(CB_M, 2);

    // 3. P[2, PT] = exp(S - m) (software-pipelined exp_tile<true>, PT <= 8 -> 1 acquire/head!)
    cb_reserve_back(CB_P, N_S);
    reconfig_data_format(CB_SS, CB_M);
    pack_reconfig_data_format(CB_P);
    sub_bcast_cols_init(CB_SS, CB_M);
    exp_tile_init<true>();
    for (uint32_t r = 0; r < 2; ++r) {
        const uint32_t base = r * PT;
        tile_regs_acquire();
        sub_tiles_bcast_cols(CB_SS, CB_M, base, r, 0);
        for (uint32_t i = 0; i < PT - 1; ++i) {
            sub_tiles_bcast_cols(CB_SS, CB_M, base + i + 1, r, i + 1);
            exp_tile<true>(i);
        }
        exp_tile<true>(PT - 1);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < PT; ++i) pack_tile<true>(i, CB_P, base + i);
        tile_regs_release();
    }
    cb_push_back(CB_P, N_S);
    cb_pop_front(CB_SS, N_S);
    cb_pop_front(CB_M, 2);
    cb_wait_front(CB_P, N_S);

    // 4a. O[2, 4] = P[2, PT] @ V[PT, 4] in ONE ct=4, rt=2, k_steps=PT ROW_MOP call!
    cb_reserve_back(CB_OP, 8);
    reconfig_data_format(CB_KV8, CB_P);
    pack_reconfig_data_format(CB_OP);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_P, CB_KV8, 0, HD_T, 2)));
    UNPACK((llk_unpack_AB_matmul_init(CB_P, CB_KV8, 0, HD_T, 2, PT)));
    tile_regs_acquire();
    UNPACK(({
        for (uint32_t i = 0; i < PT; ++i) {
            llk_unpack_AB_matmul(CB_P, CB_KV8, i, KV_V + i * HD_T, HD_T, 2, PT);
        }
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, HD_T, 2, PT)));
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t q = 0; q < 8; ++q) pack_tile<true>(q, CB_OP, q);
    tile_regs_release();
    cb_push_back(CB_OP, 8);

    // 4b. inv_l[2] = fast_recip(P @ ONES) -> fp32 CB_SCR[0..1]
    cb_reserve_back(CB_SCR, 2);
    reconfig_data_format(CB_CONST, CB_P);
    pack_reconfig_data_format(CB_SCR);
    MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE, true>(CB_P, CB_CONST, 0, 1, 2)));
    UNPACK((llk_unpack_AB_matmul_init(CB_P, CB_CONST, 0, 1, 2, PT)));
    tile_regs_acquire();
    UNPACK(({
        for (uint32_t i = 0; i < PT; ++i) llk_unpack_AB_matmul(CB_P, CB_CONST, i, CST_ONES, 1, 2, PT);
    }));
    MATH((llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE, true>(0, 1, 2, PT)));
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
    for (uint32_t d = 0; d < 8; ++d) pack_tile<true>(d, CB_O16, d);
    tile_regs_release();
    cb_push_back(CB_O16, 8);
    cb_pop_front(CB_OP, 8);
    cb_pop_front(CB_SCR, 2);

    cb_pop_front(CB_Q, GQA * HD_T);
    cb_pop_front(CB_KV8, 2 * PT * HD_T);
}

// W_O (A -> B + RMS2) or W_DOWN (B -> A + RMS1)
C3_HOT void run_mm_res_rms(uint32_t x, uint32_t which, uint32_t A) {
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
        mm_k<LIN_FID, 2>(icb, sp.kt, sp.piece, sp.nq);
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

    fused_rms_tail(x, out_xres, sp.np, c0, d_addr, r_addr, s32_addr, A);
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
        mm_k<LIN_FID, 4>(CB_IN0, sp.kt, sp.piece, sp.nq);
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

}  // namespace

void kernel_main() {
    const uint32_t x = get_arg_val<uint32_t>(0);
    const uint32_t y = get_arg_val<uint32_t>(1);
    const uint32_t qkv_pack = get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    if (y >= PT) return;

    cb_wait_front(CB_CONST, CST_N);
    cb_wait_front(CB_ROPE, 8);
    cb_wait_front(CB_KNORM, 4);
    cb_wait_front(CB_MASKL1, PT);

    const uint32_t A = cbase(CB_ARENA);
    const uint32_t n_own = 2 * split_we_n(32, x);
    cb_point(CB_XRES_A, cbase(CB_XRES_A), n_own, T32);
    cb_point(CB_XRES_B, cbase(CB_XRES_B), n_own, T32);

    run_embed(x, A);
    bool res_in_b = false;

    for (uint32_t l = 0; l < N_LAYERS; ++l) {
        run_qkv(x, l, qkv_pack, A);
        if (l + 1 == N_LAYERS) break;
        run_attn(x, A);
        run_mm_res_rms(x, MM_O, A);
        res_in_b = true;
        run_up(x, A);
        run_mm_res_rms(x, MM_DOWN, A);
        res_in_b = false;
    }

    const uint32_t final_xres = res_in_b ? CB_XRES_B : CB_XRES_A;
    cb_wait_front(final_xres, n_own);
    cb_pop_front(final_xres, n_own);
    cb_pop_front(CB_MASKL1, PT);
    cb_pop_front(CB_KNORM, 4);
    cb_pop_front(CB_ROPE, 8);
    cb_pop_front(CB_CONST, CST_N);
}
