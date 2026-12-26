// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (LBV2_EXPERT) TRISC:
//   - 1-time state_emb + N-step x 36L Sparse-MoE AdaRMS Action Expert!
//   - Exact AdaRMS (scale/shift pre-folded), 32-head GQA FlashAttn over [Prefix KV | Suffix KV] with 128D RoPE,
//   - Exact fp32 Router (HiFi4 matmul + branchless SFPU sigmoid + e_bias on HUB0),
//   - 12-Group Expert-Parallel Sparse-MoE SwiGLU + Shared Expert with fp32 weighted accumulation (mul_bcast_cols_acc2),
//   - Exact fp32 Final RMSNorm + action_out_proj + masked Euler x_t += dt * v_t!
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
#include "le_defs.hpp"

using namespace lbv2;
using namespace le;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t K_TOT = PT + 2;
constexpr uint32_t NP_ATT = ceil_div(K_TOT, 8);
constexpr uint32_t EPS_E = get_compile_time_arg_val(CT_EPS_E);
constexpr uint32_t INV_ED = get_compile_time_arg_val(CT_INV_ED);

#ifdef LBV2_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(LBV2_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
constexpr MathFidelity EXP_FID = MM_FID;
#ifdef LBV2_ATT_FID
constexpr MathFidelity ATT_FID_CFG = static_cast<MathFidelity>(LBV2_ATT_FID);
#else
constexpr MathFidelity ATT_FID_CFG = MathFidelity::HiFi2;
#endif
constexpr MathFidelity ATT_FID = ATT_FID_CFG;

// ------------------------------------------------------------------ Fast SFPU wrappers
ALWI void fast_silu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::lb_silu_fast_init)); }
ALWI void fast_silu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, lb_silu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_sigmoid_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::sigmoid>(sfpu::lb_sigmoid_fast_init)); }
ALWI void fast_sigmoid(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, lb_sigmoid_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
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

// ------------------------------------------------------------------ FPU / SFPU primitives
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

// Continuous 2-row ROW_MOP=true block matmul from CB_W8 ring:
//   CT=2 (QKV, MoE GU, Shared GU): 4 K/page, output DST[0..3] = [r0c0, r0c1, r1c0, r1c1]
template <MathFidelity FID = EXP_FID>
LB_HOT void mm_stream_r2_ct2(uint32_t in0, uint32_t kt) {
    constexpr uint32_t K_PER_PAGE = WP_TILES / 2;  // 4
    reconfig_data_format(CB_W8, in0);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(in0, CB_W8, 0, 2, 2)));
    UNPACK((llk_unpack_AB_matmul_init(in0, CB_W8, 0, 2, 2, kt)));
    for (uint32_t k0 = 0; k0 < kt; k0 += K_PER_PAGE) {
        cb_wait_front(CB_W8, WP_TILES);
        UNPACK(({
            for (uint32_t dk = 0; dk < K_PER_PAGE; ++dk) {
                llk_unpack_AB_matmul(in0, CB_W8, k0 + dk, dk * 2, 2, 2, kt);
            }
        }));
        MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, 2, 2, K_PER_PAGE)));
        cb_pop_front(CB_W8, WP_TILES);
    }
}

//   CT=1 x 3 cols (O_proj, MoE DOWN, Shared DOWN): 1 init for all 3 cols, 8 K/page, output DST[0..5] = [c0r0,c0r1,c1r0,c1r1,c2r0,c2r1]
template <MathFidelity FID = EXP_FID>
LB_HOT void mm_stream_r2_ct1_3cols(uint32_t in0, uint32_t kt) {
    constexpr uint32_t K_PER_PAGE = WP_TILES;  // 8
    reconfig_data_format(CB_W8, in0);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(in0, CB_W8, 0, 1, 2)));
    UNPACK((llk_unpack_AB_matmul_init(in0, CB_W8, 0, 1, 2, kt)));
    for (uint32_t j = 0; j < 3; ++j) {
        for (uint32_t k0 = 0; k0 < kt; k0 += K_PER_PAGE) {
            cb_wait_front(CB_W8, WP_TILES);
            UNPACK(({
                for (uint32_t dk = 0; dk < K_PER_PAGE; ++dk) {
                    llk_unpack_AB_matmul(in0, CB_W8, k0 + dk, dk, 1, 2, kt);
                }
            }));
            MATH((llk_math_matmul<FID, MM_THROTTLE, true>(j * 2, 1, 2, K_PER_PAGE)));
            cb_pop_front(CB_W8, WP_TILES);
        }
    }
}

ALWI void bcast_vec_init(uint32_t scb = CB_S16) { mm_init_f<MathFidelity::HiFi2>(CB_CONST, scb); }
ALWI void bcast_vec_acc(uint32_t scb, uint32_t idx, uint32_t dst) {
    mm_f<MathFidelity::HiFi2>(CB_CONST, scb, CST_E0, idx, dst);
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
ALWI void load_init(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
}
ALWI void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    load_init(cb);
    copy_tile(cb, tile, dst);
}
ALWI void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
ALWI void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
ALWI void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
ALWI void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

// ------------------------------------------------------------------ ADANORM (Group 0 + HUB0)
LB_OS void run_adanorm_clean(uint32_t wid, uint32_t g, uint32_t B, bool is_final) {
    if (g == 0) {
        cb_wait_front(CB_XRES, 6);
        cb_point(CB_O32, B + B_O32, 2, T32);
        cb_reserve_back(CB_O32, 2);
        tile_regs_acquire();
        for (uint32_t r = 0; r < 2; ++r) {
            load_init(CB_XRES);
            copy_tile(CB_XRES, r * 3 + 0, 2);
            copy_tile(CB_XRES, r * 3 + 1, 3);
            copy_tile(CB_XRES, r * 3 + 2, 4);
            mul_binary_tile_init();
            mul_binary_tile(2, 2, 2);
            mul_binary_tile(3, 3, 3);
            mul_binary_tile(4, 4, 4);
            add_binary_tile_init();
            add_binary_tile(2, 3, r);
            add_binary_tile(r, 4, r);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_O32);
        pack_tile<true>(0, CB_O32, 0);
        pack_tile<true>(1, CB_O32, 1);
        tile_regs_release();
        cb_push_back(CB_O32, 2);

        cb_point(CB_MR, B + B_MR, 2, T32);
        cb_point(CB_O16, B + B_O16, 6, T16);
        if (!is_final) {
            cb_point(CB_S16, B + B_S16, 6, T16);
            cb_wait_front(CB_S16, 6);
        }
        cb_wait_front(CB_MR, 2);
        cb_reserve_back(CB_O16, 6);

        if (is_final) {
            tile_regs_acquire();
            load_init(CB_XRES);
            for (uint32_t i = 0; i < 6; ++i) copy_tile(CB_XRES, i, i);
            load_init(CB_MR);
            copy_tile(CB_MR, 0, 6);
            copy_tile(CB_MR, 1, 7);
            mul_binary_tile_init();
            for (uint32_t j = 0; j < 3; ++j) {
                mul_binary_tile(j, 6, j);
                mul_binary_tile(3 + j, 7, 3 + j);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_O16);
            for (uint32_t i = 0; i < 6; ++i) pack_tile<true>(i, CB_O16, i);
            tile_regs_release();
        } else {
            // For each row r=0,1:
            //   DST 0,1,2 = XRES[r,0..2]; DST 3 = rstd[r]; DST 4,5,6 = scale[0..2] (FPU CST_E0 @ S16[0..2])
            //   -> DST 0..2 = XRES * rstd * scale
            //   -> Then add shift[0..2] via FPU CST_E0 @ S16[3..5] directly into DST 0..2! (Wait: FPU accumulate on SFPU-written DST is unsafe -> pack/add or use separate DST!)
            //   -> SAFE: put shift[0..2] into DST 3,4,5 BEFORE SFPU! Wait: 3+3+3+1 = 10 > 8.
            //   -> ULTRA-SAFE (only 6 DST regs!): do 1 tile pair or 2 acquires (1 per j=0..2? No, 1 per r with 2 tiles + 1 tile?):
            //      EVEN SIMPLER: For each r=0,1:
            //        Acquire 1: FPU bcast scale[0..2] -> DST 3,4,5; load XRES[r,0..2] -> DST 0,1,2; load rstd[r] -> DST 6;
            //                   mul(0..2, 6); mul(0..2, 3..5); pack DST 0..2 -> CB_Q16[0..2]!
            //        Wait: even simpler! Do FPU bcast shift[0..2] -> DST 3,4,5 FIRST in a 2nd acquire OR do 2 cols + 1 col:
            //        Check 2 cols (j=0,1) + 1 col (j=2):
            //          - j=0,1 (DST 0..6 = 7 tiles!):
            //              FPU bcast scale[0,1] -> DST 2,3; FPU bcast shift[0,1] -> DST 4,5; (ALL FPU BEFORE ANY SFPU!)
            //              load XRES[r, 0..1] -> DST 0,1; load rstd[r] -> DST 6;
            //              mul(0,6,0); mul(1,6,1); mul(0,2,0); mul(1,3,1); add(0,4,0); add(1,5,1)!
            //              Pack DST 0,1 -> CB_O16[r*3+0, r*3+1]!
            //          - j=2 (both r=0 and r=1 in ONE acquire! DST 0..5 = 6 tiles!):
            //              FPU bcast scale[2] -> DST 2; FPU bcast shift[2] -> DST 3;
            //              load XRES[0,2]->0, XRES[1,2]->1; load rstd[0]->4, rstd[1]->5;
            //              mul(0,4,0); mul(1,5,1); mul(0,2,0); mul(1,2,1); add(0,3,0); add(1,3,1)!
            //              Pack DST 0 -> CB_O16[2], DST 1 -> CB_O16[5]!
            //        ONLY 3 ACQUIRES TOTAL FOR ALL 6 TILES, 100% FPU-BEFORE-SFPU SAFE!!
            for (uint32_t r = 0; r < 2; ++r) {
                tile_regs_acquire();
                bcast_vec_init(CB_S16);
                bcast_vec_acc(CB_S16, 0, 2);  // scale[0]
                bcast_vec_acc(CB_S16, 1, 3);  // scale[1]
                bcast_vec_acc(CB_S16, 3, 4);  // shift[0]
                bcast_vec_acc(CB_S16, 4, 5);  // shift[1]
                load_init(CB_XRES);
                copy_tile(CB_XRES, r * 3 + 0, 0);
                copy_tile(CB_XRES, r * 3 + 1, 1);
                load(CB_MR, r, 6);
                mul_binary_tile_init();
                mul_binary_tile(0, 6, 0);
                mul_binary_tile(1, 6, 1);
                mul_binary_tile(0, 2, 0);
                mul_binary_tile(1, 3, 1);
                add_binary_tile_init();
                add_binary_tile(0, 4, 0);
                add_binary_tile(1, 5, 1);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_O16);
                pack_tile<true>(0, CB_O16, r * 3 + 0);
                pack_tile<true>(1, CB_O16, r * 3 + 1);
                tile_regs_release();
            }
            {
                tile_regs_acquire();
                bcast_vec_init(CB_S16);
                bcast_vec_acc(CB_S16, 2, 2);  // scale[2]
                bcast_vec_acc(CB_S16, 5, 3);  // shift[2]
                load_init(CB_XRES);
                copy_tile(CB_XRES, 2, 0);
                copy_tile(CB_XRES, 5, 1);
                load_init(CB_MR);
                copy_tile(CB_MR, 0, 4);
                copy_tile(CB_MR, 1, 5);
                mul_binary_tile_init();
                mul_binary_tile(0, 4, 0);
                mul_binary_tile(1, 5, 1);
                mul_binary_tile(0, 2, 0);
                mul_binary_tile(1, 2, 1);
                add_binary_tile_init();
                add_binary_tile(0, 3, 0);
                add_binary_tile(1, 3, 1);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_O16);
                pack_tile<true>(0, CB_O16, 2);
                pack_tile<true>(1, CB_O16, 5);
                tile_regs_release();
            }
            cb_pop_front(CB_S16, 6);
        }
        cb_pop_front(CB_MR, 2);
        cb_push_back(CB_O16, 6);
    } else if (wid == WID_HUB0) {
        cb_point(CB_STAT, B + B_H_STAT, 16, T32);
        cb_point(CB_O32, B + B_O32, 2, T32);
        cb_wait_front(CB_STAT, 16);
        cb_reserve_back(CB_O32, 2);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi3>(CB_STAT, CB_CONST);
        for (uint32_t lane = 0; lane < 8; ++lane) {
            mm_f<MathFidelity::HiFi3>(CB_STAT, CB_CONST, lane * 2 + 0, CST_ONES, 0);
            mm_f<MathFidelity::HiFi3>(CB_STAT, CB_CONST, lane * 2 + 1, CST_ONES, 1);
        }
        fast_rsqrt_init();
        fast_rms_rsqrt<INV_ED, EPS_E>(0);
        fast_rms_rsqrt<INV_ED, EPS_E>(1);
        tile_regs_commit();
        cb_pop_front(CB_STAT, 16);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O32);
        pack_tile<true>(0, CB_O32, 0);
        pack_tile<true>(1, CB_O32, 1);
        tile_regs_release();
        cb_push_back(CB_O32, 2);
    }
}

// ------------------------------------------------------------------ 128D Split-Half RoPE (Q-leaders & K-leaders)
// Input: CB_Q16[0..3] = [r0d0, r0d1, r1d0, r1d1], CB_Q_PEER[0..3] = [r0d2, r0d3, r1d2, r1d3]
// Output:
//   is_q=true  -> CB_Q (bfp8, r-major: [r0: d0..3 | r1: d0..3])
//   is_q=false -> CB_O8 (bfp8, d-major: [d0: r0,r1 | d1: r0,r1 | d2: r0,r1 | d3: r0,r1])
LB_OS void run_rope_128(bool is_q, uint32_t B) {
    cb_wait_front(CB_Q16, 4);
    cb_wait_front(CB_Q_PEER, 4);
    const uint32_t ocb = is_q ? CB_Q : CB_O8;
    cb_point(ocb, B + (is_q ? B_Q8 : B_O8), 8, T8);
    cb_reserve_back(ocb, 8);

    tile_regs_acquire();
    for (uint32_t r = 0; r < 2; ++r) {
        const uint32_t c_base = r * 4;
        const uint32_t s_base = 8 + r * 4;
        // d = 0, 1: out[r, d] = x[r, d] * cos[r, d] + x[r, d+2] * sin_signed[r, d]
        mul_acc2_init(CB_Q16, CB_ROPE);
        mul_acc2(CB_Q16, CB_ROPE, r * 2 + 0, c_base + 0, r * 4 + 0);
        mul_acc2(CB_Q16, CB_ROPE, r * 2 + 1, c_base + 1, r * 4 + 1);
        mul_acc2(CB_Q16, CB_ROPE, r * 2 + 0, s_base + 2, r * 4 + 2);
        mul_acc2(CB_Q16, CB_ROPE, r * 2 + 1, s_base + 3, r * 4 + 3);
        mul_acc2_init(CB_Q_PEER, CB_ROPE);
        mul_acc2(CB_Q_PEER, CB_ROPE, r * 2 + 0, s_base + 0, r * 4 + 0);
        mul_acc2(CB_Q_PEER, CB_ROPE, r * 2 + 1, s_base + 1, r * 4 + 1);
        mul_acc2(CB_Q_PEER, CB_ROPE, r * 2 + 0, c_base + 2, r * 4 + 2);
        mul_acc2(CB_Q_PEER, CB_ROPE, r * 2 + 1, c_base + 3, r * 4 + 3);
    }
    tile_regs_commit();
    cb_pop_front(CB_Q16, 4);
    cb_pop_front(CB_Q_PEER, 4);

    tile_regs_wait();
    pack_reconfig_data_format(ocb);
    if (is_q) {
        for (uint32_t i = 0; i < 8; ++i) pack_tile<true>(i, ocb, i);
    } else {
        for (uint32_t d = 0; d < 4; ++d) {
            pack_tile<true>(0 * 4 + d, ocb, d * 2 + 0);
            pack_tile<true>(1 * 4 + d, ocb, d * 2 + 1);
        }
    }
    tile_regs_release();
    cb_push_back(ocb, 8);
}

// ------------------------------------------------------------------ 2-Row Blocked FlashAttention over K_TOT = PT + 2
LB_HOT void flash_chunk_2rows(uint32_t t0, uint32_t n, uint32_t c_idx, uint32_t ss_addr) {
    constexpr uint32_t KV_V = K_TOT * E_HD;
    cb_point(CB_SS, ss_addr, 2 * n, T16);
    cb_reserve_back(CB_SS, 2 * n);

    pack_reconfig_data_format(CB_SS);
    for (uint32_t j0 = 0; j0 < n; j0 += 4) {
        const uint32_t nc = (n - j0 < 4) ? (n - j0) : 4u;
        tile_regs_acquire();
        reconfig_data_format(CB_KV, CB_Q);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, CB_KV, 1, nc, 2)));
        UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV, 1, nc, 2, E_HD)));
        UNPACK(({
            for (uint32_t d = 0; d < E_HD; ++d) {
                llk_unpack_AB_matmul(CB_Q, CB_KV, d, d * K_TOT + t0 + j0, nc, 2, E_HD);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, nc, 2, E_HD)));
        add_acc_init(CB_MSK, CB_CONST);
        for (uint32_t rr = 0; rr < 2; ++rr) {
            for (uint32_t jj = 0; jj < nc; ++jj) {
                add_acc(CB_MSK, CB_CONST, rr * K_TOT + t0 + j0 + jj, CST_ZERO, rr * nc + jj);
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

    cb_reserve_back(CB_Q16, 2 * E_HD);
    tile_regs_acquire();
    reconfig_data_format(CB_KV, CB_SS);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_KV, 0, E_HD, 2)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV, 0, E_HD, 2, n)));
    UNPACK(({
        for (uint32_t i = 0; i < n; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_KV, i, KV_V + (t0 + i) * E_HD, E_HD, 2, n);
        }
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, E_HD, 2, n)));
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_Q16);
    for (uint32_t i = 0; i < 2 * E_HD; ++i) pack_tile<true>(i, CB_Q16, i);
    tile_regs_release();
    cb_push_back(CB_Q16, 2 * E_HD);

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

LB_NOINL void run_flash_attn(uint32_t B) {
    cb_point(CB_KV, B + B_ATT_KV, 8 * K_TOT, T8);
    cb_point(CB_M, B + B_ATT_M, NP_ATT * 2, T16);
    cb_point(CB_PL, B + B_ATT_PL, NP_ATT * 2, T32);
    cb_point(CB_Q16, B + B_ATT_OP, NP_ATT * 2 * E_HD, T16);
    cb_point(CB_D, B + B_ATT_D, 2 * NP_ATT, T16);
    cb_point(CB_O8, B + B_O8, 2 * E_HD, T8);

    cb_wait_front(CB_Q, 2 * E_HD);
    cb_wait_front(CB_KV, 8 * K_TOT);

    uint32_t c_idx = 0;
    for (uint32_t t0 = 0; t0 < K_TOT; t0 += 8, ++c_idx) {
        const uint32_t n = (K_TOT - t0 < 8) ? (K_TOT - t0) : 8u;
        flash_chunk_2rows(t0, n, c_idx, B + B_ATT_SS);
    }
    cb_pop_front(CB_Q, 2 * E_HD);
    cb_pop_front(CB_KV, 8 * K_TOT);

    // Online softmax merge across NP_ATT (2 or 3) chunks
    cb_wait_front(CB_M, NP_ATT * 2);
    cb_wait_front(CB_Q16, NP_ATT * 2 * E_HD);
    cb_wait_front(CB_PL, NP_ATT * 2);

    cb_reserve_back(CB_D, 2 * NP_ATT);
    for (uint32_t rr = 0; rr < 2; ++rr) {
        tile_regs_acquire();
        load_init(CB_M);
        copy_tile(CB_M, rr, 0);
        for (uint32_t c = 0; c < NP_ATT; ++c) copy_tile(CB_M, c * 2 + rr, 1 + c);
        binary_max_tile_init();
        for (uint32_t c = 1; c < NP_ATT; ++c) binary_max_tile(0, 1 + c, 0, VectorMode::C);
        sub_binary_tile_init();
        for (uint32_t c = 0; c < NP_ATT; ++c) sub_binary_tile(1 + c, 0, 1 + c, VectorMode::C);
        exp_tile_init<true>();
        for (uint32_t c = 0; c < NP_ATT; ++c) exp_tile<true>(1 + c, VectorMode::C);
        load_init(CB_PL);
        for (uint32_t c = 0; c < NP_ATT; ++c) copy_tile(CB_PL, c * 2 + rr, 4 + c);
        mul_binary_tile_init();
        for (uint32_t c = 0; c < NP_ATT; ++c) mul_binary_tile(4 + c, 1 + c, 4 + c, VectorMode::C);
        add_binary_tile_init();
        for (uint32_t c = 1; c < NP_ATT; ++c) add_binary_tile(4, 4 + c, 4, VectorMode::C);
        fast_recip_init();
        fast_recip(4, VectorMode::C);
        mul_binary_tile_init();
        for (uint32_t c = 0; c < NP_ATT; ++c) mul_binary_tile(1 + c, 4, 1 + c, VectorMode::C);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_D);
        for (uint32_t c = 0; c < NP_ATT; ++c) pack_tile<true>(1 + c, CB_D, rr * NP_ATT + c);
        tile_regs_release();
    }
    cb_push_back(CB_D, 2 * NP_ATT);
    cb_wait_front(CB_D, 2 * NP_ATT);

    cb_reserve_back(CB_O8, 2 * E_HD);
    tile_regs_acquire();
    mul_bcast_cols_acc2_init(CB_Q16, CB_D);
    for (uint32_t rr = 0; rr < 2; ++rr) {
        for (uint32_t c = 0; c < NP_ATT; ++c) {
            for (uint32_t d = 0; d < E_HD; ++d) {
                mul_bcast_cols_acc2(CB_Q16, CB_D, c * 2 * E_HD + rr * E_HD + d, rr * NP_ATT + c, rr * E_HD + d);
            }
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_O8);
    for (uint32_t i = 0; i < 2 * E_HD; ++i) pack_tile<true>(i, CB_O8, i);
    tile_regs_release();
    cb_push_back(CB_O8, 2 * E_HD);

    cb_pop_front(CB_D, 2 * NP_ATT);
    cb_pop_front(CB_M, NP_ATT * 2);
    cb_pop_front(CB_Q16, NP_ATT * 2 * E_HD);
    cb_pop_front(CB_PL, NP_ATT * 2);
}

// ------------------------------------------------------------------ Group 0 Residual Add + Partial Reduction
// Adds `n_peers` peer partial sets (6 fp32 tiles each in CB_PART) + local `CB_PF[0..5]` + `CB_XRES[0..5]` -> updates `CB_XRES[0..5]`!
LB_OS void group0_reduce_residual(uint32_t n_peers, bool has_local, uint32_t part_addr, uint32_t B) {
    cb_point(CB_PART, part_addr, n_peers * 6, T32);
    cb_wait_front(CB_PART, n_peers * 6);
    if (has_local) {
        cb_point(CB_PF, B + B_MOE_ACC, 6, T32);
        cb_wait_front(CB_PF, 6);
    }
    cb_wait_front(CB_XRES, 6);

    tile_regs_acquire();
    load_init(CB_XRES);
    for (uint32_t i = 0; i < 6; ++i) copy_tile(CB_XRES, i, i);
    add_binary_tile_init();
    if (has_local) {
        load_init(CB_PF);
        for (uint32_t i = 0; i < 6; i += 2) {
            copy_tile(CB_PF, i, 6);
            copy_tile(CB_PF, i + 1, 7);
            add_binary_tile(i, 6, i);
            add_binary_tile(i + 1, 7, i + 1);
        }
    }
    load_init(CB_PART);
    for (uint32_t p = 0; p < n_peers; ++p) {
        const uint32_t base = p * 6;
        for (uint32_t i = 0; i < 6; i += 2) {
            copy_tile(CB_PART, base + i, 6);
            copy_tile(CB_PART, base + i + 1, 7);
            add_binary_tile(i, 6, i);
            add_binary_tile(i + 1, 7, i + 1);
        }
    }
    tile_regs_commit();

    cb_pop_front(CB_PART, n_peers * 6);
    if (has_local) cb_pop_front(CB_PF, 6);
    cb_pop_front(CB_XRES, 6);

    cb_reserve_back(CB_XRES, 6);
    tile_regs_wait();
    pack_reconfig_data_format(CB_XRES);
    for (uint32_t i = 0; i < 6; ++i) pack_tile<true>(i, CB_XRES, i);
    tile_regs_release();
    cb_push_back(CB_XRES, 6);
}

// ------------------------------------------------------------------ HUB0 Router (HiFi4 ROW_MOP matmul + fast sigmoid)
LB_OS void hub0_router_trisc(uint32_t B, uint32_t XN_BASE) {
    cb_point(CB_W16, B + B_H_WRTR, E_D, T16);
    cb_point(CB_XN, XN_BASE, RT * E_D, T16);
    cb_point(CB_O32, B + B_H_RO32, 2, T32);

    cb_wait_front(CB_W16, E_D);
    cb_wait_front(CB_XN, RT * E_D);
    cb_reserve_back(CB_O32, 2);

    tile_regs_acquire();
    reconfig_data_format(CB_W16, CB_XN);
    MATH((llk_math_matmul_init<MathFidelity::HiFi4, MM_THROTTLE, true>(CB_XN, CB_W16, 0, 1, 2)));
    UNPACK((llk_unpack_AB_matmul_init(CB_XN, CB_W16, 0, 1, 2, E_D)));
    UNPACK(({
        for (uint32_t k = 0; k < E_D; ++k) {
            llk_unpack_AB_matmul(CB_XN, CB_W16, k, k, 1, 2, E_D);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::HiFi4, MM_THROTTLE, true>(0, 1, 2, E_D)));
    fast_sigmoid_init();
    fast_sigmoid(0);
    fast_sigmoid(1);
    tile_regs_commit();
    cb_pop_front(CB_W16, E_D);
    cb_pop_front(CB_XN, RT * E_D);

    tile_regs_wait();
    pack_reconfig_data_format(CB_O32);
    pack_tile<true>(0, CB_O32, 0);
    pack_tile<true>(1, CB_O32, 1);
    tile_regs_release();
    cb_push_back(CB_O32, 2);
}

// ------------------------------------------------------------------ Group 0 K_IN dense linear (RT=2, K=24, N=3)
LB_OS void kin_linear_24x3(bool apply_silu, uint32_t B, uint32_t XN_BASE, bool mask_and_stemb) {
    cb_point(CB_XN, XN_BASE, RT * E_D, T16);
    cb_point(CB_W16, B + B_KIN_W, 72, T16);
    cb_point(CB_S16, B + B_S16, 3, T16);
    cb_wait_front(CB_XN, RT * E_D);
    cb_wait_front(CB_W16, 72);
    cb_wait_front(CB_S16, 3);

    tile_regs_acquire();
    // DST[r*3 + j] = XN[r, 0..23] @ W[j, 0..23] + bias[j] (W stored col-major: j*24 + k!)
    mm_init_f<MathFidelity::HiFi4>(CB_XN, CB_W16);
    for (uint32_t r = 0; r < 2; ++r) {
        for (uint32_t j = 0; j < 3; ++j) {
            for (uint32_t k = 0; k < E_D; ++k) {
                mm_f<MathFidelity::HiFi4>(CB_XN, CB_W16, r * E_D + k, j * E_D + k, r * 3 + j);
            }
        }
    }
    bcast_vec_init(CB_S16);
    for (uint32_t r = 0; r < 2; ++r) {
        for (uint32_t j = 0; j < 3; ++j) {
            bcast_vec_acc(CB_S16, j, r * 3 + j);
        }
    }
    if (apply_silu) {
        fast_silu_init();
        for (uint32_t i = 0; i < 6; ++i) fast_silu(i);
    }
    if (mask_and_stemb) {
        cb_point(CB_PART, B + B_KIN_MSK + T32, 2, T32);
        cb_wait_front(CB_PART, 2);
        load_init(CB_PART);
        copy_tile(CB_PART, 0, 6);
        copy_tile(CB_PART, 1, 7);
        mul_binary_tile_init();
        for (uint32_t j = 0; j < 3; ++j) {
            mul_binary_tile(0 * 3 + j, 6, 0 * 3 + j);
            mul_binary_tile(1 * 3 + j, 7, 1 * 3 + j);
        }
        cb_pop_front(CB_PART, 2);
        // Add resident state_emb (row 0 only!) onto r=0 tiles 0..2
        cb_wait_front(CB_STEMB, 3);
        for (uint32_t j = 0; j < 3; ++j) {
            load(CB_STEMB, j, 6);
            fadd(j, 6, j);
        }
    }
    tile_regs_commit();
    cb_pop_front(CB_XN, RT * E_D);
    cb_pop_front(CB_W16, 72);
    cb_pop_front(CB_S16, 3);

    if (mask_and_stemb) {
        cb_reserve_back(CB_XRES, 6);
        tile_regs_wait();
        pack_reconfig_data_format(CB_XRES);
        for (uint32_t i = 0; i < 6; ++i) pack_tile<true>(i, CB_XRES, i);
        tile_regs_release();
        cb_push_back(CB_XRES, 6);
    } else {
        cb_point(CB_O16, B + B_O16, 6, T16);
        cb_reserve_back(CB_O16, 6);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O16);
        for (uint32_t i = 0; i < 6; ++i) pack_tile<true>(i, CB_O16, i);
        tile_regs_release();
        cb_push_back(CB_O16, 6);
    }
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_XN, CB_W8, CB_O16);
    const uint32_t wid = get_arg_val<uint32_t>(2);
    const bool is_hub0 = (wid == WID_HUB0);
    const uint32_t g = (wid < 96) ? (wid >> 3) : 0xFF;
    const uint32_t c = (wid < 96) ? (wid & 7u) : 0xFF;
    const bool is_qlead = (g < 8 && ((c & 1u) == 0));
    const bool is_klead = (g == 8);

    const uint32_t B = cbase(CB_BIG);
    const uint32_t XN_BASE = cbase(CB_XN);

    cb_wait_front(CB_CONST, CST_N_EXP);
    if (is_qlead || is_klead) cb_wait_front(CB_ROPE, 16);
    if (is_qlead) cb_wait_front(CB_MSK, 2 * K_TOT);

    cb_wait_front(CB_CTRL, 1);
    const uint32_t num_steps = read_tile_value(CB_CTRL, 0, 0);
    const uint32_t dt_bits = read_tile_value(CB_CTRL, 0, 1);
    cb_pop_front(CB_CTRL, 1);

    if (wid == WID_IDLE) {
        cb_pop_front(CB_CONST, CST_N_EXP);
        return;
    }

    // HUB0 boot: load NOISE[0..3] -> permanent fp32 CB_XRES[0..3] + step-0 bf16 CB_O16[0..3]
    if (is_hub0) {
        cb_point(CB_MR, B + B_MR, 4, T32);
        cb_point(CB_O16, B + B_O16, 4, T16);
        cb_wait_front(CB_MR, 4);
        cb_reserve_back(CB_XRES, 4);
        cb_reserve_back(CB_O16, 4);
        tile_regs_acquire();
        load_init(CB_MR);
        for (uint32_t i = 0; i < 4; ++i) copy_tile(CB_MR, i, i);
        tile_regs_commit();
        cb_pop_front(CB_MR, 4);
        tile_regs_wait();
        pack_reconfig_data_format(CB_XRES);
        for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, CB_XRES, i);
        pack_reconfig_data_format(CB_O16);
        for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, CB_O16, i);
        tile_regs_release();
        cb_push_back(CB_XRES, 4);
        cb_push_back(CB_O16, 4);
    }

    // Group 0 one-time state_emb (row 0) -> permanent fp32 CB_STEMB[0..2]
    if (g == 0) {
        cb_point(CB_W16, B + B_KIN_W, 6, T16);
        cb_point(CB_S16, B + B_S16, 3, T16);
        cb_point(CB_PART, B + B_KIN_MSK, 1, T32);
        cb_point(CB_Q_PEER, B + B_H_STATE, 2, T16);
        cb_wait_front(CB_W16, 6);
        cb_wait_front(CB_S16, 3);
        cb_wait_front(CB_PART, 1);
        cb_wait_front(CB_Q_PEER, 2);

        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_Q_PEER, CB_W16);
        for (uint32_t j = 0; j < 3; ++j) {
            mm_f<MathFidelity::HiFi4>(CB_Q_PEER, CB_W16, 0, j * 2 + 0, j);
            mm_f<MathFidelity::HiFi4>(CB_Q_PEER, CB_W16, 1, j * 2 + 1, j);
        }
        bcast_vec_init(CB_S16);
        for (uint32_t j = 0; j < 3; ++j) bcast_vec_acc(CB_S16, j, j);
        load(CB_PART, 0, 3);  // M_ROW0
        mul_binary_tile_init();
        for (uint32_t j = 0; j < 3; ++j) mul_binary_tile(j, 3, j);
        tile_regs_commit();
        cb_pop_front(CB_Q_PEER, 2);
        cb_pop_front(CB_W16, 6);
        cb_pop_front(CB_S16, 3);
        cb_pop_front(CB_PART, 1);

        cb_reserve_back(CB_STEMB, 3);
        tile_regs_wait();
        pack_reconfig_data_format(CB_STEMB);
        for (uint32_t j = 0; j < 3; ++j) pack_tile<true>(j, CB_STEMB, j);
        tile_regs_release();
        cb_push_back(CB_STEMB, 3);
    }

    // ================================================================
    // N EULER STEPS x 36 SPARSE-MoE LAYERS!
    // ================================================================
    for (uint32_t s = 0; s < num_steps; ++s) {
        // ---- Step Op 0: K_IN (Group 0) ----
        if (g == 0) {
            if (s > 0) {
                cb_wait_front(CB_XRES, 6);
                cb_pop_front(CB_XRES, 6);
            }
            // action_in_proj: x_t[2, 2] @ W_act_in[2, 3] + b_act_in[3] -> CB_O16[6]
            cb_point(CB_W16, B + B_KIN_W, 6, T16);
            cb_point(CB_S16, B + B_S16, 3, T16);
            cb_point(CB_Q_PEER, B + B_Q_PEER, 4, T16);
            cb_point(CB_O16, B + B_O16, 6, T16);
            cb_wait_front(CB_W16, 6);
            cb_wait_front(CB_S16, 3);
            cb_wait_front(CB_Q_PEER, 4);
            cb_reserve_back(CB_O16, 6);

            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_Q_PEER, CB_W16);
            for (uint32_t r = 0; r < 2; ++r) {
                for (uint32_t j = 0; j < 3; ++j) {
                    mm_f<MathFidelity::HiFi4>(CB_Q_PEER, CB_W16, r * 2 + 0, j * 2 + 0, r * 3 + j);
                    mm_f<MathFidelity::HiFi4>(CB_Q_PEER, CB_W16, r * 2 + 1, j * 2 + 1, r * 3 + j);
                }
            }
            bcast_vec_init(CB_S16);
            for (uint32_t r = 0; r < 2; ++r) {
                for (uint32_t j = 0; j < 3; ++j) bcast_vec_acc(CB_S16, j, r * 3 + j);
            }
            tile_regs_commit();
            cb_pop_front(CB_Q_PEER, 4);
            cb_pop_front(CB_W16, 6);
            cb_pop_front(CB_S16, 3);
            tile_regs_wait();
            pack_reconfig_data_format(CB_O16);
            for (uint32_t i = 0; i < 6; ++i) pack_tile<true>(i, CB_O16, i);
            tile_regs_release();
            cb_push_back(CB_O16, 6);

            // action_time_mlp_in + silu -> CB_O16[6]
            kin_linear_24x3(true, B, XN_BASE, false);
            // action_time_mlp_out * M_ACT_ROWS + CB_STEMB -> CB_XRES[6]
            kin_linear_24x3(false, B, XN_BASE, true);
        }

        // ---- 36 Sparse-MoE Layers ----
        for (uint32_t l = 0; l < E_L; ++l) {
            // 1. ADANORM_1
            run_adanorm_clean(wid, g, B, false);

            // 2. QKV + RoPE + FlashAttn + O_proj (all 96 workers)
            if (wid < 96) {
                cb_point(CB_XN, XN_BASE, RT * E_D, T16);
                cb_point(CB_S16, B + B_S16, 2, T16);
                cb_wait_front(CB_XN, RT * E_D);
                cb_wait_front(CB_S16, 2);

                tile_regs_acquire();
                mm_stream_r2_ct2<EXP_FID>(CB_XN, E_D);
                bcast_vec_init(CB_S16);
                bcast_vec_acc(CB_S16, 0, 0);
                bcast_vec_acc(CB_S16, 1, 1);
                bcast_vec_acc(CB_S16, 0, 2);
                bcast_vec_acc(CB_S16, 1, 3);
                tile_regs_commit();
                cb_pop_front(CB_XN, RT * E_D);
                cb_pop_front(CB_S16, 2);

                if (g >= 10) {
                    // V_suf: pack 4 bfp8 tiles directly to CB_O8!
                    cb_point(CB_O8, B + B_O8, 4, T8);
                    cb_reserve_back(CB_O8, 4);
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_O8);
                    for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, CB_O8, i);
                    tile_regs_release();
                    cb_push_back(CB_O8, 4);
                } else if ((g < 8 && (c & 1u)) || g == 9) {
                    // Odd Q lane or K d=2,3: pack 4 bf16 tiles -> CB_O16 -> peer!
                    cb_point(CB_O16, B + B_O16, 4, T16);
                    cb_reserve_back(CB_O16, 4);
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_O16);
                    for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, CB_O16, i);
                    tile_regs_release();
                    cb_push_back(CB_O16, 4);
                } else {
                    // Q-leader (g<8 even) or K-leader (g==8): pack local d=0,1 -> CB_Q16 -> RoPE!
                    cb_point(CB_Q16, B + B_Q16, 4, T16);
                    cb_point(CB_Q_PEER, B + B_Q_PEER, 4, T16);
                    cb_reserve_back(CB_Q16, 4);
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_Q16);
                    for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, CB_Q16, i);
                    tile_regs_release();
                    cb_push_back(CB_Q16, 4);

                    run_rope_128(g < 8, B);
                    if (g < 8) {
                        run_flash_attn(B);
                    }
                }

                // 3. O_proj (g=0..7)
                if (g < 8) {
                    cb_point(CB_KV, B + B_CTX, 32, T8);
                    cb_wait_front(CB_KV, 32);

                    tile_regs_acquire();
                    mm_stream_r2_ct1_3cols<EXP_FID>(CB_KV, 16);
                    tile_regs_commit();
                    cb_pop_front(CB_KV, 32);

                    // Pack in row-major order [r0: j=0..2 | r1: j=0..2]
                    const uint32_t ocb = (g == 0) ? CB_PF : CB_O32;
                    cb_point(ocb, B + ((g == 0) ? B_MOE_ACC : B_O32), 6, T32);
                    cb_reserve_back(ocb, 6);
                    tile_regs_wait();
                    pack_reconfig_data_format(ocb);
                    for (uint32_t j = 0; j < 3; ++j) {
                        pack_tile<true>(j * 2 + 0, ocb, 0 * 3 + j);
                        pack_tile<true>(j * 2 + 1, ocb, 1 * 3 + j);
                    }
                    tile_regs_release();
                    cb_push_back(ocb, 6);

                    if (g == 0) {
                        group0_reduce_residual(7, true, B + B_PART_O, B);
                    }
                }
            }

            // 4. ADANORM_2 + HUB0 Router
            run_adanorm_clean(wid, g, B, false);
            if (is_hub0) {
                hub0_router_trisc(B, XN_BASE);
                continue;
            }

            // 5. SPARSE MoE + SHARED EXPERT (all 96 workers in 12 groups!)
            cb_wait_front(CB_META, 1);
            const uint32_t n_my = read_tile_value(CB_META, 0, 0);
            uint32_t is_sh[3];
            for (uint32_t m = 0; m < 3; ++m) is_sh[m] = read_tile_value(CB_META, 0, 1 + m);
            cb_pop_front(CB_META, 1);

            if (n_my > 0) {
                cb_point(CB_XN, XN_BASE, RT * E_D, T16);
                cb_wait_front(CB_XN, RT * E_D);
            }

            for (uint32_t m = 0; m < n_my; ++m) {
                const uint32_t np = is_sh[m] ? 3u : 2u;
                const uint32_t it = is_sh[m] ? SH_I : MOE_I;
                const uint32_t he_stride = (g == 0) ? (32 * T8) : (48 * T8);
                const uint32_t he_addr = B + B_HE0 + (m & 1u) * he_stride;

                // 5a. GU: np pairs of [up, gate] -> silu(gate) * up -> CB_O8 [r0: 0..np-1 | r1: 0..np-1]
                cb_point(CB_O8, B + B_O8, 2 * np, T8);
                cb_reserve_back(CB_O8, 2 * np);
                for (uint32_t p = 0; p < np; ++p) {
                    tile_regs_acquire();
                    mm_stream_r2_ct2<EXP_FID>(CB_XN, E_D);
                    // DST 0=r0_up, 1=r0_gate, 2=r1_up, 3=r1_gate
                    fast_silu_init();
                    fast_silu(1);
                    fast_silu(3);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                    mul_binary_tile(2, 3, 2);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_O8);
                    pack_tile<true>(0, CB_O8, 0 * np + p);
                    pack_tile<true>(2, CB_O8, 1 * np + p);
                    tile_regs_release();
                }
                cb_push_back(CB_O8, 2 * np);

                // 5b. DOWN: H_e [2, it] @ W_down [it, 3] -> Y_e [6 bf16] -> multiply by CB_RWT + accumulate fp32!
                cb_point(CB_KV, he_addr, 2 * it, T8);
                cb_point(CB_RWT, B + B_RWT, 2, T16);
                cb_point(CB_Q16, B + B_YE, 6, T16);
                cb_wait_front(CB_KV, 2 * it);
                cb_wait_front(CB_RWT, 2);

                tile_regs_acquire();
                mm_stream_r2_ct1_3cols<EXP_FID>(CB_KV, it);
                tile_regs_commit();
                cb_pop_front(CB_KV, 2 * it);

                cb_reserve_back(CB_Q16, 6);
                tile_regs_wait();
                pack_reconfig_data_format(CB_Q16);
                for (uint32_t j = 0; j < 3; ++j) {
                    pack_tile<true>(j * 2 + 0, CB_Q16, 0 * 3 + j);
                    pack_tile<true>(j * 2 + 1, CB_Q16, 1 * 3 + j);
                }
                tile_regs_release();
                cb_push_back(CB_Q16, 6);
                cb_wait_front(CB_Q16, 6);

                // Weighted fp32 accumulation: acc += Y_e * col0(RWT)
                const bool is_last = (m + 1 == n_my);
                const bool out_to_o32 = (is_last && g > 0);
                const uint32_t dst_cb = out_to_o32 ? CB_O32 : CB_PF;
                if (m > 0) {
                    cb_point(CB_PF, B + B_MOE_ACC, 6, T32);
                    cb_wait_front(CB_PF, 6);
                }
                tile_regs_acquire();
                mul_bcast_cols_acc2_init(CB_Q16, CB_RWT);
                for (uint32_t r = 0; r < 2; ++r) {
                    for (uint32_t j = 0; j < 3; ++j) {
                        mul_bcast_cols_acc2(CB_Q16, CB_RWT, r * 3 + j, r, r * 3 + j);
                    }
                }
                if (m > 0) {
                    load_init(CB_PF);
                    add_binary_tile_init();
                    for (uint32_t i = 0; i < 6; i += 2) {
                        copy_tile(CB_PF, i, 6);
                        copy_tile(CB_PF, i + 1, 7);
                        add_binary_tile(i, 6, i);
                        add_binary_tile(i + 1, 7, i + 1);
                    }
                }
                tile_regs_commit();
                cb_pop_front(CB_Q16, 6);
                cb_pop_front(CB_RWT, 2);
                if (m > 0) cb_pop_front(CB_PF, 6);

                cb_point(dst_cb, B + (out_to_o32 ? B_O32 : B_MOE_ACC), 6, T32);
                cb_reserve_back(dst_cb, 6);
                tile_regs_wait();
                pack_reconfig_data_format(dst_cb);
                for (uint32_t i = 0; i < 6; ++i) pack_tile<true>(i, dst_cb, i);
                tile_regs_release();
                cb_push_back(dst_cb, 6);
            }

            if (n_my > 0) {
                cb_pop_front(CB_XN, RT * E_D);
            } else if (g > 0) {
                // Rare case n_active < 11: emit 6 zero fp32 tiles so Group 0 reduction always sums exact 11 peers!
                cb_point(CB_O32, B + B_O32, 6, T32);
                cb_reserve_back(CB_O32, 6);
                tile_regs_acquire();
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_O32);
                for (uint32_t i = 0; i < 6; ++i) pack_tile<true>(i, CB_O32, i);
                tile_regs_release();
                cb_push_back(CB_O32, 6);
            }

            if (g == 0) {
                group0_reduce_residual(11, n_my > 0, B + B_PART_M, B);
            }
        }  // end 36 layers

        // ---- Step Final: FINAL_NORM + K_OUT + fp32 Euler Update on HUB0 ----
        run_adanorm_clean(wid, g, B, true);

        if (is_hub0) {
            cb_point(CB_XN, XN_BASE, RT * E_D, T16);
            cb_point(CB_W16, B + B_H_WOUT, RT * E_D, T16);
            cb_point(CB_S16, B + B_H_BOUT, 2, T16);
            cb_point(CB_MR, B + B_H_AMASK, 4, T32);
            cb_wait_front(CB_XN, RT * E_D);
            cb_wait_front(CB_W16, RT * E_D);
            cb_wait_front(CB_S16, 2);
            cb_wait_front(CB_MR, 4);
            cb_wait_front(CB_XRES, 4);

            // v_t [2, 2] = XN[2, 24] @ W_act_out[24, 2] + b_act_out[2]
            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_XN, CB_W16);
            for (uint32_t r = 0; r < 2; ++r) {
                for (uint32_t j = 0; j < 2; ++j) {
                    for (uint32_t k = 0; k < E_D; ++k) {
                        mm_f<MathFidelity::HiFi4>(CB_XN, CB_W16, r * E_D + k, j * E_D + k, r * 2 + j);
                    }
                }
            }
            bcast_vec_init(CB_S16);
            for (uint32_t r = 0; r < 2; ++r) {
                bcast_vec_acc(CB_S16, 0, r * 2 + 0);
                bcast_vec_acc(CB_S16, 1, r * 2 + 1);
            }
            // Mask v_t by M_ACT_OUT, scale by dt, add x_t (CB_XRES)!
            for (uint32_t i = 0; i < 4; ++i) {
                load(CB_MR, i, 4);
                fmul(i, 4, i);
                fscale(i, dt_bits);
                load(CB_XRES, i, 5);
                fadd(i, 5, i);
            }
            tile_regs_commit();
            cb_pop_front(CB_XN, RT * E_D);
            cb_pop_front(CB_W16, RT * E_D);
            cb_pop_front(CB_S16, 2);
            cb_pop_front(CB_MR, 4);
            cb_pop_front(CB_XRES, 4);

            const bool last_step = (s + 1 == num_steps);
            if (last_step) {
                cb_point(CB_O32, B + B_O32, 4, T32);
                cb_reserve_back(CB_O32, 4);
                tile_regs_wait();
                pack_reconfig_data_format(CB_O32);
                for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, CB_O32, i);
                tile_regs_release();
                cb_push_back(CB_O32, 4);
            } else {
                cb_reserve_back(CB_XRES, 4);
                cb_point(CB_O16, B + B_O16, 4, T16);
                cb_reserve_back(CB_O16, 4);
                tile_regs_wait();
                pack_reconfig_data_format(CB_XRES);
                for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, CB_XRES, i);
                pack_reconfig_data_format(CB_O16);
                for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, CB_O16, i);
                tile_regs_release();
                cb_push_back(CB_XRES, 4);
                cb_push_back(CB_O16, 4);
            }
        }
    }  // end num_steps
    if (g == 0) {
        cb_wait_front(CB_XRES, 6);
        cb_pop_front(CB_XRES, 6);
        cb_wait_front(CB_STEMB, 3);
        cb_pop_front(CB_STEMB, 3);
    }
    if (is_qlead || is_klead) cb_pop_front(CB_ROPE, 16);
    if (is_qlead) cb_pop_front(CB_MSK, 2 * K_TOT);
    cb_pop_front(CB_CONST, CST_N_EXP);
}
