// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (MOLMO_EXPERT) TRISC:
//   - Phase 1: Fused PreCtx (W_ctx_k/v + context_norm(768) + k_norm(96) -> direct L1 bfp8 CB_KV_L1 [d,t] K & [t,d] V!)
//   - Phase 2: Zero-barrier 4-Band Disjoint Multi-Hub denoising engine:
//       * ROW_MOP=true + k_steps block matmuls from 128-tile CB_W8 ring
//       * Compact 1-row CST_E0 broadcasts (HiFi2 bit-exact!)
//       * 1-hop 128B transposed stat reduction (1 FPU MM on HUB0!)
//       * Fast LREG12-14 hoisted SFPU (fast_silu, fast_exp, fast_recip, fast_rms_rsqrt) + VectorMode::R/C!
//       * Exact 96D RoPE with HiFi2 P_ROT96 (2x faster than HiFi4, bit-exact on bf16!)
//       * 24-core 3-way split-K single-chunk CROSS_ATTN + 3-way online softmax merge (VectorMode::C + mul_bcast_cols_acc2!)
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
#include "api/compute/transpose_dest.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "me_defs.hpp"

using namespace molmo;
using namespace me;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t EPS_E = get_compile_time_arg_val(CT_EPS_E);
constexpr uint32_t INV_ED = get_compile_time_arg_val(CT_INV_ED);
constexpr uint32_t INV_HD = get_compile_time_arg_val(CT_INV_HD);
constexpr uint32_t Q_SCALE = get_compile_time_arg_val(CT_Q_SCALE);
constexpr uint32_t KV_L_TILES = 6 * PT;
constexpr uint32_t KV_L_BYTES = KV_L_TILES * T8;

#ifdef MOLMO_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(MOLMO_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
// bfp8 Expert matmuls use LoFi under default HiFi2 (matching smolvla/lawam); HiFi3+ respected!
constexpr MathFidelity EXP_FID = (MM_FID == MathFidelity::HiFi2 || MM_FID == MathFidelity::LoFi)
                                     ? MathFidelity::LoFi
                                     : MM_FID;
#ifdef MOLMO_ATT_FID
constexpr MathFidelity ATT_FID_CFG = static_cast<MathFidelity>(MOLMO_ATT_FID);
#else
constexpr MathFidelity ATT_FID_CFG = MathFidelity::HiFi2;
#endif
constexpr MathFidelity ATT_FID = (ATT_FID_CFG == MathFidelity::HiFi2 || ATT_FID_CFG == MathFidelity::LoFi)
                                     ? MathFidelity::LoFi
                                     : ATT_FID_CFG;

// ------------------------------------------------------------------ Fast SFPU wrappers
ALWI void fast_silu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::mo_silu_fast_init)); }
// CHUNK_SIZE=10 valid rows (0..9) live entirely in faces 0 & 1 (VectorMode::R), 6 pairs = rows 0..11!
ALWI void fast_silu_act(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, mo_silu_fast, (DST_ACCUM_MODE, 6), idst, VectorMode::R));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::mo_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst, VectorMode vm = VectorMode::R) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, mo_recip_fast, (DST_ACCUM_MODE), idst, vm));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::mo_rsqrt_fast_init)); }
template <uint32_t SCALE_BITS, uint32_t EPS_BITS>
ALWI void fast_rms_rsqrt(uint32_t idst, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, mo_rms_rsqrt_fast, (SCALE_BITS, EPS_BITS, DST_ACCUM_MODE), idst, vm));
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

// Continuous page-by-page ROW_MOP=true block matmul from 160-tile CB_W8 ring (WP_TILES = 8)!
template <uint32_t CT_DIM, MathFidelity FID = EXP_FID>
MO_HOT void mm_stream(uint32_t in0, uint32_t kt, uint32_t in0_off = 0) {
    constexpr uint32_t K_PER_PAGE = WP_TILES / CT_DIM;  // 8 (ct=1) or 4 (ct=2)
    reconfig_data_format(CB_W8, in0);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(in0, CB_W8, 0, CT_DIM, 1)));
    UNPACK((llk_unpack_AB_matmul_init(in0, CB_W8, 0, CT_DIM, 1, K_PER_PAGE)));
    for (uint32_t k0 = 0; k0 < kt; k0 += K_PER_PAGE) {
        cb_wait_front(CB_W8, WP_TILES);
        UNPACK(({
            for (uint32_t dk = 0; dk < K_PER_PAGE; ++dk) {
                llk_unpack_AB_matmul(in0, CB_W8, in0_off + k0 + dk, dk * CT_DIM, CT_DIM, 1, K_PER_PAGE);
            }
        }));
        MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, CT_DIM, 1, K_PER_PAGE)));
        cb_pop_front(CB_W8, WP_TILES);
    }
}

// Bit-exact 1-row vector broadcast via CST_E0 @ CB_S16 (HiFi2 preserves all 7 bf16 mantissa bits!)
ALWI void bcast_vec_init() { mm_init_f<MathFidelity::HiFi2>(CB_CONST, CB_S16); }
ALWI void bcast_vec_acc(uint32_t s16_idx, uint32_t dst) {
    mm_f<MathFidelity::HiFi2>(CB_CONST, CB_S16, CST_E0, s16_idx, dst);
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

ALWI void load_init(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
}
ALWI void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    load_init(cb);
    copy_tile(cb, tile, dst);
}
ALWI void fmul(uint32_t a, uint32_t b, uint32_t o, VectorMode vm = VectorMode::RC) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o, vm);
}
ALWI void fadd(uint32_t a, uint32_t b, uint32_t o, VectorMode vm = VectorMode::RC) {
    add_binary_tile_init();
    add_binary_tile(a, b, o, vm);
}
ALWI void fscale(uint32_t a, uint32_t bits, VectorMode vm = VectorMode::RC) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits, vm);
}
ALWI void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

MO_OS void signal_brisc(uint32_t addr) {
    cb_point(CB_O32, addr, 1, T32);
    cb_reserve_back(CB_O32, 1);
    cb_push_back(CB_O32, 1);
}

// ------------------------------------------------------------------ Phase 1: 2-Row Batched Fused PreCtx -> CB_KV_L1!
MO_OS void run_prectx_trisc(uint32_t wid, uint32_t x, uint32_t y, uint32_t B, uint32_t KV_BASE) {
    if (wid >= 96) {
        return;
    }
    const bool horiz = (wid < 72);
    const uint32_t h = horiz ? x : y;
    cb_point(CB_Q, B + B_P_Q, 2 * E_HD, T16);
    cb_point(CB_PF, B + B_P_PF, 2, T32);
    cb_point(CB_SCR, B + B_P_SCR, 2, T32);

    for (uint32_t pass = 0; pass < 2; ++pass) {
        cb_point(CB_W16, B + B_P_W, 96, T16);
        cb_wait_front(CB_W16, 96);

        uint32_t pair_i = 0;
        for (uint32_t lslot = 0; lslot < 3; ++lslot) {
            cb_point(CB_KV_L1, KV_BASE + lslot * KV_L_BYTES, KV_L_TILES, T8);
            for (uint32_t r = 0; r < PT; r += 2, ++pair_i) {
                const uint32_t slot = pair_i & 1u;
                const uint32_t in_base = B + B_P_IN0 + slot * (2 * V_NKV) * T8;
                const uint32_t sq_base = B + B_P_SQ + slot * 16 * T32;
                const uint32_t my_sq = sq_base + h * 2 * T32;

                cb_point(CB_KV, in_base, 2 * V_NKV, T8);
                cb_point(CB_O32, my_sq, 2, T32);
                cb_wait_front(CB_KV, 2 * V_NKV);

                // 1) raw[2, 3] = IN0[2, 32] @ W_ctx[32, 3] (ROW_MOP=true, ct=3, rt=2, k_steps=32 -> 2x W_ctx reuse!)
                tile_regs_acquire();
                reconfig_data_format(CB_W16, CB_KV);
                MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE, true>(CB_KV, CB_W16, 0, E_HD, 2)));
                UNPACK((llk_unpack_AB_matmul_init(CB_KV, CB_W16, 0, E_HD, 2, V_NKV)));
                UNPACK(({
                    for (uint32_t k = 0; k < V_NKV; ++k) {
                        llk_unpack_AB_matmul(CB_KV, CB_W16, k, k * E_HD, E_HD, 2, V_NKV);
                    }
                }));
                MATH((llk_math_matmul<MM_FID, MM_THROTTLE, true>(0, E_HD, 2, V_NKV)));
                tile_regs_commit();
                cb_pop_front(CB_KV, 2 * V_NKV);

                cb_reserve_back(CB_Q, 2 * E_HD);
                tile_regs_wait();
                pack_reconfig_data_format(CB_Q);
                for (uint32_t i = 0; i < 2 * E_HD; ++i) pack_tile<true>(i, CB_Q, i);
                tile_regs_release();
                cb_push_back(CB_Q, 2 * E_HD);
                cb_wait_front(CB_Q, 2 * E_HD);

                // 2) 2-row local sum_sq -> CB_O32[0..1]
                tile_regs_acquire();
                mul_acc2_init(CB_Q, CB_Q);
                for (uint32_t rr = 0; rr < 2; ++rr) {
                    for (uint32_t dd = 0; dd < E_HD; ++dd) {
                        mul_acc2(CB_Q, CB_Q, rr * E_HD + dd, rr * E_HD + dd, rr);
                    }
                }
                tile_regs_commit();
                cb_reserve_back(CB_O32, 2);
                tile_regs_wait();
                pack_reconfig_data_format(CB_O32);
                pack_tile<true>(0, CB_O32, 0);
                pack_tile<true>(1, CB_O32, 1);
                tile_regs_release();
                cb_push_back(CB_O32, 2);

                // 3) Wait 8-core x 2-row sum_sq -> rstd_768[0..1] -> apply context_norm(768)
                cb_point(CB_STAT, sq_base, 16, T32);
                cb_wait_front(CB_STAT, 16);
                tile_regs_acquire();
                mm_init_f<MathFidelity::HiFi2>(CB_STAT, CB_CONST);
                for (uint32_t g = 0; g < 8; ++g) {
                    mm_f<MathFidelity::HiFi2>(CB_STAT, CB_CONST, 2 * g + 0, CST_ONES, 0);
                    mm_f<MathFidelity::HiFi2>(CB_STAT, CB_CONST, 2 * g + 1, CST_ONES, 1);
                }
                fast_rsqrt_init();
                fast_rms_rsqrt<INV_ED, EPS_E>(0, VectorMode::RC);
                fast_rms_rsqrt<INV_ED, EPS_E>(1, VectorMode::RC);
                tile_regs_commit();
                cb_pop_front(CB_STAT, 16);

                cb_reserve_back(CB_SCR, 2);
                tile_regs_wait();
                pack_reconfig_data_format(CB_SCR);
                pack_tile<true>(0, CB_SCR, 0);
                pack_tile<true>(1, CB_SCR, 1);
                tile_regs_release();
                cb_push_back(CB_SCR, 2);
                cb_wait_front(CB_SCR, 2);

                tile_regs_acquire();
                fpu_mul_init(CB_Q, CB_SCR);
                for (uint32_t rr = 0; rr < 2; ++rr) {
                    for (uint32_t dd = 0; dd < E_HD; ++dd) {
                        fpu_mul(CB_Q, CB_SCR, rr * E_HD + dd, rr, rr * E_HD + dd);
                    }
                }
                tile_regs_commit();
                cb_pop_front(CB_SCR, 2);
                cb_pop_front(CB_Q, 2 * E_HD);

                if (pass == 1) {
                    // V: pack 2 rows directly to permanent L1 bfp8 CB_KV_L1 at [3*PT + (r+rr)*3 + dd]!
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_KV_L1);
                    for (uint32_t rr = 0; rr < 2; ++rr) {
                        for (uint32_t dd = 0; dd < E_HD; ++dd) {
                            pack_tile<true>(rr * E_HD + dd, CB_KV_L1, E_HD * PT + (r + rr) * E_HD + dd);
                        }
                    }
                    tile_regs_release();
                } else {
                    // K: pack K_ctxnorm -> CB_Q[0..5], compute k_norm(96) for both rows -> CB_KV_L1 [dd*PT + r + rr]!
                    cb_reserve_back(CB_Q, 2 * E_HD);
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_Q);
                    for (uint32_t i = 0; i < 2 * E_HD; ++i) pack_tile<true>(i, CB_Q, i);
                    tile_regs_release();
                    cb_push_back(CB_Q, 2 * E_HD);
                    cb_wait_front(CB_Q, 2 * E_HD);

                    tile_regs_acquire();
                    mul_acc2_init(CB_Q, CB_Q);
                    for (uint32_t rr = 0; rr < 2; ++rr) {
                        for (uint32_t dd = 0; dd < E_HD; ++dd) {
                            mul_acc2(CB_Q, CB_Q, rr * E_HD + dd, rr * E_HD + dd, rr);
                        }
                    }
                    tile_regs_commit();
                    cb_reserve_back(CB_PF, 2);
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_PF);
                    pack_tile<true>(0, CB_PF, 0);
                    pack_tile<true>(1, CB_PF, 1);
                    tile_regs_release();
                    cb_push_back(CB_PF, 2);
                    cb_wait_front(CB_PF, 2);

                    tile_regs_acquire();
                    mm_init_f<MathFidelity::HiFi2>(CB_PF, CB_CONST);
                    mm_f<MathFidelity::HiFi2>(CB_PF, CB_CONST, 0, CST_ONES, 0);
                    mm_f<MathFidelity::HiFi2>(CB_PF, CB_CONST, 1, CST_ONES, 1);
                    fast_rsqrt_init();
                    fast_rms_rsqrt<INV_HD, EPS_E>(0, VectorMode::RC);
                    fast_rms_rsqrt<INV_HD, EPS_E>(1, VectorMode::RC);
                    tile_regs_commit();
                    cb_pop_front(CB_PF, 2);

                    cb_reserve_back(CB_SCR, 2);
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_SCR);
                    pack_tile<true>(0, CB_SCR, 0);
                    pack_tile<true>(1, CB_SCR, 1);
                    tile_regs_release();
                    cb_push_back(CB_SCR, 2);
                    cb_wait_front(CB_SCR, 2);

                    tile_regs_acquire();
                    fpu_mul_init(CB_Q, CB_SCR);
                    for (uint32_t rr = 0; rr < 2; ++rr) {
                        for (uint32_t dd = 0; dd < E_HD; ++dd) {
                            fpu_mul(CB_Q, CB_SCR, rr * E_HD + dd, rr, rr * E_HD + dd);
                        }
                    }
                    tile_regs_commit();
                    cb_pop_front(CB_SCR, 2);
                    cb_pop_front(CB_Q, 2 * E_HD);

                    tile_regs_wait();
                    pack_reconfig_data_format(CB_KV_L1);
                    for (uint32_t rr = 0; rr < 2; ++rr) {
                        for (uint32_t dd = 0; dd < E_HD; ++dd) {
                            pack_tile<true>(rr * E_HD + dd, CB_KV_L1, dd * PT + r + rr);
                        }
                    }
                    tile_regs_release();
                }
            }
        }
        cb_pop_front(CB_W16, 96);
        signal_brisc(B + B_P_PF);
    }
}

// ------------------------------------------------------------------ Phase 2 Helpers
// 1-Hop 128B Transposed Stat ADANORM (overlaps bcast_vec + load(XRES) with HUB0 rstd + VectorMode::R!)
MO_NOINL void run_adanorm_trisc(uint32_t wid, uint32_t B) {
    if (wid < E_D) {
        cb_point(CB_PF, B + B_PF, 1, T32);
        cb_point(CB_O32, B + B_O32, 1, T32);
        cb_wait_front(CB_PF, 1);
        cb_reserve_back(CB_O32, 1);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi2>(CB_PF, CB_CONST);
        mm_f<MathFidelity::HiFi2>(CB_PF, CB_CONST, 0, CST_ONES, 0);
        transpose_dest_init<true, true>();
        transpose_dest<true, true>(0);
        tile_regs_commit();
        cb_pop_front(CB_PF, 1);
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_O32, 1);

        cb_point(CB_S16, B + B_S16, 2, T16);
        cb_point(CB_MR, B + B_MR, 1, T32);
        cb_point(CB_O8, B + B_O16, 1, T8);
        cb_wait_front(CB_S16, 2);
        cb_wait_front(CB_XRES, 1);
        cb_reserve_back(CB_O8, 1);

        // Overlap 2x CST_E0 vec broadcasts + load(XRES) while HUB0 computes rstd in parallel!
        tile_regs_acquire();
        bcast_vec_init();
        bcast_vec_acc(0, 2);  // 1 + scale
        bcast_vec_acc(1, 3);  // shift
        load(CB_XRES, 0, 0);
        cb_wait_front(CB_MR, 1);
        load(CB_MR, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0, VectorMode::R);
        mul_binary_tile(0, 2, 0, VectorMode::R);
        fadd(0, 3, 0, VectorMode::R);
        tile_regs_commit();
        cb_pop_front(CB_MR, 1);
        cb_pop_front(CB_S16, 2);
        tile_regs_wait();
        pack_to(0, CB_O8, 0);
        tile_regs_release();
        cb_push_back(CB_O8, 1);
    } else if (wid == WID_HUB0) {
        cb_point(CB_STAT, B + B_H_STAT, 1, T32);
        cb_point(CB_O32, B + B_O32, 1, T32);
        cb_wait_front(CB_STAT, 1);
        cb_reserve_back(CB_O32, 1);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi2>(CB_CONST, CB_STAT);
        mm_f<MathFidelity::HiFi2>(CB_CONST, CB_STAT, CST_ONES, 0, 0);
        transpose_dest_init<true, true>();
        transpose_dest<true, true>(0);
        fast_rsqrt_init();
        fast_rms_rsqrt<INV_ED, EPS_E>(0, VectorMode::R);
        tile_regs_commit();
        cb_pop_front(CB_STAT, 1);
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_O32, 1);
    }
}

// Generic 3-band or 4-band K-split gated residual projection (overlaps bias/gate/XRES + VectorMode::R!)
MO_NOINL void run_res_proj_trisc(
    uint32_t band, bool active, uint32_t n_peers, uint32_t k_slice, uint32_t B, uint32_t ACT_BASE) {
    if (!active) {
        return;
    }
    cb_point(CB_ACT, ACT_BASE, k_slice, T8);
    cb_wait_front(CB_ACT, k_slice);

    tile_regs_acquire();
    mm_stream<1>(CB_ACT, k_slice);
    if (band != 0) {
        tile_regs_commit();
        cb_pop_front(CB_ACT, k_slice);
        cb_point(CB_O32, B + B_O32, 1, T32);
        cb_reserve_back(CB_O32, 1);
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_O32, 1);
        return;
    }

    cb_point(CB_S16, B + B_S16, 2, T16);
    cb_point(CB_PART, B + B_PART, n_peers, T32);
    cb_wait_front(CB_S16, 2);
    cb_wait_front(CB_XRES, 1);

    // Overlap bias, gate, and XRES load while peer partials arrive!
    bcast_vec_init();
    bcast_vec_acc(0, 0);  // + bias
    bcast_vec_acc(1, 2);  // gate
    load(CB_XRES, 0, 1);
    cb_wait_front(CB_PART, n_peers);
    load_init(CB_PART);
    for (uint32_t p = 0; p < n_peers; ++p) copy_tile(CB_PART, p, 3 + p);
    add_binary_tile_init();
    for (uint32_t p = 0; p < n_peers; ++p) add_binary_tile(0, 3 + p, 0, VectorMode::R);
    fmul(0, 2, 0, VectorMode::R);
    fadd(0, 1, 0, VectorMode::R);
    fmul(0, 0, 1, VectorMode::R);  // x_new^2 -> CB_PF[0] for upcoming ADANORM!
    tile_regs_commit();

    cb_pop_front(CB_PART, n_peers);
    cb_pop_front(CB_S16, 2);
    cb_pop_front(CB_ACT, k_slice);
    cb_pop_front(CB_XRES, 1);

    cb_point(CB_PF, B + B_PF, 1, T32);
    cb_reserve_back(CB_XRES, 1);
    cb_reserve_back(CB_PF, 1);
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    pack_to(1, CB_PF, 0);
    tile_regs_release();
    cb_push_back(CB_XRES, 1);
    cb_push_back(CB_PF, 1);
}

// Local 3-tile head RMSNorm(96) (VectorMode::R!)
MO_NOINL void head_rms_norm_3t(uint32_t B, bool scale_q, uint32_t dst_cb, uint32_t dst_addr, uint32_t dup_cb = 0xFF) {
    cb_point(CB_PF, B + B_PF, 1, T32);
    cb_point(CB_SCR, B + B_SCR, 1, T32);
    cb_wait_front(CB_Q, 1);
    cb_wait_front(CB_Q_PEER, 2);

    tile_regs_acquire();
    mul_acc2_init(CB_Q, CB_Q);
    mul_acc2(CB_Q, CB_Q, 0, 0, 0);
    mul_acc2_init(CB_Q_PEER, CB_Q_PEER);
    mul_acc2(CB_Q_PEER, CB_Q_PEER, 0, 0, 0);
    mul_acc2(CB_Q_PEER, CB_Q_PEER, 1, 1, 0);
    tile_regs_commit();
    cb_reserve_back(CB_PF, 1);
    tile_regs_wait();
    pack_to(0, CB_PF, 0);
    tile_regs_release();
    cb_push_back(CB_PF, 1);
    cb_wait_front(CB_PF, 1);

    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi2>(CB_PF, CB_CONST);
    mm_f<MathFidelity::HiFi2>(CB_PF, CB_CONST, 0, CST_ONES, 0);
    fast_rsqrt_init();
    fast_rms_rsqrt<INV_HD, EPS_E>(0, VectorMode::R);
    if (scale_q) {
        fscale(0, Q_SCALE, VectorMode::R);
    }
    tile_regs_commit();
    cb_pop_front(CB_PF, 1);
    cb_reserve_back(CB_SCR, 1);
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    tile_regs_release();
    cb_push_back(CB_SCR, 1);
    cb_wait_front(CB_SCR, 1);

    tile_regs_acquire();
    fpu_mul_init(CB_Q, CB_SCR);
    fpu_mul(CB_Q, CB_SCR, 0, 0, 0);
    fpu_mul_init(CB_Q_PEER, CB_SCR);
    fpu_mul(CB_Q_PEER, CB_SCR, 0, 0, 1);
    fpu_mul(CB_Q_PEER, CB_SCR, 1, 0, 2);
    tile_regs_commit();
    cb_pop_front(CB_SCR, 1);
    cb_pop_front(CB_Q, 1);
    cb_pop_front(CB_Q_PEER, 2);

    cb_point(dst_cb, dst_addr, E_HD, T16);
    cb_reserve_back(dst_cb, E_HD);
    if (dup_cb != 0xFF) {
        cb_point(dup_cb, B + B_O16, E_HD, T16);
        cb_reserve_back(dup_cb, E_HD);
    }
    tile_regs_wait();
    pack_reconfig_data_format(dst_cb);
    for (uint32_t dd = 0; dd < E_HD; ++dd) pack_tile<true>(dd, dst_cb, dd);
    if (dup_cb != 0xFF) {
        pack_reconfig_data_format(dup_cb);
        for (uint32_t dd = 0; dd < E_HD; ++dd) pack_tile<true>(dd, dup_cb, dd);
    }
    tile_regs_release();
    cb_push_back(dst_cb, E_HD);
    if (dup_cb != 0xFF) {
        cb_push_back(dup_cb, E_HD);
    }
}

// 1-tile Bidirectional Self-Attention on Q-leader (hardware SFPLOADMACRO exp_tile<true> + LoFi!)
MO_NOINL void run_self_attn_1t(uint32_t B) {
    cb_point(CB_Q_PEER, B + B_PEER_K, 2 * E_HD, T16);
    cb_point(CB_SS, B + B_SS, 1, T16);
    cb_point(CB_M, B + B_M, 1, T16);
    cb_point(CB_O8, B + B_O16, E_HD, T8);
    cb_wait_front(CB_Q, E_HD);
    cb_wait_front(CB_Q_PEER, 2 * E_HD);

    cb_reserve_back(CB_SS, 1);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_Q, CB_Q_PEER, 1);
    for (uint32_t dd = 0; dd < E_HD; ++dd) {
        mm_f<ATT_FID>(CB_Q, CB_Q_PEER, dd, dd, 0);
    }
    add_acc_init(CB_MSK, CB_CONST);
    add_acc(CB_MSK, CB_CONST, PT, CST_ZERO, 0);
    tile_regs_commit();
    cb_pop_front(CB_Q, E_HD);
    tile_regs_wait();
    pack_to(0, CB_SS, 0);
    tile_regs_release();
    cb_push_back(CB_SS, 1);
    cb_wait_front(CB_SS, 1);

    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, 0, CST_ONES, 0);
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
    exp_tile<true>(0, VectorMode::R);
    tile_regs_commit();
    cb_pop_front(CB_SS, 1);
    cb_pop_front(CB_M, 1);
    cb_reserve_back(CB_SS, 1);
    tile_regs_wait();
    pack_to(0, CB_SS, 0);
    tile_regs_release();
    cb_push_back(CB_SS, 1);
    cb_wait_front(CB_SS, 1);

    cb_reserve_back(CB_O8, E_HD);
    tile_regs_acquire();
    reconfig_data_format(CB_Q_PEER, CB_SS);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_Q_PEER, 0, E_HD, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_Q_PEER, 0, E_HD, 1, 1)));
    UNPACK((llk_unpack_AB_matmul(CB_SS, CB_Q_PEER, 0, E_HD, E_HD, 1, 1)));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, E_HD, 1, 1)));
    mm_init_f<MathFidelity::LoFi>(CB_SS, CB_CONST);
    mm_f<MathFidelity::LoFi>(CB_SS, CB_CONST, 0, CST_ONES, E_HD);
    fast_recip_init();
    fast_recip(E_HD, VectorMode::R);
    mul_binary_tile_init();
    for (uint32_t dd = 0; dd < E_HD; ++dd) mul_binary_tile(dd, E_HD, dd, VectorMode::R);
    tile_regs_commit();
    cb_pop_front(CB_SS, 1);
    cb_pop_front(CB_Q_PEER, 2 * E_HD);
    tile_regs_wait();
    pack_reconfig_data_format(CB_O8);
    for (uint32_t dd = 0; dd < E_HD; ++dd) pack_tile<true>(dd, CB_O8, dd);
    tile_regs_release();
    cb_push_back(CB_O8, E_HD);
}

// Single-chunk Cross-Attention for chunk `d` (n <= 7 tiles -> 1 DST acquire, hardware exp_tile<true> + LoFi!)
MO_NOINL void run_cross_attn_chunk(uint32_t d, uint32_t B) {
    const uint32_t t0 = ca_t0(PT, d);
    const uint32_t n = ca_n(PT, d);
    const uint32_t qcb = (d == 0) ? CB_Q : CB_Q_PEER;

    cb_point(CB_KV, B + B_KV, 2 * E_HD * n, T8);
    cb_point(CB_SS, B + B_SS, n, T16);
    cb_point(CB_M, B + B_M, 1, T16);
    if (d > 0) {
        cb_point(CB_Q_PEER, B + B_Q, E_HD, T16);
        cb_point(CB_O16, B + B_O16, E_HD + 1, T16);
        cb_point(CB_O32, B + B_O32, 1, T32);
        cb_reserve_back(CB_O16, E_HD + 1);
    } else {
        cb_point(CB_PL, B + B_PL, 1, T32);
    }

    cb_wait_front(qcb, E_HD);
    cb_wait_front(CB_KV, 2 * E_HD * n);

    // 1) Scores S[0..n-1] = Q @ K^T (K in [d, t] layout -> ONE single ct=n, rt=1, k_steps=3 ROW_MOP!) + PMASK
    cb_reserve_back(CB_SS, n);
    tile_regs_acquire();
    reconfig_data_format(CB_KV, qcb);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(qcb, CB_KV, 1, n, 1)));
    UNPACK((llk_unpack_AB_matmul_init(qcb, CB_KV, 1, n, 1, E_HD)));
    UNPACK(({
        for (uint32_t dd = 0; dd < E_HD; ++dd) {
            llk_unpack_AB_matmul(qcb, CB_KV, dd, dd * n, n, 1, E_HD);
        }
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, n, 1, E_HD)));
    add_acc_init(CB_MSK, CB_CONST);
    for (uint32_t i = 0; i < n; ++i) {
        add_acc(CB_MSK, CB_CONST, t0 + i, CST_ZERO, i);
    }
    tile_regs_commit();
    cb_pop_front(qcb, E_HD);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < n; ++i) pack_tile<true>(i, CB_SS, i);
    tile_regs_release();
    cb_push_back(CB_SS, n);
    cb_wait_front(CB_SS, n);

    // 2) Row max -> CB_M[0] (and for d > 0 pack directly into CB_O16[3]!)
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
    if (d > 0) {
        pack_to(0, CB_O16, E_HD);
    }
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, 1);
    cb_wait_front(CB_M, 1);

    // 3) P = exp(S - m) (software-pipelined FPU sub + hardware SFPLOADMACRO exp_tile<true>!)
    reconfig_data_format(CB_SS, CB_M);
    sub_bcast_cols_init(CB_SS, CB_M);
    exp_tile_init<true>();
    tile_regs_acquire();
    sub_tiles_bcast_cols(CB_SS, CB_M, 0, 0, 0);
    for (uint32_t i = 0; i + 1 < n; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i + 1, 0, i + 1);
        exp_tile<true>(i, VectorMode::R);
    }
    exp_tile<true>(n - 1, VectorMode::R);
    tile_regs_commit();
    cb_pop_front(CB_SS, n);
    if (d > 0) {
        cb_pop_front(CB_M, 1);
    }
    cb_reserve_back(CB_SS, n);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < n; ++i) pack_tile<true>(i, CB_SS, i);
    tile_regs_release();
    cb_push_back(CB_SS, n);
    cb_wait_front(CB_SS, n);

    // 4) O_part = P @ V (V at offset E_HD * n, ct=3, rt=1, k_steps=n!) & l_part = P @ ONES (LoFi, k_steps=n!)
    const uint32_t o_dst = (d == 0) ? CB_Q : CB_O16;
    const uint32_t l_dst = (d == 0) ? CB_PL : CB_O32;
    if (d == 0) {
        cb_point(CB_Q, B + B_Q, E_HD, T16);
        cb_reserve_back(CB_Q, E_HD);
    }
    cb_reserve_back(l_dst, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_KV, CB_SS);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_KV, 0, E_HD, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV, 0, E_HD, 1, n)));
    UNPACK(({
        const uint32_t v_base = E_HD * n;
        for (uint32_t i = 0; i < n; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_KV, i, v_base + i * E_HD, E_HD, 1, n);
        }
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, E_HD, 1, n)));
    reconfig_data_format(CB_CONST, CB_SS);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_SS, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_CONST, 0, 1, 1, n)));
    UNPACK(({
        for (uint32_t i = 0; i < n; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_CONST, i, CST_ONES, 1, 1, n);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(E_HD, 1, 1, n)));
    tile_regs_commit();
    cb_pop_front(CB_SS, n);
    cb_pop_front(CB_KV, 2 * E_HD * n);
    tile_regs_wait();
    pack_reconfig_data_format(o_dst);
    for (uint32_t dd = 0; dd < E_HD; ++dd) pack_tile<true>(dd, o_dst, dd);
    pack_to(E_HD, l_dst, 0);
    tile_regs_release();
    if (d > 0) {
        cb_push_back(CB_O16, E_HD + 1);
        cb_push_back(CB_O32, 1);
        return;
    }
    cb_push_back(CB_Q, E_HD);
    cb_push_back(CB_PL, 1);

    // 5) d == 0: 3-Way Online Softmax Merge (hardware exp_tile<true> + VectorMode::C + mul_bcast_cols_acc2!)
    cb_point(CB_Q_PEER, B + B_PEER_CA, 8, T16);
    cb_point(CB_PART, B + B_PART, 2, T32);
    cb_point(CB_D, B + B_D, 3, T16);
    cb_point(CB_O8, B + B_O16, E_HD, T8);

    cb_wait_front(CB_Q, E_HD);
    cb_wait_front(CB_PL, 1);
    cb_wait_front(CB_Q_PEER, 8);
    cb_wait_front(CB_PART, 2);

    cb_reserve_back(CB_D, 3);
    tile_regs_acquire();
    load_init(CB_M);
    copy_tile(CB_M, 0, 0);      // m0
    copy_tile(CB_M, 0, 1);      // m0
    load_init(CB_Q_PEER);
    copy_tile(CB_Q_PEER, 6, 2); // m1
    copy_tile(CB_Q_PEER, 7, 3); // m2
    binary_max_tile_init();
    binary_max_tile(0, 2, 0, VectorMode::C);
    binary_max_tile(0, 3, 0, VectorMode::C);
    sub_binary_tile_init();
    sub_binary_tile(1, 0, 1, VectorMode::C);
    sub_binary_tile(2, 0, 2, VectorMode::C);
    sub_binary_tile(3, 0, 3, VectorMode::C);
    exp_tile_init<true>();
    exp_tile<true>(1, VectorMode::C);
    exp_tile<true>(2, VectorMode::C);
    exp_tile<true>(3, VectorMode::C);
    load(CB_PL, 0, 4);          // l0
    load_init(CB_PART);
    copy_tile(CB_PART, 0, 5);   // l1
    copy_tile(CB_PART, 1, 6);   // l2
    mul_binary_tile_init();
    mul_binary_tile(4, 1, 4, VectorMode::C);
    mul_binary_tile(5, 2, 5, VectorMode::C);
    mul_binary_tile(6, 3, 6, VectorMode::C);
    add_binary_tile_init();
    add_binary_tile(4, 5, 4, VectorMode::C);
    add_binary_tile(4, 6, 4, VectorMode::C);
    fast_recip_init();
    fast_recip(4, VectorMode::C);
    mul_binary_tile_init();
    mul_binary_tile(1, 4, 1, VectorMode::C);
    mul_binary_tile(2, 4, 2, VectorMode::C);
    mul_binary_tile(3, 4, 3, VectorMode::C);
    tile_regs_commit();
    cb_pop_front(CB_M, 1);
    cb_pop_front(CB_PL, 1);
    cb_pop_front(CB_PART, 2);
    tile_regs_wait();
    pack_reconfig_data_format(CB_D);
    pack_tile<true>(1, CB_D, 0);
    pack_tile<true>(2, CB_D, 1);
    pack_tile<true>(3, CB_D, 2);
    tile_regs_release();
    cb_push_back(CB_D, 3);
    cb_wait_front(CB_D, 3);

    cb_reserve_back(CB_O8, E_HD);
    tile_regs_acquire();
    mul_bcast_cols_acc2_init(CB_Q, CB_D);
    for (uint32_t dd = 0; dd < E_HD; ++dd) {
        mul_bcast_cols_acc2(CB_Q, CB_D, dd, 0, dd);
    }
    mul_bcast_cols_acc2_init(CB_Q_PEER, CB_D);
    for (uint32_t dd = 0; dd < E_HD; ++dd) {
        mul_bcast_cols_acc2(CB_Q_PEER, CB_D, dd, 1, dd);
        mul_bcast_cols_acc2(CB_Q_PEER, CB_D, E_HD + dd, 2, dd);
    }
    tile_regs_commit();
    cb_pop_front(CB_D, 3);
    cb_pop_front(CB_Q, E_HD);
    cb_pop_front(CB_Q_PEER, 8);
    tile_regs_wait();
    pack_reconfig_data_format(CB_O8);
    for (uint32_t dd = 0; dd < E_HD; ++dd) pack_tile<true>(dd, CB_O8, dd);
    tile_regs_release();
    cb_push_back(CB_O8, E_HD);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_XN, CB_W8, CB_O16);
    const uint32_t x = get_arg_val<uint32_t>(0);
    const uint32_t y = get_arg_val<uint32_t>(1);
    const uint32_t wid = get_arg_val<uint32_t>(2);
    const bool is_hub0 = (wid == WID_HUB0);
    const uint32_t band = wid / E_D;
    const uint32_t n = wid % E_D;
    const uint32_t d = n % E_HD;

    const uint32_t B = cbase(CB_BIG);
    const uint32_t KV_BASE = cbase(CB_KV_L1);
    const uint32_t XN_BASE = cbase(CB_XN);
    const uint32_t ACT_BASE = cbase(CB_ACT);

    cb_wait_front(CB_CONST, CST_N_EXP);
    if ((band == 1 || band == 2) && d == 0) cb_wait_front(CB_ROPE96, 15);
    if (band == 0 || (band == 1 && d == 0)) cb_wait_front(CB_MSK, PT + 1);

    cb_wait_front(CB_CTRL, 1);
    const uint32_t num_steps = read_tile_value(CB_CTRL, 0, 0);
    const uint32_t dt_bits = read_tile_value(CB_CTRL, 0, 1);
    cb_pop_front(CB_CTRL, 1);

    // ---- Phase 1: Fused PreCtx -> CB_KV_L1 ----
    run_prectx_trisc(wid, x, y, B, KV_BASE);

    // HUB1/2/3 & spare cores have ZERO TRISC work in Phase 2!
    if (wid >= 96 && !is_hub0) {
        cb_pop_front(CB_CONST, CST_N_EXP);
        return;
    }

    // HUB0 boot: load NOISE -> permanent fp32 CB_XRES (x_t) + step-0 bf16 CB_O16!
    if (is_hub0) {
        cb_point(CB_MR, B + B_MR, 1, T32);
        cb_point(CB_O16, B + B_O16, 1, T16);
        cb_wait_front(CB_MR, 1);
        cb_reserve_back(CB_XRES, 1);
        cb_reserve_back(CB_O16, 1);
        tile_regs_acquire();
        load(CB_MR, 0, 0);
        tile_regs_commit();
        cb_pop_front(CB_MR, 1);
        tile_regs_wait();
        pack_to(0, CB_XRES, 0);
        pack_to(0, CB_O16, 0);
        tile_regs_release();
        cb_push_back(CB_XRES, 1);
        cb_push_back(CB_O16, 1);
    }

    // ================================================================
    // PHASE 2: N EULER STEPS x 36 LAYERS!
    // ================================================================
    for (uint32_t s = 0; s < num_steps; ++s) {
        // ---- Step op 0: K_IN (Band 0) ----
        if (band == 0) {
            cb_point(CB_W16, B + B_WIN, 1, T16);
            cb_point(CB_S16, B + B_S16, 1, T16);
            cb_point(CB_Q_PEER, B + B_XT16, 1, T16);
            cb_point(CB_PF, B + B_PF, 1, T32);
            cb_wait_front(CB_W16, 1);
            cb_wait_front(CB_S16, 1);
            cb_wait_front(CB_Q_PEER, 1);
            if (s > 0) {
                cb_wait_front(CB_XRES, 1);
                cb_pop_front(CB_XRES, 1);
            }
            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_Q_PEER, CB_W16);
            mm_f<MathFidelity::HiFi4>(CB_Q_PEER, CB_W16, 0, 0, 0);
            bcast_vec_init();
            bcast_vec_acc(0, 0);
            fmul(0, 0, 1);  // x^2 -> CB_PF[0] for layer 0 ADANORM(msa)!
            tile_regs_commit();
            cb_pop_front(CB_Q_PEER, 1);
            cb_pop_front(CB_S16, 1);
            cb_pop_front(CB_W16, 1);
            cb_reserve_back(CB_XRES, 1);
            cb_reserve_back(CB_PF, 1);
            tile_regs_wait();
            pack_to(0, CB_XRES, 0);
            pack_to(1, CB_PF, 0);
            tile_regs_release();
            cb_push_back(CB_XRES, 1);
            cb_push_back(CB_PF, 1);
        }

        // ---- 36 ActionExpertBlock layers ----
        for (uint32_t l = 0; l < E_L; ++l) {
            // 1. ADANORM(msa)
            run_adanorm_trisc(wid, B);

            // 2. SELF_QKV (Bands 1,2,3) + SELF_ATTN (Band 1 d==0)
            if (band >= 1 && band <= 3) {
                cb_point(CB_XN, XN_BASE, E_D, T8);
                cb_point(CB_S16, B + B_S16, 1, T16);
                cb_wait_front(CB_XN, E_D);
                cb_wait_front(CB_S16, 1);

                tile_regs_acquire();
                mm_stream<1>(CB_XN, E_D);
                bcast_vec_init();
                bcast_vec_acc(0, 0);
                tile_regs_commit();
                cb_pop_front(CB_XN, E_D);
                cb_pop_front(CB_S16, 1);

                if (band == 3 || d > 0) {
                    cb_point(CB_O16, B + B_O16, 1, T16);
                    cb_reserve_back(CB_O16, 1);
                    tile_regs_wait();
                    pack_to(0, CB_O16, 0);
                    tile_regs_release();
                    cb_push_back(CB_O16, 1);
                } else {
                    cb_point(CB_Q, B + B_HEAD, 1, T16);
                    cb_reserve_back(CB_Q, 1);
                    tile_regs_wait();
                    pack_to(0, CB_Q, 0);
                    tile_regs_release();
                    cb_push_back(CB_Q, 1);

                    cb_point(CB_Q_PEER, B + B_HEAD + T16, 2, T16);
                    head_rms_norm_3t(B, (band == 1), CB_Q, B + B_Q);

                    // Exact 96D split-half RoPE: LoFi on {0,+1,-1} P_ROT96 (bit-exact!) + VectorMode::R!
                    cb_wait_front(CB_Q, E_HD);
                    tile_regs_acquire();
                    reconfig_data_format(CB_ROPE96, CB_Q);
                    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_Q, CB_ROPE96, 0, E_HD, 1)));
                    UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_ROPE96, 0, E_HD, 1, E_HD)));
                    UNPACK(({
                        for (uint32_t i = 0; i < E_HD; ++i) {
                            llk_unpack_AB_matmul(CB_Q, CB_ROPE96, i, 6 + i * E_HD, E_HD, 1, E_HD);
                        }
                    }));
                    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, E_HD, 1, E_HD)));
                    load_init(CB_ROPE96);
                    copy_tile(CB_ROPE96, 3, 3);
                    copy_tile(CB_ROPE96, 4, 4);
                    copy_tile(CB_ROPE96, 5, 5);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 3, 0, VectorMode::R);
                    mul_binary_tile(1, 4, 1, VectorMode::R);
                    mul_binary_tile(2, 5, 2, VectorMode::R);
                    load_init(CB_Q);
                    copy_tile(CB_Q, 0, 3);
                    copy_tile(CB_Q, 1, 4);
                    copy_tile(CB_Q, 2, 5);
                    load_init(CB_ROPE96);
                    copy_tile(CB_ROPE96, 0, 6);
                    copy_tile(CB_ROPE96, 1, 7);
                    mul_binary_tile_init();
                    mul_binary_tile(3, 6, 3, VectorMode::R);
                    mul_binary_tile(4, 7, 4, VectorMode::R);
                    load(CB_ROPE96, 2, 6);
                    mul_binary_tile_init();
                    mul_binary_tile(5, 6, 5, VectorMode::R);
                    add_binary_tile_init();
                    add_binary_tile(0, 3, 0, VectorMode::R);
                    add_binary_tile(1, 4, 1, VectorMode::R);
                    add_binary_tile(2, 5, 2, VectorMode::R);
                    tile_regs_commit();
                    cb_pop_front(CB_Q, E_HD);

                    const uint32_t rope_cb = (band == 1) ? CB_Q : CB_O16;
                    const uint32_t rope_addr = (band == 1) ? (B + B_HEAD) : (B + B_O16);
                    cb_point(rope_cb, rope_addr, E_HD, T16);
                    cb_reserve_back(rope_cb, E_HD);
                    tile_regs_wait();
                    pack_reconfig_data_format(rope_cb);
                    for (uint32_t dd = 0; dd < E_HD; ++dd) pack_tile<true>(dd, rope_cb, dd);
                    tile_regs_release();
                    cb_push_back(rope_cb, E_HD);

                    if (band == 1) {
                        run_self_attn_1t(B);
                    }
                }
            }

            // 3. SELF_O (Bands 0, 1, 2)
            run_res_proj_trisc(band, (band <= 2), 2, 8, B, ACT_BASE);

            // 4. ADANORM(mca)
            run_adanorm_trisc(wid, B);

            // 5. CROSS_Q (Bands 0, 2, 3) + 24-Core 3-Way Split-K CROSS_ATTN (Band 0)
            if (band == 0 || band == 2 || band == 3) {
                const uint32_t k0 = (band == 0) ? 0u : ((band == 2) ? 8u : 16u);
                cb_point(CB_XN, XN_BASE, E_D, T8);
                cb_wait_front(CB_XN, E_D);

                tile_regs_acquire();
                mm_stream<1>(CB_XN, 8, k0);
                if (band != 0) {
                    tile_regs_commit();
                    cb_pop_front(CB_XN, E_D);
                    cb_point(CB_O32, B + B_O32, 1, T32);
                    cb_reserve_back(CB_O32, 1);
                    tile_regs_wait();
                    pack_to(0, CB_O32, 0);
                    tile_regs_release();
                    cb_push_back(CB_O32, 1);
                } else {
                    cb_point(CB_S16, B + B_S16, 1, T16);
                    cb_point(CB_PART, B + B_PART, 2, T32);
                    cb_wait_front(CB_S16, 1);
                    bcast_vec_init();
                    bcast_vec_acc(0, 0);
                    cb_wait_front(CB_PART, 2);
                    load_init(CB_PART);
                    copy_tile(CB_PART, 0, 3);
                    copy_tile(CB_PART, 1, 4);
                    add_binary_tile_init();
                    add_binary_tile(0, 3, 0, VectorMode::R);
                    add_binary_tile(0, 4, 0, VectorMode::R);
                    tile_regs_commit();
                    cb_pop_front(CB_PART, 2);
                    cb_pop_front(CB_S16, 1);
                    cb_pop_front(CB_XN, E_D);

                    if (d > 0) {
                        cb_point(CB_O16, B + B_O16, 1, T16);
                        cb_reserve_back(CB_O16, 1);
                        tile_regs_wait();
                        pack_to(0, CB_O16, 0);
                        tile_regs_release();
                        cb_push_back(CB_O16, 1);
                    } else {
                        cb_point(CB_Q, B + B_HEAD, 1, T16);
                        cb_reserve_back(CB_Q, 1);
                        tile_regs_wait();
                        pack_to(0, CB_Q, 0);
                        tile_regs_release();
                        cb_push_back(CB_Q, 1);

                        cb_point(CB_Q_PEER, B + B_HEAD + T16, 2, T16);
                        head_rms_norm_3t(B, true, CB_Q, B + B_Q, CB_O16);
                    }

                    run_cross_attn_chunk(d, B);
                }
            }

            // 6. CROSS_O (Bands 0, 1, 3)
            run_res_proj_trisc(band, (band == 0 || band == 1 || band == 3), 2, 8, B, ACT_BASE);

            // 7. ADANORM(mlp)
            run_adanorm_trisc(wid, B);

            // 8. GU (ALL 96 workers -> bfp8 H!)
            if (wid < 96) {
                cb_point(CB_XN, XN_BASE, E_D, T8);
                cb_point(CB_S16, B + B_S16, 2, T16);
                cb_point(CB_O8, B + B_O16, 1, T8);
                cb_wait_front(CB_XN, E_D);
                cb_wait_front(CB_S16, 2);

                tile_regs_acquire();
                mm_stream<2>(CB_XN, E_D);
                bcast_vec_init();
                bcast_vec_acc(0, 0);
                bcast_vec_acc(1, 1);
                fast_silu_init();
                fast_silu_act(1);
                fmul(0, 1, 0, VectorMode::R);
                tile_regs_commit();
                cb_pop_front(CB_XN, E_D);
                cb_pop_front(CB_S16, 2);

                cb_reserve_back(CB_O8, 1);
                tile_regs_wait();
                pack_to(0, CB_O8, 0);
                tile_regs_release();
                cb_push_back(CB_O8, 1);
            }

            // 9. DOWN (ALL 96 workers, bfp8 H slice k_slice = 24!)
            run_res_proj_trisc(band, (wid < 96), 3, E_D, B, ACT_BASE);
        }  // end 36 layers

        // ---- Step op final: ADANORM(final) + K_OUT + Euler x_t += dt * v_t directly on HUB0! ----
        run_adanorm_trisc(wid, B);

        if (is_hub0) {
            const bool is_last = (s + 1 == num_steps);
            cb_point(CB_W16, B + B_WIN, E_D, T16);
            cb_point(CB_Q_PEER, B + B_AMASK, 1, T16);
            cb_point(CB_S16, B + B_S16, 1, T16);
            cb_point(CB_XN, XN_BASE, E_D, T8);
            cb_wait_front(CB_W16, E_D);
            cb_wait_front(CB_Q_PEER, 1);
            cb_wait_front(CB_S16, 1);
            cb_wait_front(CB_XN, E_D);
            cb_wait_front(CB_XRES, 1);

            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_XN, CB_W16);
            for (uint32_t k = 0; k < E_D; ++k) {
                mm_f<MathFidelity::HiFi4>(CB_XN, CB_W16, k, k, 0);
            }
            bcast_vec_init();
            bcast_vec_acc(0, 0);     // + b_out
            load(CB_Q_PEER, 0, 6);   // ACT_MASK
            fmul(0, 6, 0);
            fscale(0, dt_bits);
            load(CB_XRES, 0, 1);     // x_t
            fadd(0, 1, 0);           // x_next
            fmul(0, 6, 0);           // masked x_next
            tile_regs_commit();

            cb_pop_front(CB_XN, E_D);
            cb_pop_front(CB_S16, 1);
            cb_pop_front(CB_Q_PEER, 1);
            cb_pop_front(CB_W16, E_D);
            cb_pop_front(CB_XRES, 1);

            if (is_last) {
                cb_point(CB_O32, B + B_O32, 1, T32);
                cb_reserve_back(CB_O32, 1);
                tile_regs_wait();
                pack_to(0, CB_O32, 0);
                tile_regs_release();
                cb_push_back(CB_O32, 1);
            } else {
                cb_point(CB_O16, B + B_O16, 1, T16);
                cb_reserve_back(CB_XRES, 1);
                cb_reserve_back(CB_O16, 1);
                tile_regs_wait();
                pack_to(0, CB_XRES, 0);
                pack_to(0, CB_O16, 0);
                tile_regs_release();
                cb_push_back(CB_XRES, 1);
                cb_push_back(CB_O16, 1);
            }
        }
    }  // end num_steps

    if (band == 0) {
        cb_wait_front(CB_XRES, 1);
        cb_pop_front(CB_XRES, 1);
    }
    if (band == 0 || (band == 1 && d == 0)) cb_pop_front(CB_MSK, PT + 1);
    if ((band == 1 || band == 2) && d == 0) cb_pop_front(CB_ROPE96, 15);
    cb_pop_front(CB_CONST, CST_N_EXP);
}
