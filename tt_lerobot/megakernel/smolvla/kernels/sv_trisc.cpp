// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (SMOL_VISION) TRISC: Batched 12L SigLIP-768 + PostLN + Linear Connector (12288 -> 960).
// True bfp8 weights, bfp8 H_S MLP hidden, 2-cam batched rpb=8 sub-block matmuls (reusing resident
// weights across both cameras!), 2-pass 4-tile Norm apply, fast Horner GELU & exp21f!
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
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "sv_defs.hpp"

using namespace smol;
using namespace sv;

namespace {

constexpr uint32_t NUM_CAMS = get_compile_time_arg_val(CT_NUM_CAMS);
constexpr uint32_t BAT_CAMS = (NUM_CAMS == 2) ? 2u : 1u;
constexpr uint32_t N_GROUPS = NUM_CAMS / BAT_CAMS;
constexpr uint32_t EPS_S = get_compile_time_arg_val(CT_EPS_S);

#ifdef SMOL_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(SMOL_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
constexpr MathFidelity MLP_FID = (MM_FID == MathFidelity::HiFi2 || MM_FID == MathFidelity::LoFi)
                                     ? MathFidelity::LoFi
                                     : MM_FID;
#ifdef SMOL_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(SMOL_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif

ALWI void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::smol_gelu_fast_init)); }
ALWI void fast_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, smol_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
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
ALWI void fpu_sub_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWSUB, BroadcastType::NONE, MathFidelity::HiFi4>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void fpu_sub(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWSUB, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, true)));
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
SMOL_NOINL void frecip(uint32_t a) {
    recip_tile_init();
    recip_tile(a);
}
SMOL_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
SMOL_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

// Single-block K loop (ct * rp <= 8): ROW_MOP=true + k_steps=pc!
template <MathFidelity FID>
SMOL_NOINL void mm_k(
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

// Sub-block K loop (ct=2 nr=4 OR ct=3 nr=2 -> reuses resident weight pages across all nsub sub-blocks!)
template <MathFidelity FID>
SMOL_NOINL void mm_k_sub(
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

struct TOp {
    uint32_t kind, what, rpb, kt, piece, np, ct, nitems, epi, wbf16, in0_8, out_8, w_slots, s16_cap;
    uint32_t a[OA_N];
};

SMOL_OS void read_opd(TOp& o) {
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

SMOL_OS void preload_and_epilogue_pre(uint32_t epi, uint32_t ct, uint32_t nr) {
    const uint32_t nt = ct * nr;
    if (epi == E_POS) {
        reconfig_data_format_srca(CB_S16);
        copy_init(CB_S16);
        for (uint32_t i = 0; i < nt; ++i) {
            copy_tile(CB_S16, i, i);
        }
    } else if (epi == E_BIAS || epi == E_BIAS_GELU) {
        reconfig_data_format_srca(CB_S16);
        copy_init(CB_S16);
        for (uint32_t r = 0; r < nr; ++r) {
            for (uint32_t t = 0; t < ct; ++t) {
                copy_tile(CB_S16, t, ct * r + t);
            }
        }
    } else if (epi == E_RES_BIAS) {
        reconfig_data_format_srca(CB_S32);
        copy_init(CB_S32);
        for (uint32_t i = 0; i < nt; ++i) {
            copy_tile(CB_S32, i, i);
        }
    }
}

SMOL_OS void epilogue_post(uint32_t epi, uint32_t ct, uint32_t nr) {
    const uint32_t nt = ct * nr;
    if (epi == E_RES_BIAS) {
        // Add bias onto DST 0..nt-1 via 1-phase ELWADD (16x faster than HiFi4 IDENT @ bias matmul!)
        add_acc_init(CB_S16, CB_CONST);
        for (uint32_t r = 0; r < nr; ++r) {
            for (uint32_t t = 0; t < ct; ++t) {
                add_acc(CB_S16, CB_CONST, t, CST_ZERO, ct * r + t);
            }
        }
    } else if (epi == E_BIAS_GELU) {
        fast_gelu_init();
        for (uint32_t i = 0; i < nt; ++i) {
            fast_gelu(i);
        }
    }
}

SMOL_OS void run_mm(const TOp& o) {
    const uint32_t rp = o.rpb, ct = o.ct, kt = o.kt, pc = o.piece, nq = kt / pc;
    const uint32_t nsub = mm_nsub(ct, rp), nr = rp / nsub, nt = ct * nr;
    const uint32_t icb = o.in0_8 ? CB_IN08 : CB_IN0;
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const bool is8 = (o.out_8 != 0);
    const uint32_t ocb = is8 ? CB_O8 : CB_O32;
    cb_point(icb, o.a[OA_IN0], rp * kt, o.in0_8 ? T8 : T16);
    cb_point(wcb, o.a[OA_W], o.w_slots * ct * pc, o.wbf16 ? T16 : T8);
    cb_point(CB_S16, o.a[OA_S16], o.s16_cap, T16);
    if (o.epi == E_RES_BIAS) {
        cb_point(CB_S32, o.a[OA_S32], 2 * nt, T32);
    }
    cb_point(ocb, o.a[is8 ? OA_O16 : OA_O32], 2 * nt, is8 ? T8 : T32);

    const bool has_bias = (o.epi != E_POS);
    const bool use_lofi = (o.what != W_PATCH && o.what != W_CONN);
    const uint32_t n32 = (o.epi == E_RES_BIAS) ? nt : 0u;
    const uint32_t pt = ct * pc;

    for (uint32_t s = 0; s < o.np; ++s) {
        if (has_bias) {
            cb_wait_front(CB_S16, ct);
        }
        for (uint32_t sub = 0; sub < nsub; ++sub) {
            if (!has_bias) {
                cb_wait_front(CB_S16, nt);
            }
            if (n32) {
                cb_wait_front(CB_S32, n32);
            }
            tile_regs_acquire();
            preload_and_epilogue_pre(o.epi, ct, nr);
            if (nsub == 1) {
                if (use_lofi) {
                    mm_k<MLP_FID>(icb, wcb, ct, rp, kt, pc, nq, s == 0);
                } else {
                    mm_k<MM_FID>(icb, wcb, ct, rp, kt, pc, nq, s == 0);
                }
            } else {
                if (use_lofi) {
                    mm_k_sub<MLP_FID>(icb, wcb, ct, rp, sub * nr, nr, kt, pc, nq, s == 0 && sub == 0, sub == 0);
                } else {
                    mm_k_sub<MM_FID>(icb, wcb, ct, rp, sub * nr, nr, kt, pc, nq, s == 0 && sub == 0, sub == 0);
                }
            }
            epilogue_post(o.epi, ct, nr);
            tile_regs_commit();
            if (!has_bias) {
                cb_pop_front(CB_S16, nt);
            }
            if (n32) {
                cb_pop_front(CB_S32, n32);
            }
            cb_reserve_back(ocb, nt);
            tile_regs_wait();
            pack_reconfig_data_format(ocb);
            for (uint32_t i = 0; i < nt; ++i) {
                pack_tile<true>(i, ocb, i);
            }
            tile_regs_release();
            cb_push_back(ocb, nt);
        }
        if (nsub > 1) {
            cb_pop_front(wcb, nq * pt);
        }
        if (has_bias) {
            cb_pop_front(CB_S16, ct);
        }
    }
    cb_pop_front(icb, rp * kt);
}

SMOL_HOT void norm_row(uint32_t ocb) {
    constexpr uint32_t INV_N = 0x3AAAAAABu;     // exact 1.0f / 768.0f
    constexpr uint32_t INV_N_32 = 0x382AAAABu;  // exact 1.0f / (768.0f * 32.0f)

    cb_wait_front(CB_X32, 8);
    tile_regs_acquire();
    mul_acc_init(CB_X32, CB_X32);
    for (uint32_t k = 0; k < 8; ++k) {
        mul_acc(CB_X32, CB_X32, k, k, 0);
    }
    mm_init_f<MathFidelity::HiFi3>(CB_X32, CB_CONST);
    for (uint32_t k = 0; k < 8; ++k) {
        mm_f<MathFidelity::HiFi3>(CB_X32, CB_CONST, k, CST_ONES, 1);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O32, 2);
    tile_regs_wait();
    pack_reconfig_data_format(CB_O32);
    pack_tile<true>(0, CB_O32, 0);
    pack_tile<true>(1, CB_O32, 1);
    tile_regs_release();
    cb_push_back(CB_O32, 2);

    cb_wait_front(CB_R, 2 * NCG_S);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi3>(CB_R, CB_CONST);
    for (uint32_t g = 0; g < NCG_S; ++g) {
        mm_f<MathFidelity::HiFi3>(CB_R, CB_CONST, 2 * g, CST_ONES, 0);
        mm_f<MathFidelity::HiFi3>(CB_R, CB_CONST, 2 * g + 1, CST_ONES, 1);
    }
    fscale(0, INV_N);
    fscale(1, INV_N_32);
    fmul(1, 1, 2);
    fsub(0, 2, 0);
    binop_with_scalar_tile_init();
    add_unary_tile(0, EPS_S);
    fast_rsqrt_init();
    fast_rsqrt(0);
    tile_regs_commit();
    cb_pop_front(CB_R, 2 * NCG_S);
    cb_reserve_back(CB_SCR, 2);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SCR);
    pack_tile<true>(0, CB_SCR, 0);
    pack_tile<true>(1, CB_SCR, 1);
    tile_regs_release();
    cb_push_back(CB_SCR, 2);
    cb_wait_front(CB_SCR, 2);

    // 2 passes of 4 tiles -> bfp8 CB_O8 for SLN1/SLN2, bf16 CB_O16 for POSTLN!
    for (uint32_t k0 = 0; k0 < 8; k0 += 4) {
        tile_regs_acquire();
        fpu_sub_init(CB_X32, CB_SCR);
        for (uint32_t j = 0; j < 4; ++j) {
            fpu_sub(CB_X32, CB_SCR, k0 + j, 1, j);
        }
        load(CB_SCR, 0, 6);
        mul_binary_tile_init();
        for (uint32_t j = 0; j < 4; ++j) {
            mul_binary_tile(j, 6, j);
        }
        tile_regs_commit();
        cb_reserve_back(ocb, 4);
        tile_regs_wait();
        pack_reconfig_data_format(ocb);
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile<true>(j, ocb, j);
        }
        tile_regs_release();
        cb_push_back(ocb, 4);
    }
    cb_pop_front(CB_SCR, 2);
    cb_pop_front(CB_X32, 8);
}

SMOL_OS void run_norm(const TOp& o) {
    const uint32_t ocb = o.out_8 ? CB_O8 : CB_O16;
    cb_point(CB_X32, o.a[OA_X32], 16, T32);  // double-buffered across 2 rounds!
    cb_point(ocb, o.a[OA_O16], 8, o.out_8 ? T8 : T16);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], 2 * 2 * NCG_S, T32);
    cb_point(CB_O32, o.a[OA_O32], 2, T32);
    for (uint32_t it = 0; it < o.nitems; ++it) {
        norm_row(ocb);
    }
}

#ifdef SMOL_PROFILE
uint32_t attn_prof[8] = {};
#endif

// 4-row blocked FlashAttention chunk: processes ALL 4 query rows rr=0..3 together!
//   - Q@K^T: rt=4, ct=1 block matmul (4x fewer K unpacks, 4 acquires instead of 16!)
//   - reduce_max: 1 acquire for all 4 rows (4x fewer reduce_init/uninit/syncs!)
//   - sub+exp: 1 init for all 4 rows, software-pipelined FPU sub + SFPLOADMACRO exp_tile<true>!
//   - P@V: ONE single rt=4, ct=2 block matmul (4x fewer V unpacks, 1 acquire instead of 4!)
//   - P@ONES: ONE single rt=4, ct=1 HiFi2 block matmul!
SMOL_HOT void flash_chunk_4rows(uint32_t t0, uint32_t c_idx) {
    constexpr uint32_t KV_V = S_M * S_HD;
#ifdef SMOL_PROFILE
    uint32_t pt0 = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
    cb_reserve_back(CB_SS, 32);
    reconfig_data_format(CB_KV, CB_Q);
    pack_reconfig_data_format(CB_SS);
    // K stored in [d, t] layout -> ct=2, rt=4 ROW_MOP block matmul (k_steps = S_HD)!
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, CB_KV, 1, 2, 4)));
    UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV, 1, 2, 4, S_HD)));
    for (uint32_t j = 0; j < 8; j += 2) {
        tile_regs_acquire();
        UNPACK(({
            for (uint32_t d = 0; d < S_HD; ++d) {
                llk_unpack_AB_matmul(CB_Q, CB_KV, d, d * S_M + t0 + j, 2, 4, S_HD);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 2, 4, S_HD)));
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t rr = 0; rr < 4; ++rr) {
            pack_tile<true>(2 * rr + 0, CB_SS, rr * 8 + j);
            pack_tile<true>(2 * rr + 1, CB_SS, rr * 8 + j + 1);
        }
        tile_regs_release();
    }
    cb_push_back(CB_SS, 32);
    cb_wait_front(CB_SS, 32);
#ifdef SMOL_PROFILE
    uint32_t pt1 = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
    attn_prof[0] += pt1 - pt0;
#endif

    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 4);
    tile_regs_acquire();
    for (uint32_t rr = 0; rr < 4; ++rr) {
        for (uint32_t i = 0; i < 8; ++i) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, rr * 8 + i, CST_ONES, rr);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_M);
    for (uint32_t rr = 0; rr < 4; ++rr) {
        pack_tile<true>(rr, CB_M, rr);
    }
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, 4);
    cb_wait_front(CB_M, (c_idx + 1) * 4);
#ifdef SMOL_PROFILE
    uint32_t pt2 = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
    attn_prof[1] += pt2 - pt1;
#endif

    reconfig_data_format(CB_SS, CB_M);
    pack_reconfig_data_format(CB_SS);
    sub_bcast_cols_init(CB_SS, CB_M);
    exp_tile_init<true>();
    for (uint32_t rr = 0; rr < 4; ++rr) {
        const uint32_t m_idx = c_idx * 4 + rr;
        tile_regs_acquire();
        sub_tiles_bcast_cols(CB_SS, CB_M, 0, m_idx, 0);
        for (uint32_t i = 0; i < 7; ++i) {
            sub_tiles_bcast_cols(CB_SS, CB_M, i + 1, m_idx, i + 1);
            exp_tile<true>(i);
        }
        exp_tile<true>(7);
        tile_regs_commit();
        cb_pop_front(CB_SS, 8);
        cb_reserve_back(CB_SS, 8);
        tile_regs_wait();
        for (uint32_t i = 0; i < 8; ++i) {
            pack_tile<true>(i, CB_SS, i);
        }
        tile_regs_release();
        cb_push_back(CB_SS, 8);
    }
    cb_wait_front(CB_SS, 32);
#ifdef SMOL_PROFILE
    uint32_t pt3 = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
    attn_prof[2] += pt3 - pt2;
#endif

    // O = P [4, 8] @ V [8, 2] in ONE single rt=4, ct=2 ROW_MOP block matmul (k_steps = 8)!
    cb_reserve_back(CB_OP, 4 * S_HD);
    tile_regs_acquire();
    reconfig_data_format(CB_KV, CB_SS);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_KV, 0, 2, 4)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV, 0, 2, 4, 8)));
    UNPACK(({
        for (uint32_t i = 0; i < 8; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_KV, i, KV_V + (t0 + i) * S_HD, 2, 4, 8);
        }
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 2, 4, 8)));
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OP);
    for (uint32_t i = 0; i < 8; ++i) {
        pack_tile<true>(i, CB_OP, i);
    }
    tile_regs_release();
    cb_push_back(CB_OP, 4 * S_HD);

    // l = P [4, 8] @ ONES [8, 1] in ONE single rt=4, ct=1 ROW_MOP LoFi block matmul (exact: bf16 @ 1.0)!
    cb_reserve_back(CB_PL, 4);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_SS);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_SS, CB_CONST, 0, 1, 4)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_CONST, 0, 1, 4, 8)));
    UNPACK(({
        for (uint32_t i = 0; i < 8; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_CONST, i, CST_ONES, 1, 4, 8);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, 1, 4, 8)));
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_PL);
    for (uint32_t rr = 0; rr < 4; ++rr) {
        pack_tile<true>(rr, CB_PL, rr);
    }
    tile_regs_release();
    cb_push_back(CB_PL, 4);
    cb_pop_front(CB_SS, 32);
#ifdef SMOL_PROFILE
    uint32_t pt4 = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
    attn_prof[3] += pt4 - pt3;
#endif
}

SMOL_HOT void merge_4_rows() {
#ifdef SMOL_PROFILE
    uint32_t pm0 = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
    constexpr uint32_t NP = 4;
    cb_wait_front(CB_M, NP * 4);
    cb_wait_front(CB_OP, NP * 4 * S_HD);
    cb_wait_front(CB_PL, NP * 4);

    // 1. Compute col-0 normalized weights s[rr, c] directly from CB_M + CB_PL using VectorMode::C (2x faster, ZERO CB_PM!)
    cb_reserve_back(CB_D, 16);
    for (uint32_t rr = 0; rr < 4; ++rr) {
        tile_regs_acquire();
        reconfig_data_format_srca(CB_M);
        copy_init(CB_M);
        for (uint32_t c = 0; c < NP; ++c) {
            copy_tile(CB_M, c * 4 + rr, 1 + c);
        }
        copy_tile(CB_M, rr, 0);
        binary_max_tile_init();
        for (uint32_t c = 1; c < NP; ++c) {
            binary_max_tile(0, 1 + c, 0, VectorMode::C);
        }
        sub_binary_tile_init();
        for (uint32_t c = 0; c < NP; ++c) {
            sub_binary_tile(1 + c, 0, 1 + c, VectorMode::C);
        }
        exp_tile_init<true>();
        for (uint32_t c = 0; c < NP; ++c) {
            exp_tile<true>(1 + c, VectorMode::C);
        }
        reconfig_data_format_srca(CB_PL);
        copy_init(CB_PL);
        copy_tile(CB_PL, 0 * 4 + rr, 0);
        copy_tile(CB_PL, 1 * 4 + rr, 5);
        copy_tile(CB_PL, 2 * 4 + rr, 6);
        copy_tile(CB_PL, 3 * 4 + rr, 7);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0, VectorMode::C);
        mul_binary_tile(5, 2, 5, VectorMode::C);
        mul_binary_tile(6, 3, 6, VectorMode::C);
        mul_binary_tile(7, 4, 7, VectorMode::C);
        add_binary_tile_init();
        add_binary_tile(0, 5, 0, VectorMode::C);
        add_binary_tile(0, 6, 0, VectorMode::C);
        add_binary_tile(0, 7, 0, VectorMode::C);
        fast_recip_init();
        fast_recip(0, VectorMode::C);
        mul_binary_tile_init();
        for (uint32_t c = 0; c < NP; ++c) {
            mul_binary_tile(1 + c, 0, 1 + c, VectorMode::C);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_D);
        for (uint32_t c = 0; c < NP; ++c) {
            pack_tile<true>(1 + c, CB_D, rr * 4 + c);
        }
        tile_regs_release();
    }
    cb_push_back(CB_D, 16);
    cb_wait_front(CB_D, 16);

    // 2. ALL 4 rows O[rr, d] = sum_c OP[c, rr, d] * col0(D[rr, c]) -> bfp8 CB_O8!
    cb_reserve_back(CB_O8, 4 * S_HD);
    tile_regs_acquire();
    mul_bcast_cols_acc2_init(CB_OP, CB_D);
    for (uint32_t rr = 0; rr < 4; ++rr) {
        for (uint32_t c = 0; c < NP; ++c) {
            for (uint32_t d = 0; d < S_HD; ++d) {
                mul_bcast_cols_acc2(CB_OP, CB_D, c * 8 + rr * S_HD + d, rr * 4 + c, rr * S_HD + d);
            }
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_O8);
    for (uint32_t i = 0; i < 4 * S_HD; ++i) {
        pack_tile<true>(i, CB_O8, i);
    }
    tile_regs_release();
    cb_push_back(CB_O8, 4 * S_HD);

    cb_pop_front(CB_D, 16);
    cb_pop_front(CB_M, NP * 4);
    cb_pop_front(CB_OP, NP * 4 * S_HD);
    cb_pop_front(CB_PL, NP * 4);
#ifdef SMOL_PROFILE
    attn_prof[4] += reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) - pm0;
#endif
}

SMOL_OS void run_attn(const TOp& o) {
    cb_point(CB_Q, o.a[OA_Q], BAT_CAMS * 4 * S_HD, T8);
    cb_point(CB_KV, o.a[OA_KV], BAT_CAMS * 2 * S_M * S_HD, T8);
    cb_point(CB_SS, o.a[OA_SS], 32, T16);
    cb_point(CB_M, o.a[OA_M], 16, T16);
    cb_point(CB_OP, o.a[OA_OP], 4 * 4 * S_HD, T16);
    cb_point(CB_PL, o.a[OA_PL], 16, T32);
    cb_point(CB_D, o.a[OA_D], 16, T16);
    cb_point(CB_O8, o.a[OA_O16], 4 * S_HD, T8);
    for (uint32_t bc = 0; bc < o.nitems; ++bc) {
#ifdef SMOL_PROFILE
        uint32_t pw0 = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
        cb_wait_front(CB_Q, 4 * S_HD);
        cb_wait_front(CB_KV, 2 * S_M * S_HD);
#ifdef SMOL_PROFILE
        attn_prof[5] += reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) - pw0;
#endif
        for (uint32_t c = 0; c < 4; ++c) {
            flash_chunk_4rows(c * 8, c);
        }
        merge_4_rows();
        cb_pop_front(CB_Q, 4 * S_HD);
        cb_pop_front(CB_KV, 2 * S_M * S_HD);
    }
#ifdef SMOL_PROFILE
#if defined(TRISC_PACK)
    volatile tt_l1_ptr uint32_t* outp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_ARENA) + 1160 * 1024);
    for (uint32_t i = 0; i < 6; ++i) outp[i] = attn_prof[i];
#endif
#endif
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_N);
    TOp o;
    for (uint32_t grp = 0; grp < N_GROUPS; ++grp) {
        for (uint32_t op = 0; op < N_OPS_CAM; ++op) {
            read_opd(o);
            switch (o.kind) {
                case K_MM: run_mm(o); break;
                case K_NORM: run_norm(o); break;
                case K_ATTN: run_attn(o); break;
                default: break;
            }
        }
    }
    cb_pop_front(CB_CONST, CST_N);
}
